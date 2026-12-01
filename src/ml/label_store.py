"""
Atomic, Concurrency-Locked, and Corruption-Safe Label Storage Module (PAT-0404 / PAT-0700-D01-R01 / PAT-0700-D01-R02).
Handles persistent atomic updates to canonical annotation CSVs with:
- Cross-process exclusive file locking (.lock) + intra-process threading lock with safe PID ownership check
  (never steals an active lock merely because age > 30s).
- Fail-closed corrupt CSV validation: rejects missing column values, extra columns, duplicate headers,
  empty headers/IDs, duplicate pair_ids, and REVIEWED/PENDING lifecycle contradictions.
- Optimistic concurrency checks on both update_label() and clear_label() across label, sub-second
  monotonic reviewed_at, reviewer_id, and review_notes so same-second / same-label stale edits fail closed.
- Microsecond-timestamped local backups inside backups/ for safe recovery.
"""

from contextlib import contextmanager
import csv
import ctypes
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Iterator, Optional

from src.ml.dataset import is_valid_iso_datetime, parse_iso_datetime

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_QUEUE_PATH = ROOT_DIR / "data" / "annotations" / "labeling_queue.csv"

FIELDNAMES = [
    "pair_id",
    "query_id",
    "query_text",
    "publication_number",
    "patent_title",
    "source_url",
    "family_id",
    "evaluation_group_id",
    "bm25_score",
    "bm25_rank",
    "bm25_candidate",
    "evidence_chunk_id",
    "human_relevance_label",
    "reviewer_id",
    "review_status",
    "review_notes",
    "reviewed_at",
]

REQUIRED_LIFECYCLE_COLUMNS = {
    "pair_id",
    "query_id",
    "publication_number",
    "human_relevance_label",
    "review_status",
    "reviewer_id",
    "reviewed_at",
    "review_notes",
}

_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _get_thread_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        if key not in _THREAD_LOCKS:
            _THREAD_LOCKS[key] = threading.RLock()
        return _THREAD_LOCKS[key]


def _is_pid_alive(pid: int) -> Optional[bool]:
    """
    Safely determines whether an OS process ID is alive without sending terminating signals.
    Returns True if alive, False if confirmed exited/absent, or None if indeterminate.
    """
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_INVALID_PARAMETER = 87
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            err = ctypes.GetLastError()
            if err == ERROR_INVALID_PARAMETER:
                return False
            return None
        try:
            exit_code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return None
            return exit_code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    else:
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return None


def _parse_lock_owner_pid(lock_file: Path) -> Optional[int]:
    try:
        raw = lock_file.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        pid_str = raw.split(":", 1)[0].strip()
        return int(pid_str)
    except Exception:
        return None


class ConcurrentUpdateError(RuntimeError):
    """Raised when optimistic concurrency validation detects a stale UI write."""


class CorruptQueueError(ValueError):
    """Raised fail-closed when queue CSV is corrupt or violates lifecycle invariants."""


class LabelStore:
    """Manages disk-persistent human relevance labels with locking and atomic writing."""

    def __init__(self, queue_path: Optional[Path] = None, lock_timeout_seconds: float = 5.0):
        self.queue_path = Path(queue_path) if queue_path else DEFAULT_QUEUE_PATH
        self.lock_timeout_seconds = max(0.1, float(lock_timeout_seconds))

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        """
        Acquires intra-process RLock and cross-process exclusive O_CREAT|O_EXCL lockfile.
        NEVER removes a lockfile merely because its mtime age exceeds 30s; only recovers
        if lock payload identifies a confirmed dead OS PID (and never breaks an active owner's lock).
        """
        tlock = _get_thread_lock(self.queue_path)
        lock_file = self.queue_path.with_name(f"{self.queue_path.name}.lock")
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.lock_timeout_seconds

        with tlock:
            fd: Optional[int] = None
            while True:
                try:
                    fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, f"{os.getpid()}:{time.time():.6f}".encode("utf-8"))
                    break
                except FileExistsError:
                    # Only inspect owner PID; never blindly unlink an active lock based on age > 30s.
                    owner_pid = _parse_lock_owner_pid(lock_file)
                    if owner_pid is not None and _is_pid_alive(owner_pid) is False:
                        try:
                            lock_file.unlink()
                            continue
                        except OSError:
                            pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timeout waiting for LabelStore lock on {self.queue_path} "
                            f"(held by pid={owner_pid if owner_pid is not None else 'unknown'})."
                        )
                    time.sleep(0.01)
            try:
                yield
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                try:
                    if lock_file.exists():
                        lock_file.unlink()
                except OSError:
                    pass

    def _get_fieldnames(self) -> list[str]:
        """Detect fieldnames from existing queue file or use standard schema."""
        if self.queue_path.exists():
            with open(self.queue_path, "r", encoding="utf-8") as f:
                r = csv.reader(f)
                header = next(r, None)
                if header:
                    return header
        return FIELDNAMES + ["sampling_stratum", "sampling_reason"]

    def validate_records(self, records: list[dict[str, Any]], header: Optional[list[str]] = None) -> None:
        """
        Fail-closed validation against corrupt CSV headers, missing/extra columns, duplicate headers,
        missing IDs, duplicate pair_ids, and REVIEWED/PENDING lifecycle contradictions.
        """
        if header is not None:
            if not header or any(not str(col or "").strip() for col in header):
                raise CorruptQueueError(f"Corrupt queue CSV {self.queue_path}: empty or blank header column.")
            if len(header) != len(set(header)):
                raise CorruptQueueError(f"Corrupt queue CSV {self.queue_path}: duplicate CSV header column(s) {header}.")
            missing = REQUIRED_LIFECYCLE_COLUMNS - set(header)
            if missing:
                raise CorruptQueueError(
                    f"Corrupt queue CSV {self.queue_path}: missing required column(s) {sorted(missing)}"
                )

        seen_pids: set[str] = set()
        for idx, r in enumerate(records, start=1):
            if None in r:
                raise CorruptQueueError(f"Corrupt CSV row {idx} in {self.queue_path}: extra unaligned columns")
            missing_vals = [k for k, v in r.items() if v is None]
            if missing_vals:
                raise CorruptQueueError(
                    f"Corrupt CSV row {idx} in {self.queue_path}: physically missing column value(s) {missing_vals}"
                )

            pid = str(r.get("pair_id") or "").strip()
            qid = str(r.get("query_id") or "").strip()
            pub = str(r.get("publication_number") or "").strip()
            if not pid:
                raise CorruptQueueError(f"Corrupt CSV row {idx} in {self.queue_path}: empty pair_id")
            if not qid or not pub:
                raise CorruptQueueError(
                    f"Corrupt CSV row {idx} ({pid}) in {self.queue_path}: empty query_id or publication_number"
                )
            if pid in seen_pids:
                raise CorruptQueueError(f"Duplicate pair_id detected in {self.queue_path}: {pid}")
            seen_pids.add(pid)

            lbl = str(r.get("human_relevance_label") or "").strip()
            status = str(r.get("review_status") or "").strip()
            rev_id = str(r.get("reviewer_id") or "").strip()
            rev_at = str(r.get("reviewed_at") or "").strip()

            if lbl not in {"", "0", "1", "2"}:
                raise CorruptQueueError(f"Invalid relevance label '{lbl}' detected for {pid}")

            if lbl in {"0", "1", "2"}:
                if status != "REVIEWED":
                    raise CorruptQueueError(
                        f"Lifecycle violation for {pid}: label='{lbl}' requires review_status='REVIEWED', found '{status}'"
                    )
                if not rev_id:
                    raise CorruptQueueError(f"Lifecycle violation for {pid}: REVIEWED label missing reviewer_id")
                if not rev_at or not is_valid_iso_datetime(rev_at):
                    raise CorruptQueueError(
                        f"Lifecycle violation for {pid}: REVIEWED label requires timezone-aware ISO reviewed_at, found '{rev_at}'"
                    )
            else:
                if status == "REVIEWED":
                    raise CorruptQueueError(f"Lifecycle violation for {pid}: empty label with status='REVIEWED'")
                if status not in {"", "PENDING_HUMAN_REVIEW"}:
                    raise CorruptQueueError(f"Lifecycle violation for {pid}: unexpected pending review_status '{status}'")
                if rev_id or rev_at:
                    raise CorruptQueueError(
                        f"Lifecycle violation for {pid}: PENDING record has conflicting reviewer_id='{rev_id}' or reviewed_at='{rev_at}'"
                    )

    def load_records(self, strict: bool = False) -> list[dict[str, Any]]:
        """Load all records from the queue CSV; raises CorruptQueueError if strict=True and malformed."""
        if not self.queue_path.exists():
            return []
        try:
            with open(self.queue_path, mode="r", encoding="utf-8") as f:
                raw_reader = csv.reader(f)
                header = next(raw_reader, None)
                if header is None:
                    if strict:
                        raise CorruptQueueError(f"Corrupt queue CSV {self.queue_path}: file is empty.")
                    return []
                if strict:
                    if not header or any(not str(c or "").strip() for c in header):
                        raise CorruptQueueError(f"Corrupt queue CSV {self.queue_path}: empty or blank header column.")
                    if len(header) != len(set(header)):
                        raise CorruptQueueError(
                            f"Corrupt queue CSV {self.queue_path}: duplicate CSV header column(s) {header}."
                        )
                    missing = REQUIRED_LIFECYCLE_COLUMNS - set(header)
                    if missing:
                        raise CorruptQueueError(
                            f"Corrupt queue CSV {self.queue_path}: missing required column(s) {sorted(missing)}"
                        )

            with open(self.queue_path, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
        except CorruptQueueError:
            raise
        except (csv.Error, UnicodeDecodeError) as exc:
            raise CorruptQueueError(f"Unreadable or corrupt CSV at {self.queue_path}: {exc}") from exc

        if strict:
            self.validate_records(rows, header=header)
        return rows

    def get_record(self, pair_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a specific record by its unique pair_id."""
        records = self.load_records()
        for r in records:
            if r.get("pair_id") == pair_id:
                return r
        return None

    def create_backup(self, backup_dir: Optional[Path] = None) -> Optional[Path]:
        """Creates a microsecond-timestamped local recovery backup of the current queue CSV."""
        if not self.queue_path.exists():
            return None
        bdir = Path(backup_dir) if backup_dir else (self.queue_path.parent / "backups")
        bdir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        bpath = bdir / f"{self.queue_path.stem}_backup_{ts}.csv"
        bpath.write_bytes(self.queue_path.read_bytes())
        return bpath

    def _check_optimistic_concurrency(
        self,
        record: dict[str, Any],
        pair_id: str,
        expected_previous_label: Optional[str] = None,
        expected_reviewed_at: Optional[str] = None,
        expected_reviewer_id: Optional[str] = None,
        expected_previous_notes: Optional[str] = None,
    ) -> None:
        if expected_previous_label is not None:
            cur_lbl = str(record.get("human_relevance_label") or "").strip()
            if cur_lbl != str(expected_previous_label).strip():
                raise ConcurrentUpdateError(
                    f"Concurrent modification on {pair_id}: expected label '{expected_previous_label}', found '{cur_lbl}'"
                )
        if expected_reviewed_at is not None:
            cur_ts = str(record.get("reviewed_at") or "").strip()
            if cur_ts != str(expected_reviewed_at).strip():
                raise ConcurrentUpdateError(
                    f"Concurrent modification on {pair_id}: expected reviewed_at '{expected_reviewed_at}', found '{cur_ts}'"
                )
        if expected_reviewer_id is not None:
            cur_rev = str(record.get("reviewer_id") or "").strip()
            if cur_rev != str(expected_reviewer_id).strip():
                raise ConcurrentUpdateError(
                    f"Concurrent modification on {pair_id}: expected reviewer_id '{expected_reviewer_id}', found '{cur_rev}'"
                )
        if expected_previous_notes is not None:
            cur_notes = str(record.get("review_notes") or "").strip()
            if cur_notes != str(expected_previous_notes).strip():
                raise ConcurrentUpdateError(
                    f"Concurrent modification on {pair_id}: review_notes modified by another session."
                )

    def _next_monotonic_utc_iso(self, previous_ts: str) -> str:
        """Generates a microsecond-resolution UTC ISO timestamp guaranteed to strictly advance previous_ts."""
        now_dt = datetime.now(timezone.utc)
        if previous_ts:
            prev_dt = parse_iso_datetime(previous_ts)
            if prev_dt is not None and now_dt <= prev_dt:
                now_dt = prev_dt + timedelta(microseconds=1)
        return now_dt.isoformat()

    def update_label(
        self,
        pair_id: str,
        label: int | str,
        reviewer_id: str = "human_reviewer",
        notes: str = "",
        expected_previous_label: Optional[str] = None,
        expected_reviewed_at: Optional[str] = None,
        expected_reviewer_id: Optional[str] = None,
        expected_previous_notes: Optional[str] = None,
    ) -> bool:
        """
        Atomically update the human label for a specific pair_id under an exclusive lock.
        Enforces discrete label values ('0', '1', '2'), corrupt/duplicate guard, and
        optimistic concurrency checks across label, microsecond reviewed_at, reviewer_id, and notes.
        """
        str_label = str(label).strip()
        if str_label not in {"0", "1", "2"}:
            raise ValueError(f"Invalid relevance label: '{label}'. Must be 0, 1, or 2.")

        with self._exclusive_lock():
            records = self.load_records(strict=True)
            target_found = False

            for r in records:
                if r.get("pair_id") == pair_id:
                    self._check_optimistic_concurrency(
                        r,
                        pair_id=pair_id,
                        expected_previous_label=expected_previous_label,
                        expected_reviewed_at=expected_reviewed_at,
                        expected_reviewer_id=expected_reviewer_id,
                        expected_previous_notes=expected_previous_notes,
                    )
                    cur_ts = str(r.get("reviewed_at") or "").strip()
                    r["human_relevance_label"] = str_label
                    r["reviewer_id"] = reviewer_id.strip() if reviewer_id else "human_reviewer"
                    r["review_status"] = "REVIEWED"
                    r["review_notes"] = notes.strip()
                    r["reviewed_at"] = self._next_monotonic_utc_iso(cur_ts)
                    target_found = True
                    break

            if not target_found:
                return False

            self._save_atomic(records)
            return True

    def clear_label(
        self,
        pair_id: str,
        expected_previous_label: Optional[str] = None,
        expected_reviewed_at: Optional[str] = None,
        expected_reviewer_id: Optional[str] = None,
        expected_previous_notes: Optional[str] = None,
    ) -> bool:
        """Atomically reset a record back to pending status under an exclusive lock with version checks."""
        with self._exclusive_lock():
            records = self.load_records(strict=True)
            target_found = False

            for r in records:
                if r.get("pair_id") == pair_id:
                    self._check_optimistic_concurrency(
                        r,
                        pair_id=pair_id,
                        expected_previous_label=expected_previous_label,
                        expected_reviewed_at=expected_reviewed_at,
                        expected_reviewer_id=expected_reviewer_id,
                        expected_previous_notes=expected_previous_notes,
                    )
                    r["human_relevance_label"] = ""
                    r["reviewer_id"] = ""
                    r["review_status"] = "PENDING_HUMAN_REVIEW"
                    r["review_notes"] = ""
                    r["reviewed_at"] = ""
                    target_found = True
                    break

            if not target_found:
                return False

            self._save_atomic(records)
            return True

    def get_progress(self) -> dict[str, Any]:
        """Calculate annotation progress and distribution."""
        records = self.load_records()
        total = len(records)
        reviewed = 0
        distribution = {"0": 0, "1": 0, "2": 0}

        for r in records:
            lbl = str(r.get("human_relevance_label", "")).strip()
            if lbl in distribution:
                reviewed += 1
                distribution[lbl] += 1

        return {
            "total": total,
            "reviewed": reviewed,
            "pending": total - reviewed,
            "percent_complete": (reviewed / total * 100.0) if total > 0 else 0.0,
            "distribution": distribution,
        }

    def _save_atomic(self, records: list[dict[str, Any]]) -> None:
        """Atomically write records to disk via a temporary file replaced in-place."""
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.queue_path.with_suffix(".tmp")

        try:
            fieldnames = self._get_fieldnames()
            with open(tmp_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except (AttributeError, OSError):
                    pass

            os.replace(tmp_path, self.queue_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
