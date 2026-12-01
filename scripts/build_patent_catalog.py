"""
Patent Metadata & Local Full-Text Catalog Builder CLI (PAT-0610-D01).

Builds local SQLite FTS5 catalog from HUPD Feather dataset and links/ingests local
full-text patent corpora without duplicating documents or mutating historical artifacts.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.catalog_sources.hupd_adapter import HUPDAdapter, get_db_connection

DEFAULT_FEATHER_PATH = PROJECT_ROOT / "data" / "staging" / "hupd_cache" / "hupd_metadata_sample.feather"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "catalog" / "patent_catalog.sqlite"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _validate_built_catalog(db_path: Path) -> dict:
    """Validates integrity, FK constraints, FTS parity, and source links before swapping into production."""
    conn = get_db_connection(db_path)
    try:
        cur = conn.cursor()
        integrity_chk = cur.execute("PRAGMA integrity_check;").fetchone()[0]
        if integrity_chk != "ok":
            raise RuntimeError(f"Catalog integrity check failed: {integrity_chk}")

        fk_violations = cur.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise RuntimeError(f"Catalog foreign key violations detected: {len(fk_violations)}")

        total_docs = cur.execute("SELECT count(*) FROM patent_documents;").fetchone()[0]
        unique_pubs = cur.execute("SELECT count(DISTINCT publication_number) FROM patent_documents;").fetchone()[0]
        unique_apps = cur.execute("SELECT count(DISTINCT application_number) FROM patent_documents;").fetchone()[0]
        fts_count = cur.execute("SELECT count(*) FROM patent_fts;").fetchone()[0]
        if total_docs <= 0 or total_docs != unique_pubs or fts_count != total_docs:
            raise RuntimeError(
                f"Catalog consistency failed: docs={total_docs}, unique_pubs={unique_pubs}, fts={fts_count}"
            )

        ft_missing_sources = cur.execute(
            """
            SELECT count(*) FROM patent_documents d
            WHERE d.has_full_text = 1
              AND NOT EXISTS (
                SELECT 1 FROM patent_sources s
                WHERE s.publication_number = d.publication_number AND s.source_role = 'LOCAL_FULLTEXT'
              );
            """
        ).fetchone()[0]
        if ft_missing_sources > 0:
            raise RuntimeError(f"Catalog source consistency failed: {ft_missing_sources} FT docs lack LOCAL_FULLTEXT source.")

        fulltext_count = cur.execute("SELECT count(*) FROM patent_documents WHERE has_full_text = 1;").fetchone()[0]
        metadata_only_count = cur.execute("SELECT count(*) FROM patent_documents WHERE text_availability_status = 'METADATA_ONLY';").fetchone()[0]
        desc_only_count = cur.execute("SELECT count(*) FROM patent_documents WHERE text_availability_status = 'DESCRIPTION_AVAILABLE';").fetchone()[0]
        claims_verified_count = cur.execute("SELECT count(*) FROM patent_documents WHERE text_availability_status = 'CLAIMS_AND_DESCRIPTION_VERIFIED';").fetchone()[0]
        total_cpcs = cur.execute("SELECT count(*) FROM patent_classifications WHERE classification_type = 'CPC';").fetchone()[0]
        total_ipcs = cur.execute("SELECT count(*) FROM patent_classifications WHERE classification_type = 'IPC';").fetchone()[0]
        total_tags = cur.execute("SELECT count(*) FROM patent_domain_tags;").fetchone()[0]
        total_sources = cur.execute("SELECT count(*) FROM patent_sources;").fetchone()[0]
        conflicts_count = cur.execute("SELECT count(*) FROM patent_identity_conflicts;").fetchone()[0]

        domain_breakdown = {}
        for d_id, c in cur.execute(
            "SELECT domain_id, count(*) FROM patent_domain_tags GROUP BY domain_id ORDER BY count(*) DESC;"
        ).fetchall():
            domain_breakdown[d_id] = c

        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()

    return {
        "integrity_chk": integrity_chk,
        "fk_violations_count": len(fk_violations),
        "total_docs": total_docs,
        "unique_pubs": unique_pubs,
        "unique_apps": unique_apps,
        "fulltext_count": fulltext_count,
        "metadata_only_count": metadata_only_count,
        "desc_only_count": desc_only_count,
        "claims_verified_count": claims_verified_count,
        "total_cpcs": total_cpcs,
        "total_ipcs": total_ipcs,
        "total_tags": total_tags,
        "total_sources": total_sources,
        "fts_count": fts_count,
        "identity_conflicts_count": conflicts_count,
        "domain_breakdown": domain_breakdown,
    }


def _cleanup_sqlite_bundle(path: Path) -> None:
    for sfx in ["", "-wal", "-shm"]:
        p = Path(str(path) + sfx)
        if p.exists():
            p.unlink()


def _safe_swap_sqlite_via_wal_lock(
    build_target: Path,
    live_db: Path,
    lock_timeout_seconds: float = 1.0,
) -> None:
    """
    Safely replaces live SQLite catalog using SQLite WAL checkpoint & Backup API without
    deleting live -wal/-shm files. Aborts cleanly if active readers/writers block WAL truncation
    or exclusive lock, preserving the working live database intact.
    """
    # Step 1: Ensure staging DB has clean WAL checkpoint before copying
    stg_chk = sqlite3.connect(str(build_target), timeout=lock_timeout_seconds)
    try:
        stg_chk.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        stg_chk.close()

    # Step 2: Inspect live DB lock/WAL state without touching -wal or -shm files on disk
    live_conn = sqlite3.connect(str(live_db), timeout=lock_timeout_seconds, isolation_level=None)
    pre_backup_path = live_db.with_name(f".{live_db.stem}.pre_swap_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.sqlite")
    try:
        try:
            busy, log_frames, checkpointed_frames = live_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"Safe SQLite rebuild halted: live WAL checkpoint blocked by active connection ({exc})."
            ) from exc

        if busy != 0 or (log_frames > 0 and checkpointed_frames < log_frames):
            raise RuntimeError(
                f"Safe SQLite rebuild halted: live WAL uncheckpointed/busy "
                f"(busy={busy}, log={log_frames}, checkpointed={checkpointed_frames})."
            )

        # Verify exclusive lock can be acquired cleanly (no active concurrent writer/locked reader)
        try:
            live_conn.execute("BEGIN EXCLUSIVE;")
            live_conn.execute("ROLLBACK;")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"Safe SQLite rebuild halted: exclusive lock could not be acquired ({exc})."
            ) from exc

        # Step 3: Snapshot working live catalog for rollback safety before page copy
        bak_conn = sqlite3.connect(str(pre_backup_path))
        try:
            live_conn.backup(bak_conn)
        finally:
            bak_conn.close()

        # Step 4: Atomically transfer validated staging DB pages via sqlite3.Connection.backup
        src_conn = sqlite3.connect(f"file:{build_target.resolve().as_posix()}?mode=ro", uri=True)
        try:
            src_conn.backup(live_conn)
            live_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception as swap_exc:
            # Roll back from pre-swap snapshot on any failure during backup transfer
            try:
                rb_conn = sqlite3.connect(f"file:{pre_backup_path.resolve().as_posix()}?mode=ro", uri=True)
                try:
                    rb_conn.backup(live_conn)
                    live_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                finally:
                    rb_conn.close()
            except Exception:
                pass
            raise RuntimeError(f"Safe SQLite backup swap failed; prior catalog preserved: {swap_exc}") from swap_exc
        finally:
            src_conn.close()
    finally:
        live_conn.close()
        _cleanup_sqlite_bundle(pre_backup_path)


def build_catalog(
    feather_path: Path = DEFAULT_FEATHER_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    batch_size: int = 2000,
    task_code: str = "PAT-0610-D01-R02",
    output_dir: Optional[Path] = None,
    local_corpus_paths: Optional[list[Path]] = None,
    rebuild: bool = False,
    project_root: Optional[Path] = None,
    lock_timeout_seconds: float = 1.0,
) -> dict:
    root = Path(project_root) if project_root else PROJECT_ROOT
    print(f"=== BUILDING PATENT METADATA & FULL-TEXT CATALOG ({task_code}) ===")
    print(f"Source Feather: {feather_path}")
    print(f"Target SQLite:  {db_path}")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    use_staging = bool(rebuild and db_path.exists())
    build_target = db_path.with_name(f".{db_path.stem}.staging_{ts_tag}.sqlite") if use_staging else db_path

    if use_staging:
        _cleanup_sqlite_bundle(build_target)

    try:
        adapter = HUPDAdapter(
            db_path=build_target,
            project_root=root,
            local_corpus_paths=local_corpus_paths,
        )
        result = adapter.ingest(
            feather_path=feather_path,
            batch_size=batch_size,
            sync_local_non_overlapping=True,
        )
        metrics = _validate_built_catalog(build_target)

        if use_staging:
            _safe_swap_sqlite_via_wal_lock(
                build_target=build_target,
                live_db=db_path,
                lock_timeout_seconds=lock_timeout_seconds,
            )
            metrics = _validate_built_catalog(db_path)
    finally:
        if use_staging:
            _cleanup_sqlite_bundle(build_target)

    db_size = db_path.stat().st_size
    out_dir = output_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "task_code": task_code,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "database_file": str(db_path.relative_to(root).as_posix()) if db_path.is_relative_to(root) else str(db_path),
        "database_size_bytes": db_size,
        "database_size_mb": round(db_size / (1024 * 1024), 2),
        "atomic_staging_swap": use_staging,
        "pragma_integrity_check": metrics["integrity_chk"],
        "pragma_foreign_key_violations": metrics["fk_violations_count"],
        "source_file": str(feather_path.relative_to(root).as_posix()) if feather_path.is_relative_to(root) else str(feather_path),
        "source_records_count": result["source_records_count"],
        "hupd_imported_count": result["imported_count"],
        "hupd_rejected_count": result["rejected_count"],
        "hupd_duplicate_count": result["duplicate_count"],
        "overlap_fulltext_linked_count": result["overlap_fulltext_count"],
        "overlap_claims_verified_count": result["overlap_claims_count"],
        "local_non_overlapping_inserted": result["local_non_overlapping_inserted"],
        "identity_conflicts_count": metrics["identity_conflicts_count"],
        "quarantined_local_records_count": result.get("quarantined_local_records_count", 0),
        "imported_documents_count": metrics["total_docs"],
        "unique_publication_numbers_count": metrics["unique_pubs"],
        "unique_application_numbers_count": metrics["unique_apps"],
        "has_full_text_count": metrics["fulltext_count"],
        "metadata_only_count": metrics["metadata_only_count"],
        "description_available_count": metrics["desc_only_count"],
        "claims_and_description_verified_count": metrics["claims_verified_count"],
        "total_cpc_classifications_count": metrics["total_cpcs"],
        "total_ipc_classifications_count": metrics["total_ipcs"],
        "total_domain_tags_count": metrics["total_tags"],
        "total_patent_sources_count": metrics["total_sources"],
        "fts_index_entries_count": metrics["fts_count"],
        "domain_distribution": metrics["domain_breakdown"],
        "ingestion_elapsed_seconds": result["elapsed_seconds"],
        "meets_minimum_25k_target": bool(metrics["total_docs"] >= 25000),
    }

    manifest_path = out_dir / f"{task_code}_catalog_import_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    dist_path = out_dir / f"{task_code}_domain_tags_distribution.json"
    dist_path.write_text(json.dumps(metrics["domain_breakdown"], indent=2, ensure_ascii=False), encoding="utf-8")

    schema_audit = {
        "task_code": task_code,
        "source_name": "HUPD: Harvard USPTO Patent Dataset (sample-jan-2016) + Local Verified Full-Text Corpora",
        "source_file": feather_path.name,
        "source_sha256": hashlib.sha256(feather_path.read_bytes()).hexdigest(),
        "total_source_rows": result["source_records_count"],
        "target_database_tables": [
            "patent_documents",
            "patent_sources",
            "patent_classifications",
            "patent_domain_tags",
            "patent_ingestion_runs",
            "patent_identity_conflicts",
            "patent_fts",
        ],
        "text_availability_contract": {
            "METADATA_ONLY": "Title, dates, CPC/IPC metadata only (no full description/claims).",
            "DESCRIPTION_AVAILABLE": "Verified abstract + description on disk; claims not present.",
            "CLAIMS_AND_DESCRIPTION_VERIFIED": "Verified abstract + description + sequential claims on disk.",
            "FULLTEXT_UNAVAILABLE": "Full text cannot be resolved.",
            "NEEDS_SOURCE_REVIEW": "Source requires manual inspection.",
            "SOURCE_IDENTITY_CONFLICT": "Publication/application/kind mismatch between sources; merge blocked.",
        },
    }
    schema_path = out_dir / f"{task_code}_source_schema_audit.json"
    schema_path.write_text(json.dumps(schema_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved import manifest to: {manifest_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build SQLite FTS5 patent catalog.")
    parser.add_argument("--feather-path", type=Path, default=DEFAULT_FEATHER_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--task-code", type=str, default="PAT-0610-D01")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    res = build_catalog(
        feather_path=args.feather_path,
        db_path=args.db_path,
        task_code=args.task_code,
        output_dir=args.output_dir,
        rebuild=args.rebuild,
    )
    print("\n=== CATALOG BUILD COMPLETE ===")
    print(f"Total Documents:        {res['imported_documents_count']:,}")
    print(f"Full-Text Count:        {res['has_full_text_count']:,} (Claims+Desc: {res['claims_and_description_verified_count']}, Desc-Only: {res['description_available_count']})")
    print(f"Metadata-Only Count:    {res['metadata_only_count']:,}")
    print(f"Database Size:          {res['database_size_mb']} MB")
    print(f"PRAGMA integrity_check: {res['pragma_integrity_check']}")
