"""
General V3 Full-Text Patent Acquisition & Quality Gate (PAT-0610-D01 Gate B).

Streams official HUPD sample archive (sample-jan-2016.tar.gz) with strict enforcement of:
- Network download budget strictly < 250 MB (hard cap 220 MB).
- New local disk growth strictly < 1 GB (hard cap 500 MB for raw+processed V3).
- Zero duplication against existing V1 (34) and V2 (105) corpora.
- Strict fail-closed quality gates (identity, sequential claims, description >= 1000 chars, raw SHA-256).
- Multi-label domain tagging (DOMAIN_05: 200, DOMAIN_06: 150, DOMAIN_07: 150) without double-counting.
- Honest license ('LICENSE_REVIEW_REQUIRED') and family ('NEEDS_FAMILY_REVIEW') provenance.
"""

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
import time
from typing import Any, Optional
import urllib.request

from src.data.catalog_sources.hupd_adapter import (
    TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
    normalize_application_number,
    validate_application_number,
    validate_claims_list,
    validate_publication_identity,
    validate_raw_mirror,
)
from src.data.chunker import chunk_patent_record
from src.data.domain_classifier import (
    DOMAIN_METADATA,
    classify_document,
    normalize_classification_for_comparison,
    parse_classification_codes,
)
from src.data.hupd_fulltext import ByteTrackingStream, HUPD_SAMPLE_URL, parse_hupd_claims_text
from src.data.multidomain import validate_multidomain_record
from src.data.schema import PatentRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
V1_PATENTS_PATH = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
V1_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
V2_STAGING_PATENTS_PATH = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"
V2_PREVIEW_PATENTS_PATH = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl"
V2_PREVIEW_CHUNKS_PATH = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_chunks.jsonl"

V3_DIR = PROJECT_ROOT / "data" / "staging" / "general_v3"
V3_RAW_DIR = V3_DIR / "hupd_raw"
V3_CHECKPOINT_PATH = V3_DIR / "harvest_checkpoint.json"
V3_PATENTS_PATH = V3_DIR / "general_v3_patents.jsonl"
V3_CHUNKS_PATH = V3_DIR / "general_v3_chunks.jsonl"
V3_COMBINED_PATENTS_PATH = V3_DIR / "general_v3_combined_patents.jsonl"
V3_COMBINED_CHUNKS_PATH = V3_DIR / "general_v3_combined_chunks.jsonl"
V3_MANIFEST_PATH = V3_DIR / "general_v3_manifest.json"
V3_SANITISED_IDS_PATH = PROJECT_ROOT / "artifacts" / "PAT-0610-D01_general_v3_record_manifest.csv"

DEFAULT_TARGETS = {
    "DOMAIN_05": 200,
    "DOMAIN_06": 150,
    "DOMAIN_07": 150,
}

# Strict non-overlapping domain classification rules for primary target bucket assignment
TARGET_KEYWORDS = {
    "DOMAIN_05": ["software", "source code", "compiler", "database", "vulnerability", "operating system", "cloud", "algorithm", "encryption", "application", "server", "program"],
    "DOMAIN_06": ["robot", "iot", "wireless", "network", "sensor", "actuator", "autonomous", "control", "controller", "telemetry", "drone", "servo"],
    "DOMAIN_07": ["spectroscop", "chromatograph", "chemical", "catalyst", "polymer", "nanoparticle", "reagent", "laboratory", "assay", "molecule", "synthesis", "detector"],
}


def load_existing_identities() -> tuple[set[str], set[str]]:
    """Loads all existing publication_numbers and application_numbers from V1 and V2."""
    pubs: set[str] = set()
    apps: set[str] = set()
    for p_path in [V1_PATENTS_PATH, V2_STAGING_PATENTS_PATH, V2_PREVIEW_PATENTS_PATH]:
        if not p_path.exists():
            continue
        with open(p_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                pub = str(d.get("publication_number", "")).strip().upper()
                app = str(d.get("application_number", "")).strip().upper()
                if pub:
                    pubs.add(pub)
                if app:
                    apps.add(app)
    return pubs, apps


def _choose_target_domain(
    raw_data: dict[str, Any],
    targets: dict[str, int],
    counts: dict[str, int],
) -> Optional[str]:
    """Selects primary unmet target domain using CPC rules + text keywords."""
    title = (raw_data.get("title") or "").strip()
    abstract = (raw_data.get("abstract") or "").strip()
    if len(title) < 5 or len(abstract) < 50:
        return None

    cpcs = parse_classification_codes(raw_data.get("cpc_labels"))
    main_cpcs = parse_classification_codes(raw_data.get("main_cpc_label"))
    for mc in reversed(main_cpcs):
        if mc not in cpcs:
            cpcs.insert(0, mc)
    if not cpcs:
        return None

    norm_cpcs = [normalize_classification_for_comparison(c) for c in cpcs]
    text_lower = f"{title} {abstract}".lower()

    # Check domains with largest remaining quota first to balance completion
    ordered_domains = sorted(
        targets.keys(),
        key=lambda d: targets[d] - counts.get(d, 0),
        reverse=True,
    )
    for dom_id in ordered_domains:
        if counts.get(dom_id, 0) >= targets[dom_id]:
            continue
        prefixes = [normalize_classification_for_comparison(p) for p in DOMAIN_METADATA[dom_id]["cpc_prefixes"]]
        cpc_hit = any(any(nc.startswith(pr) for pr in prefixes) for nc in norm_cpcs)
        if not cpc_hit:
            continue
        kws = TARGET_KEYWORDS[dom_id]
        if any(k in text_lower for k in kws):
            return dom_id
    return None


def _save_atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class GeneralV3Harvester:
    """Streams HUPD archive to acquire >= 500 unique full-text patents under strict budget & quality gates."""

    def __init__(
        self,
        max_download_bytes: int = 220 * 1024 * 1024,  # Strictly < 250 MB limit
        max_disk_bytes: int = 500 * 1024 * 1024,       # Strictly < 1 GB limit
        v3_dir: Optional[Path] = None,
        project_root: Optional[Path] = None,
        sanitised_csv_path: Optional[Path] = None,
        max_member_bytes: int = 10 * 1024 * 1024,
        checkpoint_interval: int = 50,
    ):
        self.max_download_bytes = max_download_bytes
        self.max_disk_bytes = max_disk_bytes
        self.max_member_bytes = max_member_bytes
        self.checkpoint_interval = checkpoint_interval
        self.project_root = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
        self.v3_dir = Path(v3_dir).resolve() if v3_dir else V3_DIR.resolve()
        self.raw_dir = self.v3_dir / "hupd_raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        # Instance-scoped output paths (NEVER mutate production/global paths when temporary v3_dir is passed)
        self.patents_path = self.v3_dir / "general_v3_patents.jsonl"
        self.chunks_path = self.v3_dir / "general_v3_chunks.jsonl"
        self.combined_patents_path = self.v3_dir / "general_v3_combined_patents.jsonl"
        self.combined_chunks_path = self.v3_dir / "general_v3_combined_chunks.jsonl"
        self.manifest_path = self.v3_dir / "general_v3_manifest.json"
        self.checkpoint_path = self.v3_dir / "harvest_checkpoint.json"
        self.checkpoint_records_path = self.v3_dir / "harvest_checkpoint_records.jsonl"
        if sanitised_csv_path is not None:
            self.sanitised_csv_path = Path(sanitised_csv_path)
        elif self.v3_dir == V3_DIR.resolve():
            self.sanitised_csv_path = PROJECT_ROOT / "artifacts" / "PAT-0610-D01-R01_general_v3_record_manifest.csv"
        else:
            self.sanitised_csv_path = self.v3_dir / "general_v3_record_manifest.csv"

        self.existing_pubs, self.existing_apps = load_existing_identities()

    def _write_checkpoint(
        self,
        accepted_records: list[dict[str, Any]],
        domain_counts: dict[str, int],
        cumulative_bytes_downloaded: int,
        disk_bytes_written: int,
        processed_tar_members: int,
        rejected_stats: Counter,
        archive_interrupted: bool,
        archive_error: Optional[str],
    ) -> None:
        tmp_recs = self.checkpoint_records_path.with_suffix(".tmp")
        with open(tmp_recs, "w", encoding="utf-8") as f:
            for rec in accepted_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_recs.replace(self.checkpoint_records_path)

        _save_atomic_json(
            self.checkpoint_path,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "accepted_count": len(accepted_records),
                "domain_counts": domain_counts,
                "cumulative_bytes_downloaded": cumulative_bytes_downloaded,
                "disk_bytes_written": disk_bytes_written,
                "processed_tar_members": processed_tar_members,
                "rejected_stats": dict(rejected_stats),
                "archive_interrupted": archive_interrupted,
                "archive_error": archive_error,
            },
        )

    def harvest(
        self,
        targets: Optional[dict[str, int]] = None,
        timeout: int = 60,
        stream_override: Optional[Any] = None,
    ) -> dict[str, Any]:
        target_counts = dict(targets or DEFAULT_TARGETS)
        domain_counts: dict[str, int] = {d: 0 for d in target_counts}
        accepted_records: list[dict[str, Any]] = []
        rejected_stats: Counter = Counter()

        seen_new_pubs: set[str] = set()
        seen_new_apps: set[str] = set()
        prior_downloaded_bytes = 0
        prior_processed_members = 0
        disk_bytes_written = 0

        if self.checkpoint_path.exists():
            try:
                ckpt_meta = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                prior_downloaded_bytes = int(ckpt_meta.get("cumulative_bytes_downloaded", ckpt_meta.get("bytes_downloaded", 0)) or 0)
                prior_processed_members = int(ckpt_meta.get("processed_tar_members", 0) or 0)
            except Exception:
                rejected_stats["CORRUPT_CHECKPOINT_META"] += 1

        # Resume & strictly re-validate cached/checkpointed records (raw SHA-256 + sequential claims + identity)
        resume_source = (
            self.checkpoint_records_path
            if self.checkpoint_records_path.exists()
            else (self.patents_path if self.patents_path.exists() else None)
        )
        if resume_source is not None:
            raw_root = self.v3_dir if (self.v3_dir != V3_DIR.resolve()) else self.project_root
            with open(resume_source, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        rejected_stats["RESUME_CORRUPT_JSON"] += 1
                        continue
                    pub = str(rec.get("publication_number", "")).strip().upper()
                    app = str(rec.get("application_number", "")).strip().upper()
                    norm_app = normalize_application_number(app)
                    if not validate_publication_identity(pub)[0] or not validate_application_number(app, pub):
                        rejected_stats["RESUME_INVALID_ID"] += 1
                        continue
                    if pub in self.existing_pubs or pub in seen_new_pubs or app in self.existing_apps or norm_app in seen_new_apps:
                        continue
                    claims_ok, _, _ = validate_claims_list(rec.get("claims") or [])
                    raw_ok, _, _, _ = validate_raw_mirror(rec, project_root=raw_root)
                    if not claims_ok or not raw_ok or len(str(rec.get("description") or "")) < 1000:
                        rejected_stats["RESUME_QUARANTINED"] += 1
                        continue
                    p_dom = str(rec.get("primary_domain") or "").split(":")[0].strip()
                    if p_dom in domain_counts and domain_counts[p_dom] < target_counts.get(p_dom, 0):
                        accepted_records.append(rec)
                        seen_new_pubs.add(pub)
                        seen_new_apps.add(norm_app)
                        domain_counts[p_dom] += 1
                        disk_bytes_written += int(rec.get("raw_file_size", 0))

        processed_tar_members = prior_processed_members

        if all(domain_counts[d] >= target_counts[d] for d in target_counts):
            print("All V3 targets already satisfied from re-validated local V3 cache.")
            return self._finalize(
                accepted_records,
                domain_counts,
                target_counts,
                prior_downloaded_bytes,
                disk_bytes_written,
                processed_tar_members,
                rejected_stats,
                from_cache=True,
                archive_interrupted=False,
                archive_error=None,
            )

        remaining_download_budget = max(0, self.max_download_bytes - prior_downloaded_bytes)
        if remaining_download_budget == 0:
            rejected_stats["CUMULATIVE_NETWORK_BUDGET_EXHAUSTED"] += 1
            return self._finalize(
                accepted_records,
                domain_counts,
                target_counts,
                prior_downloaded_bytes,
                disk_bytes_written,
                processed_tar_members,
                rejected_stats,
                from_cache=False,
                archive_interrupted=True,
                archive_error="Cumulative network budget exhausted before targets met.",
            )

        if stream_override is not None:
            resp = stream_override
        else:
            req = urllib.request.Request(
                HUPD_SAMPLE_URL,
                headers={
                    "User-Agent": "KSUBitirme-GeneralV3-Harvester/1.0 (Academic Research; Local-First Zero-Cost)",
                },
            )
            resp = urllib.request.urlopen(req, timeout=timeout)

        stream = ByteTrackingStream(resp, max_bytes=remaining_download_budget)
        archive_interrupted = False
        archive_error: Optional[str] = None
        eval_root = self.v3_dir if (self.v3_dir != V3_DIR.resolve()) else self.project_root

        try:
            with tarfile.open(mode="r|gz", fileobj=stream) as tar:
                for member in tar:
                    # Path traversal & file type & size safety
                    if ".." in member.name or member.name.startswith("/") or "\\" in member.name:
                        rejected_stats["PATH_TRAVERSAL_SKIPPED"] += 1
                        continue
                    if not member.isfile() or not member.name.endswith(".json"):
                        continue
                    if member.size > self.max_member_bytes:
                        rejected_stats["OVERSIZED_MEMBER_SKIPPED"] += 1
                        continue

                    processed_tar_members += 1
                    try:
                        extracted = tar.extractfile(member)
                        if not extracted:
                            continue
                        raw_bytes = extracted.read(self.max_member_bytes + 1)
                        if len(raw_bytes) > self.max_member_bytes:
                            rejected_stats["OVERSIZED_PAYLOAD_SKIPPED"] += 1
                            continue
                    except (tarfile.ReadError, EOFError, gzip.BadGzipFile, zlib.error if hasattr(__import__('builtins'), 'zlib') else OSError) as exc:
                        archive_interrupted = True
                        archive_error = f"Archive extract error: {exc}"
                        rejected_stats["ARCHIVE_CORRUPTION_OR_EOF"] += 1
                        break

                    # Account for both raw JSON and estimated serialized JSONL + chunk disk footprint
                    est_total_v3_disk = disk_bytes_written + len(raw_bytes) * 3
                    if est_total_v3_disk > self.max_disk_bytes:
                        rejected_stats["DISK_BUDGET_REACHED"] += 1
                        archive_interrupted = True
                        archive_error = "Disk budget cap reached before target completion."
                        break

                    try:
                        raw_data = json.loads(raw_bytes.decode("utf-8"))
                    except Exception:
                        rejected_stats["CORRUPT_JSON"] += 1
                        continue

                    target_dom = _choose_target_domain(raw_data, target_counts, domain_counts)
                    if not target_dom:
                        continue

                    raw_pub = str(raw_data.get("publication_number") or "").strip()
                    clean_pub = raw_pub.split("-")[0].strip().upper()
                    is_valid_pub, kind_code, jurisdiction = validate_publication_identity(clean_pub)
                    if not is_valid_pub:
                        rejected_stats["INVALID_PUB_ID"] += 1
                        continue

                    app_num = str(raw_data.get("application_number") or "").strip().upper()
                    if not validate_application_number(app_num, clean_pub):
                        rejected_stats["INVALID_APP_ID"] += 1
                        continue
                    norm_app = normalize_application_number(app_num)

                    # Deduplicate strictly against V1, V2, and current V3 batch
                    if (
                        clean_pub in self.existing_pubs
                        or clean_pub in seen_new_pubs
                        or app_num in self.existing_apps
                        or norm_app in seen_new_apps
                    ):
                        rejected_stats["DUPLICATE_EXISTING_OR_BATCH"] += 1
                        continue

                    # Claims validation (parse + strict sequential/non-stub validation)
                    raw_claims = raw_data.get("claims") or ""
                    claims, claims_ok, claims_reason = parse_hupd_claims_text(raw_claims)
                    seq_ok, _, seq_reason = validate_claims_list(claims) if claims_ok else (False, 0, claims_reason)
                    if not claims_ok or not seq_ok or len(claims) < 3:
                        rejected_stats[f"CLAIMS_REJECTED:{seq_reason[:24]}"] += 1
                        continue

                    # Description assembly
                    bg = (raw_data.get("background") or "").strip()
                    summary = (raw_data.get("summary") or "").strip()
                    full_desc = (raw_data.get("full_description") or "").strip()
                    description_text = "\n\n".join(p for p in [bg, summary, full_desc] if p)
                    if len(description_text) < 1000:
                        rejected_stats["SHORT_DESCRIPTION"] += 1
                        continue

                    # Atomic write of raw JSON
                    raw_filename = f"{clean_pub}.json"
                    raw_path = self.raw_dir / raw_filename
                    tmp_raw = raw_path.with_suffix(".tmp")
                    tmp_raw.write_bytes(raw_bytes)
                    tmp_raw.replace(raw_path)

                    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                    cpcs = parse_classification_codes(raw_data.get("cpc_labels"))
                    main_cpcs = parse_classification_codes(raw_data.get("main_cpc_label"))
                    for mc in reversed(main_cpcs):
                        if mc not in cpcs:
                            cpcs.insert(0, mc)
                    ipcs = parse_classification_codes(raw_data.get("ipcr_labels"))

                    title = (raw_data.get("title") or "").strip()
                    abstract = (raw_data.get("abstract") or "").strip()
                    multi_tags = classify_document(title=title, cpc_codes=cpcs, ipc_codes=ipcs, abstract=abstract)
                    tag_ids = [t["domain_id"] for t in multi_tags]
                    if target_dom not in tag_ids:
                        tag_ids.insert(0, target_dom)

                    inventors = [
                        f"{inv.get('first_name', '')} {inv.get('last_name', '')}".strip()
                        for inv in (raw_data.get("inventor_list") or [])
                        if isinstance(inv, dict)
                    ]

                    try:
                        rel_raw_path = raw_path.resolve().relative_to(eval_root).as_posix()
                    except ValueError:
                        rel_raw_path = f"hupd_raw/{raw_filename}"
                    dom_name = DOMAIN_METADATA[target_dom]["name"]

                    rec = {
                        "publication_number": clean_pub,
                        "application_number": app_num,
                        "document_kind": kind_code,
                        "jurisdiction": jurisdiction,
                        "title": title,
                        "abstract": abstract,
                        "background": bg,
                        "description": description_text,
                        "description_text": description_text,
                        "description_available": True,
                        "description_length_chars": len(description_text),
                        "claims_available": True,
                        "claims_count": len(claims),
                        "claims": claims,
                        "claims_text": raw_claims.strip(),
                        "cpc_codes": cpcs,
                        "ipc_codes": ipcs,
                        "inventors": inventors,
                        "assignee": None,
                        "filing_date": str(raw_data.get("filing_date") or ""),
                        "publication_date": str(raw_data.get("date_published") or ""),
                        "primary_domain": f"{target_dom}: {dom_name}",
                        "domain_tags": tag_ids,
                        "source_name": "HUPD: Harvard USPTO Patent Dataset (sample-jan-2016)",
                        "source_url": f"{HUPD_SAMPLE_URL}#{member.name}",
                        "source_version": "sample-jan-2016",
                        "license_status": "LICENSE_REVIEW_REQUIRED",
                        "download_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "raw_sha256": actual_sha,
                        "raw_file_path": rel_raw_path,
                        "raw_file_size": len(raw_bytes),
                        "text_availability_status": TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
                        "source_family_id": None,
                        "family_verification_status": "NEEDS_FAMILY_REVIEW",
                        "evaluation_group_id": f"SINGLETON_HUPD_V3_{clean_pub}",
                        "source_evidence": f"HUPD official sample tar.gz member {member.name}",
                    }

                    status, reasons = validate_multidomain_record(rec, project_root=eval_root)
                    if status != "ACCEPTED_CANDIDATE":
                        raw_path.unlink(missing_ok=True)
                        rejected_stats[f"GATE_FAILED:{','.join(reasons)}"] += 1
                        continue

                    accepted_records.append(rec)
                    seen_new_pubs.add(clean_pub)
                    seen_new_apps.add(norm_app)
                    domain_counts[target_dom] += 1
                    disk_bytes_written += len(raw_bytes)

                    if len(accepted_records) % self.checkpoint_interval == 0:
                        self._write_checkpoint(
                            accepted_records,
                            domain_counts,
                            prior_downloaded_bytes + stream.bytes_read,
                            disk_bytes_written,
                            processed_tar_members,
                            rejected_stats,
                            archive_interrupted=False,
                            archive_error=None,
                        )
                        print(f"[V3 Progress] Accepted: {len(accepted_records)} | Counts: {domain_counts} | Net: {(prior_downloaded_bytes + stream.bytes_read)/(1024*1024):.1f} MB")

                    if all(domain_counts[d] >= target_counts[d] for d in target_counts):
                        break
        except (tarfile.ReadError, EOFError, gzip.BadGzipFile, OSError) as exc:
            archive_interrupted = True
            archive_error = f"Stream interrupted or corrupt archive: {exc}"
            rejected_stats["STREAM_INTERRUPTED_OR_CORRUPT"] += 1
        finally:
            downloaded_bytes = prior_downloaded_bytes + stream.bytes_read
            if hasattr(resp, "close"):
                resp.close()
            self._write_checkpoint(
                accepted_records,
                domain_counts,
                downloaded_bytes,
                disk_bytes_written,
                processed_tar_members,
                rejected_stats,
                archive_interrupted=archive_interrupted,
                archive_error=archive_error,
            )

        return self._finalize(
            accepted_records,
            domain_counts,
            target_counts,
            downloaded_bytes,
            disk_bytes_written,
            processed_tar_members,
            rejected_stats,
            from_cache=False,
            archive_interrupted=archive_interrupted,
            archive_error=archive_error,
        )

    def _finalize(
        self,
        accepted_records: list[dict[str, Any]],
        domain_counts: dict[str, int],
        target_counts: dict[str, int],
        downloaded_bytes: int,
        disk_bytes_written: int,
        processed_tar_members: int,
        rejected_stats: Counter,
        from_cache: bool,
        archive_interrupted: bool = False,
        archive_error: Optional[str] = None,
    ) -> dict[str, Any]:
        # 1. Write instance patents jsonl atomically
        v3_pat_tmp = self.patents_path.with_suffix(".tmp")
        with open(v3_pat_tmp, "w", encoding="utf-8") as f:
            for r in accepted_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        v3_pat_tmp.replace(self.patents_path)

        # 2. Build claims-aware deterministic chunks for V3
        v3_chunks: list[dict[str, Any]] = []
        for r in accepted_records:
            prec = PatentRecord(
                publication_number=r["publication_number"],
                application_number=r["application_number"],
                title=r["title"],
                abstract=r["abstract"],
                background=r.get("background") or None,
                description=r["description"],
                technical_domain=r["primary_domain"],
                cpc_codes=r["cpc_codes"],
                ipc_codes=r["ipc_codes"],
                inventors=r["inventors"],
                assignee=r["assignee"],
                filing_date=r["filing_date"],
                publication_date=r["publication_date"],
                source_name=r["source_name"],
                source_url=r["source_url"],
                claims=r["claims"],
                claims_text=r["claims_text"],
                domain_tags=r["domain_tags"],
            )
            for ch in chunk_patent_record(prec):
                v3_chunks.append(ch.to_dict())

        v3_chk_tmp = self.chunks_path.with_suffix(".tmp")
        with open(v3_chk_tmp, "w", encoding="utf-8") as f:
            for ch in v3_chunks:
                f.write(json.dumps(ch, ensure_ascii=False) + "\n")
        v3_chk_tmp.replace(self.chunks_path)

        # 3. Build combined V3 corpus (V1 + V2 preview + instance V3) into instance paths
        combined_patents = []
        for src_p in [V1_PATENTS_PATH, V2_PREVIEW_PATENTS_PATH, self.patents_path]:
            if src_p.exists():
                for line in src_p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        combined_patents.append(json.loads(line))

        combined_chunks = []
        for src_c in [V1_CHUNKS_PATH, V2_PREVIEW_CHUNKS_PATH, self.chunks_path]:
            if src_c.exists():
                for line in src_c.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        combined_chunks.append(json.loads(line))

        c_pat_tmp = self.combined_patents_path.with_suffix(".tmp")
        with open(c_pat_tmp, "w", encoding="utf-8") as f:
            for r in combined_patents:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        c_pat_tmp.replace(self.combined_patents_path)

        c_chk_tmp = self.combined_chunks_path.with_suffix(".tmp")
        with open(c_chk_tmp, "w", encoding="utf-8") as f:
            for c in combined_chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        c_chk_tmp.replace(self.combined_chunks_path)

        # Measure true V3 directory disk footprint INCLUDING raw + processed + combined outputs
        total_v3_disk = sum(p.stat().st_size for p in self.v3_dir.rglob("*") if p.is_file())
        targets_met = all(domain_counts.get(d, 0) >= target_counts[d] for d in target_counts)
        run_status = "COMPLETED_SUCCESS" if (targets_met and not archive_interrupted) else "PARTIAL_INTERRUPTED"

        title_counter = Counter(r["title"].lower().strip() for r in accepted_records)
        shared_titles = sum(1 for _, cnt in title_counter.items() if cnt > 1)

        manifest = {
            "task_code": "PAT-0610-D01-R01",
            "corpus_version": "general_v3",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_status": run_status,
            "targets_met": targets_met,
            "archive_interrupted": archive_interrupted,
            "archive_error": archive_error,
            "from_local_v3_cache": from_cache,
            "source_name": "HUPD: Harvard USPTO Patent Dataset (sample-jan-2016)",
            "license_status": "LICENSE_REVIEW_REQUIRED",
            "license_note": "Conflicting metadata (CC BY-NC-SA 4.0 vs CC BY-SA 4.0); raw files excluded from audit ZIP.",
            "budget_report": {
                "network_downloaded_bytes": downloaded_bytes,
                "network_downloaded_mb": round(downloaded_bytes / (1024 * 1024), 2),
                "network_limit_mb": 250.0,
                "within_network_budget": downloaded_bytes < 250 * 1024 * 1024,
                "v3_total_disk_bytes": total_v3_disk,
                "v3_total_disk_mb": round(total_v3_disk / (1024 * 1024), 2),
                "disk_limit_mb": 1024.0,
                "within_disk_budget": total_v3_disk < 1024 * 1024 * 1024,
            },
            "targets": target_counts,
            "domain_counts_primary": domain_counts,
            "new_unique_patents_accepted": len(accepted_records),
            "new_v3_chunks_count": len(v3_chunks),
            "combined_v3_patents_count": len(combined_patents),
            "combined_v3_chunks_count": len(combined_chunks),
            "processed_tar_members": processed_tar_members,
            "rejected_stats": dict(rejected_stats),
            "family_uncertainty_report": {
                "verified_families_in_v3": 0,
                "needs_family_review_in_v3": len(accepted_records),
                "shared_title_clusters_detected": shared_titles,
                "note": "500+ publications do NOT represent 500 verified unique patent families.",
            },
            "files": {
                "general_v3_patents_sha256": hashlib.sha256(self.patents_path.read_bytes()).hexdigest(),
                "general_v3_chunks_sha256": hashlib.sha256(self.chunks_path.read_bytes()).hexdigest(),
                "general_v3_combined_patents_sha256": hashlib.sha256(self.combined_patents_path.read_bytes()).hexdigest(),
                "general_v3_combined_chunks_sha256": hashlib.sha256(self.combined_chunks_path.read_bytes()).hexdigest(),
            },
        }
        _save_atomic_json(self.manifest_path, manifest)

        import csv
        self.sanitised_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.sanitised_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "publication_number",
                    "application_number",
                    "document_kind",
                    "primary_domain",
                    "domain_tags",
                    "claims_count",
                    "description_length_chars",
                    "text_availability_status",
                    "family_verification_status",
                    "license_status",
                    "raw_file_path",
                    "raw_sha256",
                ],
            )
            writer.writeheader()
            for r in accepted_records:
                writer.writerow({
                    "publication_number": r["publication_number"],
                    "application_number": r["application_number"],
                    "document_kind": r["document_kind"],
                    "primary_domain": r["primary_domain"],
                    "domain_tags": ";".join(r["domain_tags"]),
                    "claims_count": r["claims_count"],
                    "description_length_chars": r["description_length_chars"],
                    "text_availability_status": r["text_availability_status"],
                    "family_verification_status": r["family_verification_status"],
                    "license_status": r["license_status"],
                    "raw_file_path": r["raw_file_path"],
                    "raw_sha256": r["raw_sha256"],
                })

        return manifest
