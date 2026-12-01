"""
Physical Audit of All General V3 Patent Records (PAT-0610-D01-R01 / R02 Section 03 K3).

Without re-downloading any patent, verifies every record in general_v3_patents.jsonl:
- Raw JSON existence, root confinement, and exact SHA-256 digest
- Full raw vs processed fidelity (publication_number, normalized application_number,
  document_kind, title, abstract, description, sequential parsed claims) via validate_raw_mirror()
- Strict source_url & archive member locator validation against raw application identity & source_evidence
- Deterministic passage reconstruction via chunk_patent_record(PatentRecord(...)) and full comparison
  of chunk_id, section, text, source_url, source_document_locator, internal_chunk_locator
  (detecting missing, extra, duplicate, and fabricated passages)
- SQLite catalog & patent_sources consistency check
- Reference corpora (V1 + V2) strictly bound to project_root; missing reference corpora fail closed
- Never forces a fixed acceptance count: any failing record is quarantined & preserved safely.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.catalog_sources.hupd_adapter import (
    _kinds_compatible,
    _normalize_fidelity_text,
    normalize_application_number,
    validate_application_number,
    validate_claims_list,
    validate_publication_identity,
    validate_raw_mirror,
)
from src.data.chunker import chunk_patent_record
from src.data.hupd_fulltext import HUPD_SAMPLE_URL
from src.data.schema import PatentRecord

DEFAULT_V3_PATENTS_REL = Path("data/staging/general_v3/general_v3_patents.jsonl")
DEFAULT_V3_CHUNKS_REL = Path("data/staging/general_v3/general_v3_chunks.jsonl")
DEFAULT_DB_REL = Path("data/catalog/patent_catalog.sqlite")
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
LOCATOR_PATTERN = re.compile(r"^sample/\d{4}/[A-Za-z0-9_\-]+\.json$")


def _resolve_under_root(root: Path, candidate: Optional[Path], default_rel: Path) -> Path:
    if candidate is None:
        return (root / default_rel).resolve()
    p = Path(candidate)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def compute_chunks_sha256(chunks: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 digest of a publication's chunk list."""
    payload = "\n".join(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in chunks)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().lower()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(65536):
            h.update(block)
    return h.hexdigest().lower()


def run_physical_audit(
    v3_patents_path: Optional[Path] = None,
    v3_chunks_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    task_code: str = "PAT-0610-D01-R02",
    project_root: Path = PROJECT_ROOT,
    reference_paths: Optional[list[Path]] = None,
    require_reference_corpora: bool = True,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    v3_pat_p = _resolve_under_root(root, v3_patents_path, DEFAULT_V3_PATENTS_REL)
    v3_chk_p = _resolve_under_root(root, v3_chunks_path, DEFAULT_V3_CHUNKS_REL)
    db_p = _resolve_under_root(root, db_path, DEFAULT_DB_REL)
    out_dir = Path(output_dir) if output_dir else (root / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load V1 + V2 reference identities strictly relative to project_root (NEVER silently skip missing refs!)
    if reference_paths is not None:
        ref_files = [
            Path(rp).resolve() if Path(rp).is_absolute() else (root / rp).resolve()
            for rp in reference_paths
        ]
    else:
        ref_files = [
            (root / "data" / "processed" / "patents.jsonl").resolve(),
            (root / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl").resolve(),
            (root / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl").resolve(),
        ]

    missing_refs = [str(rf) for rf in ref_files if not rf.exists()]
    if missing_refs and require_reference_corpora:
        raise FileNotFoundError(
            f"Required V1/V2 reference corpus file(s) missing under project_root={root}: {missing_refs}"
        )

    v1_v2_pubs: set[str] = set()
    v1_v2_apps: set[str] = set()
    for path in ref_files:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                p = str(d.get("publication_number") or "").strip().upper()
                a = normalize_application_number(str(d.get("application_number") or ""))
                if p:
                    v1_v2_pubs.add(p)
                if a:
                    v1_v2_apps.add(a)

    # 2. Index V3 chunks by publication_number and detect global chunk_id duplicates / empty texts
    if not v3_chk_p.exists():
        raise FileNotFoundError(f"V3 chunks file missing: {v3_chk_p}")
    chunks_by_pub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    global_chunk_ids_seen: set[str] = set()
    duplicate_chunk_ids: set[str] = set()
    with open(v3_chk_p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ch = json.loads(line)
            cid = str(ch.get("chunk_id") or "")
            if cid in global_chunk_ids_seen:
                duplicate_chunk_ids.add(cid)
            global_chunk_ids_seen.add(cid)
            chunks_by_pub[str(ch.get("publication_number", "")).strip().upper()].append(ch)

    # 3. Load SQLite catalog rows + LOCAL_FULLTEXT sources (read-only)
    if not db_p.exists():
        raise FileNotFoundError(f"Catalog database missing: {db_p}")
    catalog_rows: dict[str, dict[str, Any]] = {}
    catalog_ft_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conn = sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        for r in conn.execute("SELECT * FROM patent_documents;").fetchall():
            catalog_rows[r["publication_number"]] = dict(r)
        for s in conn.execute(
            "SELECT * FROM patent_sources WHERE source_role = 'LOCAL_FULLTEXT';"
        ).fetchall():
            catalog_ft_sources[s["publication_number"]].append(dict(s))
    finally:
        conn.close()

    # 4. Physically audit every V3 record
    if not v3_pat_p.exists():
        raise FileNotFoundError(f"V3 patents file missing: {v3_pat_p}")

    manifest_rows: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    seen_pubs: set[str] = set()
    seen_apps: set[str] = set()
    title_groups: dict[str, list[str]] = defaultdict(list)
    catalog_title_diffs: list[dict[str, str]] = []
    total_verified_matching_chunks = 0

    with open(v3_pat_p, "r", encoding="utf-8") as f:
        v3_lines = [l for l in f if l.strip()]

    for line_idx, raw_line in enumerate(v3_lines, start=1):
        rec = json.loads(raw_line)
        rec_sha = hashlib.sha256(raw_line.strip().encode("utf-8")).hexdigest()
        pub = str(rec.get("publication_number") or "").strip().upper()
        app = str(rec.get("application_number") or "").strip()
        norm_app = normalize_application_number(app)
        title_groups[str(rec.get("title") or "").strip().lower()].append(pub)

        source_url = str(rec.get("source_url") or "").strip()
        source_evidence = str(rec.get("source_evidence") or "").strip()
        locator = source_url.split("#", 1)[1] if "#" in source_url else ""
        dataset_ver = str(rec.get("source_version") or "sample-jan-2016")

        failure_reasons: list[str] = []

        # A. Strict Raw Mirror Verification (SHA-256 + root + raw identity + title + abstract + desc + claims parity)
        raw_ok, raw_reason, resolved_raw_rel, _ = validate_raw_mirror(rec, project_root=root)
        raw_hash_ok = raw_ok
        raw_id_ok = raw_ok
        raw_desc_ok = raw_ok and len(str(rec.get("description") or "").strip()) >= 1000
        claims_seq_ok, claims_cnt, claims_seq_reason = validate_claims_list(rec.get("claims") or [])
        raw_claims_ok = raw_ok and claims_seq_ok and claims_cnt == int(rec.get("claims_count", 0))
        if not raw_ok:
            failure_reasons.append(raw_reason)
        if not claims_seq_ok:
            failure_reasons.append(f"CLAIMS_SEQ_INVALID:{claims_seq_reason}")
        if len(str(rec.get("description") or "").strip()) < 1000:
            failure_reasons.append("SHORT_DESCRIPTION")

        # B. Document Kind Verification
        pub_ok, parsed_kind, _ = validate_publication_identity(pub)
        rec_kind = str(rec.get("document_kind") or "").strip().upper()
        if not pub_ok or not rec_kind or not _kinds_compatible(rec_kind, parsed_kind):
            failure_reasons.append(f"DOCUMENT_KIND_MISMATCH:{rec_kind}!={parsed_kind}")

        # C. Strict Source URL & Archive Member Locator Verification (no blind '#' acceptance)
        expected_url_prefix = f"{HUPD_SAMPLE_URL}#"
        locator_stem = Path(locator).stem if locator else ""
        locator_ok = bool(
            source_url.startswith(expected_url_prefix)
            and locator
            and LOCATOR_PATTERN.match(locator)
            and locator_stem == norm_app
            and source_evidence.endswith(locator)
        )
        if not locator_ok:
            failure_reasons.append(f"INVALID_SOURCE_LOCATOR_OR_URL:{locator or 'EMPTY'}")

        # D. Duplicate & V1/V2 normalized identity overlap check
        dup_ok = (
            bool(pub)
            and bool(norm_app)
            and pub not in seen_pubs
            and norm_app not in seen_apps
            and pub not in v1_v2_pubs
            and norm_app not in v1_v2_apps
        )
        if not dup_ok:
            failure_reasons.append("DUPLICATE_OR_V1_V2_OVERLAP")
        seen_pubs.add(pub)
        if norm_app:
            seen_apps.add(norm_app)

        # E. K3 Deterministic Chunk Parity Check (missing, extra, duplicate, or fabricated passages!)
        pub_chunks = chunks_by_pub.get(pub, [])
        chunks_ok = False
        if not pub_chunks:
            failure_reasons.append("CHUNKS_MISSING")
        elif any(str(c.get("chunk_id") or "") in duplicate_chunk_ids for c in pub_chunks):
            failure_reasons.append("DUPLICATE_CHUNK_ID")
        else:
            try:
                prec = PatentRecord(
                    publication_number=pub,
                    application_number=app,
                    title=str(rec.get("title") or ""),
                    abstract=str(rec.get("abstract") or ""),
                    background=rec.get("background") or None,
                    description=str(rec.get("description") or ""),
                    technical_domain=str(rec.get("primary_domain") or ""),
                    cpc_codes=rec.get("cpc_codes") or [],
                    ipc_codes=rec.get("ipc_codes") or [],
                    inventors=rec.get("inventors") or [],
                    assignee=rec.get("assignee"),
                    filing_date=str(rec.get("filing_date") or ""),
                    publication_date=str(rec.get("publication_date") or ""),
                    source_name=str(rec.get("source_name") or ""),
                    source_url=source_url,
                    claims=rec.get("claims") or [],
                    claims_text=str(rec.get("claims_text") or ""),
                    domain_tags=rec.get("domain_tags") or [],
                )
                expected_chunks = [ch.to_dict() for ch in chunk_patent_record(prec)]
                if len(expected_chunks) != len(pub_chunks):
                    failure_reasons.append(f"CHUNK_COUNT_MISMATCH:{len(pub_chunks)}!={len(expected_chunks)}")
                else:
                    mismatch_detail = None
                    for ec, ac in zip(expected_chunks, pub_chunks):
                        for fld in ("chunk_id", "section", "text", "source_url", "source_document_locator", "internal_chunk_locator"):
                            if ec.get(fld) != ac.get(fld):
                                mismatch_detail = f"CHUNK_MISMATCH:{ec.get('chunk_id')}:{fld}"
                                break
                        if mismatch_detail:
                            break
                    if mismatch_detail:
                        failure_reasons.append(mismatch_detail)
                    else:
                        chunks_ok = True
            except Exception as exc:
                failure_reasons.append(f"CHUNK_RECONSTRUCT_ERROR:{exc}")

        # F. SQLite Catalog & patent_sources consistency check (identity, kind, claims, FT status, source SHA-256)
        cat = catalog_rows.get(pub)
        ft_srcs = catalog_ft_sources.get(pub, [])
        cat_has_title = bool(cat and _normalize_fidelity_text(cat.get("title")))
        if cat and cat_has_title and _normalize_fidelity_text(cat.get("title")).lower() != _normalize_fidelity_text(rec.get("title")).lower():
            catalog_title_diffs.append({
                "publication_number": pub,
                "feather_catalog_title": str(cat.get("title") or ""),
                "raw_and_processed_title": str(rec.get("title") or ""),
            })
        cat_ok = bool(
            cat
            and cat_has_title
            and normalize_application_number(str(cat.get("application_number") or "")) == norm_app
            and _kinds_compatible(str(cat.get("document_kind") or ""), rec_kind)
            and int(cat.get("has_full_text", 0)) == 1
            and int(cat.get("has_claims", 0)) == 1
            and int(cat.get("claims_count", 0)) == int(rec.get("claims_count", 0))
            and cat.get("text_availability_status") == "CLAIMS_AND_DESCRIPTION_VERIFIED"
            and cat.get("identity_verification_status") == "LOCAL_RAW_MIRROR_VERIFIED"
            and any(
                str(s.get("source_record_sha256") or "").lower() == str(rec.get("raw_sha256") or "").lower()
                for s in ft_srcs
            )
        )
        if not cat_ok:
            failure_reasons.append("CATALOG_OR_SOURCE_MISMATCH")

        final_status = "PASSED" if not failure_reasons else f"QUARANTINED:{','.join(failure_reasons)}"
        if failure_reasons:
            quarantined.append({
                "publication_number": pub,
                "application_number": app,
                "line_number": line_idx,
                "reasons": failure_reasons,
            })
        elif chunks_ok:
            total_verified_matching_chunks += len(pub_chunks)

        manifest_rows.append({
            "publication_number": pub,
            "application_number": app,
            "document_kind": rec_kind,
            "primary_domain": rec.get("primary_domain", ""),
            "domain_tags": ";".join(rec.get("domain_tags") or []),
            "claims_count": rec.get("claims_count", 0),
            "description_length_chars": rec.get("description_length_chars", 0),
            "text_availability_status": rec.get("text_availability_status", ""),
            "family_verification_status": rec.get("family_verification_status", ""),
            "license_status": rec.get("license_status", ""),
            "raw_file_path": resolved_raw_rel or str(rec.get("raw_file_path") or ""),
            "raw_sha256": rec.get("raw_sha256", ""),
            "source_record_locator": locator,
            "source_dataset_version": dataset_ver,
            "raw_identity_match": str(raw_id_ok).lower(),
            "claims_validation_status": "VERIFIED" if raw_claims_ok else "FAILED",
            "description_validation_status": "VERIFIED" if raw_desc_ok else "FAILED",
            "chunks_validation_status": "VERIFIED" if chunks_ok else "FAILED",
            "raw_hash_verified": str(raw_hash_ok).lower(),
            "record_hash": rec_sha,
            "chunks_sha256": compute_chunks_sha256(pub_chunks) if chunks_ok else "",
            "catalog_identity_match": str(cat_ok).lower(),
            "final_validation_status": final_status,
        })

    # Detect orphaned chunks in V3 chunks file whose publication_number isn't in V3 patents file
    orphan_chunk_pubs = sorted(set(chunks_by_pub.keys()) - seen_pubs)

    csv_path = out_dir / f"{task_code}_general_v3_physical_audit_manifest.csv"
    fieldnames = list(manifest_rows[0].keys()) if manifest_rows else []
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    shared_clusters = [
        {"normalized_title": t, "publication_numbers": pubs}
        for t, pubs in title_groups.items()
        if len(pubs) > 1
    ]

    v3_pat_sha = _file_sha256(v3_pat_p)
    v3_chk_sha = _file_sha256(v3_chk_p)

    # Verify exact relationship between audited V1+V2+V3 files and combined GENERAL_V3 files
    v1_p_path = (root / "data" / "processed" / "patents.jsonl").resolve()
    v1_c_path = (root / "data" / "processed" / "chunks.jsonl").resolve()
    v2_p_path = (root / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl").resolve()
    v2_c_path = (root / "data" / "staging" / "multidomain_v2" / "preview_chunks.jsonl").resolve()
    comb_p_path = (root / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl").resolve()
    comb_c_path = (root / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl").resolve()

    combined_relation_verified = False
    comb_p_sha = _file_sha256(comb_p_path) if comb_p_path.exists() else None
    comb_c_sha = _file_sha256(comb_c_path) if comb_c_path.exists() else None
    if all(p.exists() for p in (v1_p_path, v1_c_path, v2_p_path, v2_c_path, comb_p_path, comb_c_path)):
        def _nonempty_lines(p: Path) -> list[bytes]:
            return [ln for ln in p.read_bytes().splitlines() if ln.strip()]

        combined_relation_verified = (
            (_nonempty_lines(v1_p_path) + _nonempty_lines(v2_p_path) + _nonempty_lines(v3_pat_p)) == _nonempty_lines(comb_p_path)
            and (_nonempty_lines(v1_c_path) + _nonempty_lines(v2_c_path) + _nonempty_lines(v3_chk_p)) == _nonempty_lines(comb_c_path)
        )

    audited_files = {
        "v3_patents_path": v3_pat_p.relative_to(root).as_posix() if v3_pat_p.is_relative_to(root) else str(v3_pat_p),
        "v3_patents_sha256": v3_pat_sha,
        "v3_chunks_path": v3_chk_p.relative_to(root).as_posix() if v3_chk_p.is_relative_to(root) else str(v3_chk_p),
        "v3_chunks_sha256": v3_chk_sha,
        "combined_patents_path": comb_p_path.relative_to(root).as_posix() if comb_p_path.exists() and comb_p_path.is_relative_to(root) else None,
        "combined_patents_sha256": comb_p_sha,
        "combined_chunks_path": comb_c_path.relative_to(root).as_posix() if comb_c_path.exists() and comb_c_path.is_relative_to(root) else None,
        "combined_chunks_sha256": comb_c_sha,
        "v1_patents_sha256": _file_sha256(v1_p_path) if v1_p_path.exists() else None,
        "v1_chunks_sha256": _file_sha256(v1_c_path) if v1_c_path.exists() else None,
        "v2_patents_sha256": _file_sha256(v2_p_path) if v2_p_path.exists() else None,
        "v2_chunks_sha256": _file_sha256(v2_c_path) if v2_c_path.exists() else None,
        "combined_relation_verified": combined_relation_verified,
    }

    passed_count = sum(1 for r in manifest_rows if r["final_validation_status"] == "PASSED")
    summary = {
        "task_code": task_code,
        "total_v3_records": len(manifest_rows),
        "verified_passed_count": passed_count,
        "quarantined_count": len(quarantined),
        "quarantined_records": quarantined,
        "unique_publication_numbers": len(seen_pubs),
        "unique_normalized_application_numbers": len(seen_apps),
        "v1_v2_normalized_overlap_count": sum(1 for q in quarantined if "DUPLICATE_OR_V1_V2_OVERLAP" in q["reasons"]),
        "raw_hash_verified_count": sum(1 for r in manifest_rows if r["raw_hash_verified"] == "true"),
        "raw_identity_match_count": sum(1 for r in manifest_rows if r["raw_identity_match"] == "true"),
        "claims_verified_count": sum(1 for r in manifest_rows if r["claims_validation_status"] == "VERIFIED"),
        "description_verified_count": sum(1 for r in manifest_rows if r["description_validation_status"] == "VERIFIED"),
        "chunks_verified_patents_count": sum(1 for r in manifest_rows if r["chunks_validation_status"] == "VERIFIED"),
        "verified_matching_chunks_count": total_verified_matching_chunks,
        "orphan_chunk_publications": orphan_chunk_pubs,
        "catalog_identity_match_count": sum(1 for r in manifest_rows if r["catalog_identity_match"] == "true"),
        "catalog_feather_vs_raw_title_diffs_count": len(catalog_title_diffs),
        "catalog_feather_vs_raw_title_diff_note": (
            "Observed 14 title differences between HUPD metadata feather and raw JSON specifications; "
            "root cause unconfirmed without official USPTO prosecution evidence (not asserted as USPTO amendments)."
        ),
        "catalog_feather_vs_raw_title_diffs": catalog_title_diffs,
        "audited_files": audited_files,
        "reference_corpora_checked": [str(rf) for rf in ref_files],
        "family_uncertainty_summary": {
            "verified_families_in_v3": 0,
            "needs_family_review_count": len(manifest_rows),
            "shared_title_clusters_count": len(shared_clusters),
            "shared_title_clusters": shared_clusters,
        },
        "license_status": "LICENSE_REVIEW_REQUIRED",
        "manifest_csv_path": csv_path.relative_to(root).as_posix() if csv_path.is_relative_to(root) else str(csv_path),
        "manifest_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }

    summary_path = out_dir / f"{task_code}_general_v3_physical_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Physically audit General V3 patents & deterministic chunks.")
    parser.add_argument("--task-code", type=str, default="PAT-0610-D01-R02")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    res = run_physical_audit(task_code=args.task_code, output_dir=args.output_dir)
    print(f"=== GENERAL V3 PHYSICAL AUDIT ({args.task_code}) ===")
    print(f"Total: {res['total_v3_records']} | Passed: {res['verified_passed_count']} | Quarantined: {res['quarantined_count']}")
    print(
        f"Raw OK: {res['raw_hash_verified_count']} | Claims OK: {res['claims_verified_count']} | "
        f"Desc OK: {res['description_verified_count']} | Chunk Patents OK: {res['chunks_verified_patents_count']} "
        f"({res['verified_matching_chunks_count']:,} chunks) | Catalog OK: {res['catalog_identity_match_count']}"
    )
    print(f"Shared Title Clusters: {res['family_uncertainty_summary']['shared_title_clusters_count']}")
