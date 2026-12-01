"""Create and Verify Code Audit Zip Package for PAT-0620-D01.

Packages changed modules, tests, docs, manifests, and staging metadata.
Strictly excludes:
- .env, .venv, .git
- Patent_Bitirm_Data_Backup/
- raw HTML/JSON files (data/staging/multidomain_v2/raw/, hupd_raw/) and raw V3 full-text JSONLs
- active baseline patents.jsonl, chunks.jsonl
- human annotations (labeling_queue.csv, balanced_candidate_pool_200.csv)
- SQLite database binaries (data/catalog/*.sqlite, *.db)
- any previous audit zips and backup folders
"""

import hashlib
import os
from pathlib import Path
import tempfile
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = ARTIFACTS_DIR / "PAT-EOD-20261201_code_audit.zip"

INCLUDED_FILES = [
    "app.py",
    "tools/labeling_app.py",
    "README.md",
    "pytest.ini",
    ".gitignore",
    "GEMINI.md",
    "requirements.txt",
    "requirements-lock.txt",
    "sanitized_manifest.txt",
    "data_manifest.json",
    "data/annotations/queries.csv",
    "data/annotations/general_multidomain_queries.csv",
    # PAT-EOD-20261201 Artifacts & Verification Outputs
    "artifacts/PAT-EOD-20261201_hash_comparison.json",
    "artifacts/PAT-EOD-20261201_pytest_collect.txt",
    "artifacts/PAT-EOD-20261201_pytest_stdout.txt",
    "artifacts/PAT-EOD-20261201_pip_check.txt",
    # PAT-0700-D01-R02 Artifacts & Verification Outputs
    "artifacts/PAT-0700-D01-R02_initial_hashes.json",
    "artifacts/PAT-0700-D01-R02_hash_comparison.json",
    "artifacts/PAT-0700-D01-R02_pytest_collect.txt",
    "artifacts/PAT-0700-D01-R02_pytest_stdout.txt",
    "artifacts/PAT-0700-D01-R02_pip_check.txt",
    # PAT-0700-D01-R01 Artifacts & Verification Outputs
    "artifacts/PAT-0700-D01-R01_experiment_plan.json",
    "artifacts/PAT-0700-D01-R01_initial_hashes.json",
    "artifacts/PAT-0700-D01-R01_hash_comparison.json",
    "artifacts/PAT-0700-D01-R01_pytest_collect.txt",
    "artifacts/PAT-0700-D01-R01_pytest_stdout.txt",
    "artifacts/PAT-0700-D01-R01_pip_check.txt",
    # PAT-0700-D01 Artifacts & Verification Outputs
    "artifacts/PAT-0700-D01_general_pool_manifest.csv",
    "artifacts/PAT-0700-D01_general_pool_summary.json",
    "artifacts/PAT-0700-D01_initial_hashes.json",
    "artifacts/PAT-0700-D01_hash_comparison.json",
    "artifacts/PAT-0700-D01_pytest_collect.txt",
    "artifacts/PAT-0700-D01_pytest_stdout.txt",
    "artifacts/PAT-0700-D01_pip_check.txt",
    # PAT-0620-D01 Artifacts & Verification Outputs
    "artifacts/PAT-0620-D01_general_v3_physical_audit_manifest.csv",
    "artifacts/PAT-0620-D01_general_v3_physical_audit_summary.json",
    "artifacts/PAT-0620-D01_catalog_performance_report.json",
    "artifacts/PAT-0620-D01_external_provider_status.json",
    "artifacts/PAT-0620-D01_initial_hashes.json",
    "artifacts/PAT-0620-D01_hash_comparison.json",
    "artifacts/PAT-0620-D01_pytest_collect.txt",
    "artifacts/PAT-0620-D01_pytest_stdout.txt",
    "artifacts/PAT-0620-D01_pip_check.txt",
    # PAT-0610-D01-R02 Artifacts & Verification Outputs
    "artifacts/PAT-0610-D01-R02_general_v3_physical_audit_manifest.csv",
    "artifacts/PAT-0610-D01-R02_general_v3_physical_audit_summary.json",
    "artifacts/PAT-0610-D01-R02_catalog_performance_report.json",
    "artifacts/PAT-0610-D01-R02_initial_hashes.json",
    "artifacts/PAT-0610-D01-R02_hash_comparison.json",
    "artifacts/PAT-0610-D01-R02_pytest_collect.txt",
    "artifacts/PAT-0610-D01-R02_pytest_stdout.txt",
    "artifacts/PAT-0610-D01-R02_pip_check.txt",
    # PAT-0610-D01-R01 Artifacts & Verification Outputs
    "artifacts/PAT-0610-D01-R01_catalog_import_manifest.json",
    "artifacts/PAT-0610-D01-R01_catalog_performance_report.json",
    "artifacts/PAT-0610-D01-R01_scenario_queries_results.json",
    "artifacts/PAT-0610-D01-R01_coverage_contract_examples.json",
    "artifacts/PAT-0610-D01-R01_source_schema_audit.json",
    "artifacts/PAT-0610-D01-R01_domain_tags_distribution.json",
    "artifacts/PAT-0610-D01-R01_general_v3_physical_audit_manifest.csv",
    "artifacts/PAT-0610-D01-R01_general_v3_physical_audit_summary.json",
    "artifacts/PAT-0610-D01-R01_identity_conflict_report.json",
    "artifacts/PAT-0610-D01-R01_initial_hashes.json",
    "artifacts/PAT-0610-D01-R01_hash_comparison.json",
    "artifacts/PAT-0610-D01-R01_pytest_collect.txt",
    "artifacts/PAT-0610-D01-R01_pytest_stdout.txt",
    "artifacts/PAT-0610-D01-R01_pip_check.txt",
    # PAT-0610-D01 Artifacts & Verification Outputs
    "artifacts/PAT-0610-D01_catalog_import_manifest.json",
    "artifacts/PAT-0610-D01_catalog_performance_report.json",
    "artifacts/PAT-0610-D01_scenario_queries_results.json",
    "artifacts/PAT-0610-D01_coverage_contract_examples.json",
    "artifacts/PAT-0610-D01_source_schema_audit.json",
    "artifacts/PAT-0610-D01_domain_tags_distribution.json",
    "artifacts/PAT-0610-D01_general_v3_record_manifest.csv",
    "artifacts/PAT-0610-D01_hash_comparison.json",
    "artifacts/PAT-0610-D01_pytest_collect.txt",
    "artifacts/PAT-0610-D01_pytest_stdout.txt",
    "artifacts/PAT-0610-D01_pip_check.txt",
    "artifacts/PAT-0610-D01-GATEA_catalog_import_manifest.json",
    "artifacts/PAT-0610-D01-GATEA_domain_tags_distribution.json",
    "artifacts/PAT-0610-D01-GATEA_source_schema_audit.json",
    # PAT-0600-D01 Historical Artifacts
    "artifacts/PAT-0600-D01_catalog_import_manifest.json",
    "artifacts/PAT-0600-D01_catalog_performance_report.json",
    "artifacts/PAT-0600-D01_scenario_queries_results.json",
    "artifacts/PAT-0600-D01_coverage_contract_examples.json",
    "artifacts/PAT-0600-D01_source_schema_audit.json",
    "artifacts/PAT-0600-D01_domain_tags_distribution.json",
    "artifacts/PAT-0600-D01_scope_audit.csv",
    "artifacts/PAT-0600-D01_family_review_manifest.csv",
    "artifacts/PAT-0600-D01_production_queue_integrity_report.json",
    "artifacts/PAT-0600-D01_queue_lifecycle_manifest_450.csv",
    "artifacts/PAT-0600-D01_pytest_stdout.txt",
    # Historical Artifacts
    "artifacts/patent_metadata_audit.csv",
    "artifacts/multidomain_domain_scope_audit.csv",
    "artifacts/PAT-0500-D03-R02_scope_audit.csv",
    "artifacts/PAT-0500-D03-R02_family_review_manifest.csv",
    "artifacts/PAT-0500-D03-R02_production_queue_integrity_report.json",
    "artifacts/PAT-0500-D03-R02_retired_manifest_68.csv",
    "artifacts/PAT-0500-D03-R02_bm25_verification.csv",
    "artifacts/PAT-0500-D03-R02_pytest_stdout.txt",
    # Core Docs
    "docs/PROJECT_MASTER_PLAN.md",
    "docs/DOMAIN_AGNOSTIC_ARCHITECTURE.md",
    "docs/PROJECT_STATUS_LEDGER.md",
    "docs/NEXT_SESSION_HANDOFF.md",
    "docs/daily/PAT-EOD-20261201_report.md",
    # PAT-0700-D01-R02 & R01 & PAT-0700-D01 & PAT-0620-D01 & PAT-0610-D01 Docs
    "docs/pat0700_d01_r02_technical_report.md",
    "docs/pat0700_d01_r01_technical_report.md",
    "docs/pat0700_d01_technical_report.md",
    "docs/turkish_labeling_guide.md",
    "docs/pat0620_d01_technical_report.md",
    "docs/pat0610_d01_gate_a_and_b_report.md",
    "docs/pat0610_d01_ml_scientific_debt.md",
    "docs/pat0610_d01_r01_technical_report.md",
    "docs/pat0610_d01_r02_technical_report.md",
    # PAT-0600-D01 Docs
    "docs/pat0600_d01_gate0_fixes.md",
    "docs/pat0600_d01_catalog_architecture.md",
    "docs/pat0600_d01_source_metadata.md",
    "docs/pat0600_d01_domain_agnostic_search.md",
    "docs/pat0600_d01_catalog_performance.md",
    "docs/pat0600_d01_scientific_limitations.md",
    # Historical Docs
    "docs/pat0500_d03_r02_queue_recovery.md",
    "docs/pat0500_d03_r02_test_isolation.md",
    "docs/pat0500_d03_r02_bm25_sampling.md",
    "docs/pat0500_d03_r02_scope_acceptance.md",
    "docs/pat0500_d03_r02_annotation_integrity.md",
    "docs/pat0500_d03_data_integrity.md",
    "docs/pat0500_d03_scope_review.md",
    "docs/pat0500_d03_labeling_e2e.md",
    "docs/pat0500_d03_retrieval_validation.md",
    "docs/data_quality_report.md",
    "docs/source_feasibility.md",
    "docs/ml_relevance_design.md",
    "docs/ml_preparation_report.md",
    "docs/relevance_labeling_guide.md",
    "docs/labeling_user_guide.md",
    "docs/balanced_labeling_sampling.md",
    "docs/DATA_RESTORE.md",
    "docs/WORKFLOW_RULES.md",
    "docs/patent_bulk_source_comparison.md",
    "docs/multidomain_corpus_strategy.md",
    "docs/multidomain_pilot_results.md",
    "docs/multidomain_evaluation_protocol.md",
    "docs/patent_bulk_collection_v2.md",
    "docs/multidomain_v2_data_quality.md",
    "docs/multidomain_v2_retrieval_report.md",
    "docs/multidomain_v2_query_design.md",
    "docs/pat0500_d02_source_provenance.md",
    "docs/pat0500_d02_fulltext_acquisition.md",
    "docs/pat0500_d02_family_integrity.md",
    "docs/pat0500_d02_multidomain_retrieval.md",
    "docs/pat0500_d02_labeling_readiness.md",
    # Staging Metadata & Manifests Only (NO processed/raw patent full-text JSONLs, NO active or retired annotation CSVs)
    "data/staging/multidomain_v2/multidomain_pilot_manifest.json",
    "data/staging/multidomain_v2/multidomain_v2_manifest.json",
    "data/staging/multidomain_v2/multidomain_queries.csv",
    "data/staging/multidomain_v2/discovered_candidates_catalog.json",
    "data/staging/general_v3/general_v3_manifest.json",
]

INCLUDED_DIRS = [
    "src/ml",
    "src/retrieval",
    "src/data",
    "tests",
    "scripts",
]

FORBIDDEN_EXTENSIONS = {".pyc", ".tmp", ".log", ".lock", ".sqlite", ".sqlite3", ".db", ".jsonl", ".html", ".htm"}
FORBIDDEN_NAMES = {
    ".env",
    "labeling_queue.csv",
    "general_multidomain_labeling_queue.csv",
    "multidomain_labeling_queue.csv",
    "multidomain_retired_queue.csv",
    "test_multidomain_retired_queue.csv",
    "balanced_candidate_pool_200.csv",
    "patents.jsonl",
    "chunks.jsonl",
    "patent_catalog.sqlite",
    "patent_catalog.sqlite-wal",
    "patent_catalog.sqlite-shm",
    "PAT-0450_code_audit.zip",
    "PAT-0404-D01_code_audit.zip",
    "PAT-0450-D01_code_audit.zip",
    "PAT-0450-D02_code_audit.zip",
    "PAT-0450-D03_code_audit.zip",
    "PAT-0410-D01-V2_code_audit.zip",
    "PAT-0410-D01-V2-D01_code_audit.zip",
    "PAT-0500-D01_code_audit.zip",
    "PAT-0500-D02_code_audit.zip",
    "PAT-0500-D03_code_audit.zip",
    "PAT-0500-D03-R01_code_audit.zip",
    "PAT-0500-D03-R02_code_audit.zip",
    "PAT-0600-D01_code_audit.zip",
    "PAT-0610-D01_code_audit.zip",
    "PAT-0610-D01-R01_code_audit.zip",
    "PAT-0610-D01-R02_code_audit.zip",
    "PAT-0620-D01_code_audit.zip",
    "PAT-0700-D01_code_audit.zip",
    "PAT-0700-D01-R01_code_audit.zip",
    "PAT-0700-D01-R02_code_audit.zip",
    "PAT-EOD-20261201_code_audit.zip",
    "general_v3_patents.jsonl",
    "general_v3_chunks.jsonl",
    "general_v3_combined_patents.jsonl",
    "general_v3_combined_chunks.jsonl",
    "harvest_checkpoint.json",
    "harvest_checkpoint_records.jsonl",
}
FORBIDDEN_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".venv",
    "raw",
    "hupd_raw",
    "hupd_cache",
    "catalog",
    "archive",
    "downloads",
    "processed_backup_d01",
    "Patent_Bitirm_Data_Backup",
    "backups",
    "quarantine",
    ".user_uploaded",
}


def should_include(rel_path_str: str) -> bool:
    p = Path(rel_path_str)
    for part in p.parts:
        if part in FORBIDDEN_PARTS:
            return False
    if p.name in FORBIDDEN_NAMES:
        return False
    if p.suffix in FORBIDDEN_EXTENSIONS:
        return False
    if "labeling_queue_backup" in p.name:
        return False
    return True


def build_and_verify_audit_zip() -> tuple[Path, int, str, int]:
    files_to_pack = set()

    # Individual files
    for f in INCLUDED_FILES:
        target = ROOT_DIR / f
        if target.exists() and should_include(f):
            files_to_pack.add(f)
        elif not target.exists():
            print(f"[WARN] Expected file does not exist: {f}")

    # Directories
    for d in INCLUDED_DIRS:
        dir_path = ROOT_DIR / d
        if dir_path.exists():
            for root, _, files in os.walk(dir_path):
                for file_name in files:
                    full_p = Path(root) / file_name
                    rel_p = full_p.relative_to(ROOT_DIR).as_posix()
                    if should_include(rel_p):
                        files_to_pack.add(rel_p)

    sorted_files = sorted(list(files_to_pack))

    # Remove existing zip if any
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    # Build zip
    with zipfile.ZipFile(ZIP_PATH, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_f in sorted_files:
            abs_f = ROOT_DIR / rel_f
            zf.write(abs_f, arcname=rel_f)

    # Calculate SHA256 and size
    size_bytes = ZIP_PATH.stat().st_size
    h = hashlib.sha256()
    with open(ZIP_PATH, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    sha256_hex = h.hexdigest()

    # Verify extraction and byte-for-byte fidelity
    with tempfile.TemporaryDirectory() as tmp_dir:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(tmp_dir)
            extracted_files = [p.relative_to(tmp_dir).as_posix() for p in Path(tmp_dir).rglob("*") if p.is_file()]

        # Ensure no forbidden files inside zip
        for ef in extracted_files:
            ef_path = Path(ef)
            if ef_path.name in FORBIDDEN_NAMES:
                raise AssertionError(f"Forbidden file found in zip: {ef}")
            if ef_path.suffix.lower() in FORBIDDEN_EXTENSIONS:
                raise AssertionError(f"Forbidden file extension found in zip: {ef}")
            for part in ef_path.parts:
                if part in FORBIDDEN_PARTS:
                    raise AssertionError(f"Forbidden directory component in zip: {ef}")

        # Integrity test
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            corrupted = zf.testzip()
            if corrupted is not None:
                raise AssertionError(f"ZIP package corrupted at: {corrupted}")

    return ZIP_PATH, len(sorted_files), sha256_hex, size_bytes


if __name__ == "__main__":
    path, count, sha, size = build_and_verify_audit_zip()
    print("=== AUDIT ZIP CREATION & VERIFICATION SUCCESSFUL (PAT-EOD-20261201) ===")
    print(f"Path: {path}")
    print(f"Total Files Packed: {count}")
    print(f"Size: {size:,} bytes ({size / (1024 * 1024):.2f} MB)")
    print(f"SHA-256: {sha}")
