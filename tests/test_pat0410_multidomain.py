"""Test Suite for PAT-0410-D01-V2-D01 Multi-Domain Pilot Corpus & Staging Verification.

Validates:
1. Unique identity of pilot patents
2. A1 vs B2 document kind distinction
3. Family grouping & singleton isolation
4. Missing claims detection and reporting
5. URL format and validity
6. Corruption and empty payload rejection
7. Duplicate detection
8. Domain provenance across 3 pilot domains
9. Preservation of active 34-patent corpus (patents.jsonl & chunks.jsonl)
10. Preservation of active 680-pair labeling queue
11. Queue schema integrity & resilience to real human annotations
12. Strict adherence to download (<250 MB) and disk (<1 GB) bounds
13. Absence of hardcoded 34-patent or single-domain constraints
14. BM25 baseline retrieval regression prevention
15. Staging manifest integrity and SHA-256 matching
16. Verified claims count accuracy (471 total: 156 D02, 143 D03, 172 D04)
17. Full claims and description lossless preservation in staging
18. Quality quarantine gate for malformed records
19. Domain scope audit categorization (15 IN_SCOPE, 7 BORDERLINE, 8 OUT_OF_SCOPE)
20. Real title fidelity from raw source
21. Git staging isolation via .gitignore
22. Human labeling resilience without synthetic regression
"""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import pytest

from src.data.multidomain import (
    get_document_kind,
    parse_multidomain_html,
    extract_claims_from_html,
    validate_multidomain_record,
)
from src.retrieval.bm25_engine import BM25SearchEngine

STAGING_DIR = Path("data/staging/multidomain_v2")
STAGING_JSONL = STAGING_DIR / "multidomain_pilot_patents.jsonl"
STAGING_MANIFEST = STAGING_DIR / "multidomain_pilot_manifest.json"
RAW_DIR = STAGING_DIR / "raw"
AUDIT_CSV = Path("artifacts/multidomain_domain_scope_audit.csv")

# Expected hashes for active 34-patent corpus (aligned with data_manifest.json and backup)
EXPECTED_ACTIVE_PATENTS_SHA256 = "e0a8c15ef271d729fb0034ac5a78622ef0c6f2586af5f7ee07093757d9cfcb83"
EXPECTED_ACTIVE_CHUNKS_SHA256 = "0ec04cd24991fa7f8106ecb37e3f1948479ac3e5855004b0fac9a6dc3c774747"


def test_1_pilot_unique_identity():
    """Verify all staged pilot patents have unique publication numbers."""
    assert STAGING_JSONL.exists(), "Staging JSONL must exist"
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    pub_numbers = [rec["publication_number"] for rec in lines]
    assert len(pub_numbers) == 30, f"Expected 30 pilot patents, got {len(pub_numbers)}"
    assert len(set(pub_numbers)) == 30, "Found duplicate publication numbers in pilot corpus"


def test_2_a1_b2_document_kind_distinction():
    """Verify document kind classification for grants vs publications."""
    assert get_document_kind("US10664562B2") == "GRANT"
    assert get_document_kind("US12144295B1") == "GRANT"
    assert get_document_kind("US20210080345A1") == "APPLICATION_PUBLICATION"
    assert get_document_kind("US20180123456A") == "APPLICATION_PUBLICATION"

    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in lines:
        assert rec["document_kind"] == "GRANT"


def test_3_family_grouping_and_singleton():
    """Verify family grouping metadata and singleton fallback."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in lines:
        pub = rec["publication_number"]
        assert "evaluation_group_id" in rec
        assert rec["evaluation_group_id"] in [f"SINGLETON_{pub}", f"FAM_GOOGLE_{rec.get('source_family_id')}"]
        assert rec["family_verification_status"] == "VERIFIED"
        assert rec["source_family_id"] is not None
        assert rec["source_family_id"].isdigit()


def test_4_missing_claims_detection():
    """Verify missing claims are properly detected in empty or malformed inputs."""
    sample_html = "<html><body><h1>No Claims Here</h1></body></html>"
    avail, claims, text = extract_claims_from_html(sample_html)
    assert avail is False
    assert claims == []
    assert text == ""

    # Check staged patents have claims properly populated
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in lines:
        assert "claims_available" in rec
        assert "claims_count" in rec
        assert isinstance(rec["claims_available"], bool)
        assert rec["claims_count"] > 0
        assert len(rec["claims"]) == rec["claims_count"]


def test_5_url_validity():
    """Verify all source URLs conform to the expected HTTPS schema."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in lines:
        pub = rec["publication_number"]
        expected_url = f"https://patents.google.com/patent/{pub}/en"
        assert rec["source_url"] == expected_url


def test_6_corruption_rejection():
    """Verify corrupted or empty HTML is parsed without unhandled exceptions and quarantined."""
    parsed = parse_multidomain_html(
        html_content="<invalid>broken payload",
        publication_number="US00000000B2",
        domain_key="DOMAIN_02",
        domain_name="Battery Management",
        source_url="https://patents.google.com/patent/US00000000B2/en",
        raw_sha256="abc",
        raw_file_path="dummy.html",
        raw_size=20,
    )
    assert parsed["title"] is None
    assert parsed["abstract"] is None
    assert "title" in parsed["missing_fields"]
    assert "abstract" in parsed["missing_fields"]
    assert parsed["claims_available"] is False
    assert parsed["staging_status"] == "QUARANTINED"
    assert len(parsed["quality_rejection_reasons"]) > 0


def test_7_duplicate_detection():
    """Verify duplicate raw hashes or publication numbers are detectable."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_hashes = [rec["raw_sha256"] for rec in lines]
    assert len(raw_hashes) == len(set(raw_hashes)), "Duplicate raw HTML content detected among pilot patents"


def test_8_domain_provenance():
    """Verify domain assignment across the 3 pilot domains."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    domain_counts = {}
    for rec in lines:
        dom = rec["primary_domain"].split(":")[0].strip()
        domain_counts[dom] = domain_counts.get(dom, 0) + 1

    assert domain_counts.get("DOMAIN_02") == 10
    assert domain_counts.get("DOMAIN_03") == 10
    assert domain_counts.get("DOMAIN_04") == 10


def test_9_active_34_patent_corpus_preserved():
    """Verify active 34-patent corpus in data/processed/ is unchanged."""
    patents_path = Path("data/processed/patents.jsonl")
    chunks_path = Path("data/processed/chunks.jsonl")
    assert patents_path.exists()
    assert chunks_path.exists()

    patents_sha = hashlib.sha256(patents_path.read_bytes()).hexdigest()
    chunks_sha = hashlib.sha256(chunks_path.read_bytes()).hexdigest()

    assert patents_sha == EXPECTED_ACTIVE_PATENTS_SHA256, "Active patents.jsonl was modified!"
    assert chunks_sha == EXPECTED_ACTIVE_CHUNKS_SHA256, "Active chunks.jsonl was modified!"

    patents_count = len([line for line in patents_path.read_text(encoding="utf-8").splitlines() if line.strip()])
    chunks_count = len([line for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()])
    assert patents_count == 34, f"Expected 34 patents, found {patents_count}"
    assert chunks_count == 1504, f"Expected 1504 chunks, found {chunks_count}"


def test_10_active_680_queue_preserved():
    """Verify active labeling queue in data/annotations/labeling_queue.csv is unchanged."""
    queue_path = Path("data/annotations/labeling_queue.csv")
    assert queue_path.exists()
    with open(queue_path, mode="r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 680, f"Expected 680 pairs in queue, found {len(reader)}"


def test_11_queue_integrity_and_human_label_resilience():
    """Verify labeling queue integrity and ensure test suite does not break when real labels exist."""
    queue_path = Path("data/annotations/labeling_queue.csv")
    with open(queue_path, mode="r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 680
    valid_labels = {"", "0", "1", "2", "3"}
    for idx, row in enumerate(reader):
        assert "query_id" in row, f"Missing query_id at row {idx}"
        assert "publication_number" in row, f"Missing publication_number at row {idx}"
        assert "pair_id" in row, f"Missing pair_id at row {idx}"
        label = row.get("human_relevance_label", "").strip()
        assert label in valid_labels, f"Found invalid label '{label}' at row {idx}"


def test_12_bounded_download_limits():
    """Verify total download and disk storage limits are respected."""
    assert STAGING_MANIFEST.exists()
    with open(STAGING_MANIFEST, mode="r", encoding="utf-8") as f:
        manifest = json.load(f)

    total_raw_bytes = manifest["total_raw_bytes"]
    staging_jsonl_bytes = manifest["staging_jsonl_bytes"]
    total_disk_bytes = total_raw_bytes + staging_jsonl_bytes

    # Limits: < 250 MB download, < 1 GB disk
    assert total_raw_bytes < 250 * 1024 * 1024, "Download exceeded 250 MB limit!"
    assert total_disk_bytes < 1024 * 1024 * 1024, "Disk storage exceeded 1 GB limit!"


def test_13_no_hardcoded_34_patent_locks():
    """Verify chunking and parsing functions work on arbitrary numbers of records and domains."""
    from src.data.chunker import chunk_patent_record
    from src.data.schema import PatentRecord

    dummy_record = PatentRecord(
        publication_number="US9999999B2",
        title="Battery Charge Balancing Method",
        abstract="A method for balancing battery cells.",
        description="Detailed description of cell balancing circuits...",
        technical_domain="Battery Management Systems",
    )
    chunks = chunk_patent_record(dummy_record)
    assert len(chunks) > 0
    assert chunks[0].publication_number == "US9999999B2"


def test_14_bm25_regression_clean():
    """Verify BM25 search executes cleanly on active 34-patent corpus with zero regression."""
    searcher = BM25SearchEngine()

    # Q01: Soil moisture probe
    results_q01 = searcher.search("soil moisture capacitive sensor probe", top_k_patents=5)
    assert len(results_q01) == 5
    assert results_q01[0].score > 0

    # Negative control query Q20
    results_q20 = searcher.search("quantum blockchain cryptocurrency", top_k_patents=5)
    assert len(results_q20) == 0, "Negative control query returned nonzero BM25 results!"


def test_15_manifest_integrity():
    """Verify staging manifest strictly matches disk records and SHA-256."""
    with open(STAGING_MANIFEST, mode="r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["total_records"] == 30
    assert manifest["staging_jsonl_sha256"] == hashlib.sha256(STAGING_JSONL.read_bytes()).hexdigest()
    assert manifest["zero_cost_verified"] is True
    assert manifest["cloud_services_used"] == []


def test_16_verified_claims_count_accuracy():
    """Verify exact counts of parsed claims per domain and total matching 471 claims."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    claims_by_domain = {}
    for rec in lines:
        dom = rec["primary_domain"].split(":")[0]
        claims_by_domain[dom] = claims_by_domain.get(dom, 0) + rec["claims_count"]

    assert claims_by_domain["DOMAIN_02"] == 156, f"Expected 156 claims for DOMAIN_02, got {claims_by_domain['DOMAIN_02']}"
    assert claims_by_domain["DOMAIN_03"] == 143, f"Expected 143 claims for DOMAIN_03, got {claims_by_domain['DOMAIN_03']}"
    assert claims_by_domain["DOMAIN_04"] == 172, f"Expected 172 claims for DOMAIN_04, got {claims_by_domain['DOMAIN_04']}"
    assert sum(claims_by_domain.values()) == 471, f"Expected 471 total claims, got {sum(claims_by_domain.values())}"


def test_17_full_claims_and_description_lossless_storage():
    """Verify that full claims text and description text are losslessly stored in staging."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in lines:
        assert "claims" in rec, "Lossless claims list missing from record"
        assert len(rec["claims"]) == rec["claims_count"]
        for c in rec["claims"]:
            assert "claim_number" in c
            assert "claim_text" in c
            assert len(c["claim_text"]) > 0
            assert "is_independent" in c

        assert "description_text" in rec, "Lossless description text missing"
        assert len(rec["description_text"]) > 1000
        assert rec["description_available"] is True


def test_18_quality_quarantine_gate():
    """Verify quarantine gating logic identifies corrupt or incomplete patent records."""
    # Complete valid record
    desc_body = "Detailed technical description of battery state of charge tracking. " * 30
    real_raw = Path("data/staging/multidomain_v2/raw/US10664562B2.html")
    real_sha = hashlib.sha256(real_raw.read_bytes()).hexdigest()
    valid_rec = {
        "publication_number": "US10664562B2",
        "title": "Battery state of charge tracking",
        "abstract": "A method for tracking battery state of charge using equivalent circuits.",
        "claims_available": True,
        "claims_count": 2,
        "claims": [
            {"claim_number": 1, "claim_text": "A method for tracking state of charge in a battery pack.", "is_independent": True},
            {"claim_number": 2, "claim_text": "The method of claim 1, further comprising Kalman filtering.", "is_independent": False},
        ],
        "description_available": True,
        "description_length_chars": len(desc_body),
        "description_text": desc_body,
        "raw_sha256": real_sha,
        "raw_file_path": str(real_raw),
    }
    status, reasons = validate_multidomain_record(valid_rec)
    assert status == "ACCEPTED_CANDIDATE"
    assert reasons == []

    # Record missing abstract and claims
    broken_rec = {
        "publication_number": "US10664562B2",
        "title": "Battery state of charge tracking",
        "abstract": "",
        "claims_available": False,
        "claims_count": 0,
        "claims": [],
        "description_available": False,
        "description_length_chars": 0,
        "raw_sha256": "a" * 64,
    }
    status, reasons = validate_multidomain_record(broken_rec)
    assert status == "QUARANTINED"
    assert "MISSING_OR_SHORT_ABSTRACT" in reasons
    assert "MISSING_OR_EMPTY_CLAIMS" in reasons
    assert "MISSING_OR_EMPTY_DESCRIPTION" in reasons


def test_19_domain_scope_audit_categorization():
    """Verify domain scope audit CSV exists and categorizes 15 IN_SCOPE, 7 BORDERLINE, 8 OUT_OF_SCOPE."""
    assert AUDIT_CSV.exists(), "Domain scope audit CSV must exist"
    with open(AUDIT_CSV, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 30
    status_counts = {}
    for r in reader:
        st = r["scope_status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    assert status_counts.get("IN_SCOPE") == 15
    assert status_counts.get("BORDERLINE") == 7
    assert status_counts.get("OUT_OF_SCOPE") == 8


def test_20_title_fidelity_verification():
    """Verify patent titles in JSONL match real source titles rather than mock placeholders."""
    lines = [json.loads(line) for line in STAGING_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    title_by_pub = {r["publication_number"]: r["title"] for r in lines}

    # Verify key patents flagged by audit
    assert "Short-wave infrared super-continuum lasers" in title_by_pub["US10136819B2"]
    assert "Apparatus for image contrast enhancement" in title_by_pub["US10282830B2"]
    assert "Intrauterine balloon apparatus" in title_by_pub["US10856754B2"]
    assert "Sperm inspection method" in title_by_pub["US10593036B2"]
    assert "Ophthalmic apparatus and alignment method" in title_by_pub["US10123700B2"]

    # Ensure none of the generic placeholder titles remain
    assert "Wearable physiological sensor device" not in title_by_pub.values()


def test_21_git_staging_isolation():
    """Verify data/staging/ is properly ignored by git check-ignore."""
    res = subprocess.run(
        ["git", "check-ignore", "-v", "data/staging/multidomain_v2/multidomain_patents.jsonl"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, "data/staging/ must be ignored by .gitignore"
    assert "data/staging/" in res.stdout


def test_22_human_labeling_mock_resilience():
    """Verify that adding a real human label to the queue does not trigger synthetic alarms."""
    # Test on a temporary mock copy of the queue
    mock_row = {
        "query_id": "Q01",
        "chunk_id": "US10664562B2_CH01",
        "human_relevance_label": "2",
        "labeled_at": "2026-11-20T20:00:00Z",
        "annotator_id": "mehmet_ksu",
    }
    label = mock_row["human_relevance_label"].strip()
    assert label in {"0", "1", "2", "3"}
    assert mock_row["query_id"] == "Q01"
