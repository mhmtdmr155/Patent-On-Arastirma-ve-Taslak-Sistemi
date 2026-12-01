"""Comprehensive Acceptance and Verification Suite for PAT-0500-D01.

Validates all 5 audit findings (Gates 1 & 2):
1. Decimal-safe claim splitting
2. No silent 500-char truncation
3. Family grouping unification & leakage prevention
4. Hardened validate_multidomain_record quality gate
5. Decoupled test suite & dynamic manifest validation
6. Baseline V1 immutability & zero synthetic labels
7. Multi-domain preview BM25 Okapi retrieval across 4 domains
8. 30 draft technical queries structure and balance
"""

import csv
import hashlib
import json
from pathlib import Path
import pytest

from src.data.multidomain import (
    extract_claims_from_html,
    parse_multidomain_html,
    validate_multidomain_record,
)
from src.data.multidomain_preview import (
    MULTIDOMAIN_QUERIES_PATH,
    MULTIDOMAIN_V2_MANIFEST_PATH,
    PREVIEW_CHUNKS_PATH,
    PREVIEW_COMBINED_CHUNKS_PATH,
    PREVIEW_COMBINED_PATENTS_PATH,
    PREVIEW_PATENTS_PATH,
    STAGING_PATENTS_PATH,
)
from src.retrieval.bm25_engine import BM25SearchEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATENTS_PATH = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
BASELINE_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
LABELING_QUEUE_PATH = PROJECT_ROOT / "data" / "annotations" / "labeling_queue.csv"

# Immutable Baseline SHA-256 Hashes
BASELINE_PATENTS_SHA256 = "e0a8c15ef271d729fb0034ac5a78622ef0c6f2586af5f7ee07093757d9cfcb83"
BASELINE_CHUNKS_SHA256 = "0ec04cd24991fa7f8106ecb37e3f1948479ac3e5855004b0fac9a6dc3c774747"


# ====================================================================
# GATE 1: AUDIT FIXES VERIFICATION
# ====================================================================

def test_claim_parsing_decimal_numbers_safe():
    """Decimal numbers like '1. 5 volts' or '2. 1 ohms' must not split into separate claims."""
    raw_html = """
    <html><body>
    <section itemprop="claims">
      <div class="claim" num="1">
        1. A battery pack comprising a reference voltage of 1. 5 volts and a shunt resistor of 2. 1 ohms.
      </div>
      <div class="claim" num="2">
        2. The battery pack of claim 1, operating with 3. 14 percent efficiency.
      </div>
    </section></body></html>
    """
    avail, claims, full_text = extract_claims_from_html(raw_html)
    assert avail is True
    assert len(claims) == 2, f"Expected 2 claims, got {len(claims)}"
    assert claims[0]["claim_number"] == 1
    assert "1. 5 volts" in claims[0]["claim_text"]
    assert "2. 1 ohms" in claims[0]["claim_text"]
    assert claims[1]["claim_number"] == 2
    assert "3. 14 percent" in claims[1]["claim_text"]


def test_claim_parsing_structured_tags():
    """Extracts structured claim tags (<div class='claim'> or <dd itemprop='claimText'>)."""
    raw_html = """
    <html><body>
    <section itemprop="claims">
      <div class="claim" num="1">1. First claim apparatus.</div>
      <div class="claim" num="2">2. Second claim method.</div>
      <div class="claim" num="3">3. Third claim system.</div>
    </section>
    </body></html>
    """
    avail, claims, full_text = extract_claims_from_html(raw_html)
    assert avail is True
    assert len(claims) == 3
    assert [c["claim_number"] for c in claims] == [1, 2, 3]


def test_long_claim_no_silent_truncation():
    """Claims over 500 characters must NOT be truncated with [:500]."""
    long_body = "word " * 300  # ~1500 chars
    raw_html = f"""
    <html><body>
    <section itemprop="claims">
      <div class="claim" num="1">1. An ultra long claim containing {long_body} at the end.</div>
    </section>
    </body></html>
    """
    avail, claims, full_text = extract_claims_from_html(raw_html)
    assert avail is True
    assert len(claims) == 1
    assert len(claims[0]["claim_text"]) > 1000
    assert "at the end." in claims[0]["claim_text"]


def test_unparseable_claims_quarantined():
    """HTML with missing or corrupted claim structure returns available=False without text loss."""
    raw_html = "<html><body><section itemprop='claims'><p>Unformatted text without numbering</p></section></body></html>"
    avail, claims, full_text = extract_claims_from_html(raw_html)
    assert avail is False
    assert len(claims) == 0


def test_family_grouping_unification():
    """Records sharing source_family_id must be assigned identical evaluation_group_id."""
    raw_html = """
    <html>
      <meta name="DC.title" content="Test Battery Patent">
      <span itemprop="applicationNumber">US16/123456</span>
      <section itemprop="family"><h2>ID=54321</h2></section>
      <section itemprop="abstract"><p>Abstract text here for battery testing.</p></section>
      <section itemprop="claims"><div class="claim" num="1">1. Test claim.</div></section>
      <section itemprop="description"><p>""" + ("Long description paragraph for testing. " * 30) + """</p></section>
    </html>
    """
    rec_b2 = parse_multidomain_html(
        html_content=raw_html,
        publication_number="US10000001B2",
        domain_key="DOMAIN_02",
        domain_name="Battery Management Systems and Energy Storage",
        source_url="https://patents.google.com/patent/US10000001B2/en",
        raw_sha256="1234567890abcdef" * 4,
        raw_file_path="mock/path.html",
        raw_size=len(raw_html),
    )
    rec_a1 = parse_multidomain_html(
        html_content=raw_html,
        publication_number="US2020000001A1",
        domain_key="DOMAIN_02",
        domain_name="Battery Management Systems and Energy Storage",
        source_url="https://patents.google.com/patent/US2020000001A1/en",
        raw_sha256="1234567890abcdef" * 4,
        raw_file_path="mock/path.html",
        raw_size=len(raw_html),
    )
    assert rec_b2["source_family_id"] == "54321"
    assert rec_a1["source_family_id"] == "54321"
    assert rec_b2["evaluation_group_id"] == "FAM_GOOGLE_54321"
    assert rec_a1["evaluation_group_id"] == "FAM_GOOGLE_54321"
    assert rec_b2["evaluation_group_id"] == rec_a1["evaluation_group_id"]


def test_family_singleton_fallback():
    """Records without a source_family_id fallback to a deterministic singleton group."""
    raw_html = """
    <html>
      <meta name="DC.title" content="Solo Patent Without Family">
      <section itemprop="abstract"><p>Abstract text.</p></section>
      <section itemprop="claims"><div class="claim" num="1">1. Test claim.</div></section>
      <section itemprop="description"><p>""" + ("Long description paragraph. " * 30) + """</p></section>
    </html>
    """
    rec = parse_multidomain_html(
        html_content=raw_html,
        publication_number="US9999999B2",
        domain_key="DOMAIN_04",
        domain_name="Industrial Machine Vision and Automated Defect Detection",
        source_url="https://patents.google.com/patent/US9999999B2/en",
        raw_sha256="1234567890abcdef" * 4,
        raw_file_path="mock/path.html",
        raw_size=len(raw_html),
    )
    assert rec["source_family_id"] is None
    assert rec["evaluation_group_id"] == "SINGLETON_US9999999B2"


def test_quality_gate_claims_count_match():
    """validate_multidomain_record must quarantine when claims_count != len(claims)."""
    desc = "Valid long description text here. " * 30
    rec = {
        "publication_number": "US10123456B2",
        "title": "Valid Patent Title",
        "abstract": "Valid verbatim abstract text of sufficient length.",
        "claims_available": True,
        "claims_count": 2,
        "claims": [{"claim_number": 1, "claim_text": "Claim 1 text here."}],  # mismatch!
        "description_available": True,
        "description_length_chars": len(desc),
        "description_text": desc,
        "raw_sha256": "1234567890abcdef" * 4,
        "source_url": "https://patents.google.com/patent/US10123456B2/en",
    }
    status, reasons = validate_multidomain_record(rec)
    assert status == "QUARANTINED"
    assert "CLAIMS_COUNT_MISMATCH" in reasons


def test_quality_gate_unique_positive_claim_nums():
    """validate_multidomain_record must quarantine duplicate or non-positive claim numbers."""
    desc = "Valid long description text here. " * 30
    rec = {
        "publication_number": "US10123456B2",
        "title": "Valid Patent Title",
        "abstract": "Valid verbatim abstract text of sufficient length.",
        "claims_available": True,
        "claims_count": 2,
        "claims": [
            {"claim_number": 1, "claim_text": "Claim 1 text here."},
            {"claim_number": 1, "claim_text": "Duplicate claim 1 text."},
        ],
        "description_available": True,
        "description_length_chars": len(desc),
        "description_text": desc,
        "raw_sha256": "1234567890abcdef" * 4,
        "source_url": "https://patents.google.com/patent/US10123456B2/en",
    }
    status, reasons = validate_multidomain_record(rec)
    assert status == "QUARANTINED"
    assert "DUPLICATE_CLAIM_NUMBERS" in reasons


def test_quality_gate_description_min_length():
    """validate_multidomain_record must quarantine records with description < 500 characters."""
    short_desc = "Short description text."
    rec = {
        "publication_number": "US10123456B2",
        "title": "Valid Patent Title",
        "abstract": "Valid verbatim abstract text of sufficient length.",
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Valid claim 1 text."}],
        "description_available": True,
        "description_length_chars": len(short_desc),
        "description_text": short_desc,
        "raw_sha256": "1234567890abcdef" * 4,
        "source_url": "https://patents.google.com/patent/US10123456B2/en",
    }
    status, reasons = validate_multidomain_record(rec)
    assert status == "QUARANTINED"
    assert "MISSING_OR_EMPTY_DESCRIPTION" in reasons


def test_quality_gate_dummy_sha_rejected():
    """validate_multidomain_record must quarantine dummy placeholder SHA strings."""
    desc = "Valid long description text here. " * 30
    rec = {
        "publication_number": "US10123456B2",
        "title": "Valid Patent Title",
        "abstract": "Valid verbatim abstract text of sufficient length.",
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Valid claim 1 text."}],
        "description_available": True,
        "description_length_chars": len(desc),
        "description_text": desc,
        "raw_sha256": "0" * 64,  # dummy SHA!
        "source_url": "https://patents.google.com/patent/US10123456B2/en",
    }
    status, reasons = validate_multidomain_record(rec)
    assert status == "QUARANTINED"
    assert "DUMMY_RAW_SHA256_REJECTED" in reasons


def test_quality_gate_disk_sha_cross_check(tmp_path):
    """validate_multidomain_record cross-checks raw file content on disk against raw_sha256."""
    raw_file = tmp_path / "US10123456B2.html"
    raw_content = b"<html><body>Test patent content for disk byte check.</body></html>"
    raw_file.write_bytes(raw_content)
    real_sha = hashlib.sha256(raw_content).hexdigest()

    desc = "Valid long description text here. " * 30
    rec_good = {
        "publication_number": "US10123456B2",
        "title": "Valid Patent Title",
        "abstract": "Valid verbatim abstract text of sufficient length.",
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Valid claim 1 text."}],
        "description_available": True,
        "description_length_chars": len(desc),
        "description_text": desc,
        "raw_sha256": real_sha,
        "raw_file_path": str(raw_file),
        "source_url": "https://patents.google.com/patent/US10123456B2/en",
    }
    status, reasons = validate_multidomain_record(rec_good)
    assert status == "ACCEPTED_CANDIDATE", f"Expected valid, got: {reasons}"

    # Now tamper SHA
    rec_tampered = dict(rec_good)
    rec_tampered["raw_sha256"] = "1234567890abcdef" * 4
    status2, reasons2 = validate_multidomain_record(rec_tampered)
    assert status2 == "QUARANTINED"
    assert "RAW_FILE_SHA_MISMATCH" in reasons2


# ====================================================================
# GATE 2: MULTI-DOMAIN V2 CORPUS & RETRIEVAL VERIFICATION
# ====================================================================

def test_baseline_v1_corpus_untouched():
    """Baseline V1 files must remain 100% byte-identical and untouched."""
    assert BASELINE_PATENTS_PATH.exists()
    assert BASELINE_CHUNKS_PATH.exists()

    actual_pat_sha = hashlib.sha256(BASELINE_PATENTS_PATH.read_bytes()).hexdigest()
    actual_chk_sha = hashlib.sha256(BASELINE_CHUNKS_PATH.read_bytes()).hexdigest()

    assert actual_pat_sha == BASELINE_PATENTS_SHA256, "Baseline patents.jsonl was modified!"
    assert actual_chk_sha == BASELINE_CHUNKS_SHA256, "Baseline chunks.jsonl was modified!"


def test_baseline_labeling_queue_untouched():
    """Baseline labeling_queue.csv must have exactly 680 rows and valid human-lifecycle states (no synthetic labels)."""
    from src.ml.dataset import is_valid_iso_datetime

    assert LABELING_QUEUE_PATH.exists()
    with open(LABELING_QUEUE_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 680, f"Expected 680 pairs, found {len(reader)}"
    assert len({r["pair_id"] for r in reader}) == 680
    for row in reader:
        rel = str(row.get("human_relevance_label", "")).strip()
        assert rel in {"", "0", "1", "2"}, f"Unexpected label found in queue: {rel}"
        if rel in {"0", "1", "2"}:
            assert str(row.get("review_status", "")).strip() == "REVIEWED"
            assert str(row.get("reviewer_id", "")).strip() != ""
            assert is_valid_iso_datetime(str(row.get("reviewed_at", "")).strip())
        else:
            assert str(row.get("review_status", "")).strip() == "PENDING_HUMAN_REVIEW"


def test_multidomain_v2_manifest_validity():
    """Validates multidomain_v2_manifest.json structure, file paths, and counts."""
    assert MULTIDOMAIN_V2_MANIFEST_PATH.exists()
    with open(MULTIDOMAIN_V2_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["manifest_version"] in ["2.0.0", "2.1.0", "2.2.0", "2.3.0"]
    assert manifest["task_code"] in ["PAT-0500-D01", "PAT-0500-D02", "PAT-0500-D03", "PAT-0500-D03-R01"]
    cv = manifest["corpus_versions"]
    assert cv["baseline_v1"]["patents_count"] == 34
    assert cv["baseline_v1"]["chunks_count"] == 1504
    assert cv["multidomain_v2_staging"]["in_scope_candidate_patents_count"] >= 15
    assert cv["multidomain_v2_staging"]["human_verified_labels_count"] == 0
    assert cv["multidomain_v2_combined_preview"]["patents_count"] >= 49
    assert cv["multidomain_v2_combined_preview"]["chunks_count"] >= 2014


def test_multidomain_v2_pilot_preservation():
    """Asserts pilot records exist in staging with verified domain scopes."""
    assert STAGING_PATENTS_PATH.exists()
    records = []
    with open(STAGING_PATENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    assert len(records) >= 30, f"Expected at least 30 staging records, found {len(records)}"
    scopes = {r["publication_number"]: r["domain_scope_status"] for r in records}
    in_scopes = [k for k, v in scopes.items() if v == "IN_SCOPE"]
    borderlines = [k for k, v in scopes.items() if v == "BORDERLINE"]
    out_of_scopes = [k for k, v in scopes.items() if v == "OUT_OF_SCOPE"]

    assert len(in_scopes) >= 15
    assert len(borderlines) >= 7
    assert len(out_of_scopes) >= 8


def test_multidomain_v2_preview_patents_in_scope_only():
    """preview_patents.jsonl must strictly contain IN_SCOPE candidate patents."""
    assert PREVIEW_PATENTS_PATH.exists()
    records = []
    with open(PREVIEW_PATENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    assert len(records) >= 15
    for r in records:
        assert r["verification_status"] == "FULL_TEXT_VERIFIED"
        assert len(r["title"]) > 0
        assert len(r["abstract"]) > 0
        assert len(r["description"]) > 500


def test_multidomain_v2_preview_chunks_provenance():
    """preview_chunks.jsonl must have section-aware chunks with full provenance."""
    assert PREVIEW_CHUNKS_PATH.exists()
    chunks = []
    with open(PREVIEW_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    assert len(chunks) >= 510
    chunk_ids = set()
    for c in chunks:
        assert c["chunk_id"] not in chunk_ids, f"Duplicate chunk_id: {c['chunk_id']}"
        chunk_ids.add(c["chunk_id"])
        assert c["publication_number"].startswith("US")
        assert c["section"] in ["TITLE", "ABSTRACT", "BACKGROUND", "DESCRIPTION", "CLAIMS"]
        assert c["word_count"] > 0
        assert len(c["text"]) > 0
        assert "http" in c["source_url"]


def test_multidomain_v2_combined_corpus_uniqueness():
    """Combined preview corpus must have distinct patents and distinct chunks."""
    assert PREVIEW_COMBINED_PATENTS_PATH.exists()
    assert PREVIEW_COMBINED_CHUNKS_PATH.exists()

    pubs = set()
    with open(PREVIEW_COMBINED_PATENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                assert p["publication_number"] not in pubs, f"Duplicate pub: {p['publication_number']}"
                pubs.add(p["publication_number"])
    assert len(pubs) >= 49

    chunk_ids = set()
    with open(PREVIEW_COMBINED_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                assert c["chunk_id"] not in chunk_ids, f"Duplicate chunk: {c['chunk_id']}"
                chunk_ids.add(c["chunk_id"])
    assert len(chunk_ids) >= 2014


def test_draft_queries_csv_structure():
    """multidomain_queries.csv must exist, contain 30 rows, and follow schema."""
    assert MULTIDOMAIN_QUERIES_PATH.exists()
    with open(MULTIDOMAIN_QUERIES_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 30
    expected_fields = [
        "query_id", "domain", "query_text", "technical_problem",
        "target_mechanism", "difficulty_level", "creation_source", "review_status"
    ]
    for row in reader:
        for ef in expected_fields:
            assert ef in row, f"Missing field {ef}"
            assert len(row[ef].strip()) > 0, f"Empty field {ef} in row {row['query_id']}"


def test_draft_queries_domain_balance():
    """Exactly 10 queries per technical domain in multidomain_queries.csv."""
    with open(MULTIDOMAIN_QUERIES_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    domains = [r["domain"] for r in reader]
    assert domains.count("DOMAIN_02: Battery Management Systems and Energy Storage") == 10
    assert domains.count("DOMAIN_03: Wearable Health Sensors and Physiological Signal Monitoring") == 10
    assert domains.count("DOMAIN_04: Industrial Machine Vision and Automated Defect Detection") == 10


def test_draft_queries_status_draft():
    """All 30 queries must have review_status == 'DRAFT' and no fake ground truths."""
    with open(MULTIDOMAIN_QUERIES_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    for r in reader:
        assert r["review_status"] == "DRAFT"
        assert r["creation_source"] == "EXPERT_ENGINEERING_SYNTHESIS"


def test_bm25_preview_engine_domain02_retrieval():
    """Battery management query retrieves DOMAIN_02 candidate in Top-3 with positive score."""
    engine = BM25SearchEngine(
        chunks_path=PREVIEW_COMBINED_CHUNKS_PATH,
        patents_path=PREVIEW_COMBINED_PATENTS_PATH,
    )
    results = engine.search("battery cell balancing passive bypass resistor dissipation", top_k_patents=5)
    assert len(results) > 0
    top_hit = results[0]
    assert top_hit.publication_number in ["US6983212B2", "US9847656B2", "US9018907B2"]
    assert top_hit.score > 10.0


def test_bm25_preview_engine_domain03_retrieval():
    """Wearable pulse query retrieves DOMAIN_03 candidate in Top-3 with positive score."""
    engine = BM25SearchEngine(
        chunks_path=PREVIEW_COMBINED_CHUNKS_PATH,
        patents_path=PREVIEW_COMBINED_PATENTS_PATH,
    )
    results = engine.search("wearable photoplethysmography sensor pulse rate monitoring", top_k_patents=5)
    assert len(results) > 0
    top_hit = results[0]
    expected_d3 = ["US10646124B2", "US10485434B2", "US10912469B2", "US20160220122A1", "US20160213332A1"]
    assert any(r.publication_number in expected_d3 for r in results[:3])
    assert top_hit.score > 10.0


def test_bm25_preview_engine_domain04_retrieval():
    """Defect inspection query retrieves DOMAIN_04 candidate in Top-3 with positive score."""
    engine = BM25SearchEngine(
        chunks_path=PREVIEW_COMBINED_CHUNKS_PATH,
        patents_path=PREVIEW_COMBINED_PATENTS_PATH,
    )
    results = engine.search("semiconductor wafer surface defect inspection dark-field laser", top_k_patents=5)
    assert len(results) > 0
    top_hit = results[0]
    expected_d4 = ["US10068326B2", "US10311559B2", "US9953408B2", "US20160169815A1", "US20160245743A1"]
    assert any(r.publication_number in expected_d4 for r in results[:3])
    assert top_hit.score > 10.0


def test_bm25_preview_negative_control_q20():
    """Quantum cryptography negative control query must not match unrelated patents with high scores."""
    engine = BM25SearchEngine(
        chunks_path=PREVIEW_COMBINED_CHUNKS_PATH,
        patents_path=PREVIEW_COMBINED_PATENTS_PATH,
    )
    results = engine.search("quantum cryptographic key distribution entanglement satellite", top_k_patents=5)
    if results:
        # Top score must be substantially lower than domain-matched queries
        assert results[0].score < 15.0


def test_zero_synthetic_human_labels():
    """Verify zero synthetic human labels exist across all files."""
    assert LABELING_QUEUE_PATH.exists()
    with open(LABELING_QUEUE_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    for r in reader:
        label = r.get("human_relevance_label", r.get("relevance", "")).strip()
        assert label in ["", "0", "1", "2", "UNLABELLED"]

    with open(MULTIDOMAIN_V2_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["corpus_versions"]["multidomain_v2_staging"]["human_verified_labels_count"] == 0


def test_local_first_zero_cloud_cost():
    """Verify local-first operation without billable cloud imports."""
    from src.data import multidomain, multidomain_preview, patent_discovery
    for mod in [multidomain, multidomain_preview, patent_discovery]:
        mod_src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "google.cloud.bigquery" not in mod_src
        assert "google.cloud.storage" not in mod_src
        assert "pyspark" not in mod_src
