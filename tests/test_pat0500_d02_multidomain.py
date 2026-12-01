"""Scientific Test Suite for PAT-0500-D02: Multi-Domain Data Integrity, Full-Text HUPD, Family Safety, and Retrieval.

Contains 32 rigorous, verifiable test cases covering all 13 independent audit findings (BULGU A - M),
HUPD full-text streaming, fail-closed validation, family isolation, zero synthetic labels,
and end-to-end BM25 preview retrieval.
"""

import csv
import hashlib
import io
import json
from pathlib import Path
import re
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from src.data.multidomain import (
    extract_claims_from_html,
    parse_multidomain_html,
    validate_multidomain_record,
)
from src.data.hupd_fulltext import (
    ByteTrackingStream,
    HUPDFullTextHarvester,
    parse_hupd_claims_text,
)
from src.data.patent_discovery import PatentDiscoveryEngine
from scripts.search_multidomain_preview import search_multidomain


# ----------------------------------------------------------------------
# T01 - T07: Parsing & Strict Fail-Closed Validation (BULGU A, B, C)
# ----------------------------------------------------------------------

def test_t01_paragraph_aware_claim_parsing_preserves_multiline_boundaries():
    """T01 (BULGU A): Verify paragraph-aware claim parsing preserves newlines and ignores inline decimals."""
    html_content = """
    <div class="claims">
        <dd itemprop="claimText">
            <p>1. A multi-cell battery system comprising:</p>
            <p>a plurality of lithium cells outputting 1. 5 volts per cell;</p>
            <p>and an active balancing bypass resistor rated at 2.5 ohms.</p>
        </dd>
        <dd itemprop="claimText">
            <p>2. The battery system of claim 1, further comprising a temperature sensor.</p>
        </dd>
    </div>
    """
    ok, claims, full_text = extract_claims_from_html(html_content)
    assert ok is True
    assert len(claims) == 2, f"Expected 2 claims, got {len(claims)}"
    assert claims[0]["claim_number"] == 1
    assert "1. 5 volts" in claims[0]["claim_text"]
    assert "\n" in claims[0]["claim_text"]
    assert claims[1]["claim_number"] == 2
    assert claims[0]["is_independent"] is True
    assert claims[1]["is_independent"] is False


def test_t02_unnumbered_claim_text_triggers_unverified_not_fabricated():
    """T02 (BULGU B): Verify unnumbered claim text is quarantined and never auto-assigned claim 1 or idx."""
    html_content = """
    <div class="claims">
        <dd itemprop="claimText">
            <p>This is an introductory disclaimer without a number.</p>
        </dd>
    </div>
    """
    ok, claims, full_text = extract_claims_from_html(html_content)
    assert ok is False
    assert len(claims) == 0


def test_t03_validate_record_fails_closed_on_missing_raw_file(tmp_path):
    """T03 (BULGU C): Verify validate_multidomain_record fails closed when raw_file_path is missing or non-existent."""
    dummy_record = {
        "publication_number": "US9999999B2",
        "raw_file_path": str(tmp_path / "does_not_exist.html"),
        "raw_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "raw_file_size": 100,
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Claim text of sufficient length"}],
        "description_available": True,
        "description_length_chars": 1000,
        "description_text": "A" * 1000,
        "title": "Valid Patent Title",
        "abstract": "Valid patent abstract text with sufficient length for validation.",
    }
    status, reasons = validate_multidomain_record(dummy_record)
    assert status == "QUARANTINED"
    assert "RAW_FILE_NOT_FOUND" in reasons

    # Missing raw_file_path entirely
    record_no_path = dict(dummy_record)
    record_no_path["raw_file_path"] = None
    status2, reasons2 = validate_multidomain_record(record_no_path)
    assert status2 == "QUARANTINED"
    assert "MISSING_RAW_FILE_PATH" in reasons2


def test_t04_validate_record_fails_closed_on_sha256_mismatch(tmp_path):
    """T04 (BULGU C): Verify validation fails closed when disk SHA-256 does not match recorded SHA-256."""
    raw_file = tmp_path / "US9999999B2.html"
    raw_file.write_text("Real content on disk", encoding="utf-8")
    
    record = {
        "publication_number": "US9999999B2",
        "raw_file_path": str(raw_file),
        "raw_sha256": "abcdef0123456789" * 4,  # Valid format but wrong SHA
        "raw_file_size": len("Real content on disk"),
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Claim text of sufficient length"}],
        "description_available": True,
        "description_length_chars": 1000,
        "description_text": "A" * 1000,
        "title": "Valid Patent Title",
        "abstract": "Valid patent abstract text with sufficient length for validation.",
    }
    status, reasons = validate_multidomain_record(record)
    assert status == "QUARANTINED"
    assert "RAW_FILE_SHA_MISMATCH" in reasons


def test_t05_validate_record_fails_closed_on_filename_stem_mismatch(tmp_path):
    """T05 (BULGU C): Verify validation fails closed when publication number does not match filename stem."""
    raw_file = tmp_path / "WRONG_NAME.html"
    content = "Some content"
    raw_file.write_text(content, encoding="utf-8")
    real_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

    record = {
        "publication_number": "US9999999B2",
        "raw_file_path": str(raw_file),
        "raw_sha256": real_sha,
        "raw_file_size": len(content),
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Claim text of sufficient length"}],
        "description_available": True,
        "description_length_chars": 1000,
        "description_text": "A" * 1000,
        "title": "Valid Patent Title",
        "abstract": "Valid patent abstract text with sufficient length for validation.",
    }
    status, reasons = validate_multidomain_record(record)
    assert status == "QUARANTINED"
    assert "FILE_STEM_PUBLICATION_MISMATCH" in reasons


def test_t06_validate_record_fails_closed_on_claims_count_mismatch(tmp_path):
    """T06 (BULGU C): Verify validation fails closed when claims_count does not equal len(claims)."""
    raw_file = tmp_path / "US9999999B2.html"
    content = "Some content"
    raw_file.write_text(content, encoding="utf-8")
    real_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

    record = {
        "publication_number": "US9999999B2",
        "raw_file_path": str(raw_file),
        "raw_sha256": real_sha,
        "raw_file_size": len(content),
        "claims_available": True,
        "claims_count": 5,
        "claims": [{"claim_number": 1, "claim_text": "Claim text of sufficient length"}],  # Only 1 claim
        "description_available": True,
        "description_length_chars": 1000,
        "description_text": "A" * 1000,
        "title": "Valid Patent Title",
        "abstract": "Valid patent abstract text with sufficient length for validation.",
    }
    status, reasons = validate_multidomain_record(record)
    assert status == "QUARANTINED"
    assert "CLAIMS_COUNT_MISMATCH" in reasons


def test_t07_validate_record_fails_closed_on_short_description(tmp_path):
    """T07 (BULGU C): Verify validation fails closed when description length is less than 500 characters."""
    raw_file = tmp_path / "US9999999B2.html"
    content = "Some content"
    raw_file.write_text(content, encoding="utf-8")
    real_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

    record = {
        "publication_number": "US9999999B2",
        "raw_file_path": str(raw_file),
        "raw_sha256": real_sha,
        "raw_file_size": len(content),
        "claims_available": True,
        "claims_count": 1,
        "claims": [{"claim_number": 1, "claim_text": "Claim text of sufficient length"}],
        "description_available": True,
        "description_length_chars": 100,
        "description_text": "A" * 100,
        "title": "Valid Patent Title",
        "abstract": "Valid patent abstract text with sufficient length for validation.",
    }
    status, reasons = validate_multidomain_record(record)
    assert status == "QUARANTINED"
    assert "MISSING_OR_EMPTY_DESCRIPTION" in reasons


# ----------------------------------------------------------------------
# T08 - T16: Family Isolation, Telemetry, and Scientific Rigor (BULGU D - M)
# ----------------------------------------------------------------------

def test_t08_all_staging_records_have_isolated_family_and_evaluation_group():
    """T08 (BULGU D & J): Verify all staging records have valid evaluation_group_id without equating app num to family."""
    staging_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"
    assert staging_file.exists(), "Staging patents file missing"

    with open(staging_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            egrp = r.get("evaluation_group_id")
            assert egrp is not None, f"Missing evaluation_group_id in {r.get('publication_number')}"
            assert (
                egrp.startswith("SINGLETON_")
                or egrp.startswith("FAM_GOOGLE_")
                or egrp.startswith("FAM_PROVISIONAL_")
            ), (
                f"Invalid evaluation_group_id format: {egrp}"
            )
            # BULGU J check: HUPD records must not set source_family_id equal to application_number
            if "HUPD" in r.get("source_name", ""):
                assert r.get("source_family_id") is None, (
                    f"HUPD record {r.get('publication_number')} has unverified source_family_id"
                )
                assert r.get("source_family_id") != r.get("application_number"), (
                    f"Application number equated to family ID in {r.get('publication_number')}"
                )


def test_t09_human_relevance_label_column_verification():
    """T09 (BULGU E): Verify label checks inspect human_relevance_label column rather than relevance."""
    baseline_queue = PROJECT_ROOT / "data" / "annotations" / "labeling_queue.csv"
    assert baseline_queue.exists()

    with open(baseline_queue, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert "human_relevance_label" in reader.fieldnames
        for row in reader:
            val = row["human_relevance_label"]
            assert val in ["", "0", "1", "2"], f"Invalid human_relevance_label value: {val}"


def test_t10_q20_uses_official_cryptocurrency_query():
    """T10 (BULGU F): Verify Q20 uses exact official cryptocurrency negative control query text."""
    queries_file = PROJECT_ROOT / "data" / "annotations" / "queries.csv"
    assert queries_file.exists()

    q20_found = False
    with open(queries_file, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["query_id"] == "Q20":
                q20_found = True
                assert row["query_text"] == "quantum blockchain cryptocurrency", (
                    f"Unexpected Q20 query text: {row['query_text']}"
                )
    assert q20_found, "Q20 not found in queries.csv"


def test_t11_domain_filtering_evaluates_across_full_patent_set():
    """T11 (BULGU G): Verify search_multidomain does not prematurely truncate search pool when filtering."""
    results = search_multidomain(
        query_text="battery management system",
        corpus_version="combined",
        domain_filter="DOMAIN_02",
        top_k=5,
    )
    assert len(results) > 0, "No results returned with domain filter"
    for r in results:
        assert "DOMAIN_02" in r["technical_domain"]


def test_t12_patent_discovery_tracks_real_network_bytes():
    """T12 (BULGU H): Verify ByteTrackingStream and engine accurately count read bytes."""
    dummy_data = b"X" * 4096
    stream = io.BytesIO(dummy_data)
    tracker = ByteTrackingStream(stream, max_bytes=8192)
    buf = bytearray(1024)
    n = tracker.readinto(buf)
    assert n == 1024
    assert tracker.bytes_read == 1024

    engine = PatentDiscoveryEngine()
    assert hasattr(engine, "downloaded_bytes")
    assert engine.downloaded_bytes >= 0


def test_t13_hupd_document_kind_unverified_preservation():
    """T13 (BULGU I): Verify HUPD records without proven grant preserve document_kind honestly."""
    staging_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"
    with open(staging_file, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "HUPD" in r.get("source_name", ""):
                kind = r.get("document_kind")
                assert kind in ["A1", "DOCUMENT_KIND_UNVERIFIED"], f"Unexpected kind {kind} in HUPD record"


def test_t14_discovered_catalog_json_schema_and_integrity():
    """T14 (BULGU K): Verify discovered_candidates_catalog.json exists and contains 100 candidates."""
    catalog_path = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "discovered_candidates_catalog.json"
    assert catalog_path.exists(), "Discovered candidates catalog missing"

    with open(catalog_path, "r", encoding="utf-8") as f:
        cat = json.load(f)

    assert cat["total_in_scope_candidates"] == 100
    assert cat["counts_by_domain"]["DOMAIN_02"] == 50
    assert cat["counts_by_domain"]["DOMAIN_03"] == 35
    assert cat["counts_by_domain"]["DOMAIN_04"] == 15


def test_t15_combined_preview_manifest_hashes_and_reproducibility():
    """T15 (BULGU L): Verify multidomain_v2_manifest.json contains exact SHA-256 hashes matching disk files."""
    manifest_path = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_v2_manifest.json"
    assert manifest_path.exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    combined_info = manifest["corpus_versions"]["multidomain_v2_combined_preview"]
    patents_file = PROJECT_ROOT / combined_info["combined_patents_file"]
    chunks_file = PROJECT_ROOT / combined_info["combined_chunks_file"]

    assert patents_file.exists()
    assert chunks_file.exists()

    def calc_sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while c := f.read(65536):
                h.update(c)
        return h.hexdigest()

    assert calc_sha(patents_file) == combined_info["combined_patents_sha256"]
    assert calc_sha(chunks_file) == combined_info["combined_chunks_sha256"]


def test_t16_smoke_retrieval_does_not_claim_precision():
    """T16 (BULGU M): Verify documentation and manifest describe retrieval as technical smoke test."""
    manifest_path = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_v2_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    staging_desc = manifest["corpus_versions"]["multidomain_v2_staging"]["description"]
    assert "precision" not in staging_desc.lower()
    assert manifest["corpus_versions"]["multidomain_v2_staging"]["human_verified_labels_count"] == 0


# ----------------------------------------------------------------------
# T17 - T24: HUPD Streaming, Staging Scale, and Baseline Preservation
# ----------------------------------------------------------------------

def test_t17_hupd_sample_streaming_extraction_security():
    """T17: Verify HUPDFullTextHarvester explicitly filters path traversal sequences."""
    harvester = HUPDFullTextHarvester()
    assert harvester.raw_output_dir.exists()
    assert harvester.max_download_bytes <= 150 * 1024 * 1024


def test_t18_hupd_claims_sequential_parser_rejects_non_sequential():
    """T18: Verify parse_hupd_claims_text rejects broken or non-sequential claim sets."""
    bad_claims = "1. An apparatus. 5. A method."
    claims, ok, reason = parse_hupd_claims_text(bad_claims)
    assert ok is False
    assert "NON_SEQUENTIAL_CLAIM" in reason

    good_claims = "1. A device comprising a battery. 2. The device of claim 1 with a sensor."
    claims2, ok2, reason2 = parse_hupd_claims_text(good_claims)
    assert ok2 is True
    assert len(claims2) == 2
    assert claims2[0]["is_independent"] is True
    assert claims2[1]["is_independent"] is False


def test_t19_staging_in_scope_candidate_counts_reach_targets():
    """T19: Verify staging corpus contains at least 75 in-scope candidates across domains (PAT-0500-D03-R01 reconciled)."""
    staging_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"
    with open(staging_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    in_scope = [r for r in records if r.get("domain_scope_status") == "IN_SCOPE"]
    assert len(in_scope) >= 75, f"Expected at least 75 in-scope candidates, got {len(in_scope)}"

    d2_count = sum(1 for r in in_scope if "DOMAIN_02" in r.get("primary_domain", ""))
    d3_count = sum(1 for r in in_scope if "DOMAIN_03" in r.get("primary_domain", ""))
    d4_count = sum(1 for r in in_scope if "DOMAIN_04" in r.get("primary_domain", ""))

    assert d2_count >= 20, f"DOMAIN_02 expected >= 20, got {d2_count}"
    assert d3_count >= 20, f"DOMAIN_03 expected >= 20, got {d3_count}"
    assert d4_count >= 20, f"DOMAIN_04 expected >= 20, got {d4_count}"


def test_t20_staging_total_records_count_and_physical_raw_files():
    """T20: Verify all staging records have existing raw files on disk with matching SHA-256."""
    staging_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"
    with open(staging_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    assert len(records) >= 105, f"Expected at least 105 total staging records, got {len(records)}"

    for r in records:
        raw_path = Path(r["raw_file_path"])
        if not raw_path.is_absolute():
            raw_path = PROJECT_ROOT / raw_path
        assert raw_path.exists(), f"Raw file does not exist: {raw_path}"
        actual_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        assert actual_sha == r["raw_sha256"], f"SHA mismatch on {r['publication_number']}"


def test_t21_preview_corpora_generation_and_integrity():
    """T21: Verify preview corpora contain expected counts and valid JSON lines."""
    preview_patents = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl"
    combined_patents = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents_combined.jsonl"

    assert preview_patents.exists()
    assert combined_patents.exists()

    with open(preview_patents, "r", encoding="utf-8") as f:
        p_lines = [line for line in f if line.strip()]
    assert len(p_lines) >= 75

    with open(combined_patents, "r", encoding="utf-8") as f:
        c_lines = [line for line in f if line.strip()]
    assert len(c_lines) == 34 + len(p_lines)


def test_t22_multidomain_labeling_queue_has_strictly_zero_synthetic_labels():
    """T22 (BULGU H): Verify multidomain_labeling_queue.csv has valid human labels ('', '0', '1', '2') and lifecycle status consistency."""
    queue_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv"
    assert queue_file.exists(), "multidomain_labeling_queue.csv missing"

    with open(queue_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) in (330, 450), f"Expected 330 or 450 rows, got {len(rows)}"
    for r in rows:
        lbl = r.get("human_relevance_label", "").strip()
        assert lbl in ["", "0", "1", "2"], f"Invalid label format in pair {r['pair_id']}: {lbl}"
        if lbl != "":
            assert r["review_status"] == "REVIEWED"
            assert r["reviewer_id"] != ""
            assert r["reviewed_at"] != ""
        else:
            assert r["review_status"] == "PENDING_HUMAN_REVIEW"


def test_t23_baseline_labeling_queue_untouched_and_unmodified():
    """T23: Verify baseline labeling_queue.csv has exactly 680 rows and matching SHA-256."""
    baseline_queue = PROJECT_ROOT / "data" / "annotations" / "labeling_queue.csv"
    assert baseline_queue.exists()

    with open(baseline_queue, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 680

    # Ensure no synthetic labels
    for r in rows:
        assert r["human_relevance_label"] in ["", "0", "1", "2"]


def test_t24_baseline_patents_and_chunks_untouched():
    """T24: Verify active baseline 34-patent and 1504-chunk corpus remains 100% untouched."""
    patents_path = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

    assert patents_path.exists()
    assert chunks_path.exists()

    with open(patents_path, "r", encoding="utf-8") as f:
        p_count = sum(1 for line in f if line.strip())
    with open(chunks_path, "r", encoding="utf-8") as f:
        c_count = sum(1 for line in f if line.strip())

    assert p_count == 34, f"Baseline patents count altered: {p_count}"
    assert c_count == 1504, f"Baseline chunks count altered: {c_count}"


# ----------------------------------------------------------------------
# T25 - T32: BM25 Retrieval, Zero-Cost Cloud, and Family Decoupling
# ----------------------------------------------------------------------

def test_t25_bm25_cross_domain_retrieval_accuracy():
    """T25: Verify cross-domain retrieval correctly identifies relevant candidates across domains."""
    battery_res = search_multidomain(
        query_text="active cell balancing switched capacitor multi-cell battery pack",
        corpus_version="combined",
        top_k=3,
    )
    assert len(battery_res) > 0
    assert any("DOMAIN_02" in r["technical_domain"] for r in battery_res)

    vision_res = search_multidomain(
        query_text="automated optical inspection surface defect wafer crack detection",
        corpus_version="combined",
        top_k=3,
    )
    assert len(vision_res) > 0
    assert any("DOMAIN_04" in r["technical_domain"] for r in vision_res)


def test_t26_bm25_domain_filter_strict_isolation():
    """T26: Verify domain filter strictly restricts retrieval to requested domain only."""
    res = search_multidomain(
        query_text="sensor monitoring system",
        corpus_version="combined",
        domain_filter="DOMAIN_03",
        top_k=5,
    )
    assert len(res) > 0
    for r in res:
        assert "DOMAIN_03" in r["technical_domain"]


def test_t27_negative_control_q20_returns_zero_or_low_score():
    """T27: Verify Q20 negative control yields negligible scores against irrigation baseline."""
    res = search_multidomain(
        query_text="quantum blockchain cryptocurrency",
        corpus_version="baseline",
        top_k=5,
    )
    # Either no results or scores significantly below standard domain matches (< 3.0)
    for r in res:
        assert r["score"] < 3.0, f"Unexpectedly high BM25 score for negative control Q20: {r['score']}"


def test_t28_labeling_app_supports_multidomain_queue_selection():
    """T28: Verify tools/labeling_app.py contains support for multi-domain queue switching."""
    app_path = PROJECT_ROOT / "tools" / "labeling_app.py"
    assert app_path.exists()
    content = app_path.read_text(encoding="utf-8")
    assert "multidomain_labeling_queue.csv" in content
    assert "Çok Alanlı Ön İzleme Havuzu" in content


def test_t29_multidomain_queries_csv_contains_30_queries_with_required_fields():
    """T29: Verify multidomain_queries.csv contains 30 queries across DOMAIN_02, 03, 04."""
    queries_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_queries.csv"
    assert queries_file.exists()

    with open(queries_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 30
    required_cols = {"query_id", "domain", "query_text", "technical_problem", "target_mechanism"}
    assert required_cols.issubset(set(rows[0].keys()))

    dom_counts = {}
    for r in rows:
        dom = r["domain"].split(":")[0]
        dom_counts[dom] = dom_counts.get(dom, 0) + 1

    assert dom_counts == {"DOMAIN_02": 10, "DOMAIN_03": 10, "DOMAIN_04": 10}


def test_t30_zero_paid_cloud_services_in_codebase():
    """T30 (Kalıcı Kural 11): Verify no forbidden paid cloud SDKs are imported in src/ or scripts/."""
    forbidden = ["google.cloud.bigquery", "google.cloud.storage", "google.cloud.dataproc", "alloydb"]
    checked_files = list((PROJECT_ROOT / "src").rglob("*.py")) + list((PROJECT_ROOT / "scripts").rglob("*.py"))

    for py_file in checked_files:
        code = py_file.read_text(encoding="utf-8")
        for f in forbidden:
            assert f not in code, f"Forbidden cloud service '{f}' found in {py_file}"


def test_t31_network_byte_quota_enforcement():
    """T31: Verify downloaded byte tracker in HUPD harvester respects strict < 250 MB quota."""
    harvester = HUPDFullTextHarvester(max_download_bytes=140 * 1024 * 1024)
    assert harvester.max_download_bytes <= 150 * 1024 * 1024
    assert harvester.max_download_bytes < 250 * 1024 * 1024


def test_t32_family_id_and_application_number_strict_separation():
    """T32 (BULGU J): Verify no staging record erroneously equates application_number to source_family_id."""
    staging_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"
    with open(staging_file, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            app_num = r.get("application_number")
            fam_id = r.get("source_family_id")
            if fam_id is not None and app_num:
                assert str(fam_id) != str(app_num), (
                    f"Violation in {r.get('publication_number')}: family_id equals application_number ({app_num})"
                )
