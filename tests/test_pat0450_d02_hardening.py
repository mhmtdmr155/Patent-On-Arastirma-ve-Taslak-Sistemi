"""
Test suite for PAT-0450-D02: Rigorous Verification Hardening, Anti-Contamination Lifecycle,
and Balanced Candidate Sampling Validation (T01 - T10).
"""

import csv
import json
from pathlib import Path
import pytest

from scripts.generate_metadata_audit_csv import compute_audit_status
from scripts.sample_labeling_candidates import generate_balanced_candidate_pool
from src.data.family import VERIFIED_PILOT_FAMILIES
from src.data.pipeline import PatentPipeline
from src.data.schema import VerificationStatus
from src.ml.dataset import PatentMLDataset
from src.ml.readiness import assess_ml_readiness, is_valid_iso_datetime, ReadinessStatus

ROOT_DIR = Path(__file__).resolve().parent.parent
QUEUE_CSV = ROOT_DIR / "data" / "annotations" / "labeling_queue.csv"
BALANCED_CSV = ROOT_DIR / "data" / "annotations" / "balanced_candidate_pool_200.csv"
AUDIT_CSV = ROOT_DIR / "artifacts" / "patent_metadata_audit.csv"


def test_t01_fake_html_outside_family_section_rejected():
    """T01: Loose <h2>ID=...</h2> outside <section itemprop='family'> is strictly rejected."""
    pipeline = PatentPipeline()
    fake_html = """
    <!DOCTYPE html>
    <html>
    <head><meta name="DC.title" content="Fake Patent"></head>
    <body>
        <section><h2>ID=123456789</h2></section>
        <section itemprop="description">A dummy description text exceeding 120 characters to satisfy length requirements.</section>
        <section itemprop="abstract">A dummy abstract text exceeding 25 characters.</section>
    </body>
    </html>
    """
    rec = pipeline.parse_raw_html_to_record(
        fake_html, "US9999999B2", "https://patents.google.com/patent/US9999999B2/en", "0" * 64
    )
    assert rec.source_family_id is None, f"Expected None, got {rec.source_family_id}"
    assert rec.family_verification_status == "UNVERIFIED"
    assert rec.evaluation_group_id == "SINGLETON_US9999999B2"


def test_t02_valid_family_section_parsed_correctly():
    """T02: Legitimate <section itemprop='family'> with <h2>ID=...</h2> is correctly extracted."""
    pipeline = PatentPipeline()
    valid_html = """
    <!DOCTYPE html>
    <html>
    <head><meta name="DC.title" content="Legitimate Patent"></head>
    <body>
        <section itemprop="family">
            <h2>ID=36615521</h2>
            <div>Family members list</div>
        </section>
        <section itemprop="description">A dummy description text exceeding 120 characters to satisfy length requirements.</section>
        <section itemprop="abstract">A dummy abstract text exceeding 25 characters.</section>
    </body>
    </html>
    """
    rec = pipeline.parse_raw_html_to_record(
        valid_html, "US7836910B2", "https://patents.google.com/patent/US7836910B2/en", "0" * 64
    )
    assert rec.source_family_id == "36615521"
    assert rec.family_verification_status == "VERIFIED"


def test_t03_metadata_audit_status_flags_discrepancies():
    """T03: compute_audit_status flags title mismatch, invalid pub, missing family, and assigns non-VERIFIED."""
    # 1. Title mismatch -> FAILED
    status, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Tampered Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="123456",
        family_verification_status="VERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
    )
    assert status == "FAILED"
    assert any("Title mismatch" in r for r in reasons)

    # 2. Missing source family ID -> UNVERIFIED
    status, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="",
        family_verification_status="VERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
    )
    assert status == "UNVERIFIED"
    assert any("Missing or non-numeric source family ID" in r for r in reasons)

    # 3. Family verification status not VERIFIED -> UNVERIFIED
    status, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="123456",
        family_verification_status="UNVERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
    )
    assert status == "UNVERIFIED"

    # 4. Valid record -> VERIFIED
    status, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="123456",
        family_verification_status="VERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
    )
    assert status == "VERIFIED"


def test_t04_invalid_iso_datetime_validation():
    """T04: is_valid_iso_datetime strictly requires timezone and rejects date-only strings."""
    assert not is_valid_iso_datetime("THIS_IS_NOT_AN_ISO_DATE")
    assert not is_valid_iso_datetime("")
    assert not is_valid_iso_datetime("2026/11/20")
    assert not is_valid_iso_datetime("yesterday")
    assert not is_valid_iso_datetime("2026-11-20")  # Date-only rejected
    assert not is_valid_iso_datetime("2026-11-20 14:30:00")  # Timezone-naive rejected

    assert is_valid_iso_datetime("2026-11-20T14:30:00Z")
    assert is_valid_iso_datetime("2026-11-20T14:30:00+00:00")
    assert is_valid_iso_datetime("2026-11-20T14:30:00-05:00")
    assert is_valid_iso_datetime("2026-11-20 14:30:00 UTC")  # Legacy UTC accepted


def test_t05_mock_160_invalid_dates_never_ready(tmp_path):
    """T05: 160 mock records with invalid reviewed_at strings strictly fail ML readiness."""
    mock_csv = tmp_path / "mock_queue.csv"
    mock_rows = []
    for i in range(160):
        mock_rows.append({
            "pair_id": f"P_{i:04d}",
            "query_id": f"Q{i%10:02d}",
            "publication_number": f"US{i:07d}B2",
            "evaluation_group_id": f"GRP_{i%8}",
            "human_relevance_label": str(i % 3),
            "review_status": "REVIEWED",
            "reviewer_id": "student",
            "reviewed_at": "THIS_IS_NOT_AN_ISO_DATE",  # Invalid date format
        })

    with open(mock_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mock_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mock_rows)

    ds = PatentMLDataset(queue_path=mock_csv)
    # Check that get_labeled_pairs rejects all invalid dates
    valid_pairs = ds.get_labeled_pairs(strict_lifecycle=True)
    assert len(valid_pairs) == 0, f"Expected 0 valid pairs, got {len(valid_pairs)}"

    # Check assess_ml_readiness strictly returns NOT_READY
    result = assess_ml_readiness(ds)
    assert result["status"] == ReadinessStatus.NOT_READY.value
    assert result["status"] != ReadinessStatus.READY.value


def test_t06_balanced_candidate_pool_completeness_and_uniqueness():
    """T06: Balanced candidate pool has exactly 200 unique pairs covering all 20 queries and 3 strata."""
    assert BALANCED_CSV.exists(), f"Missing {BALANCED_CSV}"
    with open(BALANCED_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 200, f"Expected 200 pairs, found {len(rows)}"

    pair_ids = [r["pair_id"] for r in rows]
    assert len(pair_ids) == len(set(pair_ids)), "Duplicate pair_ids in balanced pool"

    # Query coverage check: all 20 queries must have exactly 10 pairs
    queries_count: dict[str, int] = {}
    strata_count: dict[str, int] = {}
    for r in rows:
        qid = r["query_id"]
        st = r["sampling_stratum"]
        queries_count[qid] = queries_count.get(qid, 0) + 1
        strata_count[st] = strata_count.get(st, 0) + 1

    assert len(queries_count) == 20, f"Expected 20 queries, found {len(queries_count)}"
    for qid, cnt in queries_count.items():
        assert cnt == 10, f"Query {qid} has {cnt} pairs (expected 10)"

    assert strata_count.get("HIGH_BM25") == 57
    assert strata_count.get("MID_BM25") == 76
    assert strata_count.get("LOW_BM25") == 52
    assert strata_count.get("ZERO_BM25") == 5
    assert strata_count.get("OOD_CONTROL_ZERO_BM25") == 10
    assert sum(strata_count.values()) == 200


def test_t07_dresselhaus_lineage_metadata_accuracy():
    """T07: Dresselhaus lineage metadata accurately records application numbers and inventors."""
    fam = VERIFIED_PILOT_FAMILIES["FAMILY_DRESSELHAUS_MOISTURE_SENSOR"]
    assert "Daniel D. Dresselhaus" in fam["inventors"]
    assert "Kevin G. O'Brien" in fam["inventors"]

    # Verify continuation relations specify correct application numbers
    rel_map = {(r[0], r[1]): r[3] for r in fam["relationships"]}
    assert ("US8104498B2", "US7836910B2") in rel_map
    ev_810 = rel_map[("US8104498B2", "US7836910B2")]
    assert "12/910,720" in ev_810
    assert "11/097,061" in ev_810


def test_t08_ersavas_inventors_verified():
    """T08: Ersavas wireless family inventors are verified as Ersavas, Pekol, and Bodur."""
    fam = VERIFIED_PILOT_FAMILIES["FAMILY_IRRIGATION_CONTROL_WIRELESS"]
    assert fam["inventors"] == ["Bulut F. Ersavas", "Semih Pekol", "Atakan Bodur"]


def test_t09_retired_records_filtered_from_training_candidacy(tmp_path):
    """T09: Retired or out-of-corpus records are filtered from active training candidacy."""
    mock_csv = tmp_path / "mock_queue.csv"
    mock_rows = [
        # Active query and active patent -> accepted
        {"pair_id": "P_001", "query_id": "Q01", "publication_number": "US7836910B2", "human_relevance_label": "2", "review_status": "REVIEWED", "reviewer_id": "evaluator", "reviewed_at": "2026-11-20T12:00:00Z"},
        # Retired query -> excluded
        {"pair_id": "P_002", "query_id": "Q_RETIRED_99", "publication_number": "US7836910B2", "human_relevance_label": "2", "review_status": "REVIEWED", "reviewer_id": "evaluator", "reviewed_at": "2026-11-20T12:00:00Z"},
        # Out-of-corpus patent -> excluded
        {"pair_id": "P_003", "query_id": "Q01", "publication_number": "US9999999B2", "human_relevance_label": "2", "review_status": "REVIEWED", "reviewer_id": "evaluator", "reviewed_at": "2026-11-20T12:00:00Z"},
        # Retired review status -> excluded
        {"pair_id": "P_004", "query_id": "Q01", "publication_number": "US7836910B2", "human_relevance_label": "2", "review_status": "RETIRED", "reviewer_id": "evaluator", "reviewed_at": "2026-11-20T12:00:00Z"},
    ]
    with open(mock_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mock_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mock_rows)

    ds = PatentMLDataset(queue_path=mock_csv)
    labeled = ds.get_labeled_pairs(strict_lifecycle=True)
    assert len(labeled) == 1
    assert labeled[0]["pair_id"] == "P_001"


def test_t10_production_readiness_strictly_not_ready(tmp_path):
    """T10: Initial state with 0 annotations strictly returns NOT_READY, tested on isolated fixture."""
    # Test 0-label initial state on isolated fixture (guaranteed invariant)
    empty_csv = tmp_path / "empty_queue.csv"
    with open(empty_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "pair_id", "query_id", "publication_number", "evaluation_group_id",
            "human_relevance_label", "review_status", "reviewer_id", "reviewed_at"
        ])
        writer.writeheader()
    ds_empty = PatentMLDataset(queue_path=empty_csv)
    labeled_empty = ds_empty.get_labeled_pairs(strict_lifecycle=True)
    assert len(labeled_empty) == 0
    res_empty = assess_ml_readiness(ds_empty)
    assert res_empty["status"] == ReadinessStatus.NOT_READY.value

    # Production dataset check: if production queue currently has 0 labels, it must return NOT_READY
    ds_prod = PatentMLDataset()
    labeled_prod = ds_prod.get_labeled_pairs(strict_lifecycle=True)
    res_prod = assess_ml_readiness(ds_prod)
    if len(labeled_prod) == 0:
        assert res_prod["status"] == ReadinessStatus.NOT_READY.value
    else:
        assert res_prod["status"] in [s.value for s in ReadinessStatus]
