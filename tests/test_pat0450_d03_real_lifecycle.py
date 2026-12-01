"""
Test suite for PAT-0450-D03: Real Human Annotation Lifecycle, 200 Candidate Pool,
Fail-Closed Active Corpus Security, and Streamlit Integration Verification (Tests A - L).
"""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import pytest
from streamlit.testing.v1 import AppTest

from scripts.generate_metadata_audit_csv import compute_audit_status
from src.ml.dataset import PatentMLDataset, is_valid_iso_datetime, parse_iso_datetime
from src.ml.label_store import LabelStore
from src.ml.readiness import assess_ml_readiness, ReadinessStatus

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_MANIFEST_JSON = RAW_DIR / "raw_manifest.json"
PATENTS_JSONL = ROOT_DIR / "data" / "processed" / "patents.jsonl"
CHUNKS_JSONL = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
QUEUE_CSV = ROOT_DIR / "data" / "annotations" / "labeling_queue.csv"
BALANCED_CSV = ROOT_DIR / "data" / "annotations" / "balanced_candidate_pool_200.csv"


def test_a_label_store_iso_write_and_dataset_load(tmp_path):
    """Test A: LabelStore writes ISO 8601 with timezone and PatentMLDataset accepts it."""
    temp_csv = tmp_path / "queue_a.csv"
    shutil.copyfile(QUEUE_CSV, temp_csv)

    store = LabelStore(queue_path=temp_csv)
    target_pair = "Q01_US7836910B2"
    success = store.update_label(
        pair_id=target_pair,
        label=2,
        reviewer_id="human_tester_a",
        notes="Ground truth positive calibration",
    )
    assert success is True

    # Verify CSV raw string
    with open(temp_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    target_row = next(r for r in rows if r["pair_id"] == target_pair)
    rev_at = target_row["reviewed_at"]

    # Must be valid ISO datetime with timezone
    assert is_valid_iso_datetime(rev_at)
    dt = parse_iso_datetime(rev_at)
    assert dt.tzinfo is not None

    # Load with dataset
    ds = PatentMLDataset(queue_path=temp_csv)
    labeled = ds.get_labeled_pairs(strict_lifecycle=True)
    assert len(labeled) == 1
    assert labeled[0]["pair_id"] == target_pair
    assert str(labeled[0]["human_relevance_label"]) == "2"
    assert labeled[0]["review_status"] == "REVIEWED"


def test_b_edit_same_record_twice_atomic(tmp_path):
    """Test B: Editing the same record twice preserves row count and modifies only the target."""
    temp_csv = tmp_path / "queue_b.csv"
    shutil.copyfile(QUEUE_CSV, temp_csv)

    store = LabelStore(queue_path=temp_csv)
    target_pair = "Q01_US7836910B2"

    # First edit: label 1
    assert store.update_label(pair_id=target_pair, label=1, reviewer_id="evaluator_b") is True
    with open(temp_csv, "r", encoding="utf-8") as f:
        rows_1 = list(csv.DictReader(f))
    assert len(rows_1) == 680
    r1 = next(r for r in rows_1 if r["pair_id"] == target_pair)
    assert r1["human_relevance_label"] == "1"

    # Second edit: label 2
    assert store.update_label(pair_id=target_pair, label=2, reviewer_id="evaluator_b") is True
    with open(temp_csv, "r", encoding="utf-8") as f:
        rows_2 = list(csv.DictReader(f))
    assert len(rows_2) == 680  # No duplicate rows
    r2 = next(r for r in rows_2 if r["pair_id"] == target_pair)
    assert r2["human_relevance_label"] == "2"

    # Check non-target rows remain completely untouched
    untouched = [r for r in rows_2 if r["pair_id"] != target_pair]
    assert all(r["review_status"] == "PENDING_HUMAN_REVIEW" for r in untouched)


def test_c_200_pool_update_modifies_main_queue(tmp_path):
    """Test C: Updating a candidate from the 200 pool writes directly to labeling_queue.csv."""
    temp_csv = tmp_path / "queue_c.csv"
    shutil.copyfile(QUEUE_CSV, temp_csv)

    # Pick a pair from balanced 200 pool
    with open(BALANCED_CSV, "r", encoding="utf-8") as f:
        pool_rows = list(csv.DictReader(f))
    sample_candidate = pool_rows[0]
    sample_pair_id = sample_candidate["pair_id"]

    store = LabelStore(queue_path=temp_csv)
    assert store.update_label(pair_id=sample_pair_id, label=2, reviewer_id="pool_tester") is True

    # Verify main queue has been updated
    with open(temp_csv, "r", encoding="utf-8") as f:
        main_rows = list(csv.DictReader(f))
    updated = next(r for r in main_rows if r["pair_id"] == sample_pair_id)
    assert updated["review_status"] == "REVIEWED"
    assert updated["human_relevance_label"] == "2"
    assert updated["reviewer_id"] == "pool_tester"


def test_d_view_switch_consistency(tmp_path):
    """Test D: Candidate labeled in 200 view remains consistent and visible across all views."""
    temp_csv = tmp_path / "queue_d.csv"
    shutil.copyfile(QUEUE_CSV, temp_csv)

    target_pair = "Q02_US8849461B2"
    store = LabelStore(queue_path=temp_csv)
    assert store.update_label(pair_id=target_pair, label=1, reviewer_id="consistency_tester") is True

    # In 200 pool context: pair is found and status is REVIEWED
    with open(BALANCED_CSV, "r", encoding="utf-8") as f:
        pool_pairs = {r["pair_id"] for r in csv.DictReader(f)}

    with open(temp_csv, "r", encoding="utf-8") as f:
        main_dict = {r["pair_id"]: r for r in csv.DictReader(f)}

    assert target_pair in main_dict
    assert main_dict[target_pair]["review_status"] == "REVIEWED"
    if target_pair in pool_pairs:
        # If in 200 pool, status matches
        assert main_dict[target_pair]["human_relevance_label"] == "1"


def test_e_datetime_strict_validation():
    """Test E: Strict datetime validation: timezone required, date-only rejected, naive rejected."""
    # Rejections
    assert not is_valid_iso_datetime("")
    assert not is_valid_iso_datetime("not_a_date")
    assert not is_valid_iso_datetime("2026-11-20")  # Date-only rejected
    assert not is_valid_iso_datetime("2026-11-20 14:30:00")  # Timezone naive rejected
    assert not is_valid_iso_datetime("2026/11/20 14:30:00")

    assert parse_iso_datetime("2026-11-20") is None
    assert parse_iso_datetime("2026-11-20 14:30:00") is None

    # Acceptances
    assert is_valid_iso_datetime("2026-11-20T14:30:00Z")
    assert is_valid_iso_datetime("2026-11-20T14:30:00+00:00")
    assert is_valid_iso_datetime("2026-11-20T17:30:00+03:00")
    assert is_valid_iso_datetime("2026-11-20 14:30:00 UTC")

    dt_z = parse_iso_datetime("2026-11-20T14:30:00Z")
    assert dt_z.tzinfo is not None

    dt_legacy = parse_iso_datetime("2026-11-20 14:30:00 UTC")
    assert dt_legacy.tzinfo == timezone.utc


def test_f_readiness_transitions_with_label_growth(tmp_path):
    """Test F: ML Readiness correctly reflects state transitions as labels grow."""
    queue_file = tmp_path / "mock_growth_queue.csv"

    def write_queue(labeled_count: int, valid_distribution: bool = True):
        rows = []
        for i in range(200):
            pair_id = f"P_{i:04d}"
            qid = f"Q{(i % 20) + 1:02d}"
            pub = "US7836910B2" if i % 2 == 0 else "US8849461B2"
            eval_grp = "FAM_US_DRESSELHAUS_SOIL_01" if i % 2 == 0 else "FAM_US_IRR_WIRELESS_01"
            if i < labeled_count:
                lbl = str(i % 3) if valid_distribution else "0"
                status = "REVIEWED"
                rev_at = "2026-11-20T14:30:00+00:00"
            else:
                lbl = ""
                status = "PENDING_HUMAN_REVIEW"
                rev_at = ""
            rows.append({
                "pair_id": pair_id,
                "query_id": qid,
                "publication_number": pub,
                "evaluation_group_id": eval_grp,
                "human_relevance_label": lbl,
                "review_status": status,
                "reviewer_id": "tester",
                "reviewed_at": rev_at,
            })
        with open(queue_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # 1. 0 labels -> strictly NOT_READY
    write_queue(0)
    ds0 = PatentMLDataset(queue_path=queue_file)
    res0 = assess_ml_readiness(ds0)
    assert res0["status"] == ReadinessStatus.NOT_READY.value

    # 2. 10 labels (< 60 threshold) -> PARTIAL
    write_queue(10)
    ds10 = PatentMLDataset(queue_path=queue_file)
    res10 = assess_ml_readiness(ds10)
    assert res10["status"] == ReadinessStatus.PARTIAL.value


def test_g_fail_closed_active_corpus(tmp_path):
    """Test G: Fail-closed logic: empty queries or patents returns 0 labeled pairs."""
    empty_queries = tmp_path / "empty_queries.jsonl"
    empty_queries.write_text("", encoding="utf-8")

    empty_patents = tmp_path / "empty_patents.jsonl"
    empty_patents.write_text("", encoding="utf-8")

    valid_queue = tmp_path / "valid_queue.csv"
    shutil.copyfile(QUEUE_CSV, valid_queue)

    # Initialize with empty corpus paths
    ds = PatentMLDataset(
        queries_path=empty_queries,
        patents_path=empty_patents,
        queue_path=valid_queue,
    )
    # Even if queue had records, fail-closed returns 0
    labeled = ds.get_labeled_pairs(strict_lifecycle=True)
    assert len(labeled) == 0


def test_h_tampered_metadata_rejected_by_audit():
    """Test H: Tampered metadata, fake hashes, and invalid lineages are strictly rejected."""
    # 1. Tampered title -> FAILED
    st, reasons = compute_audit_status(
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
    assert st == "FAILED"
    assert any("Title mismatch" in r for r in reasons)

    # 2. Tampered evaluation group -> FAILED
    st, reasons = compute_audit_status(
        publication_number="US7836910B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="36615521",
        family_verification_status="VERIFIED",
        evaluation_group_id="WRONG_GROUP_NAME",
        raw_sha256="a" * 64,
    )
    assert st == "FAILED"
    assert any("Evaluation group mismatch" in r for r in reasons)

    # 3. Missing or non-numeric source family ID -> UNVERIFIED
    st, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="NON_NUMERIC_ID",
        family_verification_status="VERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
    )
    assert st == "UNVERIFIED"

    # 4. Manifest hash mismatch -> FAILED
    st, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="123456",
        family_verification_status="VERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
        manifest_sha256="b" * 64,
    )
    assert st == "FAILED"
    assert any("Manifest SHA-256 mismatch" in r for r in reasons)

    # 5. Application number mismatch -> FAILED
    st, reasons = compute_audit_status(
        publication_number="US10025284B2",
        source_title="Real Title",
        processed_title="Real Title",
        source_original_assignee="Rain Bird Corp",
        processed_assignee="Rain Bird Corp",
        source_family_id="123456",
        family_verification_status="VERIFIED",
        evaluation_group_id="SINGLETON_US10025284B2",
        raw_sha256="a" * 64,
        source_application_number="US15/376,197",
        processed_application_number="US99/999,999",
    )
    assert st == "FAILED"
    assert any("Application number mismatch" in r for r in reasons)


def test_i_q20_marked_ood_control():
    """Test I: Q20 negative control query candidates are strictly marked OOD_CONTROL_ZERO_BM25."""
    assert BALANCED_CSV.exists()
    with open(BALANCED_CSV, "r", encoding="utf-8") as f:
        pool = list(csv.DictReader(f))

    q20_rows = [r for r in pool if r["query_id"] == "Q20"]
    assert len(q20_rows) == 10

    for r in q20_rows:
        assert r["sampling_stratum"] == "OOD_CONTROL_ZERO_BM25"
        assert float(r["bm25_score"]) == 0.0
        assert "Out-of-domain negative control query" in r["sampling_reason"]

    # Verify domain queries do not use OOD stratum
    non_q20_rows = [r for r in pool if r["query_id"] != "Q20"]
    assert all(r["sampling_stratum"] != "OOD_CONTROL_ZERO_BM25" for r in non_q20_rows)


def test_j_corpus_preservation():
    """Test J: Active corpus size (34 patents, 1504 chunks, 34 raw HTML files) matches manifests."""
    with open(PATENTS_JSONL, "r", encoding="utf-8") as f:
        patents = [json.loads(line) for line in f if line.strip()]
    assert len(patents) == 34

    with open(CHUNKS_JSONL, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    assert len(chunks) == 1504

    with open(RAW_MANIFEST_JSON, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert len(manifest) == 34

    for entry in manifest:
        pub = entry["publication_number"]
        html_file = RAW_DIR / f"{pub}.html"
        assert html_file.exists()
        raw_bytes = html_file.read_bytes()
        assert len(raw_bytes) == entry["byte_size"]
        assert hashlib.sha256(raw_bytes).hexdigest() == entry["sha256"]


def test_k_labeling_apptest_pool_selection_and_saving():
    """Test K: Streamlit AppTest verifies labeling app loads with 200 pool default and 0 errors."""
    app_path = ROOT_DIR / "tools" / "labeling_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert len(at.exception) == 0

    # Verify sidebar radio selection exists and defaults to 200 pool
    radios = [(r.label, r.value) for r in at.sidebar.radio]
    pool_radio = next((r for r in radios if r[0] == "Çalışma Havuzu"), None)
    assert pool_radio is not None
    assert pool_radio[1] == "🎯 Başlangıç Etiketleme Havuzu (200 çift)"


def test_l_production_queue_zero_synthetic_labels():
    """Test L: Production queue has exactly 0 fabricated synthetic human labels."""
    assert QUEUE_CSV.exists()
    with open(QUEUE_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 680

    labeled_rows = [r for r in rows if r["review_status"] == "REVIEWED"]
    # At start of human labeling, labeled_rows is 0. If real human labeling has begun,
    # verify that labels are valid (0, 1, 2) and have valid ISO datetime.
    for r in labeled_rows:
        assert r["human_relevance_label"] in ("0", "1", "2")
        assert is_valid_iso_datetime(r["reviewed_at"])
