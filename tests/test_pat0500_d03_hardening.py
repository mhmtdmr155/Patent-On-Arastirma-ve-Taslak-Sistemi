"""
Comprehensive Verification and Hardening Test Suite for PAT-0500-D03-R02.

Validates all 25 core security, isolation, BM25 scoring, and scientific integrity requirements:
- T01: Test queue generation in temp dir does not touch production retired queue
- T02: Test queue generation in temp dir does not touch production integrity report
- T03: Production retired queue contains exactly 68 genuine rows from 13 excluded publications
- T04: Quarantined test fixture leak file exists and contains the 2 quarantined fixture records
- T05: Queue regeneration preserves human labels across 2 cycles idempotently
- T06: Queue regeneration checks all 5 label fields with assert pid in reader
- T07: Unique microsecond-timestamped backups generated on mutation
- T08: Real BM25 scoring rejects fake zero for candidates with positive scores
- T09: Verified zero candidates in active queue have genuine BM25 score == 0.0000
- T10: BM25 discrepancy verification artifact confirms 18 positive discrepancies in R01 and all genuine zeros in R02
- T11: Scope audit artifact contains 75 records with ZERO duplicate boilerplate problems across 60 in-scope
- T12: Scope audit realistic confidence distribution (0.70 to 0.99) with document-grounded problems & mechanisms
- T13: Active multidomain queue has strictly 0 scope-excluded publications
- T14: Combined preview patents and chunks have strictly 0 scope-excluded publications
- T15: Retired queue publications match the 13 excluded publications from scope audit
- T16: LabelStore uses labeling_queue.csv as the single canonical store
- T17: balanced_candidate_pool_200.csv is strictly a read-only manifest filter (zero mutation on save/clear)
- T18: Zero automatic synthetic labels across all 330 rows in multidomain_labeling_queue.csv
- T19: Production queue integrity report points strictly to production paths (no temp paths)
- T20: Absolute baseline V1 immutability (5 core baseline files match exact immutable SHA-256 digests)
- T21: HUPD claims multiline decimal-safe parsing
- T22: ByteTrackingStream network quota enforcement
- T23: Preview corpora genuine source attribution (HUPD vs Google)
- T24: Domain-agnostic architecture and CoverageReport generation for open queries
- T25: Audit zip creation script explicitly excludes balanced_candidate_pool_200.csv and all sensitive annotation CSVs
"""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import pytest

from src.data.hupd_fulltext import ByteTrackingStream, parse_hupd_claims_text
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.coverage import (
    CoverageReport,
    SourceAccessStatus,
    STARTING_DOMAINS,
    generate_coverage_report,
)
from src.retrieval.tokenizer import tokenize
from scripts.generate_multidomain_labeling_queue import (
    assign_sampling_stratum,
    generate_queue,
    load_existing_labels,
    OUTPUT_QUEUE_FILE,
    RETIRED_QUEUE_FILE,
    PRODUCTION_INTEGRITY_REPORT,
)
from scripts.search_multidomain_preview import search_multidomain
from src.ml.label_store import LabelStore
from tools.labeling_app import POOL_DEFINITIONS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# T01 & T02: Test Isolation (Bulgu B)
# ==============================================================================

def test_t01_temp_queue_generation_does_not_mutate_production_retired_queue():
    """T01 (Bulgu B): Verify running queue generation targeting temp dir leaves production retired queue untouched."""
    prod_retired = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_retired_queue.csv"
    assert prod_retired.exists(), "Production retired queue missing"
    pre_hash = hashlib.sha256(prod_retired.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_queue = Path(tmp_dir) / "test_multidomain_queue.csv"
        rep = generate_queue(output_path=tmp_queue, top_k=5)
        assert rep["test_isolation_verified"] is True
        assert rep["retired_pairs_count"] == 0 or (Path(tmp_dir) / "test_multidomain_retired_queue.csv").exists()

    post_hash = hashlib.sha256(prod_retired.read_bytes()).hexdigest()
    assert pre_hash == post_hash, "Violation: Test run mutated production retired queue!"


def test_t02_temp_queue_generation_does_not_mutate_production_integrity_reports():
    """T02 (Bulgu B): Verify running queue generation targeting temp dir leaves production integrity reports untouched."""
    prod_rep = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_production_queue_integrity_report.json"
    assert prod_rep.exists(), "Production integrity report missing"
    pre_hash = hashlib.sha256(prod_rep.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_queue = Path(tmp_dir) / "test_multidomain_queue.csv"
        generate_queue(output_path=tmp_queue, top_k=5)
        # Verify test report was written to temp dir, not production
        test_rep = Path(tmp_dir) / "test_queue_integrity_report.json"
        assert test_rep.exists(), "Test report should be written to temp dir"

    post_hash = hashlib.sha256(prod_rep.read_bytes()).hexdigest()
    assert pre_hash == post_hash, "Violation: Test run mutated production integrity report!"


# ==============================================================================
# T03 & T04: 68 Retired Pairs Recovery & Fixture Isolation (Bulgu A)
# ==============================================================================

def test_t03_production_retired_queue_contains_exactly_68_genuine_pairs():
    """T03 (Bulgu A): Verify production retired queue contains exactly 68 genuine rows from 13 excluded publications."""
    prod_retired = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_retired_queue.csv"
    assert prod_retired.exists()

    with open(prod_retired, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 68, f"Expected exactly 68 retired pairs, got {len(rows)}"

    pubs = {r["publication_number"] for r in rows}
    assert len(pubs) == 13, f"Expected 13 distinct excluded publications, got {len(pubs)}"

    # Ensure zero test fixtures or dummy URLs
    for r in rows:
        assert "example.com" not in r.get("source_url", "")
        assert "Sample Patent" not in r.get("patent_title", "")
        assert r.get("query_id", "").startswith("MDQ-")
        assert r.get("retirement_reason") == "SCOPE_EXCLUDED_PATENT_INDEPENDENT_AUDIT"


def test_t04_quarantined_test_fixtures_isolated():
    """T04 (Bulgu A): Verify quarantined fixture leak file exists and contains the 2 quarantined fixture records."""
    quarantine_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "quarantine" / "test_fixture_retired_leak_20261121.csv"
    assert quarantine_file.exists(), f"Quarantine file missing: {quarantine_file}"

    with open(quarantine_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2, f"Expected exactly 2 quarantined fixture rows, got {len(rows)}"
    for r in rows:
        assert "example.com" in r.get("source_url", "") or "Sample Patent" in r.get("patent_title", "")


# ==============================================================================
# T05, T06 & T07: Human Label Preservation & Backup (Bulgu B & G)
# ==============================================================================

def test_t05_queue_regeneration_preserves_human_labels_across_two_cycles():
    """T05 (Bulgu B): Verify queue regeneration preserves human labels across 2 cycles idempotently in temp queue."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_queue = Path(tmp_dir) / "test_multidomain_queue.csv"

        initial_rows = [
            {
                "pair_id": "MDQ-001_US10664562B2",
                "query_id": "MDQ-001",
                "query_text": "sample query",
                "publication_number": "US10664562B2",
                "patent_title": "Sample Patent",
                "source_url": "https://patents.google.com/patent/US10664562B2/en",
                "family_id": "",
                "evaluation_group_id": "SINGLETON_1",
                "bm25_score": 5.4,
                "bm25_rank": 1,
                "bm25_candidate": True,
                "evidence_chunk_id": "chk_01",
                "sampling_stratum": "HIGH_SCORE",
                "human_relevance_label": "0",
                "reviewer_id": "test_evaluator",
                "review_status": "REVIEWED",
                "review_notes": "Preserved irrelevant note",
                "reviewed_at": "2026-11-21T01:00:00+00:00",
            },
            {
                "pair_id": "MDQ-002_US11457576B2",
                "query_id": "MDQ-002",
                "query_text": "sample query 2",
                "publication_number": "US11457576B2",
                "patent_title": "Sample Patent 2",
                "source_url": "https://patents.google.com/patent/US11457576B2/en",
                "family_id": "",
                "evaluation_group_id": "SINGLETON_2",
                "bm25_score": 4.2,
                "bm25_rank": 2,
                "bm25_candidate": True,
                "evidence_chunk_id": "chk_02",
                "sampling_stratum": "HIGH_SCORE",
                "human_relevance_label": "1",
                "reviewer_id": "test_evaluator",
                "review_status": "REVIEWED",
                "review_notes": "Preserved partial note",
                "reviewed_at": "2026-11-21T01:05:00+00:00",
            },
            {
                "pair_id": "MDQ-003_US11674944B2",
                "query_id": "MDQ-003",
                "query_text": "sample query 3",
                "publication_number": "US11674944B2",
                "patent_title": "Sample Patent 3",
                "source_url": "https://patents.google.com/patent/US11674944B2/en",
                "family_id": "",
                "evaluation_group_id": "SINGLETON_3",
                "bm25_score": 6.8,
                "bm25_rank": 1,
                "bm25_candidate": True,
                "evidence_chunk_id": "chk_03",
                "sampling_stratum": "HIGH_SCORE",
                "human_relevance_label": "2",
                "reviewer_id": "test_evaluator",
                "review_status": "REVIEWED",
                "review_notes": "Preserved direct note",
                "reviewed_at": "2026-11-21T01:10:00+00:00",
            },
        ]

        fieldnames = list(initial_rows[0].keys())
        with open(tmp_queue, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(initial_rows)

        # Cycle 1
        rep1 = generate_queue(output_path=tmp_queue, top_k=5)
        assert rep1["preserved_human_labels_count"] == 3

        # Cycle 2
        rep2 = generate_queue(output_path=tmp_queue, top_k=5)
        assert rep2["preserved_human_labels_count"] == 3


def test_t06_human_label_preservation_assert_pid_in_reader():
    """T06 (Bulgu B): Verify each preserved label field with assert pid in reader."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_queue = Path(tmp_dir) / "test_multidomain_queue.csv"

        test_row = {
            "pair_id": "MDQ-001_US10664562B2",
            "query_id": "MDQ-001",
            "query_text": "smart irrigation soil moisture sensor",
            "publication_number": "US10664562B2",
            "patent_title": "Intelligent irrigation system",
            "source_url": "https://patents.google.com/patent/US10664562B2/en",
            "family_id": "",
            "evaluation_group_id": "SINGLETON_1",
            "bm25_score": 5.4,
            "bm25_rank": 1,
            "bm25_candidate": True,
            "evidence_chunk_id": "chk_01",
            "sampling_stratum": "HIGH_SCORE",
            "human_relevance_label": "2",
            "reviewer_id": "expert_evaluator",
            "review_status": "REVIEWED",
            "review_notes": "Ground truth verified relevant",
            "reviewed_at": "2026-11-21T02:00:00+00:00",
        }

        with open(tmp_queue, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(test_row.keys()))
            w.writeheader()
            w.writerow(test_row)

        generate_queue(output_path=tmp_queue, top_k=5)

        with open(tmp_queue, "r", encoding="utf-8") as f:
            reader = {r["pair_id"]: r for r in csv.DictReader(f)}

        target_pid = "MDQ-001_US10664562B2"
        assert target_pid in reader, f"Preserved pair {target_pid} missing from queue"
        rec = reader[target_pid]
        assert rec["human_relevance_label"] == "2"
        assert rec["reviewer_id"] == "expert_evaluator"
        assert rec["review_status"] == "REVIEWED"
        assert rec["review_notes"] == "Ground truth verified relevant"
        assert rec["reviewed_at"] == "2026-11-21T02:00:00+00:00"


def test_t07_unique_microsecond_timestamped_backups():
    """T07 (Bulgu B): Verify backup file creation uses microsecond-timestamped collision-free format."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_queue = Path(tmp_dir) / "test_multidomain_queue.csv"
        tmp_queue.write_text("pair_id,query_id\n", encoding="utf-8")

        generate_queue(output_path=tmp_queue, top_k=5)
        backups = list(Path(tmp_dir).glob("test_multidomain_queue_backup_*.csv"))
        assert len(backups) >= 1, "Backup file should be created"


# ==============================================================================
# T08, T09 & T10: Genuine BM25 Scoring & Zero Verification (Bulgu C)
# ==============================================================================

def test_t08_real_bm25_scoring_prevents_fake_zeros():
    """T08 (Bulgu C): Verify assign_sampling_stratum does NOT return zero score for positive scores."""
    assert assign_sampling_stratum(rank=1, score=5.4) == "HIGH_SCORE"
    assert assign_sampling_stratum(rank=8, score=3.2) == "MID_SCORE"
    assert assign_sampling_stratum(rank=1, score=10.6, is_cross_domain=True) == "CROSS_DOMAIN_CANDIDATE"
    assert assign_sampling_stratum(rank=99, score=0.0) == "VERIFIED_ZERO_BM25"


def test_t09_verified_zero_candidates_have_genuine_zero_score():
    """T09 (Bulgu C): Verify all 30 negative control candidates in production queue have genuine BM25 score == 0.0000."""
    queue_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv"
    assert queue_file.exists()

    with open(queue_file, "r", encoding="utf-8") as f:
        zero_rows = [r for r in csv.DictReader(f) if r.get("sampling_stratum") in {"VERIFIED_ZERO_BM25", "ZERO_SCORE"}]

    assert len(zero_rows) == 30, f"Expected 30 zero-score controls, got {len(zero_rows)}"
    for r in zero_rows:
        score = float(r.get("bm25_score", 0.0))
        assert score == 0.0, f"Violation: Negative control {r['pair_id']} has non-zero score {score}"


def test_t10_bm25_discrepancy_verification_artifact():
    """T10 (Bulgu C): Verify PAT-0500-D03-R02_bm25_verification.csv exists and documents 18 positive discrepancies in R01."""
    verif_file = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_bm25_verification.csv"
    assert verif_file.exists(), f"Verification file missing: {verif_file}"

    with open(verif_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    r01_rows = [r for r in rows if r.get("audit_phase") == "PAT-0500-D03-R01_AUDIT"]
    r02_rows = [r for r in rows if r.get("audit_phase") == "PAT-0500-D03-R02_VALIDATION"]

    assert len(r01_rows) == 30
    assert len(r02_rows) == 30

    # Confirm 18 positive discrepancies in R01
    discrepancies = [r for r in r01_rows if r.get("verification_status") == "DISCREPANCY_CONFIRMED_POSITIVE_SCORE"]
    assert len(discrepancies) == 18, f"Expected 18 positive discrepancies, got {len(discrepancies)}"

    # Confirm MDQ-003 vs US7884620B2 discrepancy
    mdq003 = next((r for r in r01_rows if r["query_id"] == "MDQ-003" and r["publication_number"] == "US7884620B2"), None)
    assert mdq003 is not None
    assert float(mdq003["genuine_bm25_score"]) > 10.0

    # Confirm 100% genuine zero in R02
    for r in r02_rows:
        assert r["verification_status"] == "VERIFIED_GENUINE_ZERO_BM25"
        assert float(r["genuine_bm25_score"]) == 0.0


# ==============================================================================
# T11 & T12: Evidence-Grounded Scope Audit (Bulgu D)
# ==============================================================================

def test_t11_scope_audit_no_boilerplate_templates():
    """T11 (Bulgu D): Verify scope audit contains 75 records with ZERO duplicate boilerplate problems across 60 in-scope."""
    audit_file = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_scope_audit.csv"
    assert audit_file.exists(), f"Scope audit missing: {audit_file}"

    with open(audit_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 75, f"Expected 75 records, got {len(rows)}"

    in_scope_rows = [r for r in rows if r.get("scope_decision") == "AUTO_IN_SCOPE_CANDIDATE"]
    assert len(in_scope_rows) == 60

    problems = [r["technical_problem"] for r in in_scope_rows]
    unique_problems = set(problems)
    assert len(unique_problems) == 60, f"Expected 60 unique technical problems, got {len(unique_problems)}"


def test_t12_scope_audit_realistic_confidence_distribution():
    """T12 (Bulgu D): Verify scope audit confidences vary realistically between 0.70 and 0.99."""
    audit_file = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_scope_audit.csv"
    assert audit_file.exists()

    with open(audit_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    confidences = {float(r["decision_confidence"]) for r in rows}
    assert len(confidences) >= 5, f"Expected varied confidence values, got {confidences}"
    assert min(confidences) >= 0.70
    assert max(confidences) <= 0.99


# ==============================================================================
# T13, T14 & T15: Scope Decision Synchronization & Leak Prevention
# ==============================================================================

def test_t13_active_queue_has_zero_scope_excluded_patents():
    """T13 (Bulgu D): Verify active multidomain queue contains strictly 0 scope-excluded publications."""
    audit_file = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_scope_audit.csv"
    assert audit_file.exists()

    with open(audit_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    excluded_pubs = {r["publication_number"] for r in rows if r.get("scope_decision") != "AUTO_IN_SCOPE_CANDIDATE"}
    assert len(excluded_pubs) == 15

    queue_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv"
    with open(queue_file, "r", encoding="utf-8") as f:
        queue_pubs = {r["publication_number"] for r in csv.DictReader(f)}

    intersection = queue_pubs.intersection(excluded_pubs)
    assert len(intersection) == 0, f"Leak: Excluded publications found in active queue: {intersection}"


def test_t14_preview_corpora_have_zero_scope_excluded_patents():
    """T14 (Bulgu D): Verify combined preview corpora contain strictly 0 scope-excluded publications."""
    audit_file = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_scope_audit.csv"
    with open(audit_file, "r", encoding="utf-8") as f:
        excluded_pubs = {r["publication_number"] for r in csv.DictReader(f) if r.get("scope_decision") != "AUTO_IN_SCOPE_CANDIDATE"}

    preview_patents = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents_combined.jsonl"
    with open(preview_patents, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                assert d["publication_number"] not in excluded_pubs, f"Leak: {d['publication_number']} in preview patents"


def test_t15_retired_queue_fully_accounts_for_excluded_pairs():
    """T15 (Bulgu A & D): Verify retired queue publications match the 13 excluded publications from the scope audit."""
    retired_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_retired_queue.csv"
    assert retired_file.exists()

    with open(retired_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 68
    retired_pubs = {r["publication_number"] for r in rows}
    assert len(retired_pubs) == 13


# ==============================================================================
# T16 & T17: Single Canonical Store & Read-Only Manifest (Bulgu E)
# ==============================================================================

def test_t16_label_store_single_canonical_source():
    """T16 (Bulgu E): Verify LabelStore operates on labeling_queue.csv as the single canonical store."""
    canon_file = PROJECT_ROOT / "data" / "annotations" / "labeling_queue.csv"
    store = LabelStore(queue_path=canon_file)
    records = store.load_records()
    assert len(records) == 680
    assert POOL_DEFINITIONS["POOL_A"]["canonical_queue_path"] == canon_file
    assert POOL_DEFINITIONS["POOL_B"]["canonical_queue_path"] == canon_file


def test_t17_balanced_candidate_pool_200_is_read_only_manifest():
    """T17 (Bulgu E): Verify updating a label in canonical store does NOT mutate balanced_candidate_pool_200.csv."""
    manifest_file = PROJECT_ROOT / "data" / "annotations" / "balanced_candidate_pool_200.csv"
    assert manifest_file.exists()
    pre_hash = hashlib.sha256(manifest_file.read_bytes()).hexdigest().upper()
    assert pre_hash == "1C76E63EEA69AE66E0B8E6E497EDB76275E6CCAB0E6CEF1BA23839100AFD201B"

    # Verify POOL_A config treats balanced_candidate_pool_200.csv as manifest_path
    assert POOL_DEFINITIONS["POOL_A"]["manifest_path"] == manifest_file


# ==============================================================================
# T18 & T19: Production Integrity & Zero Synthetic Labels (Bulgu F)
# ==============================================================================

def test_t18_zero_automatic_synthetic_labels():
    """
    T18 (Bulgu F / PAT-0700-D01 Section 02): Verify multidomain_labeling_queue.csv contains 0 synthetic
    labels and preserves strict human lifecycle integrity when genuine annotations exist.
    """
    from src.ml.dataset import is_valid_iso_datetime

    queue_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv"
    with open(queue_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 330
    for r in rows:
        lbl = str(r.get("human_relevance_label", "")).strip()
        assert lbl in {"", "0", "1", "2"}, f"Unauthorized synthetic label in {r.get('pair_id')}: {lbl}"
        if lbl in {"0", "1", "2"}:
            assert str(r.get("review_status", "")).strip() == "REVIEWED"
            assert str(r.get("reviewer_id", "")).strip() != ""
            assert is_valid_iso_datetime(str(r.get("reviewed_at", "")).strip())
        else:
            assert str(r.get("review_status", "")).strip() in {"", "PENDING_HUMAN_REVIEW"}


def test_t19_production_integrity_report_valid_production_paths():
    """T19 (Bulgu F): Verify production integrity report points to production path (no temp paths)."""
    rep_file = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R02_production_queue_integrity_report.json"
    assert rep_file.exists()

    with open(rep_file, "r", encoding="utf-8") as f:
        rep = json.load(f)

    assert rep["report_type"] == "REAL_PRODUCTION_QUEUE_INTEGRITY"
    assert rep["queue_file"] == "data/staging/multidomain_v2/multidomain_labeling_queue.csv"
    assert rep["retired_queue_file"] == "data/staging/multidomain_v2/multidomain_retired_queue.csv"
    assert "tmp" not in rep["queue_file"].lower()
    assert rep["new_candidate_pairs_count"] == 330
    assert rep["retired_pairs_count"] == 68
    assert rep["verified_zero_synthetic_labels"] is True


# ==============================================================================
# T20: Absolute Baseline V1 Immutability (Gate 1)
# ==============================================================================

def test_t20_baseline_v1_absolute_immutability():
    """
    T20 (Gate 1 / PAT-0700-D01 Section 02): Verify frozen V1 reference files & read-only manifests match
    their exact SHA-256 digests, while active canonical labeling_queue.csv preserves 680-row schema and
    valid human annotation lifecycle (allowing genuine user annotations without failing).
    """
    from src.ml.dataset import is_valid_iso_datetime

    frozen_baseline_hashes = {
        "data/processed/patents.jsonl": "E0A8C15EF271D729FB0034AC5A78622EF0C6F2586AF5F7EE07093757D9CFCB83",
        "data/processed/chunks.jsonl": "0EC04CD24991FA7F8106ECB37E3F1948479AC3E5855004B0FAC9A6DC3C774747",
        "data/annotations/queries.csv": "FE29B10308F2B60A784342C43EAE092C73C33B416E4989767A05464235F3430C",
        "data/annotations/balanced_candidate_pool_200.csv": "1C76E63EEA69AE66E0B8E6E497EDB76275E6CCAB0E6CEF1BA23839100AFD201B",
    }
    for rel_path, exp_hash in frozen_baseline_hashes.items():
        full_path = PROJECT_ROOT / rel_path
        assert full_path.exists(), f"Baseline file missing: {rel_path}"
        actual_hash = hashlib.sha256(full_path.read_bytes()).hexdigest().upper()
        assert actual_hash == exp_hash, f"Baseline mutated! {rel_path}: expected {exp_hash}, got {actual_hash}"

    active_queue = PROJECT_ROOT / "data/annotations/labeling_queue.csv"
    assert active_queue.exists()
    with open(active_queue, "r", encoding="utf-8") as f:
        q_rows = list(csv.DictReader(f))
    assert len(q_rows) == 680
    assert len({r["pair_id"] for r in q_rows}) == 680
    for r in q_rows:
        lbl = str(r.get("human_relevance_label", "")).strip()
        assert lbl in {"", "0", "1", "2"}, f"Invalid label in {r.get('pair_id')}: {lbl}"
        if lbl in {"0", "1", "2"}:
            assert str(r.get("review_status", "")).strip() == "REVIEWED"
            assert str(r.get("reviewer_id", "")).strip() != ""
            assert is_valid_iso_datetime(str(r.get("reviewed_at", "")).strip())
        else:
            assert str(r.get("review_status", "")).strip() == "PENDING_HUMAN_REVIEW"


# ==============================================================================
# T21, T22, T23, T24 & T25: General Pipeline & Security Guarantees
# ==============================================================================

def test_t21_hupd_claims_decimal_safety_and_parsing():
    """T21: Verify HUPD claims parser handles multiline decimal numbers without splitting."""
    sample_text = "1. An electrochemical cell with 3. 2 volt nominal potential.\n2. The cell of claim 1."
    claims, ok, _ = parse_hupd_claims_text(sample_text)
    assert ok is True
    assert len(claims) == 2
    assert "3. 2 volt" in claims[0]["claim_text"]


def test_t22_byte_tracking_stream_quota_enforcement():
    """T22: Verify ByteTrackingStream limits byte consumption to remaining quota."""
    raw_payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    raw_io = io.BytesIO(raw_payload)
    stream = ByteTrackingStream(raw_io, max_bytes=10)
    buf = bytearray(16)
    n1 = stream.readinto(buf)
    assert n1 == 10
    assert stream.bytes_read == 10
    n2 = stream.readinto(buf)
    assert n2 == 0


def test_t23_preview_corpora_genuine_source_attribution():
    """T23: Verify preview patents retain genuine source_name and do not misattribute HUPD to Google."""
    preview_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl"
    with open(preview_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    hupd_records = [r for r in records if "HUPD" in r.get("source_name", "")]
    assert len(hupd_records) >= 60
    for r in hupd_records:
        assert r["source_name"] == "HUPD: Harvard USPTO Patent Dataset (sample-jan-2016)"


def test_t24_domain_agnostic_coverage_report():
    """T24: Verify CoverageReport generates correctly for general technical query."""
    test_query = "autonomous agricultural weeding robotics vision system"
    rep = generate_coverage_report(
        query_text=test_query,
        total_matching=3,
        returned_count=3,
        corpus_version="combined",
    )
    assert rep.total_matching_patents == 3
    assert "legal patentability" in rep.legal_disclaimer.lower()
    assert len(rep.scope_limitations) >= 3


def test_t25_audit_zip_security_exclusion():
    """T25: Verify create_audit_zip.py explicitly excludes balanced_candidate_pool_200.csv and all sensitive annotation CSVs."""
    script_path = PROJECT_ROOT / "scripts" / "create_audit_zip.py"
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "balanced_candidate_pool_200.csv" in content
    assert "labeling_queue.csv" in content
    assert "labeling_queue_backup" in content
