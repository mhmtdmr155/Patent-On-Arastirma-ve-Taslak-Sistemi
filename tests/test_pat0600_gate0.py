"""
Gate 0 Independent Audit Regression Test Suite (PAT-0600-D01).

Validates complete elimination of:
- Gate 0A: False In-Scope Acceptance and Text Hallucination in Scope Audit.
- Gate 0B: NameError in Queue Generator on Single-Domain or Sparse Corpora.
- Operation Safety: Atomic writing and lifecycle tracking for historical queues.
"""

import csv
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import pytest

from scripts.audit_hupd_scope import audit_record
from scripts.generate_multidomain_labeling_queue import generate_queue
from src.retrieval.bm25_engine import SearchResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# Gate 0A: Scope Audit False Acceptance & Text Hallucination Tests
# ==============================================================================

def test_gate0a_ceramic_mug_without_evidence_needs_human_review():
    """Gate 0A: Verify ceramic mug with missing disclosure text returns NEEDS_HUMAN_SCOPE_REVIEW and 0.00 confidence."""
    dummy_mug = {
        "publication_number": "US00000000A1",
        "title": "Kitchen ceramic mug with handle",
        "primary_domain": "DOMAIN_03 Wearable Health Sensors",
        "cpc_codes": [],
        "claims_text": "",
        "abstract": "",
    }
    result = audit_record(dummy_mug)
    assert result["scope_decision"] == "NEEDS_HUMAN_SCOPE_REVIEW"
    assert result["evidence_status"] == "EVIDENCE_MISSING"
    assert result["decision_confidence"] == "0.00"
    assert result["technical_problem"] == "EVIDENCE_UNAVAILABLE_NO_DISCLOSURE_TEXT"
    assert result["solution_mechanism"] == "EVIDENCE_UNAVAILABLE_NO_CLAIMS_OR_ABSTRACT"
    assert "Missing evidence" in result["reason"]


def test_gate0a_ceramic_mug_with_text_out_of_scope():
    """Gate 0A: Verify ceramic mug disclosure triggers universal negative criterion and is AUTO_OUT_OF_SCOPE."""
    mug_with_text = {
        "publication_number": "US00000001A1",
        "title": "Kitchen ceramic mug with handle",
        "primary_domain": "DOMAIN_03 Wearable Health Sensors",
        "cpc_codes": ["A47G19/22"],
        "claims_text": "1. A ceramic mug comprising a cylindrical body and an ergonomic handle.",
        "abstract": "A ceramic mug designed for holding hot beverages.",
    }
    result = audit_record(mug_with_text)
    assert result["scope_decision"] == "AUTO_OUT_OF_SCOPE"
    assert result["evidence_status"] == "EVIDENCE_SUFFICIENT"
    assert result["decision_confidence"] == "0.99"
    assert "Negative criterion" in result["reason"]
    # Ensure no fabricated physiological sensor phrases
    assert "physiological" not in result["technical_problem"].lower()
    assert "sensor" not in result["technical_problem"].lower()


def test_gate0a_missing_evidence_never_in_scope():
    """Gate 0A: Verify a patent with missing disclosure is NEVER automatically admitted as in-scope."""
    empty_record = {
        "publication_number": "US99999999A1",
        "title": "Novel apparatus",
        "primary_domain": "DOMAIN_02 Battery Management Systems",
        "cpc_codes": ["H01M10/00"],
    }
    result = audit_record(empty_record)
    assert result["scope_decision"] != "AUTO_IN_SCOPE_CANDIDATE"
    assert result["scope_decision"] == "NEEDS_HUMAN_SCOPE_REVIEW"
    assert result["evidence_status"] == "EVIDENCE_MISSING"


def test_gate0a_no_text_hallucination():
    """Gate 0A: Verify that technical problems and solutions are not fabricated when text is missing."""
    rec = {
        "publication_number": "US88888888A1",
        "title": "Optical inspection apparatus",
        "primary_domain": "DOMAIN_04 Industrial Machine Vision",
        "cpc_codes": ["G01N21/00"],
        "claims_text": "",
        "abstract": "",
    }
    result = audit_record(rec)
    assert result["technical_problem"] == "EVIDENCE_UNAVAILABLE_NO_DISCLOSURE_TEXT"
    assert result["solution_mechanism"] == "EVIDENCE_UNAVAILABLE_NO_CLAIMS_OR_ABSTRACT"


# ==============================================================================
# Gate 0B: Queue Generator Robustness Tests (A through H)
# ==============================================================================

def test_gate0b_single_patent_single_domain_no_nameerror():
    """Gate 0B (Test A): Verify single patent / single domain corpus does NOT raise NameError."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        pat_file = tmp_path / "single_patents.jsonl"
        chunk_file = tmp_path / "single_chunks.jsonl"
        q_file = tmp_path / "single_queries.csv"
        out_file = tmp_path / "out_queue.csv"

        pat_record = {
            "publication_number": "US9999999B2",
            "title": "Lithium battery cell management",
            "source_url": "https://example.com/US9999999B2",
            "technical_domain": "DOMAIN_02 Battery Management Systems",
            "source_name": "Test Mirror",
            "source_family_id": "",
            "evaluation_group_id": "SINGLETON_US9999999B2",
        }
        pat_file.write_text(json.dumps(pat_record) + "\n", encoding="utf-8")
        chunk_file.write_text(
            json.dumps({"chunk_id": "chk_1", "publication_number": "US9999999B2", "text": "battery", "section": "CLAIMS"}) + "\n",
            encoding="utf-8",
        )
        q_file.write_text(
            "query_id,query_text,domain\nMDQ-TEST,lithium battery,DOMAIN_02 Battery Management Systems\n",
            encoding="utf-8",
        )

        fake_result = SearchResult(
            publication_number="US9999999B2",
            application_number="13123456",
            title="Lithium battery cell management",
            bm25_score=7.5,
            source_url="https://example.com/US9999999B2",
            chunk_id="chk_1",
            best_section="CLAIMS",
            best_passage="battery",
        )

        with patch("src.retrieval.bm25_engine.BM25SearchEngine.search", return_value=[fake_result]):
            rep = generate_queue(
                patents_path=pat_file,
                chunks_path=chunk_file,
                queries_path=q_file,
                output_path=out_file,
                top_k=5,
            )
            assert rep["new_candidate_pairs_count"] == 1
            assert rep["strata_distribution"] == {"HIGH_SCORE": 1}
            assert out_file.exists()


def test_gate0b_multiple_domains_all_positive_no_fake_zeros():
    """Gate 0B (Test B): Verify when orthogonal candidates have positive scores, NO fake 0.0 score is assigned."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        pat_file = tmp_path / "two_patents.jsonl"
        chunk_file = tmp_path / "two_chunks.jsonl"
        q_file = tmp_path / "queries.csv"
        out_file = tmp_path / "out_queue.csv"

        p1 = {
            "publication_number": "US1111111B2",
            "title": "Battery sensor",
            "technical_domain": "DOMAIN_02 Battery Management Systems",
            "source_url": "https://example.com/1",
        }
        p2 = {
            "publication_number": "US2222222B2",
            "title": "Wearable sensor",
            "technical_domain": "DOMAIN_03 Wearable Health Sensors",
            "source_url": "https://example.com/2",
        }
        pat_file.write_text(f"{json.dumps(p1)}\n{json.dumps(p2)}\n", encoding="utf-8")
        chunk_file.write_text(
            f"{json.dumps({'chunk_id': 'c1', 'publication_number': 'US1111111B2', 'text': 'battery sensor'})}\n"
            f"{json.dumps({'chunk_id': 'c2', 'publication_number': 'US2222222B2', 'text': 'wearable sensor'})}\n",
            encoding="utf-8",
        )
        q_file.write_text("query_id,query_text,domain\nQ1,sensor device,DOMAIN_02 Battery Management Systems\n", encoding="utf-8")

        r1 = SearchResult(
            publication_number="US1111111B2",
            application_number="1",
            title="Battery sensor",
            bm25_score=5.0,
            chunk_id="c1",
            source_url="https://example.com/1",
        )
        r2 = SearchResult(
            publication_number="US2222222B2",
            application_number="2",
            title="Wearable sensor",
            bm25_score=3.5,
            chunk_id="c2",
            source_url="https://example.com/2",
        )

        with patch("src.retrieval.bm25_engine.BM25SearchEngine.search", return_value=[r1, r2]):
            generate_queue(
                patents_path=pat_file,
                chunks_path=chunk_file,
                queries_path=q_file,
                output_path=out_file,
                top_k=5,
            )

            with open(out_file, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            # Both scored > 0; neither should be falsely assigned 0.0000
            for r in rows:
                score = float(r["bm25_score"])
                assert score > 0.0
                assert r["sampling_stratum"] != "VERIFIED_ZERO_BM25"


def test_gate0b_no_duplicate_pair_ids():
    """Gate 0B: Verify generated queue contains strictly unique pair_ids."""
    queue_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv"
    with open(queue_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pids = [r["pair_id"] for r in rows]
    assert len(pids) == len(set(pids)), f"Duplicate pair_ids found: {len(pids)} total vs {len(set(pids))} unique"


# ==============================================================================
# Operation Safety: Atomic Retired Queue & Lifecycle Manifest
# ==============================================================================

def test_gate0_retired_queue_atomic_write_and_backup(tmp_path):
    """Verify retired queue write creates microsecond backup, leaves no .tmp leak, and rolls back safely on error."""
    pat_file = tmp_path / "patents.jsonl"
    chunk_file = tmp_path / "chunks.jsonl"
    q_file = tmp_path / "queries.csv"
    out_file = tmp_path / "active_queue.csv"
    ret_file = tmp_path / "retired_queue.csv"
    rep_file = tmp_path / "report.json"

    # Active corpus has only US1111111B2; US9999999B2 was previously in queue -> must be retired
    pat_file.write_text(
        json.dumps({"publication_number": "US1111111B2", "title": "Battery sensor", "technical_domain": "DOMAIN_02", "source_url": "https://example.com/1"}) + "\n",
        encoding="utf-8",
    )
    chunk_file.write_text(
        json.dumps({"chunk_id": "c1", "publication_number": "US1111111B2", "text": "battery sensor"}) + "\n",
        encoding="utf-8",
    )
    q_file.write_text("query_id,query_text,domain\nQ1,battery sensor,DOMAIN_02\n", encoding="utf-8")

    # Pre-seed existing active queue with excluded patent US9999999B2 and existing retired queue
    out_file.write_text(
        "pair_id,query_id,query_text,publication_number,patent_title,source_url,family_id,evaluation_group_id,bm25_score,bm25_rank,bm25_candidate,evidence_chunk_id,sampling_stratum,human_relevance_label,reviewer_id,review_status,review_notes,reviewed_at\n"
        "Q1_US9999999B2,Q1,battery sensor,US9999999B2,Excluded Patent,https://example.com/9,,SINGLETON_US9999999B2,2.0,1,True,c9,HIGH_SCORE,,,,PENDING_HUMAN_REVIEW,\n",
        encoding="utf-8",
    )
    ret_file.write_text("pair_id,query_id\nHIST_1,Q0\n", encoding="utf-8")

    fake_res = SearchResult(
        publication_number="US1111111B2",
        application_number="1",
        title="Battery sensor",
        bm25_score=5.0,
        chunk_id="c1",
        source_url="https://example.com/1",
    )
    with patch("src.retrieval.bm25_engine.BM25SearchEngine.search", return_value=[fake_res]):
        rep = generate_queue(
            patents_path=pat_file,
            chunks_path=chunk_file,
            queries_path=q_file,
            output_path=out_file,
            retired_path=ret_file,
            report_path=rep_file,
            top_k=5,
        )

    assert rep["retired_pairs_count"] == 2
    assert ret_file.exists()
    assert not ret_file.with_suffix(".tmp").exists(), "Temp file leaked after atomic replace"
    ret_backups = list(tmp_path.glob("retired_queue_backup_*.csv"))
    assert len(ret_backups) == 1, "Expected timestamped backup of retired queue"

    # Failure injection test: os.replace failure must leave original retired file intact
    pre_content = ret_file.read_text(encoding="utf-8")
    with patch("src.retrieval.bm25_engine.BM25SearchEngine.search", return_value=[fake_res]), \
         patch("scripts.generate_multidomain_labeling_queue.os.replace", side_effect=OSError("Simulated disk error")):
        with pytest.raises(OSError, match="Simulated disk error"):
            generate_queue(
                patents_path=pat_file,
                chunks_path=chunk_file,
                queries_path=q_file,
                output_path=out_file,
                retired_path=ret_file,
                report_path=rep_file,
                top_k=5,
            )
    assert ret_file.read_text(encoding="utf-8") == pre_content


def test_gate0_lifecycle_manifest_450_structure():
    """Verify PAT-0600-D01_queue_lifecycle_manifest_450.csv completely accounts for historical 450 pairs."""
    manifest_file = PROJECT_ROOT / "artifacts" / "PAT-0600-D01_queue_lifecycle_manifest_450.csv"
    assert manifest_file.exists(), f"Lifecycle manifest missing: {manifest_file}"

    with open(manifest_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 450, f"Expected 450 rows, got {len(rows)}"

    states = {r["current_lifecycle_state"] for r in rows}
    assert "RETIRED_SCOPE_EXCLUDED" in states
    assert "ACTIVE_RETAINED" in states
    assert "RETIRED_RESAMPLED_OUT" in states

    state_counts = {}
    for r in rows:
        st = r["current_lifecycle_state"]
        state_counts[st] = state_counts.get(st, 0) + 1

    assert state_counts["RETIRED_SCOPE_EXCLUDED"] == 68
    assert state_counts["ACTIVE_RETAINED"] == 286
    assert state_counts["RETIRED_RESAMPLED_OUT"] == 96
    assert sum(state_counts.values()) == 450
