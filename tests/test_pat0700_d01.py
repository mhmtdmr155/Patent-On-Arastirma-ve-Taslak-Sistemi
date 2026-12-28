"""
PAT-0700-D01 & PAT-0700-D01-R01 Comprehensive Regression & Pre-Labeling Security Tests:
- Section 01 (R01): Human-label resilient production queue validation (0/1/2 + REVIEWED lifecycle)
  separated from frozen candidate manifests; isolated 0/1/2 acceptance + synthetic rejection.
- Section 02 (R01): Fail-closed pool generation guards (A: seed change, B: query change,
  C: dropped labeled candidate, D: corrupt CSV, E: duplicate pair_id, F: no auto-overwrite,
  LabelStore concurrent locking, optimistic conflict error, and microsecond backups).
- Section 03 (R01): Deterministic blind shuffled display order, standardized passages across
  ZERO/positive BM25, Turkish problem/mechanism aid without AI decision, safe skip on labeled
  and last records, and reopen persistence.
- Section 04 (R01): VERIFIED + UNKNOWN near-duplicate anti-leakage regression (ChatGPT finding).
- Section 05 (R01): Locked pre-registered experiment plan, full 20-query x 220-pair live BM25
  verification, domain-agnostic features, and dual pilot vs final-eval readiness.
- Section 06 (R01): Consistent HTML mirror narrowing across V1/V2/V3, legacy DB count separation,
  USPTO ODP known debt recording, and strict audit ZIP exclusion of JSONLs/active queues.
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from scripts.create_experiment_plan import (
    DEFAULT_PLAN_PATH,
    LOCKED_TEST_QUERY_IDS,
    build_locked_experiment_plan,
)
from scripts.generate_general_labeling_pool import (
    DEFAULT_QUERIES_PATH,
    DEFAULT_QUEUE_PATH,
    DEFAULT_SAFE_MANIFEST_PATH,
    DEFAULT_SUMMARY_PATH,
    FROZEN_PRODUCTION_MANIFEST_SHA256,
    GENERAL_MULTIDOMAIN_QUERIES,
    build_general_labeling_pool,
    verify_frozen_general_pool_integrity,
    write_queries_with_turkish_aids,
)
from src.data.providers.uspto_odp import USPTOOpenDataPortalProvider
from src.ml.dataset import PatentMLDataset, is_valid_iso_datetime
from src.ml.family_audit import resolve_cautious_family_metadata, summarize_family_audit
from src.ml.features import GENERAL_FEATURE_NAMES, GeneralFeatureExtractor
from src.ml.label_store import ConcurrentUpdateError, CorruptQueueError, LabelStore
from src.ml.readiness import ReadinessStatus, assess_ml_readiness
from src.ml.splitting import (
    family_aware_kfold_split,
    joint_query_family_split,
    partition_dev_and_locked_test_queries,
    query_aware_kfold_split,
)
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.catalog_search import PatentCatalogSearcher
from tools.labeling_app import build_blind_display_order, select_blind_passages

ROOT_DIR = Path(__file__).resolve().parent.parent


# ==============================================================================
# HTML MIRROR CONSISTENCY ACROSS V1 / V2 / V3 & LEGACY DB SEPARATION
# ==============================================================================


def test_section01_html_mirrors_consistently_narrowed_across_all_versions() -> None:
    v1_eng = BM25SearchEngine.from_corpus_version("BASELINE_V1")
    v1_res, v1_cov = v1_eng.search_with_coverage("soil moisture sensor irrigation", top_k_patents=34)
    assert len(v1_res) > 0
    assert all(r.text_availability_status == "HTML_SNIPPET_VERIFIED_ONLY" for r in v1_res)
    assert all(r.rag_evidence_eligible is False for r in v1_res)
    assert v1_cov.claims_and_description_verified_count == 0
    assert v1_cov.html_snippet_only_count == 34
    assert v1_cov.rag_evidence_eligible_count == 0

    v2_eng = BM25SearchEngine.from_corpus_version("MULTIDOMAIN_V2")
    v2_res, v2_cov = v2_eng.search_with_coverage("battery sensor vision soil", top_k_patents=109)
    assert v2_cov.claims_and_description_verified_count == 60
    assert v2_cov.html_snippet_only_count == 49
    assert v2_cov.rag_evidence_eligible_count == 60
    v2_html_hit = next((r for r in v2_res if r.publication_number == "US10664562B2"), None)
    assert v2_html_hit is not None
    assert v2_html_hit.source_verification_status == "LOCAL_HTML_SNIPPET_VERIFIED_ONLY"
    assert v2_html_hit.text_availability_status == "HTML_SNIPPET_VERIFIED_ONLY"
    assert v2_html_hit.rag_evidence_eligible is False

    v2_hupd_eng_res = v2_eng.search("MULTI-FUNCTION HEALTH MONITOR", top_k_patents=50)
    v2_hupd_hit = next((r for r in v2_hupd_eng_res if r.publication_number == "US20160113520A1"), None)
    assert v2_hupd_hit is not None
    assert v2_hupd_hit.text_availability_status == "CLAIMS_AND_DESCRIPTION_VERIFIED"
    assert v2_hupd_hit.rag_evidence_eligible is True

    v3_eng = BM25SearchEngine.from_corpus_version("GENERAL_V3")
    _, v3_cov = v3_eng.search_with_coverage("cluster memory network", top_k_patents=10)
    assert v3_cov.claims_and_description_verified_count == 560
    assert v3_cov.html_snippet_only_count == 49
    assert v3_cov.rag_evidence_eligible_count == 560


def test_section01_catalog_searcher_separates_legacy_db_counts_from_effective_counts() -> None:
    searcher = PatentCatalogSearcher()
    _, cov = searcher.search("battery sensor", limit=5)
    assert cov.legacy_catalog_claims_verified_count == 575
    assert cov.claims_and_description_verified_count == 560
    assert cov.html_snippet_only_count == 49
    assert cov.rag_evidence_eligible_count == 560


# ==============================================================================
# R01 SECTION 01: REAL HUMAN LABEL COMPATIBILITY & FROZEN MANIFEST SEPARATION
# ==============================================================================


def _validate_queue_rows_lifecycle_and_membership(queue_rows: list[dict], manifest_pids: set[str]) -> None:
    assert len(queue_rows) == 220
    pair_ids = [r["pair_id"] for r in queue_rows]
    assert len(pair_ids) == len(set(pair_ids)), "Duplicate pair_id found in active general pool!"
    assert set(pair_ids) == manifest_pids, "Active queue pair_ids diverged from frozen manifest!"

    for r in queue_rows:
        lbl = str(r.get("human_relevance_label") or "").strip()
        status = str(r.get("review_status") or "").strip()
        rev_id = str(r.get("reviewer_id") or "").strip()
        rev_at = str(r.get("reviewed_at") or "").strip()
        assert lbl in {"", "0", "1", "2"}, f"Unauthorized/synthetic label format in {r['pair_id']}: {lbl}"
        if lbl in {"0", "1", "2"}:
            assert status == "REVIEWED", f"Labeled pair {r['pair_id']} must have REVIEWED status"
            assert rev_id != "", f"Labeled pair {r['pair_id']} missing reviewer_id"
            assert is_valid_iso_datetime(rev_at), f"Labeled pair {r['pair_id']} has invalid ISO reviewed_at: {rev_at}"
        else:
            assert status == "PENDING_HUMAN_REVIEW"
            assert rev_id == ""
            assert rev_at == ""


def test_section03_04_general_pool_integrity_zero_duplicates_and_no_title_copy() -> None:
    """
    Validates frozen candidate manifest AND active general annotation store without failing
    when legitimate human annotations ('0', '1', '2' + REVIEWED) are recorded in production.
    """
    assert DEFAULT_QUERIES_PATH.exists()
    assert DEFAULT_QUEUE_PATH.exists()
    assert DEFAULT_SAFE_MANIFEST_PATH.exists()
    assert DEFAULT_SUMMARY_PATH.exists()

    with open(DEFAULT_QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = list(csv.DictReader(f))
    assert len(queries) == 20
    domains = {q["domain_id"] for q in queries}
    assert domains == {f"DOMAIN_0{i}" for i in range(1, 8)}

    v3_patents_path = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl"
    titles_lower = {
        json.loads(line).get("title", "").strip().lower()
        for line in v3_patents_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for q in queries:
        assert q["creation_source"] in {
            "LLM_ASSISTED_DRAFT",
            "EXISTING_V1_QUERY:Q07",
            "EXISTING_V1_QUERY:Q08",
            "EXISTING_V1_QUERY:Q16",
        } or q["creation_source"].startswith("EXISTING_V2_DRAFT:")
        assert q["query_text"].strip().lower() not in titles_lower
        assert str(q.get("technical_problem_tr") or "").strip() != ""
        assert str(q.get("target_mechanism_tr") or "").strip() != ""

    with open(DEFAULT_SAFE_MANIFEST_PATH, "r", encoding="utf-8") as f:
        m_reader = csv.DictReader(f)
        m_cols = set(m_reader.fieldnames or [])
        m_rows = list(m_reader)
    assert len(m_rows) == 220
    assert m_cols.isdisjoint({"abstract", "description", "claims", "human_relevance_label", "patent_title", "query_text"})
    manifest_pids = {r["pair_id"] for r in m_rows}
    assert len(manifest_pids) == 220

    strata = {r["sampling_stratum"] for r in m_rows}
    assert strata == {"HIGH_BM25", "MID_LOW_BM25", "HARD_NEGATIVE_CONTROL", "ZERO_BM25_CONTROL"}
    pilot_rows = [r for r in m_rows if r["pilot_batch"] == "PILOT_SESSION_01"]
    assert len(pilot_rows) == 28
    assert len({r["domain_id"] for r in pilot_rows}) == 7

    with open(DEFAULT_QUEUE_PATH, "r", encoding="utf-8") as f:
        queue_rows = list(csv.DictReader(f))
    _validate_queue_rows_lifecycle_and_membership(queue_rows, manifest_pids)


def test_r01_01_production_validation_accepts_0_1_2_and_blocks_synthetic(tmp_path: Path) -> None:
    """Isolated fixture proving entering real 0, 1, 2 labels passes queue & dataset validation cleanly."""
    iso_queue = tmp_path / "general_queue_with_labels.csv"
    shutil.copy(DEFAULT_QUEUE_PATH, iso_queue)
    manifest_pids = {r["pair_id"] for r in csv.DictReader(open(DEFAULT_SAFE_MANIFEST_PATH, encoding="utf-8"))}

    store = LabelStore(queue_path=iso_queue)
    recs = store.load_records(strict=True)
    store.update_label(recs[0]["pair_id"], label="0", reviewer_id="mehmet_demir", notes="Off-domain")
    store.update_label(recs[1]["pair_id"], label="1", reviewer_id="mehmet_demir", notes="Partial subsystem")
    store.update_label(recs[2]["pair_id"], label="2", reviewer_id="mehmet_demir", notes="Direct match")

    updated_rows = store.load_records(strict=True)
    _validate_queue_rows_lifecycle_and_membership(updated_rows, manifest_pids)

    ds = PatentMLDataset(
        queries_path=DEFAULT_QUERIES_PATH,
        queue_path=iso_queue,
        patents_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        chunks_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
    )
    labeled = ds.get_labeled_pairs(strict_lifecycle=True)
    assert len(labeled) == 3
    assert {r["human_relevance_label"] for r in labeled} == {"0", "1", "2"}

    # Inject synthetic invalid label -> strict load MUST reject fail-closed
    bad_rows = store.load_records()
    bad_rows[5]["human_relevance_label"] = "AUTO_2"
    bad_rows[5]["review_status"] = "REVIEWED"
    with open(iso_queue, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bad_rows[0].keys()))
        w.writeheader()
        w.writerows(bad_rows)
    with pytest.raises(CorruptQueueError):
        store.load_records(strict=True)


# ==============================================================================
# R01 SECTION 02: FROZEN POOL SAFETY & CONCURRENT WRITE PROTECTION (A - F)
# ==============================================================================


def test_r01_02_pool_regeneration_fail_closed_A_to_F(tmp_path: Path) -> None:
    """
    Isolated tests A-F:
    A) Seed change dropping a labeled candidate -> RuntimeError (aborts safely).
    B) Query text change on a labeled pair -> ValueError (never carries stale label).
    C) Labeled candidate excluded -> RuntimeError (aborts safely).
    D) Corrupt CSV on disk -> CorruptQueueError (never regenerates over corruption).
    E) Duplicate pair_id on disk -> CorruptQueueError.
    F) Default overwrite_existing=False blocked, concurrent LabelStore thread locking preserves all
       updates, stale expected_previous_label raises ConcurrentUpdateError, and create_backup works.
    """
    q_csv = tmp_path / "queries.csv"
    queue_csv = tmp_path / "queue.csv"
    man_csv = tmp_path / "manifest.csv"
    sum_json = tmp_path / "summary.json"

    shutil.copy(DEFAULT_QUERIES_PATH, q_csv)
    shutil.copy(DEFAULT_QUEUE_PATH, queue_csv)
    shutil.copy(DEFAULT_SAFE_MANIFEST_PATH, man_csv)

    # F1: Default overwrite_existing=False blocks accidental overwrite
    with pytest.raises(FileExistsError):
        build_general_labeling_pool(q_csv, queue_csv, man_csv, sum_json, overwrite_existing=False)

    # Enter one real label on a MID_LOW_BM25 record (likely shifted by a different seed)
    store = LabelStore(queue_path=queue_csv)
    recs = store.load_records(strict=True)
    target_row = next(r for r in recs if r["sampling_stratum"] == "MID_LOW_BM25")
    target_pid = target_row["pair_id"]
    target_pub = target_row["publication_number"]
    assert store.update_label(target_pid, label="2", reviewer_id="auditor") is True
    pre_bytes = queue_csv.read_bytes()

    # A) Seed change dropping the labeled MID_LOW_BM25 pair -> fail closed
    with pytest.raises(RuntimeError, match="would drop"):
        build_general_labeling_pool(
            q_csv, queue_csv, man_csv, sum_json, seed=999999, overwrite_existing=True
        )
    assert queue_csv.read_bytes() == pre_bytes

    # B) Query text change on labeled pair -> fail closed, never carries stale label
    modified_queries = [dict(q) for q in GENERAL_MULTIDOMAIN_QUERIES]
    for q in modified_queries:
        if q["query_id"] == target_row["query_id"]:
            q["query_text"] = q["query_text"] + " modified"
    with pytest.raises(ValueError, match="query_text changed"):
        build_general_labeling_pool(
            q_csv, queue_csv, man_csv, sum_json, overwrite_existing=True, queries_override=modified_queries
        )
    assert queue_csv.read_bytes() == pre_bytes

    # C) Labeled candidate excluded -> fail closed
    with pytest.raises(RuntimeError, match="would drop"):
        build_general_labeling_pool(
            q_csv, queue_csv, man_csv, sum_json, overwrite_existing=True, drop_publications={target_pub}
        )
    assert queue_csv.read_bytes() == pre_bytes

    # F2: Concurrent thread-locked writes on distinct pair_ids lose ZERO updates
    distinct_pids = [r["pair_id"] for r in recs[:6] if r["pair_id"] != target_pid][:4]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [
            ex.submit(store.update_label, pid, str(idx % 3), f"rev_{idx}")
            for idx, pid in enumerate(distinct_pids)
        ]
        assert all(f.result() for f in futures)

    after_concurrent = {r["pair_id"]: r for r in store.load_records(strict=True)}
    assert after_concurrent[target_pid]["human_relevance_label"] == "2"
    for idx, pid in enumerate(distinct_pids):
        assert after_concurrent[pid]["human_relevance_label"] == str(idx % 3)

    # Optimistic stale write guard raises ConcurrentUpdateError
    with pytest.raises(ConcurrentUpdateError):
        store.update_label(target_pid, label="0", reviewer_id="stale", expected_previous_label="")

    # Local backup creation works
    bpath = store.create_backup()
    assert bpath is not None and bpath.exists()

    # E) Duplicate pair_id rejected fail-closed
    dup_queue = tmp_path / "dup_queue.csv"
    lines = queue_csv.read_text(encoding="utf-8").splitlines()
    dup_queue.write_text("\n".join([lines[0], lines[1], lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(CorruptQueueError, match="Duplicate pair_id"):
        build_general_labeling_pool(q_csv, dup_queue, man_csv, sum_json, overwrite_existing=True)

    # D) Corrupt CSV rejected fail-closed
    corrupt_queue = tmp_path / "corrupt_queue.csv"
    corrupt_queue.write_text("bad_col1,bad_col2\n1,2\n", encoding="utf-8")
    with pytest.raises(CorruptQueueError, match="Corrupt queue CSV"):
        build_general_labeling_pool(q_csv, corrupt_queue, man_csv, sum_json, overwrite_existing=True)


# ==============================================================================
# R01 SECTION 05: FULL 20-QUERY x 220-PAIR REAL BM25 VERIFICATION
# ==============================================================================


def test_section04_full_220_pairs_real_bm25_audit(tmp_path: Path) -> None:
    """Audits ALL 20 queries and ALL 220 candidate pairs against live BM25SearchEngine(GENERAL_V3)."""
    eng = BM25SearchEngine.from_corpus_version("GENERAL_V3")
    with open(DEFAULT_QUEUE_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 220

    rows_by_q: dict[str, list[dict]] = {}
    for r in rows:
        rows_by_q.setdefault(r["query_id"], []).append(r)
    assert len(rows_by_q) == 20

    for q_obj in GENERAL_MULTIDOMAIN_QUERIES:
        qid = q_obj["query_id"]
        live_res = eng.search(q_obj["query_text"], top_k_patents=609)
        score_map = {r.publication_number: r.bm25_score for r in live_res}
        rank_map = {r.publication_number: idx + 1 for idx, r in enumerate(live_res)}

        q_rows = rows_by_q[qid]
        assert len(q_rows) == 11
        for r in q_rows:
            pub = r["publication_number"]
            stratum = r["sampling_stratum"]
            if stratum in {"HIGH_BM25", "MID_LOW_BM25"}:
                assert pub in score_map
                assert float(r["bm25_score"]) == pytest.approx(score_map[pub], abs=1e-4)
                assert int(r["bm25_rank"]) == rank_map[pub]
                assert float(r["bm25_score"]) > 0.0
                assert r["bm25_candidate"] == "True"
            elif stratum == "ZERO_BM25_CONTROL":
                assert pub not in score_map
                assert float(r["bm25_score"]) == 0.0
                assert r["bm25_candidate"] == "False"
                assert r["bm25_rank"] == ""
            else:  # HARD_NEGATIVE_CONTROL
                expected_sc = score_map.get(pub, 0.0)
                assert float(r["bm25_score"]) == pytest.approx(expected_sc, abs=1e-4)

    # Fresh build into empty tmp_path produces 0 initial labels
    summary = build_general_labeling_pool(
        output_queries_path=tmp_path / "q.csv",
        output_queue_path=tmp_path / "queue.csv",
        output_safe_manifest_path=tmp_path / "man.csv",
        output_summary_path=tmp_path / "sum.json",
    )
    assert summary["total_candidate_pairs"] == 220
    assert summary["human_labels_count"] == 0


# ==============================================================================
# R01 SECTION 04: VERIFIED + UNKNOWN NEAR-DUPLICATE REGRESSION
# ==============================================================================


def test_r01_04_verified_unknown_near_duplicate_regression() -> None:
    """
    ChatGPT independent finding regression:
    A VERIFIED publication and an UNKNOWN publication sharing normalized application_number,
    title, and abstract prefix MUST share the same anti-leakage evaluation_group_id while the
    UNKNOWN publication MUST NOT be promoted to VERIFIED.
    """
    sample_records = [
        {
            "publication_number": "US7836910B2",  # In VERIFIED_FAMILIES
            "application_number": "US11/097,061",
            "title": "Soil moisture sensor and controller",
            "abstract": "Moisture sensor devices and methods are disclosed herein with capacitive probe electronics.",
            "source_url": "https://patents.google.com/patent/US7836910B2/en",
        },
        {
            "publication_number": "US20160999999A1",  # UNKNOWN V3 publication matching app/title/abstract
            "application_number": "11097061",
            "title": "  SOIL MOISTURE SENSOR AND CONTROLLER ",
            "abstract": "Moisture sensor devices and methods are disclosed herein with capacitive probe electronics.",
            "source_url": "https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/sample-jan-2016.tar.gz#sample/2016/11097061.json",
        },
        {
            "publication_number": "US20160888888A1",  # Distinct unrelated UNKNOWN publication
            "application_number": "15999888",
            "title": "Cryogenic superconducting microwave waveguide",
            "abstract": "A superconducting niobium microwave cavity operating at millikelvin temperatures.",
            "source_url": "https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/sample-jan-2016.tar.gz#sample/2016/15999888.json",
        },
    ]

    resolved = resolve_cautious_family_metadata(sample_records)
    summary = summarize_family_audit(resolved)

    assert resolved["US7836910B2"]["family_verification_status"] == "VERIFIED"
    assert resolved["US20160999999A1"]["family_verification_status"] != "VERIFIED"
    assert resolved["US20160999999A1"]["family_verification_status"] == "SUSPECTED_CLUSTER_UNVERIFIED"
    assert resolved["US7836910B2"]["evaluation_group_id"] == resolved["US20160999999A1"]["evaluation_group_id"]
    assert resolved["US20160999999A1"]["evaluation_group_id"] != resolved["US20160888888A1"]["evaluation_group_id"]
    assert summary["conflicting_family_links_count"] == 1


# ==============================================================================
# R01 SECTION 05: EXPERIMENT PLAN, SPLITS, FEATURES & DUAL READINESS
# ==============================================================================


def test_r01_05_locked_experiment_plan_splits_features_and_dual_readiness(tmp_path: Path) -> None:
    assert DEFAULT_PLAN_PATH.exists()
    plan = build_locked_experiment_plan(output_plan_path=tmp_path / "plan.json")
    assert plan["total_frozen_pairs"] == 220
    assert plan["family_audit_evaluation_group_drift_count"] == 0
    assert plan["query_partition"]["pilot_overlap_with_locked_test_queries"] == []
    assert plan["query_partition"]["dev_pairs_count"] == 143
    assert plan["query_partition"]["locked_final_test_pairs_count"] == 77
    assert plan["protocols"]["protocol_C_joint_2d_default_on_220"]["bipartite_components_count"] == 1
    assert plan["protocols"]["protocol_C_joint_2d_default_on_220"]["dropped_cross_boundary_count"] == 17

    # Features: domain-agnostic & train-only fit
    fe = GeneralFeatureExtractor(avg_corpus_word_count=2000.0)
    agri_patent = {"title": "Drip valve", "abstract": "Soil irrigation", "description": "watering " * 200, "cpc_codes": ["A01G25/16"]}
    soft_patent = {"title": "Distributed Cluster Index", "abstract": "Fault tolerant object memory index", "description": "distributed memory " * 100, "cpc_codes": ["G06F3/06", "H04L67/10"]}
    f_agri = fe.extract_features_for_pair("distributed cluster object memory", agri_patent, 0.0, 10.0, query_target_cpcs="G06F3,H04L67")
    f_soft = fe.extract_features_for_pair("distributed cluster object memory", soft_patent, 9.5, 10.0, query_target_cpcs="G06F3,H04L67")
    assert list(f_soft.keys()) == GENERAL_FEATURE_NAMES
    assert f_agri["query_cpc_alignment"] == 0.0
    assert f_soft["query_cpc_alignment"] == 1.0

    fe_fitted = GeneralFeatureExtractor().fit(
        [{"query_id": "Q1", "query_text": "distributed cluster", "publication_number": "P1", "bm25_score": 5.0}],
        patent_lookup={"P1": soft_patent},
        query_lookup={"Q1": {"query_text": "distributed cluster", "target_cpc_prefixes": "G06F3"}},
    )
    assert fe_fitted.transform_standardized(np.array([fe_fitted.to_vector(f_soft)])).shape == (1, len(GENERAL_FEATURE_NAMES))

    # 3 Split protocols + locked query isolation
    synth_records = [{"pair_id": f"Q{qi}_P{fi}", "query_id": f"Q{qi}", "evaluation_group_id": f"G{fi}"} for qi in range(1, 7) for fi in range(1, 5)]
    for tr, te in query_aware_kfold_split(synth_records, n_splits=3):
        assert {synth_records[i]["query_id"] for i in tr}.isdisjoint({synth_records[i]["query_id"] for i in te})
    for tr, te in family_aware_kfold_split(synth_records, n_splits=3):
        assert {synth_records[i]["evaluation_group_id"] for i in tr}.isdisjoint({synth_records[i]["evaluation_group_id"] for i in te})
    joint = joint_query_family_split(synth_records, test_query_ratio=0.33, seed=42)
    assert {synth_records[i]["query_id"] for i in joint["train_indices"]}.isdisjoint({synth_records[i]["query_id"] for i in joint["test_indices"]})
    iso = partition_dev_and_locked_test_queries(synth_records, {"Q6"})
    assert all(synth_records[i]["query_id"] != "Q6" for i in iso["dev_indices"])

    # Dual readiness on an isolated empty copy (never breaks when production labeling starts)
    empty_pool = tmp_path / "empty_pool.csv"
    rows = list(csv.DictReader(open(DEFAULT_QUEUE_PATH, encoding="utf-8")))
    for r in rows:
        r["human_relevance_label"] = ""
        r["reviewer_id"] = ""
        r["review_status"] = "PENDING_HUMAN_REVIEW"
        r["reviewed_at"] = ""
    with open(empty_pool, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ds = PatentMLDataset(
        queries_path=DEFAULT_QUERIES_PATH,
        queue_path=empty_pool,
        patents_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        chunks_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
    )
    rep = assess_ml_readiness(ds, locked_test_query_ids=set(LOCKED_TEST_QUERY_IDS))
    assert rep["status"] == ReadinessStatus.NOT_READY.value
    assert rep["labeled_count"] == 0
    div = rep["diversity_breakdown"]
    assert div["pilot_training_readiness"]["ready"] is False
    assert div["scientific_final_evaluation_readiness"]["ready"] is False
    assert div["scientific_final_evaluation_readiness"]["locked_test_total_pairs"] == 77


# ==============================================================================
# R01 SECTION 03: BLIND SHUFFLE, STANDARDIZED PASSAGES, SAFE SKIP & REOPEN
# ==============================================================================


def test_r01_03_blind_display_order_uniform_passages_and_safe_skip(tmp_path: Path) -> None:
    raw_rows = list(csv.DictReader(open(DEFAULT_QUEUE_PATH, encoding="utf-8")))
    shuffled = build_blind_display_order(raw_rows, seed=20261201, enabled=True)
    assert len(shuffled) == 220
    assert [r["pair_id"] for r in shuffled] != [r["pair_id"] for r in raw_rows]
    # Reproducible across reruns
    assert [r["pair_id"] for r in shuffled] == [r["pair_id"] for r in build_blind_display_order(raw_rows, seed=20261201, enabled=True)]
    # First 10 displayed items should span multiple strata (not all HIGH_BM25)
    assert len({r["sampling_stratum"] for r in shuffled[:10]}) >= 3

    app_path = ROOT_DIR / "tools" / "labeling_app.py"
    temp_queue = tmp_path / "blind_test_queue.csv"
    shutil.copy(DEFAULT_QUEUE_PATH, temp_queue)

    # Pre-label shuffled[0] so we verify skipping an already-labeled pair does NOT delete its label
    first_pid = shuffled[0]["pair_id"]
    second_pid = shuffled[1]["pair_id"]
    store = LabelStore(queue_path=temp_queue)
    store.update_label(first_pid, label="2", reviewer_id="pre_user")

    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.session_state["custom_queue_path"] = temp_queue
    at.session_state["custom_queries_path"] = DEFAULT_QUERIES_PATH
    at.session_state["custom_patents_path"] = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl"
    at.session_state["custom_chunks_path"] = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl"
    at.run()

    assert len(at.exception) == 0
    assert not any("BM25 Skoru" in m.label for m in at.metric)
    # Uniform passage expander + Turkish query aid rendered without AI relevance suggestion
    assert any("Belge Teknik Pasajları" in ex.label for ex in at.expander)
    assert any("TR Yardım" in md.value for md in at.markdown)

    # First displayed card MUST match shuffled[0] (blind order active)
    assert any(first_pid in md.value for md in at.markdown)

    # Click Skip on already-labeled first_pid -> MUST advance to second_pid AND keep first_pid == '2'
    skip_btn = next(b for b in at.button if "Emin Değilim" in b.label)
    assert skip_btn.disabled is False
    skip_btn.click().run()
    assert at.session_state["current_index"] == 1
    assert any(second_pid in md.value for md in at.markdown)
    assert store.get_record(first_pid)["human_relevance_label"] == "2"

    # Save label 1 on second_pid -> saves & moves to index 2
    radio1 = next(r for r in at.radio if "İlgililik Seviyesi" in r.label)
    radio1.set_value(radio1.options[1]).run()
    save_btn = next(b for b in at.button if "Etiketi Kaydet" in b.label)
    save_btn.click().run()
    assert at.session_state["current_index"] == 2
    saved_rec = store.get_record(second_pid)
    assert saved_rec["human_relevance_label"] == "1"
    assert saved_rec["review_status"] == "REVIEWED"

    # Also test Skip on the LAST record (index 219) works cleanly without disabled error
    at.session_state["current_index"] = len(shuffled) - 1
    at.run()
    last_skip = next(b for b in at.button if "Emin Değilim" in b.label)
    assert last_skip.disabled is False
    last_skip.click().run()
    assert at.session_state["current_index"] == 0

    # Reopen fresh AppTest -> second_pid preserves label '1' at index 1
    at2 = AppTest.from_file(str(app_path), default_timeout=20)
    at2.session_state["custom_queue_path"] = temp_queue
    at2.session_state["custom_queries_path"] = DEFAULT_QUERIES_PATH
    at2.session_state["custom_patents_path"] = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl"
    at2.session_state["custom_chunks_path"] = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl"
    at2.run()
    next(b for b in at2.button if "Sonraki" in b.label).click().run()
    radio_reopen = next(r for r in at2.radio if "İlgililik Seviyesi" in r.label)
    assert radio_reopen.value == radio_reopen.options[1]


# ==============================================================================
# R01 SECTION 06: AUDIT ZIP SANITIZATION & EXTERNAL DEBT RECORDING
# ==============================================================================


class _StubBytesResp:
    def __init__(self, data: dict):
        self._b = json.dumps(data).encode("utf-8")
        self.status = 200

    def read(self) -> bytes:
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_section01_external_provider_known_debt_behavior() -> None:
    """R08 v1.1.0 closed both old PAT-0700 known debts: non-integer count & missing bag now return MALFORMED_RESPONSE."""
    prov = USPTOOpenDataPortalProvider(api_key="k", min_interval_seconds=0.0)
    with patch("src.data.providers.uspto_odp.urlopen", return_value=_StubBytesResp({"count": "invalid", "patentFileWrapperDataBag": []})):
        res_bad_count = prov.discover_with_status("battery sensor", user_confirmed=True)
        assert res_bad_count["status"] == "MALFORMED_RESPONSE"
        assert res_bad_count["results"] == []

    with patch("src.data.providers.uspto_odp.urlopen", return_value=_StubBytesResp({"unexpectedKey": []})):
        res = prov.discover_with_status("battery sensor", user_confirmed=True)
        assert res["status"] == "MALFORMED_RESPONSE"
        assert res["results"] == []


def test_r01_06_audit_zip_config_strictly_excludes_jsonl_and_active_queues() -> None:
    from scripts import create_audit_zip

    assert ".jsonl" in create_audit_zip.FORBIDDEN_EXTENSIONS
    for name in (
        "labeling_queue.csv",
        "general_multidomain_labeling_queue.csv",
        "multidomain_labeling_queue.csv",
        "multidomain_retired_queue.csv",
        "test_multidomain_retired_queue.csv",
        "balanced_candidate_pool_200.csv",
        "PAT-0700-D01-R01_code_audit.zip",
        "PAT-0700-D01-R02_code_audit.zip",
    ):
        assert name in create_audit_zip.FORBIDDEN_NAMES
    assert not any(f.endswith(".jsonl") for f in create_audit_zip.INCLUDED_FILES)
    assert not any(f.endswith("multidomain_retired_queue.csv") for f in create_audit_zip.INCLUDED_FILES)


# ==============================================================================
# R02 SECTIONS 01-04: READINESS ISOLATION, LABELSTORE SAFETY, FREEZE & BLIND PASSAGES
# ==============================================================================


def _build_in_memory_general_dataset(base_rows: list[dict], patents: dict, queries: dict, label_selector) -> PatentMLDataset:
    ds = PatentMLDataset.__new__(PatentMLDataset)
    ds.queries = dict(queries)
    ds.patents = dict(patents)
    ds.chunks = {}
    q_rows = []
    for idx, src_row in enumerate(base_rows):
        row = dict(src_row)
        lbl = label_selector(idx, row)
        if lbl is not None:
            row["human_relevance_label"] = str(lbl)
            row["review_status"] = "REVIEWED"
            row["reviewer_id"] = "fixture_auditor"
            row["reviewed_at"] = "2026-12-01T01:00:00+00:00"
        else:
            row["human_relevance_label"] = ""
            row["review_status"] = "PENDING_HUMAN_REVIEW"
            row["reviewer_id"] = ""
            row["reviewed_at"] = ""
        q_rows.append(row)
    ds.queue = q_rows
    return ds


def test_r02_01_readiness_dev_test_isolation_all_eight_cases(tmp_path: Path) -> None:
    """
    Covers ALL 8 mandatory readiness isolation regression tests + ChatGPT Findings A & B
    on isolated in-memory 220-pair fixtures (zero real human labels mutated):
    1) 0 dev + 77 test -> status == NOT_READY, pilot_training_readiness.ready is False
    2) Insufficient dev (30) + 77 test -> training PARTIAL / ready False, final ready False
    3) Complete dev (143) + incomplete test (76/77) -> pilot ready True, final ready False
    4) Complete dev (143) + complete test (77/77) + valid plan -> final ready True
    5) Missing/empty locked_test_query_ids (Finding A) -> final ready False (even at 220/220)
    6) Unknown query in locked_test_query_ids (Finding B) -> final ready False
    7) Missing frozen test candidate or tampered plan hash -> final ready False
    8) Changing test labels never changes dev readiness counts, distributions, or pilot status
    """
    base_ds = PatentMLDataset(
        queries_path=DEFAULT_QUERIES_PATH,
        queue_path=DEFAULT_QUEUE_PATH,
        patents_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        chunks_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
    )
    base_rows = base_ds.queue
    locked_set = set(LOCKED_TEST_QUERY_IDS)

    # 1) 0 dev + 77 locked test labels -> STRICTLY NOT_READY for training
    ds_0dev_77test = _build_in_memory_general_dataset(
        base_rows, base_ds.patents, base_ds.queries,
        lambda idx, r: str(idx % 3) if r["query_id"] in locked_set else None,
    )
    rep1 = assess_ml_readiness(ds_0dev_77test, locked_test_query_ids=locked_set)
    assert rep1["status"] == ReadinessStatus.NOT_READY.value
    assert rep1["labeled_count"] == 0
    assert rep1["diversity_breakdown"]["pilot_training_readiness"]["ready"] is False
    assert rep1["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # 2) Insufficient dev (30 labels) + 77 test -> pilot PARTIAL (not READY), final False
    dev_indices_30 = [i for i, r in enumerate(base_rows) if r["query_id"] not in locked_set][:30]
    dev_idx_set_30 = set(dev_indices_30)
    ds_30dev_77test = _build_in_memory_general_dataset(
        base_rows, base_ds.patents, base_ds.queries,
        lambda idx, r: str(idx % 3) if (r["query_id"] in locked_set or idx in dev_idx_set_30) else None,
    )
    rep2 = assess_ml_readiness(ds_30dev_77test, locked_test_query_ids=locked_set)
    assert rep2["status"] == ReadinessStatus.PARTIAL.value
    assert rep2["labeled_count"] == 30
    assert rep2["diversity_breakdown"]["pilot_training_readiness"]["ready"] is False
    assert rep2["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # 3) Complete 143 dev + incomplete 76/77 test -> pilot ready True, final False
    test_indices = [i for i, r in enumerate(base_rows) if r["query_id"] in locked_set]
    incomplete_test_set = set(test_indices[:-1])
    ds_143dev_76test = _build_in_memory_general_dataset(
        base_rows, base_ds.patents, base_ds.queries,
        lambda idx, r: str(idx % 3) if (r["query_id"] not in locked_set or idx in incomplete_test_set) else None,
    )
    rep3 = assess_ml_readiness(ds_143dev_76test, locked_test_query_ids=locked_set)
    assert rep3["status"] == ReadinessStatus.READY.value
    assert rep3["labeled_count"] == 143
    assert rep3["diversity_breakdown"]["pilot_training_readiness"]["ready"] is True
    assert rep3["diversity_breakdown"]["scientific_final_evaluation_readiness"]["locked_test_100_percent_complete"] is False
    assert rep3["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # 4) Complete 143 dev + complete 77/77 test + valid plan -> BOTH ready True
    ds_220 = _build_in_memory_general_dataset(
        base_rows, base_ds.patents, base_ds.queries,
        lambda idx, r: str(idx % 3),
    )
    rep4 = assess_ml_readiness(ds_220, locked_test_query_ids=locked_set)
    assert rep4["status"] == ReadinessStatus.READY.value
    assert rep4["labeled_count"] == 143
    assert rep4["diversity_breakdown"]["pilot_training_readiness"]["ready"] is True
    fin4 = rep4["diversity_breakdown"]["scientific_final_evaluation_readiness"]
    assert fin4["locked_test_100_percent_complete"] is True
    assert fin4["locked_test_query_set_valid"] is True
    assert fin4["frozen_plan_integrity_valid"] is True
    assert fin4["ready"] is True

    # 5) Finding A: Missing or empty locked_test_query_ids even when 220/220 labeled -> final False
    for omitted in (None, set()):
        rep5 = assess_ml_readiness(ds_220, locked_test_query_ids=omitted)
        assert rep5["labeled_count"] == 143  # Frozen plan STILL prevents test leakage into dev count!
        assert rep5["diversity_breakdown"]["scientific_final_evaluation_readiness"]["locked_test_query_set_valid"] is False
        assert rep5["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # Even with 0 dev + 77 test and omitted locked_test_query_ids=None, training stays NOT_READY
    rep5b = assess_ml_readiness(ds_0dev_77test, locked_test_query_ids=None)
    assert rep5b["status"] == ReadinessStatus.NOT_READY.value
    assert rep5b["labeled_count"] == 0

    # 6) Finding B: Unknown/partial locked_test_query_ids -> final False
    rep6 = assess_ml_readiness(ds_220, locked_test_query_ids={"GMQ-03", "MISSING"})
    assert rep6["diversity_breakdown"]["scientific_final_evaluation_readiness"]["locked_test_query_set_valid"] is False
    assert rep6["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # 7) Missing frozen test candidate OR tampered plan manifest hash -> final False
    ds_missing_test_cand = _build_in_memory_general_dataset(
        base_rows, base_ds.patents, base_ds.queries, lambda idx, r: str(idx % 3)
    )
    drop_idx = next(i for i, r in enumerate(ds_missing_test_cand.queue) if r["query_id"] in locked_set)
    ds_missing_test_cand.queue.pop(drop_idx)
    rep7a = assess_ml_readiness(ds_missing_test_cand, locked_test_query_ids=locked_set)
    assert rep7a["diversity_breakdown"]["scientific_final_evaluation_readiness"]["frozen_plan_integrity_valid"] is False
    assert rep7a["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    bad_plan_path = tmp_path / "tampered_plan.json"
    tampered_plan = json.loads(DEFAULT_PLAN_PATH.read_text(encoding="utf-8"))
    tampered_plan["frozen_pool_manifest_sha256"] = "0" * 64
    bad_plan_path.write_text(json.dumps(tampered_plan), encoding="utf-8")
    rep7b = assess_ml_readiness(ds_220, locked_test_query_ids=locked_set, experiment_plan_path=bad_plan_path)
    assert rep7b["diversity_breakdown"]["scientific_final_evaluation_readiness"]["frozen_plan_integrity_valid"] is False
    assert rep7b["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # 8) Modifying all 77 test labels does NOT change ANY dev readiness result or class distribution
    ds_220_alt_test = _build_in_memory_general_dataset(
        base_rows, base_ds.patents, base_ds.queries,
        lambda idx, r: "2" if r["query_id"] in locked_set else str(idx % 3),
    )
    rep8 = assess_ml_readiness(ds_220_alt_test, locked_test_query_ids=locked_set)
    assert rep8["status"] == rep4["status"]
    assert rep8["labeled_count"] == rep4["labeled_count"] == 143
    assert rep8["diversity_breakdown"]["class_distribution"] == rep4["diversity_breakdown"]["class_distribution"]
    assert rep8["diversity_breakdown"]["pilot_training_readiness"] == rep4["diversity_breakdown"]["pilot_training_readiness"]
    assert rep8["checks"] == rep4["checks"]


def test_r02_02_label_store_corruption_sha_unchanged_concurrency_and_lock_pid(tmp_path: Path) -> None:
    """
    Verifies ChatGPT Section 02 fixes on isolated temp files:
    - Physically missing columns (p1,q1,pub1,2,REVIEWED), extra columns, duplicate headers,
      and invalid REVIEWED/PENDING states raise CorruptQueueError and NEVER alter disk SHA-256.
    - Same-second same-label notes/reviewer updates strictly bump microsecond reviewed_at and
      block stale expected_reviewed_at / expected_reviewer_id / expected_previous_notes on both
      update_label() and clear_label().
    - Active PID lock >30s old is NOT blindly unlinked; raises TimeoutError fail-closed.
    """
    # Exact ChatGPT missing-columns counter-example
    bad_missing = tmp_path / "missing_cols.csv"
    bad_missing.write_text(
        "pair_id,query_id,publication_number,human_relevance_label,review_status,reviewer_id,reviewed_at,review_notes\n"
        "p1,q1,pub1,2,REVIEWED\n",
        encoding="utf-8",
    )
    sha_before_missing = hashlib.sha256(bad_missing.read_bytes()).hexdigest()
    st_missing = LabelStore(queue_path=bad_missing)
    with pytest.raises(CorruptQueueError, match="missing column"):
        st_missing.load_records(strict=True)
    with pytest.raises(CorruptQueueError, match="missing column"):
        st_missing.update_label("p1", 1, "fixture")
    assert hashlib.sha256(bad_missing.read_bytes()).hexdigest() == sha_before_missing

    # Duplicate CSV header + extra column + conflicting PENDING metadata
    bad_dup_hdr = tmp_path / "dup_hdr.csv"
    bad_dup_hdr.write_text(
        "pair_id,query_id,publication_number,human_relevance_label,review_status,reviewer_id,reviewed_at,review_notes,reviewer_id\n"
        "p1,q1,pub1,,PENDING_HUMAN_REVIEW,,,,x\n",
        encoding="utf-8",
    )
    sha_dup = hashlib.sha256(bad_dup_hdr.read_bytes()).hexdigest()
    with pytest.raises(CorruptQueueError, match="(?i)duplicate csv header"):
        LabelStore(queue_path=bad_dup_hdr).load_records(strict=True)
    assert hashlib.sha256(bad_dup_hdr.read_bytes()).hexdigest() == sha_dup

    bad_pending = tmp_path / "bad_pending.csv"
    bad_pending.write_text(
        "pair_id,query_id,publication_number,human_relevance_label,review_status,reviewer_id,reviewed_at,review_notes\n"
        "p1,q1,pub1,,PENDING_HUMAN_REVIEW,ghost_rev,,\n",
        encoding="utf-8",
    )
    sha_pend = hashlib.sha256(bad_pending.read_bytes()).hexdigest()
    with pytest.raises(CorruptQueueError, match="PENDING record has conflicting"):
        LabelStore(queue_path=bad_pending).update_label("p1", 1, "fixture")
    assert hashlib.sha256(bad_pending.read_bytes()).hexdigest() == sha_pend

    # Sub-second same-label optimistic concurrency on update_label & clear_label
    conc_csv = tmp_path / "conc.csv"
    conc_csv.write_text(
        "pair_id,query_id,publication_number,human_relevance_label,review_status,reviewer_id,reviewed_at,review_notes\n"
        "p1,q1,pub1,,PENDING_HUMAN_REVIEW,,,\n",
        encoding="utf-8",
    )
    st = LabelStore(queue_path=conc_csv, lock_timeout_seconds=0.25)
    assert st.update_label("p1", 2, reviewer_id="rev_a", notes="first note") is True
    rec1 = st.get_record("p1")
    ts1 = rec1["reviewed_at"]

    # Same-second update with SAME label '2' but modified notes & reviewer_id
    assert st.update_label(
        "p1", 2, reviewer_id="rev_b", notes="updated note",
        expected_previous_label="2", expected_reviewed_at=ts1,
    ) is True
    rec2 = st.get_record("p1")
    ts2 = rec2["reviewed_at"]
    assert ts2 != ts1 and is_valid_iso_datetime(ts2)

    # Stale writer still holding ts1 or rev_a / first note MUST be rejected on BOTH update_label and clear_label
    with pytest.raises(ConcurrentUpdateError):
        st.update_label("p1", 2, reviewer_id="rev_a", notes="stale", expected_previous_label="2", expected_reviewed_at=ts1)
    with pytest.raises(ConcurrentUpdateError):
        st.update_label("p1", 2, reviewer_id="rev_a", notes="stale", expected_previous_label="2", expected_reviewer_id="rev_a", expected_previous_notes="first note")
    with pytest.raises(ConcurrentUpdateError):
        st.clear_label("p1", expected_previous_label="2", expected_reviewed_at=ts1)
    assert st.clear_label(
        "p1", expected_previous_label="2", expected_reviewed_at=ts2, expected_reviewer_id="rev_b", expected_previous_notes="updated note"
    ) is True

    # Active lock (>30s old mtime) held by a live OS PID MUST NOT be blindly stolen
    lock_file = conc_csv.with_name(f"{conc_csv.name}.lock")
    old_ts = time.time() - 60.0
    lock_file.write_text(f"{os.getpid()}:{old_ts:.6f}", encoding="utf-8")
    os.utime(lock_file, (old_ts, old_ts))
    try:
        with pytest.raises(TimeoutError):
            st.update_label("p1", 1, reviewer_id="waiter")
        assert lock_file.exists()
    finally:
        if lock_file.exists():
            lock_file.unlink()


def test_r02_03_frozen_production_pool_and_experiment_plan_immutable(tmp_path: Path) -> None:
    """Production POOL_D regeneration/overwrite and frozen plan overwrites are strictly blocked."""
    integrity = verify_frozen_general_pool_integrity()
    assert integrity["manifest_sha256"] == FROZEN_PRODUCTION_MANIFEST_SHA256
    assert integrity["total_pairs"] == 220
    assert integrity["pilot_pairs"] == 28
    assert integrity["total_queries"] == 20
    assert integrity["turkish_aids_complete"] is True

    with pytest.raises(PermissionError, match="FROZEN"):
        build_general_labeling_pool(overwrite_existing=True)
    with pytest.raises(PermissionError, match="FROZEN"):
        build_general_labeling_pool(preserve_existing_labels=False, overwrite_existing=True)
    with pytest.raises(PermissionError, match="preserve_existing_labels=False"):
        build_general_labeling_pool(
            output_queries_path=tmp_path / "q.csv",
            output_queue_path=tmp_path / "queue.csv",
            output_safe_manifest_path=tmp_path / "m.csv",
            output_summary_path=tmp_path / "s.json",
            preserve_existing_labels=False,
            overwrite_existing=True,
        )
    with pytest.raises(PermissionError, match="frozen"):
        write_queries_with_turkish_aids(DEFAULT_QUERIES_PATH)
    with pytest.raises(FileExistsError, match="Frozen locked experiment plan"):
        build_locked_experiment_plan(output_plan_path=DEFAULT_PLAN_PATH)


def test_r02_04_blind_passages_ignore_evidence_chunk_and_debug_mode_is_readonly(tmp_path: Path) -> None:
    """
    Verifies blind mode selects passages strictly from real document sections WITHOUT using
    evidence_chunk_id (identical for ZERO_BM25 and positive BM25), and enabling BM25 debug mode
    locks Save/Clear buttons read-only.
    """
    raw_rows = list(csv.DictReader(open(DEFAULT_QUEUE_PATH, encoding="utf-8")))
    shuffled = build_blind_display_order(raw_rows, seed=20261201, enabled=True)

    # Pick a patent from the queue that has >5 chunks and an evidence_chunk_id beyond chunk_order 4
    chunks_path = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl"
    chunks_by_pub: dict[str, list[dict]] = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ch = json.loads(line)
            chunks_by_pub.setdefault(ch["publication_number"], []).append(ch)

    late_ev_row = next(
        r for r in shuffled
        if r.get("evidence_chunk_id")
        and any(c["chunk_id"] == r["evidence_chunk_id"] and int(c.get("chunk_order") or 0) >= 6 for c in chunks_by_pub.get(r["publication_number"], []))
    )
    pub_chunks = chunks_by_pub[late_ev_row["publication_number"]]
    blind_selected = select_blind_passages(pub_chunks, max_passages=4)
    assert len(blind_selected) == 4
    assert late_ev_row["evidence_chunk_id"] not in {c["chunk_id"] for c in blind_selected}

    # AppTest on that exact pair in blind mode vs debug read-only mode
    temp_queue = tmp_path / "blind_r02_queue.csv"
    shutil.copy(DEFAULT_QUEUE_PATH, temp_queue)
    target_idx = next(i for i, r in enumerate(shuffled) if r["pair_id"] == late_ev_row["pair_id"])

    at = AppTest.from_file(str(ROOT_DIR / "tools" / "labeling_app.py"), default_timeout=20)
    at.session_state["custom_queue_path"] = temp_queue
    at.session_state["custom_queries_path"] = DEFAULT_QUERIES_PATH
    at.session_state["custom_patents_path"] = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl"
    at.session_state["custom_chunks_path"] = chunks_path
    at.run()
    # Navigate after initial filter signature initialization so late_ev_row is guaranteed on screen
    at.session_state["current_index"] = target_idx
    at.run()

    assert len(at.exception) == 0
    assert any(late_ev_row["pair_id"] in md.value for md in at.markdown)
    # Blind mode MUST expose full-text checkbox and remaining-passages expander, WITHOUT using evidence_chunk_id as primary
    assert any("tam göster" in chk.label for chk in at.checkbox)
    assert any("Tüm Kalan Belge Pasajları" in ex.label for ex in at.expander)
    assert not any(late_ev_row["evidence_chunk_id"] in cap.value for cap in at.caption)

    # Enable Audit/Debug mode -> Save and Clear buttons MUST be disabled (read-only)
    debug_chk = next(c for c in at.sidebar.checkbox if "Denetim Modu" in c.label)
    debug_chk.set_value(True).run()
    save_btn = next(b for b in at.button if "Etiketi Kaydet" in b.label)
    clear_btn = next(b for b in at.button if "Etiketi Sıfırla" in b.label)
    assert save_btn.disabled is True
    assert clear_btn.disabled is True
    assert any("SALT OKUNUR" in w.value for w in at.warning)


def test_eod_01_readiness_rejects_swapped_plan_and_missing_dev_candidate(tmp_path: Path) -> None:
    """
    ChatGPT PAT-EOD-20261201 Independent Counter-Examples:
    1) Swapping GMQ-02 and GMQ-03 between dev and locked test inside a plan copy
       without changing manifest hash MUST fail plan integrity AND block training readiness.
    2) Dropping dev query GMQ-02 candidates from queue MUST fail 220-pair integrity
       AND block both pilot training readiness and final evaluation readiness.
    """
    base_ds = PatentMLDataset(
        queries_path=DEFAULT_QUERIES_PATH,
        queue_path=DEFAULT_QUEUE_PATH,
        patents_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        chunks_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
    )
    ds_220 = _build_in_memory_general_dataset(
        base_ds.queue, base_ds.patents, base_ds.queries, lambda idx, r: str(idx % 3)
    )
    locked_set = set(LOCKED_TEST_QUERY_IDS)

    # Independent Test 1: Swap GMQ-02 and GMQ-03 inside a copy of experiment plan (keep manifest hash untouched!)
    swapped_plan = json.loads(DEFAULT_PLAN_PATH.read_text(encoding="utf-8"))
    dev_q = list(swapped_plan["query_partition"]["dev_and_cv_queries"])
    test_q = list(swapped_plan["query_partition"]["locked_final_test_queries"])
    dev_q[dev_q.index("GMQ-02")] = "GMQ-03"
    test_q[test_q.index("GMQ-03")] = "GMQ-02"
    swapped_plan["query_partition"]["dev_and_cv_queries"] = dev_q
    swapped_plan["query_partition"]["locked_final_test_queries"] = test_q
    swapped_plan_path = tmp_path / "swapped_plan.json"
    swapped_plan_path.write_text(json.dumps(swapped_plan, indent=2), encoding="utf-8")

    rep_swap = assess_ml_readiness(
        ds_220,
        locked_test_query_ids=locked_set,
        experiment_plan_path=swapped_plan_path,
    )
    assert rep_swap["checks"]["frozen_plan_and_pool_integrity"]["passed"] is False
    assert rep_swap["diversity_breakdown"]["pilot_training_readiness"]["ready"] is False
    assert rep_swap["status"] == ReadinessStatus.PARTIAL.value
    assert rep_swap["diversity_breakdown"]["scientific_final_evaluation_readiness"]["frozen_plan_integrity_valid"] is False
    assert rep_swap["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False

    # Independent Test 2: Remove GMQ-02 dev candidates from in-memory queue -> MUST fail closed
    ds_missing_dev = _build_in_memory_general_dataset(
        [r for r in base_ds.queue if r["query_id"] != "GMQ-02"],
        base_ds.patents,
        base_ds.queries,
        lambda idx, r: str(idx % 3),
    )
    rep_missing_dev = assess_ml_readiness(ds_missing_dev, locked_test_query_ids=locked_set)
    assert rep_missing_dev["checks"]["frozen_plan_and_pool_integrity"]["passed"] is False
    assert rep_missing_dev["diversity_breakdown"]["pilot_training_readiness"]["ready"] is False
    assert rep_missing_dev["status"] == ReadinessStatus.PARTIAL.value
    assert rep_missing_dev["diversity_breakdown"]["scientific_final_evaluation_readiness"]["frozen_plan_integrity_valid"] is False
    assert rep_missing_dev["diversity_breakdown"]["scientific_final_evaluation_readiness"]["ready"] is False
