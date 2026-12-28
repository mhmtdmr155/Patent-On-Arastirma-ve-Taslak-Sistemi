"""
Comprehensive Unit, Leakage, Security & Contract Tests for PAT-0710-AI-D01.

Strictly uses synthetic / tmp_path fixtures — NEVER mutates production data,
human queues, AI JSONL files, or opens the 77 locked final test candidates.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pytest

from src.ml.ai_dataset import (
    AI_EXPERIMENT_ID,
    DEFAULT_AI_DEV_143_PATH,
    FORBIDDEN_ANNOTATION_FEATURE_FIELDS,
    load_ai_experimental_dev_dataset,
)
from src.ml.dataset import PatentMLDataset
from src.ml.experiment_runner import GateCheckpointManager, atomic_write_json
from src.ml.experimental_reranker import ExperimentalMLReranker
from src.ml.feature_pipeline import (
    FoldFeatureTransformer,
    build_clean_feature_inputs,
    compute_independent_retrieval_signals,
    verify_feature_label_invariance,
)
from src.ml.features import GENERAL_FEATURE_NAMES, GeneralFeatureExtractor
from src.ml.metrics import (
    average_precision_at_k,
    compare_rankings_per_query,
    compute_binary_classification_metrics,
    compute_multiclass_classification_metrics,
    evaluate_ranking_by_query,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.ml.models import create_estimator, fit_estimator, score_estimator
from src.ml.readiness import (
    DEFAULT_EXPERIMENT_PLAN_PATH,
    DEFAULT_FROZEN_MANIFEST_PATH,
    DEFAULT_GENERAL_QUERIES_PATH,
    TRUSTED_LOCKED_TEST_QUERY_IDS,
    ReadinessStatus,
    assess_ml_readiness,
)
from src.ml.splitting import build_protocol_folds, lodo_domain_split
from src.retrieval.tokenizer import normalize_query_text, tokenize

ROOT_DIR = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def _make_mini_pool_fixture(tmp_path: Path) -> dict[str, Path]:
    """Creates a minimal self-contained synthetic plan/manifest/queries/ai_jsonl fixture."""
    queries_csv = tmp_path / "queries.csv"
    with open(queries_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["query_id", "domain_id", "query_text", "target_cpc_prefixes"],
        )
        w.writeheader()
        w.writerow({"query_id": "Q1", "domain_id": "D1", "query_text": "soil moisture sensor", "target_cpc_prefixes": "G01N27"})
        w.writerow({"query_id": "Q2", "domain_id": "D2", "query_text": "battery cell balancing", "target_cpc_prefixes": "H02J7"})
        w.writerow({"query_id": "QLOCK", "domain_id": "D3", "query_text": "locked secret query", "target_cpc_prefixes": "G06F"})

    manifest_csv = tmp_path / "manifest.csv"
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id", "query_id", "publication_number", "domain_id",
                "evaluation_group_id", "family_id", "family_verification_status",
            ],
        )
        w.writeheader()
        w.writerow({"pair_id": "Q1_P1", "query_id": "Q1", "publication_number": "P1", "domain_id": "D1", "evaluation_group_id": "G1", "family_id": "F1", "family_verification_status": "VERIFIED"})
        w.writerow({"pair_id": "Q1_P2", "query_id": "Q1", "publication_number": "P2", "domain_id": "D1", "evaluation_group_id": "G2", "family_id": "UNKNOWN", "family_verification_status": "UNKNOWN"})
        w.writerow({"pair_id": "Q2_P3", "query_id": "Q2", "publication_number": "P3", "domain_id": "D2", "evaluation_group_id": "G3", "family_id": "UNKNOWN", "family_verification_status": "UNKNOWN"})
        w.writerow({"pair_id": "QLOCK_P4", "query_id": "QLOCK", "publication_number": "P4", "domain_id": "D3", "evaluation_group_id": "G4", "family_id": "UNKNOWN", "family_verification_status": "UNKNOWN"})

    plan_json = tmp_path / "plan.json"
    plan_json.write_text(
        json.dumps(
            {
                "frozen_pool_manifest_sha256": _sha256(manifest_csv),
                "query_partition": {
                    "dev_and_cv_queries": ["Q1", "Q2"],
                    "locked_final_test_queries": ["QLOCK"],
                },
            }
        ),
        encoding="utf-8",
    )

    ai_rows = [
        {"pair_id": "Q1_P1", "query_id": "Q1", "publication_number": "P1", "domain_id": "D1", "annotation_source": "AI_MODEL", "human_verified": False, "abstain_flag": False, "final_ai_label": "2", "label": "2", "confidence_level": "HIGH", "review_status": "COMPLETE_WITH_CAVEATS", "source_verification_status": "CLAIMS_AND_DESCRIPTION_VERIFIED", "evidence_chunk_id": "LEAK_CHUNK_1"},
        {"pair_id": "Q1_P2", "query_id": "Q1", "publication_number": "P2", "domain_id": "D1", "annotation_source": "AI_MODEL", "human_verified": False, "abstain_flag": False, "final_ai_label": "0", "label": "0", "confidence_level": "HIGH", "review_status": "COMPLETE_WITH_CAVEATS", "source_verification_status": "CLAIMS_AND_DESCRIPTION_VERIFIED", "evidence_chunk_id": "LEAK_CHUNK_2"},
        {"pair_id": "Q2_P3", "query_id": "Q2", "publication_number": "P3", "domain_id": "D2", "annotation_source": "AI_MODEL", "human_verified": False, "abstain_flag": False, "final_ai_label": "1", "label": "1", "confidence_level": "MEDIUM", "review_status": "HIGH_REVIEW_REQUIRED", "source_verification_status": "HTML_SNIPPET_VERIFIED_ONLY", "evidence_chunk_id": "LEAK_CHUNK_3"},
    ]
    ai_jsonl = tmp_path / "ai_dev.jsonl"
    ai_jsonl.write_text("\n".join(json.dumps(r) for r in ai_rows) + "\n", encoding="utf-8")

    return {"queries": queries_csv, "manifest": manifest_csv, "plan": plan_json, "ai_jsonl": ai_jsonl}


def _load_fixture(paths: dict[str, Path], **kwargs):
    return load_ai_experimental_dev_dataset(
        ai_jsonl_path=paths["ai_jsonl"],
        experiment_plan_path=paths["plan"],
        manifest_path=paths["manifest"],
        queries_path=paths["queries"],
        expected_plan_sha256=_sha256(paths["plan"]),
        expected_manifest_sha256=_sha256(paths["manifest"]),
        expected_queries_sha256=_sha256(paths["queries"]),
        expected_ai_jsonl_sha256=_sha256(paths["ai_jsonl"]),
        **kwargs,
    )


# ------------------------------------------------------------------
# GATE-1: Isolated AI Dataset Loader Tests
# ------------------------------------------------------------------


def test_ai_loader_real_143_dev_dataset_integrity() -> None:
    ds = load_ai_experimental_dev_dataset()
    assert ds.experiment_id == AI_EXPERIMENT_ID
    assert ds.summary["total_records"] == 143
    assert ds.summary["unique_pair_ids"] == 143
    assert ds.summary["locked_test_overlap_count"] == 0
    assert ds.summary["label_distribution"] == {"0": 110, "1": 25, "2": 8}
    assert ds.summary["hupd_count"] == 110
    assert ds.summary["html_snippet_count"] == 33
    assert ds.summary["confidence_level_distribution"] == {"HIGH": 108, "MEDIUM": 35}
    assert ds.summary["high_review_required_count"] == 30
    assert set(ds.dev_queries.keys()).isdisjoint(TRUSTED_LOCKED_TEST_QUERY_IDS)
    for r in ds.records:
        assert set(r.keys()).isdisjoint(FORBIDDEN_ANNOTATION_FEATURE_FIELDS)


def test_ai_loader_rejects_bad_source_and_human_verified(tmp_path: Path) -> None:
    fx = _make_mini_pool_fixture(tmp_path)
    ds_ok = _load_fixture(fx)
    assert len(ds_ok.records) == 3

    rows = [json.loads(l) for l in fx["ai_jsonl"].read_text(encoding="utf-8").splitlines() if l.strip()]
    bad1 = [dict(r) for r in rows]
    bad1[0]["annotation_source"] = "HUMAN"
    fx["ai_jsonl"].write_text("\n".join(json.dumps(r) for r in bad1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="annotation_source"):
        _load_fixture(fx)

    bad2 = [dict(r) for r in rows]
    bad2[0]["human_verified"] = True
    fx["ai_jsonl"].write_text("\n".join(json.dumps(r) for r in bad2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="human_verified"):
        _load_fixture(fx)


def test_ai_loader_rejects_hash_mismatch_duplicates_missing_extra_and_locked(tmp_path: Path) -> None:
    fx = _make_mini_pool_fixture(tmp_path)
    # Hash mismatch
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_ai_experimental_dev_dataset(
            ai_jsonl_path=fx["ai_jsonl"],
            experiment_plan_path=fx["plan"],
            manifest_path=fx["manifest"],
            queries_path=fx["queries"],
            expected_manifest_sha256="0" * 64,
        )

    rows = [json.loads(l) for l in fx["ai_jsonl"].read_text(encoding="utf-8").splitlines() if l.strip()]

    # Duplicate pair_id
    dup = rows + [rows[0]]
    fx["ai_jsonl"].write_text("\n".join(json.dumps(r) for r in dup) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate pair_id"):
        _load_fixture(fx)

    # Missing pair_id
    fx["ai_jsonl"].write_text("\n".join(json.dumps(r) for r in rows[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing dev pair_ids"):
        _load_fixture(fx)

    # Out-of-scope pair_id
    extra = rows + [{**rows[0], "pair_id": "Q1_OUTSIDE", "publication_number": "PX"}]
    fx["ai_jsonl"].write_text("\n".join(json.dumps(r) for r in extra) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Out-of-scope"):
        _load_fixture(fx)

    # Locked final test pair_id violation
    locked = rows + [{**rows[0], "pair_id": "QLOCK_P4", "query_id": "QLOCK", "publication_number": "P4", "domain_id": "D3"}]
    fx["ai_jsonl"].write_text("\n".join(json.dumps(r) for r in locked) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LOCKED FINAL TEST VIOLATION"):
        _load_fixture(fx)


# ------------------------------------------------------------------
# GATE-2: Feature Leakage, Invariance & Fold-Internal Fit Isolation
# ------------------------------------------------------------------


def test_feature_leakage_rejection_and_label_invariance() -> None:
    records = [
        {"pair_id": "Q1_P1", "query_id": "Q1", "publication_number": "P1", "domain_id": "D1", "y_graded": 2, "y_binary": 1},
        {"pair_id": "Q1_P2", "query_id": "Q1", "publication_number": "P2", "domain_id": "D1", "y_graded": 0, "y_binary": 0},
    ]
    dev_queries = {"Q1": {"query_id": "Q1", "query_text": "soil moisture sensor", "target_cpc_prefixes": "G01N27"}}
    signals = {
        "Q1_P1": {"raw_bm25_score": 12.5, "max_query_bm25_score": 12.5, "best_passage_text": "capacitive soil moisture sensor probe"},
        "Q1_P2": {"raw_bm25_score": 0.0, "max_query_bm25_score": 12.5, "best_passage_text": None},
    }
    patents = {
        "P1": {"title": "Soil moisture sensor", "abstract": "Measures water content", "description": "moisture sensor " * 40, "cpc_codes": ["G01N27/22"]},
        "P2": {"title": "Roofing shingle", "abstract": "Asphalt layer", "description": "roof shingle " * 40, "cpc_codes": ["E04D1/00"]},
    }

    res = verify_feature_label_invariance(records, signals, dev_queries, patents)
    assert res["passed"] is True
    assert res["raw_matrix_bit_equal"] is True
    assert res["standardized_matrix_bit_equal"] is True

    # Reject forbidden annotation field directly in FoldFeatureTransformer.fit / transform
    clean = build_clean_feature_inputs(records, signals, dev_queries)
    bad_clean = [{**clean[0], "evidence_chunk_id": "LEAK_1"}]
    with pytest.raises(ValueError, match="Forbidden annotation fields"):
        FoldFeatureTransformer().fit(bad_clean, patents)

    # Fold-internal fit isolation: mutating validation patent length MUST NOT affect train fit params
    ft = FoldFeatureTransformer().fit(clean[:1], patents)
    patents_val_mutated = {
        "P1": patents["P1"],
        "P2": {**patents["P2"], "description": "word " * 100000},
    }
    ft2 = FoldFeatureTransformer().fit(clean[:1], patents_val_mutated)
    assert ft.extractor.avg_corpus_word_count == ft2.extractor.avg_corpus_word_count
    assert np.array_equal(ft.extractor.feature_means_, ft2.extractor.feature_means_)
    assert np.array_equal(ft.extractor.feature_stds_, ft2.extractor.feature_stds_)


def test_independent_retrieval_rejects_locked_test_query() -> None:
    class _DummyEngine:
        chunks = [{"publication_number": "P1", "chunk_id": "C1", "section": "TITLE", "text": "soil sensor"}]
        bm25 = None

    with pytest.raises(ValueError, match="LOCKED FINAL TEST VIOLATION"):
        compute_independent_retrieval_signals(
            dev_records=[{"pair_id": "GMQ-03_P1", "query_id": "GMQ-03", "publication_number": "P1"}],
            dev_queries={"GMQ-03": {"query_text": "solar irrigation"}},
            bm25_engine=_DummyEngine(),
        )


def test_passage_selection_ignores_annotation_evidence_chunk_id() -> None:
    class _StubBM25:
        def get_scores(self, tokens):
            # Chunk 1 scores higher than Chunk 0 regardless of annotation
            return np.array([1.0, 9.5])

    class _StubEngine:
        chunks = [
            {"publication_number": "P1", "chunk_id": "P1_OLD_ANNOTATION_CHUNK", "section": "TITLE", "text": "generic device"},
            {"publication_number": "P1", "chunk_id": "P1_TRUE_BEST_BM25", "section": "CLAIMS", "text": "capacitive soil moisture electrode"},
        ]
        bm25 = _StubBM25()

    sigs = compute_independent_retrieval_signals(
        dev_records=[{"pair_id": "Q1_P1", "query_id": "Q1", "publication_number": "P1", "evidence_chunk_id": "P1_OLD_ANNOTATION_CHUNK"}],
        dev_queries={"Q1": {"query_text": "capacitive soil moisture"}},
        bm25_engine=_StubEngine(),
        locked_test_query_ids=frozenset(),
    )
    assert sigs["Q1_P1"]["retrieval_best_chunk_id"] == "P1_TRUE_BEST_BM25"
    assert sigs["Q1_P1"]["best_passage_text"] == "capacitive soil moisture electrode"
    assert sigs["Q1_P1"]["raw_bm25_score"] == 9.5


# ------------------------------------------------------------------
# GATE-3: Exact Hand-Calculated IR Metrics & Splitting Guards
# ------------------------------------------------------------------


def test_ir_metrics_hand_calculated_and_edge_cases() -> None:
    # Ranked by score: P1(y=2, s=0.9), P2(y=0, s=0.8), P3(y=1, s=0.7), P4(y=0, s=0.6)
    labels = [1, 2, 0, 0]
    scores = [0.7, 0.9, 0.8, 0.6]
    pubs = ["P3", "P1", "P2", "P4"]

    assert precision_at_k(labels, scores, 3, pubs) == pytest.approx(2 / 3)
    assert recall_at_k(labels, scores, 3, pubs) == pytest.approx(1.0)
    # AP@3: rank1 hit(1/1), rank3 hit(2/3), min(total_rel=2, k=3)=2 -> (1 + 2/3)/2 = 5/6
    assert average_precision_at_k(labels, scores, 3, pubs) == pytest.approx(5 / 6)
    # nDCG@3: gains=[3,0,1], DCG=3/log2(2)+1/log2(4)=3+0.5=3.5; ideal=[3,1,0], IDCG=3+1/log2(3)
    expected_ndcg = 3.5 / (3.0 + 1.0 / np.log2(3.0))
    assert ndcg_at_k(labels, scores, 3, pubs, graded=True) == pytest.approx(expected_ndcg)
    assert reciprocal_rank(labels, scores, pubs) == pytest.approx(1.0)

    # K > len(candidates): denominator stays fixed at K
    assert precision_at_k([2, 0], [0.9, 0.1], 5, ["A", "B"]) == pytest.approx(1 / 5)

    # Deterministic tie-breaking by publication_number ascending (not ground-truth order)
    assert precision_at_k([0, 2], [0.5, 0.5], 1, ["B_PUB", "A_PUB"]) == pytest.approx(1.0)
    assert precision_at_k([2, 0], [0.5, 0.5], 1, ["B_PUB", "A_PUB"]) == pytest.approx(0.0)

    # Zero-positive query -> None (N/A)
    assert recall_at_k([0, 0], [0.9, 0.1], 2, ["A", "B"]) is None
    assert average_precision_at_k([0, 0], [0.9, 0.1], 2, ["A", "B"]) is None
    assert ndcg_at_k([0, 0], [0.9, 0.1], 2, ["A", "B"]) is None
    assert reciprocal_rank([0, 0], [0.9, 0.1], ["A", "B"]) is None

    # Empty list -> None
    assert ndcg_at_k([], [], 5, []) is None

    # Error guards
    with pytest.raises(ValueError, match="Non-finite"):
        ndcg_at_k([1, 0], [float("nan"), 0.2], 2, ["A", "B"])
    with pytest.raises(ValueError, match="Non-finite"):
        ndcg_at_k([1, 0], [float("inf"), 0.2], 2, ["A", "B"])
    with pytest.raises(ValueError, match="Invalid label"):
        ndcg_at_k([3, 0], [0.9, 0.2], 2, ["A", "B"])
    with pytest.raises(ValueError, match="Duplicate"):
        ndcg_at_k([1, 0], [0.9, 0.2], 2, ["A", "A"])

    # Undefined binary AUC on single class -> None
    cm_single = compute_binary_classification_metrics([0, 0], [0, 0], [0.1, 0.2])
    assert cm_single["roc_auc"] is None
    assert cm_single["average_precision"] is None
    assert "roc_auc" in cm_single["na_reasons"]

    # Relative improvement None when BM25 == 0
    comp = compare_rankings_per_query(
        {"Q1": {"ndcg@5": 0.5}},
        {"Q1": {"ndcg@5": 0.0}},
        metric_key="ndcg@5",
    )
    assert comp["per_query"][0]["rel_improvement_pct"] is None
    assert comp["ml_wins"] == 1


def test_lodo_and_protocol_leakage_guards_and_single_class_fold() -> None:
    recs = [
        {"pair_id": "Q1_P1", "query_id": "Q1", "domain_id": "D1", "publication_number": "P1", "evaluation_group_id": "SHARED_G", "y_graded": 0},
        {"pair_id": "Q1_P2", "query_id": "Q1", "domain_id": "D1", "publication_number": "P2", "evaluation_group_id": "G_D1", "y_graded": 1},
        {"pair_id": "Q2_P1", "query_id": "Q2", "domain_id": "D2", "publication_number": "P1", "evaluation_group_id": "SHARED_G", "y_graded": 2},
        {"pair_id": "Q2_P3", "query_id": "Q2", "domain_id": "D2", "publication_number": "P3", "evaluation_group_id": "G_D2", "y_graded": 0},
        {"pair_id": "Q3_P4", "query_id": "Q3", "domain_id": "D3", "publication_number": "P4", "evaluation_group_id": "G_D3", "y_graded": 0},
    ]
    std_folds = list(lodo_domain_split(recs, strict_family_isolation=False))
    strict_folds = list(lodo_domain_split(recs, strict_family_isolation=True))
    d1_std = next(m for d, _, _, m in std_folds if d == "D1")
    d1_strict = next((tr, va, m) for d, tr, va, m in strict_folds if d == "D1")
    assert "SHARED_G" in d1_std["overlapping_evaluation_groups_before_drop"]
    assert "Q2_P1" in d1_strict[2]["dropped_pair_ids"]
    tr_g = {recs[i]["evaluation_group_id"] for i in d1_strict[0]}
    va_g = {recs[i]["evaluation_group_id"] for i in d1_strict[1]}
    assert tr_g.isdisjoint(va_g)

    # Single-class train fold reported honestly (LODO_STRICT_D1 drops Q2_P1 leaving only class 0)
    strict_folds_info = build_protocol_folds(recs, "lodo_strict_family", expected_query_size=2)
    d1_info = next(f for f in strict_folds_info if f["fold_id"] == "LODO_STRICT_D1")
    assert d1_info["evaluation_group_overlap_count"] == 0
    assert d1_info["trainable_binary"] is False


# ------------------------------------------------------------------
# GATE-7: Artifact Integrity, Tamper Rejection, Determinism & Isolation
# ------------------------------------------------------------------


def test_experimental_artifact_tamper_rejection_and_determinism(tmp_path: Path) -> None:
    X = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], [10.0, 1.0, 0.8, 0.7, 0.9, 1.0, 1.0, 1.2], [1.0, 0.1, 0.0, 0.1, 0.1, 0.2, 0.0, 0.8], [8.0, 0.8, 0.5, 0.6, 0.7, 0.8, 0.5, 1.0]])
    y = np.array([0, 1, 0, 1])
    est = create_estimator("logistic_regression", {"C": 1.0, "class_weight": "balanced", "max_iter": 1000})
    fit_estimator(est, "logistic_regression", X, y, {"C": 1.0, "class_weight": "balanced"})
    _, preds1, stype = score_estimator(est, X, "logistic_regression")

    model_path = tmp_path / "experimental_reranker.joblib"
    joblib.dump(
        {
            "estimator": est,
            "feature_state": {
                "feature_names": list(GENERAL_FEATURE_NAMES),
                "avg_corpus_word_count": 5000.0,
                "feature_means_full_8": [0.0] * 8,
                "feature_stds_full_8": [1.0] * 8,
            },
        },
        model_path,
    )
    meta = {
        "status": "AI_EXPERIMENTAL_ONLY",
        "model_family": "logistic_regression",
        "feature_names": list(GENERAL_FEATURE_NAMES),
        "standardize": False,
        "multiclass": False,
        "score_type": stype,
        "model_filename": "experimental_reranker.joblib",
        "model_file_sha256": _sha256(model_path),
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    reranker = ExperimentalMLReranker.from_artifact_dir(tmp_path)
    preds2 = reranker.score_feature_matrix(X, feature_names=list(GENERAL_FEATURE_NAMES))
    assert np.array_equal(preds1, preds2)

    # Wrong feature order rejected
    with pytest.raises(ValueError, match="Feature order mismatch"):
        reranker.score_feature_matrix(X, feature_names=list(reversed(GENERAL_FEATURE_NAMES)))

    # NaN score input rejected
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        reranker.score_feature_matrix(X_nan)

    # Tampered model file rejected before joblib.load
    model_path.write_bytes(model_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ExperimentalMLReranker.from_artifact_dir(tmp_path)


def test_production_readiness_and_human_queue_remain_untouched() -> None:
    ds = PatentMLDataset(
        queries_path=DEFAULT_GENERAL_QUERIES_PATH,
        queue_path=ROOT_DIR / "data" / "annotations" / "general_multidomain_labeling_queue.csv",
        patents_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        chunks_path=ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
    )
    rep = assess_ml_readiness(ds, locked_test_query_ids=set(TRUSTED_LOCKED_TEST_QUERY_IDS))
    assert rep["status"] == ReadinessStatus.NOT_READY.value
    assert rep["labeled_count"] == 0
    assert not (ROOT_DIR / "models").exists()


def test_tr_en_synthetic_tokenizer_and_feature_extraction() -> None:
    assert normalize_query_text("Akıllı Sulama Sensörü") == "akıllı sulama sensörü"
    toks_tr = tokenize("toprak nemi sensörü G01N27/22")
    assert "sensörü" in toks_tr
    assert "g01n27/22" in toks_tr

    ext = GeneralFeatureExtractor(avg_corpus_word_count=100.0, normalize_turkish=True)
    patent = {
        "title": "Smart Irrigation Soil Moisture Sensor",
        "abstract": "Automatic valve control using soil moisture",
        "description": "soil moisture irrigation valve " * 25,
        "cpc_codes": ["A01G25/16"],
    }
    feats_tr = ext.extract_features_for_pair("akıllı sulama toprak nemi sensör", patent, 5.0, 10.0, query_target_cpcs="A01G25")
    assert feats_tr["title_token_overlap"] > 0.5
    assert feats_tr["query_cpc_alignment"] == 1.0


def test_checkpoint_manager_atomic_save_and_mismatch_fail_closed(tmp_path: Path) -> None:
    dummy = tmp_path / "out.json"
    atomic_write_json(dummy, {"ok": True})
    mgr = GateCheckpointManager(tmp_path / "ckpts", config_sha256="a" * 64, dataset_sha256="b" * 64)
    mgr.save("GATE-X", status="PASS", started_at_utc="2026-12-21T00:00:00+00:00", output_paths=[dummy])

    loaded = mgr.validate_existing("GATE-X")
    assert loaded is not None and loaded["status"] == "PASS"

    mgr_bad_cfg = GateCheckpointManager(tmp_path / "ckpts", config_sha256="c" * 64, dataset_sha256="b" * 64)
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        mgr_bad_cfg.validate_existing("GATE-X")

    mgr_bad_ds = GateCheckpointManager(tmp_path / "ckpts", config_sha256="a" * 64, dataset_sha256="d" * 64)
    with pytest.raises(ValueError, match="dataset_sha256 mismatch"):
        mgr_bad_ds.validate_existing("GATE-X")
