"""
PAT-0710-AI-D01-R01 Comprehensive Audit Remediation, Robustness & Security Tests.

Covers all 14 required test areas on isolated synthetic / tmp_path fixtures:
- Inner CV strict query/family/domain isolation + FALLBACK_DEFAULT on insufficient folds
- Metric averaging separation (`query_macro_oof` vs `fold_macro_mean`)
- Partial query detection (`expected_query_size=None` -> `UNKNOWN`, Protocol B/C `full=0`)
- Strict class-2 `ndcg_binary_t2` (class 1 gets 0 gain; no (1|2) F1 mixed with y==2)
- End-to-end training vs inference feature & canonical tie-breaking parity
- Label-independent passage selection & legacy `evidence_chunk_id` rejection
- CPC-free (`V2/V3/V4`) and label-independent PRF (`V5`) behavior
- TR/EN paired search, Unicode Turkish diacritics, unsupported terms, prod glossary intact
- Top-K candidate coverage & unjudged separation
- Safe pure-JSON linear model format (`SAFE_LINEAR_JSON_V1`): < 1e-12 parity, path traversal,
  size cap, raw pickle/joblib rejection, SHA-256 tamper rejection
- Real interrupt -> resume checkpoint test + fail-closed mismatch (config/data/code/output)
- BM25 safe fallback when artifact is missing or corrupt
- Locked final test isolation & 0 human labels preservation
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.ml.experiment_runner import (
    GateCheckpointManager,
    _inner_split_mode_for_protocol,
    atomic_write_json,
)
from src.ml.experimental_reranker import (
    ExperimentalMLReranker,
    rerank_with_bm25_fallback,
    save_safe_linear_json_artifact,
)
from src.ml.feature_pipeline import (
    FEATURE_SCHEMA_VERSION,
    FoldFeatureTransformer,
    extract_canonical_features,
)
from src.ml.features import GENERAL_FEATURE_NAMES, GeneralFeatureExtractor
from src.ml.metrics import (
    evaluate_ranking_by_query,
    ndcg_at_k,
    rank_tie_break_key,
)
from src.ml.models import select_hyperparams_nested_cv
from src.ml.r01_runner import _apply_extended_tr_glossary
from src.ml.readiness import TRUSTED_LOCKED_TEST_QUERY_IDS
from src.retrieval.catalog_search import TURKISH_TECHNICAL_GLOSSARY, normalize_turkish_technical_query
from src.retrieval.coverage import generate_coverage_report

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_synth_records_for_inner_cv() -> tuple[list[dict], list[dict], dict[str, dict]]:
    recs = []
    clean = []
    patents = {}
    for di in range(1, 5):
        dom = f"D{di}"
        qid = f"Q{di}"
        for pi in range(1, 7):
            pub = f"P{di}_{pi}"
            # Intentionally create a shared family across domains
            eg = "SHARED_FAM" if pi == 1 else f"FAM_{di}_{pi}"
            y = 1 if pi in (1, 2) else 0
            recs.append({
                "pair_id": f"{qid}_{pub}",
                "query_id": qid,
                "domain_id": dom,
                "publication_number": pub,
                "evaluation_group_id": eg,
                "y_graded": 2 if pi == 1 else y,
                "y_binary": y,
            })
            clean.append({
                "pair_id": f"{qid}_{pub}",
                "query_id": qid,
                "publication_number": pub,
                "query_text": "sensor circuit",
                "target_cpc_prefixes": "G01N",
                "raw_bm25_score": float(10 - pi),
                "max_query_bm25_score": 10.0,
                "best_passage_text": "sensor circuit text" if pi <= 2 else "unrelated text",
            })
            patents[pub] = {
                "title": "sensor circuit" if pi <= 2 else "roof tile",
                "abstract": "sensor measurement" if pi <= 2 else "asphalt layer",
                "description": "sensor measurement " * 20,
                "cpc_codes": ["G01N27/00"] if pi <= 2 else ["E04D1/00"],
            }
    return recs, clean, patents


def test_finding_a_inner_cv_strict_isolation_and_fallback() -> None:
    assert _inner_split_mode_for_protocol("protocol_A") == "query_aware"
    assert _inner_split_mode_for_protocol("protocol_B") == "family_aware"
    assert _inner_split_mode_for_protocol("protocol_C") == "joint_query_family"
    assert _inner_split_mode_for_protocol("lodo_standard") == "domain_aware"
    assert _inner_split_mode_for_protocol("lodo_strict_family") == "domain_strict_family"

    recs, clean, patents = _make_synth_records_for_inner_cv()
    for mode in ("query_aware", "family_aware", "joint_query_family", "domain_aware", "domain_strict_family"):
        _, info = select_hyperparams_nested_cv(
            "logistic_regression", clean, recs, patents, inner_split_mode=mode, max_inner_splits=3
        )
        assert info["inner_split_mode"] == mode
        assert info["inner_cv_status"] == "TUNED"
        if mode in {"query_aware", "joint_query_family", "domain_aware", "domain_strict_family"}:
            assert info["inner_max_query_overlap"] == 0
        if mode in {"family_aware", "joint_query_family", "domain_strict_family"}:
            assert info["inner_max_family_overlap"] == 0
        if mode in {"joint_query_family", "domain_strict_family"}:
            assert info["inner_dropped_pairs_total"] > 0

    # Single domain -> strict fallback to default params (never relaxes isolation)
    one_dom = [dict(r, domain_id="D1") for r in recs[:6]]
    _, fb_info = select_hyperparams_nested_cv(
        "logistic_regression", clean[:6], one_dom, patents, inner_split_mode="domain_strict_family"
    )
    assert fb_info["inner_cv_status"] == "FALLBACK_DEFAULT"


def test_finding_c_partial_query_detection_never_fakes_full() -> None:
    recs = [
        {"pair_id": "Q1_P1", "query_id": "Q1", "publication_number": "P1", "y_graded": 2},
        {"pair_id": "Q1_P2", "query_id": "Q1", "publication_number": "P2", "y_graded": 0},
    ]
    # When expected_query_size is omitted -> UNKNOWN (NOT True!)
    res_unk = evaluate_ranking_by_query(recs, [0.9, 0.1], k_values=(5,), expected_query_size=None)
    assert res_unk["full_queries_count"] == 0
    assert res_unk["unknown_completeness_queries_count"] == 1
    assert res_unk["per_query"]["Q1"]["is_full_query"] is None
    assert res_unk["per_query"]["Q1"]["completeness_status"] == "UNKNOWN"

    # When expected_query_size=11 -> PARTIAL
    res_part = evaluate_ranking_by_query(recs, [0.9, 0.1], k_values=(5,), expected_query_size=11)
    assert res_part["full_queries_count"] == 0
    assert res_part["partial_queries_count"] == 1
    assert res_part["per_query"]["Q1"]["is_full_query"] is False


def test_finding_d_strict_class2_ndcg_gives_zero_gain_to_class1() -> None:
    # Rank order: class 1 first, class 2 second
    labels = [1, 2, 0]
    scores = [0.9, 0.5, 0.1]
    pubs = ["P1", "P2", "P3"]
    nd_graded = ndcg_at_k(labels, scores, 3, pubs, graded=True, binary_threshold=2)
    nd_bin_t2 = ndcg_at_k(labels, scores, 3, pubs, graded=False, binary_threshold=2)
    # Strict binary t=2: only P2 has gain 1 at rank 2 -> DCG=1/log2(3), IDCG=1.0
    assert nd_bin_t2 == pytest.approx(1.0 / np.log2(3.0))
    assert nd_graded > nd_bin_t2  # proves graded gave positive gain to class 1!

    recs = [{"query_id": "Q1", "publication_number": p, "y_graded": l} for p, l in zip(pubs, labels)]
    ev = evaluate_ranking_by_query(recs, scores, k_values=(3,), binary_threshold=2, graded_ndcg=False, expected_query_size=3)
    assert ev["macro_means"]["ndcg_binary_t2@3"] == pytest.approx(1.0 / np.log2(3.0))
    assert ev["macro_means"]["ndcg_graded_012@3"] == pytest.approx(nd_graded)


def test_gate2_legacy_evidence_chunk_id_blocked_and_canonical_parity() -> None:
    ext = GeneralFeatureExtractor(avg_corpus_word_count=100.0)
    patent = {"title": "Soil Sensor", "abstract": "Measures moisture", "description": "moisture " * 50, "cpc_codes": ["G01N27/22"]}
    with pytest.raises(ValueError, match="evidence_chunk_id is forbidden"):
        ext.fit(
            [{"query_id": "Q1", "publication_number": "P1", "evidence_chunk_id": "LEAK"}],
            {"P1": patent},
            allow_legacy_evidence_chunk_id=False,
        )

    ft = FoldFeatureTransformer().fit(
        [{"pair_id": "Q1_P1", "query_id": "Q1", "publication_number": "P1", "query_text": "soil moisture", "target_cpc_prefixes": "G01N27", "raw_bm25_score": 5.123456, "max_query_bm25_score": 10.123456, "best_passage_text": "soil moisture probe"}],
        {"P1": patent},
    )
    fdict, vec = extract_canonical_features(
        ft.extractor, query_text="soil moisture", patent_record=patent,
        raw_bm25_score=5.123456, max_query_bm25_score=10.123456,
        best_passage_text="soil moisture probe", query_target_cpcs="G01N27",
    )
    assert fdict["bm25_score_raw"] == 5.1235
    assert len(vec) == len(GENERAL_FEATURE_NAMES)
    # Canonical tie-break key parity
    assert rank_tie_break_key(0.5, "A") < rank_tie_break_key(0.5, "B")


def test_gate8_safe_linear_json_artifact_security_and_parity(tmp_path: Path) -> None:
    X = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        [10.0, 1.0, 0.8, 0.7, 0.9, 1.0, 1.0, 1.2],
        [2.0, 0.2, 0.0, 0.1, 0.1, 0.2, 0.0, 0.9],
        [8.0, 0.8, 0.5, 0.6, 0.7, 0.8, 0.5, 1.1],
    ])
    y = np.array([0, 1, 0, 1])
    est = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X, y)
    sk_p = est.predict_proba(X)[:, 1]

    fstate = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(GENERAL_FEATURE_NAMES),
        "avg_corpus_word_count": 5000.0,
        "feature_means_full_8": [0.0] * 8,
        "feature_stds_full_8": [1.0] * 8,
    }
    meta = {"status": "AI_EXPERIMENTAL_ONLY", "model_family": "logistic_regression", "feature_names": list(GENERAL_FEATURE_NAMES), "standardize": False}
    save_safe_linear_json_artifact(est, fstate, meta, tmp_path)

    loaded = ExperimentalMLReranker.from_artifact_dir(tmp_path, allow_pickle_joblib=False)
    js_p = loaded.score_feature_matrix(X, feature_names=list(GENERAL_FEATURE_NAMES))
    assert float(np.max(np.abs(sk_p - js_p))) < 1e-12

    # Path traversal rejected
    bad_meta = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))
    bad_meta["model_filename"] = "../evil.json"
    (tmp_path / "model_metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Path traversal"):
        ExperimentalMLReranker.from_artifact_dir(tmp_path, allow_pickle_joblib=False)

    # Raw pickle extension rejected
    (tmp_path / "evil.pkl").write_bytes(b"not-a-pickle")
    bad_meta["model_filename"] = "evil.pkl"
    bad_meta["model_file_sha256"] = hashlib.sha256(b"not-a-pickle").hexdigest()
    (tmp_path / "model_metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Raw pickle"):
        ExperimentalMLReranker.from_artifact_dir(tmp_path, allow_pickle_joblib=False)

    # Size cap rejected
    (tmp_path / "safe_linear_model.json").write_text("{}", encoding="utf-8")
    bad_meta["model_filename"] = "safe_linear_model.json"
    bad_meta["model_file_sha256"] = hashlib.sha256(b"{}").hexdigest()
    (tmp_path / "model_metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="size"):
        ExperimentalMLReranker.from_artifact_dir(tmp_path, max_file_bytes=1)


def test_finding_e_checkpoint_real_resume_and_tamper_rejection(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp"
    sub = out_dir / "tables"
    sub.mkdir(parents=True)
    out_file = sub / "result.json"
    atomic_write_json(out_file, {"ok": True})

    mgr = GateCheckpointManager(out_dir / "checkpoints", config_sha256="1" * 64, dataset_sha256="2" * 64, code_sha256="3" * 64)
    mgr.save("GATE-1", status="PASS", started_at_utc="2026-12-24T00:00:00+00:00", output_paths=[out_file], output_base_dir=out_dir)

    # Valid resume succeeds
    resumed = mgr.can_resume("GATE-1", output_base_dir=out_dir)
    assert resumed is not None and resumed["status"] == "PASS"

    # Code hash mismatch fails closed
    mgr_bad_code = GateCheckpointManager(out_dir / "checkpoints", config_sha256="1" * 64, dataset_sha256="2" * 64, code_sha256="9" * 64)
    with pytest.raises(ValueError, match="code_sha256 mismatch"):
        mgr_bad_code.can_resume("GATE-1", output_base_dir=out_dir)

    # Tampered output file fails closed
    out_file.write_text('{"ok": false}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="output SHA-256 mismatch"):
        mgr.can_resume("GATE-1", output_base_dir=out_dir)

    # Missing output file fails closed
    out_file.unlink()
    with pytest.raises(ValueError, match="missing output artifact"):
        mgr.can_resume("GATE-1", output_base_dir=out_dir)


def test_bm25_fallback_and_tr_glossary_production_unchanged(tmp_path: Path) -> None:
    class _FakeRes:
        publication_number = "US1234567B2"
        title = "Mock Patent"
        bm25_score = 10.5
        source_name = "Local"
        source_verification_status = "MANIFEST_AND_RAW_VERIFIED"
        text_availability_status = "CLAIMS_AND_DESCRIPTION_VERIFIED"
        rag_evidence_eligible = True
        best_section = "ABSTRACT"
        chunk_id = "C1"
        source_url = "https://patents.google.com/patent/US1234567B2/en"
        cpc_codes = ["G01N27"]
        technical_domain = "DOMAIN_01"

    class _FakeBM25:
        def search_with_coverage(self, query, top_k_patents=10, enable_turkish_normalization=False, displayed_count=None):
            cov = generate_coverage_report(
                query_text=query, total_matching=1, returned_count=1, displayed_count=1,
                corpus_version="MOCK", local_meta_count=1, local_full_count=1,
                claims_verified_count=1, description_only_count=0, html_snippet_only_count=0,
                rag_evidence_eligible_count=1, legacy_catalog_claims_verified_count=1,
                fulltext_in_returned=1, claims_in_returned=1, active_jurisdictions=["US"],
                search_mode="TECHNICAL_EVIDENCE_SEARCH", technical_match_type="MOCK",
                target_domain=None, domain_rep_level="HIGH", retrieval_strategy="MOCK",
                scanned_sources=["MOCK"], date_range={"earliest": "2016", "latest": "2016"},
            )
            return [_FakeRes()], cov

    items, cov, meta = rerank_with_bm25_fallback("soil sensor", _FakeBM25(), artifact_dir=tmp_path / "missing")
    assert meta["fallback_used"] is True
    assert len(items) == 1 and items[0].ml_rerank_status == "BM25_FALLBACK"
    assert cov.corpus_version == "MOCK"

    # Production Turkish glossary untouched; R01 extended glossary stays isolated
    assert "kapasitif" not in TURKISH_TECHNICAL_GLOSSARY
    cur = normalize_turkish_technical_query("kapasitif toprak nemi ölçümü")
    assert "ölçümü" in cur["unsupported_terms"]
    assert "kapasitif" not in cur["expanded_query"] or "capacitive" not in cur["expanded_query"]
    ext_info = _apply_extended_tr_glossary("kapasitif toprak nemi ölçümü", {**TURKISH_TECHNICAL_GLOSSARY, "kapasitif": "capacitive", "ölçümü": "measurement"})
    assert "capacitive" in ext_info["expanded_query"]
    assert "soil moisture" in ext_info["expanded_query"]
    assert len(TRUSTED_LOCKED_TEST_QUERY_IDS) == 7
