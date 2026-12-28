"""
PAT-0710-AI-D01-R01 Autonomous Experiment Runner (GATES 1-9).

Runs all R01 audit remediations and robustness studies strictly in isolated staging dir
`data/staging/ml_experiments/PAT-0710-AI-D01-R01/` WITHOUT modifying any original D01 file,
human queue, frozen manifest/plan, production app.py, or touching the 77 locked test queries.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.ml.ai_dataset import (
    AI_EXPERIMENT_ID,
    compute_file_sha256,
    load_ai_experimental_dev_dataset,
)
from src.ml.experiment_runner import (
    GateCheckpointManager,
    _compact_model_result,
    _evaluate_model_on_protocol,
    _evaluate_random_baseline_multiseed,
    _strip_fold_indices_for_report,
    atomic_write_csv,
    atomic_write_json,
    compute_code_version_sha256,
)
from src.ml.experimental_reranker import (
    ExperimentalMLReranker,
    rerank_with_bm25_fallback,
    save_safe_linear_json_artifact,
)
from src.ml.feature_pipeline import (
    FEATURE_SCHEMA_VERSION,
    FoldFeatureTransformer,
    build_clean_feature_inputs,
    compute_independent_retrieval_signals,
    extract_canonical_features,
    verify_feature_label_invariance,
)
from src.ml.features import GENERAL_FEATURE_NAMES, GeneralFeatureExtractor
from src.ml.metrics import (
    METRIC_DEFINITIONS,
    compare_rankings_per_query,
    evaluate_ranking_by_query,
    rank_tie_break_key,
)
from src.ml.models import (
    EXPERIMENT_CONFIG,
    MODEL_ORDER,
    PRIMARY_ML_FAMILIES,
    RANDOM_SEED,
    STANDARDIZED_MODEL_FAMILIES,
    compute_config_sha256,
    create_estimator,
    fit_estimator,
    score_estimator,
)
from src.ml.prf_cpc import estimate_prf_cpcs_unlabeled
from src.ml.splitting import build_protocol_folds
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.catalog_search import (
    TURKISH_STOPWORDS,
    TURKISH_TECHNICAL_GLOSSARY,
    PatentCatalogSearcher,
    _is_likely_untranslated_turkish_token,
    normalize_turkish_technical_query,
)
from src.retrieval.tokenizer import tokenize

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
D01_DIR = ROOT_DIR / "data" / "staging" / "ml_experiments" / "PAT-0710-AI-D01"
R01_DIR = ROOT_DIR / "data" / "staging" / "ml_experiments" / "PAT-0710-AI-D01-R01"

R01_CONFIG_VERSION = "PAT0710_AI_D01_R01_V1"

# Paired Turkish equivalents strictly for the 13 ALLOWED dev queries (7 locked queries NEVER touched/translated)
PAIRED_TR_DEV_QUERIES: dict[str, dict[str, str]] = {
    "GMQ-01": {
        "tr_query": "kapasitif toprak nemi ölçümü",
        "intent_check": "Exact match: capacitive soil moisture measurement.",
    },
    "GMQ-02": {
        "tr_query": "solenoid vana sürücü devresi sulama",
        "intent_check": "Exact match: solenoid valve driver circuit irrigation.",
    },
    "GMQ-04": {
        "tr_query": "aktif hücre dengeleme kapasitif yük aktarımı çok hücreli batarya paketi",
        "intent_check": "Exact match: active cell balancing capacitive charge shuttling multi-cell battery pack.",
    },
    "GMQ-05": {
        "tr_query": "şarj durumu tahmini genişletilmiş kalman filtresi açık devre voltaj histerezisi",
        "intent_check": "Exact match: state of charge estimation extended kalman filter open circuit voltage hysteresis.",
    },
    "GMQ-07": {
        "tr_query": "giyilebilir fotopletismografi sensör hareket gürültüsü giderme çift dalga boyu",
        "intent_check": "Exact match: wearable photoplethysmography sensor motion artifact cancellation dual wavelength.",
    },
    "GMQ-08": {
        "tr_query": "manşonsuz sürekli kan basıncı izleme nabız geçiş süresi ppg ecg",
        "intent_check": "Exact match: cuffless continuous blood pressure monitoring pulse transit time ppg ecg.",
    },
    "GMQ-10": {
        "tr_query": "otomatik optik muayene baskılı devre kartı lehim köprüsü kusur tespiti",
        "intent_check": "Exact match: automated optical inspection printed circuit board solder bridge defect detection.",
    },
    "GMQ-11": {
        "tr_query": "yarı iletken plaka yüzey kusuru muayenesi karanlık alan lazer saçılımı",
        "intent_check": "Exact match: semiconductor wafer surface defect inspection dark-field laser scattering.",
    },
    "GMQ-13": {
        "tr_query": "hata toleranslı dağıtık nesne bellek küme depolama indeksleme",
        "intent_check": "Exact match: fault tolerant distributed object memory cluster storage indexing.",
    },
    "GMQ-14": {
        "tr_query": "dinamik uç bulut iş yükü tahsisi politika orkestrasyon ağ vekili",
        "intent_check": "Exact match: dynamic edge cloud workload allocation policy orchestration network proxy.",
    },
    "GMQ-16": {
        "tr_query": "uzaktan kumandalı çok eklemli robotik manipülatör ana bağımlı kinematik kontrolü",
        "intent_check": "Exact match: teleoperated multi joint robotic manipulator master slave kinematics control.",
    },
    "GMQ-17": {
        "tr_query": "işbirlikçi kablosuz mimo sensör ağı kanal durumu geri bildirimi modülasyon",
        "intent_check": "Exact match: cooperative wireless mimo sensor network channel state feedback modulation.",
    },
    "GMQ-19": {
        "tr_query": "dağınık yansıma optik spektroskopi örnek tutucu spektrometre analizör",
        "intent_check": "Exact match: diffuse reflectance optical spectroscopy sample holder spectrometer analyzer.",
    },
}

# Experimental R01 extended glossary — kept STRICTLY isolated from production catalog_search.py!
# Explicitly flagged as DEV_SET_TUNING (not zero-shot).
R01_EXTENDED_TR_GLOSSARY_ADDITIONS: dict[str, str] = {
    "kapasitif": "capacitive",
    "ölçümü": "measurement",
    "olcumu": "measurement",
    "ölçüm": "measurement",
    "olcum": "measurement",
    "solenoid": "solenoid",
    "sürücü": "driver",
    "devresi": "circuit",
    "sulama": "irrigation",
    "aktif hücre dengeleme": "active cell balancing",
    "yük aktarımı": "charge shuttling",
    "çok hücreli": "multi-cell",
    "batarya paketi": "battery pack",
    "şarj durumu tahmini": "state of charge estimation",
    "genişletilmiş kalman filtresi": "extended kalman filter",
    "açık devre voltaj": "open circuit voltage",
    "histerezisi": "hysteresis",
    "fotopletismografi": "photoplethysmography",
    "hareket gürültüsü giderme": "motion artifact cancellation",
    "çift dalga boyu": "dual wavelength",
    "manşonsuz": "cuffless",
    "sürekli kan basıncı izleme": "continuous blood pressure monitoring",
    "nabız geçiş süresi": "pulse transit time",
    "otomatik optik muayene": "automated optical inspection",
    "baskılı devre kartı": "printed circuit board",
    "lehim köprüsü": "solder bridge",
    "yarı iletken plaka": "semiconductor wafer",
    "yüzey kusuru": "surface defect",
    "muayenesi": "inspection",
    "karanlık alan": "dark-field",
    "lazer saçılımı": "laser scattering",
    "hata toleranslı": "fault tolerant",
    "dağıtık": "distributed",
    "nesne": "object",
    "bellek": "memory",
    "küme": "cluster",
    "depolama": "storage",
    "indeksleme": "indexing",
    "dinamik": "dynamic",
    "uç bulut": "edge cloud",
    "iş yükü tahsisi": "workload allocation",
    "politika orkestrasyon": "policy orchestration",
    "ağ vekili": "network proxy",
    "uzaktan kumandalı": "teleoperated",
    "çok eklemli": "multi joint",
    "robotik manipülatör": "robotic manipulator",
    "ana bağımlı": "master slave",
    "kinematik": "kinematics",
    "kontrolü": "control",
    "işbirlikçi": "cooperative",
    "kablosuz": "wireless",
    "ağı": "network",
    "kanal durumu geri bildirimi": "channel state feedback",
    "modülasyon": "modulation",
    "dağınık yansıma": "diffuse reflectance",
    "örnek tutucu": "sample holder",
    "spektrometre": "spectrometer",
    "analizör": "analyzer",
}


def _apply_extended_tr_glossary(query: str, glossary: dict[str, str]) -> dict[str, Any]:
    original = (query or "").strip()
    working = original.lower()
    matched: list[dict[str, str]] = []
    mapped_en_tokens: set[str] = set()

    for tr_phrase in sorted(glossary.keys(), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(tr_phrase)}(?!\w)", working):
            en_eq = glossary[tr_phrase]
            matched.append({"turkish": tr_phrase, "english": en_eq})
            for et in re.findall(r"[^\W_]+", en_eq.lower(), re.UNICODE):
                mapped_en_tokens.add(et)
            working = re.sub(rf"(?<!\w){re.escape(tr_phrase)}(?!\w)", f" {en_eq} ", working)

    raw_tokens = re.findall(r"[^\W_]+", working, re.UNICODE)
    unsupported: list[str] = []
    final_tokens: list[str] = []
    for tok in raw_tokens:
        if tok in TURKISH_STOPWORDS:
            continue
        if tok in mapped_en_tokens:
            if tok not in final_tokens:
                final_tokens.append(tok)
            continue
        if _is_likely_untranslated_turkish_token(tok):
            if tok not in unsupported:
                unsupported.append(tok)
        else:
            if tok not in final_tokens:
                final_tokens.append(tok)
            if not tok.isascii() and tok not in unsupported:
                unsupported.append(tok)

    return {
        "original_query": original,
        "expanded_query": " ".join(final_tokens) if final_tokens else original,
        "is_expanded": len(matched) > 0,
        "matched_mappings": matched,
        "unsupported_terms": unsupported,
        "glossary_size": len(glossary),
    }


def _estimate_prf_cpcs_unlabeled(
    query_text: str,
    catalog_searcher: PatentCatalogSearcher,
    limit: int = 15,
    min_freq: int = 2,
    top_n: int = 2,
) -> dict[str, Any]:
    """
    Delegates to shared deterministic, label-independent PRF CPC estimator
    (`src.ml.prf_cpc.estimate_prf_cpcs_unlabeled`) so experiment & inference match.
    """
    est = estimate_prf_cpcs_unlabeled(
        query_text,
        catalog_searcher=catalog_searcher,
        limit=limit,
        min_freq=min_freq,
        top_n=top_n,
    )
    return {
        "catalog_hits_scanned": est.catalog_hits_scanned,
        "estimated_cpc_prefixes": est.estimated_cpc_prefixes,
        "prefix_counts": est.prefix_counts,
        "tie_break_rule": est.tie_break_rule,
        "fallback_used": est.fallback_used,
        "fallback_reason": est.fallback_reason,
    }


def _paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = RANDOM_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diffs = a - b
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_b = np.empty(n_boot, dtype=np.float64)
    boot_d = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_a[bi] = np.mean(a[idx])
        boot_b[bi] = np.mean(b[idx])
        boot_d[bi] = np.mean(diffs[idx])
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "n_queries": int(n),
        "n_bootstrap": int(n_boot),
        "seed": int(seed),
        "method": "paired_query_level_percentile_bootstrap",
        "ml_mean": round(float(np.mean(a)), 6),
        "ml_ci95": [round(float(np.percentile(boot_a, lo_q)), 6), round(float(np.percentile(boot_a, hi_q)), 6)],
        "bm25_mean": round(float(np.mean(b)), 6),
        "bm25_ci95": [round(float(np.percentile(boot_b, lo_q)), 6), round(float(np.percentile(boot_b, hi_q)), 6)],
        "delta_mean": round(float(np.mean(diffs)), 6),
        "delta_ci95": [round(float(np.percentile(boot_d, lo_q)), 6), round(float(np.percentile(boot_d, hi_q)), 6)],
        "prop_boot_delta_gt_0": round(float(np.mean(boot_d > 0.0)), 4),
    }


def _build_raw7_and_wc(
    records: list[dict[str, Any]],
    clean_inputs: list[dict[str, Any]],
    patent_lookup: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ext = GeneralFeatureExtractor(avg_corpus_word_count=5000.0)
    raw7 = np.zeros((len(records), 7), dtype=np.float64)
    wcs = np.zeros(len(records), dtype=np.float64)
    pubs: list[str] = []
    for i, (r, ci) in enumerate(zip(records, clean_inputs)):
        pub = str(r["publication_number"]).strip().upper()
        pubs.append(pub)
        p_obj = patent_lookup.get(pub, {})
        wcs[i] = float(GeneralFeatureExtractor._compute_patent_word_count(p_obj))
        _, vec = extract_canonical_features(
            ext,
            query_text=ci["query_text"],
            patent_record=p_obj,
            raw_bm25_score=ci["raw_bm25_score"],
            max_query_bm25_score=ci["max_query_bm25_score"],
            best_passage_text=ci["best_passage_text"],
            query_target_cpcs=ci["target_cpc_prefixes"],
            normalize_turkish=False,
        )
        raw7[i, :] = vec[:7]
    return raw7, wcs, pubs


def run_r01_pipeline(exp_dir: Path = R01_DIR) -> dict[str, Any]:
    exp_dir = Path(exp_dir)
    tables_dir = exp_dir / "tables"
    model_dir = exp_dir / "model_artifact"
    ckpt_dir = exp_dir / "checkpoints"
    hv_dir = exp_dir / "human_verification"
    for d in (tables_dir, model_dir, ckpt_dir, hv_dir):
        d.mkdir(parents=True, exist_ok=True)

    r01_cfg = {
        **EXPERIMENT_CONFIG,
        "task_code": "PAT-0710-AI-D01-R01",
        "config_version": R01_CONFIG_VERSION,
        "r01_fixes": [
            "Finding A: Protocol-matched strict inner CV isolation (query/family/joint/domain/strict-domain).",
            "Finding B: Explicit separation of query_macro_oof vs fold_macro_mean/std.",
            "Finding C: Exact expected_query_size=11 and UNKNOWN completeness when omitted.",
            "Finding D: Explicit ndcg_graded_012@K vs ndcg_binary_t2@K; no (1|2) thresholded F1 on class-2 target.",
            "Finding E: code_sha256 + physical output artifact SHA-256 verification on checkpoint resume.",
        ],
        "cpc_variants": ["V1", "V2", "V3", "V4", "V5_PRF_CATALOG_FTS5"],
        "bootstrap_seed": RANDOM_SEED,
        "bootstrap_iterations": 5000,
    }
    config_sha = compute_config_sha256(r01_cfg)
    code_sha = compute_code_version_sha256()
    dataset = load_ai_experimental_dev_dataset()
    dataset_sha = dataset.hashes["ai_jsonl_sha256"]

    atomic_write_json(exp_dir / "r01_experiment_config.json", {**r01_cfg, "config_sha256": config_sha, "code_sha256": code_sha})
    ckpt_mgr = GateCheckpointManager(ckpt_dir, config_sha256=config_sha, dataset_sha256=dataset_sha, code_sha256=code_sha)

    bm25_engine = BM25SearchEngine.from_corpus_version("GENERAL_V3")
    patent_lookup = bm25_engine.patent_metadata_map
    retrieval_signals = compute_independent_retrieval_signals(
        dataset.records, dataset.dev_queries, bm25_engine,
        locked_test_query_ids=dataset.locked_test_query_ids,
    )
    clean_inputs_v1 = build_clean_feature_inputs(dataset.records, retrieval_signals, dataset.dev_queries)
    invariance_res = verify_feature_label_invariance(dataset.records, retrieval_signals, dataset.dev_queries, patent_lookup)
    raw7_v1, wc_arr, pubs_list = _build_raw7_and_wc(dataset.records, clean_inputs_v1, patent_lookup)

    protocols = list(EXPERIMENT_CONFIG["protocols"])
    protocol_folds = {p: build_protocol_folds(dataset.records, p, expected_query_size=11, seed=RANDOM_SEED) for p in protocols}

    # ------------------------------------------------------------------
    # GATE-1: Re-run corrected protocols (Findings A-D) & compare vs D01
    # ------------------------------------------------------------------
    g1_start = datetime.now(timezone.utc).isoformat()
    r01_bench_path = tables_dir / "r01_benchmark_all_protocols.json"
    r01_c2_path = tables_dir / "r01_class2_strict_sensitivity.json"
    d01_vs_r01_csv = tables_dir / "d01_vs_r01_comparison.csv"
    d01_vs_r01_json = tables_dir / "d01_vs_r01_comparison.json"

    r01_bench: dict[str, dict[str, Any]] = {}
    r01_c2: dict[str, dict[str, Any]] = {}
    inner_iso_proof: list[dict[str, Any]] = []

    if ckpt_mgr.can_resume("GATE-1", output_base_dir=exp_dir) is not None:
        print("[GATE-1 RESUMED] Verified checkpoint & output SHA-256.", flush=True)
        r01_bench = json.loads(r01_bench_path.read_text(encoding="utf-8"))
        r01_c2 = json.loads(r01_c2_path.read_text(encoding="utf-8"))
    else:
        for pname in protocols:
            folds = protocol_folds[pname]
            r01_bench[pname] = {}
            for mname in MODEL_ORDER:
                if mname == "baseline_random":
                    res = _evaluate_random_baseline_multiseed(
                        pname, folds, dataset.records, clean_inputs_v1, retrieval_signals, patent_lookup, k_values=(3, 5, 10)
                    )
                else:
                    res = _evaluate_model_on_protocol(
                        mname, pname, folds, dataset.records, clean_inputs_v1, retrieval_signals, patent_lookup,
                        k_values=(3, 5, 10), use_nested_cv=True, seed=RANDOM_SEED,
                        precomputed_raw_7=raw7_v1, precomputed_wc=wc_arr, precomputed_pubs=pubs_list,
                    )
                r01_bench[pname][mname] = _compact_model_result(res)
                if mname in {"logistic_regression", "svm_linear"}:
                    inner_iso_proof.append({
                        "protocol": pname,
                        "model": mname,
                        "inner_split_mode": res["inner_split_mode"],
                        "folds_inner_summary": [
                            {
                                "fold_id": f["fold_id"],
                                "status": f["inner_cv"].get("inner_cv_status"),
                                "inner_folds_valid": f["inner_cv"].get("inner_folds_valid"),
                                "max_q_ov": f["inner_cv"].get("inner_max_query_overlap"),
                                "max_g_ov": f["inner_cv"].get("inner_max_family_overlap"),
                                "max_d_ov": f["inner_cv"].get("inner_max_domain_overlap"),
                                "dropped_pairs": f["inner_cv"].get("inner_dropped_pairs_total"),
                                "selected_params": f.get("selected_params"),
                            }
                            for f in res["folds"]
                        ],
                    })
                print(
                    f"  [R01 {pname}] {mname:20s} | inner={res['inner_split_mode']:20s} "
                    f"| fold_nDCG@5={res['fold_macro_mean'].get('ndcg@5')} "
                    f"| oof_nDCG@5={res['query_macro_oof'].get('ndcg@5') if res['query_macro_oof'] else 'N/A'}",
                    flush=True,
                )

        # Finding D: strict class-2 sensitivity (ndcg_binary_t2@5 & threshold-free AUC/AP only)
        for pname in ("protocol_A", "lodo_strict_family"):
            r01_c2[pname] = {}
            for mname in ["baseline_bm25", *PRIMARY_ML_FAMILIES]:
                res_c2 = _evaluate_model_on_protocol(
                    mname, pname, protocol_folds[pname], dataset.records, clean_inputs_v1, retrieval_signals, patent_lookup,
                    k_values=(3, 5, 10), binary_eval_threshold=2, use_nested_cv=True, seed=RANDOM_SEED,
                    precomputed_raw_7=raw7_v1, precomputed_wc=wc_arr, precomputed_pubs=pubs_list,
                )
                r01_c2[pname][mname] = _compact_model_result(res_c2)

        # Build explicit D01 vs R01 comparison table (separating query_macro_oof vs fold_macro_mean!)
        d01_bench = json.loads((D01_DIR / "tables" / "benchmark_results_all_protocols.json").read_text(encoding="utf-8"))
        cmp_rows = []
        for pname in protocols:
            for mname in MODEL_ORDER:
                d_res = d01_bench[pname][mname]
                r_res = r01_bench[pname][mname]
                d_oof = d_res["oof_ir_evaluation"]["macro_means"] if d_res.get("oof_ir_evaluation") else {}
                r_oof = r_res["query_macro_oof"] or {}
                d_fold = d_res["fold_ir_summary"]["mean"]
                r_fold = r_res["fold_macro_mean"]
                cmp_rows.append({
                    "protocol": pname,
                    "model": mname,
                    "inner_split_mode_r01": r_res["inner_split_mode"],
                    "d01_oof_ndcg5": d_oof.get("ndcg@5"),
                    "r01_oof_ndcg5": r_oof.get("ndcg@5"),
                    "d01_oof_map5": d_oof.get("map@5"),
                    "r01_oof_map5": r_oof.get("map@5"),
                    "d01_oof_mrr": d_oof.get("mrr"),
                    "r01_oof_mrr": r_oof.get("mrr"),
                    "d01_fold_ndcg5_mean": d_fold.get("ndcg@5"),
                    "r01_fold_ndcg5_mean": r_fold.get("ndcg@5"),
                    "d01_fold_map5_mean": d_fold.get("map@5"),
                    "r01_fold_map5_mean": r_fold.get("map@5"),
                    "d01_fold_mrr_mean": d_fold.get("mrr"),
                    "r01_fold_mrr_mean": r_fold.get("mrr"),
                    "r01_full_queries": (r_res["oof_ir_evaluation"]["full_queries_count"] if r_res.get("oof_ir_evaluation") else r_res["folds"][0].get("ir_evaluable_queries") if pname == "protocol_C" else 0),
                    "r01_partial_queries_in_folds": sum(1 for f in r_res["folds"] if f.get("ir_evaluable_queries") is not None) if pname == "protocol_B" else (3 if pname == "protocol_C" else 0),
                    "metric_definition_changed": pname in {"protocol_B", "protocol_C"} or r_res["inner_split_mode"] in {"joint_query_family", "domain_aware", "domain_strict_family"},
                })

        inner_proof_path = tables_dir / "inner_cv_isolation_proof.json"
        atomic_write_json(r01_bench_path, r01_bench)
        atomic_write_json(r01_c2_path, r01_c2)
        atomic_write_json(inner_proof_path, inner_iso_proof)
        atomic_write_json(tables_dir / "feature_label_invariance_r01.json", invariance_res)
        atomic_write_csv(d01_vs_r01_csv, cmp_rows)
        atomic_write_json(d01_vs_r01_json, cmp_rows)

        # Save GATE-1 checkpoint with explicit output_base_dir so resume verifies relative paths
        ckpt_mgr.save(
            "GATE-1", status="PASS", started_at_utc=g1_start,
            output_paths=[r01_bench_path, r01_c2_path, inner_proof_path, d01_vs_r01_csv, d01_vs_r01_json],
            output_base_dir=exp_dir,
            completed_models=MODEL_ORDER,
            completed_folds=[f"{p}:{len(protocol_folds[p])}" for p in protocols],
        )
        print("[GATE-1 PASS] Corrected protocols A-D, strict class-2, and inner isolation proof saved.", flush=True)

    # ------------------------------------------------------------------
    # GATE-4: Free-Query CPC Robustness Study (V1..V5)
    # ------------------------------------------------------------------
    g4_start = datetime.now(timezone.utc).isoformat()
    cpc_json_path = tables_dir / "cpc_robustness_v1_to_v5.json"
    cpc_csv_path = tables_dir / "cpc_robustness_v1_to_v5.csv"
    prf_path = tables_dir / "v5_prf_cpc_estimates.json"

    catalog_searcher = PatentCatalogSearcher()
    if ckpt_mgr.can_resume("GATE-4", output_base_dir=exp_dir) is not None:
        print("[GATE-4 RESUMED] Verified checkpoint & output SHA-256.", flush=True)
        cpc_results = json.loads(cpc_json_path.read_text(encoding="utf-8"))
        prf_estimates = json.loads(prf_path.read_text(encoding="utf-8"))
    else:
        # Build V5 PRF-estimated CPC prefixes strictly from unlabeled Layer-A FTS5 catalog hits
        prf_estimates: dict[str, Any] = {}
        dev_queries_v5: dict[str, dict[str, Any]] = {}
        dev_queries_v0: dict[str, dict[str, Any]] = {}
        for qid, q_obj in sorted(dataset.dev_queries.items()):
            est_info = _estimate_prf_cpcs_unlabeled(q_obj["query_text"], catalog_searcher, limit=15, min_freq=2, top_n=2)
            prf_estimates[qid] = {
                "domain_id": q_obj["domain_id"],
                "reference_target_cpc_prefixes": q_obj.get("target_cpc_prefixes"),
                "creation_source": q_obj.get("creation_source"),
                **est_info,
            }
            dev_queries_v5[qid] = {**q_obj, "target_cpc_prefixes": est_info["estimated_cpc_prefixes"]}
            dev_queries_v0[qid] = {**q_obj, "target_cpc_prefixes": ""}

        clean_inputs_v0 = build_clean_feature_inputs(dataset.records, retrieval_signals, dev_queries_v0)
        clean_inputs_v5 = build_clean_feature_inputs(dataset.records, retrieval_signals, dev_queries_v5)
        raw7_v0, _, _ = _build_raw7_and_wc(dataset.records, clean_inputs_v0, patent_lookup)
        raw7_v5, _, _ = _build_raw7_and_wc(dataset.records, clean_inputs_v5, patent_lookup)

        feats_all_8 = list(GENERAL_FEATURE_NAMES)
        feats_no_cpc_7 = [f for f in GENERAL_FEATURE_NAMES if f != "query_cpc_alignment"]

        cpc_models = ["baseline_bm25", "logistic_regression", "svm_linear", "random_forest"]
        cpc_protocols = ["protocol_A", "protocol_C", "lodo_strict_family"]
        cpc_results: dict[str, Any] = {}
        cpc_flat_rows: list[dict[str, Any]] = []

        for pname in cpc_protocols:
            folds = protocol_folds[pname]
            cpc_results[pname] = {}
            for variant in ("V1_ref_cpc", "V2_train_cpc_val_nocpc", "V3_drop_cpc_7f", "V4_zero_cpc_8f", "V5_prf_catalog_cpc"):
                cpc_results[pname][variant] = {}
                for mname in cpc_models:
                    if mname == "baseline_bm25":
                        res_c = r01_bench[pname]["baseline_bm25"]
                    elif variant == "V1_ref_cpc":
                        res_c = r01_bench[pname][mname]
                    elif variant == "V2_train_cpc_val_nocpc":
                        # Train strictly on V1 (with CPC), evaluate strictly on V0 (CPC=0.0)
                        fold_outs = []
                        oof_recs_v2, oof_sc_v2, oof_pr_v2, oof_yt_v2 = [], [], [], []
                        inner_mode = _evaluate_model_on_protocol.__globals__["_inner_split_mode_for_protocol"](pname)
                        from src.ml.models import _fit_transform_cached_fold, select_hyperparams_nested_cv
                        std_flag = mname in STANDARDIZED_MODEL_FAMILIES
                        t0 = time.perf_counter()
                        for fold in folds:
                            tr_i, va_i = list(fold["train_indices"]), list(fold["val_indices"])
                            tr_recs = [dataset.records[i] for i in tr_i]
                            va_recs = [dataset.records[i] for i in va_i]
                            y_tr = np.asarray([int(r["y_binary"]) for r in tr_recs], dtype=int)
                            y_va = np.asarray([int(r["y_binary"]) for r in va_recs], dtype=int)
                            best_p, inner_info = select_hyperparams_nested_cv(
                                mname, [clean_inputs_v1[i] for i in tr_i], tr_recs, patent_lookup,
                                inner_split_mode=inner_mode, k_primary=5, feature_names=feats_all_8, seed=RANDOM_SEED,
                                precomputed_train_raw_7=raw7_v1[tr_i], precomputed_train_wc=wc_arr[tr_i], precomputed_train_pubs=[pubs_list[i] for i in tr_i],
                            )
                            # Fit scaler & word-count strictly on V1 train, apply to V0 val (CPC zeroed!)
                            ft_tr = FoldFeatureTransformer(feature_names=feats_all_8).fit([clean_inputs_v1[i] for i in tr_i], patent_lookup)
                            X_tr_m = ft_tr.transform([clean_inputs_v1[i] for i in tr_i], patent_lookup, standardize=std_flag)
                            X_va_m = ft_tr.transform([clean_inputs_v0[i] for i in va_i], patent_lookup, standardize=std_flag)
                            est = create_estimator(mname, best_p, seed=RANDOM_SEED)
                            fit_estimator(est, mname, X_tr_m, y_tr, best_p)
                            yp, ys, stype = score_estimator(est, X_va_m, mname)
                            ir_f = evaluate_ranking_by_query(va_recs, ys.tolist(), k_values=(3, 5, 10), expected_query_size=11)
                            from src.ml.metrics import compute_binary_classification_metrics
                            cl_f = compute_binary_classification_metrics(y_va, yp, ys, score_type=stype)
                            fold_outs.append({"fold_id": fold["fold_id"], "status": "COMPLETED", "ir_metrics": ir_f["macro_means"], "classification_metrics": cl_f, "selected_params": best_p, "inner_cv": inner_info})
                            oof_recs_v2.extend(va_recs); oof_sc_v2.extend(ys.tolist()); oof_pr_v2.extend(yp.tolist()); oof_yt_v2.extend(y_va.tolist())
                        t_el = time.perf_counter() - t0
                        can_pool = pname in {"protocol_A", "lodo_strict_family"}
                        oof_ir_v2 = evaluate_ranking_by_query(oof_recs_v2, oof_sc_v2, k_values=(3, 5, 10), expected_query_size=11) if can_pool else None
                        from src.ml.metrics import compute_binary_classification_metrics
                        oof_cl_v2 = compute_binary_classification_metrics(oof_yt_v2, oof_pr_v2, oof_sc_v2)
                        res_c = {
                            "model_family": mname, "protocol_name": pname, "total_train_time_sec": round(t_el, 4),
                            "fold_macro_mean": {k: round(float(np.mean([f["ir_metrics"][k] for f in fold_outs if f["ir_metrics"].get(k) is not None])), 6) for k in ("ndcg@3", "ndcg@5", "ndcg@10", "map@5", "mrr", "precision@5", "recall@5")},
                            "fold_macro_std": {"ndcg@5": round(float(np.std([f["ir_metrics"]["ndcg@5"] for f in fold_outs if f["ir_metrics"].get("ndcg@5") is not None])), 6)},
                            "query_macro_oof": (oof_ir_v2["macro_means"] if oof_ir_v2 else None),
                            "oof_ir_evaluation": oof_ir_v2,
                            "oof_classification_metrics": oof_cl_v2,
                            "folds": fold_outs,
                        }
                    elif variant == "V3_drop_cpc_7f":
                        res_c = _compact_model_result(
                            _evaluate_model_on_protocol(
                                mname, pname, folds, dataset.records, clean_inputs_v0, retrieval_signals, patent_lookup,
                                k_values=(3, 5, 10), feature_names=feats_no_cpc_7, use_nested_cv=True, seed=RANDOM_SEED,
                                precomputed_raw_7=raw7_v0, precomputed_wc=wc_arr, precomputed_pubs=pubs_list,
                            )
                        )
                    elif variant == "V4_zero_cpc_8f":
                        res_c = _compact_model_result(
                            _evaluate_model_on_protocol(
                                mname, pname, folds, dataset.records, clean_inputs_v0, retrieval_signals, patent_lookup,
                                k_values=(3, 5, 10), feature_names=feats_all_8, use_nested_cv=True, seed=RANDOM_SEED,
                                precomputed_raw_7=raw7_v0, precomputed_wc=wc_arr, precomputed_pubs=pubs_list,
                            )
                        )
                    else:  # V5_prf_catalog_cpc
                        res_c = _compact_model_result(
                            _evaluate_model_on_protocol(
                                mname, pname, folds, dataset.records, clean_inputs_v5, retrieval_signals, patent_lookup,
                                k_values=(3, 5, 10), feature_names=feats_all_8, use_nested_cv=True, seed=RANDOM_SEED,
                                precomputed_raw_7=raw7_v5, precomputed_wc=wc_arr, precomputed_pubs=pubs_list,
                            )
                        )

                    cpc_results[pname][variant][mname] = res_c
                    qm = res_c.get("query_macro_oof") or {}
                    fm = res_c.get("fold_macro_mean") or {}
                    fstd = res_c.get("fold_macro_std") or {}
                    cl = res_c.get("oof_classification_metrics") or {}
                    metric_src = qm if qm else fm
                    cpc_flat_rows.append({
                        "protocol": pname, "variant": variant, "model": mname,
                        "metric_basis": "query_macro_oof" if qm else "fold_macro_mean",
                        "ndcg@3": metric_src.get("ndcg@3"),
                        "ndcg@5": metric_src.get("ndcg@5"),
                        "ndcg@10": metric_src.get("ndcg@10"),
                        "map@5": metric_src.get("map@5"),
                        "mrr": metric_src.get("mrr"),
                        "precision@5": metric_src.get("precision@5"),
                        "pool_recall@5": metric_src.get("recall@5"),
                        "roc_auc": cl.get("roc_auc"),
                        "fold_ndcg5_std": fstd.get("ndcg@5"),
                        "train_time_sec": res_c.get("total_train_time_sec"),
                    })
                    print(f"  [CPC {pname} {variant}] {mname:20s} ndcg@5={metric_src.get('ndcg@5')} auc={cl.get('roc_auc')}", flush=True)

        atomic_write_json(prf_path, prf_estimates)
        atomic_write_json(cpc_json_path, cpc_results)
        atomic_write_csv(cpc_csv_path, cpc_flat_rows)
        ckpt_mgr.save("GATE-4", status="PASS", started_at_utc=g4_start, output_paths=[prf_path, cpc_json_path, cpc_csv_path], output_base_dir=exp_dir)
        print("[GATE-4 PASS] Completed V1-V5 free-query CPC robustness study.", flush=True)

    # ------------------------------------------------------------------
    # GATE-5: Real BM25 Top-10 / Top-20 / Top-50 Candidate Coverage Analysis
    # ------------------------------------------------------------------
    g5_start = datetime.now(timezone.utc).isoformat()
    topk_path = tables_dir / "gate5_bm25_topk_coverage.json"
    topk_csv = tables_dir / "gate5_bm25_topk_coverage.csv"

    pool_by_q: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in dataset.records:
        pool_by_q[r["query_id"]][r["publication_number"]] = r

    topk_rows = []
    topk_per_k: dict[str, Any] = {}
    for K in (10, 20, 50):
        latencies_ms = []
        pool_hits_sum = rel_hits_sum = rel_total_sum = c2_hits_sum = c2_total_sum = unjudged_sum = 0
        fam_covered_sum = fam_total_sum = 0
        q_details = []
        for qid in sorted(dataset.dev_queries.keys()):
            q_text = dataset.dev_queries[qid]["query_text"]
            t0 = time.perf_counter()
            res = bm25_engine.search(q_text, top_k_patents=K)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)

            ret_pubs = [x.publication_number for x in res]
            ret_set = set(ret_pubs)
            q_pool = pool_by_q[qid]
            rel_pubs = {p for p, rec in q_pool.items() if rec["y_graded"] >= 1}
            c2_pubs = {p for p, rec in q_pool.items() if rec["y_graded"] == 2}
            pool_fams = {rec["evaluation_group_id"] for rec in q_pool.values()}
            ret_fams = {q_pool[p]["evaluation_group_id"] for p in (ret_set & set(q_pool.keys()))}

            ph = len(ret_set & set(q_pool.keys()))
            rh = len(ret_set & rel_pubs)
            c2h = len(ret_set & c2_pubs)
            unjudged = len(ret_set - set(q_pool.keys()))

            pool_hits_sum += ph; rel_hits_sum += rh; rel_total_sum += len(rel_pubs)
            c2_hits_sum += c2h; c2_total_sum += len(c2_pubs); unjudged_sum += unjudged
            fam_covered_sum += len(ret_fams); fam_total_sum += len(pool_fams)

            row = {
                "top_k": K, "query_id": qid, "returned_count": len(ret_pubs),
                "frozen_pool_intersection": ph, "known_rel_hits": rh, "known_rel_total": len(rel_pubs),
                "known_rel_coverage": round(rh / len(rel_pubs), 4) if rel_pubs else None,
                "known_c2_hits": c2h, "known_c2_total": len(c2_pubs),
                "known_c2_coverage": round(c2h / len(c2_pubs), 4) if c2_pubs else None,
                "unjudged_candidates": unjudged,
                "pool_families_covered": len(ret_fams), "pool_families_total": len(pool_fams),
                "latency_ms": round(lat_ms, 2),
            }
            q_details.append(row)
            topk_rows.append(row)

        topk_per_k[f"top_{K}"] = {
            "k": K,
            "queries_count": len(q_details),
            "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
            "total_pool_intersection": pool_hits_sum,
            "known_rel_hits": rel_hits_sum,
            "known_rel_total": rel_total_sum,
            "known_rel_coverage": round(rel_hits_sum / rel_total_sum, 4) if rel_total_sum else None,
            "known_c2_hits": c2_hits_sum,
            "known_c2_total": c2_total_sum,
            "known_c2_coverage": round(c2_hits_sum / c2_total_sum, 4) if c2_total_sum else None,
            "total_unjudged_candidates": unjudged_sum,
            "avg_unjudged_per_query": round(unjudged_sum / len(q_details), 2),
            "pool_families_covered": fam_covered_sum,
            "pool_families_total": fam_total_sum,
            "caveat": (
                "Unjudged candidates are NEVER assumed irrelevant (label 0). "
                "This measures known-relevant pool capture ONLY — NOT full-corpus recall. "
                "ML reranking cannot rescue patents absent from BM25 Top-K."
            ),
            "per_query": q_details,
        }

    atomic_write_json(topk_path, topk_per_k)
    atomic_write_csv(topk_csv, topk_rows)
    ckpt_mgr.save("GATE-5", status="PASS", started_at_utc=g5_start, output_paths=[topk_path, topk_csv], output_base_dir=exp_dir)
    print(f"[GATE-5 PASS] Top-K coverage: T10={topk_per_k['top_10']['known_rel_coverage']}, T20={topk_per_k['top_20']['known_rel_coverage']}, T50={topk_per_k['top_50']['known_rel_coverage']}.", flush=True)

    # ------------------------------------------------------------------
    # GATE-6: Paired TR/EN Cross-Lingual Proxy Study (13 Dev Queries)
    # ------------------------------------------------------------------
    g6_start = datetime.now(timezone.utc).isoformat()
    tr_en_json = tables_dir / "gate6_tr_en_proxy_study.json"
    tr_en_csv = tables_dir / "gate6_tr_en_proxy_study.csv"

    extended_glossary = {**TURKISH_TECHNICAL_GLOSSARY, **R01_EXTENDED_TR_GLOSSARY_ADDITIONS}
    tr_en_rows = []
    agg_modes: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for qid in sorted(dataset.dev_queries.keys()):
        en_q = dataset.dev_queries[qid]["query_text"]
        tr_q = PAIRED_TR_DEV_QUERIES[qid]["tr_query"]
        q_pool = pool_by_q[qid]
        rel_pubs = {p for p, rec in q_pool.items() if rec["y_graded"] >= 1}

        t0 = time.perf_counter()
        en_hits = bm25_engine.search(en_q, top_k_patents=20)
        en_ms = (time.perf_counter() - t0) * 1000.0
        en_top10 = {r.publication_number for r in en_hits[:10]}
        en_top20 = {r.publication_number for r in en_hits[:20]}

        modes_spec = [
            ("EN_ORIGINAL", en_q, [], [], en_hits, en_ms),
        ]
        # TR_RAW
        t1 = time.perf_counter()
        tr_raw_hits = bm25_engine.search(tr_q, top_k_patents=20, enable_turkish_normalization=False)
        modes_spec.append(("TR_RAW", tr_q, [], [], tr_raw_hits, (time.perf_counter() - t1) * 1000.0))
        # TR_CURRENT_GLOSSARY
        cur_info = normalize_turkish_technical_query(tr_q)
        t2 = time.perf_counter()
        tr_cur_hits = bm25_engine.search(tr_q, top_k_patents=20, enable_turkish_normalization=True)
        modes_spec.append((
            "TR_CURRENT_GLOSSARY", cur_info["expanded_query"],
            cur_info["matched_mappings"], cur_info["unsupported_terms"],
            tr_cur_hits, (time.perf_counter() - t2) * 1000.0,
        ))
        # TR_EXTENDED_GLOSSARY_TUNED (isolated dev-tuned dictionary; NOT production default)
        ext_info = _apply_extended_tr_glossary(tr_q, extended_glossary)
        t3 = time.perf_counter()
        tr_ext_hits = bm25_engine.search(ext_info["expanded_query"], top_k_patents=20, enable_turkish_normalization=False)
        modes_spec.append((
            "TR_EXTENDED_GLOSSARY_TUNED", ext_info["expanded_query"],
            ext_info["matched_mappings"], ext_info["unsupported_terms"],
            tr_ext_hits, (time.perf_counter() - t3) * 1000.0,
        ))

        for mlabel, eff_q, matched, unsup, hits, ms in modes_spec:
            h10 = {r.publication_number for r in hits[:10]}
            h20 = {r.publication_number for r in hits[:20]}
            ov10 = len(h10 & en_top10) / 10.0 if en_top10 else 0.0
            ov20 = len(h20 & en_top20) / 20.0 if en_top20 else 0.0
            rc10 = len(h10 & rel_pubs) / len(rel_pubs) if rel_pubs else None
            rc20 = len(h20 & rel_pubs) / len(rel_pubs) if rel_pubs else None
            rec = {
                "query_id": qid,
                "domain_id": dataset.dev_queries[qid]["domain_id"],
                "mode": mlabel,
                "effective_query": eff_q,
                "matched_glossary_count": len(matched),
                "unsupported_terms_count": len(unsup),
                "unsupported_terms": ",".join(unsup),
                "top10_overlap_with_en": round(ov10, 4),
                "top20_overlap_with_en": round(ov20, 4),
                "known_rel_capture_top10": round(rc10, 4) if rc10 is not None else None,
                "known_rel_capture_top20": round(rc20, 4) if rc20 is not None else None,
                "bm25_returned": len(hits),
                "latency_ms": round(ms, 2),
            }
            tr_en_rows.append(rec)
            agg_modes[mlabel].append(rec)

    tr_en_summary = {
        "study_label": "CROSS_LINGUAL_PROXY_PAIRED_DEV_QUERIES",
        "caveat": (
            "Paired translations of the 13 allowed dev queries (NOT independent test queries, "
            "NOT Turkish human ground truth). TR_EXTENDED_GLOSSARY_TUNED is isolated dev-set tuning "
            "and does NOT modify production src/retrieval/catalog_search.py."
        ),
        "locked_queries_translated_count": 0,
        "by_mode": {
            m: {
                "avg_top10_overlap_with_en": round(float(np.mean([r["top10_overlap_with_en"] for r in rs])), 4),
                "avg_top20_overlap_with_en": round(float(np.mean([r["top20_overlap_with_en"] for r in rs])), 4),
                "avg_known_rel_capture_top10": round(float(np.mean([r["known_rel_capture_top10"] for r in rs if r["known_rel_capture_top10"] is not None])), 4),
                "avg_known_rel_capture_top20": round(float(np.mean([r["known_rel_capture_top20"] for r in rs if r["known_rel_capture_top20"] is not None])), 4),
                "avg_unsupported_terms": round(float(np.mean([r["unsupported_terms_count"] for r in rs])), 2),
                "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in rs])), 2),
            }
            for m, rs in agg_modes.items()
        },
        "per_query": tr_en_rows,
    }
    atomic_write_json(tr_en_json, tr_en_summary)
    atomic_write_csv(tr_en_csv, tr_en_rows)
    ckpt_mgr.save("GATE-6", status="PASS", started_at_utc=g6_start, output_paths=[tr_en_json, tr_en_csv], output_base_dir=exp_dir)
    print(f"[GATE-6 PASS] TR/EN proxy summary: {tr_en_summary['by_mode']}", flush=True)

    # ------------------------------------------------------------------
    # GATE-7: Robustness, Leave-One-Query-Out & Paired Bootstrap 95% CIs
    # ------------------------------------------------------------------
    g7_start = datetime.now(timezone.utc).isoformat()
    rob_path = tables_dir / "gate7_robustness_bootstrap_loo.json"
    loo_csv = tables_dir / "gate7_leave_one_query_out.csv"

    bm25_pq = r01_bench["protocol_A"]["baseline_bm25"]["oof_ir_evaluation"]["per_query"]
    variants_for_rob = {
        "V1_ref_cpc_logreg": cpc_results["protocol_A"]["V1_ref_cpc"]["logistic_regression"]["oof_ir_evaluation"]["per_query"],
        "V3_no_cpc_7f_logreg": cpc_results["protocol_A"]["V3_drop_cpc_7f"]["logistic_regression"]["oof_ir_evaluation"]["per_query"],
        "V5_prf_cpc_logreg": cpc_results["protocol_A"]["V5_prf_catalog_cpc"]["logistic_regression"]["oof_ir_evaluation"]["per_query"],
        "V1_ref_cpc_svmlin": cpc_results["protocol_A"]["V1_ref_cpc"]["svm_linear"]["oof_ir_evaluation"]["per_query"],
        "V3_no_cpc_7f_svmlin": cpc_results["protocol_A"]["V3_drop_cpc_7f"]["svm_linear"]["oof_ir_evaluation"]["per_query"],
    }
    qids_sorted = sorted(bm25_pq.keys())
    bm25_vals = [float(bm25_pq[q]["ndcg@5"]) for q in qids_sorted]

    bootstrap_summary: dict[str, Any] = {}
    loo_rows: list[dict[str, Any]] = []
    for label, pq in variants_for_rob.items():
        m_vals = [float(pq[q]["ndcg@5"]) for q in qids_sorted]
        bootstrap_summary[label] = _paired_bootstrap_ci(m_vals, bm25_vals, n_boot=5000, seed=RANDOM_SEED)
        comp = compare_rankings_per_query(pq, bm25_pq, metric_key="ndcg@5")
        bootstrap_summary[label]["wins"] = comp["ml_wins"]
        bootstrap_summary[label]["losses"] = comp["bm25_wins"]
        bootstrap_summary[label]["ties"] = comp["ties"]
        for drop_q in qids_sorted:
            rem_d = [float(pq[q]["ndcg@5"]) - float(bm25_pq[q]["ndcg@5"]) for q in qids_sorted if q != drop_q]
            loo_rows.append({
                "variant": label,
                "excluded_query": drop_q,
                "mean_delta_ndcg5_excl_q": round(float(np.mean(rem_d)), 6),
                "full_13q_mean_delta_ndcg5": round(float(np.mean(np.array(m_vals) - np.array(bm25_vals))), 6),
            })

    # HTML vs HUPD breakdown on Protocol A OOF ranking presence
    src_breakdown: dict[str, Any] = {}
    for src_val in ("CLAIMS_AND_DESCRIPTION_VERIFIED", "HTML_SNIPPET_VERIFIED_ONLY"):
        sub = [r for r in dataset.records if dataset.sensitivity_metadata[r["pair_id"]]["source_verification_status"] == src_val]
        src_breakdown[src_val] = {
            "count": len(sub),
            "label_dist": dict(Counter(str(r["y_graded"]) for r in sub)),
        }

    rob_payload = {
        "paired_bootstrap_vs_bm25_ndcg5": bootstrap_summary,
        "source_distribution": src_breakdown,
        "gmq10_loo_verification_v1_logreg": next(r["mean_delta_ndcg5_excl_q"] for r in loo_rows if r["variant"] == "V1_ref_cpc_logreg" and r["excluded_query"] == "GMQ-10"),
        "small_sample_disclaimer": (
            "With only 13 development queries (7 already tied at BM25 nDCG@5=1.0), bootstrap CIs are "
            "exploratory and DO NOT constitute definitive statistical proof of superiority."
        ),
    }
    atomic_write_json(rob_path, rob_payload)
    atomic_write_csv(loo_csv, loo_rows)
    ckpt_mgr.save("GATE-7", status="PASS", started_at_utc=g7_start, output_paths=[rob_path, loo_csv], output_base_dir=exp_dir)
    print(f"[GATE-7 PASS] V1 excl GMQ-10 delta={rob_payload['gmq10_loo_verification_v1_logreg']}; V3 delta={bootstrap_summary['V3_no_cpc_7f_logreg']['delta_mean']}; V5 delta={bootstrap_summary['V5_prf_cpc_logreg']['delta_mean']}", flush=True)

    # ------------------------------------------------------------------
    # GATE-8: Save R01 Safe Pure-JSON Model Artifact + End-to-End Parity Proof
    # ------------------------------------------------------------------
    g8_start = datetime.now(timezone.utc).isoformat()
    # Select best FREE-QUERY safe model between V3 (no CPC) and V5 (unlabeled PRF CPC)
    v3_lr = cpc_results["protocol_A"]["V3_drop_cpc_7f"]["logistic_regression"]
    v5_lr = cpc_results["protocol_A"]["V5_prf_catalog_cpc"]["logistic_regression"]
    if (v5_lr["query_macro_oof"]["ndcg@5"] or 0.0) >= (v3_lr["query_macro_oof"]["ndcg@5"] or 0.0):
        chosen_variant = "V5_prf_catalog_cpc"
        chosen_features = list(GENERAL_FEATURE_NAMES)
        chosen_inputs = clean_inputs_v5
        chosen_params = v5_lr["consensus_params"]
    else:
        chosen_variant = "V3_drop_cpc_7f"
        chosen_features = [f for f in GENERAL_FEATURE_NAMES if f != "query_cpc_alignment"]
        chosen_inputs = clean_inputs_v0
        chosen_params = v3_lr["consensus_params"]

    ft_safe = FoldFeatureTransformer(feature_names=chosen_features).fit(chosen_inputs, patent_lookup)
    X_all_safe = ft_safe.transform(chosen_inputs, patent_lookup, standardize=True)
    y_all_bin = np.asarray([int(r["y_binary"]) for r in dataset.records], dtype=int)
    est_safe = create_estimator("logistic_regression", chosen_params, seed=RANDOM_SEED)
    fit_estimator(est_safe, "logistic_regression", X_all_safe, y_all_bin, chosen_params)
    sk_probs = est_safe.predict_proba(X_all_safe)[:, 1]

    meta_in = {
        "status": "AI_EXPERIMENTAL_ONLY",
        "experimental_ml_status": "AI_EXPERIMENT_TRAINED",
        "production_ml_status": "ML_NOT_TRAINED / NOT_READY",
        "task_code": "PAT-0710-AI-D01-R01",
        "selected_cpc_variant": chosen_variant,
        "model_family": "logistic_regression",
        "hyperparameters": chosen_params,
        "standardize": True,
        "multiclass": False,
        "score_type": "predict_proba",
        "feature_names": chosen_features,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_sha256": dataset.hashes["ai_jsonl_sha256"],
        "experiment_plan_sha256": dataset.hashes["experiment_plan_sha256"],
        "manifest_sha256": dataset.hashes["manifest_sha256"],
        "queries_sha256": dataset.hashes["queries_sha256"],
        "config_sha256": config_sha,
        "code_sha256": code_sha,
        "random_seed": RANDOM_SEED,
        "python_version": sys.version,
        "platform": platform.platform(),
        "library_versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_pairs_count": len(dataset.records),
        "annotation_source": "AI_MODEL",
        "human_verified": False,
        "usage_limits": [
            "Strictly AI_EXPERIMENTAL_ONLY; BM25 remains default production ranking.",
            "Pure JSON artifact (SAFE_LINEAR_JSON_V1) contains zero executable pickle/joblib objects.",
            "Final 143-pair fit is NOT an unbiased validation/test metric.",
            "Locked final test (77 pairs) has NOT been opened or evaluated.",
        ],
    }
    saved_meta = save_safe_linear_json_artifact(est_safe, ft_safe.to_serializable_state(), meta_in, model_dir)
    loaded_safe = ExperimentalMLReranker.from_artifact_dir(model_dir, allow_pickle_joblib=False)
    json_probs = loaded_safe.score_feature_matrix(X_all_safe, feature_names=chosen_features)
    max_num_diff = float(np.max(np.abs(sk_probs - json_probs)))
    assert max_num_diff < 1e-12, f"Pure JSON numerical drift too large: {max_num_diff}"

    # End-to-End Training vs Inference Parity Audit across ALL 13 dev queries (live search_with_coverage top-609)
    raw_feat_diffs = []
    std_feat_diffs = []
    score_diffs = []
    rank_mismatches = 0
    pairs_audited = 0
    idx_by_pid = {r["pair_id"]: i for i, r in enumerate(dataset.records)}

    for qid in sorted(dataset.dev_queries.keys()):
        q_obj = dataset.dev_queries[qid]
        q_cpcs = prf_estimates[qid]["estimated_cpc_prefixes"] if chosen_variant == "V5_prf_catalog_cpc" else ""
        live_items, _, _ = loaded_safe.rerank(
            query=q_obj["query_text"],
            bm25_engine=bm25_engine,
            top_k_candidates=609,
            top_k_return=609,
            query_target_cpcs=q_cpcs,
        )
        live_map = {it.publication_number: it for it in live_items}
        # Compare overlapping positive-BM25 pool candidates
        q_pool_pos = [
            r for r in dataset.records
            if r["query_id"] == qid and retrieval_signals[r["pair_id"]]["raw_bm25_score"] > 0.0
        ]
        train_pairs_scores = []
        inf_pairs_scores = []
        for r in q_pool_pos:
            pid = r["pair_id"]
            pub = r["publication_number"]
            if pub not in live_map:
                continue
            it = live_map[pub]
            ci = chosen_inputs[idx_by_pid[pid]]
            tr_fdict, _ = extract_canonical_features(
                ft_safe.extractor,
                query_text=ci["query_text"],
                patent_record=patent_lookup.get(pub, {}),
                raw_bm25_score=ci["raw_bm25_score"],
                max_query_bm25_score=ci["max_query_bm25_score"],
                best_passage_text=ci["best_passage_text"],
                query_target_cpcs=ci["target_cpc_prefixes"],
            )
            for fn in chosen_features:
                raw_feat_diffs.append(abs(float(tr_fdict[fn]) - float(it.features[fn])))
            tr_sc = float(json_probs[idx_by_pid[pid]])
            score_diffs.append(abs(tr_sc - float(it.ml_score)))
            train_pairs_scores.append((tr_sc, pub))
            inf_pairs_scores.append((float(it.ml_score), pub))
            pairs_audited += 1
        train_order = [p for _, p in sorted(train_pairs_scores, key=lambda x: rank_tie_break_key(x[0], x[1]))]
        inf_order = [p for _, p in sorted(inf_pairs_scores, key=lambda x: rank_tie_break_key(x[0], x[1]))]
        if train_order != inf_order:
            rank_mismatches += 1

    # Test BM25 fallback safety on nonexistent artifact dir
    fb_items, fb_cov, fb_meta = rerank_with_bm25_fallback(
        "capacitive soil moisture measurement", bm25_engine, artifact_dir=exp_dir / "nonexistent_dir", top_k_return=5
    )
    assert fb_meta["fallback_used"] is True and len(fb_items) == 5

    parity_path = tables_dir / "gate3_gate8_parity_and_artifact.json"
    parity_report = {
        "artifact_format": "SAFE_LINEAR_JSON_V1",
        "selected_cpc_variant": chosen_variant,
        "model_file_sha256": saved_meta["model_file_sha256"],
        "model_file_size_bytes": saved_meta["model_file_size_bytes"],
        "contains_executable_pickle": False,
        "sklearn_vs_pure_json_max_abs_diff": max_num_diff,
        "e2e_positive_bm25_pairs_audited": pairs_audited,
        "e2e_max_raw_feature_abs_diff": max(raw_feat_diffs) if raw_feat_diffs else 0.0,
        "e2e_max_score_abs_diff": max(score_diffs) if score_diffs else 0.0,
        "e2e_query_rank_order_mismatches": rank_mismatches,
        "bm25_fallback_verified": True,
        "bm25_fallback_returned_count": len(fb_items),
        "bm25_fallback_reason": fb_meta["fallback_reason"],
    }
    atomic_write_json(parity_path, parity_report)
    ckpt_mgr.save(
        "GATE-8", status="PASS", started_at_utc=g8_start,
        output_paths=[model_dir / "model_metadata.json", parity_path],
        output_base_dir=exp_dir,
        extra={"selected_cpc_variant": chosen_variant, "model_file_sha256": saved_meta["model_file_sha256"]},
    )
    print(f"[GATE-8 PASS] Safe JSON ({chosen_variant}) max_num_diff={max_num_diff:.2e}, parity_pairs={pairs_audited}, max_feat_diff={parity_report['e2e_max_raw_feature_abs_diff']}, rank_mismatches={rank_mismatches}", flush=True)

    # ------------------------------------------------------------------
    # GATE-9: Blind Human Verification Prep (37 unique priority + 28 balanced)
    # ------------------------------------------------------------------
    g9_start = datetime.now(timezone.utc).isoformat()
    ai_jsonl_path = ROOT_DIR / "data" / "staging" / "ai_annotation" / "PAT-0700-D04" / "PAT-0700-D04_dev_combined_143.jsonl"
    ai_rows = [json.loads(l) for l in ai_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    hrr_pids = {r["pair_id"] for r in ai_rows if r.get("review_status") == "HIGH_REVIEW_REQUIRED"}
    d01_hrp = json.loads((D01_DIR / "tables" / "human_review_priority_candidates.json").read_text(encoding="utf-8"))
    err_pids = {c["pair_id"] for c in d01_hrp["candidates"]}
    union_pids = sorted(hrr_pids | err_pids)

    rec_by_pid = {r["pair_id"]: r for r in dataset.records}
    # Strictly BLIND priority list (NO BM25 score, NO ML score, NO AI label!)
    priority_rows = []
    for pid in union_pids:
        r = rec_by_pid[pid]
        sources = []
        if pid in hrr_pids:
            sources.append("HIGH_REVIEW_REQUIRED")
        if pid in err_pids:
            sources.append("D01_ML_BM25_DISAGREEMENT")
        priority_rows.append({
            "pair_id": pid,
            "query_id": r["query_id"],
            "domain_id": r["domain_id"],
            "publication_number": r["publication_number"],
            "priority_source": "+".join(sources),
        })

    # Balanced calibration sample (28 pairs: 4 per domain, deterministic blind shuffle)
    rng = np.random.default_rng(RANDOM_SEED)
    by_dom_cls: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in dataset.records:
        by_dom_cls[r["domain_id"]][int(r["y_graded"])].append(r["pair_id"])
    calib_pids: list[str] = []
    for dom in sorted(by_dom_cls.keys()):
        picked: list[str] = []
        for cls in (2, 1, 0):
            pool = sorted(by_dom_cls[dom][cls])
            if pool and len(picked) < 4:
                rng.shuffle(pool)
                take = 1 if cls in (2, 1) else (4 - len(picked))
                picked.extend(pool[:take])
        rem = [r["pair_id"] for r in dataset.records if r["domain_id"] == dom and r["pair_id"] not in picked]
        rng.shuffle(rem)
        picked.extend(rem[:max(0, 4 - len(picked))])
        calib_pids.extend(picked[:4])
    calib_pids = sorted(set(calib_pids))
    rng.shuffle(calib_pids)
    calib_rows = [
        {
            "blind_order": idx + 1,
            "pair_id": pid,
            "query_id": rec_by_pid[pid]["query_id"],
            "domain_id": rec_by_pid[pid]["domain_id"],
            "publication_number": rec_by_pid[pid]["publication_number"],
        }
        for idx, pid in enumerate(calib_pids)
    ]

    hv_p37_csv = hv_dir / "priority_37_blind_queue_ids.csv"
    hv_cal_csv = hv_dir / "balanced_28_blind_calibration_ids.csv"
    hv_sum_json = hv_dir / "human_verification_prep_summary.json"
    atomic_write_csv(hv_p37_csv, priority_rows)
    atomic_write_csv(hv_cal_csv, calib_rows)
    atomic_write_json(hv_sum_json, {
        "human_labels_recorded": 0,
        "priority_hrr_count": len(hrr_pids),
        "priority_d01_disagreement_count": len(err_pids),
        "priority_overlap_count": len(hrr_pids & err_pids),
        "priority_unique_union_count": len(union_pids),
        "balanced_calibration_count": len(calib_rows),
        "blind_policy": "BM25 scores, ML scores, and AI labels are strictly omitted from blind CSVs.",
        "ui_execution_command": "streamlit run tools/labeling_app.py (select POOL_D, keep Blind Mode ON, single writer)",
    })
    ckpt_mgr.save("GATE-9", status="PASS", started_at_utc=g9_start, output_paths=[hv_p37_csv, hv_cal_csv, hv_sum_json], output_base_dir=exp_dir)
    print(f"[GATE-9 PASS] Priority union={len(union_pids)} blind pairs; balanced calibration={len(calib_rows)} blind pairs; human_labels=0.", flush=True)

    return {"r01_dir": str(exp_dir), "config_sha256": config_sha, "code_sha256": code_sha, "parity": parity_report}


if __name__ == "__main__":
    run_r01_pipeline()
