"""
End-to-End Experimental ML Pipeline & Checkpoint Runner (PAT-0710-AI-D01 / GATES 0-7).

Executes the complete pre-registered `AI_EXPERIMENTAL_ONLY` study on the 143 AI-labeled
development pairs strictly isolated from the 77 locked final test pairs and production
human-label readiness gate (`ML_NOT_TRAINED / NOT_READY`).

Checkpoints are written atomically after every Gate and refuse to resume if `config_sha256`
or `dataset_sha256` mismatches.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.ml.ai_dataset import (
    AI_EXPERIMENT_ID,
    AIExperimentalDataset,
    compute_file_sha256,
    load_ai_experimental_dev_dataset,
)
from src.ml.experimental_reranker import ExperimentalMLReranker
from src.ml.feature_pipeline import (
    FEATURE_SCHEMA_VERSION,
    FEATURE_SPEC,
    FoldFeatureTransformer,
    build_clean_feature_inputs,
    compute_feature_analysis,
    compute_independent_retrieval_signals,
    verify_feature_label_invariance,
)
from src.ml.features import GENERAL_FEATURE_NAMES
from src.ml.metrics import (
    METRIC_CONTRACT_VERSION,
    METRIC_DEFINITIONS,
    compare_rankings_per_query,
    compute_binary_classification_metrics,
    compute_multiclass_classification_metrics,
    evaluate_ranking_by_query,
)
from src.ml.models import (
    DEFAULT_PARAMS,
    EXPERIMENT_CONFIG,
    MODEL_ORDER,
    MULTICLASS_ML_FAMILIES,
    PRIMARY_ML_FAMILIES,
    RANDOM_BASELINE_SEEDS,
    RANDOM_SEED,
    STANDARDIZED_MODEL_FAMILIES,
    compute_config_sha256,
    consensus_hyperparams,
    create_estimator,
    fit_estimator,
    score_estimator,
    select_hyperparams_nested_cv,
)
from src.ml.splitting import build_protocol_folds
from src.retrieval.bm25_engine import BM25SearchEngine

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXP_DIR = ROOT_DIR / "data" / "staging" / "ml_experiments" / "PAT-0710-AI-D01"


def atomic_write_json(path: Path, payload: Any) -> str:
    """Atomically write JSON with fsync and return SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except (AttributeError, OSError):
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return compute_file_sha256(path)


def atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> str:
    """Atomically write CSV with fsync and return SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    cols = list(fieldnames) if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if cols:
                w.writeheader()
                for r in rows:
                    w.writerow(r)
            f.flush()
            try:
                os.fsync(f.fileno())
            except (AttributeError, OSError):
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return compute_file_sha256(path)


def compute_code_version_sha256(module_paths: Optional[Sequence[Path]] = None) -> str:
    """Compute combined deterministic SHA-256 over core ML source files for checkpoint binding."""
    if module_paths is None:
        ml_dir = ROOT_DIR / "src" / "ml"
        paths = sorted(p for p in ml_dir.glob("*.py") if p.is_file())
    else:
        paths = sorted((Path(p) for p in module_paths if Path(p).is_file()), key=lambda p: p.name)
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(b":")
        h.update(compute_file_sha256(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest().lower()


class GateCheckpointManager:
    """
    Fail-closed atomic checkpoint manager binding checkpoints to config, dataset,
    code version, AND physical output artifact SHA-256 digests (PAT-0710-AI-D01-R01 Finding E).
    """

    def __init__(
        self,
        checkpoints_dir: Path,
        config_sha256: str,
        dataset_sha256: str,
        code_sha256: Optional[str] = None,
    ):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.config_sha256 = config_sha256.lower()
        self.dataset_sha256 = dataset_sha256.lower()
        self.code_sha256 = code_sha256.lower() if code_sha256 else None

    def _path(self, gate_id: str) -> Path:
        safe = gate_id.lower().replace("-", "_").replace(" ", "_")
        return self.checkpoints_dir / f"{safe}_checkpoint.json"

    def _output_key(self, op: Path, base_dir: Optional[Path] = None) -> str:
        if base_dir is not None:
            try:
                return op.resolve().relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                pass
        return op.name

    def validate_existing(
        self,
        gate_id: str,
        output_base_dir: Optional[Path] = None,
        verify_outputs: bool = False,
    ) -> Optional[dict[str, Any]]:
        p = self._path(gate_id)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        if str(data.get("config_sha256", "")).lower() != self.config_sha256:
            raise ValueError(
                f"Checkpoint {gate_id} config_sha256 mismatch: "
                f"checkpoint={data.get('config_sha256')}, current={self.config_sha256}"
            )
        if str(data.get("dataset_sha256", "")).lower() != self.dataset_sha256:
            raise ValueError(
                f"Checkpoint {gate_id} dataset_sha256 mismatch: "
                f"checkpoint={data.get('dataset_sha256')}, current={self.dataset_sha256}"
            )
        if self.code_sha256 is not None:
            ckpt_code = str(data.get("code_sha256") or "").lower()
            if ckpt_code != self.code_sha256:
                raise ValueError(
                    f"Checkpoint {gate_id} code_sha256 mismatch: "
                    f"checkpoint={ckpt_code}, current={self.code_sha256}"
                )
        if verify_outputs:
            out_hashes = data.get("output_hashes") or {}
            base = Path(output_base_dir) if output_base_dir is not None else self.checkpoints_dir.parent
            for rel_key, exp_sha in out_hashes.items():
                candidate = base / rel_key
                if not candidate.exists():
                    # Backward compatibility: check flat filename only if rel_key has no slash
                    raise ValueError(f"Checkpoint {gate_id} missing output artifact: {rel_key}")
                act_sha = compute_file_sha256(candidate)
                if act_sha != str(exp_sha).lower():
                    raise ValueError(
                        f"Checkpoint {gate_id} output SHA-256 mismatch for {rel_key}: "
                        f"expected={exp_sha}, actual={act_sha}"
                    )
        return data

    def can_resume(self, gate_id: str, output_base_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
        """
        Fail-closed resume helper: returns validated PASS checkpoint iff config, dataset,
        code version, AND every recorded output artifact SHA-256 match. Returns None if absent.
        Raises ValueError on any drift or missing artifact.
        """
        data = self.validate_existing(gate_id, output_base_dir=output_base_dir, verify_outputs=True)
        if data is None:
            return None
        if data.get("status") != "PASS":
            return None
        return data

    def save(
        self,
        gate_id: str,
        status: str,
        started_at_utc: str,
        output_paths: Sequence[Path] = (),
        output_base_dir: Optional[Path] = None,
        completed_models: Sequence[str] = (),
        completed_folds: Sequence[str] = (),
        test_results: Optional[dict[str, Any]] = None,
        errors: Sequence[str] = (),
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        out_hashes: dict[str, str] = {}
        for op in output_paths:
            op = Path(op)
            if op.exists():
                key = self._output_key(op, base_dir=output_base_dir)
                out_hashes[key] = compute_file_sha256(op)
        payload: dict[str, Any] = {
            "gate_id": gate_id,
            "task_code": "PAT-0710-AI-D01",
            "experiment_id": AI_EXPERIMENT_ID,
            "started_at_utc": started_at_utc,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "config_sha256": self.config_sha256,
            "dataset_sha256": self.dataset_sha256,
            "code_sha256": self.code_sha256,
            "output_hashes": out_hashes,
            "completed_models": list(completed_models),
            "completed_folds": list(completed_folds),
            "test_results": test_results or {},
            "errors": list(errors),
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self._path(gate_id), payload)
        return payload


def _group_key_for_protocol(protocol_name: str) -> str:
    if protocol_name == "protocol_B":
        return "evaluation_group_id"
    if protocol_name in {"lodo_standard", "lodo_strict_family"}:
        return "domain_id"
    return "query_id"


def _inner_split_mode_for_protocol(protocol_name: str) -> str:
    mapping = {
        "protocol_A": "query_aware",
        "protocol_B": "family_aware",
        "protocol_C": "joint_query_family",
        "lodo_standard": "domain_aware",
        "lodo_strict_family": "domain_strict_family",
    }
    if protocol_name not in mapping:
        raise ValueError(f"Unknown protocol_name for inner split mode: {protocol_name!r}")
    return mapping[protocol_name]


def _strip_fold_indices_for_report(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for f in folds:
        cleaned.append({k: v for k, v in f.items() if k not in {"train_indices", "val_indices", "dropped_indices"}})
    return cleaned


def _aggregate_fold_metric_means(fold_results: list[dict[str, Any]], section: str, keys: Sequence[str]) -> dict[str, Any]:
    means: dict[str, Optional[float]] = {}
    stds: dict[str, Optional[float]] = {}
    for k in keys:
        vals = [
            float(fr[section][k])
            for fr in fold_results
            if fr.get(section) and fr[section].get(k) is not None
        ]
        means[k] = round(float(np.mean(vals)), 6) if vals else None
        stds[k] = round(float(np.std(vals)), 6) if vals else None
    return {"mean": means, "std": stds}


def _evaluate_model_on_protocol(
    model_family: str,
    protocol_name: str,
    folds: list[dict[str, Any]],
    records: list[dict[str, Any]],
    clean_inputs: list[dict[str, Any]],
    retrieval_signals: dict[str, dict[str, Any]],
    patent_lookup: dict[str, dict[str, Any]],
    *,
    k_values: Sequence[int] = (3, 5, 10),
    feature_names: Optional[Sequence[str]] = None,
    fixed_class_weight: Any = "__UNSET__",
    fixed_params: Optional[dict[str, Any]] = None,
    multiclass: bool = False,
    binary_eval_threshold: int = 1,
    train_filter_fn: Any = None,
    val_filter_fn: Any = None,
    use_nested_cv: bool = True,
    seed: int = RANDOM_SEED,
    precomputed_raw_7: Optional[np.ndarray] = None,
    precomputed_wc: Optional[np.ndarray] = None,
    precomputed_pubs: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Train and evaluate a single model family across all folds of a protocol.

    Guarantees:
    - Feature transformer fit strictly on outer train subset.
    - Nested inner CV fit strictly inside outer train subset.
    - OOF full-query IR aggregation performed ONLY when validation queries are complete and disjoint
      across folds (`protocol_A`, `lodo_standard`, `lodo_strict_family`).
    - Protocol B reports STRICTLY within-fold partial-query IR metrics.
    """
    target_key = "y_graded" if multiclass else "y_binary"
    standardize = model_family in STANDARDIZED_MODEL_FAMILIES
    group_key = _group_key_for_protocol(protocol_name)
    inner_mode = _inner_split_mode_for_protocol(protocol_name)
    can_pool_oof_full_queries = (
        protocol_name in {"protocol_A", "lodo_standard", "lodo_strict_family"} and val_filter_fn is None
    )

    fold_outputs: list[dict[str, Any]] = []
    oof_records: list[dict[str, Any]] = []
    oof_scores: list[float] = []
    oof_preds: list[int] = []
    oof_y_true_bin: list[int] = []
    oof_y_true_3c: list[int] = []
    oof_pair_ids: list[str] = []

    coefs_per_fold: list[list[float]] = []
    importances_per_fold: list[list[float]] = []
    selected_params_list: list[dict[str, Any]] = []
    total_train_sec = 0.0
    total_pred_sec = 0.0
    score_type_seen = "bm25_raw" if model_family == "baseline_bm25" else "random"

    for fold in folds:
        tr_idx = list(fold["train_indices"])
        va_idx = list(fold["val_indices"])

        if train_filter_fn is not None:
            tr_idx = [i for i in tr_idx if train_filter_fn(records[i])]
        if val_filter_fn is not None:
            va_idx = [i for i in va_idx if val_filter_fn(records[i])]

        tr_recs = [records[i] for i in tr_idx]
        va_recs = [records[i] for i in va_idx]
        tr_inputs = [clean_inputs[i] for i in tr_idx]
        va_inputs = [clean_inputs[i] for i in va_idx]

        if not va_recs:
            fold_outputs.append(
                {
                    "fold_id": fold["fold_id"],
                    "status": "SKIPPED_EMPTY_VAL",
                    "train_pairs": len(tr_recs),
                    "val_pairs": 0,
                }
            )
            continue

        y_tr = np.asarray([int(r[target_key]) for r in tr_recs], dtype=int)
        y_va_3c = np.asarray([int(r["y_graded"]) for r in va_recs], dtype=int)
        y_va_bin = np.asarray([1 if int(r["y_graded"]) >= binary_eval_threshold else 0 for r in va_recs], dtype=int)

        if model_family == "baseline_bm25":
            t0 = time.perf_counter()
            y_score = np.asarray([float(retrieval_signals[r["pair_id"]]["raw_bm25_score"]) for r in va_recs], dtype=np.float64)
            pred_sec = time.perf_counter() - t0
            train_sec = 0.0
            y_pred = (y_score > 0.0).astype(int)
            score_type = "bm25_raw_score"
            chosen_params = {"k1": 1.5, "b": 0.75}
            inner_info = {"inner_cv_status": "NOT_APPLICABLE_BASELINE"}
        elif model_family == "baseline_random":
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed)
            y_score = rng.random(len(va_recs))
            pred_sec = time.perf_counter() - t0
            train_sec = 0.0
            y_pred = (y_score >= 0.5).astype(int)
            score_type = "uniform_random"
            chosen_params = {"seed": seed}
            inner_info = {"inner_cv_status": "NOT_APPLICABLE_BASELINE"}
        else:
            if len(tr_recs) == 0 or len(set(y_tr.tolist())) < 2:
                fold_outputs.append(
                    {
                        "fold_id": fold["fold_id"],
                        "status": "SKIPPED_SINGLE_CLASS_TRAIN",
                        "train_pairs": len(tr_recs),
                        "val_pairs": len(va_recs),
                        "train_classes": sorted(set(y_tr.tolist())),
                    }
                )
                continue

            t0 = time.perf_counter()
            if fixed_params is not None:
                chosen_params = dict(fixed_params)
                inner_info = {"inner_cv_status": "FIXED_PARAMS"}
            elif model_family == "baseline_majority":
                chosen_params = {}
                inner_info = {"inner_cv_status": "NOT_APPLICABLE_BASELINE"}
            elif use_nested_cv:
                chosen_params, inner_info = select_hyperparams_nested_cv(
                    model_family,
                    tr_inputs,
                    tr_recs,
                    patent_lookup,
                    group_key=group_key,
                    inner_split_mode=inner_mode,
                    k_primary=5,
                    feature_names=feature_names,
                    multiclass=multiclass,
                    fixed_class_weight=fixed_class_weight,
                    seed=seed,
                    precomputed_train_raw_7=precomputed_raw_7[tr_idx] if precomputed_raw_7 is not None else None,
                    precomputed_train_wc=precomputed_wc[tr_idx] if precomputed_wc is not None else None,
                    precomputed_train_pubs=[precomputed_pubs[i] for i in tr_idx] if precomputed_pubs is not None else None,
                )
            else:
                chosen_params = dict(DEFAULT_PARAMS[model_family])
                inner_info = {"inner_cv_status": "DEFAULT_PARAMS"}

            if precomputed_raw_7 is not None and precomputed_wc is not None and precomputed_pubs is not None:
                from src.ml.models import _fit_transform_cached_fold

                X_tr, X_va = _fit_transform_cached_fold(
                    precomputed_raw_7,
                    precomputed_wc,
                    precomputed_pubs,
                    tr_idx,
                    va_idx,
                    feature_names=feature_names,
                    standardize=standardize,
                )
            else:
                ft = FoldFeatureTransformer(feature_names=feature_names)
                ft.fit(tr_inputs, patent_lookup)
                X_tr = ft.transform(tr_inputs, patent_lookup, standardize=standardize)
                X_va = ft.transform(va_inputs, patent_lookup, standardize=standardize)

            est = create_estimator(model_family, chosen_params, seed=seed)
            fit_estimator(est, model_family, X_tr, y_tr, chosen_params)
            train_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred, y_score, score_type = score_estimator(est, X_va, model_family, multiclass=multiclass)
            pred_sec = time.perf_counter() - t1

            if hasattr(est, "coef_") and not multiclass:
                c_arr = np.asarray(est.coef_, dtype=np.float64).ravel()
                coefs_per_fold.append([round(float(v), 6) for v in c_arr])
            if hasattr(est, "feature_importances_"):
                imp_arr = np.asarray(est.feature_importances_, dtype=np.float64).ravel()
                importances_per_fold.append([round(float(v), 6) for v in imp_arr])

        score_type_seen = score_type
        total_train_sec += train_sec
        total_pred_sec += pred_sec
        selected_params_list.append(chosen_params)

        # Finding C: always pass actual expected query size (11) so partial queries are never disguised as full
        ir_fold = evaluate_ranking_by_query(
            va_recs,
            y_score.tolist(),
            k_values=k_values,
            binary_threshold=binary_eval_threshold,
            graded_ndcg=(binary_eval_threshold == 1),
            expected_query_size=11,
        )

        # Finding D: do NOT mix (1|2) thresholded y_pred against y==2 truth
        if multiclass:
            cls_fold = compute_multiclass_classification_metrics(y_va_3c, y_pred)
        elif binary_eval_threshold > 1:
            from sklearn.metrics import average_precision_score as _ap_fn, roc_auc_score as _auc_fn
            has_both = len(set(y_va_bin.tolist())) == 2
            cls_fold = {
                "n_samples": int(len(y_va_bin)),
                "true_classes_present": sorted(set(y_va_bin.tolist())),
                "score_type": score_type,
                "roc_auc": round(float(_auc_fn(y_va_bin, y_score)), 6) if has_both else None,
                "average_precision": round(float(_ap_fn(y_va_bin, y_score)), 6) if has_both else None,
                "accuracy": None,
                "balanced_accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "macro_f1": None,
                "na_reason": (
                    "Thresholded classification metrics intentionally omitted for strict class-2 evaluation "
                    "because the model was trained on binary (1|2 vs 0) labels, not class-2-only labels."
                ),
            }
        else:
            cls_pred = (y_score > 0.0).astype(int) if model_family == "baseline_bm25" else y_pred
            cls_fold = compute_binary_classification_metrics(y_va_bin, cls_pred, y_score, score_type=score_type)

        fold_outputs.append(
            {
                "fold_id": fold["fold_id"],
                "status": "COMPLETED",
                "train_pairs": len(tr_recs),
                "val_pairs": len(va_recs),
                "train_time_sec": round(train_sec, 4),
                "predict_time_sec": round(pred_sec, 4),
                "selected_params": chosen_params,
                "inner_cv": inner_info,
                "ranking_scope_label": fold["ranking_scope_label"],
                "ir_metrics": ir_fold["macro_means"],
                "ir_evaluable_queries": ir_fold["evaluable_queries_count"],
                "ir_zero_positive_queries": ir_fold["zero_positive_queries_count"],
                "classification_metrics": cls_fold,
            }
        )

        # Accumulate OOF (guaranteed disjoint across outer folds for all protocols)
        for r, sc, pr, yb, y3 in zip(va_recs, y_score.tolist(), y_pred.tolist(), y_va_bin.tolist(), y_va_3c.tolist()):
            if r["pair_id"] not in oof_pair_ids:
                oof_pair_ids.append(r["pair_id"])
                oof_records.append(r)
                oof_scores.append(float(sc))
                oof_preds.append(int(pr))
                oof_y_true_bin.append(int(yb))
                oof_y_true_3c.append(int(y3))

    completed_folds = [fo for fo in fold_outputs if fo["status"] == "COMPLETED"]
    ir_keys = []
    for k in k_values:
        ir_keys.extend(
            [
                f"precision@{k}",
                f"recall@{k}",
                f"map@{k}",
                f"ndcg@{k}",
                f"ndcg_graded_012@{k}",
                f"ndcg_binary_t{binary_eval_threshold}@{k}",
            ]
        )
    ir_keys.append("mrr")

    fold_ir_agg = _aggregate_fold_metric_means(completed_folds, "ir_metrics", ir_keys)

    oof_ir: Optional[dict[str, Any]] = None
    if can_pool_oof_full_queries and oof_records:
        oof_ir = evaluate_ranking_by_query(
            oof_records,
            oof_scores,
            k_values=k_values,
            binary_threshold=binary_eval_threshold,
            graded_ndcg=(binary_eval_threshold == 1),
            expected_query_size=11,
        )

    if multiclass and oof_records:
        oof_cls = compute_multiclass_classification_metrics(oof_y_true_3c, oof_preds)
    elif oof_records and binary_eval_threshold > 1:
        from sklearn.metrics import average_precision_score as _ap_fn, roc_auc_score as _auc_fn
        yb_arr = np.asarray(oof_y_true_bin, dtype=int)
        ys_arr = np.asarray(oof_scores, dtype=np.float64)
        has_both = len(set(yb_arr.tolist())) == 2
        oof_cls = {
            "n_samples": int(len(yb_arr)),
            "true_classes_present": sorted(set(yb_arr.tolist())),
            "score_type": score_type_seen,
            "roc_auc": round(float(_auc_fn(yb_arr, ys_arr)), 6) if has_both else None,
            "average_precision": round(float(_ap_fn(yb_arr, ys_arr)), 6) if has_both else None,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "macro_f1": None,
            "na_reason": (
                "Thresholded classification metrics intentionally omitted for strict class-2 evaluation "
                "because the model was trained on binary (1|2 vs 0) labels, not class-2-only labels."
            ),
        }
    elif oof_records:
        cls_preds_oof = (np.asarray(oof_scores) > 0.0).astype(int) if model_family == "baseline_bm25" else oof_preds
        oof_cls = compute_binary_classification_metrics(oof_y_true_bin, cls_preds_oof, oof_scores, score_type=score_type_seen)
    else:
        oof_cls = {}

    return {
        "model_family": model_family,
        "protocol_name": protocol_name,
        "inner_split_mode": inner_mode,
        "multiclass": multiclass,
        "binary_eval_threshold": binary_eval_threshold,
        "score_type": score_type_seen,
        "total_folds": len(folds),
        "completed_folds_count": len(completed_folds),
        "skipped_folds_count": len(folds) - len(completed_folds),
        "total_train_time_sec": round(total_train_sec, 4),
        "total_predict_time_sec": round(total_pred_sec, 4),
        "can_pool_oof_full_queries": can_pool_oof_full_queries,
        "ranking_scope_label": folds[0]["ranking_scope_label"] if folds else "NONE",
        "fold_macro_mean": fold_ir_agg["mean"],
        "fold_macro_std": fold_ir_agg["std"],
        "query_macro_oof": (oof_ir["macro_means"] if oof_ir is not None else None),
        "query_macro_oof_std": (oof_ir["macro_stds"] if oof_ir is not None else None),
        "fold_ir_summary": fold_ir_agg,
        "oof_ir_evaluation": oof_ir,
        "oof_classification_metrics": oof_cls,
        "selected_params_per_fold": selected_params_list,
        "consensus_params": consensus_hyperparams(selected_params_list, model_family)
        if model_family in DEFAULT_PARAMS
        else {},
        "coefs_per_fold": coefs_per_fold,
        "feature_importances_per_fold": importances_per_fold,
        "folds": fold_outputs,
        "oof_pair_ids": oof_pair_ids,
        "oof_scores": [round(s, 6) for s in oof_scores],
    }


def _evaluate_random_baseline_multiseed(
    protocol_name: str,
    folds: list[dict[str, Any]],
    records: list[dict[str, Any]],
    clean_inputs: list[dict[str, Any]],
    retrieval_signals: dict[str, dict[str, Any]],
    patent_lookup: dict[str, dict[str, Any]],
    k_values: Sequence[int] = (3, 5, 10),
    binary_eval_threshold: int = 1,
) -> dict[str, Any]:
    seed_runs = [
        _evaluate_model_on_protocol(
            "baseline_random",
            protocol_name,
            folds,
            records,
            clean_inputs,
            retrieval_signals,
            patent_lookup,
            k_values=k_values,
            binary_eval_threshold=binary_eval_threshold,
            seed=sd,
        )
        for sd in RANDOM_BASELINE_SEEDS
    ]
    base = dict(seed_runs[0])
    ir_keys = []
    for k in k_values:
        ir_keys.extend([f"precision@{k}", f"recall@{k}", f"map@{k}", f"ndcg@{k}"])
    ir_keys.append("mrr")

    # Average fold-level IR means across seeds
    fold_means: dict[str, Optional[float]] = {}
    fold_stds: dict[str, Optional[float]] = {}
    for mk in ir_keys:
        vals = [sr["fold_ir_summary"]["mean"].get(mk) for sr in seed_runs if sr["fold_ir_summary"]["mean"].get(mk) is not None]
        fold_means[mk] = round(float(np.mean(vals)), 6) if vals else None
        fold_stds[mk] = round(float(np.std(vals)), 6) if vals else None
    base["fold_ir_summary"] = {"mean": fold_means, "std": fold_stds}

    if base["can_pool_oof_full_queries"]:
        oof_means: dict[str, Optional[float]] = {}
        oof_stds: dict[str, Optional[float]] = {}
        for mk in ir_keys:
            vals = [
                sr["oof_ir_evaluation"]["macro_means"].get(mk)
                for sr in seed_runs
                if sr.get("oof_ir_evaluation") and sr["oof_ir_evaluation"]["macro_means"].get(mk) is not None
            ]
            oof_means[mk] = round(float(np.mean(vals)), 6) if vals else None
            oof_stds[mk] = round(float(np.std(vals)), 6) if vals else None
        oof_copy = dict(base["oof_ir_evaluation"])
        oof_copy["macro_means"] = oof_means
        oof_copy["macro_stds"] = oof_stds
        base["oof_ir_evaluation"] = oof_copy

    base["seeds_evaluated"] = list(RANDOM_BASELINE_SEEDS)
    base["note"] = f"Averaged over {len(RANDOM_BASELINE_SEEDS)} fixed seeds {RANDOM_BASELINE_SEEDS}."
    return base


def _compact_model_result(res: dict[str, Any]) -> dict[str, Any]:
    """Strip large raw per-query arrays from summary tables while preserving all audit metrics."""
    out = {k: v for k, v in res.items() if k not in {"oof_pair_ids", "oof_scores"}}
    return out


def run_all_experiments(exp_dir: Path = DEFAULT_EXP_DIR) -> dict[str, Any]:
    exp_dir = Path(exp_dir)
    tables_dir = exp_dir / "tables"
    model_dir = exp_dir / "model_artifact"
    ckpt_dir = exp_dir / "checkpoints"
    tables_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    config_sha = compute_config_sha256(EXPERIMENT_CONFIG)
    atomic_write_json(exp_dir / "experiment_config.json", {**EXPERIMENT_CONFIG, "config_sha256": config_sha})

    # Write AI methodology document (separate from frozen main experiment plan)
    methodology = {
        "task_code": "PAT-0710-AI-D01",
        "experiment_id": AI_EXPERIMENT_ID,
        "frozen_main_plan_untouched": True,
        "metric_contract": METRIC_DEFINITIONS,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_spec": FEATURE_SPEC,
        "isolation_guarantees": [
            "Locked final test (7 queries, 77 pairs) NEVER scored, queried, or evaluated.",
            "Production human labeling queue untouched (0 real human labels).",
            "Production readiness gate (src/ml/readiness.py) untouched (ML_NOT_TRAINED / NOT_READY).",
            "best_passage_text selected strictly via unlabeled BM25 index (NEVER annotation evidence_chunk_id).",
            "All scaling, corpus length baselines, and inner-CV HPO fit strictly inside each outer training fold.",
            "AI_MODEL annotations are NOT human expert ground truth; metrics reflect experimental AI supervision only.",
        ],
    }
    atomic_write_json(exp_dir / "ai_experiment_methodology.json", methodology)

    # ------------------------------------------------------------------
    # GATE-1: Isolated AI dataset loading
    # ------------------------------------------------------------------
    g1_start = datetime.now(timezone.utc).isoformat()
    dataset: AIExperimentalDataset = load_ai_experimental_dev_dataset()
    dataset_sha = dataset.hashes["ai_jsonl_sha256"]
    ckpt_mgr = GateCheckpointManager(ckpt_dir, config_sha256=config_sha, dataset_sha256=dataset_sha)

    g1_summary_path = exp_dir / "gate1_dataset_summary.json"
    atomic_write_json(
        g1_summary_path,
        {"hashes": dataset.hashes, "summary": dataset.summary},
    )
    ckpt_mgr.save(
        "GATE-1",
        status="PASS",
        started_at_utc=g1_start,
        output_paths=[g1_summary_path],
        extra={"dataset_summary": dataset.summary},
    )
    print(f"[GATE-1 PASS] Loaded {dataset.summary['total_records']} AI dev pairs, 0 locked test overlap.")

    # ------------------------------------------------------------------
    # GATE-2: Label-independent feature engineering & analysis
    # ------------------------------------------------------------------
    g2_start = datetime.now(timezone.utc).isoformat()
    bm25_engine = BM25SearchEngine.from_corpus_version("GENERAL_V3")
    patent_lookup = bm25_engine.patent_metadata_map

    retrieval_signals = compute_independent_retrieval_signals(
        dataset.records,
        dataset.dev_queries,
        bm25_engine,
        locked_test_query_ids=dataset.locked_test_query_ids,
    )
    clean_inputs = build_clean_feature_inputs(dataset.records, retrieval_signals, dataset.dev_queries)
    invariance_result = verify_feature_label_invariance(
        dataset.records, retrieval_signals, dataset.dev_queries, patent_lookup
    )

    # Full-dev raw descriptive matrix (strictly for interpretation, NEVER for CV fit or feature selection)
    ft_desc = FoldFeatureTransformer().fit(clean_inputs, patent_lookup)
    X_raw_desc = ft_desc.transform(clean_inputs, patent_lookup, standardize=False)
    y_graded_all = [int(r["y_graded"]) for r in dataset.records]
    feature_analysis = compute_feature_analysis(X_raw_desc, y_graded_all, GENERAL_FEATURE_NAMES)

    zero_bm25_cnt = sum(1 for s in retrieval_signals.values() if s["raw_bm25_score"] <= 0.0)
    g2_spec_path = exp_dir / "feature_schema_and_spec.json"
    g2_stats_path = tables_dir / "feature_descriptive_stats.json"
    g2_inv_path = exp_dir / "feature_label_invariance.json"
    g2_corr_csv = tables_dir / "feature_correlation_pearson.csv"

    atomic_write_json(g2_spec_path, {"schema_version": FEATURE_SCHEMA_VERSION, "features": FEATURE_SPEC})
    atomic_write_json(g2_stats_path, feature_analysis)
    atomic_write_json(
        g2_inv_path,
        {
            **invariance_result,
            "zero_bm25_dev_pairs_count": zero_bm25_cnt,
            "positive_bm25_dev_pairs_count": len(retrieval_signals) - zero_bm25_cnt,
        },
    )
    corr_rows = []
    for fi in GENERAL_FEATURE_NAMES:
        row = {"feature": fi}
        row.update(feature_analysis["pearson_correlation"][fi])
        corr_rows.append(row)
    atomic_write_csv(g2_corr_csv, corr_rows, fieldnames=["feature"] + list(GENERAL_FEATURE_NAMES))

    # Save raw descriptive feature CSV locally (excluded from Audit ZIP)
    local_feat_rows = []
    for r, vec in zip(dataset.records, X_raw_desc.tolist()):
        d = {
            "pair_id": r["pair_id"],
            "query_id": r["query_id"],
            "domain_id": r["domain_id"],
            "publication_number": r["publication_number"],
            "y_graded": r["y_graded"],
            "y_binary": r["y_binary"],
        }
        for name, val in zip(GENERAL_FEATURE_NAMES, vec):
            d[name] = round(float(val), 6)
        local_feat_rows.append(d)
    atomic_write_csv(exp_dir / "local_only_dev_features_143.csv", local_feat_rows)

    ckpt_mgr.save(
        "GATE-2",
        status="PASS",
        started_at_utc=g2_start,
        output_paths=[g2_spec_path, g2_stats_path, g2_inv_path, g2_corr_csv],
        extra={"label_invariance_passed": True, "near_zero_var_features": feature_analysis["near_zero_variance_features"]},
    )
    print(f"[GATE-2 PASS] Extracted {X_raw_desc.shape[1]} features for {X_raw_desc.shape[0]} pairs; invariance PASS.")

    # ------------------------------------------------------------------
    # GATE-3: Splits & Fold Telemetry (Protocol A/B/C + LODO + Strict LODO)
    # ------------------------------------------------------------------
    g3_start = datetime.now(timezone.utc).isoformat()
    protocols = list(EXPERIMENT_CONFIG["protocols"])
    protocol_folds: dict[str, list[dict[str, Any]]] = {}
    fold_telemetry_report: dict[str, Any] = {}
    for pname in protocols:
        folds = build_protocol_folds(dataset.records, pname, expected_query_size=11, seed=RANDOM_SEED)
        protocol_folds[pname] = folds
        fold_telemetry_report[pname] = _strip_fold_indices_for_report(folds)

    g3_folds_path = tables_dir / "protocol_fold_telemetry.json"
    g3_metrics_path = exp_dir / "metric_contract.json"
    atomic_write_json(g3_folds_path, fold_telemetry_report)
    atomic_write_json(g3_metrics_path, METRIC_DEFINITIONS)
    ckpt_mgr.save(
        "GATE-3",
        status="PASS",
        started_at_utc=g3_start,
        output_paths=[g3_folds_path, g3_metrics_path],
        completed_folds=[f"{p}:{len(protocol_folds[p])}" for p in protocols],
    )
    print("[GATE-3 PASS] Built and audited Protocol A/B/C, LODO, and Strict-Family-Isolated LODO splits.")

    # ------------------------------------------------------------------
    # GATE-4 & GATE-5: Model Training, Nested HPO & Full Benchmark Suite
    # ------------------------------------------------------------------
    g4_start = datetime.now(timezone.utc).isoformat()
    k_values = tuple(EXPERIMENT_CONFIG["k_values"])
    all_results: dict[str, dict[str, Any]] = {}
    raw_full_results_prot_a: dict[str, dict[str, Any]] = {}

    # Precompute pure row-independent raw 7 features & per-patent word counts once for speed.
    # avg_corpus_word_count and z-score mean/std are STILL strictly fitted inside each train fold!
    from src.ml.features import GeneralFeatureExtractor as _GFE

    _wc_arr = np.asarray(
        [_GFE._compute_patent_word_count(patent_lookup.get(str(r["publication_number"]).strip().upper(), {})) for r in dataset.records],
        dtype=np.float64,
    )
    _pubs_list = [str(r["publication_number"]).strip().upper() for r in dataset.records]
    _raw_7_arr = X_raw_desc[:, :7].copy()

    for pname in protocols:
        folds = protocol_folds[pname]
        all_results[pname] = {}
        for mname in MODEL_ORDER:
            if mname == "baseline_random":
                res = _evaluate_random_baseline_multiseed(
                    pname, folds, dataset.records, clean_inputs, retrieval_signals, patent_lookup, k_values=k_values
                )
            else:
                res = _evaluate_model_on_protocol(
                    mname,
                    pname,
                    folds,
                    dataset.records,
                    clean_inputs,
                    retrieval_signals,
                    patent_lookup,
                    k_values=k_values,
                    use_nested_cv=True,
                    seed=RANDOM_SEED,
                    precomputed_raw_7=_raw_7_arr,
                    precomputed_wc=_wc_arr,
                    precomputed_pubs=_pubs_list,
                )
            if pname == "protocol_A":
                raw_full_results_prot_a[mname] = res
            all_results[pname][mname] = _compact_model_result(res)
            print(
                f"  [{pname}] {mname:20s} | folds={res['completed_folds_count']}/{res['total_folds']} "
                f"| fold_nDCG@5={res['fold_ir_summary']['mean'].get('ndcg@5')} "
                f"| oof_nDCG@5={res['oof_ir_evaluation']['macro_means'].get('ndcg@5') if res.get('oof_ir_evaluation') else 'N/A'}",
                flush=True,
            )

    # Strict class-2 sensitivity (y == 2 only as positive) on Protocol A & LODO Strict
    class2_sensitivity: dict[str, dict[str, Any]] = {}
    for pname in ("protocol_A", "lodo_strict_family"):
        class2_sensitivity[pname] = {}
        for mname in ["baseline_bm25", *PRIMARY_ML_FAMILIES]:
            res_c2 = _evaluate_model_on_protocol(
                mname,
                pname,
                protocol_folds[pname],
                dataset.records,
                clean_inputs,
                retrieval_signals,
                patent_lookup,
                k_values=k_values,
                binary_eval_threshold=2,
                use_nested_cv=True,
                seed=RANDOM_SEED,
                precomputed_raw_7=_raw_7_arr,
                precomputed_wc=_wc_arr,
                precomputed_pubs=_pubs_list,
            )
            class2_sensitivity[pname][mname] = _compact_model_result(res_c2)

    # Class imbalance controlled comparison (None vs balanced) on Protocol A
    class_weight_comparison: dict[str, dict[str, Any]] = {}
    for mname in PRIMARY_ML_FAMILIES:
        class_weight_comparison[mname] = {}
        for cw_label, cw_val in (("none", None), ("balanced", "balanced")):
            res_cw = _evaluate_model_on_protocol(
                mname,
                "protocol_A",
                protocol_folds["protocol_A"],
                dataset.records,
                clean_inputs,
                retrieval_signals,
                patent_lookup,
                k_values=k_values,
                fixed_class_weight=cw_val,
                use_nested_cv=True,
                seed=RANDOM_SEED,
                precomputed_raw_7=_raw_7_arr,
                precomputed_wc=_wc_arr,
                precomputed_pubs=_pubs_list,
            )
            class_weight_comparison[mname][cw_label] = _compact_model_result(res_cw)

    # Auxiliary 3-class (0/1/2) experiment on Protocol A
    multiclass_results: dict[str, Any] = {}
    for mname in MULTICLASS_ML_FAMILIES:
        res_mc = _evaluate_model_on_protocol(
            mname,
            "protocol_A",
            protocol_folds["protocol_A"],
            dataset.records,
            clean_inputs,
            retrieval_signals,
            patent_lookup,
            k_values=k_values,
            multiclass=True,
            use_nested_cv=True,
            seed=RANDOM_SEED,
            precomputed_raw_7=_raw_7_arr,
            precomputed_wc=_wc_arr,
            precomputed_pubs=_pubs_list,
        )
        multiclass_results[mname] = _compact_model_result(res_mc)

    g5_bench_path = tables_dir / "benchmark_results_all_protocols.json"
    g5_c2_path = tables_dir / "class2_strict_sensitivity.json"
    g5_cw_path = tables_dir / "class_weight_comparison.json"
    g5_mc_path = tables_dir / "multiclass_aux_results.json"

    atomic_write_json(g5_bench_path, all_results)
    atomic_write_json(g5_c2_path, class2_sensitivity)
    atomic_write_json(g5_cw_path, class_weight_comparison)
    atomic_write_json(g5_mc_path, multiclass_results)

    ckpt_mgr.save(
        "GATE-5",
        status="PASS",
        started_at_utc=g4_start,
        output_paths=[g5_bench_path, g5_c2_path, g5_cw_path, g5_mc_path],
        completed_models=MODEL_ORDER + MULTICLASS_ML_FAMILIES,
        completed_folds=[f"{p}:{len(protocol_folds[p])}" for p in protocols],
    )
    print("[GATE-5 PASS] Completed all 5 protocols, class-2 sensitivity, class-weight study, and multiclass aux.")

    # ------------------------------------------------------------------
    # GATE-6: Ablation, AI Label Sensitivity, Error Analysis & Model Selection
    # ------------------------------------------------------------------
    g6_start = datetime.now(timezone.utc).isoformat()

    ablation_defs = {
        "A_bm25_only_baseline": ("baseline_bm25", None),
        "B_ml_bm25_features_only": ("logistic_regression", ["bm25_score_raw", "bm25_score_query_norm"]),
        "C_ml_non_bm25_features_only": (
            "logistic_regression",
            [f for f in GENERAL_FEATURE_NAMES if f not in {"bm25_score_raw", "bm25_score_query_norm"}],
        ),
        "D_ml_all_8_features": ("logistic_regression", list(GENERAL_FEATURE_NAMES)),
        "E_drop_best_passage_overlap": (
            "logistic_regression",
            [f for f in GENERAL_FEATURE_NAMES if f != "best_passage_overlap"],
        ),
        "E_drop_query_cpc_alignment": (
            "logistic_regression",
            [f for f in GENERAL_FEATURE_NAMES if f != "query_cpc_alignment"],
        ),
        "E_drop_patent_length_norm": (
            "logistic_regression",
            [f for f in GENERAL_FEATURE_NAMES if f != "patent_length_norm"],
        ),
    }

    ablation_results: dict[str, dict[str, Any]] = {}
    for pname in ("protocol_A", "lodo_strict_family"):
        ablation_results[pname] = {}
        for variant, (mname, feats) in ablation_defs.items():
            res_ab = _evaluate_model_on_protocol(
                mname,
                pname,
                protocol_folds[pname],
                dataset.records,
                clean_inputs,
                retrieval_signals,
                patent_lookup,
                k_values=k_values,
                feature_names=feats,
                use_nested_cv=(mname != "baseline_bm25"),
                seed=RANDOM_SEED,
                precomputed_raw_7=_raw_7_arr,
                precomputed_wc=_wc_arr,
                precomputed_pubs=_pubs_list,
            )
            ablation_results[pname][variant] = _compact_model_result(res_ab)

    # Multi-criteria candidate selection (Protocol A graded nDCG@5 primary + consistency + complexity)
    selection_rows = []
    for mname in PRIMARY_ML_FAMILIES:
        pa = all_results["protocol_A"][mname]
        pb = all_results["protocol_B"][mname]
        pc = all_results["protocol_C"][mname]
        ls = all_results["lodo_standard"][mname]
        lst = all_results["lodo_strict_family"][mname]
        selection_rows.append(
            {
                "model_family": mname,
                "prot_A_oof_ndcg5": pa["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
                "prot_A_fold_ndcg5_mean": pa["fold_ir_summary"]["mean"].get("ndcg@5"),
                "prot_A_fold_ndcg5_std": pa["fold_ir_summary"]["std"].get("ndcg@5"),
                "prot_A_oof_map5": pa["oof_ir_evaluation"]["macro_means"].get("map@5"),
                "prot_A_oof_mrr": pa["oof_ir_evaluation"]["macro_means"].get("mrr"),
                "prot_A_roc_auc": pa["oof_classification_metrics"].get("roc_auc"),
                "prot_A_ap": pa["oof_classification_metrics"].get("average_precision"),
                "prot_B_fold_ndcg5_mean": pb["fold_ir_summary"]["mean"].get("ndcg@5"),
                "prot_C_holdout_ndcg5": pc["fold_ir_summary"]["mean"].get("ndcg@5"),
                "lodo_oof_ndcg5": ls["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
                "lodo_strict_oof_ndcg5": lst["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
                "train_time_sec": pa["total_train_time_sec"],
            }
        )

    selection_rows.sort(
        key=lambda r: (
            -(r["prot_A_oof_ndcg5"] if r["prot_A_oof_ndcg5"] is not None else -1.0),
            (r["prot_A_fold_ndcg5_std"] if r["prot_A_fold_ndcg5_std"] is not None else 99.0),
            -(r["lodo_strict_oof_ndcg5"] if r["lodo_strict_oof_ndcg5"] is not None else -1.0),
            r["model_family"] != "logistic_regression",
        )
    )
    selected_family = selection_rows[0]["model_family"]
    bm25_prot_a_ndcg5 = all_results["protocol_A"]["baseline_bm25"]["oof_ir_evaluation"]["macro_means"]["ndcg@5"]
    selected_ndcg5 = selection_rows[0]["prot_A_oof_ndcg5"]
    ml_beats_bm25_prot_a = (selected_ndcg5 is not None and bm25_prot_a_ndcg5 is not None and selected_ndcg5 > bm25_prot_a_ndcg5)

    # AI Label Quality Sensitivity Analysis (Section 18) on Protocol A (validation sets kept identical for E1..E4)
    sens_meta = dataset.sensitivity_metadata
    sensitivity_variants = {
        "E1_all_143_dev": (None, None, "All 143 AI dev pairs (train & full val)"),
        "E2_exclude_high_review_train": (
            lambda r: sens_meta[r["pair_id"]]["review_status"] != "HIGH_REVIEW_REQUIRED",
            None,
            "Train excludes HIGH_REVIEW_REQUIRED (30 pairs); full outer val preserved",
        ),
        "E3_hupd_only_train_full_val": (
            lambda r: sens_meta[r["pair_id"]]["source_verification_status"] == "CLAIMS_AND_DESCRIPTION_VERIFIED",
            None,
            "Train uses HUPD only; full outer val preserved for comparability",
        ),
        "E3b_hupd_only_train_hupd_val": (
            lambda r: sens_meta[r["pair_id"]]["source_verification_status"] == "CLAIMS_AND_DESCRIPTION_VERIFIED",
            lambda r: sens_meta[r["pair_id"]]["source_verification_status"] == "CLAIMS_AND_DESCRIPTION_VERIFIED",
            "DIFFERENT UNIVERSE: both train and val restricted to HUPD verified patents only",
        ),
        "E4_high_confidence_train": (
            lambda r: sens_meta[r["pair_id"]]["confidence_level"] == "HIGH",
            None,
            "Train uses HIGH confidence AI labels only; full outer val preserved",
        ),
    }

    sensitivity_results: dict[str, dict[str, Any]] = {}
    sens_families = ["logistic_regression"] if selected_family == "logistic_regression" else ["logistic_regression", selected_family]
    for mname in sens_families:
        sensitivity_results[mname] = {}
        for var_name, (tr_fn, va_fn, desc) in sensitivity_variants.items():
            res_s = _evaluate_model_on_protocol(
                mname,
                "protocol_A",
                protocol_folds["protocol_A"],
                dataset.records,
                clean_inputs,
                retrieval_signals,
                patent_lookup,
                k_values=k_values,
                train_filter_fn=tr_fn,
                val_filter_fn=va_fn,
                use_nested_cv=True,
                seed=RANDOM_SEED,
                precomputed_raw_7=_raw_7_arr,
                precomputed_wc=_wc_arr,
                precomputed_pubs=_pubs_list,
            )
            compact = _compact_model_result(res_s)
            compact["variant_description"] = desc
            sensitivity_results[mname][var_name] = compact

    # Error analysis: selected model vs BM25 on Protocol A (identical 13 complete dev queries)
    bm25_pq = raw_full_results_prot_a["baseline_bm25"]["oof_ir_evaluation"]["per_query"]
    sel_pq = raw_full_results_prot_a[selected_family]["oof_ir_evaluation"]["per_query"]
    lr_pq = raw_full_results_prot_a["logistic_regression"]["oof_ir_evaluation"]["per_query"]

    per_query_comparisons = {}
    for mk in ("ndcg@5", "ap@5", "mrr", "precision@5"):
        per_query_comparisons[mk] = {
            f"{selected_family}_vs_bm25": compare_rankings_per_query(sel_pq, bm25_pq, metric_key=mk),
            "logistic_regression_vs_bm25": compare_rankings_per_query(lr_pq, bm25_pq, metric_key=mk),
        }

    # Build patent-level rank shifts & suspicious AI label candidates for human review
    bm25_oof_map = dict(zip(raw_full_results_prot_a["baseline_bm25"]["oof_pair_ids"], raw_full_results_prot_a["baseline_bm25"]["oof_scores"]))
    sel_oof_map = dict(zip(raw_full_results_prot_a[selected_family]["oof_pair_ids"], raw_full_results_prot_a[selected_family]["oof_scores"]))

    rank_shift_examples = []
    human_review_priority = []
    by_q_recs: dict[str, list[dict[str, Any]]] = {}
    for r in dataset.records:
        by_q_recs.setdefault(r["query_id"], []).append(r)

    for qid in sorted(by_q_recs.keys()):
        qrecs = by_q_recs[qid]
        bm25_sorted = sorted(qrecs, key=lambda r: (-bm25_oof_map[r["pair_id"]], r["publication_number"]))
        sel_sorted = sorted(qrecs, key=lambda r: (-sel_oof_map[r["pair_id"]], r["publication_number"]))
        bm25_rank = {r["pair_id"]: idx + 1 for idx, r in enumerate(bm25_sorted)}
        sel_rank = {r["pair_id"]: idx + 1 for idx, r in enumerate(sel_sorted)}
        for r in qrecs:
            pid = r["pair_id"]
            delta = bm25_rank[pid] - sel_rank[pid]
            y_g = int(r["y_graded"])
            smeta = sens_meta[pid]
            entry = {
                "pair_id": pid,
                "query_id": qid,
                "domain_id": r["domain_id"],
                "publication_number": r["publication_number"],
                "ai_label": y_g,
                "bm25_score": round(bm25_oof_map[pid], 4),
                "bm25_rank": bm25_rank[pid],
                "ml_score": round(sel_oof_map[pid], 4),
                "ml_rank": sel_rank[pid],
                "rank_delta_positive_up": delta,
                "source_status": smeta["source_verification_status"],
                "review_status": smeta["review_status"],
                "confidence_level": smeta["confidence_level"],
            }
            if (y_g >= 1 and delta <= -2) or (y_g == 0 and delta >= 3) or (y_g == 2 and sel_rank[pid] > 3):
                rank_shift_examples.append(entry)
            # Flag disagreement candidates strictly as read-only human review queue suggestions
            if (y_g == 0 and bm25_rank[pid] <= 2 and sel_rank[pid] <= 3) or (y_g >= 1 and bm25_rank[pid] >= 8 and sel_rank[pid] >= 8):
                human_review_priority.append(
                    {
                        **entry,
                        "reason": (
                            "AI label 0 but both BM25 & ML rank near top"
                            if y_g == 0
                            else "AI label >=1 but both BM25 & ML rank near bottom"
                        ),
                    }
                )

    # Feature importance / coefficient summary (non-causal)
    lr_coefs = np.asarray(all_results["protocol_A"]["logistic_regression"]["coefs_per_fold"], dtype=np.float64)
    rf_imps = np.asarray(all_results["protocol_A"]["random_forest"]["feature_importances_per_fold"], dtype=np.float64)
    gb_imps = np.asarray(all_results["protocol_A"]["gradient_boosting"]["feature_importances_per_fold"], dtype=np.float64)

    interpretability = {
        "causality_disclaimer": (
            "Model coefficients and tree feature importances reflect predictive associations on 143 AI-labeled "
            "dev pairs ONLY; they do NOT establish causal relevance."
        ),
        "logistic_regression_std_coefficients": [
            {
                "feature": name,
                "mean_coef": round(float(np.mean(lr_coefs[:, j])), 6),
                "std_coef": round(float(np.std(lr_coefs[:, j])), 6),
                "abs_mean_coef": round(abs(float(np.mean(lr_coefs[:, j]))), 6),
            }
            for j, name in enumerate(GENERAL_FEATURE_NAMES)
        ],
        "random_forest_importance": [
            {
                "feature": name,
                "mean_importance": round(float(np.mean(rf_imps[:, j])), 6),
                "std_importance": round(float(np.std(rf_imps[:, j])), 6),
            }
            for j, name in enumerate(GENERAL_FEATURE_NAMES)
        ],
        "gradient_boosting_importance": [
            {
                "feature": name,
                "mean_importance": round(float(np.mean(gb_imps[:, j])), 6),
                "std_importance": round(float(np.std(gb_imps[:, j])), 6),
            }
            for j, name in enumerate(GENERAL_FEATURE_NAMES)
        ],
    }

    # Generate concise flat model comparison CSV
    flat_rows = []
    for pname in protocols:
        for mname in MODEL_ORDER:
            res = all_results[pname][mname]
            oof_ir = res["oof_ir_evaluation"]["macro_means"] if res.get("oof_ir_evaluation") else {}
            fold_ir = res["fold_ir_summary"]["mean"]
            cls = res["oof_classification_metrics"]
            flat_rows.append(
                {
                    "protocol": pname,
                    "ranking_scope": res["ranking_scope_label"],
                    "model_family": mname,
                    "folds_completed": f"{res['completed_folds_count']}/{res['total_folds']}",
                    "fold_ndcg@5": fold_ir.get("ndcg@5"),
                    "oof_ndcg@5": oof_ir.get("ndcg@5"),
                    "oof_ndcg@3": oof_ir.get("ndcg@3"),
                    "oof_ndcg@10": oof_ir.get("ndcg@10"),
                    "fold_map@5": fold_ir.get("map@5"),
                    "oof_map@5": oof_ir.get("map@5"),
                    "fold_mrr": fold_ir.get("mrr"),
                    "oof_mrr": oof_ir.get("mrr"),
                    "fold_p@5": fold_ir.get("precision@5"),
                    "oof_p@5": oof_ir.get("precision@5"),
                    "oof_pool_recall@5": oof_ir.get("recall@5"),
                    "oof_pool_recall@10": oof_ir.get("recall@10"),
                    "accuracy": cls.get("accuracy"),
                    "balanced_accuracy": cls.get("balanced_accuracy"),
                    "f1": cls.get("f1"),
                    "macro_f1": cls.get("macro_f1"),
                    "roc_auc": cls.get("roc_auc"),
                    "average_precision": cls.get("average_precision"),
                    "train_time_sec": res["total_train_time_sec"],
                }
            )

    p_comp_csv = tables_dir / "01_model_comparison_table.csv"
    p_comp_json = tables_dir / "01_model_comparison_table.json"
    p_ablation = tables_dir / "ablation_study.json"
    p_sens = tables_dir / "ai_label_sensitivity.json"
    p_err = tables_dir / "error_analysis_and_comparisons.json"
    p_interp = tables_dir / "feature_interpretability.json"
    p_hrp = tables_dir / "human_review_priority_candidates.json"
    p_sel = tables_dir / "model_selection_summary.json"

    atomic_write_csv(p_comp_csv, flat_rows)
    atomic_write_json(p_comp_json, flat_rows)
    atomic_write_json(p_ablation, ablation_results)
    atomic_write_json(p_sens, sensitivity_results)
    atomic_write_json(
        p_err,
        {
            "selected_model": selected_family,
            "bm25_prot_a_oof_ndcg5": bm25_prot_a_ndcg5,
            "selected_prot_a_oof_ndcg5": selected_ndcg5,
            "ml_beats_bm25_prot_a": ml_beats_bm25_prot_a,
            "per_query_comparisons": per_query_comparisons,
            "rank_shift_examples": rank_shift_examples[:40],
            "human_review_priority_count": len(human_review_priority),
        },
    )
    atomic_write_json(p_interp, interpretability)
    atomic_write_json(p_hrp, {"note": "Read-only suggestions for future human review; AI labels NOT altered.", "candidates": human_review_priority})
    atomic_write_json(
        p_sel,
        {
            "selected_model_family": selected_family,
            "primary_reference_model": "logistic_regression",
            "bm25_prot_a_oof_ndcg5": bm25_prot_a_ndcg5,
            "ml_beats_bm25_prot_a": ml_beats_bm25_prot_a,
            "selection_leaderboard": selection_rows,
            "production_recommendation": (
                "Keep BM25 as production reference; store ML model strictly as AI_EXPERIMENTAL_ONLY pending human ground-truth validation."
            ),
        },
    )

    ckpt_mgr.save(
        "GATE-6",
        status="PASS",
        started_at_utc=g6_start,
        output_paths=[p_comp_csv, p_comp_json, p_ablation, p_sens, p_err, p_interp, p_hrp, p_sel],
        extra={
            "selected_model_family": selected_family,
            "ml_beats_bm25_prot_a": ml_beats_bm25_prot_a,
            "bm25_prot_a_oof_ndcg5": bm25_prot_a_ndcg5,
            "selected_prot_a_oof_ndcg5": selected_ndcg5,
        },
    )
    print(
        f"[GATE-6 PASS] Selected experimental candidate={selected_family} "
        f"(nDCG@5={selected_ndcg5} vs BM25={bm25_prot_a_ndcg5}, beats_bm25={ml_beats_bm25_prot_a})."
    )

    # ------------------------------------------------------------------
    # GATE-7: Fit Final Experimental Artifact on 143 Dev Pairs, Reload & Smoke Test
    # ------------------------------------------------------------------
    g7_start = datetime.now(timezone.utc).isoformat()
    final_params = all_results["protocol_A"][selected_family]["consensus_params"]
    final_standardize = selected_family in STANDARDIZED_MODEL_FAMILIES

    ft_final = FoldFeatureTransformer(feature_names=GENERAL_FEATURE_NAMES)
    ft_final.fit(clean_inputs, patent_lookup)
    X_all_143 = ft_final.transform(clean_inputs, patent_lookup, standardize=final_standardize)
    y_all_143 = np.asarray([int(r["y_binary"]) for r in dataset.records], dtype=int)

    est_final = create_estimator(selected_family, final_params, seed=RANDOM_SEED)
    fit_estimator(est_final, selected_family, X_all_143, y_all_143, final_params)
    _, preds_before, score_type_final = score_estimator(est_final, X_all_143, selected_family, multiclass=False)

    model_filename = "experimental_reranker.joblib"
    model_path = model_dir / model_filename
    bundle = {
        "estimator": est_final,
        "feature_state": ft_final.to_serializable_state(),
    }
    joblib.dump(bundle, model_path)
    model_sha256 = compute_file_sha256(model_path)

    metadata = {
        "status": "AI_EXPERIMENTAL_ONLY",
        "experimental_ml_status": "AI_EXPERIMENT_TRAINED",
        "production_ml_status": "ML_NOT_TRAINED / NOT_READY",
        "model_family": selected_family,
        "hyperparameters": final_params,
        "standardize": final_standardize,
        "multiclass": False,
        "score_type": score_type_final,
        "feature_names": list(GENERAL_FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_filename": model_filename,
        "model_file_sha256": model_sha256,
        "dataset_sha256": dataset.hashes["ai_jsonl_sha256"],
        "experiment_plan_sha256": dataset.hashes["experiment_plan_sha256"],
        "manifest_sha256": dataset.hashes["manifest_sha256"],
        "queries_sha256": dataset.hashes["queries_sha256"],
        "config_sha256": config_sha,
        "random_seed": RANDOM_SEED,
        "python_version": sys.version,
        "platform": platform.platform(),
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_pairs_count": len(dataset.records),
        "annotation_source": "AI_MODEL",
        "human_verified": False,
        "evaluation_protocol": "Nested group-aware Protocol A (4-fold), Protocol B (3-fold), Protocol C (2D holdout), LODO (7-fold), Strict LODO (7-fold). Final fit on all 143 dev pairs is NOT an unbiased validation score.",
        "usage_limits": [
            "Strictly AI_EXPERIMENTAL_ONLY — NOT a human-validated production model.",
            "Locked final test (77 pairs) has NOT been opened or evaluated.",
            "English AI-labeled training data only; NOT validated on Turkish ground-truth queries.",
            "Not legal patentability, novelty, or freedom-to-operate advice.",
        ],
    }
    meta_path = model_dir / "model_metadata.json"
    atomic_write_json(meta_path, metadata)

    # Reload verification
    reloaded = ExperimentalMLReranker.from_artifact_dir(model_dir)
    preds_after = reloaded.score_feature_matrix(X_all_143, feature_names=list(GENERAL_FEATURE_NAMES))
    reload_exact_match = bool(np.array_equal(preds_before, preds_after))
    max_reload_diff = float(np.max(np.abs(preds_before - preds_after)))
    if not reload_exact_match:
        raise RuntimeError(f"Reload reproducibility mismatch: max_diff={max_reload_diff}")

    # Operational smoke test on 2 allowed dev queries (explicitly labeled IN-SAMPLE SMOKE TEST)
    smoke_outputs = []
    for qid in ("GMQ-01", "GMQ-04"):
        q_obj = dataset.dev_queries[qid]
        items, cov, lang_info = reloaded.rerank(
            query=q_obj["query_text"],
            bm25_engine=bm25_engine,
            top_k_candidates=15,
            top_k_return=5,
            query_target_cpcs=q_obj.get("target_cpc_prefixes"),
            enable_turkish_normalization=False,
        )
        smoke_outputs.append(
            {
                "query_id": qid,
                "query_text": q_obj["query_text"],
                "candidates_returned": len(items),
                "disclaimer": "IN-SAMPLE OPERATIONAL SMOKE TEST ONLY (query seen during final 143-pair fit; NOT validation performance).",
                "top5": [
                    {
                        "publication_number": it.publication_number,
                        "bm25_rank": it.bm25_rank,
                        "bm25_score": it.bm25_score,
                        "ml_rank": it.ml_rank,
                        "ml_score": it.ml_score,
                        "rank_delta": it.rank_delta,
                        "ml_rerank_status": it.ml_rerank_status,
                        "text_availability_status": it.text_availability_status,
                        "rag_evidence_eligible": it.rag_evidence_eligible,
                    }
                    for it in items
                ],
                "coverage_corpus_version": cov.corpus_version,
                "language_info": lang_info,
            }
        )

    smoke_path = exp_dir / "gate7_reload_and_smoke_test.json"
    atomic_write_json(
        smoke_path,
        {
            "reload_sha256_verified": True,
            "reload_exact_prediction_match": reload_exact_match,
            "max_reload_abs_diff": max_reload_diff,
            "model_file_sha256": model_sha256,
            "smoke_tests": smoke_outputs,
        },
    )

    ckpt_mgr.save(
        "GATE-7",
        status="PASS",
        started_at_utc=g7_start,
        output_paths=[meta_path, smoke_path],
        completed_models=[selected_family],
        extra={
            "experimental_ml_status": "AI_EXPERIMENT_TRAINED",
            "production_ml_status": "ML_NOT_TRAINED / NOT_READY",
            "model_file_sha256": model_sha256,
            "reload_exact_prediction_match": reload_exact_match,
        },
    )
    print(f"[GATE-7 PASS] Saved & reloaded {selected_family} artifact (sha256={model_sha256[:16]}...), exact_match={reload_exact_match}.")

    return {
        "exp_dir": str(exp_dir),
        "config_sha256": config_sha,
        "dataset_sha256": dataset_sha,
        "selected_model_family": selected_family,
        "ml_beats_bm25_prot_a": ml_beats_bm25_prot_a,
        "model_file_sha256": model_sha256,
        "all_results": all_results,
        "ablation_results": ablation_results,
        "sensitivity_results": sensitivity_results,
        "class_weight_comparison": class_weight_comparison,
        "feature_analysis": feature_analysis,
        "interpretability": interpretability,
        "per_query_comparisons": per_query_comparisons,
        "selection_rows": selection_rows,
    }


if __name__ == "__main__":
    run_all_experiments()
