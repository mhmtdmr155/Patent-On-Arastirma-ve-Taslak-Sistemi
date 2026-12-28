"""
Model Factory, Pre-Registered Experiment Configuration & Nested Group-Aware HPO
(PAT-0710-AI-D01 / GATE-4 & GATE-5).

Notes:
- scikit-learn 1.9.1 deprecates `penalty="l2"` on LogisticRegression; pure L2 is the
  default (`l1_ratio=0.0`, `solver="lbfgs"`), producing zero warnings.
- LinearSVC/SVC return raw uncalibrated signed margins via `decision_function`; no
  unjustified Platt calibration is applied.
- MLP is explicitly omitted by design (N=143, 33 binary positives, 8 features).
"""

from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.ml.feature_pipeline import FoldFeatureTransformer
from src.ml.metrics import compute_binary_classification_metrics, evaluate_ranking_by_query

RANDOM_SEED = 42
RANDOM_BASELINE_SEEDS = [42, 101, 202, 303, 404]

STANDARDIZED_MODEL_FAMILIES: frozenset[str] = frozenset(
    {
        "logistic_regression",
        "svm_linear",
        "svm_rbf",
        "logistic_regression_multiclass",
    }
)

MODEL_ORDER: list[str] = [
    "baseline_bm25",
    "baseline_random",
    "baseline_majority",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "svm_linear",
    "svm_rbf",
]

PRIMARY_ML_FAMILIES: list[str] = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "svm_linear",
    "svm_rbf",
]

MULTICLASS_ML_FAMILIES: list[str] = [
    "logistic_regression_multiclass",
    "random_forest_multiclass",
]

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    "decision_tree": {"max_depth": 3, "min_samples_leaf": 5, "class_weight": "balanced"},
    "random_forest": {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 3, "class_weight": "balanced"},
    "gradient_boosting": {
        "n_estimators": 50,
        "learning_rate": 0.03,
        "max_depth": 2,
        "min_samples_leaf": 5,
        "balanced_sample_weight": True,
    },
    "svm_linear": {"C": 1.0, "class_weight": "balanced", "max_iter": 5000},
    "svm_rbf": {"C": 1.0, "gamma": "scale", "class_weight": "balanced"},
    "logistic_regression_multiclass": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    "random_forest_multiclass": {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 3, "class_weight": "balanced"},
}

PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
        "max_iter": [1000],
    },
    "decision_tree": {
        "max_depth": [2, 3, 5],
        "min_samples_leaf": [3, 5, 10],
        "class_weight": [None, "balanced"],
    },
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 8],
        "min_samples_leaf": [3, 5],
        "class_weight": [None, "balanced"],
    },
    "gradient_boosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.03, 0.1],
        "max_depth": [2, 3],
        "min_samples_leaf": [3, 5],
        "balanced_sample_weight": [False, True],
    },
    "svm_linear": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
        "max_iter": [5000],
    },
    "svm_rbf": {
        "C": [0.1, 1.0, 10.0],
        "gamma": ["scale"],
        "class_weight": [None, "balanced"],
    },
    "logistic_regression_multiclass": {
        "C": [0.1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
        "max_iter": [1000],
    },
    "random_forest_multiclass": {
        "n_estimators": [100],
        "max_depth": [3, 5],
        "min_samples_leaf": [3, 5],
        "class_weight": [None, "balanced"],
    },
}

EXPERIMENT_CONFIG: dict[str, Any] = {
    "task_code": "PAT-0710-AI-D01",
    "experiment_id": "AI_EXPERIMENTAL_ONLY",
    "config_version": "PAT0710_AI_D01_EXP_V1",
    "pre_registered_before_training": True,
    "primary_selection_protocol": "protocol_A",
    "primary_selection_metric": "ndcg@5",
    "primary_selection_graded_ndcg": True,
    "primary_reference_ml_family": "logistic_regression",
    "k_values": [3, 5, 10],
    "random_seed": RANDOM_SEED,
    "random_baseline_seeds": RANDOM_BASELINE_SEEDS,
    "protocols": [
        "protocol_A",
        "protocol_B",
        "protocol_C",
        "lodo_standard",
        "lodo_strict_family",
    ],
    "inner_cv_max_splits": 3,
    "inner_cv_selection_metric": "ndcg@5 (fallback: average_precision if no inner query evaluable)",
    "baselines": ["baseline_bm25", "baseline_random", "baseline_majority"],
    "ml_families_binary": PRIMARY_ML_FAMILIES,
    "ml_families_multiclass_aux": MULTICLASS_ML_FAMILIES,
    "mlp_decision": {
        "included": False,
        "status": "OMITTED_BY_DESIGN",
        "reason": (
            "With N=143 dev pairs (33 binary positives, 8 strong class-2 positives, 8 input features), "
            "a neural MLP introduces excessive parameter-to-sample variance, poor interpretability, "
            "and high overfitting risk compared to L2 Logistic Regression, tree ensembles, and SVMs."
        ),
    },
    "hyperparameter_grids": PARAM_GRIDS,
    "default_hyperparameters": DEFAULT_PARAMS,
    "selection_criteria": [
        "Primary metric: Protocol A macro graded nDCG@5 over all 13 complete dev queries.",
        "Consistency: lower cross-fold std and strong Protocol B / Protocol C / LODO / Strict-LODO behavior.",
        "Complexity & overfitting risk: prefer simpler L2-regularized models when scores are close.",
        "Scientific honesty: if BM25 is not reliably beaten, keep BM25 as reference and save best ML strictly as AI_EXPERIMENTAL_ONLY.",
    ],
}


def compute_config_sha256(config: Optional[dict[str, Any]] = None) -> str:
    payload = json.dumps(config or EXPERIMENT_CONFIG, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().lower()


def _expand_grid(
    model_family: str,
    fixed_class_weight: Any = "__UNSET__",
) -> list[dict[str, Any]]:
    grid = PARAM_GRIDS[model_family]
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]

    if fixed_class_weight != "__UNSET__":
        if "class_weight" in keys:
            idx = keys.index("class_weight")
            values[idx] = [fixed_class_weight]
        elif "balanced_sample_weight" in keys:
            idx = keys.index("balanced_sample_weight")
            values[idx] = [bool(fixed_class_weight == "balanced")]

    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def create_estimator(
    model_family: str,
    params: dict[str, Any],
    seed: int = RANDOM_SEED,
) -> Any:
    """Instantiate a deterministic scikit-learn estimator."""
    if model_family == "baseline_majority":
        return DummyClassifier(strategy="most_frequent")
    if model_family in {"logistic_regression", "logistic_regression_multiclass"}:
        # Pure L2 regularization in sklearn 1.9.1 (default l1_ratio=0.0; no deprecated penalty kwarg)
        return LogisticRegression(
            C=float(params["C"]),
            class_weight=params.get("class_weight"),
            max_iter=int(params.get("max_iter", 1000)),
            solver="lbfgs",
            random_state=seed,
        )
    if model_family == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight=params.get("class_weight"),
            random_state=seed,
        )
    if model_family in {"random_forest", "random_forest_multiclass"}:
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight=params.get("class_weight"),
            random_state=seed,
            n_jobs=1,
        )
    if model_family == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=seed,
        )
    if model_family == "svm_linear":
        return LinearSVC(
            C=float(params["C"]),
            class_weight=params.get("class_weight"),
            max_iter=int(params.get("max_iter", 5000)),
            random_state=seed,
        )
    if model_family == "svm_rbf":
        return SVC(
            C=float(params["C"]),
            kernel="rbf",
            gamma=params.get("gamma", "scale"),
            class_weight=params.get("class_weight"),
            random_state=seed,
        )
    raise ValueError(f"Unknown model_family: {model_family!r}")


def fit_estimator(
    estimator: Any,
    model_family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
) -> Any:
    """Fit estimator with optional sample weights for GradientBoosting."""
    if model_family == "gradient_boosting" and bool(params.get("balanced_sample_weight", False)):
        sw = compute_sample_weight(class_weight="balanced", y=y_train)
        estimator.fit(X_train, y_train, sample_weight=sw)
    else:
        estimator.fit(X_train, y_train)
    return estimator


def score_estimator(
    estimator: Any,
    X: np.ndarray,
    model_family: str,
    multiclass: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Predict discrete labels and continuous ranking scores cleanly.

    Returns (y_pred, y_score, score_type).
    - Binary probabilistic models: P(y=1) with score_type="predict_proba".
    - SVMs: raw uncalibrated decision_function margin with score_type="decision_function".
    - Multi-class (0/1/2): expected relevance E[y] = P(1) + 2*P(2) with score_type="expected_graded_prob".
    """
    y_pred = np.asarray(estimator.predict(X), dtype=int)
    if multiclass:
        probs = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        classes = list(estimator.classes_)
        y_score = np.zeros(probs.shape[0], dtype=np.float64)
        for ci, cls in enumerate(classes):
            y_score += float(cls) * probs[:, ci]
        score_type = "expected_graded_prob"
    elif model_family in {"svm_linear", "svm_rbf"}:
        y_score = np.asarray(estimator.decision_function(X), dtype=np.float64)
        score_type = "decision_function"
    elif model_family == "baseline_majority":
        probs = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        classes = list(estimator.classes_)
        pos_idx = classes.index(1) if 1 in classes else None
        y_score = probs[:, pos_idx] if pos_idx is not None else np.zeros(probs.shape[0], dtype=np.float64)
        score_type = "constant_prior_prob"
    else:
        probs = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        classes = list(estimator.classes_)
        pos_idx = classes.index(1) if 1 in classes else None
        y_score = probs[:, pos_idx] if pos_idx is not None else np.zeros(probs.shape[0], dtype=np.float64)
        score_type = "predict_proba"

    if not np.all(np.isfinite(y_score)):
        raise ValueError(f"Non-finite prediction score produced by {model_family}.")
    return y_pred, y_score, score_type


def _fit_transform_cached_fold(
    all_raw_7: np.ndarray,
    all_word_counts: np.ndarray,
    all_pubs: list[str],
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    feature_names: Optional[Sequence[str]],
    standardize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mathematically identical to FoldFeatureTransformer.fit(train).transform(train/val):
    - Fits avg_corpus_word_count strictly on unique publications inside train_idx.
    - Fits z-score mean and std strictly on train_idx.
    - Applies train-fitted baseline and scaling to val_idx with zero leakage.
    """
    from src.ml.features import GENERAL_FEATURE_NAMES

    names = list(feature_names) if feature_names is not None else list(GENERAL_FEATURE_NAMES)
    col_indices = [GENERAL_FEATURE_NAMES.index(n) for n in names]

    seen_pubs: set[str] = set()
    wc_list: list[float] = []
    for i in train_idx:
        pub = all_pubs[i]
        if pub and pub not in seen_pubs:
            seen_pubs.add(pub)
            wc_list.append(float(all_word_counts[i]))
    avg_wc = max(float(np.mean(wc_list)) if wc_list else 5000.0, 1.0)

    def _build_mat(idxs: Sequence[int]) -> np.ndarray:
        idx_arr = np.asarray(idxs, dtype=int)
        m = np.empty((len(idx_arr), 8), dtype=np.float64)
        m[:, :7] = all_raw_7[idx_arr]
        m[:, 7] = np.round(all_word_counts[idx_arr] / avg_wc, 4)
        return m

    X_tr_full = _build_mat(train_idx)
    X_va_full = _build_mat(val_idx)
    if standardize:
        means = np.mean(X_tr_full, axis=0)
        stds = np.std(X_tr_full, axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)
        X_tr_full = (X_tr_full - means) / stds
        X_va_full = (X_va_full - means) / stds
    return X_tr_full[:, col_indices], X_va_full[:, col_indices]


def select_hyperparams_nested_cv(
    model_family: str,
    train_clean_inputs: Sequence[dict[str, Any]],
    train_records: Sequence[dict[str, Any]],
    patent_lookup: dict[str, dict[str, Any]],
    group_key: str = "query_id",
    inner_split_mode: str = "group_kfold",
    k_primary: int = 5,
    feature_names: Optional[Sequence[str]] = None,
    multiclass: bool = False,
    fixed_class_weight: Any = "__UNSET__",
    seed: int = RANDOM_SEED,
    max_inner_splits: int = 3,
    precomputed_train_raw_7: Optional[np.ndarray] = None,
    precomputed_train_wc: Optional[np.ndarray] = None,
    precomputed_train_pubs: Optional[list[str]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Perform leak-free nested group-aware hyperparameter selection strictly inside the outer training fold.

    PAT-0710-AI-D01-R01 Finding A — Protocol-matched strict inner isolation modes:
    - "group_kfold": legacy single-key GroupKFold using `group_key`.
    - "query_aware": GroupKFold by `query_id` (zero inner query overlap).
    - "family_aware": GroupKFold by `evaluation_group_id` (zero inner family overlap).
    - "joint_query_family": GroupKFold by `query_id` + drop overlapping `evaluation_group_id` from inner-train.
    - "domain_aware": GroupKFold by `domain_id` (zero inner domain & query overlap).
    - "domain_strict_family": GroupKFold by `domain_id` + drop overlapping `evaluation_group_id` from inner-train.

    Never relaxes isolation; falls back cleanly to pre-registered DEFAULT_PARAMS if <2 valid inner folds remain.
    """
    standardize = model_family in STANDARDIZED_MODEL_FAMILIES
    default_p = dict(DEFAULT_PARAMS[model_family])
    if fixed_class_weight != "__UNSET__":
        if "class_weight" in default_p:
            default_p["class_weight"] = fixed_class_weight
        elif "balanced_sample_weight" in default_p:
            default_p["balanced_sample_weight"] = bool(fixed_class_weight == "balanced")

    mode = str(inner_split_mode or "group_kfold").strip()
    if mode == "query_aware":
        eff_key = "query_id"
        drop_family_overlap = False
    elif mode == "family_aware":
        eff_key = "evaluation_group_id"
        drop_family_overlap = False
    elif mode == "joint_query_family":
        eff_key = "query_id"
        drop_family_overlap = True
    elif mode == "domain_aware":
        eff_key = "domain_id"
        drop_family_overlap = False
    elif mode == "domain_strict_family":
        eff_key = "domain_id"
        drop_family_overlap = True
    elif mode == "group_kfold":
        eff_key = group_key
        drop_family_overlap = False
    else:
        raise ValueError(f"Unsupported inner_split_mode: {mode!r}")

    groups = [str(r[eff_key]) for r in train_records]
    unique_groups = sorted(set(groups))
    n_splits = min(max_inner_splits, len(unique_groups))
    target_key = "y_graded" if multiclass else "y_binary"

    if n_splits < 2:
        return default_p, {
            "inner_cv_status": "FALLBACK_DEFAULT",
            "inner_split_mode": mode,
            "inner_group_key": eff_key,
            "inner_folds_valid": 0,
            "reason": f"Only {len(unique_groups)} unique inner groups for key={eff_key}.",
            "selected_params": default_p,
        }

    gkf = GroupKFold(n_splits=n_splits)
    inner_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray]] = []
    use_cache = (
        precomputed_train_raw_7 is not None
        and precomputed_train_wc is not None
        and precomputed_train_pubs is not None
    )
    max_q_ov = 0
    max_g_ov = 0
    max_d_ov = 0
    dropped_total = 0

    for itr_raw, iva in gkf.split(np.zeros(len(train_records)), groups=groups):
        if drop_family_overlap:
            iva_groups = {str(train_records[i]["evaluation_group_id"]) for i in iva}
            itr_list = [int(i) for i in itr_raw if str(train_records[i]["evaluation_group_id"]) not in iva_groups]
            dropped_total += int(len(itr_raw) - len(itr_list))
            itr = np.asarray(itr_list, dtype=int)
        else:
            itr = np.asarray(itr_raw, dtype=int)

        if len(itr) == 0 or len(iva) == 0:
            continue

        itr_q = {str(train_records[i]["query_id"]) for i in itr}
        iva_q = {str(train_records[i]["query_id"]) for i in iva}
        itr_g = {str(train_records[i]["evaluation_group_id"]) for i in itr}
        iva_g = {str(train_records[i]["evaluation_group_id"]) for i in iva}
        itr_d = {str(train_records[i].get("domain_id") or "") for i in itr}
        iva_d = {str(train_records[i].get("domain_id") or "") for i in iva}

        q_ov = len(itr_q & iva_q)
        g_ov = len(itr_g & iva_g)
        d_ov = len((itr_d & iva_d) - {""})

        # Hard programmatic inner isolation assertions
        if mode in {"query_aware", "joint_query_family", "domain_aware", "domain_strict_family"} and q_ov != 0:
            raise RuntimeError(f"Inner CV query leakage in mode={mode}: overlap={q_ov}")
        if mode in {"family_aware", "joint_query_family", "domain_strict_family"} and g_ov != 0:
            raise RuntimeError(f"Inner CV family leakage in mode={mode}: overlap={g_ov}")
        if mode in {"domain_aware", "domain_strict_family"} and d_ov != 0:
            raise RuntimeError(f"Inner CV domain leakage in mode={mode}: overlap={d_ov}")

        itr_recs = [train_records[i] for i in itr]
        iva_recs = [train_records[i] for i in iva]
        y_itr = np.asarray([int(r[target_key]) for r in itr_recs], dtype=int)
        y_iva = np.asarray([int(r[target_key]) for r in iva_recs], dtype=int)
        if len(set(y_itr.tolist())) < 2:
            continue

        max_q_ov = max(max_q_ov, q_ov)
        max_g_ov = max(max_g_ov, g_ov)
        max_d_ov = max(max_d_ov, d_ov)

        if use_cache:
            X_itr, X_iva = _fit_transform_cached_fold(
                precomputed_train_raw_7,
                precomputed_train_wc,
                precomputed_train_pubs,
                itr,
                iva,
                feature_names=feature_names,
                standardize=standardize,
            )
        else:
            ft = FoldFeatureTransformer(feature_names=feature_names)
            ft.fit([train_clean_inputs[i] for i in itr], patent_lookup)
            X_itr = ft.transform([train_clean_inputs[i] for i in itr], patent_lookup, standardize=standardize)
            X_iva = ft.transform([train_clean_inputs[i] for i in iva], patent_lookup, standardize=standardize)
        inner_splits.append((itr, iva, X_itr, y_itr, iva_recs, X_iva, y_iva))

    if len(inner_splits) < 2:
        return default_p, {
            "inner_cv_status": "FALLBACK_DEFAULT",
            "inner_split_mode": mode,
            "inner_group_key": eff_key,
            "inner_folds_valid": len(inner_splits),
            "inner_dropped_pairs_total": dropped_total,
            "reason": f"Fewer than 2 valid inner folds with >=2 classes (valid={len(inner_splits)}).",
            "selected_params": default_p,
        }

    candidates = _expand_grid(model_family, fixed_class_weight=fixed_class_weight)
    best_params = default_p
    best_score = -1.0
    best_metric_used = "ndcg@5"
    leaderboard: list[dict[str, Any]] = []

    for cand in candidates:
        fold_ndcgs: list[float] = []
        fold_aps: list[float] = []
        for _, _, X_itr, y_itr, iva_recs, X_iva, y_iva in inner_splits:
            est = create_estimator(model_family, cand, seed=seed)
            fit_estimator(est, model_family, X_itr, y_itr, cand)
            _, y_score, score_type = score_estimator(est, X_iva, model_family, multiclass=multiclass)
            ir = evaluate_ranking_by_query(
                iva_recs,
                y_score.tolist(),
                k_values=(k_primary,),
                binary_threshold=1,
                graded_ndcg=True,
                expected_query_size=11,
            )
            nd = ir["macro_means"].get(f"ndcg@{k_primary}")
            if nd is not None:
                fold_ndcgs.append(float(nd))
            if not multiclass and len(set(y_iva.tolist())) == 2:
                cm = compute_binary_classification_metrics(y_iva, (y_score >= 0.5).astype(int), y_score, score_type=score_type)
                if cm.get("average_precision") is not None:
                    fold_aps.append(float(cm["average_precision"]))

        if fold_ndcgs:
            score = float(np.mean(fold_ndcgs))
            metric_used = f"ndcg@{k_primary}"
        elif fold_aps:
            score = float(np.mean(fold_aps))
            metric_used = "average_precision_fallback"
        else:
            score = -1.0
            metric_used = "NONE"

        leaderboard.append({"params": cand, "mean_score": round(score, 6), "metric": metric_used})
        if score > best_score + 1e-12:
            best_score = score
            best_params = dict(cand)
            best_metric_used = metric_used

    return best_params, {
        "inner_cv_status": "TUNED",
        "inner_split_mode": mode,
        "inner_group_key": eff_key,
        "inner_folds_valid": len(inner_splits),
        "inner_max_query_overlap": max_q_ov,
        "inner_max_family_overlap": max_g_ov,
        "inner_max_domain_overlap": max_d_ov,
        "inner_dropped_pairs_total": dropped_total,
        "candidates_evaluated": len(candidates),
        "selection_metric": best_metric_used,
        "best_inner_score": round(best_score, 6) if best_score >= 0 else None,
        "selected_params": best_params,
    }


def consensus_hyperparams(fold_params_list: Sequence[dict[str, Any]], model_family: str) -> dict[str, Any]:
    """Select deterministic consensus hyperparameters (most frequent tuned config across outer folds)."""
    if not fold_params_list:
        return dict(DEFAULT_PARAMS[model_family])
    counts: dict[str, tuple[int, dict[str, Any]]] = {}
    for p in fold_params_list:
        key = json.dumps(p, sort_keys=True)
        prev_cnt, obj = counts.get(key, (0, dict(p)))
        counts[key] = (prev_cnt + 1, obj)
    best_key = sorted(counts.keys(), key=lambda k: (-counts[k][0], k))[0]
    return counts[best_key][1]
