"""
Information Retrieval & Classification Evaluation Metrics Module (PAT-0710-AI-D01 / GATE-3).

Implements exact, deterministic, edge-case-hardened IR metrics (`Precision@K`, `Recall@K`,
`AP@K`, `MAP@K`, `nDCG@K`, `MRR`) and classification metrics (binary & 3-class).

Scientific conventions (frozen in `METRIC_DEFINITIONS`):
- Deterministic tie-breaking: `(-score, publication_number)` (never ground-truth order).
- Recall@K is STRICTLY relative to the labeled candidate pool for each query, NEVER universal
  recall across the 26,857-patent metadata catalog.
- Zero-positive queries return `None` (`N/A`) for Recall@K, AP@K, nDCG@K, MRR and are excluded
  from their macro averages while transparently reported in `zero_positive_queries_count`.
- Non-finite scores (NaN/Inf), labels outside {0, 1, 2}, or duplicate (query_id, publication_number)
  within a query fail closed with ValueError.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRIC_CONTRACT_VERSION = "IR_METRICS_V1"

METRIC_DEFINITIONS: dict[str, Any] = {
    "contract_version": METRIC_CONTRACT_VERSION,
    "tie_breaking": "Deterministic sort key (-score, publication_number ascending); never uses ground-truth label order.",
    "precision_at_k": "hits_in_top_k / k (fixed denominator k; if len(candidates) < k, missing slots count as 0).",
    "recall_at_k": "hits_in_top_k / total_relevant_in_query_pool (relative pool recall ONLY; None if total_relevant == 0).",
    "ap_at_k": "(1 / min(total_relevant, k)) * sum_{i=1..min(n,k)} (P@i * rel_i); None if total_relevant == 0.",
    "ndcg_at_k": "DCG@K = sum_{i=1..min(n,k)} (2^g_i - 1) / log2(i + 1); nDCG@K = DCG@K / IDCG@K; None if IDCG@K == 0.",
    "mrr": "1 / rank_of_first_relevant_item (1-indexed across full ranked query list); None if total_relevant == 0.",
    "zero_positive_query_policy": "Excluded from macro averages of Recall@K, AP@K, nDCG@K, MRR (returned as None / N/A) and counted explicitly.",
    "precision_zero_positive_note": "precision@k_all_queries includes zero-positive queries; precision@k_evaluable_queries excludes them.",
    "binary_relevance_mapping": "0 -> irrelevant (0); 1 or 2 -> relevant (1). Sensitivity mode uses threshold=2 (only class 2 positive).",
    "graded_relevance_scale": "0 = irrelevant, 1 = partially relevant (gain=1), 2 = directly relevant (gain=3).",
}


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"K must be a positive integer, got {k!r}")
    return k


def rank_tie_break_key(score: float, item_id: str) -> tuple[float, str]:
    """
    Canonical deterministic tie-breaking sort key shared by evaluation metrics and
    ExperimentalMLReranker: descending score, then ascending publication_number.
    """
    return (-float(score), str(item_id).strip().upper())


def _validate_and_sort_ranked_items(
    labels: Sequence[int],
    scores: Sequence[float],
    item_ids: Optional[Sequence[str]] = None,
) -> list[tuple[int, float, str]]:
    if len(labels) != len(scores):
        raise ValueError(f"Length mismatch: len(labels)={len(labels)} != len(scores)={len(scores)}")
    if item_ids is not None and len(item_ids) != len(labels):
        raise ValueError(f"Length mismatch: len(item_ids)={len(item_ids)} != len(labels)={len(labels)}")

    ids = [str(i).strip().upper() for i in item_ids] if item_ids is not None else [f"ITEM_{idx:06d}" for idx in range(len(labels))]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate item_id / publication_number detected within query ranking.")

    paired: list[tuple[int, float, str]] = []
    for raw_lbl, raw_sc, iid in zip(labels, scores, ids):
        if isinstance(raw_lbl, bool):
            raise ValueError(f"Boolean label is invalid for {iid}: {raw_lbl!r}")
        lbl = int(raw_lbl)
        if lbl not in {0, 1, 2} or float(raw_lbl) != float(lbl):
            raise ValueError(f"Invalid label for {iid}: {raw_lbl!r}. Expected 0, 1, or 2.")
        sc = float(raw_sc)
        if not math.isfinite(sc):
            raise ValueError(f"Non-finite score for {iid}: {raw_sc!r}")
        paired.append((lbl, sc, iid))

    paired.sort(key=lambda x: rank_tie_break_key(x[1], x[2]))
    return paired


def precision_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int,
    item_ids: Optional[Sequence[str]] = None,
    binary_threshold: int = 1,
) -> Optional[float]:
    k = _validate_k(k)
    ranked = _validate_and_sort_ranked_items(labels, scores, item_ids)
    if not ranked:
        return None
    hits = sum(1 for lbl, _, _ in ranked[:k] if lbl >= binary_threshold)
    return float(hits / k)


def recall_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int,
    item_ids: Optional[Sequence[str]] = None,
    binary_threshold: int = 1,
) -> Optional[float]:
    k = _validate_k(k)
    ranked = _validate_and_sort_ranked_items(labels, scores, item_ids)
    if not ranked:
        return None
    total_rel = sum(1 for lbl, _, _ in ranked if lbl >= binary_threshold)
    if total_rel == 0:
        return None
    hits = sum(1 for lbl, _, _ in ranked[:k] if lbl >= binary_threshold)
    return float(hits / total_rel)


def average_precision_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int,
    item_ids: Optional[Sequence[str]] = None,
    binary_threshold: int = 1,
) -> Optional[float]:
    k = _validate_k(k)
    ranked = _validate_and_sort_ranked_items(labels, scores, item_ids)
    if not ranked:
        return None
    total_rel = sum(1 for lbl, _, _ in ranked if lbl >= binary_threshold)
    if total_rel == 0:
        return None
    denom = min(total_rel, k)
    running_hits = 0
    prec_sum = 0.0
    for rank_idx, (lbl, _, _) in enumerate(ranked[:k], start=1):
        if lbl >= binary_threshold:
            running_hits += 1
            prec_sum += running_hits / rank_idx
    return float(prec_sum / denom)


def ndcg_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    k: int,
    item_ids: Optional[Sequence[str]] = None,
    graded: bool = True,
    binary_threshold: int = 1,
) -> Optional[float]:
    k = _validate_k(k)
    ranked = _validate_and_sort_ranked_items(labels, scores, item_ids)
    if not ranked:
        return None

    def _gain(lbl: int) -> float:
        if graded:
            return float((2**lbl) - 1)
        return 1.0 if lbl >= binary_threshold else 0.0

    dcg = sum(_gain(lbl) / math.log2(rank_idx + 1) for rank_idx, (lbl, _, _) in enumerate(ranked[:k], start=1))
    ideal_labels = sorted((lbl for lbl, _, _ in ranked), reverse=True)
    idcg = sum(_gain(lbl) / math.log2(rank_idx + 1) for rank_idx, lbl in enumerate(ideal_labels[:k], start=1))
    if idcg <= 0.0:
        return None
    return float(dcg / idcg)


def reciprocal_rank(
    labels: Sequence[int],
    scores: Sequence[float],
    item_ids: Optional[Sequence[str]] = None,
    binary_threshold: int = 1,
) -> Optional[float]:
    ranked = _validate_and_sort_ranked_items(labels, scores, item_ids)
    if not ranked:
        return None
    total_rel = sum(1 for lbl, _, _ in ranked if lbl >= binary_threshold)
    if total_rel == 0:
        return None
    for rank_idx, (lbl, _, _) in enumerate(ranked, start=1):
        if lbl >= binary_threshold:
            return float(1.0 / rank_idx)
    return 0.0


def evaluate_ranking_by_query(
    records: Sequence[dict[str, Any]],
    scores: Sequence[float],
    k_values: Sequence[int] = (3, 5, 10),
    binary_threshold: int = 1,
    graded_ndcg: bool = True,
    expected_query_size: Optional[int | dict[str, int]] = 11,
    expected_pair_ids_by_query: Optional[dict[str, set[str]]] = None,
) -> dict[str, Any]:
    """
    Compute macro-averaged and per-query IR ranking metrics grouped by `query_id`.

    Audit Fixes (PAT-0710-AI-D01-R01 Findings C & D):
    - Finding C: When `expected_query_size` is None and no `expected_pair_ids_by_query` is provided,
      completeness is marked `UNKNOWN` (`is_full_query=None`), NEVER falsely marked `True`.
    - Finding D: Always records BOTH `ndcg_graded_012@K` (gain 2^y-1 on 0/1/2) AND
      `ndcg_binary_t{threshold}@K` (strict binary gain 1 only when y >= threshold, 0 otherwise).
      `ndcg@K` follows `graded_ndcg` when `binary_threshold == 1`; when `binary_threshold > 1`,
      callers should inspect `ndcg_binary_t{threshold}@K` explicitly.
    """
    if len(records) != len(scores):
        raise ValueError(f"Length mismatch: len(records)={len(records)} != len(scores)={len(scores)}")

    by_q: dict[str, tuple[list[int], list[float], list[str], list[str]]] = {}
    for rec, sc in zip(records, scores):
        qid = str(rec["query_id"])
        pub = str(rec["publication_number"]).strip().upper()
        pid = str(rec.get("pair_id") or f"{qid}_{pub}")
        lbl = int(rec["y_graded"])
        bucket = by_q.setdefault(qid, ([], [], [], []))
        bucket[0].append(lbl)
        bucket[1].append(float(sc))
        bucket[2].append(pub)
        bucket[3].append(pid)

    per_query: dict[str, dict[str, Any]] = {}
    full_queries = 0
    partial_queries = 0
    unknown_completeness_queries = 0
    evaluable_queries = 0
    zero_positive_queries = 0

    metric_keys: list[str] = []
    for k in k_values:
        k = _validate_k(k)
        metric_keys.extend(
            [
                f"precision@{k}",
                f"recall@{k}",
                f"ap@{k}",
                f"ndcg@{k}",
                f"ndcg_graded_012@{k}",
                f"ndcg_binary_t{binary_threshold}@{k}",
            ]
        )
    metric_keys.append("mrr")

    accum_eval: dict[str, list[float]] = {mk: [] for mk in metric_keys}
    accum_prec_all: dict[str, list[float]] = {f"precision@{k}": [] for k in k_values}

    for qid in sorted(by_q.keys()):
        lbls, scs, pubs, pids = by_q[qid]
        ranked = _validate_and_sort_ranked_items(lbls, scs, pubs)
        n_cands = len(ranked)
        n_pos = sum(1 for l in lbls if l >= binary_threshold)
        n_c2 = sum(1 for l in lbls if l == 2)

        exp_pids = (expected_pair_ids_by_query or {}).get(qid)
        if exp_pids is not None:
            is_full: Optional[bool] = set(pids) == set(exp_pids)
            exp_size_val: Optional[int] = len(exp_pids)
            completeness_status = "FULL" if is_full else "PARTIAL"
        elif isinstance(expected_query_size, dict):
            exp_size_val = expected_query_size.get(qid)
            if exp_size_val is None:
                is_full = None
                completeness_status = "UNKNOWN"
            else:
                is_full = n_cands == int(exp_size_val)
                completeness_status = "FULL" if is_full else "PARTIAL"
        elif expected_query_size is not None:
            exp_size_val = int(expected_query_size)
            is_full = n_cands == exp_size_val
            completeness_status = "FULL" if is_full else "PARTIAL"
        else:
            exp_size_val = None
            is_full = None
            completeness_status = "UNKNOWN"

        if completeness_status == "FULL":
            full_queries += 1
        elif completeness_status == "PARTIAL":
            partial_queries += 1
        else:
            unknown_completeness_queries += 1

        q_entry: dict[str, Any] = {
            "query_id": qid,
            "n_candidates": n_cands,
            "expected_query_size": exp_size_val,
            "n_positive": n_pos,
            "n_class_2": n_c2,
            "is_full_query": is_full,
            "completeness_status": completeness_status,
            "ranking_pubs": [p for _, _, p in ranked],
            "ranking_scores": [round(s, 6) for _, s, _ in ranked],
            "ranking_labels": [l for l, _, _ in ranked],
        }

        if n_pos > 0:
            evaluable_queries += 1
        else:
            zero_positive_queries += 1

        for k in k_values:
            pk = precision_at_k(lbls, scs, k, pubs, binary_threshold=binary_threshold)
            rk = recall_at_k(lbls, scs, k, pubs, binary_threshold=binary_threshold)
            apk = average_precision_at_k(lbls, scs, k, pubs, binary_threshold=binary_threshold)
            ndcg_gr = ndcg_at_k(lbls, scs, k, pubs, graded=True, binary_threshold=binary_threshold)
            ndcg_bin = ndcg_at_k(lbls, scs, k, pubs, graded=False, binary_threshold=binary_threshold)
            ndcgk = ndcg_gr if graded_ndcg else ndcg_bin

            q_entry[f"precision@{k}"] = round(pk, 6) if pk is not None else None
            q_entry[f"recall@{k}"] = round(rk, 6) if rk is not None else None
            q_entry[f"ap@{k}"] = round(apk, 6) if apk is not None else None
            q_entry[f"ndcg@{k}"] = round(ndcgk, 6) if ndcgk is not None else None
            q_entry[f"ndcg_graded_012@{k}"] = round(ndcg_gr, 6) if ndcg_gr is not None else None
            q_entry[f"ndcg_binary_t{binary_threshold}@{k}"] = round(ndcg_bin, 6) if ndcg_bin is not None else None

            if pk is not None:
                accum_prec_all[f"precision@{k}"].append(pk)
                if n_pos > 0:
                    accum_eval[f"precision@{k}"].append(pk)
            if rk is not None:
                accum_eval[f"recall@{k}"].append(rk)
            if apk is not None:
                accum_eval[f"ap@{k}"].append(apk)
            if ndcgk is not None:
                accum_eval[f"ndcg@{k}"].append(ndcgk)
            if ndcg_gr is not None:
                accum_eval[f"ndcg_graded_012@{k}"].append(ndcg_gr)
            if ndcg_bin is not None:
                accum_eval[f"ndcg_binary_t{binary_threshold}@{k}"].append(ndcg_bin)

        rr = reciprocal_rank(lbls, scs, pubs, binary_threshold=binary_threshold)
        q_entry["mrr"] = round(rr, 6) if rr is not None else None
        if rr is not None:
            accum_eval["mrr"].append(rr)

        per_query[qid] = q_entry

    macro_means: dict[str, Optional[float]] = {}
    macro_stds: dict[str, Optional[float]] = {}
    for mk in metric_keys:
        vals = accum_eval[mk]
        macro_means[mk] = round(float(np.mean(vals)), 6) if vals else None
        macro_stds[mk] = round(float(np.std(vals)), 6) if vals else None

    for k in k_values:
        macro_means[f"map@{k}"] = macro_means.get(f"ap@{k}")
        macro_stds[f"map@{k}"] = macro_stds.get(f"ap@{k}")
        all_p = accum_prec_all[f"precision@{k}"]
        macro_means[f"precision@{k}_all_queries"] = round(float(np.mean(all_p)), 6) if all_p else None

    return {
        "contract_version": METRIC_CONTRACT_VERSION,
        "k_values": list(k_values),
        "binary_threshold": binary_threshold,
        "graded_ndcg": graded_ndcg,
        "total_queries": len(by_q),
        "full_queries_count": full_queries,
        "partial_queries_count": partial_queries,
        "unknown_completeness_queries_count": unknown_completeness_queries,
        "evaluable_queries_count": evaluable_queries,
        "zero_positive_queries_count": zero_positive_queries,
        "macro_means": macro_means,
        "macro_stds": macro_stds,
        "per_query": per_query,
    }


def compare_rankings_per_query(
    ml_per_query: dict[str, dict[str, Any]],
    bm25_per_query: dict[str, dict[str, Any]],
    metric_key: str = "ndcg@5",
) -> dict[str, Any]:
    """Compare ML vs BM25 strictly on identical evaluable query IDs."""
    shared_qids = sorted(set(ml_per_query.keys()) & set(bm25_per_query.keys()))
    wins = 0
    losses = 0
    ties = 0
    rows: list[dict[str, Any]] = []
    skipped_na = 0

    for qid in shared_qids:
        mv = ml_per_query[qid].get(metric_key)
        bv = bm25_per_query[qid].get(metric_key)
        if mv is None or bv is None:
            skipped_na += 1
            rows.append(
                {
                    "query_id": qid,
                    "ml": mv,
                    "bm25": bv,
                    "abs_diff": None,
                    "rel_improvement_pct": None,
                    "outcome": "N/A",
                }
            )
            continue

        diff = float(mv) - float(bv)
        rel_pct: Optional[float] = (diff / float(bv) * 100.0) if float(bv) > 0.0 else None
        if abs(diff) <= 1e-9:
            outcome = "TIE"
            ties += 1
        elif diff > 0:
            outcome = "ML_WIN"
            wins += 1
        else:
            outcome = "BM25_WIN"
            losses += 1

        rows.append(
            {
                "query_id": qid,
                "ml": round(float(mv), 6),
                "bm25": round(float(bv), 6),
                "abs_diff": round(diff, 6),
                "rel_improvement_pct": round(rel_pct, 2) if rel_pct is not None else None,
                "outcome": outcome,
            }
        )

    valid_diffs = [r["abs_diff"] for r in rows if r["abs_diff"] is not None]
    mean_abs_diff = round(float(np.mean(valid_diffs)), 6) if valid_diffs else None
    bm25_vals = [r["bm25"] for r in rows if r["abs_diff"] is not None]
    mean_bm25 = float(np.mean(bm25_vals)) if bm25_vals else 0.0
    overall_rel_pct = round(mean_abs_diff / mean_bm25 * 100.0, 2) if (mean_abs_diff is not None and mean_bm25 > 0.0) else None

    return {
        "metric_key": metric_key,
        "shared_queries_count": len(shared_qids),
        "compared_evaluable_queries": wins + losses + ties,
        "skipped_na_queries": skipped_na,
        "ml_wins": wins,
        "bm25_wins": losses,
        "ties": ties,
        "mean_abs_diff": mean_abs_diff,
        "overall_relative_improvement_pct": overall_rel_pct,
        "per_query": rows,
    }


def compute_binary_classification_metrics(
    y_true_bin: Sequence[int],
    y_pred_bin: Sequence[int],
    y_score: Sequence[float],
    score_type: str = "predict_proba",
) -> dict[str, Any]:
    """Compute binary classification metrics with safe None (N/A) handling for undefined cases."""
    yt = np.asarray(y_true_bin, dtype=int)
    yp = np.asarray(y_pred_bin, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)

    if not (len(yt) == len(yp) == len(ys)):
        raise ValueError("y_true_bin, y_pred_bin, and y_score must share identical lengths.")
    if not np.all(np.isfinite(ys)):
        raise ValueError("Non-finite value detected in y_score.")
    if len(yt) == 0:
        return {"n_samples": 0, "error": "EMPTY_EVAL_SET"}

    classes_present = sorted(set(int(v) for v in yt))
    has_both_classes = len(classes_present) == 2

    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()
    roc_auc: Optional[float] = None
    ap_score: Optional[float] = None
    na_reasons: dict[str, str] = {}

    if has_both_classes:
        roc_auc = round(float(roc_auc_score(yt, ys)), 6)
        ap_score = round(float(average_precision_score(yt, ys)), 6)
    else:
        na_reasons["roc_auc"] = f"Undefined: single true class present ({classes_present})."
        na_reasons["average_precision"] = f"Undefined: single true class present ({classes_present})."

    bal_acc = float(balanced_accuracy_score(yt, yp)) if has_both_classes else None
    if bal_acc is None:
        na_reasons["balanced_accuracy"] = f"Undefined/uninformative: single true class present ({classes_present})."

    disclaimer = (
        "Score is NOT calibrated against human expert ground truth."
        if score_type != "decision_function"
        else "SVM decision_function is an uncalibrated signed margin, NOT a probability."
    )

    return {
        "n_samples": int(len(yt)),
        "true_classes_present": classes_present,
        "score_type": score_type,
        "accuracy": round(float(accuracy_score(yt, yp)), 6),
        "balanced_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 6),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 6),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 6),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 6),
        "roc_auc": roc_auc,
        "average_precision": ap_score,
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": cm,
        "na_reasons": na_reasons,
        "score_calibration_disclaimer": disclaimer,
    }


def compute_multiclass_classification_metrics(
    y_true_3c: Sequence[int],
    y_pred_3c: Sequence[int],
) -> dict[str, Any]:
    """Compute 3-class (0/1/2) classification metrics and per-class breakdown."""
    yt = np.asarray(y_true_3c, dtype=int)
    yp = np.asarray(y_pred_3c, dtype=int)
    if len(yt) != len(yp):
        raise ValueError("y_true_3c and y_pred_3c must share identical lengths.")
    if len(yt) == 0:
        return {"n_samples": 0, "error": "EMPTY_EVAL_SET"}

    labels = [0, 1, 2]
    cm = confusion_matrix(yt, yp, labels=labels).tolist()
    per_class: dict[str, dict[str, Any]] = {}
    for cls in labels:
        supp = int(np.sum(yt == cls))
        pred_cnt = int(np.sum(yp == cls))
        p_val = float(precision_score(yt == cls, yp == cls, zero_division=0)) if pred_cnt > 0 else None
        r_val = float(recall_score(yt == cls, yp == cls, zero_division=0)) if supp > 0 else None
        f_val = float(f1_score(yt == cls, yp == cls, zero_division=0)) if (supp > 0 or pred_cnt > 0) else None
        per_class[str(cls)] = {
            "support": supp,
            "predicted": pred_cnt,
            "precision": round(p_val, 6) if p_val is not None else None,
            "recall": round(r_val, 6) if r_val is not None else None,
            "f1": round(f_val, 6) if f_val is not None else None,
        }

    return {
        "n_samples": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 6),
        "macro_precision": round(float(precision_score(yt, yp, labels=labels, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)), 6),
        "per_class": per_class,
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm,
        "instability_warning": (
            "Multi-class 0/1/2 metrics are highly unstable due to very low strong-positive (class 2) support."
        ),
    }
