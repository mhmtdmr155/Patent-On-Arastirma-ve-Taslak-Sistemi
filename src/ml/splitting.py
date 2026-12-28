"""
Cross-Validation Splitting and Data Leakage Prevention Module (PAT-0405 / PAT-0700-D01).

Implements all 3 experimental protocols cleanly:
A) query_aware_kfold_split: Zero query_id overlap between train and test.
B) family_aware_kfold_split: Zero evaluation_group_id (families & suspected clusters) overlap.
C) joint_query_family_split: Simultaneous zero query AND zero family/cluster overlap via
   bipartite connected-component GroupKFold when disconnected, or transparent strict 2D disjoint
   holdout (dropping cross-boundary edges) when a dense pool forms < n_splits connected components.

Also provides holdout isolation for model/hyperparameter selection vs locked final test queries.
"""

from collections import defaultdict
import random
from typing import Any, Generator
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer


def family_aware_kfold_split(
    records: list[dict[str, Any]],
    n_splits: int = 3,
) -> Generator[tuple[list[int], list[int]], None, None]:
    """
    Protocol B: Generate train/test index splits grouped strictly by evaluation_group_id.
    Ensures members of the same patent family or suspected duplicate cluster NEVER cross splits.
    """
    groups = [r["evaluation_group_id"] for r in records]
    unique_groups = len(set(groups))

    if unique_groups < n_splits:
        raise ValueError(
            f"Cannot split into {n_splits} folds with only {unique_groups} unique evaluation groups."
        )

    gkf = GroupKFold(n_splits=n_splits)
    dummy_X = np.zeros(len(records))

    for train_idx, test_idx in gkf.split(dummy_X, groups=groups):
        train_groups = {groups[i] for i in train_idx}
        test_groups = {groups[i] for i in test_idx}
        leakage = train_groups.intersection(test_groups)
        if leakage:
            raise RuntimeError(f"Family group leakage detected between train and test: {leakage}")

        yield list(train_idx), list(test_idx)


def query_aware_kfold_split(
    records: list[dict[str, Any]],
    n_splits: int = 4,
) -> Generator[tuple[list[int], list[int]], None, None]:
    """
    Protocol A: Generate train/test index splits grouped strictly by query_id.
    Evaluates model generalization to previously unseen technical search queries.
    """
    groups = [r["query_id"] for r in records]
    unique_groups = len(set(groups))

    if unique_groups < n_splits:
        raise ValueError(
            f"Cannot split into {n_splits} folds with only {unique_groups} unique queries."
        )

    gkf = GroupKFold(n_splits=n_splits)
    dummy_X = np.zeros(len(records))

    for train_idx, test_idx in gkf.split(dummy_X, groups=groups):
        train_queries = {groups[i] for i in train_idx}
        test_queries = {groups[i] for i in test_idx}
        leakage = train_queries.intersection(test_queries)
        if leakage:
            raise RuntimeError(f"Query leakage detected between train and test: {leakage}")

        yield list(train_idx), list(test_idx)


def _compute_bipartite_components(records: list[dict[str, Any]]) -> list[int]:
    """Assigns each record index an integer bipartite connected component ID over (query_id, evaluation_group_id)."""
    parent = list(range(len(records)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_query: dict[str, list[int]] = defaultdict(list)
    by_family: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_query[str(r["query_id"])].append(idx)
        by_family[str(r["evaluation_group_id"])].append(idx)

    for idxs in by_query.values():
        for i in idxs[1:]:
            _union(idxs[0], i)
    for idxs in by_family.values():
        for i in idxs[1:]:
            _union(idxs[0], i)

    roots = [_find(i) for i in range(len(records))]
    comp_map = {root: cid for cid, root in enumerate(sorted(set(roots)))}
    return [comp_map[r] for r in roots]


def joint_query_family_split(
    records: list[dict[str, Any]],
    test_query_ratio: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Protocol C: Attempts simultaneous zero query_id AND zero evaluation_group_id leakage.
    - If >= 2 bipartite connected components exist, partitions connected components cleanly
      without dropping any rows.
    - Otherwise (when candidate pools share cross-query control/corpus patents into 1 giant
      component), constructs a strict disjoint 2D holdout (train_queries x train_groups vs
      test_queries x test_groups) by dropping cross-boundary pairs and transparently reporting
      exact boundary losses.
    """
    if len(records) < 2:
        raise ValueError("Need at least 2 records for joint query+family splitting.")

    comp_ids = _compute_bipartite_components(records)
    num_comps = len(set(comp_ids))

    if num_comps >= 2:
        comp_sizes: dict[int, list[int]] = defaultdict(list)
        for i, cid in enumerate(comp_ids):
            comp_sizes[cid].append(i)
        ordered_comps = sorted(comp_sizes.keys(), key=lambda c: len(comp_sizes[c]))
        test_idx: list[int] = []
        train_idx: list[int] = []
        target_test = max(1, int(round(len(records) * test_query_ratio)))
        for cid in ordered_comps:
            if len(test_idx) < target_test:
                test_idx.extend(comp_sizes[cid])
            else:
                train_idx.extend(comp_sizes[cid])
        if not train_idx or not test_idx:
            # Ensure non-empty split
            last_c = ordered_comps[-1]
            train_idx = [i for cid in ordered_comps[:-1] for i in comp_sizes[cid]]
            test_idx = list(comp_sizes[last_c])
        protocol = "BIPARTITE_CONNECTED_COMPONENTS"
        dropped_idx: list[int] = []
        note = f"Clean {num_comps}-component bipartite split with 0 dropped pairs."
    else:
        rng = random.Random(seed)
        all_queries = sorted({str(r["query_id"]) for r in records})
        if len(all_queries) < 2:
            raise ValueError("Need at least 2 distinct queries for joint 2D holdout.")
        q_shuffled = list(all_queries)
        rng.shuffle(q_shuffled)
        n_test_q = max(1, int(round(len(all_queries) * test_query_ratio)))
        n_test_q = min(n_test_q, len(all_queries) - 1)
        test_queries = set(q_shuffled[:n_test_q])
        train_queries = set(q_shuffled[n_test_q:])

        all_groups = sorted({str(r["evaluation_group_id"]) for r in records})
        g_shuffled = list(all_groups)
        rng.shuffle(g_shuffled)
        # Assign each evaluation_group exclusively to train_groups or test_groups based on majority query side
        q_side_counts: dict[str, tuple[int, int]] = {}
        for g in g_shuffled:
            tr_c = sum(1 for r in records if str(r["evaluation_group_id"]) == g and str(r["query_id"]) in train_queries)
            te_c = sum(1 for r in records if str(r["evaluation_group_id"]) == g and str(r["query_id"]) in test_queries)
            q_side_counts[g] = (tr_c, te_c)

        test_groups = {g for g in g_shuffled if q_side_counts[g][1] > q_side_counts[g][0]}
        train_groups = {g for g in g_shuffled if g not in test_groups}
        # Guarantee at least one group on test side if majority tie fell all to train
        if not test_groups:
            most_test_g = max(g_shuffled, key=lambda g: q_side_counts[g][1])
            test_groups.add(most_test_g)
            train_groups.discard(most_test_g)

        train_idx = []
        test_idx = []
        dropped_idx = []
        for idx, r in enumerate(records):
            q = str(r["query_id"])
            g = str(r["evaluation_group_id"])
            if q in train_queries and g in train_groups:
                train_idx.append(idx)
            elif q in test_queries and g in test_groups:
                test_idx.append(idx)
            else:
                dropped_idx.append(idx)

        protocol = "DISJOINT_2D_HOLDOUT_WITH_BOUNDARY_EXCLUSION"
        note = (
            f"Single dense bipartite component ({num_comps}) prevented full-retention 2D CV; "
            f"enforced strict disjoint 2D holdout by excluding {len(dropped_idx)} cross-boundary pairs "
            "(fallback to separate Protocol A & Protocol B K-Fold CV when full retention is required)."
        )

    # Strict programmatic leakage assertions
    tr_q = {records[i]["query_id"] for i in train_idx}
    te_q = {records[i]["query_id"] for i in test_idx}
    tr_g = {records[i]["evaluation_group_id"] for i in train_idx}
    te_g = {records[i]["evaluation_group_id"] for i in test_idx}
    assert tr_q.isdisjoint(te_q), f"2D split query leakage: {tr_q & te_q}"
    assert tr_g.isdisjoint(te_g), f"2D split family leakage: {tr_g & te_g}"

    return {
        "protocol": protocol,
        "bipartite_components_count": num_comps,
        "train_indices": train_idx,
        "test_indices": test_idx,
        "dropped_cross_boundary_indices": dropped_idx,
        "boundary_note": note,
    }


def partition_dev_and_locked_test_queries(
    records: list[dict[str, Any]],
    locked_test_query_ids: set[str],
) -> dict[str, Any]:
    """
    Guarantees independent final test queries are completely excluded from development,
    hyperparameter tuning, and model selection folds.
    """
    locked = {q.strip() for q in locked_test_query_ids}
    dev_idx = [i for i, r in enumerate(records) if str(r["query_id"]).strip() not in locked]
    test_idx = [i for i, r in enumerate(records) if str(r["query_id"]).strip() in locked]
    dev_queries = {records[i]["query_id"] for i in dev_idx}
    test_queries = {records[i]["query_id"] for i in test_idx}
    assert dev_queries.isdisjoint(test_queries)
    return {
        "dev_indices": dev_idx,
        "locked_test_indices": test_idx,
        "dev_queries_count": len(dev_queries),
        "locked_test_queries_count": len(test_queries),
    }


def fit_transform_tfidf_no_leakage(
    train_texts: list[str],
    test_texts: list[str],
    max_features: int = 50,
) -> tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """
    Fit TfidfVectorizer strictly on train_texts, then transform test_texts.
    Guarantees no test vocabulary or IDF statistics leak into the training representation.
    """
    vectorizer = TfidfVectorizer(max_features=max_features, lowercase=True)
    X_train = vectorizer.fit_transform(train_texts).toarray()
    X_test = vectorizer.transform(test_texts).toarray()
    return X_train, X_test, vectorizer


def lodo_domain_split(
    records: list[dict[str, Any]],
    strict_family_isolation: bool = False,
) -> Generator[tuple[str, list[int], list[int], dict[str, Any]], None, None]:
    """
    Leave-One-Domain-Out (LODO) cross-validation split over `domain_id`.
    When `strict_family_isolation=True`, removes any training record whose `evaluation_group_id`
    overlaps with the held-out domain's validation set and reports dropped indices transparently.
    """
    domains = sorted({str(r["domain_id"]).strip() for r in records if str(r.get("domain_id") or "").strip()})
    if len(domains) < 2:
        raise ValueError(f"Need at least 2 distinct domains for LODO split, found {domains}.")

    for dom in domains:
        val_idx = [i for i, r in enumerate(records) if str(r["domain_id"]).strip() == dom]
        raw_train_idx = [i for i, r in enumerate(records) if str(r["domain_id"]).strip() != dom]
        val_groups = {str(records[i]["evaluation_group_id"]) for i in val_idx}
        raw_train_groups = {str(records[i]["evaluation_group_id"]) for i in raw_train_idx}
        overlap_groups = sorted(raw_train_groups & val_groups)

        if strict_family_isolation:
            train_idx = [i for i in raw_train_idx if str(records[i]["evaluation_group_id"]) not in val_groups]
            dropped_idx = [i for i in raw_train_idx if str(records[i]["evaluation_group_id"]) in val_groups]
            exclusion_reason = "CROSS_DOMAIN_EVALUATION_GROUP_OVERLAP" if dropped_idx else "NONE"
            tr_g_after = {str(records[i]["evaluation_group_id"]) for i in train_idx}
            if not tr_g_after.isdisjoint(val_groups):
                raise RuntimeError(f"Strict LODO family leakage persisted in {dom}: {tr_g_after & val_groups}")
        else:
            train_idx = raw_train_idx
            dropped_idx = []
            exclusion_reason = "NONE"

        tr_q = {str(records[i]["query_id"]) for i in train_idx}
        va_q = {str(records[i]["query_id"]) for i in val_idx}
        if not tr_q.isdisjoint(va_q):
            raise RuntimeError(f"LODO query leakage detected in {dom}: {tr_q & va_q}")

        meta = {
            "held_out_domain": dom,
            "strict_family_isolation": strict_family_isolation,
            "raw_train_count": len(raw_train_idx),
            "overlapping_evaluation_groups_before_drop": overlap_groups,
            "dropped_indices": dropped_idx,
            "dropped_pair_ids": [str(records[i]["pair_id"]) for i in dropped_idx],
            "exclusion_reason": exclusion_reason,
        }
        yield dom, train_idx, val_idx, meta


def _summarize_fold_telemetry(
    records: list[dict[str, Any]],
    protocol_name: str,
    fold_id: str,
    train_idx: list[int],
    val_idx: list[int],
    dropped_idx: list[int],
    exclusion_reason: str,
    ranking_scope_label: str,
    expected_query_size: int = 11,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _class_dist(idxs: list[int]) -> dict[str, int]:
        counts = {"0": 0, "1": 0, "2": 0}
        for i in idxs:
            lbl = str(records[i].get("y_graded", records[i].get("final_ai_label", ""))).strip()
            if lbl in counts:
                counts[lbl] += 1
        return counts

    tr_q = sorted({str(records[i]["query_id"]) for i in train_idx})
    va_q = sorted({str(records[i]["query_id"]) for i in val_idx})
    tr_g = sorted({str(records[i]["evaluation_group_id"]) for i in train_idx})
    va_g = sorted({str(records[i]["evaluation_group_id"]) for i in val_idx})

    va_q_counts: dict[str, int] = defaultdict(int)
    for i in val_idx:
        va_q_counts[str(records[i]["query_id"])] += 1
    full_va_q = sum(1 for c in va_q_counts.values() if c == expected_query_size)
    partial_va_q = sum(1 for c in va_q_counts.values() if c < expected_query_size)

    tr_cd = _class_dist(train_idx)
    va_cd = _class_dist(val_idx)
    tr_has_neg = tr_cd["0"] > 0
    tr_has_pos = (tr_cd["1"] + tr_cd["2"]) > 0

    entry: dict[str, Any] = {
        "protocol_name": protocol_name,
        "fold_id": fold_id,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "dropped_indices": dropped_idx,
        "train_pairs": len(train_idx),
        "val_pairs": len(val_idx),
        "dropped_pairs": len(dropped_idx),
        "dropped_pair_ids": [str(records[i]["pair_id"]) for i in dropped_idx],
        "exclusion_reason": exclusion_reason,
        "train_queries_count": len(tr_q),
        "val_queries_count": len(va_q),
        "train_queries": tr_q,
        "val_queries": va_q,
        "train_evaluation_groups_count": len(tr_g),
        "val_evaluation_groups_count": len(va_g),
        "query_overlap_count": len(set(tr_q) & set(va_q)),
        "evaluation_group_overlap_count": len(set(tr_g) & set(va_g)),
        "train_class_dist": tr_cd,
        "val_class_dist": va_cd,
        "full_val_queries_count": full_va_q,
        "partial_val_queries_count": partial_va_q,
        "trainable_binary": tr_has_neg and tr_has_pos,
        "val_has_both_binary_classes": (va_cd["0"] > 0) and ((va_cd["1"] + va_cd["2"]) > 0),
        "ranking_scope_label": ranking_scope_label,
    }
    if extra:
        entry.update(extra)
    return entry


def build_protocol_folds(
    records: list[dict[str, Any]],
    protocol_name: str,
    expected_query_size: int = 11,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Construct standardized, leakage-audited fold descriptors for all supported protocols:
    - protocol_A: 4-fold query-aware GroupKFold (zero query leakage; full validation queries)
    - protocol_B: 3-fold family-aware GroupKFold (zero family leakage; partial validation queries only)
    - protocol_C: strict 2D joint query+family holdout with boundary exclusion
    - lodo_standard: 7-fold Leave-One-Domain-Out (reports family overlap honestly)
    - lodo_strict_family: 7-fold LODO dropping cross-domain overlapping families from train
    """
    folds: list[dict[str, Any]] = []
    if protocol_name == "protocol_A":
        for fi, (tr, va) in enumerate(query_aware_kfold_split(records, n_splits=4), start=1):
            folds.append(
                _summarize_fold_telemetry(
                    records, protocol_name, f"A_fold_{fi}", tr, va, [], "NONE",
                    "FULL_QUERY_RANKING", expected_query_size=expected_query_size,
                )
            )
    elif protocol_name == "protocol_B":
        for fi, (tr, va) in enumerate(family_aware_kfold_split(records, n_splits=3), start=1):
            folds.append(
                _summarize_fold_telemetry(
                    records, protocol_name, f"B_fold_{fi}", tr, va, [], "NONE",
                    "PARTIAL_QUERY_WITHIN_FOLD_ONLY", expected_query_size=expected_query_size,
                )
            )
    elif protocol_name == "protocol_C":
        j = joint_query_family_split(records, test_query_ratio=0.25, seed=seed)
        dropped = list(j["dropped_cross_boundary_indices"])
        folds.append(
            _summarize_fold_telemetry(
                records, protocol_name, "C_holdout_1",
                list(j["train_indices"]), list(j["test_indices"]), dropped,
                "JOINT_2D_CROSS_BOUNDARY_EXCLUSION" if dropped else "NONE",
                "PARTIAL_QUERY_BOUNDARY_EXCLUDED" if dropped else "FULL_QUERY_RANKING",
                expected_query_size=expected_query_size,
                extra={
                    "bipartite_components_count": j["bipartite_components_count"],
                    "boundary_note": j["boundary_note"],
                },
            )
        )
    elif protocol_name == "lodo_standard":
        for dom, tr, va, meta in lodo_domain_split(records, strict_family_isolation=False):
            folds.append(
                _summarize_fold_telemetry(
                    records, protocol_name, f"LODO_{dom}", tr, va, [], "NONE",
                    "FULL_QUERY_RANKING", expected_query_size=expected_query_size,
                    extra=meta,
                )
            )
    elif protocol_name == "lodo_strict_family":
        for dom, tr, va, meta in lodo_domain_split(records, strict_family_isolation=True):
            folds.append(
                _summarize_fold_telemetry(
                    records, protocol_name, f"LODO_STRICT_{dom}", tr, va,
                    list(meta["dropped_indices"]), str(meta["exclusion_reason"]),
                    "FULL_QUERY_RANKING", expected_query_size=expected_query_size,
                    extra=meta,
                )
            )
    else:
        raise ValueError(f"Unsupported protocol_name: {protocol_name!r}")
    return folds
