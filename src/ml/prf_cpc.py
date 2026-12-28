"""Shared label-independent PRF CPC estimator & fail-closed parity validator (PAT-0800-D01 GATE-1).

Centralizes pseudo-relevance-feedback (PRF) CPC estimation so experiment evaluation
and live inference execute the exact same deterministic, label-independent code path.

Security & Determinism:
- Uses ONLY the user query text and unlabeled Layer-A SQLite FTS5 catalog hits.
- NEVER reads relevance labels, gold evidence, POOL_D manifests, or locked test data.
- Enforces deterministic secondary sort `(-count, prefix)` so frequency ties are
  invariant across Python processes and `PYTHONHASHSEED` values.
- Explicit deterministic fallback (`estimated_cpc_prefixes=""`, `fallback_used=True`)
  when catalog DB is missing/unreadable, no hits match, or no prefix meets `min_freq`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from src.retrieval.catalog_search import DEFAULT_DB_PATH, PatentCatalogSearcher

# Documented parity tolerances:
# - Raw features are computed directly from the same canonical extractor in float64 -> 1e-12 bound.
# - `RerankedPatentItem.ml_score` is intentionally rounded to 6 decimal places for display -> 1e-6 bound.
PARITY_RAW_FEATURE_TOL: float = 1e-12
PARITY_SCORE_TOL: float = 1e-6
PARITY_TOLERANCE_RATIONALE: dict[str, str] = {
    "raw_feature_tol": (
        "1e-12 allows only IEEE-754 double-precision representation noise between "
        "training and live inference canonical feature extraction."
    ),
    "score_tol": (
        "1e-6 accommodates exact 6-decimal rounding applied to RerankedPatentItem.ml_score "
        "(`round(ml_sc, 6)`) while catching any meaningful probability drift."
    ),
}


@dataclass(frozen=True)
class PRFCpcEstimate:
    """Deterministic, label-independent PRF CPC prediction metadata."""

    query_text: str
    catalog_hits_scanned: int
    prefixes: tuple[str, ...]
    estimated_cpc_prefixes: str
    prefix_counts: dict[str, int]
    tie_break_rule: str
    fallback_used: bool
    fallback_reason: Optional[str]
    limit: int
    min_freq: int
    top_n: int
    source: str = "UNLABELED_LAYER_A_SQLITE_FTS5_CATALOG"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prefixes"] = list(self.prefixes)
        return d


def estimate_prf_cpcs_unlabeled(
    query_text: str,
    catalog_searcher: Optional[PatentCatalogSearcher] = None,
    *,
    catalog_db_path: Optional[Path | str] = None,
    limit: int = 15,
    min_freq: int = 2,
    top_n: int = 2,
) -> PRFCpcEstimate:
    """
    Estimate top CPC 4-character subclasses using ONLY unlabeled Layer-A FTS5 metadata hits.

    Guarantees:
    - Zero access to relevance labels, gold evidence, POOL_D, or locked test queries.
    - Deterministic tie-breaking: descending document frequency, then ascending lexicographic prefix.
    - Explicit fallback (`fallback_used=True`, `estimated_cpc_prefixes=""`) when unavailable/empty.
    """
    clean_query = (query_text or "").strip()
    tie_rule = "(-doc_frequency, cpc_prefix_asc)"

    if not clean_query:
        return PRFCpcEstimate(
            query_text="",
            catalog_hits_scanned=0,
            prefixes=(),
            estimated_cpc_prefixes="",
            prefix_counts={},
            tie_break_rule=tie_rule,
            fallback_used=True,
            fallback_reason="EMPTY_QUERY",
            limit=int(limit),
            min_freq=int(min_freq),
            top_n=int(top_n),
        )

    searcher = catalog_searcher
    if searcher is None:
        db_target = Path(catalog_db_path) if catalog_db_path is not None else DEFAULT_DB_PATH
        if not db_target.exists():
            return PRFCpcEstimate(
                query_text=clean_query,
                catalog_hits_scanned=0,
                prefixes=(),
                estimated_cpc_prefixes="",
                prefix_counts={},
                tie_break_rule=tie_rule,
                fallback_used=True,
                fallback_reason="CATALOG_DB_MISSING",
                limit=int(limit),
                min_freq=int(min_freq),
                top_n=int(top_n),
            )
        searcher = PatentCatalogSearcher(db_path=db_target)

    try:
        hits, _ = searcher.search(
            clean_query,
            limit=int(limit),
            enable_turkish_normalization=False,
        )
    except Exception as exc:
        return PRFCpcEstimate(
            query_text=clean_query,
            catalog_hits_scanned=0,
            prefixes=(),
            estimated_cpc_prefixes="",
            prefix_counts={},
            tie_break_rule=tie_rule,
            fallback_used=True,
            fallback_reason=f"CATALOG_SEARCH_ERROR:{type(exc).__name__}",
            limit=int(limit),
            min_freq=int(min_freq),
            top_n=int(top_n),
        )

    if not hits:
        return PRFCpcEstimate(
            query_text=clean_query,
            catalog_hits_scanned=0,
            prefixes=(),
            estimated_cpc_prefixes="",
            prefix_counts={},
            tie_break_rule=tie_rule,
            fallback_used=True,
            fallback_reason="ZERO_CATALOG_HITS",
            limit=int(limit),
            min_freq=int(min_freq),
            top_n=int(top_n),
        )

    counter: Counter[str] = Counter()
    for hit in hits:
        seen_in_doc: set[str] = set()
        for code in hit.cpc_codes or []:
            clean_code = str(code).replace("/", "").replace(" ", "").upper()
            if len(clean_code) >= 4:
                seen_in_doc.add(clean_code[:4])
        for prefix in sorted(seen_in_doc):
            counter[prefix] += 1

    # Deterministic primary+secondary sort: highest doc frequency, then ASCII prefix ascending
    ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = tuple(p for p, cnt in ordered if cnt >= int(min_freq))[: int(top_n)]
    top_counts = {p: int(cnt) for p, cnt in ordered[:6]}

    if not chosen:
        return PRFCpcEstimate(
            query_text=clean_query,
            catalog_hits_scanned=len(hits),
            prefixes=(),
            estimated_cpc_prefixes="",
            prefix_counts=top_counts,
            tie_break_rule=tie_rule,
            fallback_used=True,
            fallback_reason="NO_PREFIX_MET_MIN_FREQ",
            limit=int(limit),
            min_freq=int(min_freq),
            top_n=int(top_n),
        )

    return PRFCpcEstimate(
        query_text=clean_query,
        catalog_hits_scanned=len(hits),
        prefixes=chosen,
        estimated_cpc_prefixes=",".join(chosen),
        prefix_counts=top_counts,
        tie_break_rule=tie_rule,
        fallback_used=False,
        fallback_reason=None,
        limit=int(limit),
        min_freq=int(min_freq),
        top_n=int(top_n),
    )


def verify_train_inference_parity_fail_closed(
    *,
    expected_pair_ids: Sequence[str],
    actual_pair_ids: Sequence[str],
    feature_abs_diffs: Iterable[float],
    score_abs_diffs: Iterable[float],
    rank_mismatches: int,
    raw_feature_tol: float = PARITY_RAW_FEATURE_TOL,
    score_tol: float = PARITY_SCORE_TOL,
) -> dict[str, Any]:
    """
    Fail-closed validator for end-to-end training vs inference parity.

    Returns status="PASS" ONLY when:
    - expected_pair_ids is non-empty and matches actual_pair_ids as an exact set (no missing/extra/dup).
    - feature_abs_diffs and score_abs_diffs are non-empty and contain strictly finite values.
    - max raw feature diff <= raw_feature_tol and max score diff <= score_tol.
    - rank_mismatches == 0.
    """
    failures: list[str] = []

    exp_list = [str(p) for p in expected_pair_ids]
    act_list = [str(p) for p in actual_pair_ids]
    exp_set = set(exp_list)
    act_set = set(act_list)

    if len(exp_list) == 0:
        failures.append("EMPTY_EXPECTED_PAIR_IDS")
    if len(act_list) == 0:
        failures.append("EMPTY_ACTUAL_PAIR_IDS")
    if len(exp_list) != len(exp_set):
        failures.append("DUPLICATE_EXPECTED_PAIR_IDS")
    if len(act_list) != len(act_set):
        failures.append("DUPLICATE_ACTUAL_PAIR_IDS")

    missing = sorted(exp_set - act_set)
    extra = sorted(act_set - exp_set)
    if missing:
        failures.append(f"MISSING_PAIR_IDS:{len(missing)}")
    if extra:
        failures.append(f"EXTRA_PAIR_IDS:{len(extra)}")

    f_diffs = [float(v) for v in feature_abs_diffs]
    s_diffs = [float(v) for v in score_abs_diffs]

    if not f_diffs:
        failures.append("EMPTY_FEATURE_DIFFS")
        max_f: Optional[float] = None
    elif not all(math.isfinite(v) and v >= 0.0 for v in f_diffs):
        failures.append("NON_FINITE_OR_NEGATIVE_FEATURE_DIFF")
        max_f = None
    else:
        max_f = float(np.max(f_diffs))
        if max_f > float(raw_feature_tol):
            failures.append(f"FEATURE_DIFF_EXCEEDS_TOL:{max_f:.3e}>{raw_feature_tol:.3e}")

    if not s_diffs:
        failures.append("EMPTY_SCORE_DIFFS")
        max_s: Optional[float] = None
    elif not all(math.isfinite(v) and v >= 0.0 for v in s_diffs):
        failures.append("NON_FINITE_OR_NEGATIVE_SCORE_DIFF")
        max_s = None
    else:
        max_s = float(np.max(s_diffs))
        if max_s > float(score_tol):
            failures.append(f"SCORE_DIFF_EXCEEDS_TOL:{max_s:.3e}>{score_tol:.3e}")

    if not isinstance(rank_mismatches, int) or rank_mismatches < 0:
        failures.append("INVALID_RANK_MISMATCH_COUNT")
    elif rank_mismatches != 0:
        failures.append(f"RANK_MISMATCHES:{rank_mismatches}")

    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "expected_count": len(exp_list),
        "actual_count": len(act_list),
        "missing_pair_ids": missing,
        "extra_pair_ids": extra,
        "feature_diff_observations": len(f_diffs),
        "score_diff_observations": len(s_diffs),
        "max_raw_feature_abs_diff": max_f,
        "max_score_abs_diff": max_s,
        "raw_feature_tol": float(raw_feature_tol),
        "score_tol": float(score_tol),
        "tolerance_rationale": dict(PARITY_TOLERANCE_RATIONALE),
        "rank_mismatches": rank_mismatches,
    }
