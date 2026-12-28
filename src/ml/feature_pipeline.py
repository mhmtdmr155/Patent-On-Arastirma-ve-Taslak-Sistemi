"""
Label-Independent Feature Engineering & Analysis Pipeline (PAT-0710-AI-D01 / GATE-2).

Enforces strict leakage prevention:
- Computes BM25 scores and selects `best_passage_text` solely from the fixed, unlabeled
  BM25 retrieval index and query text — NEVER from annotation `evidence_chunk_id`,
  quotes, rationale, confidence, review_status, or labels.
- Strips all annotation metadata and identity/grouping IDs from feature vectors.
- Fits corpus word-count baseline and z-score standardization statistics strictly on each
  training fold via `FoldFeatureTransformer`.
- Provides programmatic label-mutation invariance verification and descriptive statistics.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr

from src.ml.ai_dataset import FORBIDDEN_ANNOTATION_FEATURE_FIELDS
from src.ml.features import GENERAL_FEATURE_NAMES, GeneralFeatureExtractor
from src.ml.readiness import TRUSTED_LOCKED_TEST_QUERY_IDS
from src.retrieval.tokenizer import tokenize

FEATURE_SCHEMA_VERSION = "GENERAL_8F_V1"

FORBIDDEN_IDENTITY_FIELDS: frozenset[str] = frozenset(
    {
        "pair_id",
        "query_id",
        "publication_number",
        "family_id",
        "evaluation_group_id",
        "domain_id",
        "patent_domain",
    }
)

FEATURE_SPEC: list[dict[str, Any]] = [
    {
        "name": "bm25_score_raw",
        "formula": "max(0, max_{c in chunks(P)} BM25Okapi(Q, c))",
        "method": "Max-pooled passage BM25Okapi score across all non-quarantined chunks of patent P (even outside Top-K).",
        "data_source": "GENERAL_V3 unlabeled BM25Okapi index + query_text",
        "expected_range": "[0, +inf)",
        "missing_policy": "0.0 when no positive/finite chunk hit exists.",
        "normalization": "None in raw view; z-score fitted strictly on train fold when standardized.",
        "target_leakage_risk": "LOW (strictly unlabeled retrieval index; never reads annotations).",
        "tr_en_status": "EN validated; TR requires glossary expansion (not yet TR-ground-truth validated).",
    },
    {
        "name": "bm25_score_query_norm",
        "formula": "clip(bm25_score_raw / max(max_corpus_bm25(Q), bm25_score_raw, 1e-6), 0, 1)",
        "method": "Per-query normalization against the maximum corpus BM25 score for Q (split-invariant, inference-identical).",
        "data_source": "GENERAL_V3 unlabeled BM25Okapi index + query_text",
        "expected_range": "[0, 1]",
        "missing_policy": "0.0 when bm25_score_raw == 0.",
        "normalization": "Bounded [0, 1] per query; optional train-fold z-score.",
        "target_leakage_risk": "LOW (max_corpus_bm25(Q) uses unlabeled corpus only).",
        "tr_en_status": "EN validated; TR depends on glossary-expanded query matching.",
    },
    {
        "name": "title_token_overlap",
        "formula": "|T(Q) ∩ T(Title(P))| / max(|T(Q)|, 1)",
        "method": "Fraction of unique stopword-filtered query tokens present in patent title.",
        "data_source": "patent_metadata.title + query_text",
        "expected_range": "[0, 1]",
        "missing_policy": "0.0 if title missing/empty.",
        "normalization": "Query token length ratio; optional train-fold z-score.",
        "target_leakage_risk": "NONE (pure lexical overlap).",
        "tr_en_status": "EN validated; TR supported structurally via Unicode NFC + optional glossary.",
    },
    {
        "name": "abstract_token_overlap",
        "formula": "|T(Q) ∩ T(Abstract(P))| / max(|T(Q)|, 1)",
        "method": "Fraction of unique stopword-filtered query tokens present in patent abstract.",
        "data_source": "patent_metadata.abstract + query_text",
        "expected_range": "[0, 1]",
        "missing_policy": "0.0 if abstract missing/empty.",
        "normalization": "Query token length ratio; optional train-fold z-score.",
        "target_leakage_risk": "NONE (pure lexical overlap).",
        "tr_en_status": "EN validated; TR supported structurally via Unicode NFC + optional glossary.",
    },
    {
        "name": "best_passage_overlap",
        "formula": "|T(Q) ∩ T(BestBM25Passage(Q, P))| / max(|T(Q)|, 1)",
        "method": "Fraction of unique query tokens in the top BM25-scoring chunk of patent P (retrieval-only selection).",
        "data_source": "GENERAL_V3 chunk selected strictly by BM25Okapi(Q, c) — NEVER annotation evidence_chunk_id.",
        "expected_range": "[0, 1]",
        "missing_policy": "0.0 when patent has no positive BM25 chunk match.",
        "normalization": "Query token length ratio; optional train-fold z-score.",
        "target_leakage_risk": "NONE after PAT-0710-AI-D01 decoupling from evidence_chunk_id.",
        "tr_en_status": "EN validated; TR depends on glossary-expanded query matching.",
    },
    {
        "name": "technical_term_coverage",
        "formula": "|T(Q) ∩ (T(Title) ∪ T(Abstract) ∪ T(BestBM25Passage))| / max(|T(Q)|, 1)",
        "method": "Combined coverage of unique query tokens across title, abstract, and best retrieval passage.",
        "data_source": "patent_metadata (title, abstract) + BM25-selected chunk text",
        "expected_range": "[0, 1]",
        "missing_policy": "0.0 if all three fields empty.",
        "normalization": "Query token length ratio; optional train-fold z-score.",
        "target_leakage_risk": "NONE (strictly independent of annotations).",
        "tr_en_status": "EN validated; TR supported structurally via Unicode NFC + optional glossary.",
    },
    {
        "name": "query_cpc_alignment",
        "formula": "matched_target_prefixes / |target_prefixes(Q)|",
        "method": "Hierarchical prefix match between query's target_cpc_prefixes and patent's cpc_codes (pc.startswith(tgt) or tgt.startswith(pc[:4])).",
        "data_source": "query_metadata.target_cpc_prefixes + patent_metadata.cpc_codes",
        "expected_range": "[0, 1]",
        "missing_policy": "0.0 neutrally when query has no target CPC hints or patent has no CPC codes.",
        "normalization": "Target prefix count ratio; optional train-fold z-score.",
        "target_leakage_risk": "LOW-MODERATE (query CPC hints are static pre-label query metadata; never uses patent_domain).",
        "tr_en_status": "Language-agnostic (CPC symbols are international).",
    },
    {
        "name": "patent_length_norm",
        "formula": "(word_count(Abstract(P)) + word_count(Description(P))) / avg_train_corpus_word_count",
        "method": "Patent document length divided by mean unique-patent word count computed strictly on the training fold.",
        "data_source": "patent_metadata (abstract, description) + train-fold mean baseline",
        "expected_range": "[0, +inf)",
        "missing_policy": "0.0 if abstract and description are empty (avg baseline fallback=5000.0 if train empty).",
        "normalization": "Train-fold mean ratio; optional train-fold z-score.",
        "target_leakage_risk": "LOW (baseline fit strictly inside each training fold; note HTML snippets are systematically shorter than HUPD full texts).",
        "tr_en_status": "Language-agnostic (word-count ratio).",
    },
]


def compute_independent_retrieval_signals(
    dev_records: Sequence[dict[str, Any]],
    dev_queries: dict[str, dict[str, Any]],
    bm25_engine: Any,
    locked_test_query_ids: Optional[frozenset[str] | set[str]] = None,
    normalize_turkish: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Compute label-independent BM25 score, per-query max corpus score, and best retrieval passage
    for every allowed development pair using the fixed unlabeled BM25 index.

    Explicitly rejects any locked final test query_id.
    """
    locked = (
        frozenset(locked_test_query_ids)
        if locked_test_query_ids is not None
        else frozenset(TRUSTED_LOCKED_TEST_QUERY_IDS)
    )

    for qid in dev_queries:
        if qid in locked:
            raise ValueError(f"LOCKED FINAL TEST VIOLATION: query_id={qid} cannot be scored by BM25.")
    for rec in dev_records:
        qid = str(rec.get("query_id") or "").strip()
        if qid in locked:
            raise ValueError(f"LOCKED FINAL TEST VIOLATION: pair {rec.get('pair_id')} belongs to locked query {qid}.")

    # Group chunk indices by publication_number once (deterministic order)
    pub_chunk_indices: dict[str, list[int]] = {}
    for idx, ch in enumerate(bm25_engine.chunks):
        pub = str(ch.get("publication_number") or "").strip().upper()
        if pub:
            pub_chunk_indices.setdefault(pub, []).append(idx)

    # Compute BM25 vector ONCE per unique dev query
    q_scores_cache: dict[str, tuple[Any, float]] = {}
    for qid in sorted({str(r["query_id"]) for r in dev_records}):
        q_obj = dev_queries[qid]
        q_text = str(q_obj.get("query_text") or "")
        if normalize_turkish:
            from src.retrieval.catalog_search import normalize_turkish_technical_query

            norm_info = normalize_turkish_technical_query(q_text)
            if norm_info.get("is_expanded"):
                q_text = str(norm_info["expanded_query"])
        q_tokens = tokenize(q_text, remove_stopwords=True)
        if not q_tokens:
            q_scores_cache[qid] = (None, 0.0)
            continue
        scores = bm25_engine.bm25.get_scores(q_tokens)
        finite_pos = [float(s) for s in scores if math.isfinite(float(s)) and float(s) > 0.0]
        max_corpus_sc = max(finite_pos) if finite_pos else 0.0
        q_scores_cache[qid] = (scores, max_corpus_sc)

    signals: dict[str, dict[str, Any]] = {}
    for rec in dev_records:
        pid = str(rec["pair_id"])
        qid = str(rec["query_id"])
        pub = str(rec["publication_number"]).strip().upper()
        scores, max_corpus_sc = q_scores_cache[qid]

        best_sc = 0.0
        best_chunk_text: Optional[str] = None
        best_chunk_id = ""
        best_section = ""

        if scores is not None:
            for ci in pub_chunk_indices.get(pub, []):
                sc = float(scores[ci])
                if math.isfinite(sc) and sc > best_sc:
                    best_sc = sc
                    ch = bm25_engine.chunks[ci]
                    best_chunk_text = str(ch.get("text") or "")
                    best_chunk_id = str(ch.get("chunk_id") or "")
                    best_section = str(ch.get("section") or "")

        signals[pid] = {
            "raw_bm25_score": round(best_sc, 4),
            "max_query_bm25_score": round(max_corpus_sc, 4),
            "best_passage_text": best_chunk_text,
            "retrieval_best_chunk_id": best_chunk_id,
            "retrieval_best_section": best_section,
        }

    return signals


def build_clean_feature_inputs(
    records: Sequence[dict[str, Any]],
    retrieval_signals: dict[str, dict[str, Any]],
    dev_queries: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Construct minimal, annotation-free feature input dicts.
    Programmatically rejects any forbidden annotation field.
    """
    clean_inputs: list[dict[str, Any]] = []
    for rec in records:
        pid = str(rec["pair_id"])
        qid = str(rec["query_id"])
        pub = str(rec["publication_number"]).strip().upper()
        if pid not in retrieval_signals:
            raise KeyError(f"Missing independent retrieval signal for pair_id={pid}")
        if qid not in dev_queries:
            raise KeyError(f"Missing dev query metadata for query_id={qid}")

        sig = retrieval_signals[pid]
        q_obj = dev_queries[qid]
        item = {
            "pair_id": pid,
            "query_id": qid,
            "publication_number": pub,
            "query_text": str(q_obj.get("query_text") or ""),
            "target_cpc_prefixes": q_obj.get("target_cpc_prefixes"),
            "raw_bm25_score": float(sig["raw_bm25_score"]),
            "max_query_bm25_score": float(sig["max_query_bm25_score"]),
            "best_passage_text": sig["best_passage_text"],
        }
        forbidden_hit = set(item.keys()) & FORBIDDEN_ANNOTATION_FEATURE_FIELDS
        if forbidden_hit:
            raise RuntimeError(f"Annotation leakage detected in feature input for {pid}: {sorted(forbidden_hit)}")
        clean_inputs.append(item)
    return clean_inputs


def extract_canonical_features(
    extractor: GeneralFeatureExtractor,
    *,
    query_text: str,
    patent_record: dict[str, Any],
    raw_bm25_score: float,
    max_query_bm25_score: float,
    best_passage_text: Optional[str],
    query_target_cpcs: Any = None,
    normalize_turkish: bool = False,
) -> tuple[dict[str, float], list[float]]:
    """
    Single shared feature extraction contract for BOTH training (`FoldFeatureTransformer`)
    and live inference (`ExperimentalMLReranker`), guaranteeing bit-identical parity in
    tokenization, BM25 score rounding, CPC matching, patent length ratio, and column order.
    """
    fdict = extractor.extract_features_for_pair(
        query_text=str(query_text or ""),
        patent_record=patent_record,
        raw_bm25_score=round(float(raw_bm25_score or 0.0), 4),
        max_query_bm25_score=round(float(max_query_bm25_score or 0.0), 4),
        best_passage_text=best_passage_text,
        query_target_cpcs=query_target_cpcs,
        normalize_turkish=normalize_turkish,
    )
    return fdict, extractor.to_vector(fdict)


class FoldFeatureTransformer:
    """
    Leakage-free wrapper around `GeneralFeatureExtractor` that fits corpus word count
    and z-score mean/std strictly on training fold records.
    """

    def __init__(self, feature_names: Optional[Sequence[str]] = None, normalize_turkish: bool = False):
        names = list(feature_names) if feature_names is not None else list(GENERAL_FEATURE_NAMES)
        invalid = [n for n in names if n not in GENERAL_FEATURE_NAMES]
        if not names or invalid:
            raise ValueError(f"Invalid feature_names={names}; disallowed={invalid}")
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate feature names in feature_names={names}")
        if any(n in FORBIDDEN_ANNOTATION_FEATURE_FIELDS or n in FORBIDDEN_IDENTITY_FIELDS for n in names):
            raise ValueError(f"Forbidden field requested in feature_names={names}")
        self.feature_names: list[str] = names
        self.normalize_turkish: bool = bool(normalize_turkish)
        self.extractor: Optional[GeneralFeatureExtractor] = None
        self._col_indices: list[int] = [GENERAL_FEATURE_NAMES.index(n) for n in self.feature_names]

    def fit(
        self,
        train_clean_inputs: Sequence[dict[str, Any]],
        patent_lookup: dict[str, dict[str, Any]],
    ) -> "FoldFeatureTransformer":
        for item in train_clean_inputs:
            leak = set(item.keys()) & FORBIDDEN_ANNOTATION_FEATURE_FIELDS
            if leak:
                raise ValueError(f"Forbidden annotation fields passed to FoldFeatureTransformer.fit(): {sorted(leak)}")
        ext = GeneralFeatureExtractor(normalize_turkish=self.normalize_turkish)
        ext.fit(
            train_clean_inputs,
            patent_lookup=patent_lookup,
            allow_legacy_evidence_chunk_id=False,
        )
        self.extractor = ext
        return self

    def transform(
        self,
        clean_inputs: Sequence[dict[str, Any]],
        patent_lookup: dict[str, dict[str, Any]],
        standardize: bool = False,
        expected_feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        if self.extractor is None or not self.extractor.is_fitted:
            raise RuntimeError("FoldFeatureTransformer must be fitted on training data before transform().")
        if expected_feature_names is not None and list(expected_feature_names) != self.feature_names:
            raise ValueError(
                f"Feature order mismatch: expected={list(expected_feature_names)}, actual={self.feature_names}"
            )
        if not clean_inputs:
            return np.zeros((0, len(self.feature_names)), dtype=np.float64)

        rows: list[list[float]] = []
        for item in clean_inputs:
            leak = set(item.keys()) & FORBIDDEN_ANNOTATION_FEATURE_FIELDS
            if leak:
                raise ValueError(
                    f"Forbidden annotation fields passed to FoldFeatureTransformer.transform(): {sorted(leak)}"
                )
            pub = str(item.get("publication_number") or "").strip().upper()
            p_obj = patent_lookup.get(pub, {})
            _, vec = extract_canonical_features(
                self.extractor,
                query_text=str(item.get("query_text") or ""),
                patent_record=p_obj,
                raw_bm25_score=float(item.get("raw_bm25_score") or 0.0),
                max_query_bm25_score=float(item.get("max_query_bm25_score") or 0.0),
                best_passage_text=item.get("best_passage_text"),
                query_target_cpcs=item.get("target_cpc_prefixes"),
                normalize_turkish=self.normalize_turkish,
            )
            rows.append(vec)

        mat_full = np.asarray(rows, dtype=np.float64)
        if standardize:
            mat_full = self.extractor.transform_standardized(mat_full)

        mat = mat_full[:, self._col_indices]
        if not np.all(np.isfinite(mat)):
            raise ValueError("Non-finite (NaN/Inf) value detected in transformed feature matrix.")
        return mat

    def to_serializable_state(self) -> dict[str, Any]:
        if self.extractor is None or not self.extractor.is_fitted:
            raise RuntimeError("Cannot serialize unfitted FoldFeatureTransformer.")
        return {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(self.feature_names),
            "normalize_turkish": self.normalize_turkish,
            "avg_corpus_word_count": float(self.extractor.avg_corpus_word_count),
            "feature_means_full_8": (
                [float(v) for v in self.extractor.feature_means_]
                if self.extractor.feature_means_ is not None
                else []
            ),
            "feature_stds_full_8": (
                [float(v) for v in self.extractor.feature_stds_]
                if self.extractor.feature_stds_ is not None
                else []
            ),
        }


def verify_feature_label_invariance(
    records: Sequence[dict[str, Any]],
    retrieval_signals: dict[str, dict[str, Any]],
    dev_queries: dict[str, dict[str, Any]],
    patent_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Mutates all labels and injects scrambled annotation metadata into a synthetic copy,
    then asserts that both raw and standardized feature matrices remain bit-for-bit identical.
    """
    clean_orig = build_clean_feature_inputs(records, retrieval_signals, dev_queries)
    ft_orig = FoldFeatureTransformer().fit(clean_orig, patent_lookup)
    X_raw_orig = ft_orig.transform(clean_orig, patent_lookup, standardize=False)
    X_std_orig = ft_orig.transform(clean_orig, patent_lookup, standardize=True)

    mutated_records = copy.deepcopy(list(records))
    for i, r in enumerate(mutated_records):
        r["y_graded"] = 2 - int(r["y_graded"])
        r["y_binary"] = 1 - int(r["y_binary"])
        # Inject scrambled forbidden annotation metadata on record dict (must be completely ignored)
        r["evidence_chunk_id"] = f"SCRAMBLED_CHUNK_{i}"
        r["verbatim_quote"] = "SCRAMBLED_QUOTE_TEXT"
        r["rationale"] = "SCRAMBLED_RATIONALE"
        r["confidence_level"] = "LOW" if i % 2 == 0 else "HIGH"
        r["review_status"] = "HIGH_REVIEW_REQUIRED"
        r["final_ai_label"] = str(r["y_graded"])
        r["label"] = str(r["y_graded"])
        r["annotation_source"] = "MUTATED_TEST"
        r["human_verified"] = True

    clean_mut = build_clean_feature_inputs(mutated_records, retrieval_signals, dev_queries)
    ft_mut = FoldFeatureTransformer().fit(clean_mut, patent_lookup)
    X_raw_mut = ft_mut.transform(clean_mut, patent_lookup, standardize=False)
    X_std_mut = ft_mut.transform(clean_mut, patent_lookup, standardize=True)

    raw_equal = bool(np.array_equal(X_raw_orig, X_raw_mut))
    std_equal = bool(np.array_equal(X_std_orig, X_std_mut))
    max_raw_diff = float(np.max(np.abs(X_raw_orig - X_raw_mut))) if X_raw_orig.size else 0.0
    max_std_diff = float(np.max(np.abs(X_std_orig - X_std_mut))) if X_std_orig.size else 0.0

    if not (raw_equal and std_equal):
        raise RuntimeError(
            f"FEATURE LABEL INVARIANCE FAILED: raw_equal={raw_equal} (diff={max_raw_diff}), "
            f"std_equal={std_equal} (diff={max_std_diff})"
        )

    return {
        "passed": True,
        "rows_checked": int(X_raw_orig.shape[0]),
        "features_checked": int(X_raw_orig.shape[1]),
        "raw_matrix_bit_equal": raw_equal,
        "standardized_matrix_bit_equal": std_equal,
        "max_raw_abs_diff": max_raw_diff,
        "max_std_abs_diff": max_std_diff,
        "forbidden_fields_isolated_count": len(FORBIDDEN_ANNOTATION_FEATURE_FIELDS),
    }


def compute_feature_analysis(
    X_raw: np.ndarray,
    y_graded: Sequence[int],
    feature_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """
    Descriptive feature diagnostics strictly for scientific interpretation (NOT feature selection).
    """
    names = list(feature_names) if feature_names is not None else list(GENERAL_FEATURE_NAMES)
    mat = np.asarray(X_raw, dtype=np.float64)
    y = np.asarray(y_graded, dtype=int)
    n_rows, n_cols = mat.shape

    per_feature: list[dict[str, Any]] = []
    near_zero_var: list[str] = []

    for j, name in enumerate(names):
        col = mat[:, j]
        finite_mask = np.isfinite(col)
        missing_count = int(np.sum(~finite_mask))
        valid = col[finite_mask]
        std_val = float(np.std(valid)) if valid.size else 0.0
        zero_ratio = float(np.mean(valid == 0.0)) if valid.size else 0.0
        is_nzv = std_val < 1e-6
        if is_nzv:
            near_zero_var.append(name)

        by_class: dict[str, dict[str, Any]] = {}
        for cls in (0, 1, 2):
            cls_vals = col[(y == cls) & finite_mask]
            if cls_vals.size > 0:
                by_class[str(cls)] = {
                    "count": int(cls_vals.size),
                    "min": round(float(np.min(cls_vals)), 4),
                    "q25": round(float(np.percentile(cls_vals, 25)), 4),
                    "median": round(float(np.median(cls_vals)), 4),
                    "mean": round(float(np.mean(cls_vals)), 4),
                    "q75": round(float(np.percentile(cls_vals, 75)), 4),
                    "max": round(float(np.max(cls_vals)), 4),
                    "std": round(float(np.std(cls_vals)), 4),
                }
            else:
                by_class[str(cls)] = {"count": 0}

        per_feature.append(
            {
                "feature": name,
                "n": int(valid.size),
                "missing_count": missing_count,
                "min": round(float(np.min(valid)), 4) if valid.size else None,
                "max": round(float(np.max(valid)), 4) if valid.size else None,
                "mean": round(float(np.mean(valid)), 4) if valid.size else None,
                "median": round(float(np.median(valid)), 4) if valid.size else None,
                "std": round(std_val, 4),
                "zero_ratio": round(zero_ratio, 4),
                "near_zero_variance": is_nzv,
                "by_class": by_class,
            }
        )

    # Pearson & Spearman correlation matrices
    pearson_mat: dict[str, dict[str, float]] = {}
    spearman_mat: dict[str, dict[str, float]] = {}
    high_corr_pairs: list[dict[str, Any]] = []

    p_corr = np.corrcoef(mat, rowvar=False) if n_cols > 1 else np.array([[1.0]])
    s_corr_res = spearmanr(mat, axis=0)
    s_corr = np.asarray(s_corr_res.statistic, dtype=np.float64)
    if s_corr.ndim == 0:
        s_corr = np.array([[float(s_corr)]])

    for i, ni in enumerate(names):
        pearson_mat[ni] = {}
        spearman_mat[ni] = {}
        for j, nj in enumerate(names):
            pv = float(p_corr[i, j]) if math.isfinite(float(p_corr[i, j])) else 0.0
            sv = float(s_corr[i, j]) if math.isfinite(float(s_corr[i, j])) else 0.0
            pearson_mat[ni][nj] = round(pv, 4)
            spearman_mat[ni][nj] = round(sv, 4)
            if j > i and abs(pv) >= 0.7:
                high_corr_pairs.append(
                    {
                        "feature_a": ni,
                        "feature_b": nj,
                        "pearson_r": round(pv, 4),
                        "spearman_rho": round(sv, 4),
                    }
                )

    high_corr_pairs.sort(key=lambda d: -abs(d["pearson_r"]))

    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "n_rows": int(n_rows),
        "n_features": int(n_cols),
        "note": (
            "Descriptive analysis computed strictly for scientific interpretation and multicollinearity awareness. "
            "Not used for feature selection prior to cross-validation."
        ),
        "near_zero_variance_features": near_zero_var,
        "per_feature_stats": per_feature,
        "pearson_correlation": pearson_mat,
        "spearman_correlation": spearman_mat,
        "high_correlation_pairs_abs_ge_0_7": high_corr_pairs,
    }
