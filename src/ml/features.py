"""
Numerical Feature Extraction Module for Patent Relevance Reranking (PAT-0407 / PAT-0700-D01).

Provides:
1. GeneralFeatureExtractor (PAT-0700-D01): Domain-agnostic 8-feature extractor with zero
   irrigation/CPC hardcoding, query-aware CPC hierarchical alignment, technical term coverage,
   and train-fold-only fitting for corpus word count baseline and z-score standardization.
2. Legacy FeatureExtractor (PAT-0407): Preserved backward-compatible 7-feature extractor for
   existing V1 regression unit tests.
"""

import math
from typing import Any, Optional, Sequence
import numpy as np
from src.retrieval.tokenizer import tokenize

# Legacy V1 pilot constant (preserved only for backward-compatibility with legacy unit tests)
TARGET_DOMAIN_CPCS = {"A01G25", "G01N33", "G01N27", "A01G", "G01N"}
FEATURE_NAMES = [
    "bm25_score_raw",
    "bm25_score_query_norm",
    "title_token_overlap",
    "abstract_token_overlap",
    "best_passage_overlap",
    "cpc_domain_match",
    "patent_word_count_norm",
]

# PAT-0700-D01 General-Purpose Domain-Agnostic Feature Set (Zero Fixed Domain Bias)
GENERAL_FEATURE_NAMES = [
    "bm25_score_raw",
    "bm25_score_query_norm",
    "title_token_overlap",
    "abstract_token_overlap",
    "best_passage_overlap",
    "technical_term_coverage",
    "query_cpc_alignment",
    "patent_length_norm",
]


def _parse_cpc_prefixes(raw_prefixes: Any) -> list[str]:
    if not raw_prefixes:
        return []
    if isinstance(raw_prefixes, str):
        items = [p.strip() for p in raw_prefixes.split(",") if p.strip()]
    elif isinstance(raw_prefixes, (list, tuple, set)):
        items = [str(p).strip() for p in raw_prefixes if str(p).strip()]
    else:
        return []
    return [p.replace("/", "").replace(" ", "").upper() for p in items]


class GeneralFeatureExtractor:
    """
    Domain-agnostic, leakage-free feature extractor for multi-domain patent relevance reranking.
    - Contains ZERO hardcoded domain CPCs (eliminates agricultural/irrigation bias).
    - Fits avg_corpus_word_count and optional standardization mean/std strictly on training fold records.
    - Never inspects human_relevance_label, reviewer_id, or review_status.
    """

    def __init__(self, avg_corpus_word_count: Optional[float] = None, normalize_turkish: bool = False):
        self.avg_corpus_word_count: float = max(float(avg_corpus_word_count or 1.0), 1.0)
        self.is_fitted: bool = avg_corpus_word_count is not None
        self.normalize_turkish: bool = bool(normalize_turkish)
        self.feature_means_: Optional[np.ndarray] = None
        self.feature_stds_: Optional[np.ndarray] = None

    @staticmethod
    def _compute_patent_word_count(patent_record: dict[str, Any]) -> int:
        abstract_text = str(patent_record.get("abstract") or "")
        desc_text = str(patent_record.get("description") or patent_record.get("description_text") or "")
        return len(desc_text.split()) + len(abstract_text.split())

    def fit(
        self,
        train_pairs: Sequence[dict[str, Any]],
        patent_lookup: dict[str, dict[str, Any]],
        query_lookup: Optional[dict[str, dict[str, Any]]] = None,
        chunk_lookup: Optional[dict[str, dict[str, Any]]] = None,
        allow_legacy_evidence_chunk_id: bool = True,
    ) -> "GeneralFeatureExtractor":
        """Fits corpus average word count and feature mean/std strictly on training pairs."""
        if not allow_legacy_evidence_chunk_id:
            for pair in train_pairs:
                if "evidence_chunk_id" in pair:
                    raise ValueError(
                        "evidence_chunk_id is forbidden in ML feature extraction when "
                        "allow_legacy_evidence_chunk_id=False; use retrieval-selected best_passage_text."
                    )
        seen_pubs: set[str] = set()
        word_counts: list[int] = []
        for pair in train_pairs:
            pub = str(pair.get("publication_number") or "").strip().upper()
            if pub and pub not in seen_pubs and pub in patent_lookup:
                seen_pubs.add(pub)
                word_counts.append(self._compute_patent_word_count(patent_lookup[pub]))

        mean_wc = float(np.mean(word_counts)) if word_counts else 5000.0
        self.avg_corpus_word_count = max(mean_wc, 1.0)
        self.is_fitted = True

        if train_pairs:
            max_bm25_by_q: dict[str, float] = {}
            for pair in train_pairs:
                qid = str(pair.get("query_id") or "")
                sc = max(float(pair.get("raw_bm25_score", pair.get("bm25_score", 0.0)) or 0.0), 0.0)
                if sc > max_bm25_by_q.get(qid, 0.0):
                    max_bm25_by_q[qid] = sc

            vecs = []
            for pair in train_pairs:
                qid = str(pair.get("query_id") or "")
                pub = str(pair.get("publication_number") or "").strip().upper()
                q_obj = (query_lookup or {}).get(qid, {})
                p_obj = patent_lookup.get(pub, {})
                if "best_passage_text" in pair:
                    passage_txt = pair.get("best_passage_text")
                elif allow_legacy_evidence_chunk_id:
                    ev_id = str(pair.get("evidence_chunk_id") or "")
                    passage_txt = (chunk_lookup or {}).get(ev_id, {}).get("text") if ev_id else None
                else:
                    passage_txt = None
                raw_sc = float(pair.get("raw_bm25_score", pair.get("bm25_score", 0.0)) or 0.0)
                max_q_sc = float(
                    pair.get("max_query_bm25_score")
                    if pair.get("max_query_bm25_score") is not None
                    else max_bm25_by_q.get(qid, 0.0)
                )
                target_cpcs = (
                    pair.get("target_cpc_prefixes")
                    if pair.get("target_cpc_prefixes") is not None
                    else q_obj.get("target_cpc_prefixes")
                )
                fdict = self.extract_features_for_pair(
                    query_text=str(pair.get("query_text") or q_obj.get("query_text") or ""),
                    patent_record=p_obj,
                    raw_bm25_score=raw_sc,
                    max_query_bm25_score=max_q_sc,
                    best_passage_text=passage_txt,
                    query_target_cpcs=target_cpcs,
                )
                vecs.append(self.to_vector(fdict))
            mat = np.asarray(vecs, dtype=float)
            self.feature_means_ = np.mean(mat, axis=0)
            stds = np.std(mat, axis=0)
            self.feature_stds_ = np.where(stds > 1e-8, stds, 1.0)
        return self

    def extract_features_for_pair(
        self,
        query_text: str,
        patent_record: dict[str, Any],
        raw_bm25_score: float = 0.0,
        max_query_bm25_score: float = 0.0,
        best_passage_text: Optional[str] = None,
        query_target_cpcs: Any = None,
        normalize_turkish: Optional[bool] = None,
    ) -> dict[str, float]:
        """Extract 8 domain-agnostic, leakage-free numeric features for a single (query, patent) pair."""
        use_tr_norm = self.normalize_turkish if normalize_turkish is None else bool(normalize_turkish)
        effective_query = query_text
        if use_tr_norm and query_text:
            from src.retrieval.catalog_search import normalize_turkish_technical_query

            norm_info = normalize_turkish_technical_query(query_text)
            if norm_info.get("is_expanded"):
                effective_query = str(norm_info["expanded_query"])
        q_tokens = set(tokenize(effective_query, remove_stopwords=True))
        q_len = max(len(q_tokens), 1)

        f1_raw_score = float(max(raw_bm25_score, 0.0))
        if not math.isfinite(f1_raw_score):
            f1_raw_score = 0.0

        denom = max(float(max_query_bm25_score), f1_raw_score, 1e-6)
        f2_query_norm = max(0.0, min(1.0, float(f1_raw_score / denom)))

        title_tokens = set(tokenize(patent_record.get("title", "") or "", remove_stopwords=True))
        f3_title_overlap = len(q_tokens.intersection(title_tokens)) / q_len

        abstract_tokens = set(tokenize(patent_record.get("abstract", "") or "", remove_stopwords=True))
        f4_abstract_overlap = len(q_tokens.intersection(abstract_tokens)) / q_len

        if best_passage_text:
            passage_tokens = set(tokenize(best_passage_text, remove_stopwords=True))
            f5_passage_overlap = len(q_tokens.intersection(passage_tokens)) / q_len
        else:
            passage_tokens = set()
            f5_passage_overlap = 0.0

        combined_evidence_tokens = title_tokens.union(abstract_tokens).union(passage_tokens)
        f6_term_coverage = len(q_tokens.intersection(combined_evidence_tokens)) / q_len

        # Query-aware hierarchical CPC alignment (0.0 neutrally when query has no target CPC hints)
        target_prefixes = _parse_cpc_prefixes(query_target_cpcs)
        patent_cpcs = [
            str(c).replace("/", "").replace(" ", "").upper()
            for c in (patent_record.get("cpc_codes") or [])
            if str(c).strip()
        ]
        if target_prefixes and patent_cpcs:
            matched_targets = sum(
                1 for tgt in target_prefixes
                if any(pc.startswith(tgt) or tgt.startswith(pc[:4]) for pc in patent_cpcs)
            )
            f7_query_cpc = float(min(1.0, matched_targets / len(target_prefixes)))
        else:
            f7_query_cpc = 0.0

        total_words = self._compute_patent_word_count(patent_record)
        f8_length_norm = float(total_words / self.avg_corpus_word_count) if self.avg_corpus_word_count > 0 else 0.0

        features = {
            "bm25_score_raw": round(f1_raw_score, 4),
            "bm25_score_query_norm": round(f2_query_norm, 4),
            "title_token_overlap": round(f3_title_overlap, 4),
            "abstract_token_overlap": round(f4_abstract_overlap, 4),
            "best_passage_overlap": round(f5_passage_overlap, 4),
            "technical_term_coverage": round(f6_term_coverage, 4),
            "query_cpc_alignment": round(f7_query_cpc, 4),
            "patent_length_norm": round(f8_length_norm, 4),
        }
        for k, v in features.items():
            if not math.isfinite(v):
                features[k] = 0.0
        return features

    def to_vector(self, feature_dict: dict[str, float]) -> list[float]:
        return [float(feature_dict.get(name, 0.0)) for name in GENERAL_FEATURE_NAMES]

    def transform_standardized(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Applies train-fitted z-score standardization without reading test statistics."""
        if self.feature_means_ is None or self.feature_stds_ is None:
            raise RuntimeError("GeneralFeatureExtractor must be fit() on training fold before transform_standardized().")
        return (np.asarray(feature_matrix, dtype=float) - self.feature_means_) / self.feature_stds_


class FeatureExtractor:
    """Legacy 7-feature extractor preserved for V1 regression compatibility."""

    def __init__(self, avg_corpus_word_count: float = 7500.0):
        self.avg_corpus_word_count = max(avg_corpus_word_count, 1.0)

    def extract_features_for_pair(
        self,
        query_text: str,
        patent_record: dict[str, Any],
        raw_bm25_score: float = 0.0,
        max_query_bm25_score: float = 0.0,
        best_passage_text: Optional[str] = None,
    ) -> dict[str, float]:
        q_tokens = set(tokenize(query_text, remove_stopwords=True))
        q_len = max(len(q_tokens), 1)

        f1_raw_score = float(max(raw_bm25_score, 0.0))
        if not math.isfinite(f1_raw_score):
            f1_raw_score = 0.0

        denom = max(max_query_bm25_score, f1_raw_score, 1e-6)
        f2_query_norm = max(0.0, min(1.0, float(f1_raw_score / denom)))

        title_tokens = set(tokenize(patent_record.get("title", "") or "", remove_stopwords=True))
        f3_title_overlap = len(q_tokens.intersection(title_tokens)) / q_len

        abstract_text = patent_record.get("abstract", "") or ""
        abstract_tokens = set(tokenize(abstract_text, remove_stopwords=True))
        f4_abstract_overlap = len(q_tokens.intersection(abstract_tokens)) / q_len

        if best_passage_text:
            passage_tokens = set(tokenize(best_passage_text, remove_stopwords=True))
            f5_passage_overlap = len(q_tokens.intersection(passage_tokens)) / q_len
        else:
            f5_passage_overlap = 0.0

        patent_cpcs = patent_record.get("cpc_codes", []) or []
        cpc_matches = 0
        for cpc in patent_cpcs:
            clean_cpc = cpc.replace("/", "").replace(" ", "").upper()
            for target in TARGET_DOMAIN_CPCS:
                if clean_cpc.startswith(target):
                    cpc_matches += 1
                    break
        f6_cpc_match = float(min(cpc_matches, 5.0))

        desc_text = patent_record.get("description", "") or ""
        total_words = len(desc_text.split()) + len(abstract_text.split())
        f7_word_count_norm = float(total_words / self.avg_corpus_word_count)

        features = {
            "bm25_score_raw": round(f1_raw_score, 4),
            "bm25_score_query_norm": round(f2_query_norm, 4),
            "title_token_overlap": round(f3_title_overlap, 4),
            "abstract_token_overlap": round(f4_abstract_overlap, 4),
            "best_passage_overlap": round(f5_passage_overlap, 4),
            "cpc_domain_match": round(f6_cpc_match, 4),
            "patent_word_count_norm": round(f7_word_count_norm, 4),
        }

        for k, v in features.items():
            if not math.isfinite(v):
                features[k] = 0.0

        return features

    def to_vector(self, feature_dict: dict[str, float]) -> list[float]:
        return [float(feature_dict.get(name, 0.0)) for name in FEATURE_NAMES]
