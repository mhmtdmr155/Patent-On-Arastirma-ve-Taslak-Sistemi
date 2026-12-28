"""Multi-Query Patent Retrieval Strategies (R0–R4) with RRF & Abstention Diagnostics (PAT-0800-D01-R03 GATE-1).

Compares 5 isolated, domain-agnostic retrieval strategies over the 560 RAG-eligible HUPD patents:
- R0: Existing R02 single-query BM25.
- R1: Title + technical problem + components weighted single query (field-weighted boost).
- R2: Multi-query Reciprocal Rank Fusion (RRF, k=60) over (title+problem), (components+working_steps), (solution).
- R3: Phrase & non-generic specific-term multi-query RRF (generic engineering stopwords excluded from sub-queries).
- R4: R3 + unlabeled Layer-A PRF/CPC auxiliary boost (boosts ONLY candidates with positive lexical match).

Zero scenario-specific word lists. Zero HTML records allowed into candidate pool.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import re
from typing import Any, Optional

from src.drafting.evidence_relevance import GENERIC_ENGINEERING_STOPWORDS, _light_stem
from src.ml.prf_cpc import estimate_prf_cpcs_unlabeled
from src.retrieval.bm25_engine import BM25SearchEngine, SearchResult
from src.retrieval.catalog_search import PatentCatalogSearcher

RRF_K = 60
_TOK_RE = re.compile(r"[a-z0-9çğıöşü]+(?:-[a-z0-9çğıöşü]+)?", re.IGNORECASE)


def _is_eligible_hupd(res: SearchResult) -> bool:
    return (
        bool(res.rag_evidence_eligible)
        and res.text_availability_status in {"CLAIMS_AND_DESCRIPTION_VERIFIED", "DESCRIPTION_AVAILABLE"}
        and "html" not in str(res.source_name or "").lower()
        and "html" not in str(res.source_verification_status or "").lower()
        and res.source_verification_status in {"MANIFEST_AND_RAW_VERIFIED", "MANIFEST_SHA256_VERIFIED"}
        and res.text_availability_status != "HTML_SNIPPET_VERIFIED_ONLY"
    )


def _filter_specific_tokens(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _TOK_RE.finditer(text or ""):
        t = m.group(0).lower()
        if len(t) < 3 or t.isdigit():
            continue
        if t in GENERIC_ENGINEERING_STOPWORDS or _light_stem(t) in GENERIC_ENGINEERING_STOPWORDS:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _rrf_merge(ranked_lists: list[tuple[float, list[SearchResult]]], *, k: int = RRF_K) -> tuple[list[SearchResult], dict[str, float]]:
    rrf_scores: dict[str, float] = defaultdict(float)
    best_obj: dict[str, SearchResult] = {}
    for weight, rlist in ranked_lists:
        seen_pub: set[str] = set()
        rank = 0
        for item in rlist:
            pub = item.publication_number
            if pub in seen_pub:
                continue
            seen_pub.add(pub)
            rank += 1
            rrf_scores[pub] += weight / (k + rank)
            prev = best_obj.get(pub)
            if prev is None or float(item.bm25_score) > float(prev.bm25_score):
                best_obj[pub] = item
    ordered_pubs = sorted(rrf_scores.keys(), key=lambda p: (-rrf_scores[p], p))
    return [best_obj[p] for p in ordered_pubs], dict(rrf_scores)


@dataclass
class RetrievalStrategyResult:
    strategy_id: str
    sub_queries: list[str]
    results: list[SearchResult]  # Eligible HUPD only, deterministically ordered
    raw_scores_by_pub: dict[str, float]
    total_positive_before_filter: int
    excluded_ineligible_pubs: list[str]
    prf_cpc_prefixes: list[str] = field(default_factory=list)


def _extract_fields(query_text_en: str, structured_en: Optional[dict[str, Any]]) -> tuple[str, str, str, str, str]:
    if structured_en:
        title = str(structured_en.get("title_en") or "").strip()
        prob = str(structured_en.get("problem_en") or "").strip()
        sol = str(structured_en.get("solution_en") or "").strip()
        comps_val = structured_en.get("components_en") or {}
        if isinstance(comps_val, dict):
            comps = " ".join(str(v) for v in comps_val.values() if str(v).strip())
        else:
            comps = " ".join(str(v) for v in comps_val if str(v).strip())
        steps = str(structured_en.get("steps_en") or "").strip()
        return title, prob, sol, comps, steps
    return "", "", "", "", query_text_en or ""


def run_retrieval_strategy(
    strategy_id: str,
    bm25_engine: BM25SearchEngine,
    *,
    query_text_en: str,
    structured_en: Optional[dict[str, Any]] = None,
    catalog_searcher: Optional[PatentCatalogSearcher] = None,
    wide_k: int = 609,
    max_passages_per_patent: int = 12,
) -> RetrievalStrategyResult:
    """Execute one of R0–R4 deterministically returning ONLY RAG-eligible HUPD SearchResults."""
    sid = strategy_id.upper()
    title, prob, sol, comps, steps = _extract_fields(query_text_en, structured_en)

    def _run_bm25(q: str) -> tuple[list[SearchResult], list[str], int]:
        cleaned = (q or "").strip()
        if not cleaned:
            return [], [], 0
        raw = bm25_engine.search(
            cleaned,
            top_k_patents=wide_k,
            max_passages_per_patent=max_passages_per_patent,
            enable_turkish_normalization=False,
        )
        tot = raw[0].total_matching_patents if raw else 0
        elig: list[SearchResult] = []
        excl: list[str] = []
        for r in raw:
            if _is_eligible_hupd(r):
                elig.append(r)
            else:
                excl.append(r.publication_number)
        return elig, excl, tot

    if sid == "R0":
        elig, excl, tot = _run_bm25(query_text_en)
        return RetrievalStrategyResult(
            strategy_id="R0",
            sub_queries=[query_text_en],
            results=elig,
            raw_scores_by_pub={r.publication_number: float(r.bm25_score) for r in elig},
            total_positive_before_filter=tot,
            excluded_ineligible_pubs=excl,
        )

    if sid == "R1":
        # Title & component weighted single query (repeating field terms boosts TF safely without inventing words)
        if title or comps:
            w_q = f"{title} {title} {comps} {comps} {prob} {sol} {steps}".strip()
        else:
            w_q = query_text_en
        elig, excl, tot = _run_bm25(w_q)
        return RetrievalStrategyResult(
            strategy_id="R1",
            sub_queries=[w_q],
            results=elig,
            raw_scores_by_pub={r.publication_number: float(r.bm25_score) for r in elig},
            total_positive_before_filter=tot,
            excluded_ineligible_pubs=excl,
        )

    if sid == "R2":
        q1 = f"{title} {prob}".strip() or query_text_en
        q2 = f"{comps} {steps}".strip() or query_text_en
        q3 = f"{sol}".strip() or query_text_en
        r1, e1, t1 = _run_bm25(q1)
        r2, e2, t2 = _run_bm25(q2)
        r3, e3, t3 = _run_bm25(q3)
        merged, scores = _rrf_merge([(1.3, r1), (1.2, r2), (1.0, r3)])
        excl_all = list(dict.fromkeys(e1 + e2 + e3))
        return RetrievalStrategyResult(
            strategy_id="R2",
            sub_queries=[q1, q2, q3],
            results=merged,
            raw_scores_by_pub=scores,
            total_positive_before_filter=max(t1, t2, t3),
            excluded_ineligible_pubs=excl_all,
        )

    if sid in {"R3", "R4"}:
        spec_title = _filter_specific_tokens(title)
        spec_comps = _filter_specific_tokens(comps)
        spec_body = _filter_specific_tokens(f"{prob} {sol} {steps}" if (prob or sol) else query_text_en)
        q_anchor = " ".join(dict.fromkeys(spec_title + spec_comps)).strip() or query_text_en
        q_spec = " ".join(dict.fromkeys(spec_title + spec_comps + spec_body[:20])).strip() or query_text_en
        q_full = f"{title} {comps} {prob} {sol}".strip() or query_text_en
        r_a, ea, ta = _run_bm25(q_anchor)
        r_s, es, ts = _run_bm25(q_spec)
        r_f, ef, tf = _run_bm25(q_full)
        merged, scores = _rrf_merge([(1.4, r_a), (1.3, r_s), (0.8, r_f)])
        prf_cpcs: list[str] = []

        if sid == "R4" and catalog_searcher is not None and q_anchor:
            try:
                est = estimate_prf_cpcs_unlabeled(
                    q_anchor,
                    catalog_searcher=catalog_searcher,
                    top_k_catalog=15,
                    min_freq=2,
                    top_n=3,
                )
                if not est.fallback_used:
                    prf_cpcs = list(est.prefixes)
                    prf_set = set(prf_cpcs)
                    for item in merged:
                        pub = item.publication_number
                        doc_cpc4 = {re.sub(r"\s+", "", str(c or "")).upper()[:4] for c in (item.cpc_codes or [])}
                        overlap = len(doc_cpc4 & prf_set)
                        if overlap > 0 and scores.get(pub, 0.0) > 0:
                            # Auxiliary boost ONLY on candidates with positive lexical match!
                            scores[pub] = round(scores[pub] * (1.0 + 0.12 * min(overlap, 2)), 6)
                    merged.sort(key=lambda r: (-scores.get(r.publication_number, 0.0), r.publication_number))
            except Exception:
                prf_cpcs = []

        return RetrievalStrategyResult(
            strategy_id=sid,
            sub_queries=[q_anchor, q_spec, q_full],
            results=merged,
            raw_scores_by_pub=scores,
            total_positive_before_filter=max(ta, ts, tf),
            excluded_ineligible_pubs=list(dict.fromkeys(ea + es + ef)),
            prf_cpc_prefixes=prf_cpcs,
        )

    raise ValueError(f"Unknown retrieval strategy: {strategy_id!r}")


def diagnose_abstention_cause(
    *,
    total_positive_matches: int,
    eligible_in_pool: int,
    accepted_patent_level: int,
    accepted_passage_level: int,
    budget_omitted_count: int,
    tr_had_constraint_loss: bool = False,
    best_corpus_relevance: float = 0.0,
    min_threshold: float = 0.22,
) -> str:
    """Classify why a query produced zero accepted evidence across the 6 distinct failure causes."""
    if accepted_passage_level > 0:
        return "NO_ABSTENTION_EVIDENCE_FOUND"
    if total_positive_matches == 0 or eligible_in_pool == 0:
        return "CORPUS_COVERAGE_GAP"
    if accepted_patent_level > 0 and budget_omitted_count > 0:
        return "TOKEN_BUDGET_DROP"
    if accepted_patent_level > 0 and accepted_passage_level == 0:
        return "PASSAGE_SELECTION_MISS"
    if tr_had_constraint_loss:
        return "TR_TRANSLATION_DRIFT"
    if best_corpus_relevance >= (min_threshold * 0.65):
        return "RELEVANCE_FALSE_NEGATIVE"
    if best_corpus_relevance > 0.0:
        return "BM25_CANDIDATE_MISS"
    return "CORPUS_COVERAGE_GAP"
