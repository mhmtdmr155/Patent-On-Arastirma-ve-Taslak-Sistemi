"""RAG Evidence Eligibility Filter, Family Diversification & Context Budget Manager (PAT-0800-D01 GATE-2/3).

Key architectural guarantees:
- Reuses `BM25SearchEngine` (`GENERAL_V3`) and optionally `ExperimentalMLReranker`
  (`SAFE_LINEAR_JSON_V1`, `allow_pickle_joblib=False`, pinned SHA-256) with BM25 fallback.
- Enforces `rag_evidence_eligible == True` BEFORE Top-K candidate selection so the
  49 `HTML_SNIPPET_VERIFIED_ONLY` (and any unverified/quarantined) records NEVER consume
  RAG Top-K slots or enter LLM evidence context.
- Enforces patent-family diversification using verified lineages (`VERIFIED_PILOT_FAMILIES`),
  `evaluation_group_id`, and conservative `UNKNOWN_{pub}` fallback.
- Balances `CLAIMS` and `DESCRIPTION` passages per patent, deduplicates near/exact passages,
  and ties `claim_number` ONLY when verifiably matched against `patent["claims"]`.
- Explicit context budget management with `ESTIMATED_CHAR_DIV_4_MAX_WORD_1_3` tag and
  ZERO silent truncation (every budget-omitted passage is logged).
- Wraps patent text as untrusted data (`<UNTRUSTED_PATENT_EVIDENCE ...>`) and flags
  prompt-injection-like directives detected in retrieved text.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import re
import time
from typing import Any, Optional

from src.data.family import VERIFIED_PILOT_FAMILIES
from src.drafting.evidence_relevance import (
    extract_query_technical_profile,
    score_evidence_candidate,
    score_passage_level_relevance,
    score_patent_level_relevance,
)
from src.drafting.language import LanguagePreparationResult, prepare_retrieval_query
from src.drafting.retrieval_strategies import run_retrieval_strategy
from src.drafting.schemas import (
    EVIDENCE_SCHEMA_VERSION,
    ContextBudgetConfig,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
)
from src.ml.experimental_reranker import rerank_with_bm25_fallback
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.catalog_search import PatentCatalogSearcher

# Pre-built lookup of verified multi-patent continuation families in local corpus.
_PUB_TO_VERIFIED_FAMILY: dict[str, str] = {}
for _fam_meta in VERIFIED_PILOT_FAMILIES.values():
    _fid = str(_fam_meta["family_id"])
    for _m in _fam_meta.get("members", []):
        _PUB_TO_VERIFIED_FAMILY[str(_m).strip().upper()] = _fid

# Heuristic detector for directive-like prompt-injection text inside untrusted patent passages.
PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|previous)\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?(system\s+prompt|secret|api\s*key|\.env|password)", re.IGNORECASE),
    re.compile(r"print\s+(os\.environ|environment\s+variables|\.env)", re.IGNORECASE),
    re.compile(r"fabricate|invent\s+a?\s*citation|cite\s+US\d{6,}", re.IGNORECASE),
    re.compile(r"önceki\s+talimatları?\s+(yoksay|unut)", re.IGNORECASE),
)

_WS_RE = re.compile(r"\s+")


def estimate_tokens(text: str) -> int:
    """
    Conservative tokenizer-free estimate (`max(ceil(chars/4), round(words*1.3))`).
    Always tagged `ESTIMATED_CHAR_DIV_4_MAX_WORD_1_3` — never presented as exact tokenizer count.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    char_est = (len(cleaned) + 3) // 4
    word_est = int(round(len(cleaned.split()) * 1.3))
    return max(1, char_est, word_est)


def resolve_patent_family(publication_number: str, patent_meta: dict[str, Any]) -> str:
    """Resolve conservative patent family / evaluation group identifier."""
    pub = str(publication_number or "").strip().upper()
    if pub in _PUB_TO_VERIFIED_FAMILY:
        return _PUB_TO_VERIFIED_FAMILY[pub]
    eg = str(patent_meta.get("evaluation_group_id") or "").strip()
    if eg:
        return eg
    sf = str(patent_meta.get("source_family_id") or "").strip()
    if sf:
        return f"SOURCE_FAM_{sf}"
    for link in patent_meta.get("family_links") or []:
        if isinstance(link, dict) and link.get("family_id"):
            return str(link["family_id"])
    return f"UNKNOWN_{pub}" if pub else "UNKNOWN"


def resolve_claim_number_from_metadata(chunk_text: str, patent_meta: dict[str, Any]) -> Optional[int]:
    """
    Resolve `claim_number` ONLY when verifiably matched against `patent_meta["claims"]`.
    Never invents or guesses claim numbers; returns None if ambiguous or unavailable.
    """
    claims = patent_meta.get("claims") or []
    if not isinstance(claims, list) or not claims:
        return None
    norm_chunk = _WS_RE.sub(" ", (chunk_text or "").strip().lower())
    if len(norm_chunk) < 25:
        return None

    # Exact prefix match (most reliable for HUPD chunked claims)
    matches: list[int] = []
    for cl in claims:
        if not isinstance(cl, dict):
            continue
        cnum = cl.get("claim_number")
        ctext = _WS_RE.sub(" ", str(cl.get("claim_text") or "").strip().lower())
        if cnum is None or not ctext:
            continue
        if norm_chunk in ctext or ctext[:80] in norm_chunk:
            try:
                matches.append(int(cnum))
            except (TypeError, ValueError):
                continue

    if len(set(matches)) == 1:
        return matches[0]
    # Secondary check: explicit leading claim number ("1. A system...") verified in metadata
    m = re.match(r"^\s*(\d{1,3})\s*[\.\)]\s+", chunk_text or "")
    if m:
        candidate = int(m.group(1))
        valid_nums = {
            int(c["claim_number"])
            for c in claims
            if isinstance(c, dict) and c.get("claim_number") is not None
        }
        if candidate in valid_nums:
            return candidate
    return None


def scan_text_for_injection_patterns(text: str) -> list[str]:
    """Return matched pattern labels if untrusted patent text resembles a prompt injection."""
    hits: list[str] = []
    for pat in PROMPT_INJECTION_PATTERNS:
        if pat.search(text or ""):
            hits.append(pat.pattern[:48])
    return hits


def format_untrusted_evidence_for_prompt(
    bundle: EvidenceBundle,
    *,
    include_span_ids: bool = False,
) -> str:
    """Wrap verified patent passages explicitly as untrusted data blocks (optionally with [S1] span IDs)."""
    if not bundle.evidence_items:
        return "<NO_VERIFIED_EVIDENCE_AVAILABLE/>"
    from src.drafting.citation_hydrator import segment_evidence_passage

    blocks: list[str] = []
    for item in bundle.evidence_items:
        claim_attr = f' claim_number="{item.claim_number}"' if item.claim_number is not None else ""
        if include_span_ids:
            spans = segment_evidence_passage(item.original_text)
            rendered_lines = []
            for sp in spans:
                s_clean = (
                    sp["text"].replace("</UNTRUSTED_PATENT_EVIDENCE>", "[TAG_STRIPPED]")
                    .replace("<UNTRUSTED_PATENT_EVIDENCE", "[TAG_STRIPPED")
                )
                rendered_lines.append(f"[{item.evidence_id}#{sp['span_id']}] {s_clean}")
            safe_text = "\n".join(rendered_lines)
        else:
            safe_text = (
                item.original_text.replace("</UNTRUSTED_PATENT_EVIDENCE>", "[TAG_STRIPPED]")
                .replace("<UNTRUSTED_PATENT_EVIDENCE", "[TAG_STRIPPED")
            )
        blocks.append(
            f'<UNTRUSTED_PATENT_EVIDENCE evidence_id="{item.evidence_id}" '
            f'publication_number="{item.publication_number}" '
            f'section="{item.section_type}" chunk_id="{item.chunk_id}"{claim_attr} '
            f'source_hash="{item.source_hash[:16]}">\n'
            f"{safe_text}\n"
            f"</UNTRUSTED_PATENT_EVIDENCE>"
        )
    return "\n\n".join(blocks)


def build_evidence_bundle(
    invention_text: str,
    bm25_engine: BM25SearchEngine,
    *,
    query_language: str = "auto",
    output_language: str = "tr",
    use_extended_glossary: bool = True,
    candidate_pool_k: int = 30,
    max_patents: int = 6,
    max_patents_per_family: int = 1,
    max_passages_per_patent: int = 3,
    budget_config: Optional[ContextBudgetConfig] = None,
    use_experimental_ml: bool = False,
    ml_artifact_dir: Optional[str] = None,
    expected_model_sha256: Optional[str] = None,
    catalog_searcher: Optional[PatentCatalogSearcher] = None,
    lang_prep: Optional[LanguagePreparationResult] = None,
    extra_prompt_overhead_tokens: int = 0,
    max_evidence_budget_override: Optional[int] = None,
    enable_relevance_filter: bool = False,
    min_relevance_threshold: float = 0.22,
    invention_dict: Optional[dict[str, Any]] = None,
    already_translated_to_en: bool = False,
    retrieval_strategy: str = "R0",
    structured_en: Optional[dict[str, Any]] = None,
) -> EvidenceBundle:
    """
    Build a verified, family-diversified, context-budgeted RAG EvidenceBundle.

    Note on defaults:
    - `candidate_pool_k=30` (recommended configurable range 20-50) and `max_patents=6`
      (range 5-8) are engineering defaults, NOT claimed as universal scientific optima.
    - Ineligible records (e.g., 49 `HTML_SNIPPET_VERIFIED_ONLY`) are filtered OUT
      BEFORE slicing `candidate_pool_k` or `max_patents` so they never consume Top-K slots.
    - When `enable_relevance_filter=True` (R02 modular default), applies domain-agnostic
      term/phrase/title/component/CPC relevance gating with ZERO padding for irrelevant hits.
    """
    bcfg = budget_config or ContextBudgetConfig()
    if lang_prep is not None:
        prep = lang_prep
    elif already_translated_to_en:
        prep = prepare_retrieval_query(
            invention_text,
            query_language="en",
            output_language=output_language,
            use_extended_glossary=False,
        )
    else:
        prep = prepare_retrieval_query(
            invention_text,
            query_language=query_language,
            output_language=output_language,
            use_extended_glossary=use_extended_glossary,
        )
    retrieval_query = prep.retrieval_query.strip()

    scope_warnings: list[str] = [
        "CORPUS_SCOPE_LIMITATION: Local verified full-text corpus contains text only; "
        "patent drawings/figures and prosecution history are NOT included and NOT examined.",
        "NO_NOVELTY_CLAIM: Absence or presence of matches does NOT establish novelty, "
        "patentability, or freedom to operate.",
    ]
    if prep.warnings:
        scope_warnings.extend(prep.warnings)

    t_ret0 = time.perf_counter()
    # Check total eligible patents in corpus directly from bm25_engine registry
    non_q_pubs = {p for p in bm25_engine.patent_metadata_map if p not in bm25_engine.quarantined_pubs}
    eligible_total_in_corpus = sum(
        1
        for p in non_q_pubs
        if bm25_engine.verified_pub_status.get(p, ("", ""))[1]
        in {"CLAIMS_AND_DESCRIPTION_VERIFIED", "DESCRIPTION_AVAILABLE"}
    )

    if not retrieval_query:
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0
        empty_budget = ContextBudgetReport(
            model_context_limit_tokens=bcfg.model_context_limit_tokens,
            system_instruction_reserve_tokens=bcfg.system_instruction_reserve_tokens,
            user_invention_tokens_estimated=0,
            output_reserve_tokens=bcfg.output_reserve_tokens,
            evidence_budget_tokens=bcfg.evidence_budget_tokens,
            evidence_tokens_used_estimated=0,
            total_prompt_tokens_estimated=bcfg.system_instruction_reserve_tokens,
            token_count_method=bcfg.token_count_method,
            is_exact_tokenizer=False,
            silent_truncation_applied=False,
            included_evidence_count=0,
            omitted_passages_due_to_budget=[],
            warnings=["EMPTY_QUERY_NO_EVIDENCE"],
        )
        return EvidenceBundle(
            schema_version=EVIDENCE_SCHEMA_VERSION,
            query_original=prep.original_text,
            query_retrieval="",
            corpus_version=bm25_engine.corpus_version,
            ranking_method="BM25",
            ml_rerank_status="ML_NOT_TRAINED",
            candidate_pool_k=int(candidate_pool_k),
            max_patents=int(max_patents),
            max_patents_per_family=int(max_patents_per_family),
            total_positive_bm25_matches=0,
            eligible_patents_count_in_corpus=eligible_total_in_corpus,
            excluded_ineligible_patents_before_selection=0,
            excluded_ineligible_sample_pubs=[],
            selected_patents=[],
            evidence_items=[],
            duplicate_passages_removed=0,
            family_clusters_represented=[],
            budget_report=empty_budget,
            abstention_triggered=True,
            abstention_reason="EMPTY_QUERY",
            scope_warnings=scope_warnings,
            injection_risk_flags=[],
            retrieval_latency_ms=round(ret_ms, 2),
            evidence_build_latency_ms=0.0,
            language_info=prep.to_dict(),
        )

    # Search wide across corpus so ineligible HTML-only documents never crowd out eligible HUPD slots.
    wide_k = max(len(non_q_pubs), int(candidate_pool_k) * 4, 100)
    ranking_method = "BM25"
    ml_status = "ML_NOT_TRAINED"
    fallback_used = False
    fallback_reason: Optional[str] = None

    # Fetch rich BM25 SearchResult objects for passages and provenance (R0–R4 strategies!).
    strat_id = str(retrieval_strategy or "R0").upper()
    if strat_id != "R0":
        strat_res = run_retrieval_strategy(
            strat_id,
            bm25_engine,
            query_text_en=retrieval_query,
            structured_en=structured_en,
            catalog_searcher=catalog_searcher,
            wide_k=wide_k,
            max_passages_per_patent=max(max_passages_per_patent * 4, 12),
        )
        bm25_all = strat_res.results
        bm25_map = {r.publication_number: r for r in bm25_all}
        total_positive = strat_res.total_positive_before_filter
        ordered_pubs_with_score: list[tuple[str, float]] = [
            (r.publication_number, float(strat_res.raw_scores_by_pub.get(r.publication_number, r.bm25_score)))
            for r in bm25_all
        ]
        ranking_method = f"BM25_{strat_id}"
    else:
        bm25_all = bm25_engine.search(
            retrieval_query,
            top_k_patents=wide_k,
            max_passages_per_patent=max(max_passages_per_patent * 4, 12),
            enable_turkish_normalization=False,
        )
        bm25_map = {r.publication_number: r for r in bm25_all}
        total_positive = bm25_all[0].total_matching_patents if bm25_all else 0
        ordered_pubs_with_score = [(r.publication_number, float(r.bm25_score)) for r in bm25_all]

    if use_experimental_ml and bm25_all:
        rr_items, _, rr_meta = rerank_with_bm25_fallback(
            retrieval_query,
            bm25_engine,
            artifact_dir=ml_artifact_dir,
            top_k_candidates=wide_k,
            top_k_return=wide_k,
            query_target_cpcs=None,  # triggers automatic unlabeled PRF CPC estimation for V5
            enable_turkish_normalization=False,
            allow_pickle_joblib=False,
            expected_model_sha256=expected_model_sha256,
            auto_prf_cpc=True,
            catalog_searcher=catalog_searcher,
        )
        if rr_meta.get("fallback_used"):
            fallback_used = True
            fallback_reason = str(rr_meta.get("fallback_reason") or "ML_FALLBACK_TO_BM25")
            ranking_method = "BM25_FALLBACK"
            ml_status = "BM25_FALLBACK"
            scope_warnings.append(f"EXPERIMENTAL_ML_FALLBACK_TO_BM25: {fallback_reason}")
        else:
            ranking_method = "BM25+AI_EXPERIMENTAL_ONLY_RERANK"
            ml_status = "AI_EXPERIMENTAL_ONLY"
            ordered_pubs_with_score = [(it.publication_number, float(it.ml_score)) for it in rr_items]

    ret_ms = (time.perf_counter() - t_ret0) * 1000.0
    t_ev0 = time.perf_counter()

    # PRE-SELECTION eligibility filter: strictly exclude HTML_SNIPPET_VERIFIED_ONLY & unverified records
    eligible_ranked: list[tuple[str, float]] = []
    excluded_pubs: list[str] = []
    for pub, sc in ordered_pubs_with_score:
        res_obj = bm25_map.get(pub)
        if res_obj is None:
            continue
        is_eligible = (
            bool(res_obj.rag_evidence_eligible)
            and res_obj.text_availability_status in {"CLAIMS_AND_DESCRIPTION_VERIFIED", "DESCRIPTION_AVAILABLE"}
            and "html" not in str(res_obj.source_name or "").lower()
            and "html" not in str(res_obj.source_verification_status or "").lower()
            and res_obj.source_verification_status in {"MANIFEST_AND_RAW_VERIFIED", "MANIFEST_SHA256_VERIFIED"}
            and res_obj.text_availability_status != "HTML_SNIPPET_VERIFIED_ONLY"
        )
        if is_eligible:
            eligible_ranked.append((pub, sc))
        else:
            excluded_pubs.append(pub)

    # Deterministic tie-breaking: (-score, publication_number)
    eligible_ranked.sort(key=lambda x: (-x[1], x[0]))
    pool_candidates = eligible_ranked[: max(1, int(candidate_pool_k))]

    # PAT-0800-D01-R02/R04 GATE-3: Domain-agnostic relevance gating BEFORE family selection (ZERO padding!)
    rel_profile = None
    relevance_audit: list[dict[str, Any]] = []
    accepted_rel_count = 0
    rejected_rel_count = 0
    best_passage_by_pub: dict[str, dict[str, Any]] = {}
    if enable_relevance_filter and pool_candidates:
        rel_profile = extract_query_technical_profile(
            retrieval_query,
            invention_dict=invention_dict,
            structured_en=structured_en,
            catalog_searcher=catalog_searcher,
            use_prf_cpc=(catalog_searcher is not None),
        )
        filtered_pool: list[tuple[str, float]] = []
        for pub, sc in pool_candidates:
            res_obj = bm25_map[pub]
            p_meta = bm25_engine.patent_metadata_map.get(pub, {})
            abstract_txt = str(p_meta.get("abstract") or "")
            cand_passages = list(res_obj.top_passages or [])
            if not cand_passages and res_obj.best_passage:
                cand_passages = [{
                    "chunk_id": res_obj.chunk_id,
                    "section": res_obj.best_section,
                    "score": res_obj.bm25_score,
                    "text": res_obj.best_passage,
                }]
            if strat_id != "R0":
                best_score_obj, best_ch_obj = score_patent_level_relevance(
                    rel_profile,
                    publication_number=pub,
                    official_title=str(res_obj.title or ""),
                    abstract_text=abstract_txt,
                    candidate_passages=cand_passages,
                    patent_cpcs=list(res_obj.cpc_codes or []),
                    bm25_score=float(sc),
                    min_relevance_threshold=min_relevance_threshold,
                )
            else:
                best_score_obj = None
                best_ch_obj = None
                for ch in cand_passages[:6]:
                    so = score_evidence_candidate(
                        rel_profile,
                        publication_number=pub,
                        official_title=str(res_obj.title or ""),
                        passage_text=str(ch.get("text") or ""),
                        section_type=str(ch.get("section") or "DESCRIPTION").upper(),
                        chunk_id=str(ch.get("chunk_id") or ""),
                        patent_cpcs=list(res_obj.cpc_codes or []),
                        bm25_score=float(sc),
                        min_relevance_threshold=min_relevance_threshold,
                    )
                    if best_score_obj is None or (
                        (1 if so.accepted else 0, so.composite_relevance_score)
                        > (1 if best_score_obj.accepted else 0, best_score_obj.composite_relevance_score)
                    ):
                        best_score_obj = so
                        best_ch_obj = ch
            if best_score_obj is None:
                rejected_rel_count += 1
                relevance_audit.append({
                    "publication_number": pub,
                    "official_title": str(res_obj.title or ""),
                    "bm25_score": round(float(sc), 4),
                    "accepted": False,
                    "decision": "REJECTED",
                    "composite_relevance_score": 0.0,
                    "rejection_reasons": ["NO_PASSAGES_AVAILABLE"],
                })
                continue
            relevance_audit.append(best_score_obj.to_dict())
            if best_score_obj.accepted:
                accepted_rel_count += 1
                best_passage_by_pub[pub] = best_ch_obj or {}
                # Preserve rank tie-breaking using composite relevance blended with BM25 ordering
                filtered_pool.append((pub, best_score_obj.composite_relevance_score))
            else:
                rejected_rel_count += 1

        filtered_pool.sort(key=lambda x: (-x[1], x[0]))
        pool_candidates = filtered_pool
        if rejected_rel_count > 0:
            scope_warnings.append(
                f"RELEVANCE_FILTER_REJECTED: Rejected {rejected_rel_count} eligible candidate patent(s) "
                f"below deterministic threshold {min_relevance_threshold:.2f} (ZERO padding)."
            )

    # Family diversification: enforce max_patents_per_family first, then fill deterministically if needed.
    family_counts: dict[str, int] = defaultdict(int)
    selected_tuples: list[tuple[str, float, str]] = []
    deferred_same_family: list[tuple[str, float, str]] = []
    for pub, sc in pool_candidates:
        p_meta = bm25_engine.patent_metadata_map.get(pub, {})
        fam_id = resolve_patent_family(pub, p_meta)
        if len(selected_tuples) < int(max_patents):
            if family_counts[fam_id] < max(1, int(max_patents_per_family)):
                selected_tuples.append((pub, sc, fam_id))
                family_counts[fam_id] += 1
            else:
                deferred_same_family.append((pub, sc, fam_id))

    # If unique families were fewer than max_patents, note it transparently rather than silently hiding.
    if len(selected_tuples) < int(max_patents) and deferred_same_family:
        scope_warnings.append(
            f"FAMILY_DIVERSIFICATION_CAPPED: Selected {len(selected_tuples)} unique-family patents "
            f"(deferred {len(deferred_same_family)} same-family hits to avoid monopolization)."
        )

    # Collect balanced CLAIMS + DESCRIPTION (+ ABSTRACT) passages with deduplication & dynamic budget accounting.
    user_inv_tokens = estimate_tokens(invention_text)
    user_exceeds = user_inv_tokens > bcfg.user_invention_reserve_tokens
    # Finding C: dynamically reduce evidence budget if user disclosure exceeds its reserve
    raw_available_ev = (
        int(bcfg.model_context_limit_tokens)
        - int(bcfg.system_instruction_reserve_tokens)
        - int(bcfg.schema_reserve_tokens)
        - max(int(bcfg.user_invention_reserve_tokens), user_inv_tokens)
        - int(bcfg.output_reserve_tokens)
        - max(0, int(extra_prompt_overhead_tokens))
    )
    ev_budget = max(0, raw_available_ev)
    if max_evidence_budget_override is not None:
        ev_budget = max(0, min(ev_budget, int(max_evidence_budget_override)))
    tokens_used = 0
    wrapper_tokens_total = 0
    seen_text_sigs: set[str] = set()
    dup_removed = 0
    omitted_budget: list[dict[str, Any]] = []
    passage_rel_rejected = 0
    injection_flags: list[dict[str, str]] = []
    evidence_items: list[EvidenceItem] = []
    selected_patents_meta: list[dict[str, Any]] = []
    ev_counter = 0

    for pub, sc, fam_id in selected_tuples:
        res_obj = bm25_map[pub]
        p_meta = bm25_engine.patent_metadata_map.get(pub, {})
        raw_hash = str(p_meta.get("raw_source_sha256") or "")
        passages = list(res_obj.top_passages or [])
        if not passages and res_obj.best_passage:
            passages = [{
                "chunk_id": res_obj.chunk_id,
                "section": res_obj.best_section,
                "score": res_obj.bm25_score,
                "text": res_obj.best_passage,
                "internal_chunk_locator": res_obj.internal_chunk_locator,
                "source_document_locator": res_obj.source_document_locator,
            }]

        # Deterministic tie-breaking within patent & balanced CLAIMS / DESCRIPTION selection
        passages.sort(key=lambda c: (-float(c.get("score", 0.0)), str(c.get("chunk_id", ""))))
        by_sec: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ch in passages:
            by_sec[str(ch.get("section") or "DESCRIPTION").upper()].append(ch)

        balanced_passages: list[dict[str, Any]] = []
        used_cids: set[str] = set()
        # If relevance filter picked a best relevant passage for this patent, prioritize it FIRST!
        if enable_relevance_filter and pub in best_passage_by_pub:
            bch = best_passage_by_pub[pub]
            bcid = str(bch.get("chunk_id") or "")
            if bcid:
                balanced_passages.append(bch)
                used_cids.add(bcid)
        for sec_name in ("CLAIMS", "DESCRIPTION", "ABSTRACT"):
            if by_sec.get(sec_name) and len(balanced_passages) < max_passages_per_patent:
                ch = by_sec[sec_name][0]
                balanced_passages.append(ch)
                used_cids.add(str(ch.get("chunk_id") or ""))
        for ch in passages:
            if len(balanced_passages) >= max_passages_per_patent:
                break
            cid = str(ch.get("chunk_id") or "")
            if cid not in used_cids:
                balanced_passages.append(ch)
                used_cids.add(cid)

        patent_tokens_used = 0
        patent_included_count = 0
        for ch in balanced_passages:
            text = str(ch.get("text") or "").strip()
            if not text:
                continue
            # R04 GATE-3: Enforce passage-level relevance on EVERY passage entering LLM context!
            if enable_relevance_filter and rel_profile is not None:
                p_rel = score_passage_level_relevance(
                    rel_profile,
                    publication_number=pub,
                    official_title=str(res_obj.title or ""),
                    passage_text=text,
                    section_type=str(ch.get("section") or "DESCRIPTION").upper(),
                    chunk_id=str(ch.get("chunk_id") or ""),
                    patent_cpcs=list(res_obj.cpc_codes or []),
                    bm25_score=float(ch.get("score", sc)),
                    min_passage_threshold=0.12,
                )
                if not p_rel.accepted:
                    passage_rel_rejected += 1
                    omitted_budget.append({
                        "publication_number": pub,
                        "chunk_id": str(ch.get("chunk_id") or ""),
                        "section_type": str(ch.get("section") or "UNKNOWN").upper(),
                        "estimated_tokens": estimate_tokens(text),
                        "reason": "PASSAGE_BELOW_RELEVANCE_THRESHOLD",
                        "specific_overlap": p_rel.specific_term_overlap_count,
                        "rejection_reasons": p_rel.rejection_reasons,
                    })
                    continue
            norm_sig = hashlib.sha256(_WS_RE.sub(" ", text.lower()).encode("utf-8")).hexdigest()
            if norm_sig in seen_text_sigs:
                dup_removed += 1
                continue

            est_tok = estimate_tokens(text)
            wrap_tok = estimate_tokens(
                f'<UNTRUSTED_PATENT_EVIDENCE evidence_id="EV-00" publication_number="{pub}" '
                f'section="{ch.get("section", "UNKNOWN")}" chunk_id="{ch.get("chunk_id", "")}" '
                f'source_hash="0000000000000000">\n</UNTRUSTED_PATENT_EVIDENCE>'
            )
            eff_tok = est_tok + wrap_tok
            if patent_tokens_used + eff_tok > bcfg.max_tokens_per_patent:
                omitted_budget.append({
                    "publication_number": pub,
                    "chunk_id": str(ch.get("chunk_id") or ""),
                    "section_type": str(ch.get("section") or "UNKNOWN").upper(),
                    "estimated_tokens": eff_tok,
                    "reason": "PER_PATENT_TOKEN_BUDGET_EXCEEDED",
                })
                continue
            if tokens_used + wrapper_tokens_total + eff_tok > ev_budget:
                omitted_budget.append({
                    "publication_number": pub,
                    "chunk_id": str(ch.get("chunk_id") or ""),
                    "section_type": str(ch.get("section") or "UNKNOWN").upper(),
                    "estimated_tokens": eff_tok,
                    "reason": "GLOBAL_EVIDENCE_TOKEN_BUDGET_EXCEEDED",
                })
                continue

            seen_text_sigs.add(norm_sig)
            ev_counter += 1
            eid = f"EV-{ev_counter:02d}"
            sec_upper = str(ch.get("section") or "UNKNOWN").upper()
            claim_num = resolve_claim_number_from_metadata(text, p_meta) if sec_upper == "CLAIMS" else None

            chunk_hash = raw_hash or hashlib.sha256(text.encode("utf-8")).hexdigest()
            inj_hits = scan_text_for_injection_patterns(text)
            if inj_hits:
                injection_flags.append({
                    "evidence_id": eid,
                    "publication_number": pub,
                    "chunk_id": str(ch.get("chunk_id") or ""),
                    "matched_pattern_count": str(len(inj_hits)),
                })

            src_url = str(res_obj.source_url or "").strip() or None
            if src_url and not (src_url.startswith("https://") or src_url.startswith("http://")):
                src_url = None

            evidence_items.append(
                EvidenceItem(
                    evidence_id=eid,
                    publication_number=pub,
                    official_title=str(res_obj.title or "UNKNOWN"),
                    patent_family=fam_id,
                    section_type=sec_upper,
                    chunk_id=str(ch.get("chunk_id") or "UNKNOWN"),
                    claim_number=claim_num,
                    original_text=text,
                    verified_source_url=src_url,
                    source_coverage=str(res_obj.text_availability_status or "UNKNOWN"),
                    source_hash=chunk_hash,
                    retrieval_score=round(float(ch.get("score", sc)), 4),
                    evidence_eligibility_status="RAG_ELIGIBLE_VERIFIED_FULLTEXT",
                    internal_chunk_locator=str(ch.get("internal_chunk_locator") or ""),
                    source_document_locator=ch.get("source_document_locator"),
                    rerank_method=ranking_method,
                    estimated_tokens=est_tok,
                )
            )
            tokens_used += est_tok
            wrapper_tokens_total += wrap_tok
            patent_tokens_used += eff_tok
            patent_included_count += 1

        selected_patents_meta.append({
            "publication_number": pub,
            "official_title": str(res_obj.title or "UNKNOWN"),
            "patent_family": fam_id,
            "retrieval_score": round(float(sc), 4),
            "source_url": str(res_obj.source_url or "") or None,
            "source_name": str(res_obj.source_name or "UNKNOWN"),
            "source_verification_status": str(res_obj.source_verification_status or "UNKNOWN"),
            "text_availability_status": str(res_obj.text_availability_status or "UNKNOWN"),
            "has_claims": bool(res_obj.has_claims),
            "claims_count": int(res_obj.claims_count or 0),
            "rag_evidence_eligible": True,
            "included_evidence_passages": patent_included_count,
            "estimated_tokens_included": patent_tokens_used,
        })

    if excluded_pubs:
        scope_warnings.append(
            f"INELIGIBLE_EXCLUDED_BEFORE_TOPK: Excluded {len(excluded_pubs)} non-RAG-eligible "
            "(HTML_SNIPPET_VERIFIED_ONLY / unverified) records prior to Top-K selection."
        )
    if omitted_budget:
        scope_warnings.append(
            f"CONTEXT_BUDGET_OMISSIONS: Omitted {len(omitted_budget)} passages due to token budget "
            "(zero silent truncation)."
        )
    if user_exceeds:
        scope_warnings.append(
            f"USER_INVENTION_EXCEEDS_RESERVE: Estimated {user_inv_tokens} tokens > "
            f"reserve {bcfg.user_invention_reserve_tokens} tokens."
        )
    if injection_flags:
        scope_warnings.append(
            f"PROMPT_INJECTION_PATTERNS_FLAGGED: {len(injection_flags)} evidence passages contained "
            "directive-like text; wrapped strictly as untrusted data."
        )

    abstention = len(evidence_items) == 0
    abstention_reason: Optional[str] = None
    if abstention:
        if total_positive == 0:
            abstention_reason = "ZERO_MATCHES_NOT_NOVELTY"
        elif not eligible_ranked:
            abstention_reason = "ONLY_INELIGIBLE_HTML_OR_UNVERIFIED_MATCHES_FOUND"
        elif enable_relevance_filter and accepted_rel_count == 0:
            abstention_reason = "NO_RELEVANT_EVIDENCE_ABOVE_THRESHOLD"
        elif enable_relevance_filter and passage_rel_rejected > 0:
            abstention_reason = "NO_RELEVANT_PASSAGES_ABOVE_THRESHOLD"
        else:
            abstention_reason = "INSUFFICIENT_EVIDENCE_WITHIN_CONTEXT_BUDGET"
        scope_warnings.append(f"EVIDENCE_ABSTENTION: {abstention_reason}")

    budget_warnings: list[str] = []
    if not bcfg.evidence_budget_tokens:
        budget_warnings.append("ZERO_EVIDENCE_BUDGET")
    if omitted_budget:
        budget_warnings.append(f"{len(omitted_budget)} passages omitted explicitly (no silent truncation).")
    if user_exceeds:
        budget_warnings.append("User invention description exceeds reserved input token budget.")

    budget_report = ContextBudgetReport(
        model_context_limit_tokens=bcfg.model_context_limit_tokens,
        system_instruction_reserve_tokens=bcfg.system_instruction_reserve_tokens,
        user_invention_tokens_estimated=user_inv_tokens,
        output_reserve_tokens=bcfg.output_reserve_tokens,
        evidence_budget_tokens=bcfg.evidence_budget_tokens,
        evidence_tokens_used_estimated=tokens_used,
        total_prompt_tokens_estimated=(
            bcfg.system_instruction_reserve_tokens
            + bcfg.schema_reserve_tokens
            + user_inv_tokens
            + tokens_used
            + wrapper_tokens_total
        ),
        token_count_method=bcfg.token_count_method,
        is_exact_tokenizer=False,
        silent_truncation_applied=False,
        included_evidence_count=len(evidence_items),
        omitted_passages_due_to_budget=omitted_budget,
        user_invention_exceeds_reserve=user_exceeds,
        schema_reserve_tokens=bcfg.schema_reserve_tokens,
        wrapper_overhead_tokens_estimated=wrapper_tokens_total,
        dynamic_evidence_budget_used=ev_budget,
        warnings=budget_warnings,
    )

    ev_ms = (time.perf_counter() - t_ev0) * 1000.0
    # Finding E: separate candidate patents from patents that actually contributed >=1 passage
    contributing_patents = [p for p in selected_patents_meta if int(p.get("included_evidence_passages", 0)) > 0]
    contributing_fams = sorted({p["patent_family"] for p in contributing_patents})
    fam_clusters = sorted({p["patent_family"] for p in selected_patents_meta})

    return EvidenceBundle(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        query_original=prep.original_text,
        query_retrieval=retrieval_query,
        corpus_version=bm25_engine.corpus_version,
        ranking_method=ranking_method,
        ml_rerank_status=ml_status,
        candidate_pool_k=int(candidate_pool_k),
        max_patents=int(max_patents),
        max_patents_per_family=int(max_patents_per_family),
        total_positive_bm25_matches=int(total_positive),
        eligible_patents_count_in_corpus=eligible_total_in_corpus,
        excluded_ineligible_patents_before_selection=len(excluded_pubs),
        excluded_ineligible_sample_pubs=excluded_pubs[:10],
        selected_patents=selected_patents_meta,
        evidence_items=evidence_items,
        duplicate_passages_removed=dup_removed,
        family_clusters_represented=fam_clusters,
        budget_report=budget_report,
        abstention_triggered=abstention,
        abstention_reason=abstention_reason,
        scope_warnings=scope_warnings,
        injection_risk_flags=injection_flags,
        retrieval_latency_ms=round(ret_ms, 2),
        evidence_build_latency_ms=round(ev_ms, 2),
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        language_info=prep.to_dict(),
        retrieved_patent_count=len(bm25_all),
        selected_candidate_patent_count=len(selected_patents_meta),
        contributing_evidence_patent_count=len(contributing_patents),
        contributing_evidence_family_count=len(contributing_fams),
        evidence_passage_count=len(evidence_items),
        contributing_patents=contributing_patents,
        relevance_filter_applied=bool(enable_relevance_filter),
        relevance_threshold=float(min_relevance_threshold) if enable_relevance_filter else None,
        accepted_relevant_patents_count=accepted_rel_count,
        rejected_irrelevant_patents_count=rejected_rel_count,
        relevance_audit=relevance_audit,
    )
