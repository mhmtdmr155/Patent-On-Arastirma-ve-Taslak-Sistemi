"""Reliable Citation Metadata Hydration & Deterministic Span-ID Quote Validator (PAT-0800-D01-R04 GATE-2).

Eliminates LLM fabrication of patent publication numbers AND verbatim-quote paraphrase typos
by constraining the LLM to choose from:
1. Call-specific `evidence_id` enum (NO `publication_number` field to fabricate).
2. Call-specific `quote_span_id` enum (`EV-01#S1`, `EV-01#S2`, ...) derived deterministically
   from `segment_evidence_passage(ev.original_text)`.

All official metadata (`publication_number`, `official_title`, `verified_source_url`, `chunk_id`,
`section_type`, `claim_number`, `source_hash`) AND `verbatim_english_quote` + exact
`(quote_start_char, quote_end_char)` offsets are then deterministically hydrated from the
verified `EvidenceBundle`.

Invariants:
- `ev.original_text[quote_start_char:quote_end_char] == verbatim_english_quote` for span-hydrated quotes.
- Invalid `evidence_id` or invalid `quote_span_id` is NEVER silently replaced or stripped.
- `prior_art_limitations[*].evidence_ids` enforces `minItems: 1` when evidence is present.
- Exact span match proves mechanical traceability ONLY, NOT semantic or legal support.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Optional

from src.drafting.schemas import EvidenceBundle

_WS_RE = re.compile(r"\s+")

HYDRATION_DISCLAIMER = (
    "Metadata and span hydration deterministically populate official patent identifiers, "
    "exact English quotes, and character offsets from verified local records using the "
    "LLM-selected evidence_id/quote_span_id. A 100% hydration rate reflects mechanical "
    "ID/span traceability ONLY and does NOT prove semantic or legal support."
)


def _norm_ws(txt: str) -> str:
    return _WS_RE.sub(" ", (txt or "").strip().lower()).strip(" \"'.,;:")


def segment_evidence_passage(text: str, *, max_span_chars: int = 240, min_span_chars: int = 20) -> list[dict[str, Any]]:
    """
    Deterministically segment an evidence passage into numbered verbatim spans with EXACT
    character offsets such that `text[start_char:end_char] == span["text"]` always holds.
    """
    src = str(text or "")
    if not src.strip():
        return []

    raw_ranges: list[tuple[int, int]] = []
    # Split on sentence boundaries (keeping decimal dots and patent labels intact)
    pos = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9(<\[])", src):
        if m.start() > pos:
            raw_ranges.append((pos, m.start()))
        pos = m.end()
    if pos < len(src):
        raw_ranges.append((pos, len(src)))

    # Sub-split very long patent claim sentences on `;` or `: ` so spans remain concise & quotable
    refined: list[tuple[int, int]] = []
    for st, en in raw_ranges:
        seg = src[st:en]
        if len(seg) <= max_span_chars:
            refined.append((st, en))
            continue
        sub_pos = 0
        sub_splits = list(re.finditer(r";\s+|\n+", seg))
        if not sub_splits:
            # Soft wrap on comma boundaries near max_span_chars
            cur = 0
            while cur < len(seg):
                if len(seg) - cur <= max_span_chars:
                    refined.append((st + cur, en))
                    break
                cut = seg.rfind(",", cur + min_span_chars, cur + max_span_chars)
                if cut <= cur:
                    cut = seg.rfind(" ", cur + min_span_chars, cur + max_span_chars)
                if cut <= cur:
                    cut = cur + max_span_chars
                refined.append((st + cur, st + cut))
                cur = cut + 1
            continue
        for sm in sub_splits:
            if sm.start() > sub_pos:
                refined.append((st + sub_pos, st + sm.start()))
            sub_pos = sm.end()
        if sub_pos < len(seg):
            refined.append((st + sub_pos, en))

    spans: list[dict[str, Any]] = []
    for st, en in refined:
        raw_slice = src[st:en]
        lead_ws = len(raw_slice) - len(raw_slice.lstrip())
        trail_ws = len(raw_slice) - len(raw_slice.rstrip())
        cs = st + lead_ws
        ce = en - trail_ws
        if ce <= cs:
            continue
        cleaned = src[cs:ce]
        if len(cleaned) < min_span_chars and spans:
            # Merge tiny trailing header/fragment into previous span to keep spans meaningful
            prev = spans[-1]
            if (ce - prev["start_char"]) <= max_span_chars + 120:
                prev["end_char"] = ce
                prev["text"] = src[prev["start_char"] : ce]
                continue
        if len(cleaned) < 8:
            continue
        spans.append({
            "span_id": f"S{len(spans) + 1}",
            "start_char": cs,
            "end_char": ce,
            "text": cleaned,
        })

    if not spans:
        cs = len(src) - len(src.lstrip())
        ce = len(src.rstrip())
        if ce > cs:
            spans.append({"span_id": "S1", "start_char": cs, "end_char": ce, "text": src[cs:ce]})
    return spans


def build_span_index_for_bundle(evidence_bundle: Optional[EvidenceBundle]) -> dict[str, list[dict[str, Any]]]:
    """Return `{evidence_id: [span_dicts...]}` deterministically for all items in a bundle."""
    if evidence_bundle is None:
        return {}
    return {
        item.evidence_id: segment_evidence_passage(item.original_text)
        for item in evidence_bundle.evidence_items
    }


def build_stage_b_schema(
    valid_evidence_ids: list[str],
    *,
    valid_span_ids_by_ev: Optional[dict[str, list[str]]] = None,
    structured_r05: bool = False,
) -> dict[str, Any]:
    """
    Build call-specific Stage B JSON Schema constraining `evidence_id` (and optionally
    `quote_span_id`) to exact enums present in the current `EvidenceBundle`.

    - When `structured_r05=True` (PAT-0800-D01-R05 GATE-2 default): eliminates free-form
      `prior_art_limitations` completely! The LLM outputs ONLY structured positive facts
      (`disclosed_feature`, `relevance_to_invention`, `support_status`, `human_review_required`),
      and passage-scoped framing is assembled deterministically during hydration.
    - When `valid_span_ids_by_ev` is provided: the model selects `quote_span_id`
      (e.g., `"EV-01#S2"` or `null`) instead of hand-typing quotes.
    """
    eid_schema: dict[str, Any] = (
        {"type": "string", "enum": list(valid_evidence_ids)}
        if valid_evidence_ids
        else {"type": "null"}
    )
    eids_items: dict[str, Any] = (
        {"type": "string", "enum": list(valid_evidence_ids)}
        if valid_evidence_ids
        else {"type": "string"}
    )
    lim_eids_schema: dict[str, Any] = {
        "type": "array",
        "maxItems": min(3, max(1, len(valid_evidence_ids))),
        "items": eids_items,
    }
    if valid_evidence_ids:
        lim_eids_schema["minItems"] = 1

    use_span_ids = valid_span_ids_by_ev is not None
    if use_span_ids:
        all_span_tokens: list[str] = []
        for eid in valid_evidence_ids:
            for sid in (valid_span_ids_by_ev or {}).get(eid, []):
                all_span_tokens.append(f"{eid}#{sid}")
        quote_prop_name = "quote_span_id"
        quote_prop_schema: dict[str, Any] = (
            {"type": ["string", "null"], "enum": all_span_tokens + [None]}
            if all_span_tokens
            else {"type": "null"}
        )
    else:
        quote_prop_name = "verbatim_english_quote"
        quote_prop_schema = {"type": ["string", "null"]}

    if structured_r05:
        r05_analyses_schema: dict[str, Any] = {
            "type": "array",
            "maxItems": min(3, max(1, len(valid_evidence_ids))),
            "items": {
                "type": "object",
                "required": [
                    "statement_id",
                    "evidence_id",
                    quote_prop_name,
                    "disclosed_feature",
                    "relevance_to_invention",
                    "support_status",
                    "human_review_required",
                ],
                "additionalProperties": False,
                "properties": {
                    "statement_id": {"type": "string", "minLength": 2},
                    "evidence_id": eid_schema,
                    quote_prop_name: quote_prop_schema,
                    "disclosed_feature": {"type": "string", "minLength": 10, "maxLength": 500},
                    "relevance_to_invention": {"type": "string", "minLength": 10, "maxLength": 500},
                    "support_status": {
                        "type": "string",
                        "enum": ["SUPPORTED_BY_PASSAGE", "ABSTAIN_INSUFFICIENT"],
                    },
                    "human_review_required": {"type": "boolean", "enum": [True]},
                },
            },
        }
        if valid_evidence_ids:
            r05_analyses_schema["minItems"] = 1
        return {
            "type": "object",
            "required": ["prior_art_analyses"],
            "additionalProperties": False,
            "properties": {
                "prior_art_analyses": r05_analyses_schema,
            },
        }

    analyses_schema: dict[str, Any] = {
        "type": "array",
        "maxItems": min(4, max(1, len(valid_evidence_ids))),
        "items": {
            "type": "object",
            "required": [
                "statement_id",
                "evidence_id",
                quote_prop_name,
                "technical_explanation",
                "support_status",
            ],
            "additionalProperties": False,
            "properties": {
                "statement_id": {"type": "string", "minLength": 2},
                "evidence_id": eid_schema,
                quote_prop_name: quote_prop_schema,
                "technical_explanation": {"type": "string", "minLength": 8},
                "support_status": {
                    "type": "string",
                    "enum": ["SUPPORTED_BY_PASSAGE", "ABSTAIN_INSUFFICIENT"],
                },
            },
        },
    }
    if valid_evidence_ids:
        analyses_schema["minItems"] = 1

    return {
        "type": "object",
        "required": ["technical_problem", "prior_art_analyses", "prior_art_limitations"],
        "additionalProperties": False,
        "properties": {
            "technical_problem": {"type": "string", "minLength": 10},
            "prior_art_analyses": analyses_schema,
            "prior_art_limitations": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "required": ["statement_id", "statement", "evidence_ids", "passage_scope_caveat"],
                    "additionalProperties": False,
                    "properties": {
                        "statement_id": {"type": "string", "minLength": 2},
                        "statement": {"type": "string", "minLength": 8},
                        "evidence_ids": lim_eids_schema,
                        "passage_scope_caveat": {"type": "string", "minLength": 5},
                    },
                },
            },
        },
    }


@dataclass
class HydratedPriorArtResult:
    """Separates raw LLM Stage B choices from deterministically hydrated metadata and spans."""

    raw_stage_b: dict[str, Any]
    hydrated_prior_art_references: list[dict[str, Any]]
    hydrated_prior_art_limitations: list[dict[str, Any]]
    hydrated_evidence_records: list[dict[str, Any]]
    technical_problem: str
    total_references_checked: int
    valid_id_count: int
    invalid_id_count: int
    abstained_count: int
    quotes_provided_count: int
    quotes_verified_exact_count: int
    citation_coverage_rate: Optional[float]
    quote_coverage_rate: Optional[float]
    quote_verification_rate: Optional[float]
    invalid_id_rate: Optional[float]
    hydration_completeness_rate: Optional[float]
    issues: list[dict[str, Any]] = field(default_factory=list)
    hydration_disclaimer: str = HYDRATION_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _locate_quote_offsets(source_text: str, quote_text: str) -> Optional[tuple[int, int]]:
    """Locate exact (or whitespace-normalized) substring character offsets inside `source_text`."""
    if not quote_text or not source_text:
        return None
    pos = source_text.find(quote_text)
    if pos >= 0:
        return pos, pos + len(quote_text)
    # Whitespace-flexible exact match via regex
    words = [re.escape(w) for w in quote_text.strip().split() if w]
    if not words:
        return None
    pat = re.compile(r"\s+".join(words), re.IGNORECASE)
    m = pat.search(source_text)
    if m:
        return m.start(), m.end()
    return None


def hydrate_prior_art_citations(
    raw_stage_b: dict[str, Any],
    evidence_bundle: Optional[EvidenceBundle],
    *,
    output_language: str = "tr",
) -> HydratedPriorArtResult:
    """
    Deterministically hydrate official patent metadata AND exact quote text/offsets from
    `evidence_bundle` using the LLM's selected `evidence_id` / `quote_span_id`.
    Supports both legacy R04 items (`technical_explanation`) and R05 structured items
    (`disclosed_feature` + `relevance_to_invention`, assembling passage-scoped TR/EN framing
    deterministically without free-form whole-patent absence claims!).
    NEVER substitutes an invalid ID or invalid span ID silently.
    """
    is_tr = str(output_language or "tr").lower() != "en"
    ev_map = evidence_bundle.evidence_by_id() if evidence_bundle else {}
    span_index = build_span_index_for_bundle(evidence_bundle)
    span_lookup: dict[str, dict[str, dict[str, Any]]] = {
        eid: {sp["span_id"]: sp for sp in sps}
        for eid, sps in span_index.items()
    }

    analyses = raw_stage_b.get("prior_art_analyses") if isinstance(raw_stage_b, dict) else []
    if not isinstance(analyses, list):
        analyses = []
    limitations = raw_stage_b.get("prior_art_limitations") if isinstance(raw_stage_b, dict) else []
    if not isinstance(limitations, list):
        limitations = []
    tech_prob = str((raw_stage_b or {}).get("technical_problem") or "").strip() if isinstance(raw_stage_b, dict) else ""

    refs_out: list[dict[str, Any]] = []
    hydrated_meta_records: list[dict[str, Any]] = []
    lims_out: list[dict[str, Any]] = []
    seen_r05_lim_eids: set[str] = set()
    issues: list[dict[str, Any]] = []

    total_checked = 0
    valid_ids = 0
    invalid_ids = 0
    abstained = 0
    quotes_provided = 0
    quotes_verified = 0
    hydrated_complete = 0

    for idx, item in enumerate(analyses):
        if not isinstance(item, dict):
            continue
        stmt_id = str(item.get("statement_id") or f"PA-{idx + 1:02d}")
        sup_status = str(item.get("support_status") or "SUPPORTED_BY_PASSAGE")
        eid = item.get("evidence_id")
        raw_span_id = item.get("quote_span_id")
        raw_quote = item.get("verbatim_english_quote")
        is_r05_item = ("disclosed_feature" in item) or ("relevance_to_invention" in item)
        disclosed_feat = str(item.get("disclosed_feature") or "").strip()
        relevance_note = str(item.get("relevance_to_invention") or "").strip()
        human_rev_req = bool(item.get("human_review_required", True))
        if is_r05_item:
            explanation = disclosed_feat
        else:
            explanation = str(item.get("technical_explanation") or "").strip()

        if sup_status == "ABSTAIN_INSUFFICIENT":
            abstained += 1
            issues.append({
                "statement_id": stmt_id,
                "code": "MODEL_ABSTAINED_INSUFFICIENT_EVIDENCE",
                "evidence_id": eid,
            })
            continue

        total_checked += 1
        if not isinstance(eid, str) or eid not in ev_map:
            invalid_ids += 1
            issues.append({
                "statement_id": stmt_id,
                "code": "INVALID_EVIDENCE_ID_NOT_REPLACED",
                "evidence_id": eid,
            })
            refs_out.append({
                "evidence_id": str(eid) if eid is not None else None,
                "publication_number": None,
                "claim_number": None,
                "summary": explanation or "Invalid evidence_id selected by model.",
                "quote": raw_quote if isinstance(raw_quote, str) else None,
                "quote_span_id": str(raw_span_id) if isinstance(raw_span_id, str) else None,
            })
            continue

        ev = ev_map[eid]
        valid_ids += 1
        quote_clean: Optional[str] = None
        quote_ok: Optional[bool] = None
        q_start: Optional[int] = None
        q_end: Optional[int] = None
        q_span_used: Optional[str] = None

        if isinstance(raw_span_id, str) and raw_span_id.strip():
            tok = raw_span_id.strip()
            quotes_provided += 1
            parts = tok.split("#", 1)
            if len(parts) != 2 or parts[0] != eid or parts[1] not in span_lookup.get(eid, {}):
                quote_ok = False
                q_span_used = tok
                issues.append({
                    "statement_id": stmt_id,
                    "code": "INVALID_QUOTE_SPAN_ID",
                    "evidence_id": eid,
                    "quote_span_id": tok,
                })
                # Keep non-matching sentinel so verifier does NOT silently drop the error!
                quote_clean = f"[INVALID_SPAN_ID:{tok}]"
            else:
                sp = span_lookup[eid][parts[1]]
                quote_clean = sp["text"]
                q_start = int(sp["start_char"])
                q_end = int(sp["end_char"])
                q_span_used = tok
                quote_ok = (ev.original_text[q_start:q_end] == quote_clean)
                if quote_ok:
                    quotes_verified += 1
                else:
                    issues.append({
                        "statement_id": stmt_id,
                        "code": "SPAN_OFFSET_SLICE_MISMATCH",
                        "evidence_id": eid,
                        "quote_span_id": tok,
                    })
        elif isinstance(raw_quote, str) and raw_quote.strip():
            quote_clean = raw_quote.strip()
            quotes_provided += 1
            nq = _norm_ws(quote_clean)
            if len(nq) >= 8 and nq in _norm_ws(ev.original_text):
                quotes_verified += 1
                quote_ok = True
                loc = _locate_quote_offsets(ev.original_text, quote_clean)
                if loc:
                    q_start, q_end = loc
            else:
                quote_ok = False
                issues.append({
                    "statement_id": stmt_id,
                    "code": "VERBATIM_QUOTE_NOT_SUBSTRING",
                    "evidence_id": eid,
                })

        if is_r05_item:
            feat_clean = disclosed_feat.rstrip(".")
            rel_clean = relevance_note.rstrip(".")
            if is_tr:
                summary_text = (
                    f"İncelenen [{ev.evidence_id}] pasajı şu teknik özelliği açıklamaktadır: "
                    f"{feat_clean}. Kullanıcı buluşuyla teknik ilişki: {rel_clean}."
                )
            else:
                summary_text = (
                    f"The examined passage [{ev.evidence_id}] discloses the following technical feature: "
                    f"{feat_clean}. Technical relationship to the user invention: {rel_clean}."
                )
            if ev.evidence_id not in seen_r05_lim_eids:
                seen_r05_lim_eids.add(ev.evidence_id)
                lim_stmt = (
                    f"İncelenen [{ev.evidence_id}] pasajı yalnızca alıntılanan teknik özelliği açıklamaktadır; "
                    f"bu sınırlı pasajdan belgenin tamamında başka bir özelliğin bulunup bulunmadığı sonucu "
                    f"çıkarılamaz. (İnsan incelemesi zorunludur.)"
                    if is_tr
                    else f"The examined passage [{ev.evidence_id}] discloses only the quoted technical feature; "
                    f"this limited passage cannot establish whether other features are present or absent across "
                    f"the entire patent document. (Human review required.)"
                )
                lims_out.append({"statement": lim_stmt, "evidence_ids": [ev.evidence_id]})
        else:
            summary_text = explanation

        hydrated_rec = {
            "statement_id": stmt_id,
            "evidence_id": ev.evidence_id,
            "publication_number": ev.publication_number,
            "official_title": ev.official_title,
            "source_url": ev.verified_source_url,
            "chunk_id": ev.chunk_id,
            "section_type": ev.section_type,
            "claim_number": ev.claim_number,
            "source_hash": ev.source_hash,
            "internal_chunk_locator": ev.internal_chunk_locator,
            "source_document_locator": ev.source_document_locator,
            "quote_span_id": q_span_used,
            "quote_start_char": q_start,
            "quote_end_char": q_end,
            "verbatim_english_quote": quote_clean,
            "quote_exact_match": quote_ok,
            "technical_explanation": summary_text,
            "disclosed_feature": disclosed_feat if is_r05_item else None,
            "relevance_to_invention": relevance_note if is_r05_item else None,
            "human_review_required": human_rev_req,
            "support_status": sup_status,
            "hydration_source": "DETERMINISTIC_METADATA_AND_SPAN_HYDRATION_V3_R05" if is_r05_item else "DETERMINISTIC_METADATA_AND_SPAN_HYDRATION_V2",
            "semantic_support_note": "EXACT_SPAN_MATCH_DOES_NOT_PROVE_SEMANTIC_SUPPORT",
        }
        if all(hydrated_rec.get(k) for k in ("publication_number", "official_title", "chunk_id", "section_type", "source_hash")):
            hydrated_complete += 1
        hydrated_meta_records.append(hydrated_rec)

        refs_out.append({
            "evidence_id": ev.evidence_id,
            "publication_number": ev.publication_number,
            "claim_number": ev.claim_number,
            "chunk_id": ev.chunk_id,
            "section_type": ev.section_type,
            "verified_source_url": ev.verified_source_url,
            "summary": summary_text,
            "quote": quote_clean,
            "quote_span_id": q_span_used,
            "quote_start_char": q_start,
            "quote_end_char": q_end,
        })

    for idx, lim in enumerate(limitations):
        if not isinstance(lim, dict):
            continue
        stmt_text = str(lim.get("statement") or "").strip()
        caveat = str(lim.get("passage_scope_caveat") or "").strip()
        raw_eids = lim.get("evidence_ids") if isinstance(lim.get("evidence_ids"), list) else []
        clean_eids = [str(e) for e in raw_eids if isinstance(e, str)]
        combined_stmt = stmt_text
        if caveat and caveat.lower() not in stmt_text.lower():
            combined_stmt = f"{stmt_text} ({caveat})"
        if combined_stmt:
            lims_out.append({
                "statement": combined_stmt,
                "evidence_ids": clean_eids,
            })

    total_stmts = total_checked + abstained
    return HydratedPriorArtResult(
        raw_stage_b=raw_stage_b,
        hydrated_prior_art_references=refs_out,
        hydrated_prior_art_limitations=lims_out,
        hydrated_evidence_records=hydrated_meta_records,
        technical_problem=tech_prob,
        total_references_checked=total_checked,
        valid_id_count=valid_ids,
        invalid_id_count=invalid_ids,
        abstained_count=abstained,
        quotes_provided_count=quotes_provided,
        quotes_verified_exact_count=quotes_verified,
        citation_coverage_rate=round(valid_ids / total_stmts, 4) if total_stmts > 0 else None,
        quote_coverage_rate=round(quotes_provided / valid_ids, 4) if valid_ids > 0 else None,
        quote_verification_rate=round(quotes_verified / quotes_provided, 4) if quotes_provided > 0 else None,
        invalid_id_rate=round(invalid_ids / total_checked, 4) if total_checked > 0 else None,
        hydration_completeness_rate=round(hydrated_complete / valid_ids, 4) if valid_ids > 0 else None,
        issues=issues,
    )
