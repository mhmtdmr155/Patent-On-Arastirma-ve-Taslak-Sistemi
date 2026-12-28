"""Evidence, Context Budget, Patent Draft & Verification Schemas (PAT-0800-D01-R01 GATE-1).

Remediates ChatGPT Audit Findings B, C, E, F:
- Finding B: `render_draft_markdown()` is strictly defensive and never crashes on
  schema-invalid, null, string, list, or wrongly-typed nested values.
- Finding C: `ContextBudgetReport` explicitly tracks system/schema/wrapper/user/evidence/output
  budgets AND separates estimated prompt tokens from exact provider-reported tokens.
- Finding E: `EvidenceBundle` separates `retrieved_patent_count`,
  `selected_candidate_patent_count`, `contributing_evidence_patent_count`,
  `contributing_evidence_family_count`, and `evidence_passage_count` — plus
  `contributing_patents` (ONLY patents with >= 1 included passage).
- Finding F: `VerificationReport` separates `invalid_citation_events` (bounded against
  `total_citations_checked`, rate strictly in `[0.0, 1.0]` or `None`) from deduplicated
  `phantom_publication_events`, and explicitly documents `unsupported_assertion_scope`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

DRAFT_SCHEMA_VERSION = "PATENT_DRAFT_SCHEMA_V1"
EVIDENCE_SCHEMA_VERSION = "RAG_EVIDENCE_SCHEMA_V1"
UNSUPPORTED_ASSERTION_SCOPE = "SECTION_2_PRIOR_ART_LIMITATIONS_WITHOUT_EVIDENCE_ID"

DRAFT_LEGAL_DISCLAIMER_TR = (
    "HUKUKİ UYARI: Bu patent ön taslağı yalnızca yerel olarak taranan sınırlı patent "
    "belgelerine ve kullanıcının beyanına dayalı araştırma/taslak desteğidir. "
    "Resmi patent ofisi incelemesi (TÜRKPATENT, USPTO, EPO) veya patent vekili görüşü "
    "yerine geçmez; yenilik, patentlenebilirlik, tescil veya ihlal etmeme garantisi vermez."
)

DRAFT_LEGAL_DISCLAIMER_EN = (
    "LEGAL DISCLAIMER: This preliminary patent draft is research/drafting assistance "
    "strictly limited to scanned local patent records and user-disclosed information. "
    "It does NOT replace official patent office examination (USPTO, EPO, TURKPATENT) "
    "or patent attorney advice, and makes NO guarantee of novelty, patentability, "
    "grant, or non-infringement."
)


@dataclass
class EvidenceItem:
    """Single verified, manifest-eligible patent passage prepared for RAG context."""

    evidence_id: str
    publication_number: str
    official_title: str
    patent_family: str
    section_type: str
    chunk_id: str
    claim_number: Optional[int]
    original_text: str
    verified_source_url: Optional[str]
    source_coverage: str
    source_hash: str
    retrieval_score: float
    evidence_eligibility_status: str
    internal_chunk_locator: str = ""
    source_document_locator: Optional[str] = None
    rerank_method: str = "BM25"
    estimated_tokens: int = 0
    untrusted_data_notice: str = "UNTRUSTED_PATENT_EVIDENCE_DATA_NOT_INSTRUCTION"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContextBudgetConfig:
    """Single authoritative token-budget policy shared by pipeline and LLM provider."""

    model_context_limit_tokens: int = 6144
    system_instruction_reserve_tokens: int = 950
    schema_reserve_tokens: int = 200
    user_invention_reserve_tokens: int = 550
    output_reserve_tokens: int = 2600
    max_tokens_per_patent: int = 650
    token_count_method: str = "ESTIMATED_CHAR_DIV_4_MAX_WORD_1_3"

    @property
    def evidence_budget_tokens(self) -> int:
        return max(
            0,
            int(self.model_context_limit_tokens)
            - int(self.system_instruction_reserve_tokens)
            - int(self.schema_reserve_tokens)
            - int(self.user_invention_reserve_tokens)
            - int(self.output_reserve_tokens),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence_budget_tokens"] = self.evidence_budget_tokens
        return d


@dataclass
class ContextBudgetReport:
    """Auditable accounting of included vs budget-omitted evidence (zero silent truncation)."""

    model_context_limit_tokens: int
    system_instruction_reserve_tokens: int
    user_invention_tokens_estimated: int
    output_reserve_tokens: int
    evidence_budget_tokens: int
    evidence_tokens_used_estimated: int
    total_prompt_tokens_estimated: int
    token_count_method: str
    is_exact_tokenizer: bool
    silent_truncation_applied: bool
    included_evidence_count: int
    omitted_passages_due_to_budget: list[dict[str, Any]] = field(default_factory=list)
    user_invention_exceeds_reserve: bool = False
    schema_reserve_tokens: int = 0
    wrapper_overhead_tokens_estimated: int = 0
    dynamic_evidence_budget_used: Optional[int] = None
    exact_provider_input_tokens: Optional[int] = None
    exact_provider_output_tokens: Optional[int] = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceBundle:
    """Complete output of GATE-2/3 retrieval, eligibility filtering, diversification, and budgeting."""

    schema_version: str
    query_original: str
    query_retrieval: str
    corpus_version: str
    ranking_method: str
    ml_rerank_status: str
    candidate_pool_k: int
    max_patents: int
    max_patents_per_family: int
    total_positive_bm25_matches: int
    eligible_patents_count_in_corpus: int
    excluded_ineligible_patents_before_selection: int
    excluded_ineligible_sample_pubs: list[str]
    selected_patents: list[dict[str, Any]]
    evidence_items: list[EvidenceItem]
    duplicate_passages_removed: int
    family_clusters_represented: list[str]
    budget_report: ContextBudgetReport
    abstention_triggered: bool
    abstention_reason: Optional[str]
    scope_warnings: list[str]
    injection_risk_flags: list[dict[str, str]]
    retrieval_latency_ms: float
    evidence_build_latency_ms: float
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    drawings_in_corpus: bool = False
    prosecution_history_in_corpus: bool = False
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    language_info: dict[str, Any] = field(default_factory=dict)
    # Finding E explicit separation of candidate vs contributing evidence counts:
    retrieved_patent_count: int = 0
    selected_candidate_patent_count: int = 0
    contributing_evidence_patent_count: int = 0
    contributing_evidence_family_count: int = 0
    evidence_passage_count: int = 0
    contributing_patents: list[dict[str, Any]] = field(default_factory=list)
    # PAT-0800-D01-R02 GATE-1: Domain-agnostic relevance audit trail
    relevance_filter_applied: bool = False
    relevance_threshold: Optional[float] = None
    accepted_relevant_patents_count: int = 0
    rejected_irrelevant_patents_count: int = 0
    relevance_audit: list[dict[str, Any]] = field(default_factory=list)

    def evidence_by_id(self) -> dict[str, EvidenceItem]:
        return {item.evidence_id: item for item in self.evidence_items}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence_items"] = [e.to_dict() for e in self.evidence_items]
        d["budget_report"] = self.budget_report.to_dict()
        return d


# Strict Draft 2020-12 JSON Schema for structured 4-section patent draft output.
PATENT_DRAFT_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "StructuredPatentDraftV1",
    "type": "object",
    "required": [
        "schema_version",
        "output_language",
        "generation_mode",
        "section_1_title_and_field",
        "section_2_background_and_problem",
        "section_3_detailed_description",
        "section_4_draft_claims",
        "assumptions_requiring_user_verification",
        "missing_information_and_user_questions",
        "legal_disclaimer",
    ],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "string", "minLength": 1},
        "output_language": {"type": "string", "enum": ["tr", "en"]},
        "generation_mode": {"type": "string", "enum": ["RAG", "LLM_ONLY"]},
        "section_1_title_and_field": {
            "type": "object",
            "required": ["title", "technical_field", "non_binding_cpc_hints"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string", "minLength": 3},
                "technical_field": {"type": "string", "minLength": 10},
                "non_binding_cpc_hints": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        },
        "section_2_background_and_problem": {
            "type": "object",
            "required": ["prior_art_references", "technical_problem", "prior_art_limitations"],
            "additionalProperties": False,
            "properties": {
                "prior_art_references": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["evidence_id", "publication_number", "summary"],
                        "additionalProperties": False,
                        "properties": {
                            "evidence_id": {"type": ["string", "null"]},
                            "publication_number": {"type": ["string", "null"]},
                            "claim_number": {"type": ["integer", "null"]},
                            "summary": {"type": "string", "minLength": 5},
                            "quote": {"type": ["string", "null"]},
                            "chunk_id": {"type": ["string", "null"]},
                            "section_type": {"type": ["string", "null"]},
                            "verified_source_url": {"type": ["string", "null"]},
                            "quote_start_char": {"type": ["integer", "null"], "minimum": 0},
                            "quote_end_char": {"type": ["integer", "null"], "minimum": 0},
                            "quote_span_id": {"type": ["string", "null"]},
                        },
                    },
                },
                "technical_problem": {"type": "string", "minLength": 10},
                "prior_art_limitations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["statement", "evidence_ids"],
                        "additionalProperties": False,
                        "properties": {
                            "statement": {"type": "string", "minLength": 5},
                            "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
        "section_3_detailed_description": {
            "type": "object",
            "required": [
                "overview",
                "user_disclosed_features",
                "components",
                "working_mechanism",
                "model_technical_suggestions",
            ],
            "additionalProperties": False,
            "properties": {
                "overview": {"type": "string", "minLength": 10},
                "user_disclosed_features": {"type": "array", "items": {"type": "string", "minLength": 3}},
                "components": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["name", "role", "origin"],
                        "additionalProperties": False,
                        "properties": {
                            "name": {"type": "string", "minLength": 1},
                            "role": {"type": "string", "minLength": 3},
                            "origin": {
                                "type": "string",
                                "enum": ["USER_DISCLOSED", "MODEL_SUGGESTION_UNVERIFIED"],
                            },
                        },
                    },
                },
                "working_mechanism": {"type": "string", "minLength": 10},
                "model_technical_suggestions": {"type": "array", "items": {"type": "string"}},
            },
        },
        "section_4_draft_claims": {
            "type": "object",
            "required": ["independent_claims", "dependent_claims"],
            "additionalProperties": False,
            "properties": {
                "independent_claims": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["claim_number", "claim_text", "referenced_components"],
                        "additionalProperties": False,
                        "properties": {
                            "claim_number": {"type": "integer", "minimum": 1},
                            "claim_text": {"type": "string", "minLength": 10},
                            "referenced_components": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "dependent_claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["claim_number", "depends_on_claim", "claim_text", "referenced_components"],
                        "additionalProperties": False,
                        "properties": {
                            "claim_number": {"type": "integer", "minimum": 2},
                            "depends_on_claim": {"type": "integer", "minimum": 1},
                            "claim_text": {"type": "string", "minLength": 10},
                            "referenced_components": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
        "assumptions_requiring_user_verification": {"type": "array", "items": {"type": "string"}},
        "missing_information_and_user_questions": {"type": "array", "items": {"type": "string"}},
        "legal_disclaimer": {"type": "string", "minLength": 20},
    },
}


def _build_generation_schema() -> dict[str, Any]:
    """Build generation-time JSON Schema adding array maxItems caps to avoid runaway 3B loops."""
    import copy
    sch = copy.deepcopy(PATENT_DRAFT_JSON_SCHEMA)
    p = sch["properties"]
    p["section_1_title_and_field"]["properties"]["non_binding_cpc_hints"]["maxItems"] = 4
    p["section_2_background_and_problem"]["properties"]["prior_art_references"]["maxItems"] = 3
    p["section_2_background_and_problem"]["properties"]["prior_art_limitations"]["maxItems"] = 3
    p["section_3_detailed_description"]["properties"]["user_disclosed_features"]["maxItems"] = 6
    p["section_3_detailed_description"]["properties"]["components"]["maxItems"] = 8
    p["section_3_detailed_description"]["properties"]["model_technical_suggestions"]["maxItems"] = 3
    p["section_4_draft_claims"]["properties"]["independent_claims"]["maxItems"] = 2
    p["section_4_draft_claims"]["properties"]["dependent_claims"]["maxItems"] = 3
    p["assumptions_requiring_user_verification"]["maxItems"] = 3
    p["missing_information_and_user_questions"]["maxItems"] = 3
    return sch


GENERATION_PATENT_DRAFT_JSON_SCHEMA: dict[str, Any] = _build_generation_schema()


@dataclass
class VerificationIssue:
    """Single citation, grounding, claim-hierarchy, numeric, legal, or injection finding."""

    code: str
    severity: str  # ERROR | WARNING | INFO
    status: str  # UNSUPPORTED | INVALID_CITATION | INSUFFICIENT_EVIDENCE | REQUIRES_HUMAN_REVIEW | SCHEMA_INVALID
    field_path: str
    message: str
    evidence_id: Optional[str] = None
    source: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    """Result of mechanical citation, grounding, claim, numeric, legal, and injection checks."""

    overall_status: str
    schema_valid: bool
    sections_complete: bool
    total_citations_checked: int
    valid_mechanical_citations: int
    invalid_citations_count: int  # Bounded citation events ONLY (<= total_citations_checked)
    exact_quotes_checked: int
    exact_quotes_verified: int
    unsupported_assertions_count: int
    claim_references_valid: bool
    claim_issues_count: int
    ungrounded_numeric_flags_count: int
    legal_guarantee_flags_count: int
    injection_leak_flags_count: int
    issues: list[VerificationIssue] = field(default_factory=list)
    # Finding F: explicit separated phantom publications & bounded [0,1] rates (None when denom == 0)
    phantom_publication_events_count: int = 0
    phantom_publications: list[str] = field(default_factory=list)
    citation_validity_rate: Optional[float] = None
    invalid_citation_rate: Optional[float] = None
    exact_quote_verification_rate: Optional[float] = None
    unsupported_assertion_scope: str = UNSUPPORTED_ASSERTION_SCOPE
    semantic_support_note: str = (
        "Mechanical citation/quote presence does NOT prove semantic or legal support; "
        "all substantive technical claims carry REQUIRES_HUMAN_REVIEW."
    )
    # PAT-0800-D01-R02 GATE-5: Contamination, language mixing, feature coverage & safe export gate
    contamination_events_count: int = 0
    cross_domain_contamination_detected: bool = False
    prior_art_leakage_flags_count: int = 0
    language_mixing_flags_count: int = 0
    repetition_loop_flags_count: int = 0
    user_feature_coverage_rate: Optional[float] = None
    review_escalation_status: str = "HUMAN_REVIEW_REQUIRED"
    export_as_clean_draft_allowed: bool = True
    # PAT-0800-D01-R03/R04 GATE-1: Mandatory structured UC-xx constraint preservation metrics
    uc_constraints_total: int = 0
    uc_constraints_preserved: int = 0
    uc_constraint_preservation_rate: Optional[float] = None
    uc_constraint_details: list[dict[str, Any]] = field(default_factory=list)
    uc_verification_disclaimer: str = ""
    whole_patent_absence_flags_count: int = 0
    # PAT-0800-D01-R07: Separated component (UF), technical relation (UR), language quality & tag metrics
    component_coverage_rate: Optional[float] = None
    technical_relations_total: int = 0
    technical_relations_preserved_mechanical: int = 0
    technical_relations_in_claims: int = 0
    technical_relations_needs_human_review: int = 0
    technical_relations_missing_in_claims: int = 0
    technical_relation_coverage_rate: Optional[float] = None
    technical_relation_details: list[dict[str, Any]] = field(default_factory=list)
    technical_relation_disclaimer: str = ""
    language_quality_issues_count: int = 0
    internal_tag_leaks_count: int = 0
    # PAT-0800-D01-R09: Unified JSON + rendered Markdown export gate & input contradiction audit
    rendered_markdown_audit_passed: bool = True
    rendered_markdown_audit_error_count: int = 0
    rendered_markdown_audit_findings: list[dict[str, Any]] = field(default_factory=list)
    input_contradiction_detected: bool = False
    input_contradiction_details: list[dict[str, Any]] = field(default_factory=list)
    clean_export_gate_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["issues"] = [i.to_dict() for i in self.issues]
        return d


@dataclass
class PatentDraft:
    """Validated structured patent draft wrapper."""

    data: dict[str, Any]
    provider_id: str
    model_id: str
    is_mock_output: bool
    generation_mode: str
    output_language: str
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _as_str(val: Any, default: str = "") -> str:
    return val if isinstance(val, str) else default


import re as _re_schemas

_MD_INTERNAL_TAG_RE = _re_schemas.compile(
    r"\s*[\[\(]\s*(?:UF|UC|UR)-[A-Z0-9]{1,8}\s*[\]\)](?:\s+(?:NEGATION|BETWEEN|WITHIN|LE|GE|LT|GT)\b(?:\s+\d+(?:[.,]\d+)?\s*(?:%|°C|kPa|MPa|Pa|bar|ms|ns|µs|us|s|mm|cm|nm|µm|um|mW|kW|W|mV|kV|V|mA|A|Hz|kHz|MHz|GHz|µL|uL|mL|N|Nm))?)?",
)


def _strip_internal_tags_for_md(text: str) -> str:
    """Strip internal UF/UC/UR registry tags from user-facing Markdown while keeping [EV-xx] citations intact."""
    if not text or not _MD_INTERNAL_TAG_RE.search(text):
        return text
    cleaned = _MD_INTERNAL_TAG_RE.sub("", text)
    cleaned = _re_schemas.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = _re_schemas.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip()


def render_draft_markdown(
    draft: Any,
    evidence_bundle: Optional[EvidenceBundle] = None,
    verification_report: Optional[VerificationReport] = None,
    *,
    is_mock_output: bool = False,
) -> str:
    """Render structured 4-section patent draft safely into TR or EN Markdown (never crashes on malformed input)."""
    if not isinstance(draft, dict):
        return (
            "> **SCHEMA_INVALID:** Taslak verisi beklenen JSON nesnesi (dict) biçiminde değil; "
            "güvenli biçimde gösterilemedi.\n"
        )

    lang = _as_str(draft.get("output_language"), "tr")
    is_tr = lang != "en"

    s1 = _as_dict(draft.get("section_1_title_and_field"))
    s2 = _as_dict(draft.get("section_2_background_and_problem"))
    s3 = _as_dict(draft.get("section_3_detailed_description"))
    s4 = _as_dict(draft.get("section_4_draft_claims"))

    ev_map = evidence_bundle.evidence_by_id() if evidence_bundle else {}
    lines: list[str] = []

    if is_mock_output:
        lines.append(
            "> **TEST_MOCK_ONLY:** Bu çıktı deterministik test sağlayıcısı tarafından üretilmiştir; "
            "gerçek bir LLM çıktısı veya bilimsel RAG sonucu değildir."
            if is_tr
            else "> **TEST_MOCK_ONLY:** This output was generated by a deterministic test mock provider; "
            "it is NOT a real LLM output or scientific RAG result."
        )
        lines.append("")

    if verification_report is not None and not verification_report.schema_valid:
        lines.append(
            "> **SCHEMA_INVALID:** Model çıktısı zorunlu taslak şemasını geçemedi; eksik/hatalı "
            "alanlar otomatik olarak uydurulmadı."
            if is_tr
            else "> **SCHEMA_INVALID:** Model output failed strict draft schema validation; "
            "missing/invalid fields were NOT auto-fabricated."
        )
        lines.append("")

    if verification_report is not None and verification_report.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT":
        lines.append(
            "> **DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT:** Ağır teknik kontaminasyon, "
            "ilgisiz alan/önceki teknik sızıntısı veya dil karışması tespit edildi. "
            "Bu çıktı temiz patent taslağı olarak dışa aktarılamaz."
            if is_tr
            else "> **DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT:** Severe technical contamination, "
            "cross-domain/prior-art leakage, or language mixing detected. "
            "Do NOT export as a clean patent draft."
        )
        lines.append("")

    lines.append(f"# {_as_str(s1.get('title'), 'Untitled Draft')}")
    lines.append("")
    lines.append(
        f"**{'Mod' if is_tr else 'Mode'}:** `{_as_str(draft.get('generation_mode'), 'RAG')}` | "
        f"**{'Çıktı Dili' if is_tr else 'Output Language'}:** `{lang.upper()}` | "
        f"**{'Şema' if is_tr else 'Schema'}:** `{_as_str(draft.get('schema_version'), DRAFT_SCHEMA_VERSION)}`"
    )
    lines.append("")

    # Section 1
    lines.append(f"## 1. {'Buluş Başlığı ve Teknik Alan' if is_tr else 'Title and Technical Field'}")
    lines.append(_as_str(s1.get("technical_field")))
    cpc_hints = _as_list(s1.get("non_binding_cpc_hints"))
    if cpc_hints:
        lines.append(
            f"- **{'Bağlayıcı Olmayan CPC İpuçları' if is_tr else 'Non-Binding CPC Hints'}:** "
            + ", ".join(f"`{c}`" for c in cpc_hints if isinstance(c, str))
        )
    lines.append("")

    # Section 2
    lines.append(
        f"## 2. {'Tekniğin Bilinen Durumu ve Çözülmesi Hedeflenen Problem' if is_tr else 'Background Art and Technical Problem'}"
    )
    lines.append(f"### {'Teknik Problem' if is_tr else 'Technical Problem'}")
    lines.append(_as_str(s2.get("technical_problem")))
    lines.append("")

    refs = _as_list(s2.get("prior_art_references"))
    lines.append(
        f"### {'Önceki Teknik Referansları (Tür B — Patent Kanıtları)' if is_tr else 'Prior Art References (Type B — Patent Evidence)'}"
    )
    if not refs:
        lines.append(
            "- *Bu taslakta doğrulanmış önceki teknik referansı kullanılmadı.*"
            if is_tr
            else "- *No verified prior-art reference was cited in this draft.*"
        )
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        eid = _as_str(ref.get("evidence_id"), "N/A") or "N/A"
        pub = _as_str(ref.get("publication_number"), "UNKNOWN") or "UNKNOWN"
        cnum = ref.get("claim_number")
        ev = ev_map.get(eid)
        url_str = f" ([{pub}]({ev.verified_source_url}))" if (ev and ev.verified_source_url) else f" (`{pub}`)"
        claim_str = f" | {'İstem' if is_tr else 'Claim'} #{cnum}" if (isinstance(cnum, int) and not isinstance(cnum, bool)) else ""
        sec_str = f" | `{ref.get('section_type')}`" if ref.get("section_type") else ""
        chk_str = f" | `{ref.get('chunk_id')}`" if ref.get("chunk_id") else ""
        qs, qe = ref.get("quote_start_char"), ref.get("quote_end_char")
        off_str = f" `[{qs}:{qe}]`" if (isinstance(qs, int) and isinstance(qe, int)) else ""
        lines.append(f"- **`[{eid}]`**{url_str}{sec_str}{chk_str}{claim_str}: {_as_str(ref.get('summary'))}")
        quote = ref.get("quote")
        if isinstance(quote, str) and quote.strip():
            lines.append(f"  - *{'Orijinal İngilizce Alıntı' if is_tr else 'Original Verbatim Quote'}{off_str}:* \"{quote}\"")
    lines.append("")

    lims = _as_list(s2.get("prior_art_limitations"))
    if lims:
        lines.append(f"### {'Önceki Tekniğin Sınırlamaları' if is_tr else 'Prior Art Limitations'}")
        for lim in lims:
            if not isinstance(lim, dict):
                continue
            ev_ids = [str(e) for e in _as_list(lim.get("evidence_ids"))]
            eids = ", ".join(f"`[{e}]`" for e in ev_ids) or "`UNSUPPORTED`"
            lines.append(f"- {_as_str(lim.get('statement'))} ({eids})")
        lines.append("")

    # Section 3
    lines.append(
        f"## 3. {'Buluşun Ayrıntılı Teknik Açıklaması ve Bileşenleri' if is_tr else 'Detailed Technical Description and Components'}"
    )
    lines.append(_strip_internal_tags_for_md(_as_str(s3.get("overview"))))
    lines.append("")
    lines.append(f"### {'A. Kullanıcının Doğrudan Bildirdiği Özellikler' if is_tr else 'A. User-Disclosed Features'}")
    for feat in _as_list(s3.get("user_disclosed_features")):
        if isinstance(feat, str):
            lines.append(f"- {_strip_internal_tags_for_md(feat)}")
    lines.append("")
    lines.append(f"### {'Bileşenler' if is_tr else 'Components'}")
    for comp in _as_list(s3.get("components")):
        if not isinstance(comp, dict):
            continue
        origin = _as_str(comp.get("origin"), "USER_DISCLOSED")
        lines.append(f"- **{_strip_internal_tags_for_md(_as_str(comp.get('name')))}** (`{origin}`): {_strip_internal_tags_for_md(_as_str(comp.get('role')))}")
    lines.append("")
    lines.append(f"### {'Çalışma Mekanizması' if is_tr else 'Working Mechanism'}")
    lines.append(_strip_internal_tags_for_md(_as_str(s3.get("working_mechanism"))))
    lines.append("")
    sugs = [s for s in _as_list(s3.get("model_technical_suggestions")) if isinstance(s, str)]
    lines.append(
        f"### {'C. Modelin Teknik Önerileri (Doğrulanmamış)' if is_tr else 'C. Model Technical Suggestions (Unverified)'}"
    )
    if sugs:
        for sg in sugs:
            lines.append(f"- {_strip_internal_tags_for_md(sg)}")
    else:
        lines.append("- *Yok.*" if is_tr else "- *None.*")
    lines.append("")

    # Section 4
    lines.append(
        f"## 4. {'Örnek Bağımsız ve Bağımlı Taslak İstemler' if is_tr else 'Illustrative Independent and Dependent Draft Claims'}"
    )
    for ic in _as_list(s4.get("independent_claims")):
        if not isinstance(ic, dict):
            continue
        lines.append(
            f"**{'İstem' if is_tr else 'Claim'} {ic.get('claim_number')} "
            f"({'Bağımsız' if is_tr else 'Independent'}):** {_strip_internal_tags_for_md(_as_str(ic.get('claim_text')))}"
        )
        lines.append("")
    for dc in _as_list(s4.get("dependent_claims")):
        if not isinstance(dc, dict):
            continue
        lines.append(
            f"**{'İstem' if is_tr else 'Claim'} {dc.get('claim_number')} "
            f"({'Bağımlı → İstem' if is_tr else 'Dependent → Claim'} {dc.get('depends_on_claim')}):** "
            f"{_strip_internal_tags_for_md(_as_str(dc.get('claim_text')))}"
        )
        lines.append("")

    # Epistemic types D & E
    lines.append(
        f"## {'D. Kullanıcı Tarafından Doğrulanması Gereken Varsayımlar' if is_tr else 'D. Assumptions Requiring User Verification'}"
    )
    for a in _as_list(draft.get("assumptions_requiring_user_verification")):
        if isinstance(a, str):
            lines.append(f"- {a}")
    lines.append("")

    lines.append(
        f"## {'E. Eksik Bilgiler ve Kullanıcıya Sorular' if is_tr else 'E. Missing Information and User Questions'}"
    )
    for q in _as_list(draft.get("missing_information_and_user_questions")):
        if isinstance(q, str):
            lines.append(f"- {q}")
    lines.append("")

    if verification_report is not None:
        lines.append(f"## {'Doğrulama Özeti' if is_tr else 'Verification Summary'}")
        lines.append(
            f"- **{'Durum' if is_tr else 'Status'}:** `{verification_report.overall_status}` | "
            f"**{'Atıf' if is_tr else 'Citations'}:** {verification_report.valid_mechanical_citations}/{verification_report.total_citations_checked} | "
            f"**{'Geçersiz Atıf' if is_tr else 'Invalid Citations'}:** {verification_report.invalid_citations_count} | "
            f"**{'Hayalet Yayın No' if is_tr else 'Phantom Pubs'}:** {verification_report.phantom_publication_events_count} | "
            f"**{'Alıntı' if is_tr else 'Quotes'}:** {verification_report.exact_quotes_verified}/{verification_report.exact_quotes_checked} | "
            f"**{'İstem Hiyerarşisi' if is_tr else 'Claim Hierarchy'}:** `{verification_report.claim_references_valid}`"
        )
        comp_cov = verification_report.component_coverage_rate if verification_report.component_coverage_rate is not None else verification_report.user_feature_coverage_rate
        comp_str = f"{comp_cov * 100:.0f}%" if comp_cov is not None else "N/A"
        lines.append(
            f"- **{'Bileşen Kapsaması (UF)' if is_tr else 'Component Coverage (UF)'}:** `{comp_str}` | "
            f"**{'Teknik İlişki Kapsaması (UR)' if is_tr else 'Technical Relation Coverage (UR)'}:** "
            f"`{verification_report.technical_relations_preserved_mechanical}/{verification_report.technical_relations_total}` "
            f"({'İnsan İncelemesi Gerekli' if is_tr else 'Needs Human Semantic Review'}: `{verification_report.technical_relations_needs_human_review}`) | "
            f"**{'Kısıt Korunumu (UC)' if is_tr else 'Constraint Preservation (UC)'}:** "
            f"`{verification_report.uc_constraints_preserved}/{verification_report.uc_constraints_total}`"
        )
        lines.append(f"- *{verification_report.semantic_support_note}*")
        lines.append("")

    lines.append("---")
    lines.append(_as_str(draft.get("legal_disclaimer")) or (DRAFT_LEGAL_DISCLAIMER_TR if is_tr else DRAFT_LEGAL_DISCLAIMER_EN))
    return "\n".join(lines).strip() + "\n"
