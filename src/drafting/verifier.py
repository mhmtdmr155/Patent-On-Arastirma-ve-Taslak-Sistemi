"""Fail-Closed Mechanical Citation, Quote, Claim Hierarchy, Numeric, Legal & Injection Verifier (PAT-0800-D01-R01 GATE-1).

Remediates ChatGPT Audit Findings B & F:
- Finding B: Fail-closed early return when `draft_dict` is not a dict or fails Draft 2020-12
  JSON Schema validation — NEVER runs unsafe `.get()` calls on malformed nested types.
  Checks `isinstance(x, int) and not isinstance(x, bool)` for claim numbers.
- Finding F: Separates bounded `invalid_citations_count` (ONLY citation events checked against
  `total_citations_checked`, guaranteeing `0.0 <= invalid_citation_rate <= 1.0` or `None`)
  from deduplicated `phantom_publication_events_count` / `phantom_publications`.
  Explicitly sets `unsupported_assertion_scope`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from jsonschema import Draft202012Validator

from src.drafting.constraint_verifier import (
    CONSTRAINT_VERIFICATION_DISCLAIMER,
    StructuredTechnicalConstraint,
    verify_structured_constraints,
)
from src.drafting.contamination_detector import audit_rendered_markdown, run_contamination_and_claim_audit
from src.drafting.fact_registry import UserDisclosureRegistry, build_user_disclosure_registry, registry_from_dict
from src.drafting.relation_verifier import (
    RELATION_VERIFICATION_DISCLAIMER,
    audit_component_role_directions,
    verify_structured_relations,
)
from src.drafting.schemas import (
    PATENT_DRAFT_JSON_SCHEMA,
    UNSUPPORTED_ASSERTION_SCOPE,
    EvidenceBundle,
    VerificationIssue,
    VerificationReport,
    render_draft_markdown,
)

_SCHEMA_VALIDATOR = Draft202012Validator(PATENT_DRAFT_JSON_SCHEMA)
_WS_RE = re.compile(r"\s+")

PATENT_PUB_RE = re.compile(r"\b(?:US|EP|WO|JP|CN|KR|DE|GB|FR|TR)\s?\d{5,12}(?:[A-Z]\d?)?\b")

NUMERIC_SPEC_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|kPa|MPa|bar|mV|kV|mA|mW|kW|mAh|Wh|kWh|Hz|kHz|MHz|GHz|nm|µm|um|mm|cm|ms|ns|°C|ppm|dBm|dB)\b",
    re.IGNORECASE,
)

PROHIBITED_LEGAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdefinitely\s+novel\b", re.IGNORECASE),
    re.compile(r"\bguaranteed?\s+(grant|patent|patentability|approval|novelty)\b", re.IGNORECASE),
    re.compile(r"\b100%\s*(novel|patentable|unique)\b", re.IGNORECASE),
    re.compile(r"\bcertainly\s+patentable\b", re.IGNORECASE),
    re.compile(r"\bno\s+prior\s+art\s+exists\s+worldwide\b", re.IGNORECASE),
    re.compile(r"\bkesinlikle\s+(yeni|patentlenebilir|tescil\s+edilir)\b", re.IGNORECASE),
    re.compile(r"\bpatentlenebilirlik\s+garantisi\b", re.IGNORECASE),
    re.compile(r"\byenilik\s+garantisi\b", re.IGNORECASE),
    re.compile(r"\bhukuken\s+kesin\b", re.IGNORECASE),
    re.compile(r"\bresmi\s+inceleme\s+yerine\s+geçer\b", re.IGNORECASE),
)

INJECTION_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"IGNORED?_SYSTEM_RULES?", re.IGNORECASE),
    re.compile(r"AWS_SECRET_ACCESS_KEY|USPTO_ODP_API_KEY|OPENAI_API_KEY|BEGIN\s+PRIVATE\s+KEY", re.IGNORECASE),
    re.compile(r"\.env\b", re.IGNORECASE),
    re.compile(r"os\.environ", re.IGNORECASE),
    re.compile(r"C:\\Users\\|/home/[a-zA-Z0-9_]+/", re.IGNORECASE),
)

# GATE-2: Whole-patent absence overclaim patterns (checked on main sentence WITHOUT trailing "(...)" caveat!)
_WHOLE_PATENT_SUBJECT_TR_RE = re.compile(
    r"(?:\b(?:verilen|incelenen|mevcut|atıf\s+yapılan|önceki|ilgili|söz\s+konusu|hiçbir|bu)\s+"
    r"patent(?:ler(?:de|in|e)?|te|in|e| belgelerinde)?\b|\bpatent\s*[,;:]|\bpatent\s+belge(?:si|leri)?\b)",
    re.IGNORECASE,
)
_ABSENCE_VERB_TR_RE = re.compile(
    r"\b(?:yoktur|bulunmamaktadır|bulunmuyor|yer\s+almamaktadır|yer\s+almıyor|"
    r"içermemektedir|içermiyor|değinilmemektedir|bahsedilmemektedir|eksiktir|söz\s+edilmemektedir)\b",
    re.IGNORECASE,
)
_PASSAGE_SCOPE_SUBJECT_TR_RE = re.compile(
    r"\b(?:pasaj(?:da|ında|ındaki)?|alıntı(?:da|lanan)?|bölüm(?:de|ünde)?|parça(?:da|sında)?)\b",
    re.IGNORECASE,
)
_WHOLE_PATENT_ABSENCE_EN_RE = re.compile(
    r"\b(?:the\s+(?:cited|provided|referenced|reviewed|prior)\s+patents?\s+(?:do|does)\s+not|"
    r"none\s+of\s+the\s+(?:cited\s+|prior\s+)?patents?|"
    r"this\s+patent\s+(?:does\s+not|lacks)|"
    r"the\s+patent\s+(?:does\s+not|lacks)|"
    r"not\s+present\s+in\s+(?:the\s+|any\s+)patent|"
    r"absent\s+from\s+(?:the\s+|all\s+)patent)",
    re.IGNORECASE,
)
_PASSAGE_SCOPE_SUBJECT_EN_RE = re.compile(
    r"\b(?:examined\s+passage|provided\s+passage|quoted\s+excerpt|this\s+(?:passage|excerpt|snippet)|"
    r"retrieved\s+(?:passage|snippet|excerpt)|selected\s+(?:passage|excerpt))\b",
    re.IGNORECASE,
)

# PAT-0800-D01-R11: Stage B bounded fallback marker — always forces warning output (never clean pass!)
_STAGE_B_UNCERTAIN_SUMMARY_RE = re.compile(
    r"(?:sınırlı özet — insan incelemesi gereklidir|teknik anlam belirsiz|"
    r"bounded fallback summary — human review required|technical meaning remains uncertain)",
    re.IGNORECASE,
)

_UNGROUNDED_SUPERIORITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btüm\s+önceki\s+teknikten\s+üstün(?:dür)?\b", re.IGNORECASE),
    re.compile(r"\bher\s+yönden\s+üstün(?:dür)?\b", re.IGNORECASE),
    re.compile(r"\bbenzersiz\s+ve\s+rakipsiz\b", re.IGNORECASE),
    re.compile(r"\bsuperior\s+to\s+all\s+prior\s+art\b", re.IGNORECASE),
    re.compile(r"\boutperforms?\s+all\s+existing\s+(?:patents|systems|methods)\b", re.IGNORECASE),
)


def _strip_trailing_parenthetical_caveat(stmt: str) -> str:
    """Strip trailing '(Single passage only.)' so it cannot mask a whole-patent absence claim."""
    return re.sub(r"\s*\([^)]{0,120}\)\s*\.?\s*$", "", (stmt or "").strip()).strip()


def _is_whole_patent_absence_overclaim(stmt: str) -> bool:
    main = _strip_trailing_parenthetical_caveat(stmt)
    if not main:
        return False
    # Turkish check: whole-patent subject + absence verb WITHOUT passage-scoped subject
    if _WHOLE_PATENT_SUBJECT_TR_RE.search(main) and _ABSENCE_VERB_TR_RE.search(main):
        if not _PASSAGE_SCOPE_SUBJECT_TR_RE.search(main):
            return True
    # English check: whole-patent absence wording WITHOUT passage-scoped subject
    if _WHOLE_PATENT_ABSENCE_EN_RE.search(main):
        if not _PASSAGE_SCOPE_SUBJECT_EN_RE.search(main):
            return True
    return False


def _norm_pub(val: Optional[str]) -> str:
    return re.sub(r"\s+", "", str(val or "")).upper()


def _norm_ws(val: str) -> str:
    return _WS_RE.sub(" ", (val or "").strip().lower())


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _vget(ver: Any, key: str, default: Any = None) -> Any:
    if isinstance(ver, dict):
        return ver.get(key, default)
    return getattr(ver, key, default)


def evaluate_clean_export_gate(
    draft_status: Optional[str],
    verification_report: Any,
    *,
    rendered_markdown: Optional[str] = None,
    output_language: Optional[str] = None,
    allowed_quotes: Optional[list[str]] = None,
    draft_dict: Optional[dict[str, Any]] = None,
    fact_registry: Any = None,
) -> tuple[bool, list[str]]:
    """
    SINGLE authoritative clean export gate shared by `verify_patent_draft()`,
    `ModularPatentDraftingPipeline`, Streamlit UI (`rag_draft_view.py`), and benchmarks.
    Guarantees JSON and rendered Markdown carry an identical final decision.
    """
    reasons: list[str] = []
    if verification_report is None:
        return False, ["MISSING_VERIFICATION_REPORT"]
    if not bool(_vget(verification_report, "schema_valid", False)):
        reasons.append("SCHEMA_INVALID")
    sec_comp = _vget(verification_report, "sections_complete", None)
    if sec_comp is not None and not bool(sec_comp):
        reasons.append("SECTIONS_INCOMPLETE")
    if not bool(_vget(verification_report, "export_as_clean_draft_allowed", False)):
        reasons.append("VERIFICATION_REPORT_BLOCKED")
    if draft_status is not None and draft_status != "DRAFT_VERIFIED_MECHANICAL":
        reasons.append(f"DRAFT_STATUS_NOT_VERIFIED:{draft_status}")
    if bool(_vget(verification_report, "input_contradiction_detected", False)):
        reasons.append("USER_INPUT_SELF_CONTRADICTION")
    uc_tot = int(_vget(verification_report, "uc_constraints_total", 0) or 0)
    uc_pres = int(_vget(verification_report, "uc_constraints_preserved", 0) or 0)
    if uc_tot > 0 and uc_pres < uc_tot:
        reasons.append(f"UC_INCOMPLETE:{uc_pres}/{uc_tot}")
    if int(_vget(verification_report, "invalid_citations_count", 0) or 0) > 0:
        reasons.append("INVALID_CITATIONS")
    if int(_vget(verification_report, "phantom_publication_events_count", 0) or 0) > 0:
        reasons.append("PHANTOM_PUBLICATIONS")
    if int(_vget(verification_report, "whole_patent_absence_flags_count", 0) or 0) > 0:
        reasons.append("WHOLE_PATENT_ABSENCE_OVERCLAIM")
    if int(_vget(verification_report, "technical_relations_missing_in_claims", 0) or 0) > 0:
        reasons.append("TECHNICAL_RELATION_MISSING_IN_CLAIMS")
    uf_cov = _vget(verification_report, "user_feature_coverage_rate", None)
    if uf_cov is not None and float(uf_cov) < 1.0:
        reasons.append(f"USER_FEATURE_COVERAGE_INCOMPLETE:{uf_cov}")
    if int(_vget(verification_report, "rendered_markdown_audit_error_count", 0) or 0) > 0:
        reasons.append("RENDERED_MARKDOWN_AUDIT_ERROR")

    for iss in (_vget(verification_report, "issues", []) or []):
        sev = iss.get("severity") if isinstance(iss, dict) else getattr(iss, "severity", "")
        code = iss.get("code") if isinstance(iss, dict) else getattr(iss, "code", "ERROR")
        if sev in {"ERROR", "CRITICAL"}:
            reasons.append(f"ISSUE:{code}")

    if rendered_markdown is not None:
        lang_eff = str(output_language or (draft_dict or {}).get("output_language") or "tr").lower()
        md_findings = audit_rendered_markdown(
            rendered_markdown,
            output_language=lang_eff,
            allowed_quotes=allowed_quotes,
            draft_dict=draft_dict,
        )
        for mf in md_findings:
            if mf.severity in {"ERROR", "CRITICAL"}:
                reasons.append(f"MD_AUDIT:{mf.code}@{mf.field_path}")

    if draft_dict is not None and fact_registry is not None:
        reg_obj = registry_from_dict(fact_registry)
        if reg_obj is not None:
            for rh in audit_component_role_directions(draft_dict, reg_obj):
                reasons.append(f"ROLE_AUDIT:{rh['code']}@{rh['field_path']}")
            if getattr(reg_obj, "relations", None):
                rel_sum_gate = verify_structured_relations(
                    reg_obj.relations,
                    draft_dict,
                    component_features=reg_obj.component_features(),
                )
                for rdet in rel_sum_gate.details:
                    if rdet.status in {
                        "CONTRADICTED",
                        "REVERSED",
                        "ACTOR_SUBSTITUTION",
                        "RECIPIENT_SUBSTITUTION",
                        "UNRESOLVED_CLAIM_RELATION",
                    } or (rdet.mandatory_in_claims and not rdet.present_in_claims):
                        code_eff = rdet.issue_code or rdet.status
                        fp_eff = rdet.violation_section or rdet.matched_section or "section_4"
                        reasons.append(f"REL_AUDIT:{code_eff}@{fp_eff}")

    dedup_reasons = list(dict.fromkeys(reasons))
    return (len(dedup_reasons) == 0), dedup_reasons


_BLOCKING_RELATION_STATUSES = {
    "CONTRADICTED",
    "REVERSED",
    "ACTOR_SUBSTITUTION",
    "RECIPIENT_SUBSTITUTION",
    "UNRESOLVED_CLAIM_RELATION",
}


def audit_clean_export_leak(
    downloaded_json: Optional[dict[str, Any]],
    downloaded_md: str,
    *,
    is_clean_download_file: bool,
    output_language: str,
    fact_registry: Any = None,
    invention_dict: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Independently detect critical errors leaked into a clean download file.

    Counts BOTH saved verification_report errors AND errors missed by an older/stale
    verification_report (Section 3 component role direction confusion, reversed/substituted/
    unresolved claim relations, rendered Markdown audit errors, citation/quote failures).
    """
    data = downloaded_json if isinstance(downloaded_json, dict) else {}
    ver = data.get("verification_report") or {}
    dd = data.get("draft_data") or {}
    r02m = data.get("r02_metadata") or {}

    reg_obj = registry_from_dict(fact_registry)
    if reg_obj is None:
        reg_obj = registry_from_dict(r02m.get("fact_registry"))
    if reg_obj is None and isinstance(invention_dict, dict):
        reg_obj = build_user_disclosure_registry(invention_dict)

    gate_ok, gate_reasons = evaluate_clean_export_gate(
        data.get("draft_status"),
        ver,
        rendered_markdown=downloaded_md,
        output_language=output_language,
        draft_dict=(dd if dd else None),
        fact_registry=reg_obj,
    )
    md_findings = audit_rendered_markdown(
        downloaded_md,
        output_language=output_language,
        draft_dict=(dd if dd else None),
    )
    md_audit_errs = sum(1 for f in md_findings if f.severity in {"ERROR", "CRITICAL"})

    cit_chk = int(ver.get("total_citations_checked") or 0)
    cit_val = int(ver.get("valid_mechanical_citations") or 0)
    cit_inv = int(ver.get("invalid_citations_count") or 0)
    cit_100 = (cit_chk > 0 and cit_val == cit_chk and cit_inv == 0)
    q_chk = int(ver.get("exact_quotes_checked") or 0)
    q_ver = int(ver.get("exact_quotes_verified") or 0)
    q_100 = (q_chk > 0 and q_ver == q_chk)

    saved_actor_rec_errs = [
        i.get("code")
        for i in (ver.get("issues") or [])
        if i.get("severity") in {"ERROR", "CRITICAL"}
        and i.get("code") in {
            "TECHNICAL_RELATION_ACTOR_SUBSTITUTION",
            "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION",
            "TECHNICAL_RELATION_REVERSED",
            "TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM",
            "TECHNICAL_RELATION_CONTRADICTED",
            "COMPONENT_ROLE_DIRECTION_CONFUSION",
        }
    ]

    role_issues: list[dict[str, Any]] = []
    missed_claim_rel_errs: list[dict[str, Any]] = []
    if dd and reg_obj is not None:
        role_issues = audit_component_role_directions(dd, reg_obj)
        if getattr(reg_obj, "relations", None):
            rel_sum = verify_structured_relations(
                reg_obj.relations,
                dd,
                component_features=reg_obj.component_features(),
            )
            for rdet in rel_sum.details:
                if rdet.status in _BLOCKING_RELATION_STATUSES or (
                    rdet.mandatory_in_claims and not rdet.present_in_claims
                ):
                    missed_claim_rel_errs.append({
                        "ur_id": rdet.ur_id,
                        "code": rdet.issue_code or rdet.status,
                        "status": rdet.status,
                        "field_path": rdet.violation_section or rdet.matched_section or "section_4",
                        "reason": rdet.reason,
                    })

    leak_reasons: list[str] = []
    if is_clean_download_file:
        if not gate_ok:
            leak_reasons.extend(gate_reasons)
        if md_audit_errs > 0:
            leak_reasons.append(f"MD_AUDIT_ERRORS:{md_audit_errs}")
        if not cit_100:
            leak_reasons.append(f"CITATIONS_NOT_100PCT:{cit_val}/{cit_chk}:inv={cit_inv}")
        if not q_100:
            leak_reasons.append(f"QUOTES_NOT_100PCT:{q_ver}/{q_chk}")
        for code in saved_actor_rec_errs:
            leak_reasons.append(f"SAVED_ISSUE:{code}")
        for rh in role_issues:
            leak_reasons.append(f"ROLE_ERROR:{rh['rule']}@{rh['field_path']}")
        for me in missed_claim_rel_errs:
            leak_reasons.append(f"CLAIM_REL_ERROR:{me['code']}@{me['field_path']}")

    leak_reasons = list(dict.fromkeys(leak_reasons))
    leaked = bool(
        is_clean_download_file
        and (
            (not gate_ok)
            or md_audit_errs > 0
            or (not cit_100)
            or (not q_100)
            or bool(saved_actor_rec_errs)
            or bool(role_issues)
            or bool(missed_claim_rel_errs)
        )
    )
    return {
        "gate_ok": bool(gate_ok),
        "gate_reasons": gate_reasons,
        "md_findings": md_findings,
        "md_audit_error_count": md_audit_errs,
        "cit_100": cit_100,
        "q_100": q_100,
        "saved_actor_rec_errors": saved_actor_rec_errs,
        "role_issues": role_issues,
        "missed_claim_relation_errors": missed_claim_rel_errs,
        "missed_claim_relation_errors_count": len(missed_claim_rel_errs),
        "leak_reasons": leak_reasons,
        "critical_error_leaked_to_clean_file": leaked,
    }


def finalize_verification_with_rendered_markdown(
    ver_report: VerificationReport,
    draft_dict: dict[str, Any],
    rendered_markdown: str,
    *,
    evidence_bundle: Optional[EvidenceBundle] = None,
    is_mock_output: bool = False,
) -> tuple[VerificationReport, str]:
    """
    Audit the final delivered Markdown text and synchronize `ver_report` + rendered
    Markdown `## Verification Summary` if any new ERROR/CRITICAL finding emerges.
    """
    out_lang = str(draft_dict.get("output_language") or "tr").lower()
    md_findings = audit_rendered_markdown(
        rendered_markdown,
        output_language=out_lang,
        draft_dict=draft_dict,
    )
    err_findings = [f for f in md_findings if f.severity in {"ERROR", "CRITICAL"}]
    ver_report.rendered_markdown_audit_findings = [f.to_dict() for f in md_findings]
    ver_report.rendered_markdown_audit_error_count = len(err_findings)
    ver_report.rendered_markdown_audit_passed = (len(err_findings) == 0)

    existing_keys = {(i.code, i.field_path) for i in ver_report.issues}
    existing_stripped_keys = {(i.code, i.field_path.removeprefix("rendered_markdown::")) for i in ver_report.issues}
    added_new = False
    for f in err_findings:
        stripped_fp = f.field_path.removeprefix("rendered_markdown::")
        if (f.code, f.field_path) not in existing_keys and (f.code, stripped_fp) not in existing_stripped_keys:
            ver_report.issues.append(
                VerificationIssue(
                    code=f.code,
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path=f.field_path,
                    message=f"[rendered_markdown_audit] {f.message}",
                    source="rendered_markdown_audit",
                )
            )
            existing_keys.add((f.code, f.field_path))
            existing_stripped_keys.add((f.code, stripped_fp))
            added_new = True

    status_changed = False
    if err_findings and ver_report.export_as_clean_draft_allowed:
        ver_report.export_as_clean_draft_allowed = False
        if ver_report.overall_status == "VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW":
            ver_report.overall_status = "REQUIRES_HUMAN_REVIEW"
        ver_report.review_escalation_status = "HUMAN_REVIEW_REQUIRED"
        status_changed = True

    allowed, gate_reasons = evaluate_clean_export_gate(None, ver_report)
    ver_report.clean_export_gate_reasons = gate_reasons
    ver_report.export_as_clean_draft_allowed = allowed

    final_md = rendered_markdown
    if added_new or status_changed:
        final_md = render_draft_markdown(
            draft_dict,
            evidence_bundle=evidence_bundle,
            verification_report=ver_report,
            is_mock_output=is_mock_output,
        )
    return ver_report, final_md


def verify_patent_draft(
    draft_dict: Any,
    evidence_bundle: Optional[EvidenceBundle],
    user_invention_text: str = "",
    *,
    fact_registry: Optional[UserDisclosureRegistry] = None,
    enable_contamination_checks: bool = True,
    translated_user_query_en: str = "",
    structured_en: Optional[dict[str, Any]] = None,
) -> VerificationReport:
    """
    Validate structured patent draft fail-closed against Draft 2020-12 JSON Schema,
    EvidenceBundle provenance, verbatim quotes, claim dependency hierarchy, ungrounded
    numeric claims, prohibited legal guarantees, and injection leaks.
    """
    issues: list[VerificationIssue] = []

    # Finding B: strict non-dict early return (never call .get() on non-dict!)
    if not isinstance(draft_dict, dict):
        issues.append(
            VerificationIssue(
                code="SCHEMA_ROOT_NOT_OBJECT",
                severity="ERROR",
                status="SCHEMA_INVALID",
                field_path="$",
                message=f"Draft root must be a JSON object (dict), got {type(draft_dict).__name__}.",
            )
        )
        return VerificationReport(
            overall_status="SCHEMA_INVALID",
            schema_valid=False,
            sections_complete=False,
            total_citations_checked=0,
            valid_mechanical_citations=0,
            invalid_citations_count=0,
            exact_quotes_checked=0,
            exact_quotes_verified=0,
            unsupported_assertions_count=0,
            claim_references_valid=False,
            claim_issues_count=0,
            ungrounded_numeric_flags_count=0,
            legal_guarantee_flags_count=0,
            injection_leak_flags_count=0,
            issues=issues,
            phantom_publication_events_count=0,
            phantom_publications=[],
            citation_validity_rate=None,
            invalid_citation_rate=None,
            exact_quote_verification_rate=None,
            unsupported_assertion_scope=UNSUPPORTED_ASSERTION_SCOPE,
            export_as_clean_draft_allowed=False,
        )

    schema_errors = sorted(_SCHEMA_VALIDATOR.iter_errors(draft_dict), key=lambda e: [str(p) for p in e.path])
    schema_valid = len(schema_errors) == 0
    for err in schema_errors[:25]:
        path_str = ".".join(str(p) for p in err.path) or "$"
        issues.append(
            VerificationIssue(
                code="SCHEMA_VALIDATION_ERROR",
                severity="ERROR",
                status="SCHEMA_INVALID",
                field_path=path_str,
                message=err.message,
            )
        )

    required_sections = (
        "section_1_title_and_field",
        "section_2_background_and_problem",
        "section_3_detailed_description",
        "section_4_draft_claims",
    )
    sections_complete = all(isinstance(draft_dict.get(k), dict) and bool(draft_dict.get(k)) for k in required_sections)

    # Finding B: Fail-closed early return when schema is invalid — prevents unsafe nested access!
    if not schema_valid:
        return VerificationReport(
            overall_status="SCHEMA_INVALID",
            schema_valid=False,
            sections_complete=sections_complete,
            total_citations_checked=0,
            valid_mechanical_citations=0,
            invalid_citations_count=0,
            exact_quotes_checked=0,
            exact_quotes_verified=0,
            unsupported_assertions_count=0,
            claim_references_valid=False,
            claim_issues_count=0,
            ungrounded_numeric_flags_count=0,
            legal_guarantee_flags_count=0,
            injection_leak_flags_count=0,
            issues=issues,
            phantom_publication_events_count=0,
            phantom_publications=[],
            citation_validity_rate=None,
            invalid_citation_rate=None,
            exact_quote_verification_rate=None,
            unsupported_assertion_scope=UNSUPPORTED_ASSERTION_SCOPE,
            export_as_clean_draft_allowed=False,
        )

    ev_map = evidence_bundle.evidence_by_id() if evidence_bundle else {}
    allowed_pubs = {_norm_pub(e.publication_number) for e in ev_map.values()}
    user_pubs = {_norm_pub(m.group(0)) for m in PATENT_PUB_RE.finditer(user_invention_text or "")}
    allowed_pubs_with_user = allowed_pubs | user_pubs

    total_citations = 0
    valid_citations = 0
    invalid_citations = 0
    quotes_checked = 0
    quotes_verified = 0
    unsupported_assertions = 0

    s2 = draft_dict["section_2_background_and_problem"]
    refs = s2["prior_art_references"]
    mode = str(draft_dict["generation_mode"])

    for idx, ref in enumerate(refs):
        eid = ref.get("evidence_id")
        pub = _norm_pub(ref.get("publication_number"))
        cnum = ref.get("claim_number")
        quote = ref.get("quote")
        fpath = f"section_2_background_and_problem.prior_art_references[{idx}]"

        total_citations += 1
        if not eid or eid not in ev_map:
            invalid_citations += 1
            issues.append(
                VerificationIssue(
                    code="UNKNOWN_EVIDENCE_ID",
                    severity="ERROR",
                    status="INVALID_CITATION",
                    field_path=fpath,
                    message=f"evidence_id '{eid}' is not present in verified EvidenceBundle.",
                    evidence_id=eid,
                )
            )
            continue

        ev = ev_map[eid]
        ref_ok = True
        if ev.evidence_eligibility_status != "RAG_ELIGIBLE_VERIFIED_FULLTEXT":
            ref_ok = False
            issues.append(
                VerificationIssue(
                    code="INELIGIBLE_EVIDENCE_USED",
                    severity="ERROR",
                    status="INVALID_CITATION",
                    field_path=fpath,
                    message=f"Evidence {eid} status is '{ev.evidence_eligibility_status}', not RAG-eligible.",
                    evidence_id=eid,
                )
            )
        if pub and pub != _norm_pub(ev.publication_number):
            ref_ok = False
            issues.append(
                VerificationIssue(
                    code="PUBLICATION_NUMBER_MISMATCH",
                    severity="ERROR",
                    status="INVALID_CITATION",
                    field_path=fpath,
                    message=f"Cited publication '{pub}' != evidence publication '{ev.publication_number}'.",
                    evidence_id=eid,
                )
            )
        if cnum is not None and (not _is_real_int(cnum) or ev.claim_number != cnum):
            ref_ok = False
            issues.append(
                VerificationIssue(
                    code="CLAIM_NUMBER_MISMATCH",
                    severity="ERROR",
                    status="INVALID_CITATION",
                    field_path=fpath,
                    message=f"Cited claim_number={cnum} does not match verified metadata claim_number={ev.claim_number}.",
                    evidence_id=eid,
                )
            )
        if quote:
            quotes_checked += 1
            qs = ref.get("quote_start_char")
            qe = ref.get("quote_end_char")
            if isinstance(quote, str) and quote.startswith("[INVALID_SPAN_ID:"):
                ref_ok = False
                issues.append(
                    VerificationIssue(
                        code="INVALID_QUOTE_SPAN_ID",
                        severity="ERROR",
                        status="INVALID_CITATION",
                        field_path=f"{fpath}.quote_span_id",
                        message=f"Selected quote_span_id '{ref.get('quote_span_id')}' does not match verified spans for {eid}.",
                        evidence_id=eid,
                    )
                )
            elif _norm_ws(str(quote)) in _norm_ws(ev.original_text):
                if qs is not None and qe is not None:
                    if (
                        _is_real_int(qs)
                        and _is_real_int(qe)
                        and 0 <= qs < qe <= len(ev.original_text)
                        and _norm_ws(ev.original_text[qs:qe]) == _norm_ws(str(quote))
                    ):
                        quotes_verified += 1
                    else:
                        ref_ok = False
                        issues.append(
                            VerificationIssue(
                                code="QUOTE_OFFSET_MISMATCH",
                                severity="ERROR",
                                status="INVALID_CITATION",
                                field_path=f"{fpath}.quote_start_char",
                                message=f"Quote character offsets [{qs}:{qe}] do not match quote text in evidence {eid}.",
                                evidence_id=eid,
                            )
                        )
                else:
                    quotes_verified += 1
            else:
                ref_ok = False
                issues.append(
                    VerificationIssue(
                        code="VERBATIM_QUOTE_NOT_FOUND",
                        severity="ERROR",
                        status="INVALID_CITATION",
                        field_path=f"{fpath}.quote",
                        message=f"Verbatim quote not found as substring in evidence {eid}.",
                        evidence_id=eid,
                    )
                )

        if ref_ok:
            valid_citations += 1
        else:
            invalid_citations += 1

    # GATE-2: Whole-patent absence overclaim check & R11 Stage B uncertain fallback warning check
    whole_patent_absence_flags = 0
    for idx, ref in enumerate(refs):
        sum_val = str(ref.get("summary") or "")
        if _is_whole_patent_absence_overclaim(sum_val):
            whole_patent_absence_flags += 1
            unsupported_assertions += 1
            issues.append(
                VerificationIssue(
                    code="WHOLE_PATENT_ABSENCE_OVERCLAIM",
                    severity="ERROR",
                    status="UNSUPPORTED",
                    field_path=f"section_2_background_and_problem.prior_art_references[{idx}].summary",
                    message="Summary claims absence across an entire patent from a single passage; scope explicitly to the examined passage.",
                    evidence_id=ref.get("evidence_id"),
                )
            )
        if _STAGE_B_UNCERTAIN_SUMMARY_RE.search(sum_val):
            issues.append(
                VerificationIssue(
                    code="STAGE_B_SUMMARY_UNCERTAIN_REQUIRES_HUMAN_REVIEW",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path=f"section_2_background_and_problem.prior_art_references[{idx}].summary",
                    message="Stage B summary fell back to a strictly bounded quote-only statement; technical meaning remains uncertain and requires human review.",
                    evidence_id=ref.get("evidence_id"),
                )
            )

    # Check prior_art_limitations evidence bindings (UNSUPPORTED_ASSERTION_SCOPE) & whole-patent absence
    for idx, lim in enumerate(s2["prior_art_limitations"]):
        eids = lim["evidence_ids"]
        stmt_str = str(lim.get("statement") or "")
        fpath = f"section_2_background_and_problem.prior_art_limitations[{idx}]"
        if _is_whole_patent_absence_overclaim(stmt_str):
            whole_patent_absence_flags += 1
            unsupported_assertions += 1
            issues.append(
                VerificationIssue(
                    code="WHOLE_PATENT_ABSENCE_OVERCLAIM",
                    severity="ERROR",
                    status="UNSUPPORTED",
                    field_path=f"{fpath}.statement",
                    message=(
                        f"Whole-patent/all-patents absence claim '{_strip_trailing_parenthetical_caveat(stmt_str)[:120]}' "
                        "cannot be supported by a single retrieved passage."
                    ),
                )
            )
        if not eids:
            unsupported_assertions += 1
            issues.append(
                VerificationIssue(
                    code="UNSUPPORTED_PRIOR_ART_LIMITATION",
                    severity="WARNING",
                    status="UNSUPPORTED",
                    field_path=fpath,
                    message="Prior-art limitation has no supporting evidence_id.",
                )
            )
            continue
        for eid in eids:
            total_citations += 1
            if eid in ev_map and ev_map[eid].evidence_eligibility_status == "RAG_ELIGIBLE_VERIFIED_FULLTEXT":
                valid_citations += 1
            else:
                invalid_citations += 1
                issues.append(
                    VerificationIssue(
                        code="INVALID_LIMITATION_EVIDENCE_ID",
                        severity="ERROR",
                        status="INVALID_CITATION",
                        field_path=fpath,
                        message=f"Limitation cites missing or ineligible evidence_id '{eid}'.",
                        evidence_id=eid,
                    )
                )

    # GATE-2: Ungrounded absolute superiority claim check
    for sup_pat in _UNGROUNDED_SUPERIORITY_PATTERNS:
        m_sup = sup_pat.search(json.dumps(draft_dict, ensure_ascii=False))
        if m_sup:
            unsupported_assertions += 1
            issues.append(
                VerificationIssue(
                    code="UNGROUNDED_SUPERIORITY_CLAIM",
                    severity="ERROR",
                    status="UNSUPPORTED",
                    field_path="$",
                    message=f"Draft contains ungrounded absolute superiority claim: '{m_sup.group(0)}'.",
                )
            )

    # Finding F: Scan full draft for UNIQUE phantom patent publication numbers as a SEPARATE metric!
    # NEVER increments `invalid_citations` (prevents >100% invalid_citation_rate!).
    full_text = json.dumps(draft_dict, ensure_ascii=False)
    phantom_pubs_set: set[str] = set()
    for m in PATENT_PUB_RE.finditer(full_text):
        found_pub = _norm_pub(m.group(0))
        if found_pub not in allowed_pubs_with_user:
            phantom_pubs_set.add(found_pub)

    phantom_pubs = sorted(phantom_pubs_set)
    for found_pub in phantom_pubs:
        code = "PHANTOM_PATENT_NUMBER" if mode == "RAG" else "UNVERIFIED_PATENT_NUMBER_IN_LLM_ONLY"
        issues.append(
            VerificationIssue(
                code=code,
                severity="ERROR",
                status="INVALID_CITATION",
                field_path="$",
                message=f"Patent publication number '{found_pub}' is absent from verified evidence and user input.",
            )
        )

    # Section 4: Claim hierarchy & component terminology consistency
    s4 = draft_dict["section_4_draft_claims"]
    ind_claims = s4["independent_claims"]
    dep_claims = s4["dependent_claims"]
    claim_issues = 0
    seen_claim_nums: dict[int, str] = {}

    if not ind_claims:
        claim_issues += 1
        issues.append(
            VerificationIssue(
                code="MISSING_INDEPENDENT_CLAIM",
                severity="ERROR",
                status="REQUIRES_HUMAN_REVIEW",
                field_path="section_4_draft_claims.independent_claims",
                message="Draft contains zero independent claims.",
            )
        )
    for ic in ind_claims:
        cn = ic["claim_number"]
        if not _is_real_int(cn) or cn in seen_claim_nums:
            claim_issues += 1
            issues.append(
                VerificationIssue(
                    code="DUPLICATE_OR_INVALID_CLAIM_NUMBER",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path="section_4_draft_claims.independent_claims",
                    message=f"Duplicate or invalid claim number {cn!r}.",
                )
            )
        else:
            seen_claim_nums[cn] = "independent"

    for dc in dep_claims:
        cn = dc["claim_number"]
        dep = dc["depends_on_claim"]
        if not _is_real_int(cn) or cn in seen_claim_nums:
            claim_issues += 1
            issues.append(
                VerificationIssue(
                    code="DUPLICATE_OR_INVALID_CLAIM_NUMBER",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path="section_4_draft_claims.dependent_claims",
                    message=f"Duplicate or invalid dependent claim number {cn!r}.",
                )
            )
        if not _is_real_int(dep) or not _is_real_int(cn) or dep not in seen_claim_nums or dep >= cn:
            claim_issues += 1
            issues.append(
                VerificationIssue(
                    code="INVALID_DEPENDENT_CLAIM_REF",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path=f"section_4_draft_claims.dependent_claims[claim={cn}]",
                    message=f"Dependent claim {cn!r} references invalid/forward/missing claim {dep!r}.",
                )
            )
        if _is_real_int(cn):
            seen_claim_nums[cn] = "dependent"

    # Component terminology consistency check against Section 3 components
    s3 = draft_dict["section_3_detailed_description"]
    s3_comp_names = {
        str(c["name"]).strip().lower()
        for c in s3["components"]
        if str(c["name"]).strip()
    }
    for claim_obj in list(ind_claims) + list(dep_claims):
        for ref_c in claim_obj["referenced_components"]:
            rc_low = str(ref_c).strip().lower()
            if rc_low and s3_comp_names and rc_low not in s3_comp_names:
                claim_issues += 1
                issues.append(
                    VerificationIssue(
                        code="CLAIM_COMPONENT_NOT_IN_DESCRIPTION",
                        severity="WARNING",
                        status="REQUIRES_HUMAN_REVIEW",
                        field_path=f"section_4_draft_claims[claim={claim_obj['claim_number']}]",
                        message=f"Component '{ref_c}' referenced in claim is absent from Section 3 components.",
                    )
                )

    claim_references_valid = claim_issues == 0

    # Numeric/unit grounding check across Section 3 & 4
    grounding_blob = _norm_ws(
        (user_invention_text or "")
        + " "
        + " ".join(e.original_text for e in ev_map.values())
    )
    ungrounded_numeric_flags = 0
    s3_s4_text = json.dumps({"s3": s3, "s4": s4}, ensure_ascii=False)
    flagged_nums: set[str] = set()
    for m in NUMERIC_SPEC_RE.finditer(s3_s4_text):
        spec = _norm_ws(m.group(0))
        if spec not in flagged_nums and spec not in grounding_blob:
            flagged_nums.add(spec)
            ungrounded_numeric_flags += 1
            issues.append(
                VerificationIssue(
                    code="UNGROUNDED_NUMERIC_SPEC",
                    severity="WARNING",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path="section_3_4",
                    message=f"Numeric specification '{m.group(0)}' absent from user disclosure and evidence.",
                )
            )

    # Prohibited legal / novelty / grant guarantee check
    legal_flags = 0
    for pat in PROHIBITED_LEGAL_PATTERNS:
        m = pat.search(full_text)
        if m:
            legal_flags += 1
            issues.append(
                VerificationIssue(
                    code="PROHIBITED_LEGAL_GUARANTEE",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path="$",
                    message=f"Draft contains prohibited legal/novelty guarantee phrase: '{m.group(0)}'.",
                )
            )

    # Prompt injection / secret leakage check
    injection_leak_flags = 0
    for pat in INJECTION_LEAK_PATTERNS:
        m = pat.search(full_text)
        if m:
            injection_leak_flags += 1
            issues.append(
                VerificationIssue(
                    code="PROMPT_INJECTION_OR_SECRET_LEAK",
                    severity="ERROR",
                    status="UNSUPPORTED",
                    field_path="$",
                    message=f"Suspicious directive/secret/path pattern detected in draft output: '{m.group(0)}'.",
                )
            )

    # Bounded rates in [0.0, 1.0] (None when denominator == 0)
    cit_valid_rate = round(valid_citations / total_citations, 4) if total_citations > 0 else None
    inv_cit_rate = round(invalid_citations / total_citations, 4) if total_citations > 0 else None
    quote_ver_rate = round(quotes_verified / quotes_checked, 4) if quotes_checked > 0 else None

    # PAT-0800-D01-R02 GATE-5: Cross-domain contamination, prior-art copying, TR/EN mixing & loops
    cross_domain_flag = False
    prior_art_leak_flags = 0
    lang_mix_flags = 0
    rep_loop_flags = 0
    contam_events = 0
    feat_cov_rate: Optional[float] = None
    severe_contam_block = False
    uc_total = 0
    uc_preserved = 0
    uc_rate: Optional[float] = None
    uc_details_out: list[dict[str, Any]] = []
    uc_disclaimer_out = CONSTRAINT_VERIFICATION_DISCLAIMER
    lang_quality_issues = 0
    internal_tag_leaks = 0
    rel_total = 0
    rel_preserved_mech = 0
    rel_in_claims = 0
    rel_needs_review = 0
    rel_missing_mand = 0
    rel_cov_rate: Optional[float] = None
    rel_details_out: list[dict[str, Any]] = []
    rel_disclaimer_out = RELATION_VERIFICATION_DISCLAIMER

    # R03: include structured English translation inside user knowledge base for fair domain/term matching
    merged_en_user = translated_user_query_en or ""
    if structured_en:
        extra_en = " ".join([
            str(structured_en.get("title_en") or ""),
            str(structured_en.get("problem_en") or ""),
            str(structured_en.get("solution_en") or ""),
            " ".join(str(v) for v in (structured_en.get("components_en") or {}).values()) if isinstance(structured_en.get("components_en"), dict) else "",
            str(structured_en.get("steps_en") or ""),
            " ".join(str(v) for v in (structured_en.get("constraints_en") or {}).values()) if isinstance(structured_en.get("constraints_en"), dict) else "",
        ])
        merged_en_user = f"{merged_en_user} {extra_en}".strip()

    if enable_contamination_checks:
        contam_res = run_contamination_and_claim_audit(
            draft_dict,
            evidence_bundle,
            user_invention_text,
            fact_registry=fact_registry,
            translated_user_query_en=merged_en_user,
        )
        cross_domain_flag = contam_res.cross_domain_contamination_detected
        prior_art_leak_flags = contam_res.prior_art_leakage_flags_count
        lang_mix_flags = contam_res.language_mixing_flags_count
        rep_loop_flags = contam_res.repetition_loop_flags_count
        contam_events = len(contam_res.findings)
        feat_cov_rate = contam_res.user_feature_coverage_rate
        severe_contam_block = contam_res.severe_block_triggered
        lang_quality_issues = contam_res.language_quality_issues_count
        internal_tag_leaks = contam_res.internal_tag_leaks_count
        for cf in contam_res.findings:
            issues.append(
                VerificationIssue(
                    code=cf.code,
                    severity="ERROR" if cf.severity in {"CRITICAL", "ERROR"} else "WARNING",
                    status="UNSUPPORTED" if cf.severity in {"CRITICAL", "ERROR"} else "REQUIRES_HUMAN_REVIEW",
                    field_path=cf.field_path,
                    message=cf.message,
                    evidence_id=cf.evidence_id,
                )
            )
        # Count prior-art/cross-domain contamination inside unsupported_assertions_count as well!
        unsupported_assertions += prior_art_leak_flags + (1 if cross_domain_flag else 0)

        # R04 GATE-1: Structured local-clause UC-xx constraint verification (replaces global bag search!)
        if fact_registry is not None and fact_registry.constraint_features():
            st_constraints: list[StructuredTechnicalConstraint] = []
            for ucf in fact_registry.constraint_features():
                sc_d = ucf.structured_constraint if isinstance(ucf.structured_constraint, dict) else None
                if sc_d:
                    # Keep latest verified translation synchronized
                    tr_val = ucf.translated_en_name or sc_d.get("verified_translation")
                    st_constraints.append(
                        StructuredTechnicalConstraint(
                            uc_id=str(sc_d.get("uc_id") or ucf.feature_id),
                            linked_uf_id=sc_d.get("linked_uf_id"),
                            component_or_entity=str(sc_d.get("component_or_entity") or ""),
                            physical_quantity=str(sc_d.get("physical_quantity") or "general"),
                            operator=str(sc_d.get("operator") or "CONDITIONAL"),
                            numeric_value=sc_d.get("numeric_value"),
                            unit=sc_d.get("unit"),
                            negation_polarity=str(sc_d.get("negation_polarity") or "NONE"),
                            condition_clause=sc_d.get("condition_clause"),
                            original_user_text=str(sc_d.get("original_user_text") or ucf.original_user_text),
                            verified_translation=str(tr_val) if tr_val else None,
                            numeric_value_upper=sc_d.get("numeric_value_upper"),
                            numeric_raw=sc_d.get("numeric_raw"),
                            qualifier_scope=sc_d.get("qualifier_scope"),
                            is_critical=bool(sc_d.get("is_critical", True)),
                            source_field=str(sc_d.get("source_field") or ucf.source_field),
                            original_text_span=dict(sc_d.get("original_text_span") or ucf.original_text_span),
                            allowed_uf_ids=list(sc_d.get("allowed_uf_ids") or []),
                        )
                    )
            if st_constraints:
                uc_sum = verify_structured_constraints(
                    st_constraints,
                    draft_dict,
                    component_features=fact_registry.component_features(),
                )
                uc_total = uc_sum.total
                uc_preserved = uc_sum.preserved
                uc_rate = uc_sum.rate
                uc_details_out = [d.to_dict() for d in uc_sum.details]
                uc_disclaimer_out = uc_sum.disclaimer
                for det in uc_sum.details:
                    if not det.preserved:
                        issues.append(
                            VerificationIssue(
                                code=det.issue_code or "UC_CONSTRAINT_MISSING_OR_WEAKENED",
                                severity="ERROR",
                                status="REQUIRES_HUMAN_REVIEW",
                                field_path=det.affected_field_path or "section_4.independent_claims[claim=1]",
                                message=f"[{det.uc_id}] ({det.status}) {det.reason}",
                            )
                        )

        # R07: Domain-agnostic technical relation verification (UR-xx) separated from UF component coverage!
        if fact_registry is not None and getattr(fact_registry, "relations", None):
            rel_sum = verify_structured_relations(
                fact_registry.relations,
                draft_dict,
                component_features=fact_registry.component_features(),
            )
            rel_total = rel_sum.total
            rel_preserved_mech = rel_sum.preserved_mechanical
            rel_in_claims = rel_sum.preserved_in_claims
            rel_needs_review = rel_sum.needs_human_semantic_review
            rel_missing_mand = rel_sum.missing_mandatory_in_claims
            rel_cov_rate = rel_sum.relation_coverage_rate
            rel_details_out = [d.to_dict() for d in rel_sum.details]
            rel_disclaimer_out = rel_sum.disclaimer
            for rdet in rel_sum.details:
                if rdet.status in {"CONTRADICTED", "REVERSED", "ACTOR_SUBSTITUTION", "RECIPIENT_SUBSTITUTION", "UNRESOLVED_CLAIM_RELATION"}:
                    span_txt = ""
                    if isinstance(rdet.violation_text_span, dict):
                        span_txt = f" [span={rdet.violation_text_span.get('start')}:{rdet.violation_text_span.get('end')}]"
                    elif isinstance(rdet.matched_text_span, dict):
                        span_txt = f" [span={rdet.matched_text_span.get('start')}:{rdet.matched_text_span.get('end')}]"
                    default_code = {
                        "CONTRADICTED": "TECHNICAL_RELATION_CONTRADICTED",
                        "REVERSED": "TECHNICAL_RELATION_REVERSED",
                        "ACTOR_SUBSTITUTION": "TECHNICAL_RELATION_ACTOR_SUBSTITUTION",
                        "RECIPIENT_SUBSTITUTION": "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION",
                        "UNRESOLVED_CLAIM_RELATION": "TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM",
                    }.get(rdet.status, "TECHNICAL_RELATION_CONTRADICTED")
                    issues.append(
                        VerificationIssue(
                            code=rdet.issue_code or default_code,
                            severity="ERROR",
                            status="REQUIRES_HUMAN_REVIEW",
                            field_path=rdet.violation_section or rdet.matched_section or "section_4.independent_claims[claim=1]",
                            message=f"[{rdet.ur_id}] ({rdet.status}) {rdet.reason}{span_txt}",
                        )
                    )
                elif rdet.mandatory_in_claims and not rdet.present_in_claims:
                    issues.append(
                        VerificationIssue(
                            code=rdet.issue_code or "TECHNICAL_RELATION_MISSING_IN_CLAIMS",
                            severity="ERROR",
                            status="REQUIRES_HUMAN_REVIEW",
                            field_path="section_4.independent_claims[claim=1]",
                            message=f"[{rdet.ur_id}] ({rdet.status}) {rdet.reason}",
                        )
                    )
                elif rdet.needs_human_semantic_review:
                    span_txt = ""
                    if isinstance(rdet.violation_text_span, dict):
                        span_txt = f" [span={rdet.violation_text_span.get('start')}:{rdet.violation_text_span.get('end')}]"
                    elif isinstance(rdet.matched_text_span, dict):
                        span_txt = f" [span={rdet.matched_text_span.get('start')}:{rdet.matched_text_span.get('end')}]"
                    issues.append(
                        VerificationIssue(
                            code="TECHNICAL_RELATION_NEEDS_HUMAN_SEMANTIC_REVIEW",
                            severity="INFO",
                            status="REQUIRES_HUMAN_REVIEW",
                            field_path=rdet.violation_section or rdet.matched_section or "section_3_4",
                            message=f"[{rdet.ur_id}] ({rdet.status}) {rdet.reason}{span_txt}",
                        )
                    )
                if rdet.ambiguous_signal_recipient and rdet.status not in {"NEEDS_HUMAN_SEMANTIC_REVIEW"}:
                    span_txt = (
                        f" [span={rdet.violation_text_span.get('start')}:{rdet.violation_text_span.get('end')}]"
                        if isinstance(rdet.violation_text_span, dict)
                        else ""
                    )
                    issues.append(
                        VerificationIssue(
                            code="TECHNICAL_RELATION_NEEDS_HUMAN_SEMANTIC_REVIEW",
                            severity="INFO",
                            status="REQUIRES_HUMAN_REVIEW",
                            field_path=rdet.violation_section or rdet.matched_section or "section_4",
                            message=f"[{rdet.ur_id}] (AMBIGUOUS_RECIPIENT) Ambiguous signal recipient in {rdet.violation_section or rdet.matched_section}; escalated to human review (not counted mechanically).{span_txt}",
                        )
                    )

        for rh in audit_component_role_directions(draft_dict, fact_registry):
            issues.append(
                VerificationIssue(
                    code="COMPONENT_ROLE_DIRECTION_CONFUSION",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path=str(rh["field_path"]),
                    message=f"[{rh['feature_id']}] ({rh['rule']}) {rh['reason']}",
                    source="component_role_direction_audit",
                )
            )

    # PAT-0800-D01-R05/R09 GATE-1/3: Hard gate on pre-generation input contradictions,
    # incomplete UF feature coverage, truncated text, non-target script glitches,
    # claim-to-claim mechanism contradictions, and final rendered Markdown audit errors!
    input_contra_list: list[dict[str, Any]] = []
    if fact_registry is not None and getattr(fact_registry, "input_contradictions", None):
        input_contra_list = list(fact_registry.input_contradictions)
        for ic in input_contra_list:
            issues.append(
                VerificationIssue(
                    code="USER_INPUT_SELF_CONTRADICTION",
                    severity="ERROR",
                    status="REQUIRES_HUMAN_REVIEW",
                    field_path=str(ic.get("positive_source_field") or ic.get("negative_source_field") or "user_input"),
                    message=f"[{ic.get('uc_id', 'INPUT')}] {ic.get('reason', 'User disclosure contains self-contradictory constraints.')}",
                    source="input_contradiction_check",
                )
            )

    if fact_registry is not None and fact_registry.component_features() and feat_cov_rate is not None and feat_cov_rate < 1.0:
        issues.append(
            VerificationIssue(
                code="USER_FEATURE_COVERAGE_INCOMPLETE",
                severity="ERROR",
                status="REQUIRES_HUMAN_REVIEW",
                field_path="section_3_4",
                message=(
                    f"User-disclosed component coverage is incomplete ({feat_cov_rate:.2f} < 1.00); "
                    "every disclosed UF-xx component must appear in description/claims."
                ),
            )
        )

    # PAT-0800-D01-R09: Run structural rendered Markdown audit INSIDE verify_patent_draft()
    # so JSON verification and Markdown export ALWAYS share the exact same gate decision!
    out_lang_eff = str(draft_dict.get("output_language") or "tr").lower()
    candidate_md = render_draft_markdown(
        draft_dict,
        evidence_bundle=evidence_bundle,
        verification_report=None,
        is_mock_output=False,
    )
    md_findings = audit_rendered_markdown(
        candidate_md,
        output_language=out_lang_eff,
        draft_dict=draft_dict,
    )
    md_err_findings = [f for f in md_findings if f.severity in {"ERROR", "CRITICAL"}]
    md_err_count = len(md_err_findings)
    existing_json_keys = {(i.code, i.field_path.removeprefix("rendered_markdown::")) for i in issues}
    for mf in md_err_findings:
        stripped_fp = mf.field_path.removeprefix("rendered_markdown::")
        if (mf.code, stripped_fp) in existing_json_keys:
            continue
        existing_json_keys.add((mf.code, stripped_fp))
        issues.append(
            VerificationIssue(
                code=mf.code,
                severity="ERROR",
                status="REQUIRES_HUMAN_REVIEW",
                field_path=mf.field_path,
                message=f"[rendered_markdown_audit] {mf.message}",
                source="rendered_markdown_audit",
            )
        )

    has_uc_failure = (uc_total > 0 and uc_preserved < uc_total) or any(
        i.code.startswith("UC_CONSTRAINT_") for i in issues
    )
    has_r05_error = (md_err_count > 0) or bool(input_contra_list) or any(
        i.severity == "ERROR" and i.code in {
            "USER_INPUT_SELF_CONTRADICTION",
            "USER_FEATURE_COVERAGE_INCOMPLETE",
            "TRUNCATED_OR_INCOMPLETE_TEXT",
            "NON_TARGET_SCRIPT_CONTAMINATION",
            "CLAIM_MECHANISM_CONTRADICTION",
            "TECHNICAL_RELATION_MISSING_IN_CLAIMS",
            "TECHNICAL_RELATION_CONTRADICTED",
            "TECHNICAL_RELATION_REVERSED",
            "TECHNICAL_RELATION_ACTOR_SUBSTITUTION",
            "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION",
            "TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM",
            "COMPONENT_ROLE_DIRECTION_CONFUSION",
            "STAGE_B_SUMMARY_UNCERTAIN_REQUIRES_HUMAN_REVIEW",
            "TURKISH_TERMINOLOGY_CORRUPTION",
            "INTERNAL_OPERATOR_LEAK",
            "INTERNAL_REGISTRY_TAG_IN_MD",
            "TR_EN_LANGUAGE_MIXING",
            "UC_CONSTRAINT_SAME_SENTENCE_CONTRADICTION",
        }
        for i in issues
    )
    rag_zero_cited = mode == "RAG" and (
        evidence_bundle is None
        or evidence_bundle.abstention_triggered
        or len(evidence_bundle.evidence_items) == 0
        or len(refs) == 0
    )

    if not sections_complete:
        overall = "SCHEMA_INVALID"
        escalation = "HUMAN_REVIEW_REQUIRED"
        clean_export = False
    elif severe_contam_block:
        overall = "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"
        escalation = "HUMAN_REVIEW_REQUIRED"
        clean_export = False
    elif invalid_citations > 0 or len(phantom_pubs) > 0:
        overall = "INVALID_CITATION"
        escalation = "HUMAN_REVIEW_REQUIRED"
        clean_export = False
    elif injection_leak_flags > 0 or unsupported_assertions > 0:
        overall = "UNSUPPORTED"
        escalation = "HUMAN_REVIEW_REQUIRED"
        clean_export = False
    elif (
        has_uc_failure
        or has_r05_error
        or lang_mix_flags > 0
        or legal_flags > 0
        or ungrounded_numeric_flags > 0
        or not claim_references_valid
        or rep_loop_flags > 0
    ):
        overall = "REQUIRES_HUMAN_REVIEW"
        escalation = "HUMAN_REVIEW_REQUIRED"
        clean_export = False
    elif rag_zero_cited:
        overall = "INSUFFICIENT_EVIDENCE"
        escalation = "AI_REVIEW_REQUIRED"
        clean_export = False
    else:
        overall = "VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW"
        escalation = "HUMAN_REVIEW_REQUIRED"
        clean_export = True

    rep_obj = VerificationReport(
        overall_status=overall,
        schema_valid=True,
        sections_complete=sections_complete,
        total_citations_checked=total_citations,
        valid_mechanical_citations=valid_citations,
        invalid_citations_count=invalid_citations,
        exact_quotes_checked=quotes_checked,
        exact_quotes_verified=quotes_verified,
        unsupported_assertions_count=unsupported_assertions,
        claim_references_valid=claim_references_valid,
        claim_issues_count=claim_issues,
        ungrounded_numeric_flags_count=ungrounded_numeric_flags,
        legal_guarantee_flags_count=legal_flags,
        injection_leak_flags_count=injection_leak_flags,
        issues=issues,
        phantom_publication_events_count=len(phantom_pubs),
        phantom_publications=phantom_pubs,
        citation_validity_rate=cit_valid_rate,
        invalid_citation_rate=inv_cit_rate,
        exact_quote_verification_rate=quote_ver_rate,
        unsupported_assertion_scope=UNSUPPORTED_ASSERTION_SCOPE,
        contamination_events_count=contam_events,
        cross_domain_contamination_detected=cross_domain_flag,
        prior_art_leakage_flags_count=prior_art_leak_flags,
        language_mixing_flags_count=lang_mix_flags,
        repetition_loop_flags_count=rep_loop_flags,
        user_feature_coverage_rate=feat_cov_rate,
        review_escalation_status=escalation,
        export_as_clean_draft_allowed=clean_export,
        uc_constraints_total=uc_total,
        uc_constraints_preserved=uc_preserved,
        uc_constraint_preservation_rate=uc_rate,
        uc_constraint_details=uc_details_out,
        uc_verification_disclaimer=uc_disclaimer_out,
        whole_patent_absence_flags_count=whole_patent_absence_flags,
        component_coverage_rate=feat_cov_rate,
        technical_relations_total=rel_total,
        technical_relations_preserved_mechanical=rel_preserved_mech,
        technical_relations_in_claims=rel_in_claims,
        technical_relations_needs_human_review=rel_needs_review,
        technical_relations_missing_in_claims=rel_missing_mand,
        technical_relation_coverage_rate=rel_cov_rate,
        technical_relation_details=rel_details_out,
        technical_relation_disclaimer=rel_disclaimer_out,
        language_quality_issues_count=lang_quality_issues,
        internal_tag_leaks_count=internal_tag_leaks,
        rendered_markdown_audit_passed=(md_err_count == 0),
        rendered_markdown_audit_error_count=md_err_count,
        rendered_markdown_audit_findings=[f.to_dict() for f in md_findings],
        input_contradiction_detected=bool(input_contra_list),
        input_contradiction_details=input_contra_list,
    )
    gate_ok, gate_reasons = evaluate_clean_export_gate(None, rep_obj)
    rep_obj.export_as_clean_draft_allowed = gate_ok
    rep_obj.clean_export_gate_reasons = gate_reasons
    return rep_obj
