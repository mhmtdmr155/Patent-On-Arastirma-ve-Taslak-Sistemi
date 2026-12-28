"""Zero-LLM Deterministic Positive & Negative Acceptance Fixtures for PAT-0800-D01-R09.

Covers all 5 audit remediation areas:
1. Unified JSON + rendered Markdown clean export gate, structural `---` / quote / summary
   isolation, Stage B Turkish non-word polish preserving immutable metadata/quotes/offsets/IDs,
   and English warning banner / `output_language` in warning JSON.
2. Pre-generation user input self-contradiction (`FLOW 6`) AND consistent-input output
   same-sentence contradiction (`powered by a lithium battery without battery operation`),
   separate positive/negative evidence lists, split-component scopes, unrelated `without`,
   valid negations, `S05-EN` `above 85%` vs `below 85%` repair context, `R07 S07-EN`/`S07-TR`.
3. UR prepositional scope (`S03-EN`, `S06-EN`), true TR/EN relation negation counter-examples,
   source UR extraction (`S01-EN` probes->valve, `S06-EN`/`S06-TR` opposing jaws & `triggers` &
   `15 ms içinde`, live `EN->EN` imperative `via` & agentless ambiguity), actor substitution,
   real direction reversals, and multi-step same-action/UF-ID checks.
4. Saved R08 `f3_en_to_tr` fixture, `translate_structured_invention_en_to_tr()` offline & mock
   LLM cleanup, full EN->TR mock modular pipeline achieving `UF=1.0`, `UC=2/2`, `UR-01`, `0` leaks,
   and `TR->EN` regression checks.
5. `scripts/scan_secrets.py` real exit code `0`/`1` without printing secret values, plus
   USPTO ODP offline consent-binding/redaction/malformed/quota/timeout/RAG-separation checks.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from src.data.providers.uspto_odp import USPTO_ODP_SEARCH_URL, USPTOOpenDataPortalProvider, preview_external_query
from src.drafting.constraint_verifier import (
    detect_user_input_contradictions,
    extract_structured_constraints,
    verify_structured_constraints,
)
from src.drafting.contamination_detector import audit_rendered_markdown
from src.drafting.draft_polisher import apply_bounded_terminology_polish
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import (
    PROMPT_VERSION_MODULAR_V9_R09,
    ModularPatentDraftingPipeline,
    compute_modular_v9_prompt_sha256,
)
from src.drafting.r07_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R07
from src.drafting.relation_verifier import verify_structured_relations
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_EN,
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    render_draft_markdown,
)
from src.drafting.tr_query_translator import translate_structured_invention_en_to_tr
from src.drafting.verifier import evaluate_clean_export_gate, verify_patent_draft
from src.ui.rag_draft_view import format_unverified_warning_banner

ROOT_DIR = Path(__file__).resolve().parent.parent
R08_STAGE = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R08"
R08_EX_DIR = R08_STAGE / "examples"
R08_DL_DIR = R08_STAGE / "downloads"

_LIVE_EN_INV = {
    "title": "Barometric Compensated Soil Stake Moisture Flow Control Center",
    "technical_problem": "Open-field irrigation sensors misread soil moisture during sudden atmospheric pressure shifts without buried mains cables.",
    "proposed_solution": "A barometric sensor and soil moisture probe mounted side-by-side along a soil stake feed a flow control center regulating an irrigation valve when soil moisture drops below 45 kPa.",
    "components": ["soil moisture sensor", "barometric sensor", "soil stake body", "flow control center", "irrigation valve"],
    "working_steps": "1. Measure barometric pressure and soil moisture without buried mains cables. 2. Apply compensation when soil moisture drops below 45 kPa. 3. Trigger the irrigation valve via the flow control center.",
}

_FLOW6_INV = {
    "title": "Solar Soil Moisture Valve With Self-Contradicting Power Constraint",
    "technical_problem": "Outdoor irrigation valves must operate strictly without battery in remote orchards.",
    "proposed_solution": "A soil moisture sensor powered by a lithium battery opens an irrigation valve when soil moisture drops below 45 kPa and closes it above 45 kPa.",
    "components": ["soil moisture sensor", "lithium battery", "irrigation valve", "barometric sensor", "flow control center"],
    "working_steps": "1. Operate strictly without battery. 2. Power the sensor using a lithium battery. 3. Trigger irrigation valve below 45 kPa.",
}


def _inv_blob(inv: dict[str, Any]) -> str:
    return " ".join([
        str(inv.get("title") or ""),
        str(inv.get("technical_problem") or ""),
        str(inv.get("proposed_solution") or ""),
        ", ".join(str(c) for c in (inv.get("components") or [])),
        str(inv.get("working_steps") or ""),
    ])


def _make_draft(
    ind_claims: list[dict[str, Any]],
    dep_claims: list[dict[str, Any]] | None = None,
    *,
    lang: str = "en",
    comps: list[str] | None = None,
    overview: str = "System overview sentence.",
    mech: str = "Working mechanism sentence.",
    problem: str = "Technical problem description.",
    refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    comp_list = comps or ["soil moisture sensor", "barometric sensor", "soil stake body", "flow control center", "irrigation valve"]
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": lang,
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {
            "title": "Test System",
            "technical_field": "Agricultural sensing systems.",
            "non_binding_cpc_hints": ["A01G 25/00"],
        },
        "section_2_background_and_problem": {
            "prior_art_references": refs or [],
            "technical_problem": problem,
            "prior_art_limitations": [],
        },
        "section_3_detailed_description": {
            "overview": overview,
            "user_disclosed_features": list(comp_list),
            "components": [{"name": c, "role": "Operates within the system." if lang == "en" else "Sistemde görev yapar.", "origin": "USER_DISCLOSED"} for c in comp_list],
            "working_mechanism": mech,
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": ind_claims,
            "dependent_claims": dep_claims or [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_EN if lang == "en" else DRAFT_LEGAL_DISCLAIMER_TR,
    }


# ==============================================================================
# 1. UNIFIED CLEAN EXPORT GATE, STRUCTURAL MARKDOWN AUDIT & STAGE B POLISH
# ==============================================================================

def test_saved_r08_s06tr_and_f1_blocked_and_stage_b_polish_preserves_invariants() -> None:
    # Saved R08 S06-TR ('sensoresi')
    s06_path = R08_EX_DIR / "r08_r07f14_R07F-S06-TR__B_BM25_RAG_7B.json"
    s06_data = json.loads(s06_path.read_text(encoding="utf-8"))
    sc_s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S06-TR")
    reg_s06 = build_user_disclosure_registry(sc_s06)
    dd_s06 = copy.deepcopy(s06_data["draft_data"])

    # Unpolished: JSON AND Markdown MUST BOTH block identically with traceable field_path!
    vr_unpol = verify_patent_draft(dd_s06, None, _inv_blob(sc_s06), fact_registry=reg_s06)
    assert vr_unpol.export_as_clean_draft_allowed is False
    assert vr_unpol.rendered_markdown_audit_passed is False
    assert any("sensoresi" in i.message and "prior_art_references[0].summary" in i.field_path for i in vr_unpol.issues)
    md_unpol = render_draft_markdown(dd_s06, verification_report=vr_unpol)
    gate_ok, gate_reasons = evaluate_clean_export_gate("DRAFT_VERIFIED_MECHANICAL", vr_unpol, rendered_markdown=md_unpol, output_language="tr", draft_dict=dd_s06)
    assert gate_ok is False
    assert any("TURKISH_TERMINOLOGY_CORRUPTION" in r for r in gate_reasons)

    # Bounded Stage B polish fixes 'sensoresi' -> 'sensörü' WITHOUT altering quote/offsets/IDs/limitations!
    pol_s06, pol_rep = apply_bounded_terminology_polish(dd_s06, reg_s06)
    assert pol_rep.applied is True and pol_rep.reverted is False
    assert any(e.get("scope") == "STAGE_B_TR_NONWORD_TYPO_MAP" and e.get("from") == "sensoresi" and e.get("to") == "sensörü" for e in pol_rep.edits)
    r_before = dd_s06["section_2_background_and_problem"]["prior_art_references"][0]
    r_after = pol_s06["section_2_background_and_problem"]["prior_art_references"][0]
    for imm_k in ("evidence_id", "publication_number", "claim_number", "quote", "chunk_id", "section_type", "quote_start_char", "quote_end_char", "quote_span_id"):
        assert r_before.get(imm_k) == r_after.get(imm_k)
    assert dd_s06["section_2_background_and_problem"]["prior_art_limitations"] == pol_s06["section_2_background_and_problem"]["prior_art_limitations"]

    # Saved R08 live f1_tr_to_tr ('kullanıcıın')
    f1_json = json.loads((R08_DL_DIR / "f1_tr_to_tr_patent_draft_preliminary.json").read_text(encoding="utf-8"))
    f1_md = (R08_DL_DIR / "f1_tr_to_tr_patent_draft_preliminary.md").read_text(encoding="utf-8")
    vr_f1 = verify_patent_draft(f1_json["draft_data"], None, "", fact_registry=None)
    assert vr_f1.export_as_clean_draft_allowed is False
    assert any("kullanıcıın" in i.message for i in vr_f1.issues)
    f1_ok, _ = evaluate_clean_export_gate("DRAFT_VERIFIED_MECHANICAL", f1_json["verification_report"], rendered_markdown=f1_md, output_language="tr", draft_dict=f1_json["draft_data"])
    assert f1_ok is False
    pol_f1, pol_f1_rep = apply_bounded_terminology_polish(f1_json["draft_data"], None)
    assert pol_f1_rep.applied is True and "kullanıcının" in pol_f1["section_2_background_and_problem"]["prior_art_references"][0]["summary"]


def test_markdown_audit_structural_isolation_counterexamples() -> None:
    # 1. Embedded '---' in Section 3 MUST NOT stop auditing Section 4
    md_hr = (
        "# Başlık\n\n"
        "## 3. Buluşun Ayrıntılı Teknik Açıklaması ve Bileşenleri\n"
        "Temiz açıklama metni.\n\n"
        "---\n\n"
        "## 4. Örnek Bağımsız ve Bağımlı Taslak İstemler\n"
        "Kullanıcıın hatalı sensoresi ifadesi [UF-01].\n\n"
        "---\n"
        "HUKUKİ UYARI: Ön taslaktır.\n"
    )
    f_hr = audit_rendered_markdown(md_hr, output_language="tr")
    codes_hr = {f.code for f in f_hr}
    assert "TURKISH_TERMINOLOGY_CORRUPTION" in codes_hr
    assert "INTERNAL_REGISTRY_TAG_IN_MD" in codes_hr
    assert all("section_4" in f.field_path for f in f_hr)

    # 2. Text mentioning "Original Verbatim Quote" or matching allowed_quotes in Section 4 MUST NOT bypass audit
    md_spoof = (
        "# Clean Title\n\n"
        "## 2. Background Art and Technical Problem\n"
        '- **`[EV-01]`** (`US20170208755A1`): Summary.\n'
        '  - *Original Verbatim Quote `[0:25]`:* "side-by-side sensor unit"\n\n'
        "## 4. Illustrative Independent and Dependent Draft Claims\n"
        "Original Verbatim Quote side-by-side sensor unit yan yana LT 45 kPa.\n\n"
        "---\n"
        "LEGAL DISCLAIMER: Research only.\n"
    )
    f_spoof = audit_rendered_markdown(md_spoof, output_language="en", allowed_quotes=["Original Verbatim Quote side-by-side sensor unit yan yana LT 45 kPa"])
    s_codes = {f.code for f in f_spoof}
    assert "TR_EN_LANGUAGE_MIXING" in s_codes
    assert "INTERNAL_OPERATOR_LEAK" in s_codes

    # 3. Verification Summary placed before Section 4 MUST resume scanning at Section 4
    md_vs = (
        "# Clean Title\n\n"
        "## Verification Summary\n"
        "- **Status:** `REQUIRES_HUMAN_REVIEW` | **Citations:** 1/1\n"
        "- *Mechanical citation presence does NOT prove semantic support.*\n\n"
        "## 4. Illustrative Independent and Dependent Draft Claims\n"
        "System uses yan yana sensors.\n\n"
        "---\n"
        "LEGAL DISCLAIMER: Research only.\n"
    )
    f_vs = audit_rendered_markdown(md_vs, output_language="en")
    assert any(f.code == "TR_EN_LANGUAGE_MIXING" and "section_4" in f.field_path for f in f_vs)

    # 4. Warning banner localization: EN banner has ZERO Turkish leaks; TR banner caught on EN draft
    en_banner = format_unverified_warning_banner("DRAFT_WITH_ISSUES", "en")
    assert "veya" not in en_banner.lower() and "uyarı" not in en_banner.lower()
    assert audit_rendered_markdown(en_banner + "\n# Title\n\nClean text.\n", output_language="en") == []
    tr_banner = format_unverified_warning_banner("DRAFT_WITH_ISSUES", "tr")
    f_tr_on_en = audit_rendered_markdown(tr_banner + "\n# Title\n\nClean text.\n", output_language="en")
    assert any(f.code == "TR_EN_LANGUAGE_MIXING" and "warning_banner" in f.field_path for f in f_tr_on_en)


# ==============================================================================
# 2. UC NEGATION, FLOW 6 SELF-CONTRADICTION & S05-EN REPAIR CONTEXT
# ==============================================================================

def test_flow6_saved_input_and_output_contradiction_blocked() -> None:
    reg_f6 = build_user_disclosure_registry(_FLOW6_INV)
    assert len(reg_f6.input_contradictions) >= 1
    assert any(ic["code"] == "USER_INPUT_SELF_CONTRADICTION" and "battery" in ic["entity"].lower() for ic in reg_f6.input_contradictions)

    f6_saved = json.loads((R08_DL_DIR / "f6_contradiction_patent_draft_preliminary.json").read_text(encoding="utf-8"))
    vr_f6 = verify_patent_draft(f6_saved["draft_data"], None, _inv_blob(_FLOW6_INV), fact_registry=reg_f6)
    assert vr_f6.input_contradiction_detected is True
    assert vr_f6.export_as_clean_draft_allowed is False
    uc3 = next(u for u in vr_f6.uc_constraint_details if u["uc_id"] == "UC-03")
    assert uc3["preserved"] is False
    assert uc3["status"] == "CONTRADICTED"
    assert uc3["issue_code"] == "UC_CONSTRAINT_SAME_SENTENCE_CONTRADICTION"
    assert len(uc3["positive_evidence"]) >= 1
    assert len(uc3["negative_evidence"]) >= 1


def test_consistent_input_with_contradictory_output_still_blocked() -> None:
    consistent_inv = {
        "title": "Battery-Free Soil Moisture Valve",
        "technical_problem": "Outdoor irrigation valves must operate strictly without battery in remote orchards.",
        "proposed_solution": "A soil moisture sensor opens an irrigation valve below 45 kPa without battery operation.",
        "components": ["soil moisture sensor", "irrigation valve"],
        "working_steps": "1. Operate without battery. 2. Open irrigation valve below 45 kPa.",
    }
    reg = build_user_disclosure_registry(consistent_inv)
    assert reg.input_contradictions == []
    bad_draft = _make_draft(
        [{"claim_number": 1, "claim_text": "An irrigation valve opening below 45 kPa, powered by a lithium battery without battery operation.", "referenced_components": ["irrigation valve"]}],
        comps=["soil moisture sensor", "irrigation valve"],
    )
    vr = verify_patent_draft(bad_draft, None, _inv_blob(consistent_inv), fact_registry=reg)
    assert vr.input_contradiction_detected is False
    assert vr.export_as_clean_draft_allowed is False
    assert any(i.code == "UC_CONSTRAINT_SAME_SENTENCE_CONTRADICTION" for i in vr.issues)


def test_uc_split_component_scope_unrelated_without_and_valid_negations() -> None:
    inv = {
        "title": "Hybrid Sensor Node",
        "technical_problem": "Field sensor operates without battery.",
        "proposed_solution": "The soil moisture sensor operates without battery while the gateway controller is powered by a lithium battery.",
        "components": ["soil moisture sensor", "gateway controller", "lithium battery"],
        "working_steps": "1. Measure with soil moisture sensor without battery.",
    }
    reg = build_user_disclosure_registry(inv)
    # Contrasting distinct component scopes MUST NOT falsely trigger input contradiction or output contradiction!
    assert reg.input_contradictions == []
    d_split = _make_draft(
        [{"claim_number": 1, "claim_text": "A gateway controller is powered by a lithium battery, while a soil moisture sensor operates without battery.", "referenced_components": ["gateway controller", "soil moisture sensor", "lithium battery"]}],
        comps=["soil moisture sensor", "gateway controller", "lithium battery"],
        problem="Field sensor operates without battery.",
        overview="Gateway controller and soil moisture sensor.",
        mech="Soil moisture sensor operates without battery.",
    )
    uc_neg = [f.structured_constraint for f in reg.constraint_features() if (f.structured_constraint or {}).get("operator") == "NEGATION"]
    from src.drafting.constraint_verifier import StructuredTechnicalConstraint
    st_list = [StructuredTechnicalConstraint(**d) for d in uc_neg]
    sum_split = verify_structured_constraints(st_list, d_split, component_features=reg.component_features())
    assert sum_split.preserved == sum_split.total

    # Unrelated "without delay" must NOT save a positive battery contradiction!
    d_unrel = _make_draft(
        [{"claim_number": 1, "claim_text": "A soil moisture sensor opens without delay while powered by a lithium battery.", "referenced_components": ["soil moisture sensor"]}],
        comps=["soil moisture sensor"],
    )
    sum_unrel = verify_structured_constraints(st_list, d_unrel, component_features=reg.component_features())
    assert sum_unrel.preserved == 0
    assert sum_unrel.details[0].status == "INVERTED"

    # Valid negations ("without using a battery", "batarya kullanmadan çalışır")
    d_val_en = _make_draft([{"claim_number": 1, "claim_text": "A soil moisture sensor operating without using a battery.", "referenced_components": ["soil moisture sensor"]}], comps=["soil moisture sensor"])
    assert verify_structured_constraints(st_list, d_val_en, component_features=reg.component_features()).preserved == 1
    d_val_tr = _make_draft([{"claim_number": 1, "claim_text": "Sistem batarya kullanmadan çalışır.", "referenced_components": ["toprak nem sensörü"]}], lang="tr", comps=["toprak nem sensörü"])
    assert verify_structured_constraints(st_list, d_val_tr, component_features=reg.component_features()).preserved == 1


def test_s05_en_above_vs_below_blocked_and_repair_receives_context() -> None:
    sc_s05 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S05-EN")
    s05_ex = json.loads((R08_EX_DIR / "r08_r07f14_R07F-S05-EN__B_BM25_RAG_7B.json").read_text(encoding="utf-8"))
    reg = build_user_disclosure_registry(sc_s05)
    vr = verify_patent_draft(s05_ex["draft_data"], None, _inv_blob(sc_s05), fact_registry=reg)
    assert vr.export_as_clean_draft_allowed is False
    assert any(i.code == "UC_CONSTRAINT_CONTRADICTION_ACROSS_CLAIMS" for i in vr.issues)

    # Verify STAGE_D2_REPAIR receives previous Claim 2 text & UC-02 requirement and re-verifies whole draft
    seen_d2_prompts: list[str] = []

    class _S05Mock(BaseLLMProvider):
        provider_id = "MOCK_S05"
        model_id = "mock:7b"
        model_version = "v1"
        is_mock = True

        def check_health(self) -> ProviderHealth:
            return ProviderHealth(available=True, status="AVAILABLE", provider_id="MOCK_S05", model_id="mock:7b", model_version="v1", is_mock=True, detail="ok")

        def generate(self, req: LLMRequest) -> LLMResponse:
            props = set(((req.response_schema or {}).get("properties") or {}).keys())
            if "components" in props:
                data = {
                    "title": sc_s05["title"], "technical_field": "Distributed caching.", "non_binding_cpc_hints": ["H04L"],
                    "technical_problem": sc_s05["technical_problem"],
                    "overview": "Replicated edge cache router avoids storing plaintext session keys.",
                    "user_disclosed_features": sc_s05["components"],
                    "components": [{"feature_id": f"UF-0{i+1}", "name": c, "role": "Cache component.", "origin": "USER_DISCLOSED"} for i, c in enumerate(sc_s05["components"])],
                    "working_mechanism": "An epoch fencing verifier feeds a replicated cache router throttling above 85% buffer utilization within 40 ms without storing plaintext session keys.",
                    "model_technical_suggestions": [], "assumptions_requiring_user_verification": [], "missing_information_and_user_questions": [],
                }
            elif "independent_claim" in props:
                data = {"independent_claim": {"claim_number": 1, "claim_text": "An epoch fencing verifier feeding a replicated cache router with a buffer utilization monitor, tail-latency throttler, and replica state table throttling above 85% buffer utilization within 40 ms without storing plaintext session keys.", "referenced_components": sc_s05["components"], "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05"]}}
            else:
                seen_d2_prompts.append(req.system_prompt)
                if len(seen_d2_prompts) == 1:
                    txt = "The router of claim 1 reroutes stale requests using the tail-latency throttler below 85% buffer utilization."
                else:
                    txt = "The router of claim 1 reroutes stale requests using the tail-latency throttler above 85% buffer utilization."
                data = {"dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": txt, "referenced_components": ["replicated cache router", "tail-latency throttler"], "referenced_feature_ids": ["UF-02", "UF-04"]}]}
            return LLMResponse(ok=True, raw_text=json.dumps(data), provider_id="MOCK_S05", model_id="mock:7b", model_version="v1", is_mock=True, usage=ProviderUsage(input_tokens=10, output_tokens=10, total_tokens=20, is_exact=True), latency_ms=1.0, done_reason="stop", structured_output_mode="JSON_SCHEMA")

    res = ModularPatentDraftingPipeline(None, llm_provider=_S05Mock()).run_modular(sc_s05, mode="LLM_ONLY", output_language="en", split_stage_d=True, enable_single_repair=True)
    assert PROMPT_VERSION_MODULAR_V9_R09 == "PATENT_DRAFT_MODULAR_PROMPT_V9_R09"
    assert len(compute_modular_v9_prompt_sha256()) == 64
    assert len(seen_d2_prompts) == 2
    assert "PREVIOUS CLAIM 2:" in seen_d2_prompts[1] and "below 85%" in seen_d2_prompts[1]
    assert "UC-02" in seen_d2_prompts[1]
    assert res.verification_report.export_as_clean_draft_allowed is True


# ==============================================================================
# 3. UR ACTOR, DIRECTION, PREPOSITIONAL SCOPE & SOURCE EXTRACTION
# ==============================================================================

def test_ur_without_noun_scope_and_true_negation_counterexamples() -> None:
    sc_s03 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S03-EN")
    reg_s03 = build_user_disclosure_registry(sc_s03)
    sbs_s03 = [r for r in reg_s03.relations if r.relation_subtype == "ADJACENT_SIDE_BY_SIDE"]
    d_s03_ok = _make_draft([{"claim_number": 1, "claim_text": "A ring band comprising a dual-band optical emitter and photodiode window arranged side-by-side without fingertip adhesive tape.", "referenced_components": ["dual-band optical emitter", "photodiode window"]}], comps=sc_s03["components"])
    assert any(d.status == "PRESERVED_IN_CLAIMS_MECHANICAL" for d in verify_structured_relations(sbs_s03, d_s03_ok, component_features=reg_s03.component_features()).details)

    # True EN relation negations MUST stay CONTRADICTED!
    for neg_txt in (
        "A ring band wherein the dual-band optical emitter and photodiode window are not arranged side-by-side.",
        "A ring band comprising a dual-band optical emitter and photodiode window without being side-by-side.",
    ):
        d_bad = _make_draft([{"claim_number": 1, "claim_text": neg_txt, "referenced_components": ["dual-band optical emitter", "photodiode window"]}], comps=sc_s03["components"])
        assert any(d.status == "CONTRADICTED" for d in verify_structured_relations(sbs_s03, d_bad, component_features=reg_s03.component_features()).details), neg_txt

    # S06-EN opposing each other without external torque wrenches -> PRESERVED!
    sc_s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S06-EN")
    reg_s06 = build_user_disclosure_registry(sc_s06)
    opp_s06 = [r for r in reg_s06.relations if r.relation_subtype == "OPPOSING_FACING"]
    assert opp_s06[0].source_uf_ids == ["UF-01"] and opp_s06[0].target_uf_ids == []
    d_s06_ok = _make_draft([{"claim_number": 1, "claim_text": "A gripper with compliant gripping jaws mounted opposing each other without external torque wrenches.", "referenced_components": ["compliant gripping jaws"]}], comps=sc_s06["components"])
    assert any(d.status == "PRESERVED_IN_CLAIMS_MECHANICAL" for d in verify_structured_relations(opp_s06, d_s06_ok, component_features=reg_s06.component_features()).details)

    d_s06_bad = _make_draft([{"claim_number": 1, "claim_text": "A gripper with compliant gripping jaws instead of opposing each other.", "referenced_components": ["compliant gripping jaws"]}], comps=sc_s06["components"])
    assert any(d.status == "CONTRADICTED" for d in verify_structured_relations(opp_s06, d_s06_bad, component_features=reg_s06.component_features()).details)

    # TR pre-cue "olmadan" MUST NOT negate; TR post-cue "yerleştirilmeden"/"değildir" MUST block!
    sc_s06_tr = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S06-TR")
    reg_s06_tr = build_user_disclosure_registry(sc_s06_tr)
    opp_tr = [r for r in reg_s06_tr.relations if r.relation_subtype == "OPPOSING_FACING"]
    assert opp_tr[0].source_uf_ids == ["UF-01"] and opp_tr[0].target_uf_ids == []
    assert not any(r.relation_subtype == "HOUSED_IN" and "15 ms" in r.original_user_text for r in reg_s06_tr.relations)

    d_tr_ok = _make_draft([{"claim_number": 1, "claim_text": "Harici tork anahtarı olmadan karşılıklı yerleştirilen uyumlu kavrama çeneleri içerir.", "referenced_components": ["uyumlu kavrama çeneleri"]}], lang="tr", comps=sc_s06_tr["components"])
    assert any(d.status == "PRESERVED_IN_CLAIMS_MECHANICAL" for d in verify_structured_relations(opp_tr, d_tr_ok, component_features=reg_s06_tr.component_features()).details)
    for bad_tr_txt in (
        "Uyumlu kavrama çeneleri karşılıklı yerleştirilmeden çalışır.",
        "Uyumlu kavrama çeneleri karşılıklı değildir.",
    ):
        d_tr_bad = _make_draft([{"claim_number": 1, "claim_text": bad_tr_txt, "referenced_components": ["uyumlu kavrama çeneleri"]}], lang="tr", comps=sc_s06_tr["components"])
        assert any(d.status == "CONTRADICTED" for d in verify_structured_relations(opp_tr, d_tr_bad, component_features=reg_s06_tr.component_features()).details), bad_tr_txt


def test_source_ur_extraction_s01_s06_live_en_and_ambiguity() -> None:
    # S01-EN: mixing manifold is a placement modifier, NOT the subject of `regulate`!
    sc_s01 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S01-EN")
    reg_s01 = build_user_disclosure_registry(sc_s01)
    ur_reg = next(r for r in reg_s01.relations if r.relation_subtype == "CONTROLS_REGULATES")
    assert ur_reg.source_uf_ids == ["UF-01", "UF-02"]
    assert ur_reg.target_uf_ids == ["UF-04"]

    # R08 S01-EN Claim 3 passive manifold flags explicit ACTOR_SUBSTITUTION (upgraded from R09 WARNING -> R10 ERROR!)
    d_sub = _make_draft([{"claim_number": 3, "claim_text": "The dual-zone mixing manifold of claim 1, wherein the shutoff valve is regulated by the mixing manifold.", "referenced_components": ["mixing manifold", "shutoff valve"]}], comps=sc_s01["components"])
    det_sub = verify_structured_relations([ur_reg], d_sub, component_features=reg_s01.component_features()).details[0]
    assert det_sub.status == "ACTOR_SUBSTITUTION" and det_sub.substituted_actor_uf_id == "UF-03" and not det_sub.preserved_mechanical

    # True reversal ("shutoff valve regulates inline EC probe") MUST still be REVERSED!
    d_rev = _make_draft([{"claim_number": 3, "claim_text": "Wherein the shutoff valve regulates the inline EC probe.", "referenced_components": ["shutoff valve", "inline EC probe"]}], comps=sc_s01["components"])
    det_rev = verify_structured_relations([ur_reg], d_rev, component_features=reg_s01.component_features()).details[0]
    assert det_rev.status == "REVERSED"

    # S06-EN: "when the optical slip detector triggers" must NOT emit bogus UF-03 -> UF-02 SIGNAL_DATA_FLOW!
    sc_s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S06-EN")
    reg_s06 = build_user_disclosure_registry(sc_s06)
    assert not any(
        r.relation_type == "SIGNAL_DATA_FLOW" and r.source_uf_ids == ["UF-03"] and r.target_uf_ids == ["UF-02"]
        for r in reg_s06.relations
    )

    # Live EN->EN: "Trigger the irrigation valve via the flow control center" -> UF-04 -> UF-05
    reg_live = build_user_disclosure_registry(_LIVE_EN_INV)
    ur_trig = next(r for r in reg_live.relations if r.relation_subtype == "CONTROLS_REGULATES" and r.source_field == "working_steps")
    assert ur_trig.source_uf_ids == ["UF-04"] and ur_trig.target_uf_ids == ["UF-05"] and not ur_trig.actor_ambiguous

    # Agentless imperative ("Trigger the irrigation valve") -> ambiguous, NEVER valve controlling itself/controller!
    amb_inv = dict(_LIVE_EN_INV, working_steps="1. Measure moisture. 2. Trigger the irrigation valve.")
    reg_amb = build_user_disclosure_registry(amb_inv)
    ur_amb = next(r for r in reg_amb.relations if r.relation_subtype == "CONTROLS_REGULATES" and r.source_field == "working_steps")
    assert ur_amb.source_uf_ids == [] and ur_amb.target_uf_ids == ["UF-05"] and ur_amb.actor_ambiguous is True
    d_amb = _make_draft([{"claim_number": 1, "claim_text": "The irrigation valve regulates the flow control center.", "referenced_components": ["irrigation valve", "flow control center"]}], comps=amb_inv["components"])
    det_amb = verify_structured_relations([ur_amb], d_amb, component_features=reg_amb.component_features()).details[0]
    assert det_amb.status == "NEEDS_HUMAN_SEMANTIC_REVIEW" and det_amb.preserved_mechanical is False and det_amb.direction_verified is None


# ==============================================================================
# 4. EN->TR SAVED FIXTURE & BILINGUAL TRANSLATION PIPELINE
# ==============================================================================

def test_en_to_tr_saved_f3_fixture_and_clean_pipeline() -> None:
    f3_md = (R08_DL_DIR / "f3_en_to_tr_unverified_research_output_with_warnings.md").read_text(encoding="utf-8")
    f3_findings = audit_rendered_markdown(f3_md, output_language="tr")
    f3_codes = {f.code for f in f3_findings}
    assert "TR_EN_LANGUAGE_MIXING" in f3_codes
    assert "TURKISH_TERMINOLOGY_CORRUPTION" in f3_codes

    # Offline EN->TR structured fallback translates all 5 components cleanly with 0 English nouns
    st_tr = translate_structured_invention_en_to_tr(_LIVE_EN_INV, llm_provider=None)
    assert st_tr.components_tr["UF-01"] == "toprak nem sensörü"
    assert st_tr.components_tr["UF-02"] == "barometrik sensör"
    assert st_tr.components_tr["UF-03"] == "toprak kazığı gövdesi"
    assert st_tr.components_tr["UF-04"] == "akış kontrol merkezi"
    assert st_tr.components_tr["UF-05"] == "sulama vanası"
    assert "olmadan" in st_tr.constraints_tr["UC-01"].lower()
    assert st_tr.number_unit_preservation_rate == 1.0

    # Mock EN->TR pipeline with corrupted LLM component name sanitized by feature_id
    class _EnTrMock(BaseLLMProvider):
        provider_id = "MOCK_ENTR"
        model_id = "mock:7b"
        model_version = "v1"
        is_mock = True

        def check_health(self) -> ProviderHealth:
            return ProviderHealth(available=True, status="AVAILABLE", provider_id="MOCK_ENTR", model_id="mock:7b", model_version="v1", is_mock=True, detail="ok")

        def generate(self, req: LLMRequest) -> LLMResponse:
            props = set(((req.response_schema or {}).get("properties") or {}).keys())
            if "components" in props:
                data = {
                    "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
                    "technical_field": "Tarımsal sulama sistemleri.",
                    "non_binding_cpc_hints": ["A01G"],
                    "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan hatalı ölçüm yapar.",
                    "overview": "Barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerinde yan yana konumlandırılır.",
                    "user_disclosed_features": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
                    "components": [
                        {"feature_id": "UF-01", "name": "toprak nem sensörü", "role": "Toprak nemini ölçer.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-02", "name": "barometric sensor", "role": "Atmosfer basıncını ölçer.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-03", "name": "topuram stake body", "role": "Sensörleri taşır.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-04", "name": "akış kontrol merkezi", "role": "Akışı yönetir.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-05", "name": "sulama vanası", "role": "Sulama akışını düzenler.", "origin": "USER_DISCLOSED"},
                    ],
                    "working_mechanism": "Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.",
                    "model_technical_suggestions": [], "assumptions_requiring_user_verification": [], "missing_information_and_user_questions": [],
                }
            elif "independent_claim" in props:
                data = {"independent_claim": {"claim_number": 1, "claim_text": "Toprak kazığı gövdesi üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü ile gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanası tetikleyen akış kontrol merkezi içerir.", "referenced_components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"], "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05", "UC-01", "UC-02"]}}
            else:
                data = {"dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre barometrik sensör ve toprak nem sensörü yan yana konumlandırılır.", "referenced_components": ["barometrik sensör", "toprak nem sensörü"], "referenced_feature_ids": ["UF-01", "UF-02"]}]}
            return LLMResponse(ok=True, raw_text=json.dumps(data, ensure_ascii=False), provider_id="MOCK_ENTR", model_id="mock:7b", model_version="v1", is_mock=True, usage=ProviderUsage(input_tokens=10, output_tokens=10, total_tokens=20, is_exact=True), latency_ms=1.0, done_reason="stop", structured_output_mode="JSON_SCHEMA")

    res = ModularPatentDraftingPipeline(None, llm_provider=_EnTrMock()).run_modular(
        _LIVE_EN_INV, mode="LLM_ONLY", output_language="tr", split_stage_d=True, structured_tr=st_tr.to_dict(), enable_single_repair=False
    )
    assert res.verification_report.component_coverage_rate == 1.0
    assert res.verification_report.uc_constraints_preserved == res.verification_report.uc_constraints_total
    assert res.verification_report.technical_relations_missing_in_claims == 0
    assert res.verification_report.rendered_markdown_audit_passed is True
    assert res.verification_report.export_as_clean_draft_allowed is True
    assert "stake" not in res.draft_markdown.lower() and "topuram" not in res.draft_markdown.lower()


# ==============================================================================
# 5. SECRET SCANNER EXIT CODES & USPTO ODP OFFLINE REGRESSION
# ==============================================================================

def test_scan_secrets_real_exit_codes_and_redacted_output(tmp_path: Path) -> None:
    clean_f = tmp_path / "clean.txt"
    clean_f.write_text("Nothing sensitive here.\n", encoding="utf-8")
    r_ok = subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "scan_secrets.py"), "--paths", str(clean_f)], capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0 and "PASS:" in r_ok.stdout

    fake_tok = "ghp_" + "A1B2C3D4E5F6G7H8I9J0K1L2"
    dirty_f = tmp_path / "dirty.txt"
    dirty_f.write_text(f"token={fake_tok}\n", encoding="utf-8")
    r_bad = subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "scan_secrets.py"), "--paths", str(dirty_f)], capture_output=True, text=True, check=False)
    assert r_bad.returncode == 1 and "FAILED:" in r_bad.stdout
    assert fake_tok not in r_bad.stdout and fake_tok[:12] not in r_bad.stdout
    assert fake_tok not in r_bad.stderr


def test_uspto_odp_offline_consent_and_rag_separation() -> None:
    synth_key = "sk-" + "9876543210fedcba98765432"
    prev = preview_external_query(f"Call +90 555 111 22 33 email x@y.org {synth_key}")
    assert prev["redacted_phone"] and prev["redacted_email"] and prev["redacted_secrets"]
    assert "555 111" not in prev["sanitized_query"] and synth_key[:10] not in prev["sanitized_query"]

    p_no_key = USPTOOpenDataPortalProvider(api_key="", min_interval_seconds=0.0)
    assert p_no_key.discover_with_status("soil", user_confirmed=True)["status"] == "API_KEY_REQUIRED"
    assert p_no_key.requests_made == 0
    assert p_no_key.fetch_fulltext("US10000000B2")["rag_evidence_eligible"] is False
    assert p_no_key.discover_with_status("beta", user_confirmed=True, expected_sanitized_query="alpha", expected_target_endpoint=USPTO_ODP_SEARCH_URL)["status"] == "CONSENT_MISMATCH"


# ==============================================================================
# 6. R09 TARGETED RELATION & SECTION-HINT EDGE CASES
# ==============================================================================

def test_s05_nominalized_routing_and_passive_provided_by_not_reversed() -> None:
    s05_path = R08_EX_DIR / "r08_r07f14_R07F-S05-EN__B_BM25_RAG_7B.json"
    s05_data = json.loads(s05_path.read_text(encoding="utf-8"))
    sc_s05 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S05-EN")
    reg_s05 = build_user_disclosure_registry(sc_s05)
    summ = verify_structured_relations(reg_s05.relations, s05_data["draft_data"], component_features=reg_s05.component_features())
    assert not any(d.status == "REVERSED" for d in summ.details)


def test_s01_en_claim3_actor_substitution_surfaced_alongside_claim1_match() -> None:
    s01_path = R08_EX_DIR / "r08_r07f14_R07F-S01-EN__B_BM25_RAG_7B.json"
    s01_data = json.loads(s01_path.read_text(encoding="utf-8"))
    sc_s01 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S01-EN")
    reg_s01 = build_user_disclosure_registry(sc_s01)
    vr = verify_patent_draft(s01_data["draft_data"], None, _inv_blob(sc_s01), fact_registry=reg_s01)
    sub_urs = [d for d in vr.technical_relation_details if d.get("substituted_actor_uf_id") == "UF-03"]
    assert len(sub_urs) >= 1
    # R10 upgraded explicit actor substitution from WARNING to hard-blocking ERROR!
    assert any(i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION" and i.severity == "ERROR" for i in vr.issues)


def test_markdown_audit_section_hint_maps_section3_component_leak_accurately() -> None:
    dd = _make_draft(
        [{"claim_number": 1, "claim_text": "Sıcaklık sensörü içeren cihaz.", "referenced_components": ["sıcaklık sensörü"]}],
        lang="tr",
        comps=["probe birimi"],
    )
    dd["section_1_title_and_field"]["title"] = "Probe Tabanlı Ölçüm Cihazı"
    md = render_draft_markdown(dd)
    findings = audit_rendered_markdown(md, output_language="tr", draft_dict=dd)
    comp_hits = [f for f in findings if f.code == "TR_EN_LANGUAGE_MIXING" and "probe" in [m.lower() for m in f.matched_terms]]
    assert len(comp_hits) >= 1
    assert any(f.field_path == "rendered_markdown::section_3.components[0].name" for f in comp_hits)
    assert any(f.field_path == "rendered_markdown::section_1.title" and "line 1" in f.message for f in comp_hits)


def test_turkish_untranslated_stake_and_corruptions_blocked_in_any_field() -> None:
    # 1. 'Stake' in title/overview + 'topyeküldesi' in Claim 1 + 'topkazığının' in Claim 3 MUST block;
    # valid Turkish 'karıştırma manifoldu' MUST NOT false-positive.
    dd = _make_draft(
        [{"claim_number": 1, "claim_text": "Toprak kazığı gövdesi ve karıştırma manifoldu içeren sistemde topyeküldesi 45 kPa altında çalışır.", "referenced_components": ["toprak kazığı gövdesi"]}],
        dep_claims=[{"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre topkazığının üzerinde sensör bulunur.", "referenced_components": ["toprak kazığı gövdesi"]}],
        lang="tr",
        comps=["toprak kazığı gövdesi"],
        overview="Bu toprak stake sistemi karıştırma manifoldu kullanır.",
    )
    dd["section_1_title_and_field"]["title"] = "Barometrik Toprak Stake Kontrol Merkezi"
    vr = verify_patent_draft(dd, None, "")
    assert vr.export_as_clean_draft_allowed is False
    err_msgs = " ".join(i.message.lower() for i in vr.issues if i.severity == "ERROR")
    assert "stake" in err_msgs
    assert "topyeküldesi" in err_msgs
    assert "topkazığının" in err_msgs
    assert "manifold" not in err_msgs

    md = render_draft_markdown(dd)
    md_f = audit_rendered_markdown(md, output_language="tr", draft_dict=dd)
    md_msgs = " ".join(f.message.lower() for f in md_f if f.severity == "ERROR")
    assert "stake" in md_msgs and "topyeküldesi" in md_msgs and "topkazığının" in md_msgs
    assert "manifold" not in md_msgs

    # Valid Turkish prose with 'karıştırma manifoldu' passes cleanly!
    dd_clean = _make_draft(
        [{"claim_number": 1, "claim_text": "Toprak kazığı gövdesi ve karıştırma manifoldu içeren sistem.", "referenced_components": ["toprak kazığı gövdesi"]}],
        lang="tr",
        comps=["toprak kazığı gövdesi"],
        overview="Bu toprak kazığı sistemi karıştırma manifoldu kullanır.",
        mech="Çalışma mekanizması karıştırma manifoldu üzerinden sağlanır.",
        problem="Açık arazi teknik problemi açıklanmaktadır.",
    )
    dd_clean["section_1_title_and_field"]["title"] = "Barometrik Toprak Kazığı Kontrol Merkezi"
    dd_clean["section_1_title_and_field"]["technical_field"] = "Tarım sulama sistemleri."
    vr_clean = verify_patent_draft(dd_clean, None, "toprak kazığı gövdesi karıştırma manifoldu sulama")
    assert vr_clean.export_as_clean_draft_allowed is True
    assert vr_clean.rendered_markdown_audit_passed is True


def test_polisher_fixes_senzoru_in_stage_b_but_never_guesses_topyekuldesi_or_topkazigi() -> None:
    dd = _make_draft(
        [{"claim_number": 1, "claim_text": "Toprak nem sensörü topyeküldesi ve topkazığının üzerinde çalışır.", "referenced_components": ["toprak nem sensörü"]}],
        lang="tr",
        comps=["toprak nem sensörü"],
        overview="Barometrik senzörü ile ölçüm yapılır.",
        mech="Sistem toprak nem sensörü ile çalışır.",
        problem="Açık arazi problemi.",
        refs=[{
            "evidence_id": "EV-01",
            "publication_number": "US20170208755A1",
            "claim_number": 3,
            "section_type": "CLAIMS",
            "chunk_id": "US20170208755A1_CLAIMS_0031",
            "quote": "said barometric sensor and said soil moisture sensor",
            "quote_start_char": 159,
            "quote_end_char": 211,
            "quote_span_id": "SP-01",
            "summary": "İncelenen pasaj barometrik senzörü içerir.",
        }],
    )
    pol_dd, pol_rep = apply_bounded_terminology_polish(dd, None)
    assert pol_rep.applied is True and pol_rep.reverted is False
    assert "sensörü" in pol_dd["section_3_detailed_description"]["overview"]
    assert "sensörü" in pol_dd["section_2_background_and_problem"]["prior_art_references"][0]["summary"]
    # Immutable quote/offsets/IDs unchanged!
    ref0 = pol_dd["section_2_background_and_problem"]["prior_art_references"][0]
    assert ref0["quote"] == "said barometric sensor and said soil moisture sensor"
    assert ref0["quote_start_char"] == 159 and ref0["quote_end_char"] == 211 and ref0["quote_span_id"] == "SP-01"
    # Ambiguous corruptions NOT guessed -> remain blocked fail-closed!
    cl_txt = pol_dd["section_4_draft_claims"]["independent_claims"][0]["claim_text"]
    assert "topyeküldesi" in cl_txt and "topkazığının" in cl_txt
    vr = verify_patent_draft(pol_dd, None, "")
    assert vr.export_as_clean_draft_allowed is False
    assert any(i.code == "TURKISH_TERMINOLOGY_CORRUPTION" for i in vr.issues)
