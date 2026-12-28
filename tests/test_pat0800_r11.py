"""Zero-LLM Deterministic Acceptance & Regression Tests for PAT-0800-D01-R11.

Covers:
1. Multi-actor active & passive verification on R09 live f4_en_to_en (supported actor MUST NOT
   mask unsupported second actor), multi-recipient negative, TR multi-actor active/passive,
   genuine multi-actor disclosure (2-actor and 3-actor), and condition mismatch on one actor.
2. Saved R10 T3 unresolved TR SOV ('Akış kontrol merkezi besler') MUST block clean export
   with TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM on claim=3 (not hidden by Claim 1 / SKIP),
   while valid TR SOV & S01-TR locative clauses pass with zero false positives.
3. Production `run_modular()` Stage D2 repair calls `repair_dependent_claims()`, targets only
   failing Claim 3, and preserves unaffected Claim 2 (including `referenced_components`!) byte-identically
   even if the repair LLM attempts to mutate Claim 2.
4. Saved R10 T4 Claim 2 ('barometrik sensör ile beslenir') blocks on claim=2 with
   RECIPIENT_SUBSTITUTION (UF-01) and exact span; garbled Stage B summary ('bal vavüme birim
   ve bir hesaplamaca cihazı') blocks with TURKISH_TERMINOLOGY_CORRUPTION; polisher never
   guesses garbled words; Stage B repair uses verified quote glossary hints cleanly; bounded
   fallback emits strictly limited quote-only summary + STAGE_B_SUMMARY_UNCERTAIN_REQUIRES_HUMAN_REVIEW
   forcing warning output (`export_as_clean_draft_allowed=False`) while preserving all immutable
   metadata, quote, offsets, span_id, limitations, and Sections 1/3/4 byte-identically.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

from src.drafting.draft_polisher import apply_bounded_terminology_polish
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import (
    PROMPT_VERSION_MODULAR_V11_R11,
    ModularPatentDraftingPipeline,
    build_bounded_stage_b_fallback_summary,
    compute_modular_v11_prompt_sha256,
    extract_r02_metadata,
    extract_verified_quote_glossary_hints,
)
from src.drafting.r07_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R07
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_EN,
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
    render_draft_markdown,
)
from src.drafting.verifier import evaluate_clean_export_gate, verify_patent_draft

ROOT_DIR = Path(__file__).resolve().parent.parent
R09_DL = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R09" / "downloads"
R10_EX = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R10" / "examples"

_LIVE_EN_INV = {
    "title": "Barometric Compensated Soil Stake Moisture Flow Control Center",
    "technical_problem": "Open-field irrigation sensors misread soil moisture during sudden atmospheric pressure shifts without buried mains cables.",
    "proposed_solution": "A barometric sensor and soil moisture probe mounted side-by-side along a soil stake feed a flow control center regulating an irrigation valve when soil moisture drops below 45 kPa.",
    "components": ["soil moisture sensor", "barometric sensor", "soil stake body", "flow control center", "irrigation valve"],
    "working_steps": "1. Measure barometric pressure and soil moisture without buried mains cables. 2. Apply compensation when soil moisture drops below 45 kPa. 3. Trigger the irrigation valve via the flow control center.",
}

_LIVE_TR_INV = {
    "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
    "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
    "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
    "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
    "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
}


def _inv_blob(inv: dict[str, Any]) -> str:
    return " ".join([
        str(inv.get("title") or ""),
        str(inv.get("technical_problem") or ""),
        str(inv.get("proposed_solution") or ""),
        ", ".join(str(c) for c in (inv.get("components") or [])),
        str(inv.get("working_steps") or ""),
    ])


def _ev_from_dict(ed: dict[str, Any]) -> EvidenceBundle:
    items = [EvidenceItem(**it) for it in ed["evidence_items"]]
    bud = ContextBudgetReport(**ed["budget_report"])
    d = dict(ed)
    d["evidence_items"] = items
    d["budget_report"] = bud
    sig = set(inspect.signature(EvidenceBundle.__init__).parameters) - {"self"}
    return EvidenceBundle(**{k: v for k, v in d.items() if k in sig})


class _ScriptedMockLLM(BaseLLMProvider):
    provider_id = "MOCK_R11"
    model_id = "mock-r11:7b"
    is_mock = True

    def model_version(self) -> str:
        return "v1"

    def __init__(self, handler):
        self.handler = handler
        self.requests: list[LLMRequest] = []

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(available=True, provider_id=self.provider_id, model_id=self.model_id, model_version="v1", status="READY", detail="mock", is_mock=True)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        payload = self.handler(request)
        return LLMResponse(
            ok=True,
            raw_text=json.dumps(payload, ensure_ascii=False),
            provider_id=self.provider_id,
            model_id=self.model_id,
            model_version="v1",
            is_mock=True,
            usage=ProviderUsage(input_tokens=10, output_tokens=10, total_tokens=20, is_exact=True),
            latency_ms=1.0,
            done_reason="stop",
            structured_output_mode="JSON_SCHEMA",
        )


def _assert_unified_blocked(draft: dict[str, Any], vr: Any, lang: str) -> None:
    assert vr.export_as_clean_draft_allowed is False
    md = render_draft_markdown(draft, verification_report=vr)
    ok, _ = evaluate_clean_export_gate(None, vr, rendered_markdown=md, output_language=lang, draft_dict=draft)
    assert ok is False


def _make_tr_draft(claim_text: str, dep_claims: list[dict[str, Any]] | None = None, *, inv: dict[str, Any] = _LIVE_TR_INV) -> dict[str, Any]:
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": inv["title"], "technical_field": "Sulama ve kontrol sistemleri alanıdır.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": inv["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Açık arazi sulama kontrol sistemi gömülü şebeke kablosu olmadan çalışır.",
            "user_disclosed_features": list(inv["components"]),
            "components": [{"name": c, "role": "Sistemde görev yapar.", "origin": "USER_DISCLOSED"} for c in inv["components"]],
            "working_mechanism": "Barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": claim_text, "referenced_components": list(inv["components"])}],
            "dependent_claims": dep_claims or [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }


def test_r11_multi_actor_active_and_passive_blocked_on_claim3() -> None:
    f4 = json.loads((R09_DL / "f4_en_to_en_patent_draft_preliminary.json").read_text(encoding="utf-8"))
    ev4 = _ev_from_dict(f4["evidence_bundle"])
    reg = build_user_disclosure_registry(_LIVE_EN_INV)

    for label, c3_txt in (
        (
            "ACTIVE",
            "The system of claim 1, whereupon when the soil moisture tension drops to a level below 45 kPa, "
            "the flow control center and the soil stake body regulate the irrigation valve accordingly.",
        ),
        (
            "PASSIVE",
            "The system of claim 1, whereupon when the soil moisture tension drops to a level below 45 kPa, "
            "the irrigation valve is regulated by the flow control center and the soil stake body accordingly.",
        ),
    ):
        v = copy.deepcopy(f4["draft_data"])
        v["section_4_draft_claims"]["dependent_claims"][-1]["claim_text"] = c3_txt
        vr = verify_patent_draft(v, ev4, _inv_blob(_LIVE_EN_INV), fact_registry=reg)
        _assert_unified_blocked(v, vr, "en")
        errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION"]
        assert errs, f"Expected ACTOR_SUBSTITUTION for {label}"
        assert all(i.severity == "ERROR" and i.field_path == "section_4.dependent_claims[claim=3]" for i in errs)
        det = next(d for d in vr.technical_relation_details if d.get("issue_code") == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION")
        assert det["substituted_actor_uf_id"] == "UF-03"
        assert det["matched_claim_number"] == 3
        sp = det["violation_text_span"]
        assert isinstance(sp, dict) and 0 <= sp["start"] < sp["end"] <= len(c3_txt)
        assert "soil stake body" in c3_txt[sp["start"] : sp["end"]].lower()

    # Multi-recipient negative: supported recipient (flow control center) MUST NOT mask unsupported soil moisture sensor!
    v_mr = copy.deepcopy(f4["draft_data"])
    c3_mr = "The system of claim 1, wherein the barometric sensor feeds the flow control center and the soil moisture sensor when soil moisture drops below 45 kPa."
    v_mr["section_4_draft_claims"]["dependent_claims"][-1]["claim_text"] = c3_mr
    vr_mr = verify_patent_draft(v_mr, ev4, _inv_blob(_LIVE_EN_INV), fact_registry=reg)
    _assert_unified_blocked(v_mr, vr_mr, "en")
    assert any(i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION" and i.field_path == "section_4.dependent_claims[claim=3]" for i in vr_mr.issues)
    det_mr = next(d for d in vr_mr.technical_relation_details if d.get("issue_code") == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION")
    assert det_mr["substituted_recipient_uf_id"] == "UF-01"


def test_r11_tr_multi_actor_and_genuine_multi_actor_disclosures() -> None:
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    for label, txt in (
        ("TR_ACTIVE", "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler ve akış kontrol merkezi ve toprak kazığı gövdesi sulama vanasını düzenler."),
        ("TR_PASSIVE", "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler ve sulama vanası akış kontrol merkezi ve toprak kazığı gövdesi tarafından düzenlenir."),
    ):
        # Add a disclosed TR CONTROLS_REGULATES relation (UF-04 -> UF-05) explicitly for this test
        inv_with_reg = dict(
            _LIVE_TR_INV,
            proposed_solution="Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu akış kontrol merkezini besler. Toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi sulama vanasını düzenler.",
        )
        r_with = build_user_disclosure_registry(inv_with_reg)
        vr = verify_patent_draft(_make_tr_draft(txt, inv=inv_with_reg), None, _inv_blob(inv_with_reg), fact_registry=r_with)
        _assert_unified_blocked(_make_tr_draft(txt, inv=inv_with_reg), vr, "tr")
        assert any(i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION" and "claim=1" in i.field_path for i in vr.issues), label

    # Genuine 3-actor user disclosure PASSES both active & passive!
    inv_3a = {
        "title": "Tri-Sensor Valve Controller",
        "technical_problem": "Irrigation valve needs three independent measurements.",
        "proposed_solution": "The soil moisture sensor, barometric sensor, and temperature sensor regulate the irrigation valve when moisture drops below 45 kPa.",
        "components": ["soil moisture sensor", "barometric sensor", "temperature sensor", "irrigation valve", "battery pack"],
        "working_steps": "1. Read all three sensors. 2. Regulate irrigation valve below 45 kPa.",
    }
    reg_3a = build_user_disclosure_registry(inv_3a)
    ur_3a = next(r for r in reg_3a.relations if r.relation_subtype == "CONTROLS_REGULATES")
    assert set(ur_3a.source_uf_ids) == {"UF-01", "UF-02", "UF-03"}

    def _d3(cl_txt: str) -> dict[str, Any]:
        return {
            "schema_version": DRAFT_SCHEMA_VERSION,
            "output_language": "en",
            "generation_mode": "LLM_ONLY",
            "section_1_title_and_field": {"title": inv_3a["title"], "technical_field": "Control systems.", "non_binding_cpc_hints": []},
            "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": inv_3a["technical_problem"], "prior_art_limitations": []},
            "section_3_detailed_description": {
                "overview": "Tri-sensor irrigation controller overview.",
                "user_disclosed_features": list(inv_3a["components"]),
                "components": [{"name": c, "role": "Operates in system.", "origin": "USER_DISCLOSED"} for c in inv_3a["components"]],
                "working_mechanism": "The soil moisture sensor, barometric sensor, and temperature sensor regulate the irrigation valve below 45 kPa.",
                "model_technical_suggestions": [],
            },
            "section_4_draft_claims": {
                "independent_claims": [{"claim_number": 1, "claim_text": cl_txt, "referenced_components": list(inv_3a["components"])}],
                "dependent_claims": [],
            },
            "assumptions_requiring_user_verification": [],
            "missing_information_and_user_questions": [],
            "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_EN,
        }

    for ok_txt in (
        "A system where the soil moisture sensor, barometric sensor, and temperature sensor regulate the irrigation valve when soil moisture drops below 45 kPa.",
        "A system where the irrigation valve is regulated by the soil moisture sensor, barometric sensor, and temperature sensor when soil moisture drops below 45 kPa.",
    ):
        vr_ok = verify_patent_draft(_d3(ok_txt), None, _inv_blob(inv_3a), fact_registry=reg_3a)
        assert not any("SUBSTITUTION" in i.code or "REVERSED" in i.code for i in vr_ok.issues)

    # Adding undisclosed 4th actor (battery pack) MUST block!
    vr_4a = verify_patent_draft(
        _d3("A system where the soil moisture sensor, barometric sensor, and battery pack regulate the irrigation valve when soil moisture drops below 45 kPa."),
        None,
        _inv_blob(inv_3a),
        fact_registry=reg_3a,
    )
    assert any(i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION" for i in vr_4a.issues)

    # Condition mismatch on multi-actor claim MUST block!
    vr_cm = verify_patent_draft(
        _d3("A system where the soil moisture sensor and barometric sensor regulate the irrigation valve when soil moisture rises above 45 kPa."),
        None,
        _inv_blob(inv_3a),
        fact_registry=reg_3a,
    )
    assert vr_cm.export_as_clean_draft_allowed is False
    assert any(i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION" for i in vr_cm.issues)

    # Keep reg_tr check: valid TR SOV still passes
    vr_tr_ok = verify_patent_draft(
        _make_tr_draft("Toprak kazığı gövdesinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan 45 kPa altına düştüğünde çalışır."),
        None,
        _inv_blob(_LIVE_TR_INV),
        fact_registry=reg_tr,
    )
    assert not any(i.code in {"TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM", "TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"} for i in vr_tr_ok.issues)


def test_r11_t3_unresolved_tr_sov_blocked_and_not_hidden_by_claim1() -> None:
    t3_after = json.loads((R10_EX / "R10-T3-STAGE_D2_F1_TR_TR_after.json").read_text(encoding="utf-8"))
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    vr = verify_patent_draft(t3_after, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    _assert_unified_blocked(t3_after, vr, "tr")

    ur2 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-02")
    assert ur2["preserved_mechanical"] is False
    assert ur2["status"] == "UNRESOLVED_CLAIM_RELATION"
    assert ur2["matched_claim_number"] == 3
    errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM"]
    assert len(errs) == 1
    assert errs[0].severity == "ERROR"
    assert errs[0].field_path == "section_4.dependent_claims[claim=3]"
    c3_txt = t3_after["section_4_draft_claims"]["dependent_claims"][1]["claim_text"]
    sp = ur2["violation_text_span"]
    assert isinstance(sp, dict) and "akış kontrol merkezi besler" in c3_txt[sp["start"] : sp["end"]].lower()


def test_r11_production_run_modular_d2_repair_preserves_unaffected_claim2() -> None:
    assert PROMPT_VERSION_MODULAR_V11_R11 == "PATENT_DRAFT_MODULAR_PROMPT_V11_R11"
    assert len(compute_modular_v11_prompt_sha256()) == 64

    c2_orig_text = "Toprak kazığı gövdesi ile yan yana yerleştirilen barometrik sensör, toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenmesini sağlar."
    c2_orig_refs = ["toprak kazığı gövdesi", "barometrik sensör", "sulama vanası"]
    d2_calls: list[LLMRequest] = []

    def _handler(req: LLMRequest) -> dict[str, Any]:
        st = (req.metadata or {}).get("stage")
        if st == "C":
            return {
                "title": _LIVE_TR_INV["title"],
                "technical_field": "Açık arazi sulama kontrol sistemleri alanıdır.",
                "non_binding_cpc_hints": [],
                "technical_problem": _LIVE_TR_INV["technical_problem"],
                "overview": "Açık arazi sulama sistemi gömülü şebeke kablosu olmadan çalışır.",
                "user_disclosed_features": list(_LIVE_TR_INV["components"]),
                "components": [
                    {"name": c, "role": "Sistemde görev yapar.", "origin": "USER_DISCLOSED", "feature_id": f"UF-0{idx}"}
                    for idx, c in enumerate(_LIVE_TR_INV["components"], start=1)
                ],
                "working_mechanism": "Barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan 45 kPa altına düştüğünde çalışır.",
                "model_technical_suggestions": [],
                "assumptions_requiring_user_verification": [],
                "missing_information_and_user_questions": [],
            }
        if st == "D1":
            return {
                "independent_claim": {
                    "claim_number": 1,
                    "claim_text": "Toprak kazığı gövdesinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.",
                    "referenced_components": list(_LIVE_TR_INV["components"]),
                    "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05"],
                }
            }
        if st == "D2":
            return {
                "dependent_claims": [
                    {
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": c2_orig_text,
                        "referenced_components": list(c2_orig_refs),
                        "referenced_feature_ids": ["UF-03", "UF-02", "UF-05"],
                    },
                    {
                        "claim_number": 3,
                        "depends_on_claim": 1,
                        "claim_text": "Akış kontrol merkezi besler ve topkazığının yan yana yerleştirilmiş barometrik sensörü ile birlikte toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.",
                        "referenced_components": ["akış kontrol merkezi", "toprak kazığı gövdesi", "barometrik sensör", "sulama vanası"],
                        "referenced_feature_ids": ["UF-04", "UF-03", "UF-02", "UF-05"],
                    },
                ]
            }
        if st == "D2_REPAIR" or st == "STAGE_D2_REPAIR":
            d2_calls.append(req)
            # Even if a naughty LLM tries to return a mutated Claim 2, pipeline MUST ignore it!
            return {
                "dependent_claims": [
                    {
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": "BOZUK İSTEM 2 DEĞİŞTİRİLMEMELİDİR.",
                        "referenced_components": ["toprak nem sensörü", "akış kontrol merkezi"],
                        "referenced_feature_ids": ["UF-01", "UF-04"],
                    },
                    {
                        "claim_number": 3,
                        "depends_on_claim": 1,
                        "claim_text": "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler ve toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.",
                        "referenced_components": ["toprak kazığı gövdesi", "barometrik sensör", "toprak nem sensörü", "akış kontrol merkezi", "sulama vanası"],
                        "referenced_feature_ids": ["UF-03", "UF-02", "UF-01", "UF-04"],
                    },
                ]
            }
        raise AssertionError(f"Unexpected stage: {st}")

    mock_llm = _ScriptedMockLLM(_handler)
    res = ModularPatentDraftingPipeline(None, llm_provider=mock_llm).run_modular(
        _LIVE_TR_INV,
        mode="LLM_ONLY",
        output_language="tr",
        split_stage_d=True,
        enable_single_repair=True,
    )
    assert len(d2_calls) == 1
    meta_d2 = d2_calls[0].metadata or {}
    assert meta_d2.get("repaired_claim_numbers") == [3]
    assert meta_d2.get("preserved_unaffected_claim_numbers") == [2]

    deps_final = res.draft_data["section_4_draft_claims"]["dependent_claims"]
    assert deps_final[0]["claim_number"] == 2
    assert deps_final[0]["claim_text"] == c2_orig_text
    assert deps_final[0]["referenced_components"] == c2_orig_refs  # Byte-identical!
    assert "topkazığının" not in deps_final[1]["claim_text"]
    r02m = extract_r02_metadata(res)
    assert r02m["repair_audit"]["target_stage"] == "STAGE_D2_REPAIR"
    assert r02m["repair_audit"]["repaired_claim_numbers"] == [3]
    assert r02m["repair_audit"]["preserved_unaffected_claim_numbers"] == [2]
    assert r02m["repair_audit"]["accepted"] is True
    assert res.verification_report.export_as_clean_draft_allowed is True


def test_r11_t4_passive_ile_beslenir_garbled_stage_b_and_bounded_fallback() -> None:
    t4_full = json.loads((R10_EX / "R10-T4-LIVE_TR_TR_E2E_PIPELINE.json").read_text(encoding="utf-8"))
    ev_t4 = _ev_from_dict(t4_full["evidence_bundle"])
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    dd_t4 = copy.deepcopy(t4_full["draft_data"])

    vr0 = verify_patent_draft(dd_t4, ev_t4, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    _assert_unified_blocked(dd_t4, vr0, "tr")

    # (a) Claim 2 'barometrik sensör ile beslenir' MUST block with RECIPIENT_SUBSTITUTION on claim=2, UF-01!
    rec_errs = [i for i in vr0.issues if i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"]
    assert len(rec_errs) == 1
    assert rec_errs[0].severity == "ERROR"
    assert rec_errs[0].field_path == "section_4.dependent_claims[claim=2]"
    ur2 = next(d for d in vr0.technical_relation_details if d["ur_id"] == "UR-02")
    assert ur2["substituted_recipient_uf_id"] == "UF-01"
    c2_txt = dd_t4["section_4_draft_claims"]["dependent_claims"][0]["claim_text"]
    sp = ur2["violation_text_span"]
    assert isinstance(sp, dict) and "barometrik sensör ile beslenir" in c2_txt[sp["start"] : sp["end"]].lower()

    # (b) Stage B 'bal vavüme birim ve bir hesaplamaca cihazı' MUST block with TURKISH_TERMINOLOGY_CORRUPTION!
    morph_errs = [i for i in vr0.issues if i.code == "TURKISH_TERMINOLOGY_CORRUPTION"]
    assert any("prior_art_references[0].summary" in i.field_path for i in morph_errs)
    morph_blob = " ".join(i.message.lower() for i in morph_errs)
    assert "vavüme" in morph_blob and "hesaplamaca" in morph_blob and "bal vavüme" in morph_blob

    # (c) Polisher MUST NOT guess garbled 'vavüme'/'hesaplamaca', only unambiguous 'sensorünün' -> 'sensörünün'
    pol_t4, _ = apply_bounded_terminology_polish(dd_t4, reg_tr)
    sum_p = pol_t4["section_2_background_and_problem"]["prior_art_references"][0]["summary"]
    assert "vavüme" in sum_p and "hesaplamaca" in sum_p
    d_uml = copy.deepcopy(dd_t4)
    d_uml["section_2_background_and_problem"]["prior_art_references"][0]["summary"] = "İncelenen [EV-01] pasajı dokunma sensorünün çalışmasını açıklar."
    pol_u, _ = apply_bounded_terminology_polish(d_uml, reg_tr)
    assert "sensörünün" in pol_u["section_2_background_and_problem"]["prior_art_references"][0]["summary"]

    # (d) Verified quote glossary extraction strictly matches literal quote terms
    q_txt = dd_t4["section_2_background_and_problem"]["prior_art_references"][0]["quote"]
    hints = extract_verified_quote_glossary_hints(q_txt)
    assert hints == {
        "flow control center": "akış kontrol merkezi",
        "ball valve assembly": "küresel vana düzeneği",
        "barometric sensor": "barometrik sensör",
        "computing device": "hesaplama cihazı",
    }

    # (e) Clean Stage B repair using glossary hints clears Stage B error while keeping metadata/quote/offsets/C-D byte-identical
    sb_errs = [i for i in morph_errs if "prior_art_references[0]" in i.field_path]
    mock_clean = _ScriptedMockLLM(lambda req: {
        "repaired_summaries": [{
            "ref_index": 0,
            "disclosed_feature": "Bir akış kontrol merkezi, barometrik sensör, en az bir küresel vana düzeneği ve hesaplama cihazı içerebilir.",
            "relevance_to_invention": "Bu özellik, sulama sistemlerinde barometrik sensörlü akış kontrol merkezi yapısıyla ilgilidir.",
        }]
    })
    cand_ok, info_ok, _ = ModularPatentDraftingPipeline(None, llm_provider=mock_clean).repair_stage_b_summaries(
        dd_t4, ev_t4, reg_tr, sb_errs, output_language="tr"
    )
    assert cand_ok is not None and info_ok["invariants_ok"] is True and info_ok["fallback_used"] is False
    assert "verified_glossary_hints" in mock_clean.requests[0].user_prompt
    r_b = dd_t4["section_2_background_and_problem"]["prior_art_references"][0]
    r_a = cand_ok["section_2_background_and_problem"]["prior_art_references"][0]
    for k in ("evidence_id", "publication_number", "claim_number", "chunk_id", "section_type", "quote", "quote_start_char", "quote_end_char", "quote_span_id"):
        assert r_b.get(k) == r_a.get(k)
    assert cand_ok["section_4_draft_claims"] == dd_t4["section_4_draft_claims"]
    vr_sb_ok = verify_patent_draft(cand_ok, ev_t4, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    assert not any("prior_art_references[0].summary" in i.field_path for i in vr_sb_ok.issues if i.severity == "ERROR")
    # Claim 2 error MUST still block the full draft!
    _assert_unified_blocked(cand_ok, vr_sb_ok, "tr")

    # (f) Bounded fallback when repair LLM returns garbled output -> replaces garbled summary with strictly
    #     limited quote-only statement AND forces warning output (clean=False)!
    mock_bad = _ScriptedMockLLM(lambda req: {
        "repaired_summaries": [{
            "ref_index": 0,
            "disclosed_feature": "Bu pasaj bal vavüme birim ve bir hesaplamaca cihazı içerir.",
            "relevance_to_invention": "Bu özellik sulama sistemiyle ilgilidir.",
        }]
    })
    cand_fb, info_fb, _ = ModularPatentDraftingPipeline(None, llm_provider=mock_bad).repair_stage_b_summaries(
        dd_t4, ev_t4, reg_tr, sb_errs, output_language="tr"
    )
    assert cand_fb is not None and info_fb["invariants_ok"] is True and info_fb["fallback_used"] is True
    fb_sum = cand_fb["section_2_background_and_problem"]["prior_art_references"][0]["summary"]
    assert "bal vavüme" not in fb_sum and "hesaplamaca" not in fb_sum
    assert "küresel vana düzeneği" in fb_sum and "hesaplama cihazı" in fb_sum
    assert "sınırlı özet — insan incelemesi gereklidir" in fb_sum
    vr_fb = verify_patent_draft(cand_fb, ev_t4, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    _assert_unified_blocked(cand_fb, vr_fb, "tr")
    assert any(i.code == "STAGE_B_SUMMARY_UNCERTAIN_REQUIRES_HUMAN_REVIEW" and i.severity == "ERROR" for i in vr_fb.issues)

    # (g) Unfamiliar technical quote with zero glossary matches -> honest uncertain fallback
    unk_sum, unk_meta = build_bounded_stage_b_fallback_summary(
        {"evidence_id": "EV-01", "section_type": "DESCRIPTION", "quote": "A piezoelectric microcantilever exhibits nonlinear hysteresis under vacuum."},
        None,
        output_language="tr",
    )
    assert unk_meta["verified_glossary_terms"] == {}
    assert "piezoelectric" in unk_meta["uncovered_quote_tokens"]
    assert "teknik anlam belirsiz" in unk_sum and "sınırlı özet — insan incelemesi gereklidir" in unk_sum


def test_r11_tr_relative_participle_positive_and_attempt1_t3_claim2_blocked() -> None:
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    # Positive: barometrik sensör ve toprak nem sensörü ... beslediği akış kontrol merkezini düzenler
    d_ok = _make_tr_draft(
        "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü, toprak neminin 45 kPa altına düşmesine göre beslediği akış kontrol merkezini düzenler ve gömülü şebeke kablosu olmadan atmosfer basıncını ölçer."
    )
    vr_ok = verify_patent_draft(d_ok, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    assert not any(
        i.code in {"TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION", "TECHNICAL_RELATION_REVERSED"}
        for i in vr_ok.issues
    )

    # Negative (Attempt 1 R11-T3 Claim 2): 'beslediği barometrik sensör' -> UF-01 -> UF-02 RECIPIENT_SUBSTITUTION!
    c2_bad = "Toprak nem sensörü, toprak neminin 45 kPa altına düşmesine göre beslediği barometrik sensör ile yan yana yerleştirilmiştir."
    d_bad = _make_tr_draft(
        "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan 45 kPa altına düştüğünde çalışır.",
        dep_claims=[{
            "claim_number": 2,
            "depends_on_claim": 1,
            "claim_text": c2_bad,
            "referenced_components": ["toprak nem sensörü", "barometrik sensör"],
        }],
    )
    vr_bad = verify_patent_draft(d_bad, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    _assert_unified_blocked(d_bad, vr_bad, "tr")
    errs = [i for i in vr_bad.issues if i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"]
    assert len(errs) == 1
    assert errs[0].severity == "ERROR"
    assert errs[0].field_path == "section_4.dependent_claims[claim=2]"
    ur2 = next(d for d in vr_bad.technical_relation_details if d["ur_id"] == "UR-02")
    assert ur2["substituted_recipient_uf_id"] == "UF-02"
    sp = ur2["violation_text_span"]
    assert isinstance(sp, dict) and "beslediği barometrik sensör" in c2_bad[sp["start"] : sp["end"]].lower()


def test_r11_attempt2_t3_claim2_oldugundan_split_and_topyekuldugu_blocked() -> None:
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    c2_bad = (
        "Barometrik sensör ile toprak nem sensörü yan yana yerleştirilmiş olduğundan, "
        "barometrik sensör topyeküldüğü gibi toprak nem sensörünü de besler."
    )
    d_bad = _make_tr_draft(
        "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan 45 kPa altına düştüğünde çalışır.",
        dep_claims=[{
            "claim_number": 2,
            "depends_on_claim": 1,
            "claim_text": c2_bad,
            "referenced_components": ["barometrik sensör", "toprak nem sensörü"],
        }],
    )
    vr_bad = verify_patent_draft(d_bad, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    _assert_unified_blocked(d_bad, vr_bad, "tr")

    rec_errs = [i for i in vr_bad.issues if i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"]
    assert len(rec_errs) == 1
    assert rec_errs[0].severity == "ERROR"
    assert rec_errs[0].field_path == "section_4.dependent_claims[claim=2]"
    ur2 = next(d for d in vr_bad.technical_relation_details if d["ur_id"] == "UR-02")
    assert ur2["substituted_recipient_uf_id"] == "UF-01"

    morph_errs = [i for i in vr_bad.issues if i.code == "TURKISH_TERMINOLOGY_CORRUPTION"]
    assert any("topyeküldüğü" in i.message.lower() for i in morph_errs)
