"""Zero-LLM Deterministic Acceptance & Regression Tests for PAT-0800-D01-R10.

Covers:
1. R09 live f4_en_to_en Variant A (wrong actor: soil stake body regulates valve) -> blocked on claim=3, UF-03, exact span.
2. R09 live f4_en_to_en Variant B (wrong recipient: barometric sensor feeds soil moisture sensor) -> blocked on claim=3, UF-01, exact span.
3. Saved R08 R07F-S01-EN Claim 3 passive actor substitution -> blocked on claim=3, UF-03, exact span.
4. Saved R09 live f3_en_to_tr Claim 1 ambiguous signal recipient ('beslenerek') -> NOT mechanical, escalated on claim=1 with exact span.
5. Positive counter-examples: valid EN/TR passive voice, valid multi-actor, valid separate conditions (and swapped condition blocked).
6. Stage B repair routing fixtures: saved R09 S04-TR (CJK) & S06-TR ('komploid') route to STAGE_B_REPAIR,
   keep quote/span/offsets/numbers/units/limitations/Stage C/D byte-identical, pass unified gate (and reject bad repair!).
7. Stage D2 repair routing fixture: saved R09 f1_tr_to_tr Claim 3 ('topkazığının') routes to STAGE_D2_REPAIR,
   keeps Stage B/C/Claim 1 byte-identical, passes unified gate (and stays blocked if repair fails!).
8. Turkish morphology regression: 'senzörlerde', 'probusunu', 'vanağının', 'nemiye' all block;
   bounded polisher fixes ONLY 'senzörlerde' -> 'sensörlerde' and NEVER guesses ambiguous forms.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

from src.drafting.contamination_detector import audit_rendered_markdown
from src.drafting.draft_polisher import apply_bounded_terminology_polish
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline
from src.drafting.r07_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R07
from src.drafting.relation_verifier import verify_structured_relations
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_EN,
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
    render_draft_markdown,
)
from src.drafting.verifier import (
    evaluate_clean_export_gate,
    finalize_verification_with_rendered_markdown,
    verify_patent_draft,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
R08_EX = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R08" / "examples"
R09_STAGE = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R09"
R09_EX = R09_STAGE / "examples"
R09_DL = R09_STAGE / "downloads"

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


class _FixedJSONMockLLM(BaseLLMProvider):
    provider_id = "MOCK_R10"
    model_id = "mock-r10:7b"
    is_mock = True

    def model_version(self) -> str:
        return "v1"

    def __init__(self, reply_obj: dict[str, Any]):
        self.reply_obj = reply_obj
        self.requests: list[LLMRequest] = []

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(available=True, provider_id=self.provider_id, model_id=self.model_id, model_version="v1", status="READY", detail="mock", is_mock=True)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            ok=True,
            raw_text=json.dumps(self.reply_obj, ensure_ascii=False),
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


def test_r09_live_f4_variant_a_wrong_actor_blocked_on_claim3_with_exact_span() -> None:
    f4 = json.loads((R09_DL / "f4_en_to_en_patent_draft_preliminary.json").read_text(encoding="utf-8"))
    ev4 = _ev_from_dict(f4["evidence_bundle"])
    reg = build_user_disclosure_registry(_LIVE_EN_INV)
    vA = copy.deepcopy(f4["draft_data"])
    c3_txt = "The system of claim 1, whereupon when the soil moisture tension drops to a level below 45 kPa, the soil stake body regulates and triggers the irrigation valve accordingly."
    vA["section_4_draft_claims"]["dependent_claims"][-1]["claim_text"] = c3_txt

    vr = verify_patent_draft(vA, ev4, _inv_blob(_LIVE_EN_INV), fact_registry=reg)
    _assert_unified_blocked(vA, vr, "en")
    errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION"]
    assert len(errs) >= 1
    assert all(i.severity == "ERROR" for i in errs)
    assert all(i.field_path == "section_4.dependent_claims[claim=3]" for i in errs)
    # Check exact character span references the offending clause inside Claim 3
    det = next(d for d in vr.technical_relation_details if d.get("issue_code") == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION")
    assert det["substituted_actor_uf_id"] == "UF-03"
    assert det["matched_claim_number"] == 3
    sp = det["violation_text_span"]
    assert isinstance(sp, dict) and 0 <= sp["start"] < sp["end"] <= len(c3_txt)
    assert "soil stake body regulates" in c3_txt[sp["start"] : sp["end"]].lower()


def test_r09_live_f4_variant_b_wrong_recipient_blocked_on_claim3_with_exact_span() -> None:
    f4 = json.loads((R09_DL / "f4_en_to_en_patent_draft_preliminary.json").read_text(encoding="utf-8"))
    ev4 = _ev_from_dict(f4["evidence_bundle"])
    reg = build_user_disclosure_registry(_LIVE_EN_INV)
    vB = copy.deepcopy(f4["draft_data"])
    c3_txt = "The system of claim 1, wherein the barometric sensor feeds measurement signals to the soil moisture sensor when soil moisture drops below 45 kPa."
    vB["section_4_draft_claims"]["dependent_claims"][-1]["claim_text"] = c3_txt

    vr = verify_patent_draft(vB, ev4, _inv_blob(_LIVE_EN_INV), fact_registry=reg)
    _assert_unified_blocked(vB, vr, "en")
    errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"]
    assert len(errs) == 1
    assert errs[0].severity == "ERROR"
    assert errs[0].field_path == "section_4.dependent_claims[claim=3]"
    det = next(d for d in vr.technical_relation_details if d.get("issue_code") == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION")
    assert det["substituted_recipient_uf_id"] == "UF-01"
    assert det["matched_claim_number"] == 3
    sp = det["violation_text_span"]
    assert isinstance(sp, dict) and 0 <= sp["start"] < sp["end"] <= len(c3_txt)
    assert "barometric sensor feeds" in c3_txt[sp["start"] : sp["end"]].lower()


def test_saved_r08_s01_en_claim3_actor_substitution_blocks_claim3() -> None:
    sc = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S01-EN")
    s01 = json.loads((R08_EX / "r08_r07f14_R07F-S01-EN__B_BM25_RAG_7B.json").read_text(encoding="utf-8"))
    reg = build_user_disclosure_registry(sc)
    vr = verify_patent_draft(s01["draft_data"], None, _inv_blob(sc), fact_registry=reg)
    assert vr.export_as_clean_draft_allowed is False
    errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION"]
    assert len(errs) == 1
    assert errs[0].severity == "ERROR"
    assert errs[0].field_path == "section_4.dependent_claims[claim=3]"
    det = next(d for d in vr.technical_relation_details if d.get("issue_code") == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION")
    assert det["substituted_actor_uf_id"] == "UF-03"
    c3_txt = s01["draft_data"]["section_4_draft_claims"]["dependent_claims"][1]["claim_text"]
    sp = det["violation_text_span"]
    assert "shutoff valve is regulated by the mixing manifold" in c3_txt[sp["start"] : sp["end"]].lower()


def test_saved_r09_live_f3_en_tr_claim1_ambiguous_recipient_escalated() -> None:
    from src.drafting.fact_registry import attach_en_tr_feature_translations
    from src.drafting.tr_query_translator import translate_structured_invention_en_to_tr

    f3 = json.loads((R09_DL / "f3_en_to_tr_patent_draft_preliminary.json").read_text(encoding="utf-8"))
    reg = build_user_disclosure_registry(_LIVE_EN_INV)
    st_tr = translate_structured_invention_en_to_tr(_LIVE_EN_INV, llm_provider=None)
    tr_map = dict(st_tr.components_tr)
    tr_map.update(st_tr.constraints_tr)
    attach_en_tr_feature_translations(reg, tr_map)
    summ = verify_structured_relations(reg.relations, f3["draft_data"], component_features=reg.component_features())
    ur2 = next(d for d in summ.details if d.ur_id == "UR-02")
    assert ur2.preserved_mechanical is False
    assert ur2.ambiguous_signal_recipient is True
    assert ur2.status == "NEEDS_HUMAN_SEMANTIC_REVIEW"
    assert ur2.matched_claim_number == 1
    c1_txt = f3["draft_data"]["section_4_draft_claims"]["independent_claims"][0]["claim_text"]
    sp = ur2.violation_text_span
    assert isinstance(sp, dict) and "beslenerek" in c1_txt[sp["start"] : sp["end"]].lower()


def test_positive_counterexamples_passive_multi_actor_and_separate_conditions() -> None:
    # 1. Valid EN passive voice (flow control center regulates irrigation valve)
    reg_en = build_user_disclosure_registry(_LIVE_EN_INV)
    d_en_pass = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "en",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": _LIVE_EN_INV["title"], "technical_field": "Irrigation systems.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": _LIVE_EN_INV["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Overview sentence.",
            "user_disclosed_features": list(_LIVE_EN_INV["components"]),
            "components": [{"name": c, "role": "Operates in system.", "origin": "USER_DISCLOSED"} for c in _LIVE_EN_INV["components"]],
            "working_mechanism": "Barometric sensor and soil moisture sensor mounted side-by-side along soil stake body feed flow control center regulating irrigation valve below 45 kPa without buried mains cables.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "A system comprising a soil moisture sensor and a barometric sensor mounted side-by-side along a soil stake body, feeding a flow control center wherein the irrigation valve is regulated by the flow control center when soil moisture is below 45 kPa without buried mains cables.", "referenced_components": list(_LIVE_EN_INV["components"])}],
            "dependent_claims": [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_EN,
    }
    vr_ep = verify_patent_draft(d_en_pass, None, _inv_blob(_LIVE_EN_INV), fact_registry=reg_en)
    assert not any(i.code in {"TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION", "TECHNICAL_RELATION_REVERSED"} for i in vr_ep.issues)

    # 2. Valid TR passive voice ('tarafından düzenlenir')
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    d_tr_pass = copy.deepcopy(d_en_pass)
    d_tr_pass["output_language"] = "tr"
    d_tr_pass["section_1_title_and_field"] = {"title": _LIVE_TR_INV["title"], "technical_field": "Sulama sistemleri.", "non_binding_cpc_hints": []}
    d_tr_pass["section_2_background_and_problem"]["technical_problem"] = _LIVE_TR_INV["technical_problem"]
    d_tr_pass["section_3_detailed_description"]["user_disclosed_features"] = list(_LIVE_TR_INV["components"])
    d_tr_pass["section_3_detailed_description"]["components"] = [{"name": c, "role": "Sistemde görev yapar.", "origin": "USER_DISCLOSED"} for c in _LIVE_TR_INV["components"]]
    d_tr_pass["section_3_detailed_description"]["working_mechanism"] = "Toprak kazığı gövdesi üzerinde barometrik sensör ve toprak nem sensörü yan yana yerleştirilir; toprak nemi 45 kPa altına düştüğünde sulama vanası akış kontrol merkezi tarafından düzenlenir."
    d_tr_pass["section_4_draft_claims"]["independent_claims"] = [{"claim_number": 1, "claim_text": "Toprak kazığı gövdesi üzerinde barometrik sensör ve toprak nem sensörü yan yana yerleştirilen, gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanası akış kontrol merkezi tarafından düzenlenir.", "referenced_components": list(_LIVE_TR_INV["components"])}]
    d_tr_pass["legal_disclaimer"] = DRAFT_LEGAL_DISCLAIMER_TR
    vr_tp = verify_patent_draft(d_tr_pass, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    assert not any(i.code in {"TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION", "TECHNICAL_RELATION_REVERSED"} for i in vr_tp.issues)

    # 3. Valid multi-actor (EC probe and soil moisture sensor regulate shutoff valve)
    sc_s01 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S01-EN")
    reg_s01 = build_user_disclosure_registry(sc_s01)
    d_multi = copy.deepcopy(json.loads((R08_EX / "r08_r07f14_R07F-S01-EN__B_BM25_RAG_7B.json").read_text(encoding="utf-8"))["draft_data"])
    d_multi["section_4_draft_claims"]["dependent_claims"][1]["claim_text"] = (
        "The dual-zone greenhouse fertigation mixing manifold according to claim 1, wherein the shutoff valve is regulated by the inline EC probe and soil moisture sensor."
    )
    vr_m = verify_patent_draft(d_multi, None, _inv_blob(sc_s01), fact_registry=reg_s01)
    assert not any(i.code in {"TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION", "TECHNICAL_RELATION_REVERSED"} for i in vr_m.issues)

    # 4. Valid separate conditions (swapping actor across distinct conditions flagged!)
    inv_cond = {
        "title": "Dual Condition Controller",
        "technical_problem": "Two independent thresholds must actuate distinct valves.",
        "proposed_solution": "When pressure drops below 30 kPa, a primary controller regulates an irrigation valve. When rainfall rises above 25 mm, a rain sensor regulates a shutoff valve.",
        "components": ["primary controller", "irrigation valve", "rain sensor", "shutoff valve"],
        "working_steps": "1. Open irrigation valve below 30 kPa. 2. Close shutoff valve above 25 mm.",
    }
    reg_cond = build_user_disclosure_registry(inv_cond)
    d_ok = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "en",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": inv_cond["title"], "technical_field": "Control systems.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": inv_cond["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Dual controller overview.",
            "user_disclosed_features": list(inv_cond["components"]),
            "components": [{"name": c, "role": "Operates in system.", "origin": "USER_DISCLOSED"} for c in inv_cond["components"]],
            "working_mechanism": "Two thresholds actuate separate valves.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "When pressure drops below 30 kPa, a primary controller regulates an irrigation valve.", "referenced_components": ["primary controller", "irrigation valve"]}],
            "dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": "When rainfall rises above 25 mm, a rain sensor regulates a shutoff valve.", "referenced_components": ["rain sensor", "shutoff valve"]}],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_EN,
    }
    vr_cond_ok = verify_patent_draft(d_ok, None, _inv_blob(inv_cond), fact_registry=reg_cond)
    assert not any("SUBSTITUTION" in i.code for i in vr_cond_ok.issues)

    # Swap actor under rainfall condition: rain sensor regulates irrigation valve -> MUST BLOCK!
    d_cond_bad = copy.deepcopy(d_ok)
    d_cond_bad["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = "When rainfall rises above 25 mm, a rain sensor regulates an irrigation valve."
    vr_cond_bad = verify_patent_draft(d_cond_bad, None, _inv_blob(inv_cond), fact_registry=reg_cond)
    assert vr_cond_bad.export_as_clean_draft_allowed is False
    assert any(i.code in {"TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"} and "claim=2" in i.field_path for i in vr_cond_bad.issues)


def test_stage_b_repair_routing_and_invariants_on_s04_and_s06_fixtures() -> None:
    for sid, mock_reply in (
        ("R07F-S04-TR", {
            "repaired_summaries": [{
                "ref_index": 0,
                "disclosed_feature": "Bu pasaj baskı hattı üzerinde yüzey kusurlarını algılamak için hat tarama kamerası kullanan optik inceleme yöntemini açıklamaktadır.",
                "relevance_to_invention": "Bu teknoloji, kullanıcının yüksek hızlı üretim hattında mikro çatlak tespiti yapan görüntüleme problemiyle doğrudan ilişkilidir.",
            }]
        }),
        ("R07F-S06-TR", {
            "repaired_summaries": [{
                "ref_index": 0,
                "disclosed_feature": "Bu pasaj robotik kavrama çenelerinde kaymayı izlemeye yönelik uyumlu dokunsal sensör yapısını açıklamaktadır.",
                "relevance_to_invention": "Bu teknoloji, kullanıcının hassas metal muhafazaları ezmeden kavrama kontrolü yapma problemiyle teknik olarak ilişkilidir.",
            }]
        }),
    ):
        sc = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == sid)
        ex = json.loads((R09_EX / f"r09_r07f14_{sid}__B_BM25_RAG_7B.json").read_text(encoding="utf-8"))
        ev = _ev_from_dict(ex["evidence_bundle"])
        reg = build_user_disclosure_registry(sc)
        dd_orig = copy.deepcopy(ex["draft_data"])
        vr_orig = verify_patent_draft(dd_orig, ev, _inv_blob(sc), fact_registry=reg)
        errs = [i for i in vr_orig.issues if i.severity == "ERROR"]
        assert ModularPatentDraftingPipeline.select_repair_target_stage(errs, mode_norm="RAG", has_evidence_bundle=True) == "STAGE_B_REPAIR"

        mock_llm = _FixedJSONMockLLM(mock_reply)
        pipe = ModularPatentDraftingPipeline(None, llm_provider=mock_llm)
        cand, info, trace = pipe.repair_stage_b_summaries(dd_orig, ev, reg, errs, output_language="tr")
        assert cand is not None and info["invariants_ok"] is True
        assert trace is not None and trace["stage_id"] == "STAGE_B_REPAIR"
        # Byte-identical non-summary invariants + untouched Stage C/D!
        r_before = dd_orig["section_2_background_and_problem"]["prior_art_references"][0]
        r_after = cand["section_2_background_and_problem"]["prior_art_references"][0]
        for k in ("evidence_id", "publication_number", "claim_number", "quote", "chunk_id", "section_type", "quote_start_char", "quote_end_char", "quote_span_id"):
            assert r_before.get(k) == r_after.get(k)
        assert dd_orig["section_2_background_and_problem"]["prior_art_limitations"] == cand["section_2_background_and_problem"]["prior_art_limitations"]
        for sec_k in ("section_1_title_and_field", "section_3_detailed_description", "section_4_draft_claims"):
            assert dd_orig[sec_k] == cand[sec_k]
        vr_after = verify_patent_draft(cand, ev, _inv_blob(sc), fact_registry=reg)
        assert vr_after.export_as_clean_draft_allowed is True
        assert vr_after.rendered_markdown_audit_passed is True

        # Failure counter-example: persistent bad summary keeps draft blocked!
        bad_mock = _FixedJSONMockLLM({"repaired_summaries": [{"ref_index": 0, "disclosed_feature": "Hâlâ komploid sensör yapısı 打印过程 içerir.", "relevance_to_invention": "İlişkili teknik özet cümlesidir."}]})
        cand_bad, _, _ = ModularPatentDraftingPipeline(None, llm_provider=bad_mock).repair_stage_b_summaries(dd_orig, ev, reg, errs, output_language="tr")
        assert cand_bad is not None
        vr_bad = verify_patent_draft(cand_bad, ev, _inv_blob(sc), fact_registry=reg)
        _assert_unified_blocked(cand_bad, vr_bad, "tr")


def test_stage_d2_repair_routing_for_live_f1_tr_tr_topkazigi() -> None:
    f1_md = (R09_DL / "f1_tr_to_tr_unverified_research_output_with_warnings.md").read_text(encoding="utf-8")
    f1w = json.loads((R09_DL / "f1_tr_to_tr_verification_warning_report.json").read_text(encoding="utf-8"))
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    # Build minimal faithful draft mirroring R09 f1 Claim 3 'topkazığının'
    dd = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": _LIVE_TR_INV["title"], "technical_field": "Sulama sistemleri.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": _LIVE_TR_INV["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Barometrik sensör ve toprak nem sensörü gömülü şebeke kablosu olmadan çalışır.",
            "user_disclosed_features": list(_LIVE_TR_INV["components"]),
            "components": [{"name": c, "role": "Sistemde görev yapar.", "origin": "USER_DISCLOSED"} for c in _LIVE_TR_INV["components"]],
            "working_mechanism": "Toprak kazığı gövdesi üzerinde barometrik sensör ve toprak nem sensörü yan yana yerleştirilir; toprak nemi 45 kPa altına düştüğünde sulama vanası akış kontrol merkezi tarafından tetiklenir.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Toprak kazığı gövdesi üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü, gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi üzerinden sulama vanasını tetikler.", "referenced_components": list(_LIVE_TR_INV["components"])}],
            "dependent_claims": [
                {"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerinde yan yana konumlandırılır.", "referenced_components": ["barometrik sensör", "toprak nem sensörü", "toprak kazığı gövdesi"]},
                {"claim_number": 3, "depends_on_claim": 1, "claim_text": "İstem 1'e göre topkazığının üzerinde yerleştirilen barometrik sensör ile toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.", "referenced_components": ["toprak kazığı gövdesi", "barometrik sensör", "sulama vanası"]},
            ],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    assert "topkazığının" in f1_md and f1w["verification_report"]["issues"][0]["field_path"] == "section_4.dependent_claims[claim=3]"
    vr0 = verify_patent_draft(dd, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
    errs = [i for i in vr0.issues if i.severity == "ERROR"]
    assert ModularPatentDraftingPipeline.select_repair_target_stage(errs, mode_norm="LLM_ONLY", has_evidence_bundle=False) == "STAGE_D2_REPAIR"

    mock_d2 = _FixedJSONMockLLM({
        "dependent_claims": [
            {"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerinde yan yana konumlandırılır.", "referenced_components": ["barometrik sensör", "toprak nem sensörü", "toprak kazığı gövdesi"], "referenced_feature_ids": ["UF-01", "UF-02", "UF-03"]},
            {"claim_number": 3, "depends_on_claim": 1, "claim_text": "İstem 1'e göre toprak kazığı gövdesinin üzerinde yerleştirilen barometrik sensör ile toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.", "referenced_components": ["toprak kazığı gövdesi", "barometrik sensör", "sulama vanası"], "referenced_feature_ids": ["UF-03", "UF-02", "UF-05"]},
        ]
    })
    cand, info, trace = ModularPatentDraftingPipeline(None, llm_provider=mock_d2).repair_dependent_claims(dd, reg, errs, output_language="tr")
    assert cand is not None and info["invariants_ok"] is True
    assert trace is not None and trace["stage_id"] == "STAGE_D2_REPAIR"
    assert cand["section_4_draft_claims"]["independent_claims"] == dd["section_4_draft_claims"]["independent_claims"]
    assert cand["section_3_detailed_description"] == dd["section_3_detailed_description"]
    vr1 = verify_patent_draft(cand, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
    assert vr1.export_as_clean_draft_allowed is True
    assert vr1.rendered_markdown_audit_passed is True


def test_r09_en_tr_morphology_regression_and_conservative_polish() -> None:
    bad_words = ("senzörlerde", "probusunu", "vanağının", "nemiye")
    dd = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": "Toprak Nem Kontrol Merkezi", "technical_field": "Sulama sistemleri.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": "Açık arazi sulama problemi.", "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Bu senzörlerde probusunu ölçüm için kullanır ve vanağının nemiye göre kontrolünü sağlar.",
            "user_disclosed_features": ["toprak nem sensörü"],
            "components": [{"name": "toprak nem sensörü", "role": "Nem ölçer.", "origin": "USER_DISCLOSED"}],
            "working_mechanism": "Sistem toprak nem sensörü ile çalışır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Toprak nem sensörü içeren sulama sistemi.", "referenced_components": ["toprak nem sensörü"]}],
            "dependent_claims": [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    vr0 = verify_patent_draft(dd, None, "toprak nem sensörü sulama")
    _assert_unified_blocked(dd, vr0, "tr")
    msg_blob = " ".join(i.message.lower() for i in vr0.issues if i.code == "TURKISH_TERMINOLOGY_CORRUPTION")
    for w in bad_words:
        assert w in msg_blob

    # Bounded polisher fixes ONLY unambiguous 'senzörlerde' -> 'sensörlerde', NEVER guesses others!
    pol_dd, pol_rep = apply_bounded_terminology_polish(dd, None)
    ov = pol_dd["section_3_detailed_description"]["overview"]
    assert pol_rep.applied is True
    assert "sensörlerde" in ov and "senzörlerde" not in ov
    for ambig_w in ("probusunu", "vanağının", "nemiye"):
        assert ambig_w in ov
    vr1 = verify_patent_draft(pol_dd, None, "toprak nem sensörü sulama")
    _assert_unified_blocked(pol_dd, vr1, "tr")


def test_r10_tr_sov_locative_exclusion_and_stage_b_no_echo_payload() -> None:
    import re

    # (a) _LIVE_TR_INV excludes locative substrate UF-03 ("Toprak kazığı üzerinde") from UR-02 FEEDS_SIGNAL
    #     and binds coordinated sources UF-02/UF-01 -> UF-04.
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    ur2 = next(r for r in reg_tr.relations if r.relation_type == "SIGNAL_DATA_FLOW" and r.relation_subtype == "FEEDS_SIGNAL")
    assert "UF-03" not in ur2.source_uf_ids
    assert set(ur2.source_uf_ids) == {"UF-02", "UF-01"}
    assert ur2.target_uf_ids == ["UF-04"]

    # (b) Stage B repair payload for R07F-S04-TR (CJK) and R07F-S06-TR ('komploid') omits verbatim
    #     `failing_summary`, scrubs CJK / corrupted-token literals from `errors_to_fix`, and offsets seed.
    cjk_re = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
    for sid in ("R07F-S04-TR", "R07F-S06-TR"):
        sc = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == sid)
        ex = json.loads((R09_EX / f"r09_r07f14_{sid}__B_BM25_RAG_7B.json").read_text(encoding="utf-8"))
        ev = _ev_from_dict(ex["evidence_bundle"])
        reg = build_user_disclosure_registry(sc)
        dd_orig = copy.deepcopy(ex["draft_data"])
        vr_orig = verify_patent_draft(dd_orig, ev, _inv_blob(sc), fact_registry=reg)
        errs = [i for i in vr_orig.issues if i.severity == "ERROR"]
        mock_llm = _FixedJSONMockLLM({
            "repaired_summaries": [{
                "ref_index": 0,
                "disclosed_feature": "Bu pasaj ilgili teknik sistem bileşenini açıklamaktadır.",
                "relevance_to_invention": "Bu teknoloji kullanıcının teknik problemiyle ilişkilidir.",
            }]
        })
        pipe = ModularPatentDraftingPipeline(None, llm_provider=mock_llm)
        pipe.repair_stage_b_summaries(dd_orig, ev, reg, errs, output_language="tr", seed=42)
        assert len(mock_llm.requests) == 1
        req = mock_llm.requests[0]
        assert req.seed == 59  # 42 + 17 deterministic offset
        assert "failing_summary" not in req.user_prompt
        payload_json = json.loads(req.user_prompt.split("\n\n")[0])
        assert not cjk_re.search(req.user_prompt)
        for it in payload_json["items_to_repair"]:
            assert "failing_summary" not in it
            assert not any("komploid" in em.lower() for em in it["errors_to_fix"])

    # (c) Unambiguous 'sensoru' / 'sensorun' / 'sensorunun' polish cleanly in Turkish.
    d_sens = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": "Toprak Nem Sistemi", "technical_field": "Sulama ve kontrol sistemleri alanıdır.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": "Problem.", "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Bu sensoru ile sensorun ve sensorunun verisi işlenir.",
            "user_disclosed_features": ["toprak nem sensörü"],
            "components": [{"name": "toprak nem sensörü", "role": "Nem ölçer.", "origin": "USER_DISCLOSED"}],
            "working_mechanism": "Sistem toprak nem sensörü ile çalışır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Toprak nem sensörü içeren sistem.", "referenced_components": ["toprak nem sensörü"]}],
            "dependent_claims": [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    pol_s, _ = apply_bounded_terminology_polish(d_sens, None)
    ov_s = pol_s["section_3_detailed_description"]["overview"]
    assert "sensörü" in ov_s and "sensörün" in ov_s and "sensörünün" in ov_s
    assert "sensoru" not in ov_s and "sensorun" not in ov_s and "sensorunun" not in ov_s

    # (d) TR SOV verifier skips locative substrate ("karıştırma manifoldunda, ... besin dozajını düzenler")
    #     and does NOT steal a noun phrase after `ve ...` into the preceding TR SOV verb!
    sc_s01_tr = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S01-TR")
    reg_s01_tr = build_user_disclosure_registry(sc_s01_tr)
    d_loc_ok = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": sc_s01_tr["title"], "technical_field": "Sulama ve kontrol sistemleri alanıdır.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": sc_s01_tr["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Sistem açık arazi sulama kontrolü sağlar.",
            "user_disclosed_features": list(sc_s01_tr["components"]),
            "components": [{"name": c, "role": "Görev yapar.", "origin": "USER_DISCLOSED"} for c in sc_s01_tr["components"]],
            "working_mechanism": "Hat içi iletkenlik probu ve toprak nem sensörü kesme vanasını düzenler.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{
                "claim_number": 1,
                "claim_text": "Toprak nem sensörü ile hat içi iletkenlik probu yan yana yerleştirilmiş karıştırma manifoldunda, toprak nemi 30 kPa altına düştüğünde besin dozajını düzenler ve yağış birikimi 25 mm üzerinde olduğunda kesme vanasını kapatarak sulama işlemi kontrol edilir.",
                "referenced_components": list(sc_s01_tr["components"]),
            }],
            "dependent_claims": [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    vr_loc = verify_patent_draft(d_loc_ok, None, _inv_blob(sc_s01_tr), fact_registry=reg_s01_tr)
    assert not any(i.code in {"TECHNICAL_RELATION_ACTOR_SUBSTITUTION", "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION", "TECHNICAL_RELATION_REVERSED"} for i in vr_loc.issues)

    # (e) Genuine TR SOV wrong actor, wrong recipient, and reversal STILL block with exact ERROR codes!
    def _tr_claim_draft(c_text: str) -> dict[str, Any]:
        return {
            "schema_version": DRAFT_SCHEMA_VERSION,
            "output_language": "tr",
            "generation_mode": "LLM_ONLY",
            "section_1_title_and_field": {"title": _LIVE_TR_INV["title"], "technical_field": "Sulama ve kontrol sistemleri alanıdır.", "non_binding_cpc_hints": []},
            "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": _LIVE_TR_INV["technical_problem"], "prior_art_limitations": []},
            "section_3_detailed_description": {
                "overview": "Sistem açık arazi sulama kontrolü sağlar.",
                "user_disclosed_features": list(_LIVE_TR_INV["components"]),
                "components": [{"name": c, "role": "Görev yapar.", "origin": "USER_DISCLOSED"} for c in _LIVE_TR_INV["components"]],
                "working_mechanism": "Barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler.",
                "model_technical_suggestions": [],
            },
            "section_4_draft_claims": {
                "independent_claims": [{"claim_number": 1, "claim_text": c_text, "referenced_components": list(_LIVE_TR_INV["components"])}],
                "dependent_claims": [],
            },
            "assumptions_requiring_user_verification": [],
            "missing_information_and_user_questions": [],
            "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
        }

    # Wrong actor on S01-TR (karıştırma manifoldu kesme vanasını düzenler)
    d_tr_wa = copy.deepcopy(d_loc_ok)
    d_tr_wa["section_4_draft_claims"]["independent_claims"][0]["claim_text"] = "Karıştırma manifoldu kesme vanasını düzenler."
    vr_wa = verify_patent_draft(d_tr_wa, None, _inv_blob(sc_s01_tr), fact_registry=reg_s01_tr)
    assert any(i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION" and i.severity == "ERROR" for i in vr_wa.issues)

    # Wrong recipient on _LIVE_TR_INV (Barometrik sensör toprak nem sensörünü besler)
    vr_wr = verify_patent_draft(_tr_claim_draft("Barometrik sensör toprak nem sensörünü besler."), None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    assert any(i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION" and i.severity == "ERROR" for i in vr_wr.issues)

    # Reversal on _LIVE_TR_INV (Akış kontrol merkezi barometrik sensörü besler)
    vr_rv = verify_patent_draft(_tr_claim_draft("Akış kontrol merkezi barometrik sensörü besler."), None, _inv_blob(_LIVE_TR_INV), fact_registry=reg_tr)
    assert any(i.code == "TECHNICAL_RELATION_REVERSED" and i.severity == "ERROR" for i in vr_rv.issues)
