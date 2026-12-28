"""Zero-LLM Unit & Regression Tests for PAT-0800-D01-R06.

Verifies:
1. Streamlit UI language-selection sync (`rag_ui_lang_radio` <-> `rag_output_lang_select`),
   manual cross-language override persistence, and detected-language mismatch warning.
2. Strict `TR_EN_LANGUAGE_MIXING` detection on `section_3.components[*].role`, `section_1.*`,
   and `section_3.model_technical_suggestions` (blocking R05 live TR English infinitive glosses
   and `R05F-S06-TR` snake_case / single-word English role tags even when `translated_user_query_en`
   is populated), while allowing clean Turkish roles with valid acronyms (`kPa`, `BLE`, `LED`, `TDR`).
3. Symmetric Turkish-in-English component-role blocking and CJK-in-role blocking.
4. Stage C single bounded repair for non-claim `TR_EN_LANGUAGE_MIXING` and `section_1.*` CJK
   (fail-closed when repair fails).
5. `R05F-S01-EN` clause-splitting binding (`above 12 mm` -> `UF-05` rainfall sensor cup;
   `below 40 kPa` -> `UF-01` soil moisture probe; dual-entity ambiguous sentence stays unlinked).
"""

from __future__ import annotations

import copy
import json
from typing import Any

from streamlit.testing.v1 import AppTest

from src.drafting.citation_hydrator import build_span_index_for_bundle
from src.drafting.constraint_verifier import extract_structured_constraints
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline, extract_r02_metadata
from src.drafting.r05_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R05
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
)
from src.drafting.verifier import verify_patent_draft


def _make_ev_bundle(
    text: str = "A flow control center includes a barometric sensor and a soil moisture probe connected to a valve. It adjusts irrigation timing.",
    pub: str = "US20170208755A1",
    title: str = "FLOW CONTROL CENTER",
) -> EvidenceBundle:
    item = EvidenceItem(
        evidence_id="EV-01",
        publication_number=pub,
        official_title=title,
        patent_family="FAM_R06_01",
        section_type="DESCRIPTION",
        chunk_id=f"{pub}_DESC_01",
        claim_number=None,
        original_text=text,
        verified_source_url=f"https://patents.google.com/patent/{pub}/en",
        source_coverage="CLAIMS_AND_DESCRIPTION_VERIFIED",
        source_hash="c" * 64,
        retrieval_score=10.0,
        evidence_eligibility_status="RAG_ELIGIBLE_VERIFIED_FULLTEXT",
    )
    bud = ContextBudgetReport(
        model_context_limit_tokens=4096,
        system_instruction_reserve_tokens=600,
        user_invention_tokens_estimated=150,
        output_reserve_tokens=1400,
        evidence_budget_tokens=1500,
        evidence_tokens_used_estimated=60,
        total_prompt_tokens_estimated=810,
        token_count_method="ESTIMATED_CHAR_DIV_4_MAX_WORD_1_3",
        is_exact_tokenizer=False,
        silent_truncation_applied=False,
        included_evidence_count=1,
    )
    return EvidenceBundle(
        schema_version="RAG_EVIDENCE_SCHEMA_V1",
        query_original="test",
        query_retrieval="test",
        corpus_version="GENERAL_V3",
        ranking_method="BM25",
        ml_rerank_status="ML_NOT_TRAINED",
        candidate_pool_k=30,
        max_patents=5,
        max_patents_per_family=1,
        total_positive_bm25_matches=1,
        eligible_patents_count_in_corpus=560,
        excluded_ineligible_patents_before_selection=0,
        excluded_ineligible_sample_pubs=[],
        selected_patents=[],
        evidence_items=[item],
        duplicate_passages_removed=0,
        family_clusters_represented=["FAM_R06_01"],
        budget_report=bud,
        abstention_triggered=False,
        abstention_reason=None,
        scope_warnings=[],
        injection_risk_flags=[],
        retrieval_latency_ms=1.0,
        evidence_build_latency_ms=1.0,
    )


def _base_tr_irrigation_invention() -> dict[str, Any]:
    return {
        "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
        "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
        "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü, sulama vanasını yöneten akış kontrol merkezini besler.",
        "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
        "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
    }


def _clean_tr_draft(roles: list[str] | None = None) -> dict[str, Any]:
    role_list = roles or [
        "Toprak nem gerilimini ölçer.",
        "Atmosfer basıncını ölçer.",
        "Sensörleri ve vanayı barındırır.",
        "Akış kontrolünü yönetir.",
        "Sulama suyu akışını düzenler.",
    ]
    names = ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"]
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "RAG",
        "section_1_title_and_field": {
            "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
            "technical_field": "Tarımsal sulama ve toprak nem ölçüm sistemleri ile ilgilidir.",
            "non_binding_cpc_hints": ["A01G 25/16"],
        },
        "section_2_background_and_problem": {
            "prior_art_references": [],
            "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
            "prior_art_limitations": [],
        },
        "section_3_detailed_description": {
            "overview": "Buluş, gömülü şebeke kablosu olmadan çalışan barometrik telafili bir sulama kontrol sistemidir.",
            "user_disclosed_features": names,
            "components": [
                {"name": n, "role": r, "origin": "USER_DISCLOSED"}
                for n, r in zip(names, role_list)
            ],
            "working_mechanism": (
                "Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. "
                "Toprak nemi 45 kPa altına düştüğünde telafi uygulanarak sulama vanası tetiklenir."
            ),
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [
                {
                    "claim_number": 1,
                    "claim_text": (
                        "Gömülü şebeke kablosu olmadan çalışan bir sulama sistemi olup; toprak kazığı gövdesi üzerinde "
                        "yer alan toprak nem sensörü, barometrik sensör, akış kontrol merkezi ve sulama vanasını içerir "
                        "ve toprak nemi 45 kPa altına düştüğünde telafi uygulayarak sulama vanasını tetikler."
                    ),
                    "referenced_components": names,
                }
            ],
            "dependent_claims": [
                {
                    "claim_number": 2,
                    "depends_on_claim": 1,
                    "claim_text": (
                        "İstem 1'e göre sistem olup, barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi "
                        "üzerinde yan yana konumlandırılarak akış kontrol merkezini besler."
                    ),
                    "referenced_components": ["barometrik sensör", "toprak nem sensörü", "toprak kazığı gövdesi", "akış kontrol merkezi"],
                }
            ],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }


def _attach_valid_stage_b_ref(draft: dict[str, Any], ev_bundle: EvidenceBundle) -> dict[str, Any]:
    ev = ev_bundle.evidence_items[0]
    spans = build_span_index_for_bundle(ev_bundle)["EV-01"]
    sp = spans[0]
    d = copy.deepcopy(draft)
    d["section_2_background_and_problem"]["prior_art_references"] = [{
        "evidence_id": "EV-01",
        "publication_number": ev.publication_number,
        "section_type": ev.section_type,
        "chunk_id": ev.chunk_id,
        "claim_number": ev.claim_number,
        "quote": sp["text"],
        "quote_start_char": sp["start_char"],
        "quote_end_char": sp["end_char"],
        "quote_span_id": f"EV-01#{sp['span_id']}",
        "summary": "İncelenen pasaj bir akış kontrol merkezini açıklamaktadır.",
        "verified_source_url": ev.verified_source_url,
    }]
    return d


# ---------------------------------------------------------------------------
# 1. Streamlit UI language radio <-> output language selectbox sync
# ---------------------------------------------------------------------------

def test_ui_radio_syncs_output_language_and_preserves_manual_override() -> None:
    def _app() -> None:
        from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
        from src.ui.rag_draft_view import render_rag_draft_section

        class _OfflineMockProvider(BaseLLMProvider):
            provider_id = "MOCK"
            model_id = "mock-offline"
            model_version = "v0"
            is_mock = True

            def check_health(self) -> ProviderHealth:
                return ProviderHealth(
                    available=False,
                    status="MOCK_OFFLINE",
                    provider_id="MOCK",
                    model_id="mock-offline",
                    model_version="v0",
                    is_mock=True,
                    detail="offline test stub",
                )

            def generate(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(
                    ok=False, raw_text="", error_code="OFFLINE", error_message="unused",
                    usage=ProviderUsage(is_exact=False), latency_ms=0.0,
                )

        inv = {
            "title": "Barometric Compensated Soil Stake Moisture Control Center",
            "technical_problem": "Open-field irrigation sensors misread soil moisture during sudden atmospheric pressure shifts.",
            "proposed_solution": "A barometric sensor and soil moisture probe mounted on a soil stake feed a flow control center.",
            "components": ["soil moisture sensor", "barometric sensor"],
            "working_steps": "1. Measure pressure and moisture. 2. Control irrigation valve.",
        }
        render_rag_draft_section(inv, bm25_engine=None, llm_provider=_OfflineMockProvider())  # type: ignore[arg-type]

    at = AppTest.from_function(_app, default_timeout=15).run()
    assert not at.exception
    # Initial UI=tr -> output=tr, and English invention triggers mismatch warning!
    assert at.session_state["rag_ui_lang_radio"] == "tr"
    assert at.session_state["rag_output_lang_select"] == "tr"
    assert any("EN" in w.value and "TR" in w.value for w in at.warning)

    # Toggle UI radio tr -> en: output selectbox MUST sync to 'en'!
    at.radio(key="rag_ui_lang_radio").set_value("en").run()
    assert not at.exception
    assert at.session_state["rag_output_lang_select"] == "en"
    assert not any("differs from selected draft output language" in w.value for w in at.warning)

    # Manual cross-language override while UI remains 'en': MUST persist!
    at.selectbox(key="rag_output_lang_select").set_value("tr").run()
    assert not at.exception
    assert at.session_state["rag_ui_lang_radio"] == "en"
    assert at.session_state["rag_output_lang_select"] == "tr"
    assert any("differs from selected draft output language" in w.value for w in at.warning)

    # Toggle UI radio en -> tr then tr -> en: sync triggers again on radio change!
    at.radio(key="rag_ui_lang_radio").set_value("tr").run()
    assert at.session_state["rag_output_lang_select"] == "tr"
    at.radio(key="rag_ui_lang_radio").set_value("en").run()
    assert at.session_state["rag_output_lang_select"] == "en"


# ---------------------------------------------------------------------------
# 2. Turkish components[*].role English gloss & snake_case blocking
# ---------------------------------------------------------------------------

def test_r05_live_tr_english_component_roles_now_blocked_even_with_en_translation() -> None:
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    ev_bundle = _make_ev_bundle()
    draft = _attach_valid_stage_b_ref(
        _clean_tr_draft(roles=[
            "to measure soil moisture tension",
            "to measure atmospheric pressure changes",
            "to house the sensors and valve",
            "to control irrigation flow based on sensor readings",
            "to regulate water flow for irrigation",
        ]),
        ev_bundle,
    )
    # Pass translated English query (previously polluted user_toks!)
    ver = verify_patent_draft(
        draft,
        ev_bundle,
        " ".join([inv["title"], inv["technical_problem"], inv["proposed_solution"], ", ".join(inv["components"]), inv["working_steps"]]),
        fact_registry=reg,
        enable_contamination_checks=True,
        translated_user_query_en="soil moisture sensor barometric sensor atmospheric pressure flow control irrigation valve tension readings",
    )
    assert ver.language_mixing_flags_count == 5
    assert ver.overall_status == "REQUIRES_HUMAN_REVIEW"
    assert ver.export_as_clean_draft_allowed is False
    mix_issues = [i for i in ver.issues if i.code == "TR_EN_LANGUAGE_MIXING"]
    assert len(mix_issues) == 5
    assert all(i.severity == "ERROR" for i in mix_issues)


def test_r05f_s06_tr_snake_case_and_single_english_roles_blocked() -> None:
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    ev_bundle = _make_ev_bundle()
    draft = _attach_valid_stage_b_ref(
        _clean_tr_draft(roles=[
            "sensory_input",
            "actuator_control",
            "feedback_processor",
            "servo_actuator",
            "gripper",
        ]),
        ev_bundle,
    )
    ver = verify_patent_draft(draft, ev_bundle, inv["proposed_solution"], fact_registry=reg, enable_contamination_checks=True)
    assert ver.language_mixing_flags_count == 5
    assert ver.export_as_clean_draft_allowed is False
    assert ver.overall_status == "REQUIRES_HUMAN_REVIEW"


def test_clean_turkish_roles_with_valid_acronyms_pass() -> None:
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    ev_bundle = _make_ev_bundle()
    draft = _attach_valid_stage_b_ref(
        _clean_tr_draft(roles=[
            "45 kPa düzeyindeki toprak nemini TDR yöntemiyle ölçer.",
            "Atmosfer basıncını BLE modülü üzerinden iletir.",
            "LED göstergeli koruyucu gövde olarak görev yapar.",
            "Sensör verilerini işleyip akış kontrolünü yönetir.",
            "Sulama suyu akışını güvenli biçimde düzenler.",
        ]),
        ev_bundle,
    )
    ver = verify_patent_draft(
        draft,
        ev_bundle,
        " ".join([inv["title"], inv["technical_problem"], inv["proposed_solution"], ", ".join(inv["components"]), inv["working_steps"]]),
        fact_registry=reg,
        enable_contamination_checks=True,
        translated_user_query_en="soil moisture barometric pressure flow control irrigation valve",
    )
    assert ver.language_mixing_flags_count == 0
    assert ver.overall_status == "VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW"
    assert ver.export_as_clean_draft_allowed is True


def test_turkish_role_in_english_draft_and_cjk_in_role_are_blocked() -> None:
    inv = {
        "title": "Barometric Compensated Soil Stake Moisture Control Center",
        "technical_problem": "Open-field irrigation sensors misread soil moisture without buried cables.",
        "proposed_solution": "A barometric sensor and soil moisture sensor mounted on a stake feed a flow control center regulating a valve.",
        "components": ["soil moisture sensor", "barometric sensor", "soil stake body", "flow control center", "irrigation valve"],
        "working_steps": "1. Measure pressure and moisture without buried cables. 2. Trigger valve below 45 kPa soil moisture.",
    }
    reg = build_user_disclosure_registry(inv)
    ev_bundle = _make_ev_bundle()
    en_draft = _attach_valid_stage_b_ref(_clean_tr_draft(roles=[
        "Toprak nemini ölçer ve kontrol eder.",
        "Measures atmospheric pressure.",
        "Houses the sensors and valve.",
        "Controls irrigation flow.",
        "Regulates water flow.",
    ]), ev_bundle)
    en_draft["output_language"] = "en"
    en_draft["section_1_title_and_field"]["title"] = inv["title"]
    en_draft["section_1_title_and_field"]["technical_field"] = "Agricultural irrigation control systems."
    en_draft["section_2_background_and_problem"]["technical_problem"] = inv["technical_problem"]
    en_draft["section_3_detailed_description"]["overview"] = "A barometric compensated soil moisture control system without buried cables."
    en_draft["section_3_detailed_description"]["working_mechanism"] = "It measures soil moisture and triggers the irrigation valve when soil moisture drops below 45 kPa without buried cables."
    en_draft["section_3_detailed_description"]["user_disclosed_features"] = inv["components"]
    for c, nm in zip(en_draft["section_3_detailed_description"]["components"], inv["components"]):
        c["name"] = nm
    en_draft["section_4_draft_claims"]["independent_claims"][0]["claim_text"] = (
        "An irrigation system operating without buried cables comprising a soil stake body, soil moisture sensor, "
        "barometric sensor, flow control center, and irrigation valve triggering when soil moisture falls below 45 kPa."
    )
    en_draft["section_4_draft_claims"]["independent_claims"][0]["referenced_components"] = inv["components"]
    en_draft["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        "The system of claim 1 wherein the barometric sensor and soil moisture sensor sit on the soil stake body."
    )
    en_draft["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = ["barometric sensor", "soil moisture sensor", "soil stake body"]

    ver_en = verify_patent_draft(en_draft, ev_bundle, inv["proposed_solution"], fact_registry=reg, enable_contamination_checks=True)
    assert ver_en.language_mixing_flags_count >= 1
    assert ver_en.export_as_clean_draft_allowed is False

    # CJK inside component role
    tr_cjk = _attach_valid_stage_b_ref(_clean_tr_draft(roles=[
        "Toprak nem gerilimini ölçer 监控中.",
        "Atmosfer basıncını ölçer.",
        "Sensörleri barındırır.",
        "Akış kontrolünü yönetir.",
        "Sulama vanasını düzenler.",
    ]), ev_bundle)
    tr_inv = _base_tr_irrigation_invention()
    tr_reg = build_user_disclosure_registry(tr_inv)
    ver_cjk = verify_patent_draft(tr_cjk, ev_bundle, tr_inv["proposed_solution"], fact_registry=tr_reg, enable_contamination_checks=True)
    assert any(i.code == "NON_TARGET_SCRIPT_CONTAMINATION" and "components[0].role" in i.field_path for i in ver_cjk.issues)
    assert ver_cjk.export_as_clean_draft_allowed is False


# ---------------------------------------------------------------------------
# 3. Stage C single bounded repair for TR_EN_LANGUAGE_MIXING & section_1.* CJK
# ---------------------------------------------------------------------------

class _MockR06StageProvider(BaseLLMProvider):
    provider_id = "MOCK"
    model_id = "mock-r06"
    model_version = "v1"
    is_mock = True

    def __init__(self, initial_sc: dict[str, Any], repaired_sc: dict[str, Any], quote_span_id: str):
        self.initial_sc = initial_sc
        self.repaired_sc = repaired_sc
        self.quote_span_id = quote_span_id
        self.calls: list[str] = []

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(
            available=True, status="AVAILABLE", provider_id="MOCK",
            model_id="mock-r06", model_version="v1", is_mock=True, detail="ok",
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        stage = str(request.metadata.get("stage") or "")
        self.calls.append(stage)
        if stage == "B":
            payload = {
                "prior_art_analyses": [{
                    "statement_id": "PA-01",
                    "evidence_id": "EV-01",
                    "quote_span_id": self.quote_span_id,
                    "disclosed_feature": "İncelenen pasaj bir akış kontrol merkezini ve sensör bağlantısını açıklamaktadır.",
                    "relevance_to_invention": "Buluşun sulama kontrol alanıyla teknik olarak ilişkilidir.",
                    "support_status": "SUPPORTED_BY_PASSAGE",
                    "human_review_required": True,
                }]
            }
        elif stage == "C":
            payload = self.initial_sc
        elif stage == "C_REPAIR":
            payload = self.repaired_sc
        elif stage == "D1":
            names = ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"]
            payload = {
                "independent_claim": {
                    "claim_number": 1,
                    "claim_text": (
                        "Gömülü şebeke kablosu olmadan çalışan bir sulama sistemi olup; toprak kazığı gövdesi üzerinde "
                        "yer alan toprak nem sensörü, barometrik sensör, akış kontrol merkezi ve sulama vanasını içerir "
                        "ve toprak nemi 45 kPa altına düştüğünde telafi uygulayarak sulama vanasını tetikler."
                    ),
                    "referenced_components": names,
                    "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05", "UC-01", "UC-02"],
                }
            }
        elif stage == "D2":
            payload = {
                "dependent_claims": [{
                    "claim_number": 2,
                    "depends_on_claim": 1,
                    "claim_text": (
                        "İstem 1'e göre sistem olup, barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi "
                        "üzerinde yan yana konumlandırılır."
                    ),
                    "referenced_components": ["barometrik sensör", "toprak nem sensörü", "toprak kazığı gövdesi"],
                    "referenced_feature_ids": ["UF-01", "UF-02", "UF-03"],
                }]
            }
        else:
            payload = {}
        return LLMResponse(
            ok=True, raw_text=json.dumps(payload, ensure_ascii=False),
            provider_id="MOCK", model_id="mock-r06", model_version="v1", is_mock=True,
            usage=ProviderUsage(input_tokens=100, output_tokens=50, total_tokens=150, is_exact=True),
            latency_ms=10.0, done_reason="stop", structured_output_mode="JSON_SCHEMA",
        )


def _stage_c_payload(roles: list[str], tech_field: str = "Tarımsal sulama ve toprak nem ölçüm sistemleri ile ilgilidir.") -> dict[str, Any]:
    names = ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"]
    return {
        "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
        "technical_field": tech_field,
        "non_binding_cpc_hints": ["A01G 25/16"],
        "overview": "Buluş, gömülü şebeke kablosu olmadan çalışan barometrik telafili bir sulama kontrol sistemidir.",
        "components": [
            {"name": n, "role": r, "origin": "USER_DISCLOSED", "feature_id": f"UF-0{i+1}"}
            for i, (n, r) in enumerate(zip(names, roles))
        ],
        "working_mechanism": (
            "Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. "
            "Toprak nemi 45 kPa altına düştüğünde telafi uygulanarak sulama vanası tetiklenir."
        ),
        "model_technical_suggestions": [],
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
    }


def test_stage_c_repair_fixes_english_roles_and_routes_section1_cjk() -> None:
    inv = _base_tr_irrigation_invention()
    ev_bundle = _make_ev_bundle()
    q_sid = f"EV-01#{build_span_index_for_bundle(ev_bundle)['EV-01'][0]['span_id']}"
    clean_roles = [
        "Toprak nem gerilimini ölçer.",
        "Atmosfer basıncını ölçer.",
        "Sensörleri ve vanayı barındırır.",
        "Akış kontrolünü yönetir.",
        "Sulama suyu akışını düzenler.",
    ]
    bad_roles = [
        "to measure soil moisture tension",
        "to measure atmospheric pressure",
        "to house the sensors",
        "to control flow",
        "to regulate irrigation valve",
    ]
    # Case 1: repair succeeds
    prov_ok = _MockR06StageProvider(_stage_c_payload(bad_roles), _stage_c_payload(clean_roles), q_sid)
    pipe_ok = ModularPatentDraftingPipeline(bm25_engine=None, llm_provider=prov_ok)
    res_ok = pipe_ok.run_modular(
        inv, mode="RAG", output_language="tr", prebuilt_evidence_bundle=ev_bundle,
        split_stage_d=True, structured_stage_b_r05=True, enable_single_repair=True,
    )
    meta_ok = extract_r02_metadata(res_ok)
    assert meta_ok["repair_audit"]["attempted"] is True
    assert meta_ok["repair_audit"]["target_stage"] == "STAGE_C_REPAIR"
    assert "TR_EN_LANGUAGE_MIXING" in meta_ok["repair_audit"]["trigger_codes"]
    assert meta_ok["repair_audit"]["improved"] is True
    assert meta_ok["raw_initial_verification"]["export_as_clean_draft_allowed"] is False
    assert res_ok.verification_report is not None
    assert res_ok.verification_report.export_as_clean_draft_allowed is True
    assert res_ok.verification_report.language_mixing_flags_count == 0

    # Case 2: repair fails -> remains fail-closed!
    prov_fail = _MockR06StageProvider(_stage_c_payload(bad_roles), _stage_c_payload(bad_roles), q_sid)
    pipe_fail = ModularPatentDraftingPipeline(bm25_engine=None, llm_provider=prov_fail)
    res_fail = pipe_fail.run_modular(
        inv, mode="RAG", output_language="tr", prebuilt_evidence_bundle=ev_bundle,
        split_stage_d=True, structured_stage_b_r05=True, enable_single_repair=True,
    )
    meta_fail = extract_r02_metadata(res_fail)
    assert meta_fail["repair_audit"]["attempted"] is True
    assert meta_fail["repair_audit"]["target_stage"] == "STAGE_C_REPAIR"
    assert meta_fail["repair_audit"]["improved"] is False
    assert res_fail.draft_status == "DRAFT_WITH_ISSUES"
    assert res_fail.verification_report is not None
    assert res_fail.verification_report.export_as_clean_draft_allowed is False

    # Case 3: CJK in section_1.technical_field routes to STAGE_C_REPAIR (not D1!)
    prov_cjk = _MockR06StageProvider(
        _stage_c_payload(clean_roles, tech_field="Giyilebilir teknoloji ve sağlık监控中."),
        _stage_c_payload(clean_roles),
        q_sid,
    )
    pipe_cjk = ModularPatentDraftingPipeline(bm25_engine=None, llm_provider=prov_cjk)
    res_cjk = pipe_cjk.run_modular(
        inv, mode="RAG", output_language="tr", prebuilt_evidence_bundle=ev_bundle,
        split_stage_d=True, structured_stage_b_r05=True, enable_single_repair=True,
    )
    meta_cjk = extract_r02_metadata(res_cjk)
    assert meta_cjk["repair_audit"]["attempted"] is True
    assert meta_cjk["repair_audit"]["target_stage"] == "STAGE_C_REPAIR"
    assert "NON_TARGET_SCRIPT_CONTAMINATION" in meta_cjk["repair_audit"]["trigger_codes"]
    assert meta_cjk["repair_audit"]["improved"] is True
    assert res_cjk.verification_report is not None
    assert res_cjk.verification_report.export_as_clean_draft_allowed is True


# ---------------------------------------------------------------------------
# 4. R05F-S01-EN clause-splitting constraint binding fix
# ---------------------------------------------------------------------------

def test_r05f_s01_en_clause_split_binds_rainfall_12mm_to_uf05_and_keeps_ambiguous_unlinked() -> None:
    sc = next(s for s in FROZEN_EVAL_SCENARIOS_R05 if s["scenario_id"] == "R05F-S01-EN")
    reg = build_user_disclosure_registry(sc)
    by_unit = {
        (uc.structured_constraint or {}).get("unit"): uc.structured_constraint
        for uc in reg.constraint_features()
        if isinstance(uc.structured_constraint, dict) and (uc.structured_constraint or {}).get("unit")
    }
    assert "mm" in by_unit
    assert "kPa" in by_unit
    assert by_unit["mm"]["linked_uf_id"] == "UF-05"
    assert "rainfall" in by_unit["mm"]["component_or_entity"].lower()
    assert by_unit["kPa"]["linked_uf_id"] != "UF-05"

    # Dual-entity phrase without preceding threshold MUST still remain unlinked/ambiguous!
    from src.drafting.constraint_verifier import _immediate_subject_before
    dual_txt = "Pair soil moisture sensor and barometric pressure sensor below 45 kPa."
    assert _immediate_subject_before(dual_txt, dual_txt.index("below"), max_chars=65) == "Pair soil moisture sensor and barometric pressure sensor"
    ambig_inv = {
        "title": "Dual Sensor Test",
        "technical_problem": "Test.",
        "proposed_solution": dual_txt,
        "components": ["soil moisture sensor", "barometric pressure sensor"],
        "working_steps": "",
    }
    ambig_reg = build_user_disclosure_registry(ambig_inv)
    ambig_ucs = extract_structured_constraints(
        [("proposed_solution", ambig_inv["proposed_solution"])],
        ambig_reg.component_features(),
        source_language="en",
    )
    assert len(ambig_ucs) == 1
    assert ambig_ucs[0].linked_uf_id is None
