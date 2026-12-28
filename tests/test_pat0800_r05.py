"""Comprehensive Zero-LLM Unit & Regression Tests for PAT-0800-D01-R05 (GATE-1..GATE-6).

Verifies:
- Finding A: Soil moisture 45 kPa != atmospheric pressure 45 kPa; tight local subject binding;
  non-merging of distinct physical quantities sharing (op, val, unit); cross-claim contradictions.
- Finding B: Incomplete UF component coverage (< 1.0) blocks clean export; Turkish morphology
  works accurately without false negatives.
- Finding C: Truncated prose ('elde edilen bilgil') and non-target CJK script glitches ('power消耗。')
  block clean export even when done_reason='stop'.
- GATE-2: R05 structured Stage B schema & deterministic TR/EN passage-scoped hydration; abstention
  preserved; smuggled whole-patent absence still blocked.
- GATE-3: Generic English phrase ('contact with an object') does NOT false-positive; genuine earbud
  leakage STILL blocks; food-prep patent rejected on battery query; single bounded repair works and
  records raw_initial_verification + repair_audit without hiding failures.
- GATE-6: Human eval form validator allows N/A for uncited drafts ONLY, rejects AI/unconfirmed rows.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from src.drafting.citation_hydrator import (
    build_span_index_for_bundle,
    build_stage_b_schema,
    hydrate_prior_art_citations,
)
from src.drafting.contamination_detector import run_contamination_and_claim_audit
from src.drafting.evidence_relevance import (
    extract_query_technical_profile,
    score_evidence_candidate,
)
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.human_eval_forms import validate_human_eval_row
from src.drafting.llm_provider import BaseLLMProvider, ProviderHealth, LLMRequest, LLMResponse, ProviderUsage
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline, extract_r02_metadata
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
        patent_family="FAM_R05_01",
        section_type="DESCRIPTION",
        chunk_id=f"{pub}_DESC_01",
        claim_number=None,
        original_text=text,
        verified_source_url=f"https://patents.google.com/patent/{pub}/en",
        source_coverage="CLAIMS_AND_DESCRIPTION_VERIFIED",
        source_hash="b" * 64,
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
        family_clusters_represented=["FAM_R05_01"],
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
        "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Nem 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
    }


def _make_clean_tr_draft(ind_claim: str, dep2_claim: str, *, wm: str | None = None, comps: list[str] | None = None, mode: str = "LLM_ONLY") -> dict[str, Any]:
    c_names = comps or ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"]
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": mode,
        "section_1_title_and_field": {
            "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
            "technical_field": "Bu buluş, sulama sistemlerinde toprak nemi ve barometrik basınç telafisi ile ilgilidir.",
            "non_binding_cpc_hints": ["A01G25/16"],
        },
        "section_2_background_and_problem": {
            "prior_art_references": [],
            "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
            "prior_art_limitations": [],
        },
        "section_3_detailed_description": {
            "overview": "Sistem toprak nem sensörü ve barometrik sensör kullanarak doğru ölçüm yapar.",
            "user_disclosed_features": list(c_names),
            "components": [{"name": n, "role": f"{n} görevi yerine getirir.", "origin": "USER_DISCLOSED"} for n in c_names],
            "working_mechanism": wm or "Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulanır ve sulama vanası tetiklenir.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [
                {"claim_number": 1, "claim_text": ind_claim, "referenced_components": c_names[:3]}
            ],
            "dependent_claims": [
                {"claim_number": 2, "depends_on_claim": 1, "claim_text": dep2_claim, "referenced_components": c_names[:2]}
            ],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }


def _inv_txt(inv: dict[str, Any]) -> str:
    return f"{inv['title']} {inv['technical_problem']} {inv['proposed_solution']} {', '.join(inv['components'])} {inv['working_steps']}"


def test_finding_a_soil_moisture_vs_atmospheric_pressure_binding_and_rejection():
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    num_uc = [f for f in reg.constraint_features() if (f.structured_constraint or {}).get("numeric_value") == 45]
    assert len(num_uc) == 1
    sc = num_uc[0].structured_constraint
    assert sc is not None
    assert sc["physical_quantity"] == "soil_moisture_tension"
    assert "barometrik" not in sc["component_or_entity"].lower()
    assert sc["linked_uf_id"] == "UF-01"

    # Bad R04 live bug claim: "atmosfer basıncının 45 kPa altında" MUST FAIL with ENTITY_MISMATCH!
    bad_draft = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan atmosfer basıncının 45 kPa altında olmasında sulama vanası tetiklenmesini sağlayan toprak nem sensörü ve akış kontrol merkezi içerir.",
        dep2_claim="İstem 1'e göre sistemde toprak kazığı gövdesi ve barometrik sensör yer alır.",
        wm="Gömülü şebeke kablosu olmadan ölçüm yapılır ve veriler akış kontrol merkezine iletilir.",
    )
    vr_bad = verify_patent_draft(bad_draft, None, _inv_txt(inv), fact_registry=reg)
    assert vr_bad.export_as_clean_draft_allowed is False
    assert any(i.code == "UC_CONSTRAINT_ENTITY_MISMATCH" for i in vr_bad.issues)

    # Good claim: "toprak nemi 45 kPa altına düştüğünde" MUST BE PRESERVED!
    good_draft = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulayarak sulama vanası tetiklenmesini sağlayan akış kontrol merkezi içerir.",
        dep2_claim="İstem 1'e göre sistemde toprak kazığı gövdesi üzerinde barometrik sensör ve toprak nem sensörü yan yana konumlandırılır.",
    )
    vr_good = verify_patent_draft(good_draft, None, _inv_txt(inv), fact_registry=reg)
    assert vr_good.uc_constraints_preserved == vr_good.uc_constraints_total
    assert vr_good.export_as_clean_draft_allowed is True


def test_finding_a_distinct_entities_same_unit_value_not_merged():
    inv = {
        "title": "Çift Basınçlı Sulama Sistemi",
        "technical_problem": "Gömülü kablo olmadan toprak nemi 45 kPa altında okuma hatası oluşur.",
        "proposed_solution": "Atmosfer basıncı 45 kPa altında telafi devresi tetiklenir.",
        "components": ["toprak nem sensörü", "barometrik sensör", "sulama vanası"],
        "working_steps": "1. Toprak nemi 45 kPa altında izlenir. 2. Atmosfer basıncı 45 kPa altında telafi edilir.",
    }
    reg = build_user_disclosure_registry(inv)
    nums_45 = [f for f in reg.constraint_features() if (f.structured_constraint or {}).get("numeric_value") == 45]
    qs = {f.structured_constraint["physical_quantity"] for f in nums_45 if f.structured_constraint}
    assert "soil_moisture_tension" in qs
    assert "atmospheric_pressure" in qs
    assert len(nums_45) == 2


def test_cross_claim_numeric_and_negation_contradictions_blocked():
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    contra_num = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.",
        dep2_claim="İstem 1'e göre toprak nemi 45 kPa üzerinde olduğunda telafi devreye girer.",
    )
    vr_cn = verify_patent_draft(contra_num, None, "", fact_registry=reg)
    assert vr_cn.export_as_clean_draft_allowed is False
    assert any(i.code in {"UC_CONSTRAINT_CONTRADICTION_ACROSS_CLAIMS", "UC_CONSTRAINT_INVERTED"} for i in vr_cn.issues)

    inv_bat = {
        "title": "Bataryasız Kablosuz Sensör",
        "technical_problem": "Saha düğümleri batarya olmadan çalışmalıdır.",
        "proposed_solution": "Enerji hasadı modülü sensörü besler.",
        "components": ["enerji hasadı modülü", "sıcaklık sensörü"],
        "working_steps": "1. Düğüm batarya olmadan enerji toplar.",
    }
    reg_bat = build_user_disclosure_registry(inv_bat)
    contra_neg = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {
            "title": "Bataryasız Kablosuz Sensör",
            "technical_field": "Enerji hasadı ile çalışan kablosuz sensör düğümleri ile ilgilidir.",
            "non_binding_cpc_hints": [],
        },
        "section_2_background_and_problem": {
            "prior_art_references": [],
            "technical_problem": "Saha düğümleri batarya olmadan çalışmalıdır.",
            "prior_art_limitations": [],
        },
        "section_3_detailed_description": {
            "overview": "Enerji hasadı modülü ve sıcaklık sensörü batarya olmadan çalışır.",
            "user_disclosed_features": ["enerji hasadı modülü", "sıcaklık sensörü"],
            "components": [
                {"name": "enerji hasadı modülü", "role": "Enerji toplar.", "origin": "USER_DISCLOSED"},
                {"name": "sıcaklık sensörü", "role": "Sıcaklık ölçer.", "origin": "USER_DISCLOSED"},
            ],
            "working_mechanism": "Enerji hasadı modülü ile sıcaklık sensörü batarya olmadan çalışır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [
                {"claim_number": 1, "claim_text": "Batarya olmadan çalışan enerji hasadı modülü ve sıcaklık sensörü içeren sistem.", "referenced_components": ["enerji hasadı modülü", "sıcaklık sensörü"]}
            ],
            "dependent_claims": [
                {"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre sistem batarya ile beslenen yardımcı sürücü içerir.", "referenced_components": ["enerji hasadı modülü"]}
            ],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    vr_neg = verify_patent_draft(contra_neg, None, "", fact_registry=reg_bat)
    assert vr_neg.export_as_clean_draft_allowed is False
    assert any(i.code == "UC_CONSTRAINT_CONTRADICTION_ACROSS_CLAIMS" for i in vr_neg.issues)


def test_finding_b_incomplete_uf_coverage_blocks_clean_export():
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    draft_missing = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulayan toprak nem sensörü ve sulama vanası içerir.",
        dep2_claim="İstem 1'e göre toprak kazığı gövdesi ve barometrik sensör kullanılır.",
        wm="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulanır.",
        comps=["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "sulama vanası"],  # missing akış kontrol merkezi!
    )
    vr = verify_patent_draft(draft_missing, None, "", fact_registry=reg)
    assert vr.user_feature_coverage_rate < 1.0
    assert vr.export_as_clean_draft_allowed is False
    assert any(i.code == "USER_FEATURE_COVERAGE_INCOMPLETE" for i in vr.issues)


def test_finding_c_truncated_text_and_cjk_script_blocked():
    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    trunc = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulayan akış kontrol merkezi içerir.",
        dep2_claim="İstem 1'e göre sistem toprak kazığı gövdesi ve barometrik sensör içerir.",
        wm="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde bu iki sensörün birleşiminden elde edilen bilgil",
    )
    vr_tr = verify_patent_draft(trunc, None, "", fact_registry=reg)
    assert vr_tr.export_as_clean_draft_allowed is False
    assert any(i.code == "TRUNCATED_OR_INCOMPLETE_TEXT" for i in vr_tr.issues)

    cjk = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulayan akış kontrol merkezi içerir.",
        dep2_claim="İstem 1'e göre sistem toprak kazığı gövdesi ve barometrik sensör içerir.",
        wm="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde minimal power消耗。",
    )
    vr_cjk = verify_patent_draft(cjk, None, "", fact_registry=reg)
    assert vr_cjk.export_as_clean_draft_allowed is False
    assert any(i.code == "NON_TARGET_SCRIPT_CONTAMINATION" for i in vr_cjk.issues)


def test_gate2_r05_structured_stage_b_hydration_and_absence_guard():
    ev_b = _make_ev_bundle()
    sp_idx = build_span_index_for_bundle(ev_b)
    sp_map = {eid: [s["span_id"] for s in sps] for eid, sps in sp_idx.items()}
    sch = build_stage_b_schema(["EV-01"], valid_span_ids_by_ev=sp_map, structured_r05=True)
    assert sch["required"] == ["prior_art_analyses"]
    item_props = sch["properties"]["prior_art_analyses"]["items"]["properties"]
    assert "disclosed_feature" in item_props
    assert "relevance_to_invention" in item_props
    assert "human_review_required" in item_props

    # Valid structured positive passage analysis -> deterministic passage-scoped TR output, 0 absence overclaims!
    raw_ok = {
        "prior_art_analyses": [
            {
                "statement_id": "PA-01",
                "evidence_id": "EV-01",
                "quote_span_id": f"EV-01#{sp_map['EV-01'][0]}",
                "disclosed_feature": "Akış kontrol merkezi bir barometrik sensör ve toprak nem probu içerir.",
                "relevance_to_invention": "Aynı teknik alanda barometrik telafi ve sulama kontrolü problemine temas eder.",
                "support_status": "SUPPORTED_BY_PASSAGE",
                "human_review_required": True,
            }
        ]
    }
    hyd = hydrate_prior_art_citations(raw_ok, ev_b, output_language="tr")
    assert hyd.valid_id_count == 1
    assert hyd.quotes_verified_exact_count == 1
    assert "İncelenen [EV-01] pasajı" in hyd.hydrated_prior_art_references[0]["summary"]
    assert "sonucu çıkarılamaz" in hyd.hydrated_prior_art_limitations[0]["statement"]

    inv = _base_tr_irrigation_invention()
    reg = build_user_disclosure_registry(inv)
    draft = _make_clean_tr_draft(
        ind_claim="Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulayan akış kontrol merkezi içerir.",
        dep2_claim="İstem 1'e göre sistem toprak kazığı gövdesi üzerinde yan yana konumlandırılan barometrik sensör ve toprak nem sensörü içerir.",
        mode="RAG",
    )
    draft["section_2_background_and_problem"]["prior_art_references"] = hyd.hydrated_prior_art_references
    draft["section_2_background_and_problem"]["prior_art_limitations"] = hyd.hydrated_prior_art_limitations
    vr = verify_patent_draft(draft, ev_b, _inv_txt(inv), fact_registry=reg)
    assert vr.whole_patent_absence_flags_count == 0
    assert vr.export_as_clean_draft_allowed is True

    # Abstention MUST stay abstained (zero fabricated reference or limitation!)
    raw_abs = {
        "prior_art_analyses": [
            {
                "statement_id": "PA-01",
                "evidence_id": "EV-01",
                "quote_span_id": None,
                "disclosed_feature": "Bu pasaj tamamen farklı bir teknik mekanizmayı açıklamaktadır.",
                "relevance_to_invention": "Kullanıcının sulama buluşuyla doğrudan teknik ilişkisi yoktur.",
                "support_status": "ABSTAIN_INSUFFICIENT",
                "human_review_required": True,
            }
        ]
    }
    hyd_abs = hydrate_prior_art_citations(raw_abs, ev_b, output_language="tr")
    assert hyd_abs.abstained_count == 1
    assert len(hyd_abs.hydrated_prior_art_references) == 0
    assert len(hyd_abs.hydrated_prior_art_limitations) == 0

    # Smuggled whole-patent absence inside disclosed_feature MUST STILL be blocked by verifier!
    raw_bad = copy.deepcopy(raw_ok)
    raw_bad["prior_art_analyses"][0]["disclosed_feature"] = "Verilen patentlerde toprak nem ölçümü yoktur."
    hyd_bad = hydrate_prior_art_citations(raw_bad, ev_b, output_language="tr")
    draft_bad = copy.deepcopy(draft)
    draft_bad["section_2_background_and_problem"]["prior_art_references"] = hyd_bad.hydrated_prior_art_references
    draft_bad["section_2_background_and_problem"]["prior_art_limitations"] = hyd_bad.hydrated_prior_art_limitations
    vr_bad = verify_patent_draft(draft_bad, ev_b, "", fact_registry=reg)
    assert vr_bad.whole_patent_absence_flags_count >= 1
    assert vr_bad.export_as_clean_draft_allowed is False


def test_gate3_generic_phrase_not_false_positive_and_food_prep_rejected():
    # "contact with an object" in a robotic gripper claim must NOT trigger false phrase contamination
    ev_rob = _make_ev_bundle(
        text="A robot arm gripper detects contact with an object using a compliant touch sensor.",
        pub="US20170203440A1",
        title="COMPLIANT TOUCH SENSOR FOR ROBOT GRIPPER",
    )
    inv_rob = {
        "title": "Articulated Robotic Gripper Wrist",
        "technical_problem": "Robotic gripper arms crush fragile enclosures without external load cells.",
        "proposed_solution": "A capacitive force pad and joint torque limiter react within 25 ms.",
        "components": ["robotic gripper wrist", "capacitive force pad", "joint torque limiter"],
        "working_steps": "1. Limit force to at most 12 N within 25 ms.",
    }
    draft_rob = {
        "output_language": "en",
        "section_3_detailed_description": {
            "overview": "A robotic gripper wrist uses a capacitive force pad and joint torque limiter.",
            "components": [{"name": c} for c in inv_rob["components"]],
            "working_mechanism": "The joint torque limiter caps force within 25 ms without external load cells.",
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "A robotic gripper wrist comprising a capacitive force pad and joint torque limiter reacting within 25 ms without external load cells."}],
            "dependent_claims": [{"claim_number": 2, "claim_text": "The system of claim 1 wherein the joint torque limiter activates upon contact with an object."}],
        },
    }
    cres = run_contamination_and_claim_audit(draft_rob, ev_rob, " ".join(inv_rob["components"]), fact_registry=build_user_disclosure_registry(inv_rob))
    assert cres.prior_art_leakage_flags_count == 0

    # Food preparation patent MUST be rejected on battery pack query!
    prof_bat = extract_query_technical_profile(
        "lithium battery pack isolation monitor pre-charge resistor relay thermal cutoff switch",
        invention_dict={"title": "Lithium Battery Pack Isolation Monitor", "components": ["battery pack", "pre-charge resistor relay"]},
        use_prf_cpc=False,
    )
    sc_food = score_evidence_candidate(
        prof_bat,
        publication_number="US20160220064A1",
        official_title="FOOD PREPARATION CONTROL SYSTEM",
        passage_text="A food preparation control system monitors temperature and power relay timing during cooking.",
        section_type="DESCRIPTION",
        chunk_id="US20160220064A1_D1",
        patent_cpcs=["A47J"],
        bm25_score=9.0,
        min_relevance_threshold=0.22,
    )
    assert sc_food.accepted is False
    assert any("FOREIGN_DOMAIN_TITLE_MISMATCH" in r for r in sc_food.rejection_reasons)


def test_gate3_genuine_earbud_leakage_still_blocked():
    fix_path = Path("tests/fixtures/r01_contamination_rag_s01_tr.json")
    assert fix_path.exists(), "R01 contamination fixture must exist"
    fx = json.loads(fix_path.read_text(encoding="utf-8"))
    ev_b = _make_ev_bundle(
        text="An earbud housing includes an acoustic aperture and tympanic thermopile sensor with a USB charge port.",
        pub="US20160128637A1",
        title="WEARABLE EARBUD BIOMETRIC SENSOR",
    )
    draft = fx.get("draft_data") or fx
    vr = verify_patent_draft(draft, ev_b, "solar drip irrigation soil moisture valve")
    assert vr.export_as_clean_draft_allowed is False
    assert vr.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"


class _SeqMockProvider(BaseLLMProvider):
    @property
    def provider_id(self) -> str:
        return "MOCK"

    @property
    def model_id(self) -> str:
        return "mock-r05"

    @property
    def is_mock(self) -> bool:
        return True

    def model_version(self) -> str:
        return "v0"

    def __init__(self, replies: list[dict[str, Any]]):
        self._replies = list(replies)
        self.calls = 0

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(
            available=True, provider_id=self.provider_id, model_id=self.model_id,
            model_version="v0", is_mock=True, status="READY", detail="mock", ollama_version="0.0",
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        idx = min(self.calls, len(self._replies) - 1)
        self.calls += 1
        raw = json.dumps(self._replies[idx], ensure_ascii=False)
        return LLMResponse(
            ok=True, raw_text=raw, provider_id=self.provider_id, model_id=self.model_id,
            model_version="v0", is_mock=True, latency_ms=1.0, done_reason="stop",
            usage=ProviderUsage(input_tokens=10, output_tokens=20, total_tokens=30, is_exact=True),
        )


def test_gate3_single_bounded_repair_succeeds_and_records_audit():
    inv = _base_tr_irrigation_invention()
    comps = inv["components"]
    c_reply = {
        "title": inv["title"],
        "technical_field": "Bu buluş, sulama sistemlerinde toprak nemi ölçümü ve barometrik telafi ile ilgilidir.",
        "non_binding_cpc_hints": ["A01G25/16"],
        "technical_problem": inv["technical_problem"],
        "overview": "Sistem toprak nem sensörü ve barometrik sensör verilerini birleştirir.",
        "user_disclosed_features": comps,
        "components": [{"name": c, "role": f"{c} görevini yürütür.", "origin": "USER_DISCLOSED", "feature_id": f"UF-{i:02d}"} for i, c in enumerate(comps, start=1)],
        "working_mechanism": "Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulanır.",
        "model_technical_suggestions": [],
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
    }
    # Initial D1 writes wrong entity "atmosfer basıncı 45 kPa"; repair D1 fixes it to "toprak nemi 45 kPa"!
    d1_bad = {"independent_claim": {"claim_number": 1, "claim_text": "Gömülü şebeke kablosu olmadan atmosfer basıncının 45 kPa altında sulama vanası tetikleyen akış kontrol merkezi içerir.", "referenced_components": comps[:3], "referenced_feature_ids": ["UF-01", "UF-02", "UF-04"]}}
    d2_ok = {"dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre sistem toprak kazığı gövdesi üzerinde yan yana konumlandırılan barometrik sensör ve toprak nem sensörü içerir.", "referenced_components": comps[:2], "referenced_feature_ids": ["UF-02", "UF-03"]}]}
    d1_fixed = {"independent_claim": {"claim_number": 1, "claim_text": "Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulayarak sulama vanası tetikleyen akış kontrol merkezi içerir.", "referenced_components": comps[:3], "referenced_feature_ids": ["UF-01", "UF-02", "UF-04"]}}

    prov = _SeqMockProvider([c_reply, d1_bad, d2_ok, d1_fixed])
    pipe = ModularPatentDraftingPipeline(None, llm_provider=prov)
    res = pipe.run_modular(inv, mode="LLM_ONLY", output_language="tr", split_stage_d=True, enable_single_repair=True)
    r02m = extract_r02_metadata(res)
    assert r02m["repair_audit"]["attempted"] is True
    assert r02m["repair_audit"]["improved"] is True
    assert r02m["raw_initial_verification"]["export_as_clean_draft_allowed"] is False
    assert res.draft_status == "DRAFT_VERIFIED_MECHANICAL"
    assert res.verification_report.export_as_clean_draft_allowed is True
    assert prov.calls == 4


def test_gate6_human_eval_form_na_only_for_uncited_drafts():
    base_row = {
        "blind_draft_id": "BLIND_DRAFT_01",
        "invention_pair_id": "R05INV-01",
        "domain_id": "DOMAIN_01",
        "language": "tr",
        "draft_has_citations": "NO",
        "technical_relevance": "4",
        "user_info_preservation": "4",
        "evidence_claim_support": "N/A",
        "claim_consistency": "4",
        "tr_en_readability": "4",
        "unsupported_technical_content": "NONE",
        "overall_usability": "4",
        "human_notes": "",
        "evaluator_id": "MD_EXPERT_01",
        "evaluated_at_utc": "2026-12-26T12:00:00Z",
        "human_confirmed": "YES",
    }
    ok_uncited, errs1 = validate_human_eval_row(base_row, form_type="draft_quality")
    assert ok_uncited and not errs1

    cited_na = {**base_row, "draft_has_citations": "YES"}
    ok_cited_na, errs2 = validate_human_eval_row(cited_na, form_type="draft_quality")
    assert not ok_cited_na and any("INVALID_RUBRIC_SCORE:evidence_claim_support" in e for e in errs2)

    ai_row = {**base_row, "evaluator_id": "AI_MODEL_01"}
    ok_ai, errs3 = validate_human_eval_row(ai_row, form_type="draft_quality")
    assert not ok_ai and "NON_HUMAN_EVALUATOR_REJECTED" in errs3
