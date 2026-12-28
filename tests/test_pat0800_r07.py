"""Zero-LLM Unit & Integration Tests for PAT-0800-D01-R07.

Covers:
- Finding E: Technical relation extraction & verification separated from UF component coverage;
  missing 'yan yana' / 'side-by-side' placement blocks clean export; non-mandatory relations
  escalate honestly to NEEDS_HUMAN_SEMANTIC_REVIEW.
- Domain-agnostic relation subtypes: ADJACENT_SIDE_BY_SIDE, COAXIAL, IN_SERIES, IN_PARALLEL,
  OPPOSING_FACING, SIGNAL_DATA_FLOW, PROCESS_SEQUENCE, CONDITIONAL_TRIGGER, COMPONENT_ROLE.
- Findings A & F: 7-domain negative contamination & unsupported-feature test suite (including exact
  R06 R05F-S06-TR robotic gripper with irrigation roles -> DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT).
- Finding C: Stage E canonical feature_id component name restoration ('toprağı kazan gövdesi' ->
  'toprak kazığı gövdesi') + draft_polisher Turkish morphology repairs ('vanaçının', 'sensoresi',
  'merkeziye') preserving strict invariants + unrepaired corruption hard-blocking.
- Finding D: Markdown strips inline [UF-xx]/(UF-N01)/[UC-xx]/[UR-xx] tags while preserving [EV-01]
  and JSON audit traceability.
- Negation scope fix (multi-word modifier matching), expanded claim mechanism contradictions
  (open/close, increase/decrease, connect/disconnect), and R07F_14 canonical TR/EN parity + zero overlap.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from src.drafting.citation_hydrator import build_span_index_for_bundle
from src.drafting.draft_polisher import apply_bounded_terminology_polish
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline, extract_r02_metadata
from src.drafting.r05_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R05
from src.drafting.r07_canonical_scenarios import (
    FROZEN_EVAL_SCENARIOS_R07,
    validate_canonical_tr_en_equivalence_r07,
)
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_EN,
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
    render_draft_markdown,
)
from src.drafting.verifier import verify_patent_draft


def _make_ev(text: str = "A flow control center includes a barometric sensor and soil moisture probe.", pub: str = "US20170208755A1") -> EvidenceBundle:
    item = EvidenceItem(
        evidence_id="EV-01",
        publication_number=pub,
        official_title="FLOW CONTROL CENTER",
        patent_family="FAM_R07_01",
        section_type="DESCRIPTION",
        chunk_id=f"{pub}_D01",
        claim_number=None,
        original_text=text,
        verified_source_url=f"https://patents.google.com/patent/{pub}/en",
        source_coverage="CLAIMS_AND_DESCRIPTION_VERIFIED",
        source_hash="d" * 64,
        retrieval_score=10.0,
        evidence_eligibility_status="RAG_ELIGIBLE_VERIFIED_FULLTEXT",
    )
    bud = ContextBudgetReport(
        model_context_limit_tokens=4096,
        system_instruction_reserve_tokens=600,
        user_invention_tokens_estimated=120,
        output_reserve_tokens=1400,
        evidence_budget_tokens=1500,
        evidence_tokens_used_estimated=40,
        total_prompt_tokens_estimated=760,
        token_count_method="ESTIMATED_CHAR_DIV_4_MAX_WORD_1_3",
        is_exact_tokenizer=False,
        silent_truncation_applied=False,
        included_evidence_count=1,
    )
    return EvidenceBundle(
        schema_version="RAG_EVIDENCE_SCHEMA_V1",
        query_original="q",
        query_retrieval="q",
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
        family_clusters_represented=["FAM_R07_01"],
        budget_report=bud,
        abstention_triggered=False,
        abstention_reason=None,
        scope_warnings=[],
        injection_risk_flags=[],
        retrieval_latency_ms=1.0,
        evidence_build_latency_ms=1.0,
    )


def _live_tr_inv() -> dict[str, Any]:
    return {
        "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
        "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
        "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
        "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
        "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
    }


def _live_tr_draft(dep_text: str, roles: list[str] | None = None, comps: list[str] | None = None) -> dict[str, Any]:
    c_names = comps or ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"]
    c_roles = roles or [
        "Toprak nem gerilimini ölçer.",
        "Atmosfer basıncını ölçer.",
        "Sensörleri ve vanayı taşır.",
        "Akış kontrolünü yönetir.",
        "Sulama suyu akışını düzenler.",
    ]
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {
            "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
            "technical_field": "Tarımsal sulama ve toprak nem ölçüm sistemleri ile ilgilidir.",
            "non_binding_cpc_hints": ["A01G 25/00"],
        },
        "section_2_background_and_problem": {
            "prior_art_references": [],
            "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
            "prior_art_limitations": [],
        },
        "section_3_detailed_description": {
            "overview": "Sistem gömülü şebeke kablosu olmadan toprak nemini ve atmosfer basıncını ölçer.",
            "user_disclosed_features": list(c_names),
            "components": [{"name": n, "role": r, "origin": "USER_DISCLOSED"} for n, r in zip(c_names, c_roles)],
            "working_mechanism": "Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde telafi uygulanır ve sulama vanası tetiklenir.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{
                "claim_number": 1,
                "claim_text": "Gömülü şebeke kablosu olmadan çalışan sistem olup toprak kazığı gövdesi üzerinde toprak nem sensörü, barometrik sensör, akış kontrol merkezi ve sulama vanası içerir; toprak nemi 45 kPa altına düştüğünde sulama vanasını tetikler.",
                "referenced_components": c_names,
            }],
            "dependent_claims": [{
                "claim_number": 2,
                "depends_on_claim": 1,
                "claim_text": dep_text,
                "referenced_components": ["barometrik sensör", "toprak nem sensörü", "toprak kazığı gövdesi"],
            }],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }


def _inv_txt(inv: dict[str, Any]) -> str:
    return " ".join([inv["title"], inv["technical_problem"], inv["proposed_solution"], ", ".join(inv["components"]), inv["working_steps"]])


def test_finding_e_missing_side_by_side_blocks_clean_export_and_separates_metrics() -> None:
    inv = _live_tr_inv()
    reg = build_user_disclosure_registry(inv)
    assert any(r.relation_subtype == "ADJACENT_SIDE_BY_SIDE" and r.mandatory_in_claims for r in reg.relations)

    # Omits "yan yana" from claims -> UF coverage is 1.0, UR mandatory check MUST block!
    d_miss = _live_tr_draft("İstem 1'e göre barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerindedir.")
    vr_miss = verify_patent_draft(d_miss, None, _inv_txt(inv), fact_registry=reg)
    assert vr_miss.component_coverage_rate == 1.0
    assert vr_miss.technical_relations_missing_in_claims >= 1
    assert vr_miss.technical_relation_coverage_rate is not None and vr_miss.technical_relation_coverage_rate < 1.0
    assert vr_miss.export_as_clean_draft_allowed is False
    assert any(i.code == "TECHNICAL_RELATION_MISSING_IN_CLAIMS" for i in vr_miss.issues)

    # Preserves "yan yana" in claim 2 -> passes clean export while flagging non-mandatory relations for human review!
    d_ok = _live_tr_draft("İstem 1'e göre barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerinde yan yana yerleştirilir.")
    vr_ok = verify_patent_draft(d_ok, None, _inv_txt(inv), fact_registry=reg)
    assert vr_ok.component_coverage_rate == 1.0
    assert vr_ok.technical_relations_missing_in_claims == 0
    assert vr_ok.technical_relations_needs_human_review >= 1
    assert vr_ok.export_as_clean_draft_allowed is True


def test_domain_agnostic_relations_extracted_across_all_subtypes() -> None:
    cases = [
        ("aligned coaxially", "COAXIAL", True),
        ("connected in series", "IN_SERIES", True),
        ("positioned in parallel", "IN_PARALLEL", True),
        ("mounted opposing each other", "OPPOSING_FACING", True),
    ]
    for cue_txt, expected_sub, is_mand in cases:
        inv = {
            "title": "Test Apparatus",
            "technical_problem": "Problem.",
            "proposed_solution": f"Sensor alpha and detector beta are {cue_txt} and feed a controller.",
            "components": ["sensor alpha", "detector beta", "controller"],
            "working_steps": "1. Read sensor alpha. 2. Feed controller when value drops below 10 mW.",
        }
        reg = build_user_disclosure_registry(inv)
        assert any(r.relation_subtype == expected_sub and r.mandatory_in_claims == is_mand for r in reg.relations), f"Missing {expected_sub}"
        assert any(r.relation_type == "SIGNAL_DATA_FLOW" for r in reg.relations)
        assert any(r.relation_type == "PROCESS_SEQUENCE" for r in reg.relations)
        assert any(r.relation_type == "CONDITIONAL_TRIGGER" for r in reg.relations)


def test_findings_a_and_f_seven_domain_negative_contamination_suite() -> None:
    # Exact R06 R05F-S06-TR robotic gripper with leaked irrigation roles MUST be hard-blocked!
    sc_s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R05 if s["scenario_id"] == "R05F-S06-TR")
    reg_s06 = build_user_disclosure_registry(sc_s06)
    d_s06 = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": sc_s06["title"], "technical_field": "Robotik ve otomasyon teknolojileri.", "non_binding_cpc_hints": ["B25J"]},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": sc_s06["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Robotik kol kavrayıcısı uyumlu temas sensörü ile çalışır.",
            "user_disclosed_features": sc_s06["components"],
            "components": [
                {"name": "uyumlu temas sensörü", "role": "Toprak nem gerilimini ölçer.", "origin": "USER_DISCLOSED"},
                {"name": "eklem tahrik kontrolörü", "role": "Sulama akışını düzenler.", "origin": "USER_DISCLOSED"},
                {"name": "kuvvet geri besleme işlemcisi", "role": "Kuvveti ayarlar.", "origin": "USER_DISCLOSED"},
                {"name": "bilek servo eyleyicisi", "role": "Bileği sürer.", "origin": "USER_DISCLOSED"},
                {"name": "robotik kol kavrayıcısı", "role": "Parçayı tutar.", "origin": "USER_DISCLOSED"},
            ],
            "working_mechanism": "Harici gerinim ölçer olmadan kavrama kuvveti en fazla 15 N olarak 20 ms içinde ayarlanır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Harici gerinim ölçer olmadan en fazla 15 N kuvvetle 20 ms içinde tepki veren robotik kol kavrayıcısı.", "referenced_components": ["robotik kol kavrayıcısı"]}],
            "dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre uyumlu temas sensörü içerir.", "referenced_components": ["uyumlu temas sensörü"]}],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    vr_s06 = verify_patent_draft(d_s06, None, "", fact_registry=reg_s06)
    assert vr_s06.cross_domain_contamination_detected is True
    assert vr_s06.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"
    assert vr_s06.export_as_clean_draft_allowed is False

    # Cover all 7 domains with foreign role/claim injections
    foreign_payloads = [
        ("DOMAIN_01", "irrigation valve", "Measures blood pressure pulse wave and tympanic ear canal temperature."),
        ("DOMAIN_02", "battery pack", "Controls drip irrigation solenoid valve and soil moisture tensiometer."),
        ("DOMAIN_03", "wearable ring", "Performs leader election quorum replication across microservice SQL nodes."),
        ("DOMAIN_04", "inspection camera", "Injects reagent into microfluidic lab-on-chip cuvette assay."),
        ("DOMAIN_05", "cache router", "Positions robotic gripper end-effector forklift onto pallet."),
        ("DOMAIN_06", "pneumatic gripper", "Monitors LiFePO4 cathode electrolyte thermal runaway."),
        ("DOMAIN_07", "microfluidic chip", "Segments micro-crack defects on PCB solder joint conveyor."),
    ]
    for dom_id, user_comp, foreign_role in foreign_payloads:
        inv = {
            "title": f"System {dom_id}",
            "technical_problem": f"Problem for {user_comp}.",
            "proposed_solution": f"Uses {user_comp} reliably.",
            "components": [user_comp],
            "working_steps": f"1. Operate {user_comp}.",
        }
        reg = build_user_disclosure_registry(inv)
        draft = {
            "schema_version": DRAFT_SCHEMA_VERSION,
            "output_language": "en",
            "generation_mode": "LLM_ONLY",
            "section_1_title_and_field": {"title": f"System {dom_id}", "technical_field": "Engineering apparatus.", "non_binding_cpc_hints": []},
            "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": inv["technical_problem"], "prior_art_limitations": []},
            "section_3_detailed_description": {
                "overview": f"An apparatus using {user_comp}.",
                "user_disclosed_features": [user_comp],
                "components": [{"name": user_comp, "role": foreign_role, "origin": "USER_DISCLOSED"}],
                "working_mechanism": f"The {user_comp} operates reliably.",
                "model_technical_suggestions": [],
            },
            "section_4_draft_claims": {
                "independent_claims": [{"claim_number": 1, "claim_text": f"An apparatus comprising a {user_comp}.", "referenced_components": [user_comp]}],
                "dependent_claims": [],
            },
            "assumptions_requiring_user_verification": [],
            "missing_information_and_user_questions": [],
            "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_EN,
        }
        vr = verify_patent_draft(draft, None, "", fact_registry=reg)
        assert vr.cross_domain_contamination_detected is True, f"{dom_id} not blocked!"
        assert vr.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"
        assert vr.export_as_clean_draft_allowed is False


def test_finding_c_polisher_and_corruption_blocker() -> None:
    inv = _live_tr_inv()
    reg = build_user_disclosure_registry(inv)
    bad = _live_tr_draft(
        "İstem 1'e göre barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerinde yan yana konumlandırılır.",
        roles=[
            "Toprak nemi 45 kPa altına düştüğünde sulama vanaçının tetiklenmesini sağlar.",
            "Barometrik sensoresi verisini akış kontrol merkeziye iletir.",
            "Sensörleri barındırır.",
            "Akış kontrolünü yönetir.",
            "Sulama akışını düzenler.",
        ],
    )
    polished, rep = apply_bounded_terminology_polish(bad, reg)
    assert rep.applied is True and rep.reverted is False
    p_roles = [c["role"] for c in polished["section_3_detailed_description"]["components"]]
    assert "vanasının" in p_roles[0]
    assert "sensörü" in p_roles[1] and "merkezine" in p_roles[1]
    assert verify_patent_draft(polished, None, _inv_txt(inv), fact_registry=reg).export_as_clean_draft_allowed is True

    # Unrepaired Turkish corruption (e.g. 'komploid') MUST block clean export
    unfixed = _live_tr_draft(
        "İstem 1'e göre barometrik sensör ve toprak nem sensörü toprak kazığı gövdesi üzerinde yan yana konumlandırılır.",
        roles=["Komploid yapı sağlar.", "Basınç ölçer.", "Gövde.", "Kontrol.", "Vana."],
    )
    vr_bad = verify_patent_draft(unfixed, None, "", fact_registry=reg)
    assert vr_bad.language_quality_issues_count >= 1
    assert vr_bad.export_as_clean_draft_allowed is False
    assert any(i.code == "TURKISH_TERMINOLOGY_CORRUPTION" for i in vr_bad.issues)


def test_finding_d_markdown_strips_internal_tags_but_keeps_ev_citations_and_json_audit() -> None:
    ev_b = _make_ev()
    sp = build_span_index_for_bundle(ev_b)["EV-01"][0]
    d = _live_tr_draft("İstem 1'e göre barometrik sensör [UF-02] ve toprak nem sensörü [UF-01] yan yana yerleştirilir (UF-N01).")
    d["generation_mode"] = "RAG"
    d["section_2_background_and_problem"]["prior_art_references"] = [{
        "evidence_id": "EV-01",
        "publication_number": "US20170208755A1",
        "section_type": "DESCRIPTION",
        "chunk_id": "US20170208755A1_D01",
        "claim_number": None,
        "quote": sp["text"],
        "quote_start_char": sp["start_char"],
        "quote_end_char": sp["end_char"],
        "quote_span_id": f"EV-01#{sp['span_id']}",
        "summary": "İncelenen pasaj bir akış kontrol merkezini açıklamaktadır.",
        "verified_source_url": "https://patents.google.com/patent/US20170208755A1/en",
    }]
    inv = _live_tr_inv()
    reg = build_user_disclosure_registry(inv)
    vr = verify_patent_draft(d, ev_b, "", fact_registry=reg)
    md = render_draft_markdown(d, evidence_bundle=ev_b, verification_report=vr)
    assert "[UF-01]" not in md and "[UF-02]" not in md and "(UF-N01)" not in md
    assert "[EV-01]" in md
    assert "Bileşen Kapsaması (UF)" in md
    assert "Teknik İlişki Kapsaması (UR)" in md


def test_stage_e_restores_corrupted_component_name_by_feature_id() -> None:
    class _MockNameFixProv(BaseLLMProvider):
        provider_id = "MOCK"
        model_id = "mock-r07"
        model_version = "v1"
        is_mock = True

        def check_health(self) -> ProviderHealth:
            return ProviderHealth(available=True, status="AVAILABLE", provider_id="MOCK", model_id="mock-r07", model_version="v1", is_mock=True, detail="ok")

        def generate(self, request: LLMRequest) -> LLMResponse:
            st = request.metadata.get("stage")
            if st == "C":
                payload = {
                    "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
                    "technical_field": "Tarımsal sulama sistemleri.",
                    "non_binding_cpc_hints": ["A01G"],
                    "overview": "Sistem toprağı kazan gövdesi üzerinde sensörleri taşır.",
                    "components": [
                        {"name": "toprak nem sensörü", "role": "Nem ölçer.", "origin": "USER_DISCLOSED", "feature_id": "UF-01"},
                        {"name": "barometrik sensör", "role": "Basınç ölçer.", "origin": "USER_DISCLOSED", "feature_id": "UF-02"},
                        {"name": "toprağı kazan gövdesi", "role": "Sensörleri taşır.", "origin": "USER_DISCLOSED", "feature_id": "UF-03"},
                        {"name": "akış kontrol merkezi", "role": "Akışı yönetir.", "origin": "USER_DISCLOSED", "feature_id": "UF-04"},
                        {"name": "sulama vanası", "role": "Suyu düzenler.", "origin": "USER_DISCLOSED", "feature_id": "UF-05"},
                    ],
                    "working_mechanism": "Gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenir.",
                    "model_technical_suggestions": [],
                    "assumptions_requiring_user_verification": [],
                    "missing_information_and_user_questions": [],
                }
            elif st == "D1":
                payload = {"independent_claim": {"claim_number": 1, "claim_text": "Gömülü şebeke kablosu olmadan toprağı kazan gövdesi üzerinde yan yana konumlanan toprak nem sensörü ve barometrik sensör ile 45 kPa altına düştüğünde sulama vanası tetikleyen akış kontrol merkezi içerir.", "referenced_components": ["toprak nem sensörü", "barometrik sensör", "toprağı kazan gövdesi", "akış kontrol merkezi", "sulama vanası"], "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05", "UC-01", "UC-02"]}}
            else:
                payload = {"dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre sistemde toprak nem sensörü ve barometrik sensör yan yana yer alır.", "referenced_components": ["toprak nem sensörü", "barometrik sensör"], "referenced_feature_ids": ["UF-01", "UF-02"]}]}
            return LLMResponse(ok=True, raw_text=json.dumps(payload, ensure_ascii=False), provider_id="MOCK", model_id="mock-r07", model_version="v1", is_mock=True, usage=ProviderUsage(input_tokens=10, output_tokens=10, total_tokens=20, is_exact=True), latency_ms=1.0, done_reason="stop", structured_output_mode="JSON_SCHEMA")

    res = ModularPatentDraftingPipeline(None, llm_provider=_MockNameFixProv()).run_modular(
        _live_tr_inv(), mode="LLM_ONLY", output_language="tr", split_stage_d=True, enable_single_repair=False
    )
    comps = [c["name"] for c in res.draft_data["section_3_detailed_description"]["components"]]
    assert "toprak kazığı gövdesi" in comps
    assert "toprağı kazan gövdesi" not in comps
    assert "toprağı kazan gövdesi" not in res.draft_markdown
    assert res.verification_report.export_as_clean_draft_allowed is True


def test_negation_scope_fix_and_expanded_mechanism_contradictions() -> None:
    sc_s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R05 if s["scenario_id"] == "R05F-S06-TR")
    reg_s06 = build_user_disclosure_registry(sc_s06)
    d_ok = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": sc_s06["title"], "technical_field": "Robotik kavrayıcı sistemleri.", "non_binding_cpc_hints": ["B25J"]},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": sc_s06["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Bu sistem uyumlu temas sensörü ile eklem tahrik kontrolörünü birlikte kullanır.",
            "user_disclosed_features": sc_s06["components"],
            "components": [{"name": c, "role": f"{c} görevini yürütür.", "origin": "USER_DISCLOSED"} for c in sc_s06["components"]],
            "working_mechanism": "Harici gerinim ölçer olmadan kavrama kuvveti en fazla 15 N olarak 20 ms içinde ayarlanır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Harici gerinim ölçer olmadan uyumlu temas sensörü ile robotik kol kavrayıcısı kuvvetini en fazla 15 N ayarlayan ve 20 ms içinde bilek servo eyleyicisini süren eklem tahrik kontrolörü ve kuvvet geri besleme işlemcisi içeren sistem.", "referenced_components": sc_s06["components"]}],
            "dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": "İstem 1'e göre uyumlu temas sensörü kuvvet değişiminde 20 ms içinde sinyal üretir.", "referenced_components": ["uyumlu temas sensörü"]}],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }
    # "uyumlu temas sensörü ile" MUST NOT false-positive on "harici gerinim ölçer olmadan"!
    vr_ok = verify_patent_draft(d_ok, None, _inv_txt(sc_s06), fact_registry=reg_s06)
    assert vr_ok.export_as_clean_draft_allowed is True

    # Real contradiction: positive "harici gerinim ölçer ile" in dep claim -> MUST FAIL!
    d_bad_neg = copy.deepcopy(d_ok)
    d_bad_neg["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = "İstem 1'e göre sistem harici gerinim ölçer ile ölçüm yapar."
    vr_bad_neg = verify_patent_draft(d_bad_neg, None, "", fact_registry=reg_s06)
    assert vr_bad_neg.export_as_clean_draft_allowed is False
    assert any(i.code == "UC_CONSTRAINT_CONTRADICTION_ACROSS_CLAIMS" for i in vr_bad_neg.issues)

    # Expanded mechanism contradiction: increase vs decrease on shared threshold 15 N
    d_contra = copy.deepcopy(d_ok)
    d_contra["section_4_draft_claims"]["independent_claims"][0]["claim_text"] = "Harici gerinim ölçer olmadan kuvveti en fazla 15 N artıran ve 20 ms içinde tepki veren robotik kol kavrayıcısı."
    d_contra["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = "İstem 1'e göre kuvveti 15 N eşiğinde azaltan sistem."
    vr_contra = verify_patent_draft(d_contra, None, "", fact_registry=reg_s06)
    assert vr_contra.export_as_clean_draft_allowed is False
    assert any(i.code == "CLAIM_MECHANISM_CONTRADICTION" for i in vr_contra.issues)


def test_r07_canonical_frozen_suite_equivalence_and_zero_overlap() -> None:
    eq = validate_canonical_tr_en_equivalence_r07()
    assert eq["valid"] is True, f"R07 canonical validation errors: {eq['errors']}"
    assert eq["independent_inventions_count"] == 7
    assert eq["total_scenarios_count"] == 14
    assert len(eq["domains_covered"]) == 7
    assert len(FROZEN_EVAL_SCENARIOS_R07) == 14
