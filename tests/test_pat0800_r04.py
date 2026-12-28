"""Comprehensive Unit & Integration Tests for PAT-0800-D01-R04 (GATE-1..GATE-8).

Covers:
- GATE-1: Structured `UC-xx` constraints (all 7 mandatory distinctions, Turkish morphology,
  cross-component non-satisfaction, cross-language TR->EN preservation, hard export gate).
- GATE-2: Deterministic span-ID segmentation & exact offset round-trip, invalid span-ID rejection,
  `prior_art_limitations[*].evidence_ids` minItems=1, whole-patent absence overclaim guard,
  ungrounded superiority guard, RAG zero-cited-evidence guard.
- GATE-3: Domain-agnostic relevance V2 across all 7 domains (`DOMAIN_01..07`), rejection of
  `US20160196758A1` / `US20160196185A1` / `US20160128637A1` / `US20160164120A1` on irrigation,
  passage-level relevance enforcement, Top-10 normalization anti-inflation test.
- GATE-4: Canonical `R04F_14` 1-to-1 TR/EN equivalence + zero overlap with prior suites,
  bounded deterministic polish (`topuram`/`toplak` -> `toprak`) with byte-identical invariants,
  acronym/quote language-mixing tolerance.
- GATE-5/7: Hard UI export block across all 6 required failure conditions.
- GATE-8: Blind human evaluation form validator (rejects unconfirmed & AI evaluators).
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
    segment_evidence_passage,
)
from src.drafting.constraint_verifier import (
    StructuredTechnicalConstraint,
    verify_structured_constraints,
)
from src.drafting.draft_polisher import apply_bounded_terminology_polish
from src.drafting.evidence_builder import build_evidence_bundle
from src.drafting.evidence_relevance import (
    extract_query_technical_profile,
    score_evidence_candidate,
    score_passage_level_relevance,
)
from src.drafting.fact_registry import (
    attach_tr_en_feature_translations,
    build_user_disclosure_registry,
)
from src.drafting.human_eval_forms import validate_human_eval_row
from src.drafting.r03_frozen_scenarios import FROZEN_EVAL_SCENARIOS_R03
from src.drafting.r04_canonical_scenarios import (
    FROZEN_EVAL_SCENARIOS_R04,
    validate_canonical_tr_en_equivalence,
)
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
)
from src.drafting.verifier import verify_patent_draft


def _make_evidence_bundle(
    text: str = "A flow control center includes a barometric sensor and a soil moisture probe connected to a valve. It adjusts irrigation timing.",
    pub: str = "US20170208755A1",
    title: str = "FLOW CONTROL CENTER",
    abstention: bool = False,
) -> EvidenceBundle:
    items = []
    if not abstention:
        items.append(
            EvidenceItem(
                evidence_id="EV-01",
                publication_number=pub,
                official_title=title,
                patent_family="FAM_TEST_01",
                section_type="DESCRIPTION",
                chunk_id=f"{pub}_DESC_01",
                claim_number=None,
                original_text=text,
                verified_source_url=f"https://patents.google.com/patent/{pub}/en",
                source_coverage="CLAIMS_AND_DESCRIPTION_VERIFIED",
                source_hash="a" * 64,
                retrieval_score=12.5,
                evidence_eligibility_status="RAG_ELIGIBLE_VERIFIED_FULLTEXT",
            )
        )
    bud = ContextBudgetReport(
        model_context_limit_tokens=4096,
        system_instruction_reserve_tokens=600,
        user_invention_tokens_estimated=150,
        output_reserve_tokens=1400,
        evidence_budget_tokens=1500,
        evidence_tokens_used_estimated=60 if items else 0,
        total_prompt_tokens_estimated=810,
        token_count_method="ESTIMATED_CHAR_DIV_4_MAX_WORD_1_3",
        is_exact_tokenizer=False,
        silent_truncation_applied=False,
        included_evidence_count=len(items),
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
        total_positive_bm25_matches=1 if items else 0,
        eligible_patents_count_in_corpus=560,
        excluded_ineligible_patents_before_selection=0,
        excluded_ineligible_sample_pubs=[],
        selected_patents=[],
        evidence_items=items,
        duplicate_passages_removed=0,
        family_clusters_represented=["FAM_TEST_01"] if items else [],
        budget_report=bud,
        abstention_triggered=abstention,
        abstention_reason="NO_RELEVANT_EVIDENCE_ABOVE_THRESHOLD" if abstention else None,
        scope_warnings=[],
        injection_risk_flags=[],
        retrieval_latency_ms=1.0,
        evidence_build_latency_ms=1.0,
    )


def _make_base_draft(
    *,
    claim1_text: str,
    overview_text: str = "Buluş açık arazi sulama kontrol merkezidir.",
    mech_text: str = "Barometrik sensör ve toprak nem probu veriyi okur.",
    prior_lim_stmt: str = "İncelenen [EV-01] pasajında toprak nem ölçümü yer almamaktadır.",
    comps: list[dict[str, str]] | None = None,
    ev_bundle: EvidenceBundle | None = None,
    mode: str = "RAG",
    lang: str = "tr",
) -> dict[str, Any]:
    comp_list = comps or [
        {"name": "toprak nem sensörü", "role": "Nem ölçer.", "origin": "USER_DISCLOSED"},
        {"name": "barometrik sensör", "role": "Basınç ölçer.", "origin": "USER_DISCLOSED"},
        {"name": "sulama vanası", "role": "Akışı kontrol eder.", "origin": "USER_DISCLOSED"},
    ]
    refs = []
    lims = []
    if mode == "RAG" and ev_bundle and ev_bundle.evidence_items:
        ev = ev_bundle.evidence_items[0]
        sp = segment_evidence_passage(ev.original_text)[0]
        refs.append({
            "evidence_id": ev.evidence_id,
            "publication_number": ev.publication_number,
            "claim_number": ev.claim_number,
            "chunk_id": ev.chunk_id,
            "section_type": ev.section_type,
            "verified_source_url": ev.verified_source_url,
            "summary": "İncelenen pasaj barometrik sensör içerir.",
            "quote": sp["text"],
            "quote_span_id": f"{ev.evidence_id}#{sp['span_id']}",
            "quote_start_char": sp["start_char"],
            "quote_end_char": sp["end_char"],
        })
        lims.append({
            "statement": prior_lim_stmt,
            "evidence_ids": [ev.evidence_id],
        })
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": lang,
        "generation_mode": mode,
        "section_1_title_and_field": {
            "title": "Barometrik Telafili Sulama Sistemi",
            "technical_field": "Bu buluş tarımsal sulama kontrol sistemleriyle ilgilidir.",
            "non_binding_cpc_hints": [],
        },
        "section_2_background_and_problem": {
            "prior_art_references": refs,
            "technical_problem": "Sulama sensörleri basınç değişimlerinde hatalı okuma yapmaktadır.",
            "prior_art_limitations": lims,
        },
        "section_3_detailed_description": {
            "overview": overview_text,
            "user_disclosed_features": ["barometrik sensör", "toprak nem sensörü"],
            "components": comp_list,
            "working_mechanism": mech_text,
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [
                {
                    "claim_number": 1,
                    "claim_text": claim1_text,
                    "referenced_components": [c["name"] for c in comp_list],
                }
            ],
            "dependent_claims": [
                {
                    "claim_number": 2,
                    "depends_on_claim": 1,
                    "claim_text": "İstem 1'e göre sistem olup, sulama vanası akışı düzenler.",
                    "referenced_components": [comp_list[-1]["name"]],
                }
            ],
        },
        "assumptions_requiring_user_verification": ["Saha testi gereklidir."],
        "missing_information_and_user_questions": ["Vana çapı nedir?"],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }


# ---------------------------------------------------------------------------
# GATE-1: Structured UC-xx Constraint Tests (ALL 7 mandatory distinctions!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "constraint_kwargs,good_text,bad_text,expected_bad_status",
    [
        # 1. 45 kPa altında != 45 kPa üzerinde
        (
            dict(uc_id="UC-01", linked_uf_id="UF-01", component_or_entity="toprak nem", physical_quantity="pressure",
                 operator="LT", numeric_value=45.0, numeric_raw="45", unit="kPa", negation_polarity="NONE",
                 condition_clause=None, original_user_text="45 kPa altında"),
            "Toprak nem basıncı 45 kPa altına düştüğünde vana açılır.",
            "Toprak nem basıncı 45 kPa üzerinde olduğunda vana açılır.",
            "INVERTED",
        ),
        # 2. 50 ms içinde != 50 ms sonrasında
        (
            dict(uc_id="UC-01", linked_uf_id="UF-01", component_or_entity="kontaktör", physical_quantity="time",
                 operator="WITHIN", numeric_value=50.0, numeric_raw="50", unit="ms", negation_polarity="NONE",
                 condition_clause=None, original_user_text="50 ms içinde"),
            "Yapışmış kontaktör 50 ms içerisinde tespit edilir.",
            "Yapışmış kontaktör 50 ms sonrasında tespit edilir.",
            "INVERTED",
        ),
        # 3. en az 10 mm != en fazla 10 mm
        (
            dict(uc_id="UC-01", linked_uf_id="UF-01", component_or_entity="kusur genişliği", physical_quantity="length",
                 operator="GE", numeric_value=10.0, numeric_raw="10", unit="mm", negation_polarity="NONE",
                 condition_clause=None, original_user_text="en az 10 mm"),
            "En az 10 mm genişliğindeki çatlak ayrılır.",
            "En fazla 10 mm genişliğindeki çatlak ayrılır.",
            "INVERTED",
        ),
        # 4. 8 mW != 8 W
        (
            dict(uc_id="UC-01", linked_uf_id="UF-01", component_or_entity="ortam ışığı devresi", physical_quantity="power",
                 operator="LT", numeric_value=8.0, numeric_raw="8", unit="mW", negation_polarity="NONE",
                 condition_clause=None, original_user_text="8 mW altında"),
            "Devre 8 mW altında güç tüketir.",
            "Devre 8 W altında güç tüketir.",
            "UNIT_MISMATCH",
        ),
        # 5. 45 kPa != 145 kPa
        (
            dict(uc_id="UC-01", linked_uf_id="UF-01", component_or_entity="basınç", physical_quantity="pressure",
                 operator="LT", numeric_value=45.0, numeric_raw="45", unit="kPa", negation_polarity="NONE",
                 condition_clause=None, original_user_text="45 kPa altında"),
            "Basınç 45 kPa altında tutulur.",
            "Basınç 145 kPa altında tutulur.",
            "MISSING",
        ),
        # 6. batarya olmadan != batarya ile
        (
            dict(uc_id="UC-01", linked_uf_id=None, component_or_entity="batarya", physical_quantity="absence",
                 operator="NEGATION", numeric_value=None, unit=None, negation_polarity="ABSENCE",
                 condition_clause=None, original_user_text="batarya olmadan"),
            "Sistem batarya olmadan çalışır.",
            "Sistem batarya ile çalışır.",
            "INVERTED",
        ),
        # 7. harici kablo olmadan != herhangi bir kablo olmadan
        (
            dict(uc_id="UC-01", linked_uf_id=None, component_or_entity="harici kablo", physical_quantity="absence",
                 operator="NEGATION", numeric_value=None, unit=None, negation_polarity="ABSENCE",
                 qualifier_scope="harici", condition_clause=None, original_user_text="harici kablo olmadan"),
            "Düğüm harici kablo olmadan haberleşir.",
            "Düğüm herhangi bir kablo olmadan haberleşir.",
            "QUALIFIER_MISMATCH",
        ),
    ],
)
def test_gate1_mandatory_uc_distinctions(
    constraint_kwargs: dict[str, Any],
    good_text: str,
    bad_text: str,
    expected_bad_status: str,
) -> None:
    c = StructuredTechnicalConstraint(**constraint_kwargs)
    good_draft = _make_base_draft(claim1_text=good_text, mode="LLM_ONLY")
    bad_draft = _make_base_draft(claim1_text=bad_text, mode="LLM_ONLY")

    s_good = verify_structured_constraints([c], good_draft)
    assert s_good.preserved == 1, f"Expected PRESERVED for {good_text!r}, got {s_good.details}"
    assert s_good.rate == 1.0

    s_bad = verify_structured_constraints([c], bad_draft)
    assert s_bad.preserved == 0, f"Expected failure for {bad_text!r}, got {s_bad.details}"
    assert s_bad.details[0].status == expected_bad_status


def test_gate1_cross_component_and_export_block_invariant() -> None:
    inv = {
        "title": "Barometrik Telafili Sulama",
        "technical_problem": "Gömülü şebeke kablosu olmadan çalışır.",
        "proposed_solution": "Toprak nem probu 45 kPa altında vanayı açar.",
        "components": ["toprak nem sensörü", "barometrik sensör", "sulama vanası"],
        "working_steps": "1. Gömülü şebeke kablosu olmadan ölç. 2. 45 kPa altına düştüğünde vanayı aç.",
    }
    reg = build_user_disclosure_registry(inv)
    ev = _make_evidence_bundle()

    # Valid Turkish dative inflection ("45 kPa altına düştüğünde") -> ZERO false positives!
    good_draft = _make_base_draft(
        claim1_text="Gömülü şebeke kablosu gerektirmeden çalışan, toprak nem sensörü ve barometrik sensör içeren, 45 kPa altına düştüğünde sulama vanası açan sistem.",
        mech_text="Gömülü şebeke kablosu olmadan ölçüm alınır ve 45 kPa altında vana açılır.",
        ev_bundle=ev,
    )
    ver_good = verify_patent_draft(good_draft, ev, inv["proposed_solution"], fact_registry=reg)
    assert ver_good.uc_constraints_preserved == ver_good.uc_constraints_total > 0
    assert ver_good.export_as_clean_draft_allowed is True
    assert ver_good.overall_status == "VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW"

    # Inverted constraint ("45 kPa üzerinde") -> HARD BLOCK on clean export!
    bad_draft = _make_base_draft(
        claim1_text="Gömülü şebeke kablosu olmadan çalışan, 45 kPa üzerinde sulama vanası açan sistem.",
        mech_text="Gömülü şebeke kablosu olmadan ölçüm alınır ve 45 kPa üzerinde vana açılır.",
        ev_bundle=ev,
    )
    ver_bad = verify_patent_draft(bad_draft, ev, inv["proposed_solution"], fact_registry=reg)
    assert ver_bad.uc_constraints_preserved < ver_bad.uc_constraints_total
    assert ver_bad.export_as_clean_draft_allowed is False
    assert ver_bad.overall_status != "VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW"
    assert any(i.code.startswith("UC_CONSTRAINT_") for i in ver_bad.issues)

    # Cross-component entity conflict test
    c_ent = StructuredTechnicalConstraint(
        uc_id="UC-01", linked_uf_id="UF-01", component_or_entity="şarj kontrolörü",
        physical_quantity="voltage", operator="LT", numeric_value=5.0, numeric_raw="5",
        unit="V", negation_polarity="NONE", condition_clause=None, original_user_text="5 V altında",
    )
    class _FakeComp:
        def __init__(self, fid: str, name: str):
            self.feature_id = fid
            self.original_user_text = name
            self.translated_en_name = None
    cross_draft = _make_base_draft(claim1_text="Motor sürücüsü 5 V altında devre dışı kalır.", mode="LLM_ONLY")
    res_cross = verify_structured_constraints(
        [c_ent], cross_draft,
        component_features=[_FakeComp("UF-01", "şarj kontrolörü"), _FakeComp("UF-02", "motor sürücüsü")],
    )
    assert res_cross.preserved == 0
    assert res_cross.details[0].status == "ENTITY_MISMATCH"


def test_gate1_tr_to_en_constraint_preservation() -> None:
    inv = {
        "title": "Barometrik Telafili Sulama",
        "technical_problem": "Gömülü şebeke kablosu olmadan çalışır.",
        "proposed_solution": "45 kPa altında vana açılır.",
        "components": ["toprak nem sensörü", "sulama vanası"],
        "working_steps": "1. Gömülü şebeke kablosu olmadan ölç. 2. 45 kPa altında aç.",
    }
    reg = build_user_disclosure_registry(inv)
    trans_map = {}
    for cf in reg.constraint_features():
        if "45" in cf.original_user_text:
            trans_map[cf.feature_id] = "below 45 kPa"
        else:
            trans_map[cf.feature_id] = "without buried power cables"
    for cf in reg.component_features():
        if "toprak" in cf.original_user_text:
            trans_map[cf.feature_id] = "soil moisture sensor"
        elif "sulama" in cf.original_user_text:
            trans_map[cf.feature_id] = "irrigation valve"
    attach_tr_en_feature_translations(reg, trans_map)

    ev = _make_evidence_bundle()
    en_comps = [
        {"name": "soil moisture sensor", "role": "Measures soil moisture.", "origin": "USER_DISCLOSED"},
        {"name": "barometric sensor", "role": "Measures atmospheric pressure.", "origin": "USER_DISCLOSED"},
        {"name": "irrigation valve", "role": "Controls irrigation flow.", "origin": "USER_DISCLOSED"},
    ]
    en_draft = _make_base_draft(
        claim1_text="A system operating without buried power cables that opens the irrigation valve below 45 kPa.",
        overview_text="Irrigation controller operating below 45 kPa without buried power cables.",
        mech_text="Measure soil moisture without buried power cables and actuate below 45 kPa.",
        prior_lim_stmt="The examined passage [EV-01] does not mention soil moisture measurement.",
        comps=en_comps,
        ev_bundle=ev,
        lang="en",
    )
    en_draft["section_1_title_and_field"]["title"] = "Barometric Compensated Irrigation System"
    en_draft["section_1_title_and_field"]["technical_field"] = "Agricultural irrigation control systems."
    en_draft["section_2_background_and_problem"]["technical_problem"] = (
        "Open-field irrigation sensors misread soil moisture under rapid pressure changes without buried power cables."
    )
    for ref in en_draft["section_2_background_and_problem"]["prior_art_references"]:
        ref["summary"] = "The examined passage discloses a flow control center with a barometric sensor."
    en_draft["assumptions_requiring_user_verification"] = ["User should confirm field calibration interval."]
    en_draft["missing_information_and_user_questions"] = ["What is the preferred operating temperature range?"]
    en_draft["section_3_detailed_description"]["user_disclosed_features"] = [
        "soil moisture sensor",
        "barometric sensor",
        "irrigation valve",
    ]
    en_draft["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        "The system of claim 1 wherein the irrigation valve regulates water flow."
    )
    ver = verify_patent_draft(en_draft, ev, inv["proposed_solution"], fact_registry=reg)
    assert ver.uc_constraints_preserved == ver.uc_constraints_total > 0
    assert ver.export_as_clean_draft_allowed is True


# ---------------------------------------------------------------------------
# GATE-2: Span-ID Hydration, Offsets, Absence Guard & Zero-Evidence RAG Block
# ---------------------------------------------------------------------------

def test_gate2_span_segmentation_and_hydration_exact_offsets() -> None:
    ev_bundle = _make_evidence_bundle(
        text="A flow control center includes a barometric sensor and a computing device. The computing device calculates pressure deltas to schedule valve cycles; it also supports wireless telemetry."
    )
    ev = ev_bundle.evidence_items[0]
    spans = segment_evidence_passage(ev.original_text)
    assert len(spans) >= 2
    for sp in spans:
        assert ev.original_text[sp["start_char"] : sp["end_char"]] == sp["text"]

    span_idx = build_span_index_for_bundle(ev_bundle)
    sch = build_stage_b_schema(["EV-01"], valid_span_ids_by_ev={"EV-01": [s["span_id"] for s in span_idx["EV-01"]]})
    assert sch["properties"]["prior_art_limitations"]["items"]["properties"]["evidence_ids"]["minItems"] == 1
    assert sch["properties"]["prior_art_analyses"]["minItems"] == 1

    # Valid span hydration
    raw_ok = {
        "technical_problem": "Atmospheric shifts cause reading errors.",
        "prior_art_analyses": [{
            "statement_id": "PA-01",
            "evidence_id": "EV-01",
            "quote_span_id": "EV-01#S1",
            "technical_explanation": "İncelenen pasaj barometrik sensör yapısını açıklar.",
            "support_status": "SUPPORTED_BY_PASSAGE",
        }],
        "prior_art_limitations": [{
            "statement_id": "PL-01",
            "statement": "İncelenen EV-01 pasajında toprak nem probu yer almamaktadır.",
            "evidence_ids": ["EV-01"],
            "passage_scope_caveat": "Single passage only.",
        }],
    }
    hyd = hydrate_prior_art_citations(raw_ok, ev_bundle)
    assert hyd.quotes_verified_exact_count == 1
    ref0 = hyd.hydrated_prior_art_references[0]
    assert ref0["quote"] == ev.original_text[ref0["quote_start_char"] : ref0["quote_end_char"]]
    assert ref0["chunk_id"] == ev.chunk_id
    assert ref0["verified_source_url"] == ev.verified_source_url

    # Invalid span ID MUST fail-closed (never silently dropped or replaced!)
    raw_bad = copy.deepcopy(raw_ok)
    raw_bad["prior_art_analyses"][0]["quote_span_id"] = "EV-01#S99"
    hyd_bad = hydrate_prior_art_citations(raw_bad, ev_bundle)
    assert hyd_bad.quotes_verified_exact_count == 0
    assert any(i["code"] == "INVALID_QUOTE_SPAN_ID" for i in hyd_bad.issues)
    assert hyd_bad.hydrated_prior_art_references[0]["quote"].startswith("[INVALID_SPAN_ID:")


def test_gate2_whole_patent_absence_overclaim_and_rag_zero_cited_block() -> None:
    ev = _make_evidence_bundle()
    # Exact R03 live defect: trailing '(Single passage only.)' must NOT mask whole-patent absence claim!
    bad_abs_draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve sulama vanası içeren sistem.",
        prior_lim_stmt="Verilen patentlerde toprak nem ölçümü yoktur; sadece atmosfer basıncını okuyan bir sensöre yer verilmiştir. (Single passage only.)",
        ev_bundle=ev,
    )
    ver_abs = verify_patent_draft(bad_abs_draft, ev, "sulama")
    assert ver_abs.whole_patent_absence_flags_count >= 1
    assert ver_abs.export_as_clean_draft_allowed is False
    assert ver_abs.overall_status == "UNSUPPORTED"
    assert any(i.code == "WHOLE_PATENT_ABSENCE_OVERCLAIM" for i in ver_abs.issues)

    # Proper passage-scoped statement PASSES
    good_abs_draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve sulama vanası içeren sistem.",
        prior_lim_stmt="İncelenen EV-01 pasajında toprak nem ölçümü belirtilmemektedir. (Single passage only.)",
        ev_bundle=ev,
    )
    ver_ok = verify_patent_draft(good_abs_draft, ev, "sulama")
    assert ver_ok.whole_patent_absence_flags_count == 0
    assert ver_ok.export_as_clean_draft_allowed is True

    # Ungrounded superiority claim blocked
    sup_draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve sulama vanası içeren sistem.",
        overview_text="Bu sistem tüm önceki teknikten üstündür ve kesin çözüm sunar.",
        ev_bundle=ev,
    )
    ver_sup = verify_patent_draft(sup_draft, ev, "sulama")
    assert ver_sup.export_as_clean_draft_allowed is False
    assert any(i.code == "UNGROUNDED_SUPERIORITY_CLAIM" for i in ver_sup.issues)

    # Zero-cited RAG draft NEVER passes as VERIFIED_MECHANICAL
    empty_ev = _make_evidence_bundle(abstention=True)
    zero_ref_draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve sulama vanası içeren sistem.",
        ev_bundle=empty_ev,
        mode="RAG",
    )
    ver_zero = verify_patent_draft(zero_ref_draft, empty_ev, "sulama")
    assert ver_zero.overall_status == "INSUFFICIENT_EVIDENCE"
    assert ver_zero.export_as_clean_draft_allowed is False


# ---------------------------------------------------------------------------
# GATE-3: Domain-Agnostic Relevance V2 Across All 7 Domains + Anti-Inflation
# ---------------------------------------------------------------------------

def test_gate3_rejects_foreign_domain_patents_on_irrigation_and_top10_inflation() -> None:
    prof = extract_query_technical_profile(
        "Barometric-Compensated Soil Moisture Flow Control Center with Ground Stake outdoor irrigation soil moisture probe valve",
        structured_en={
            "title_en": "Barometric-Compensated Soil Moisture Flow Control Center with Ground Stake",
            "components_en": {"UF-01": "soil moisture sensor", "UF-02": "barometric sensor", "UF-03": "irrigation valve"},
            "problem_en": "Outdoor irrigation misreads soil moisture during rapid atmospheric pressure shifts.",
            "solution_en": "Barometric sensor and soil moisture probe regulate irrigation valves.",
        },
        use_prf_cpc=False,
    )
    # Positive irrigation hit
    pos = score_evidence_candidate(
        prof, publication_number="US20170208755A1",
        official_title="FLOW CONTROL CENTER",
        passage_text="A flow control center includes a barometric sensor, ball valve assembly, and soil moisture sensor for irrigation control.",
        section_type="DESCRIPTION", chunk_id="C1", patent_cpcs=["A01G25/16"], bm25_score=15.0,
    )
    assert pos.accepted is True

    # Negative foreign-domain hits that MUST be rejected domain-agnostically
    for pub, title, text in [
        ("US20160196758A1", "HUMAN PERFORMANCE OPTIMIZATION AND TRAINING METHODS AND SYSTEMS",
         "An environmental sensor module, a personal sensor module, a performance plan module, and an input device."),
        ("US20160196185A1", "EXERCISE HISTORY INFORMATION MANAGING METHOD",
         "An exercise history managing method recording atmospheric pressure shifts and user performance."),
        ("US20160128637A1", "EARBUD WITH BIOMETRIC SENSING",
         "An earbud housing placed inside an ear canal having tympanic temperature sensing and acoustic aperture."),
        ("US20160164120A1", "ELECTROCHEMICAL CELL WITH PRESSURE VENT",
         "A lithium-ion electrochemical cell comprising cathode, anode, electrolyte, and pressure valve."),
    ]:
        neg = score_evidence_candidate(
            prof, publication_number=pub, official_title=title,
            passage_text=text, section_type="CLAIMS", chunk_id="C_NEG", patent_cpcs=[], bm25_score=12.0,
        )
        assert neg.accepted is False, f"{pub} ({title}) should be REJECTED, got score={neg.composite_relevance_score} reasons={neg.rejection_reasons}"

    # Passage-level check prevents unrelated Claim 17 riding on title!
    unrelated_pass = score_passage_level_relevance(
        prof, publication_number="US20170208755A1", official_title="FLOW CONTROL CENTER",
        passage_text="An environmental sensor module, a personal sensor module, and a performance plan module.",
        section_type="CLAIMS", chunk_id="C17", patent_cpcs=[], bm25_score=5.0,
    )
    assert unrelated_pass.accepted is False

    # Top-10 normalization anti-inflation: sparse query with 10 generic-only hits -> ALL rejected!
    sparse_prof = extract_query_technical_profile("novel cryogenic superconductor coil magnet", use_prf_cpc=False)
    for i in range(10):
        weak = score_evidence_candidate(
            sparse_prof, publication_number=f"US2016000000{i}A1",
            official_title="GENERAL SENSOR SYSTEM AND CONTROL METHOD",
            passage_text="A system comprising a sensor, battery, valve, controller, and wireless module.",
            section_type="DESCRIPTION", chunk_id=f"W{i}", patent_cpcs=[], bm25_score=1.0 + i * 0.1,
        )
        assert weak.accepted is False


@pytest.mark.parametrize(
    "domain_id,q_en,pos_title,pos_text,neg_title,neg_text",
    [
        ("DOMAIN_01", "drip irrigation soil moisture tensiometer rain cutoff valve",
         "SOIL MOISTURE IRRIGATION CONTROLLER", "A drip irrigation valve uses a tensiometer to measure soil moisture.",
         "HUMAN PERFORMANCE TRAINING METHOD", "A personal workout tracker records exercise history and performance plan."),
        ("DOMAIN_02", "lithium battery pack isolation monitor shunt current pre-charge relay",
         "BATTERY PACK ISOLATION FAULT MONITOR", "A shunt current sensor monitors lithium-ion battery pack isolation with a relay.",
         "DRIP IRRIGATION MANIFOLD", "An orchard root-zone drip irrigation valve measures soil moisture."),
        ("DOMAIN_03", "wrist optical pulse waveform sensor accelerometer motion compensation",
         "OPTICAL PULSE WAVEFORM MONITOR", "A wearable photoplethysmography optical pulse sensor uses accelerometer motion filtering.",
         "DISTRIBUTED KEY-VALUE DATABASE", "A distributed key-value store performs write-ahead log quorum replication."),
        ("DOMAIN_04", "conveyor line-scan inspection camera defect segmentation pneumatic reject",
         "CONVEYOR OPTICAL DEFECT INSPECTION", "A line-scan camera performs defect segmentation on a conveyor for pneumatic rejection.",
         "MICROFLUIDIC ASSAY CARTRIDGE", "A lab-on-chip microfluidic cartridge routes reagent samples for fluorescence assay."),
        ("DOMAIN_05", "distributed key-value storage write-ahead log quorum failover backpressure",
         "DISTRIBUTED LOG QUORUM STORAGE", "A distributed key-value node tracks write-ahead log quorum consensus for failover.",
         "ROBOTIC GRIPPER WRIST", "An articulated robotic gripper wrist uses tactile force pads for grasping."),
        ("DOMAIN_06", "robotic gripper wrist capacitive force pad joint torque limiter servo",
         "ROBOTIC GRIPPER FORCE CONTROL", "A capacitive force pad on a robotic gripper wrist limits servo joint torque.",
         "SOIL MOISTURE IRRIGATION VALVE", "A soil moisture probe controls greenhouse drip irrigation valves."),
        ("DOMAIN_07", "microfluidic optical assay cartridge LED cuvette photodiode absorbance",
         "MICROFLUIDIC OPTICAL ASSAY CARTRIDGE", "A microfluidic cartridge directs LED light through a cuvette to a photodiode for assay readout.",
         "HEADSET EARBUD AUDIO SYSTEM", "An in-ear earbud speaker features an acoustic aperture for noise cancelling."),
    ],
)
def test_gate3_positive_and_negative_across_all_7_domains(
    domain_id: str, q_en: str, pos_title: str, pos_text: str, neg_title: str, neg_text: str
) -> None:
    prof = extract_query_technical_profile(q_en, use_prf_cpc=False)
    pos = score_evidence_candidate(
        prof, publication_number="USPOS1", official_title=pos_title,
        passage_text=pos_text, section_type="DESCRIPTION", chunk_id="P1", patent_cpcs=[], bm25_score=10.0,
    )
    neg = score_evidence_candidate(
        prof, publication_number="USNEG1", official_title=neg_title,
        passage_text=neg_text, section_type="DESCRIPTION", chunk_id="N1", patent_cpcs=[], bm25_score=9.0,
    )
    assert pos.accepted is True, f"{domain_id} POS failed: {pos.rejection_reasons}"
    assert neg.accepted is False, f"{domain_id} NEG unexpectedly accepted: {neg.composite_relevance_score}"


# ---------------------------------------------------------------------------
# GATE-4: Canonical R04F_14 Equivalence, Zero Overlap & Bounded Polish
# ---------------------------------------------------------------------------

def test_gate4_r04_canonical_equivalence_and_zero_overlap() -> None:
    eq = validate_canonical_tr_en_equivalence()
    assert eq["valid"] is True, eq["errors"]
    assert eq["independent_inventions_count"] == 7
    assert eq["total_scenarios_count"] == 14
    assert len(eq["domains_covered"]) == 7

    r03_titles = {s["title"].strip().lower() for s in FROZEN_EVAL_SCENARIOS_R03}
    r04_titles = {s["title"].strip().lower() for s in FROZEN_EVAL_SCENARIOS_R04}
    assert r03_titles.isdisjoint(r04_titles)


def test_gate4_bounded_polish_fixes_topuram_toplak_with_invariants() -> None:
    inv = {
        "title": "Barometrik Telafili Toprak Kazıklı Akış Kontrol Merkezi",
        "technical_problem": "Gömülü şebeke kablosu olmadan basınç telafisi yapılır.",
        "proposed_solution": "45 kPa altında vana açılır.",
        "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "sulama vanası"],
        "working_steps": "1. Gömülü şebeke kablosu olmadan ölç. 2. 45 kPa altında aç.",
    }
    reg = build_user_disclosure_registry(inv)
    ev = _make_evidence_bundle()
    draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve toplak kazığı gövdesi içeren, 45 kPa altında çalışan sistem.",
        overview_text="Bu topuram kazıklı sistem 45 kPa altında çalışır.",
        comps=[
            {"name": "toprak nem sensörü", "role": "Nem ölçer.", "origin": "USER_DISCLOSED"},
            {"name": "barometrik sensör", "role": "Basınç ölçer.", "origin": "USER_DISCLOSED"},
            {"name": "toplak kazığı gövdesi", "role": "Prob taşır.", "origin": "USER_DISCLOSED"},
            {"name": "sulama vanası", "role": "Akışı yönetir.", "origin": "USER_DISCLOSED"},
        ],
        ev_bundle=ev,
    )
    polished, rep = apply_bounded_terminology_polish(draft, reg)
    assert rep.applied is True and rep.reverted is False
    assert "toprak" in polished["section_3_detailed_description"]["overview"].lower()
    assert "topuram" not in polished["section_3_detailed_description"]["overview"].lower()
    assert "toplak" not in polished["section_3_detailed_description"]["components"][2]["name"].lower()
    assert polished["section_2_background_and_problem"] == draft["section_2_background_and_problem"]
    assert polished["section_4_draft_claims"]["dependent_claims"][0]["depends_on_claim"] == 1


def test_gate4_acronyms_and_quotes_not_flagged_as_language_mixing() -> None:
    ev = _make_evidence_bundle()
    draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve sulama vanası içeren, BLE ve TDR ile 45 kPa altında 8 mW güçle çalışan sistem.",
        overview_text="BMS, LED ve I/O arayüzlü sistem 50 ms içinde yanıt verir.",
        ev_bundle=ev,
        lang="tr",
    )
    ver = verify_patent_draft(draft, ev, "BLE TDR BMS LED I/O 45 kPa 8 mW 50 ms")
    assert ver.language_mixing_flags_count == 0


# ---------------------------------------------------------------------------
# GATE-5/7: All 6 Blocked Export Conditions Verified
# ---------------------------------------------------------------------------

def test_gate7_all_six_failure_conditions_block_clean_export() -> None:
    ev = _make_evidence_bundle()
    inv = {
        "title": "Test",
        "technical_problem": "Batarya olmadan çalışır.",
        "proposed_solution": "45 kPa altında vana açılır.",
        "components": ["toprak nem sensörü", "sulama vanası"],
        "working_steps": "1. Batarya olmadan ölç. 2. 45 kPa altında aç.",
    }
    reg = build_user_disclosure_registry(inv)

    # 1. Critical UC failure
    d_uc = _make_base_draft(claim1_text="Batarya ile çalışan ve 45 kPa üzerinde açılan sistem.", ev_bundle=ev)
    assert verify_patent_draft(d_uc, ev, "batarya", fact_registry=reg).export_as_clean_draft_allowed is False

    # 2. Invalid citation (bad quote offset)
    d_cit = _make_base_draft(claim1_text="Batarya olmadan 45 kPa altında açılan sistem.", ev_bundle=ev)
    d_cit["section_2_background_and_problem"]["prior_art_references"][0]["quote_start_char"] = 999
    assert verify_patent_draft(d_cit, ev, "batarya", fact_registry=reg).export_as_clean_draft_allowed is False

    # 3. Irrelevant/contaminated cross-domain injection
    d_cont = _make_base_draft(claim1_text="Kulak zarı üzerinden earbud ile 45 kPa altında batarya olmadan çalışan sistem.", ev_bundle=ev)
    assert verify_patent_draft(d_cont, ev, "sulama", fact_registry=reg).export_as_clean_draft_allowed is False

    # 4. Insufficient evidence
    empty_ev = _make_evidence_bundle(abstention=True)
    d_ins = _make_base_draft(claim1_text="Batarya olmadan 45 kPa altında açılan sistem.", ev_bundle=empty_ev, mode="RAG")
    assert verify_patent_draft(d_ins, empty_ev, "sulama", fact_registry=reg).export_as_clean_draft_allowed is False

    # 5. Truncated / malformed schema
    assert verify_patent_draft({"truncated": True}, ev, "sulama").export_as_clean_draft_allowed is False

    # 6. Invalid claim dependency
    d_clm = _make_base_draft(claim1_text="Batarya olmadan 45 kPa altında açılan sistem.", ev_bundle=ev)
    d_clm["section_4_draft_claims"]["dependent_claims"][0]["depends_on_claim"] = 99
    assert verify_patent_draft(d_clm, ev, "sulama", fact_registry=reg).export_as_clean_draft_allowed is False


# ---------------------------------------------------------------------------
# GATE-8: Blind Human Evaluation Form Strict Validator
# ---------------------------------------------------------------------------

def test_gate8_human_eval_validator_rejects_unconfirmed_and_ai() -> None:
    ok_row = {
        "human_relevance_0_1_2": "2",
        "evaluator_id": "MD_01",
        "evaluated_at_utc": "2026-12-26T10:00:00Z",
        "human_confirmed": "YES",
    }
    valid, errs = validate_human_eval_row(ok_row, form_type="relevance")
    assert valid is True and errs == []

    # Reject unconfirmed
    bad_unconf = {**ok_row, "human_confirmed": ""}
    valid2, errs2 = validate_human_eval_row(bad_unconf, form_type="relevance")
    assert valid2 is False and "NOT_HUMAN_CONFIRMED" in errs2

    # Reject AI evaluator
    bad_ai = {**ok_row, "evaluator_id": "AI_MODEL_gemini"}
    valid3, errs3 = validate_human_eval_row(bad_ai, form_type="relevance")
    assert valid3 is False and "NON_HUMAN_EVALUATOR_REJECTED" in errs3


# ---------------------------------------------------------------------------
# Post-Stage-1 Surgical Review Regression Tests (Catches 1, 2, 3)
# ---------------------------------------------------------------------------

def test_post_review_polisher_preserves_valid_root_stems() -> None:
    inv_tr = {
        "title": "Batarya İzleme",
        "technical_problem": "Arıza riski.",
        "proposed_solution": "Akım ölçülür.",
        "components": ["batarya kontaktörü", "paket kontrolörü"],
        "working_steps": "1. Kontrolör izler.",
    }
    reg_tr = build_user_disclosure_registry(inv_tr)
    draft_tr = _make_base_draft(
        claim1_text="Bir kontrolör ve kontaktör içeren sistem.",
        overview_text="Kontrolör üzerinden veri alınır.",
        comps=[
            {"name": "batarya kontaktörü", "role": "İletim.", "origin": "USER_DISCLOSED"},
            {"name": "paket kontrolörü", "role": "Yönetim.", "origin": "USER_DISCLOSED"},
        ],
        mode="LLM_ONLY",
    )
    _, rep_tr = apply_bounded_terminology_polish(draft_tr, reg_tr)
    assert rep_tr.edits_count == 0, f"Unexpected TR root-stem edits: {rep_tr.edits}"

    inv_en = {
        "title": "Distributed Index",
        "technical_problem": "Latency.",
        "proposed_solution": "Load balance.",
        "components": ["distributed index node", "load balancer"],
        "working_steps": "1. Distribute traffic and balance load.",
    }
    reg_en = build_user_disclosure_registry(inv_en)
    draft_en = _make_base_draft(
        claim1_text="A node configured to distribute writes and balance traffic.",
        overview_text="Systems distribute keys and balance load.",
        comps=[
            {"name": "distributed index node", "role": "Node.", "origin": "USER_DISCLOSED"},
            {"name": "load balancer", "role": "Balancer.", "origin": "USER_DISCLOSED"},
        ],
        mode="LLM_ONLY",
        lang="en",
    )
    _, rep_en = apply_bounded_terminology_polish(draft_en, reg_en)
    assert rep_en.edits_count == 0, f"Unexpected EN root-stem edits: {rep_en.edits}"


def test_post_review_problem_defect_negation_not_misread_as_constraint() -> None:
    s05 = next(s for s in FROZEN_EVAL_SCENARIOS_R03 if s["scenario_id"] == "R03F-S05-EN")
    reg = build_user_disclosure_registry(s05)
    uc_texts = [f.original_user_text.lower() for f in reg.constraint_features()]
    assert not any("backpressure" in t for t in uc_texts), f"Defect negation leaked into UC: {uc_texts}"
    assert any("80%" in t for t in uc_texts)
    assert any("plaintext" in t for t in uc_texts)


def test_post_review_bare_patent_absence_overclaim_blocked() -> None:
    ev = _make_evidence_bundle()
    draft = _make_base_draft(
        claim1_text="Toprak nem sensörü, barometrik sensör ve sulama vanası içeren sistem.",
        ev_bundle=ev,
    )
    draft["section_2_background_and_problem"]["prior_art_references"][0]["summary"] = (
        "Patent, barometrik sensöre atıfta bulunmaktadır. Ancak toprak nemine dair bilgi bulunmamaktadır."
    )
    ver = verify_patent_draft(draft, ev, "sulama")
    assert ver.whole_patent_absence_flags_count >= 1
    assert ver.export_as_clean_draft_allowed is False
    assert any(i.code == "WHOLE_PATENT_ABSENCE_OVERCLAIM" for i in ver.issues)
