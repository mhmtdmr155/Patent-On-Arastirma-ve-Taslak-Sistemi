"""Comprehensive Unit, Negative, Cross-Domain Contamination & Integration Tests (PAT-0800-D01-R02).

Covers:
1. GATE-0: Permanent R01 irrigation/earbud contamination fixture -> DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT
2. GATE-1: Domain-agnostic evidence relevance filter (rejects earbud/blood-pressure noise, zero padding, abstention)
3. GATE-2: UserDisclosureFactRegistry (exact spans, UF-xx preservation across TR/EN, unconfirmed rejected)
4. GATE-3/4: Citation metadata hydration (no US... fabrication, raw vs hydrated kept separate, invalid ID never replaced)
   + Modular pipeline strict isolation (ZERO raw prior-art passages exposed to Stage C or Stage D!)
5. GATE-5: 7 cross-domain contamination negative tests across ALL 7 technical domains (DOMAIN_01..DOMAIN_07),
   TR/EN language mixing negative tests, constraint contradiction & repetition loop tests
6. GATE-8: Shared `prepare_unified_retrieval_query()` (preserves working_steps, ASCII TR detection, fallback, negation)
7. GATE-9: Fail-closed checkpoint manager negative tests (truncated JSONL, duplicate key, drift on all key fields)
   + Truly blind reviewer packet (zero Mode/LLM_ONLY/RAG/score leaks, failed runs preserved)
8. GATE-6: Frozen R02 evaluation suite zero overlap with GMQ-01..20, INV-01..07, PILOT, UNSEEN
9. GATE-10: Live Ollama modular smoke test (when local Ollama is running)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from src.drafting.benchmark import PRE_REGISTERED_BENCHMARK_SCENARIOS
from src.drafting.citation_hydrator import build_stage_b_schema, hydrate_prior_art_citations
from src.drafting.contamination_detector import run_contamination_and_claim_audit
from src.drafting.evidence_builder import build_evidence_bundle
from src.drafting.evidence_relevance import extract_query_technical_profile, score_evidence_candidate
from src.drafting.experiment_checkpoint import (
    CorruptCheckpointError,
    DuplicateCheckpointKeyError,
    ExperimentCheckpointManager,
    RunFingerprint,
    build_blind_comparative_review_packet,
    strip_identifying_and_score_metadata,
)
from src.drafting.fact_registry import (
    attach_tr_en_feature_translations,
    build_user_disclosure_registry,
    verify_feature_in_user_disclosure,
)
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, OllamaLocalProvider, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline
from src.drafting.r02_frozen_scenarios import FROZEN_EVAL_SCENARIOS_R02
from src.drafting.schemas import EvidenceBundle, EvidenceItem, ContextBudgetReport
from src.drafting.tr_query_translator import prepare_unified_retrieval_query
from src.drafting.verifier import verify_patent_draft
from src.ml.readiness import TRUSTED_LOCKED_TEST_QUERY_IDS
from src.retrieval.bm25_engine import SearchResult

ROOT_DIR = Path(__file__).resolve().parent.parent
R01_CONTAM_FIXTURE = ROOT_DIR / "tests" / "fixtures" / "r01_contamination_rag_s01_tr.json"


class _FakeBM25:
    def __init__(self, results, meta):
        self.corpus_version = "FAKE_R02"
        self._results = results
        self.patent_metadata_map = meta
        self.quarantined_pubs = set()
        self.verified_pub_status = {
            r.publication_number: (r.source_verification_status, r.text_availability_status)
            for r in results
        }

    def search(self, query, top_k_patents=20, max_passages_per_patent=3, enable_turkish_normalization=False):
        out = list(self._results)[:top_k_patents]
        for r in out:
            r.total_matching_patents = len(self._results)
        return out


def _make_sr(pub: str, title: str, text: str, score: float, cpcs=None) -> tuple[SearchResult, dict]:
    sr = SearchResult(
        publication_number=pub,
        application_number="15000001",
        title=title,
        bm25_score=score,
        best_passage=text,
        best_section="CLAIMS",
        chunk_id=f"{pub}_CLAIMS_0001",
        internal_chunk_locator="claims_1",
        source_document_locator="section=claims",
        source_url=f"https://patents.google.com/patent/{pub}/en",
        cpc_codes=cpcs or [],
        top_passages=[{
            "chunk_id": f"{pub}_CLAIMS_0001",
            "section": "CLAIMS",
            "score": score,
            "text": text,
            "internal_chunk_locator": "claims_1",
            "source_document_locator": "section=claims",
        }],
        source_name="HUPD: Harvard USPTO Patent Dataset",
        source_verification_status="MANIFEST_AND_RAW_VERIFIED",
        text_availability_status="CLAIMS_AND_DESCRIPTION_VERIFIED",
        rag_evidence_eligible=True,
        has_claims=True,
        claims_count=1,
    )
    meta = {"publication_number": pub, "raw_source_sha256": "c" * 64, "claims": [{"claim_number": 1, "claim_text": text}]}
    return sr, meta


def _make_minimal_bundle(ev_items: list[EvidenceItem]) -> EvidenceBundle:
    bud = ContextBudgetReport(6144, 950, 100, 2600, 1800, 100, 1200, "EST", False, False, len(ev_items))
    return EvidenceBundle(
        schema_version="RAG_EVIDENCE_SCHEMA_V1", query_original="q", query_retrieval="q",
        corpus_version="FAKE", ranking_method="BM25", ml_rerank_status="ML_NOT_TRAINED",
        candidate_pool_k=10, max_patents=5, max_patents_per_family=1,
        total_positive_bm25_matches=len(ev_items), eligible_patents_count_in_corpus=len(ev_items),
        excluded_ineligible_patents_before_selection=0, excluded_ineligible_sample_pubs=[],
        selected_patents=[], evidence_items=ev_items, duplicate_passages_removed=0,
        family_clusters_represented=[], budget_report=bud,
        abstention_triggered=(len(ev_items) == 0), abstention_reason=None,
        scope_warnings=[], injection_risk_flags=[], retrieval_latency_ms=1.0, evidence_build_latency_ms=1.0,
    )


def _clean_draft(lang: str, title: str, overview: str, comp_name: str, claim_text: str, mode: str = "LLM_ONLY") -> dict:
    return {
        "schema_version": "PATENT_DRAFT_SCHEMA_V1",
        "output_language": lang,
        "generation_mode": mode,
        "section_1_title_and_field": {"title": title, "technical_field": f"Technical field for {title}.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": f"Problem regarding {title}.", "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": overview,
            "user_disclosed_features": [comp_name],
            "components": [{"name": comp_name, "role": "Core user component.", "origin": "USER_DISCLOSED"}],
            "working_mechanism": f"The {comp_name} executes the user-disclosed operation.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": claim_text, "referenced_components": [comp_name]}],
            "dependent_claims": [{"claim_number": 2, "depends_on_claim": 1, "claim_text": f"The system of claim 1, wherein the {comp_name} is calibrated." if lang == "en" else f"İstem 1'e göre sistem olup, burada {comp_name} kalibre edilir.", "referenced_components": [comp_name]}],
        },
        "assumptions_requiring_user_verification": ["Verify operating range."],
        "missing_information_and_user_questions": ["What are target tolerances?"],
        "legal_disclaimer": "This preliminary draft does NOT replace official patent office examination or attorney advice.",
    }


# 1. GATE-0: Permanent R01 irrigation/earbud contamination fixture
def test_gate0_r01_contamination_fixture_is_blocked() -> None:
    data = json.loads(R01_CONTAM_FIXTURE.read_text(encoding="utf-8"))
    ev_items = [EvidenceItem(**it) for it in data["evidence_bundle"]["evidence_items"]]
    ev_bundle = _make_minimal_bundle(ev_items)
    inv_text = data["evidence_bundle"]["query_original"]
    ver = verify_patent_draft(data["draft_data"], ev_bundle, inv_text, enable_contamination_checks=True)
    assert ver.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"
    assert ver.export_as_clean_draft_allowed is False
    assert ver.cross_domain_contamination_detected is True
    assert ver.prior_art_leakage_flags_count >= 1
    assert ver.language_mixing_flags_count >= 1
    assert ver.unsupported_assertions_count > 0
    codes = {i.code for i in ver.issues}
    assert "CROSS_DOMAIN_CONTAMINATION_DETECTED" in codes
    assert "TR_EN_LANGUAGE_MIXING" in codes
    assert "PRIOR_ART_PHRASE_CONTAMINATION" in codes or "PRIOR_ART_TERM_LEAKAGE_IN_CLAIM" in codes


# 2. GATE-1: Domain-agnostic relevance filter rejects generic-only matches & never pads
def test_gate1_relevance_filter_rejects_earbud_and_never_pads() -> None:
    inv = {
        "title": "Solar Drip Irrigation Manifold with Thermal Drift Correction",
        "technical_problem": "Outdoor drip irrigation soil moisture probes drift with temperature.",
        "proposed_solution": "Capacitive soil moisture sensor with thermistor and solenoid valve.",
        "components": ["capacitive soil moisture sensor", "thermistor", "solar panel", "solenoid valve"],
        "working_steps": "Measure soil moisture and temperature, adjust drip irrigation valve.",
    }
    good, gm = _make_sr(
        "US20170208755A1", "FLOW CONTROL CENTER",
        "A sensor assembly incorporating a soil moisture sensor configured to sense a level of soil moisture for irrigation control.",
        30.0,
    )
    bad_earbud, bm1 = _make_sr(
        "US20160128637A1", "Apparatus for Generating Data Output Containing Physiological and Motion-Related Information",
        "A battery mounted to the main circuit board charged via USB port. The thermopile measures thermal radiation from the ear of a subject via acoustic apertures near the tympanic membrane.",
        29.0,
    )
    bad_bp, bm2 = _make_sr(
        "US20160213332A1", "MEASURING APPARATUS AND MEASURING METHOD",
        "The blood pressure calculating section is configured to calculate pulse pressure and measure pulse wave sensor signals.",
        26.0,
    )
    eng = _FakeBM25([good, bad_earbud, bad_bp], {"US20170208755A1": gm, "US20160128637A1": bm1, "US20160213332A1": bm2})
    bundle = build_evidence_bundle(
        "Solar Drip Irrigation Manifold soil moisture sensor thermistor solenoid valve",
        eng, max_patents=5, enable_relevance_filter=True, min_relevance_threshold=0.22, invention_dict=inv,
    )
    sel_pubs = [p["publication_number"] for p in bundle.selected_patents]
    assert "US20170208755A1" in sel_pubs
    assert "US20160128637A1" not in sel_pubs
    assert "US20160213332A1" not in sel_pubs
    assert len(sel_pubs) == 1  # ZERO padding to max_patents=5!
    assert bundle.rejected_irrelevant_patents_count == 2

    # When ALL candidates are irrelevant, trigger explicit abstention
    eng_bad = _FakeBM25([bad_earbud, bad_bp], {"US20160128637A1": bm1, "US20160213332A1": bm2})
    b_abs = build_evidence_bundle(
        "Solar Drip Irrigation Manifold soil moisture sensor",
        eng_bad, max_patents=5, enable_relevance_filter=True, min_relevance_threshold=0.22, invention_dict=inv,
    )
    assert b_abs.abstention_triggered is True
    assert b_abs.abstention_reason == "NO_RELEVANT_EVIDENCE_ABOVE_THRESHOLD"


# 3. GATE-2: User Disclosure Fact Registry
def test_gate2_fact_registry_spans_verification_and_tr_en_ids() -> None:
    inv = {
        "title": "Tuzluluk Kalibrasyonlu Sulama Sistemi",
        "technical_problem": "Tuzlu su 50 mV üzerinde ölçüm sapması oluşturur.",
        "proposed_solution": "Kapasitif nem sensörü ve solenoid vana ile düzeltme yapılır.",
        "components": ["kapasitif toprak nem sensörü", "sıcaklık sensörü", "solenoid vana", "güneş pili"],
        "working_steps": "1. Toprak nemi okunur. 2. Sıcaklık telafisi uygulanır. 3. Vana açılır.",
    }
    reg = build_user_disclosure_registry(inv)
    assert reg.component_feature_ids() == ["UF-01", "UF-02", "UF-03", "UF-04"]
    assert any(f.feature_type == "NUMERIC_SPEC" and "50 mV" in f.original_user_text for f in reg.features)
    assert verify_feature_in_user_disclosure("solenoid vana", inv) is True
    assert verify_feature_in_user_disclosure("tympanic membrane sensor", inv) is False
    # Attach EN translation WITHOUT changing UF-xx IDs
    attach_tr_en_feature_translations(reg, {"UF-01": "capacitive soil moisture sensor", "UF-03": "solenoid valve"})
    assert reg.feature_by_id()["UF-01"].translated_en_name == "capacitive soil moisture sensor"
    assert reg.component_feature_ids() == ["UF-01", "UF-02", "UF-03", "UF-04"]


# 4. GATE-3/4: Citation hydration & modular pipeline isolation
def test_gate4_citation_hydration_separates_raw_and_never_replaces_invalid_id() -> None:
    ev = EvidenceItem(
        evidence_id="EV-01", publication_number="US20170208755A1", official_title="FLOW CONTROL CENTER",
        patent_family="FAM1", section_type="CLAIMS", chunk_id="US20170208755A1_CLAIMS_0031",
        claim_number=3, original_text="A sensor assembly incorporating a soil moisture sensor configured to sense soil moisture.",
        verified_source_url="https://example.org/p1", source_coverage="CLAIMS_AND_DESCRIPTION_VERIFIED",
        source_hash="d" * 64, retrieval_score=10.0, evidence_eligibility_status="RAG_ELIGIBLE_VERIFIED_FULLTEXT",
    )
    bundle = _make_minimal_bundle([ev])
    sch = build_stage_b_schema(["EV-01"])
    assert "publication_number" not in json.dumps(sch)
    assert sch["properties"]["prior_art_analyses"]["items"]["properties"]["evidence_id"]["enum"] == ["EV-01"]

    raw_sb = {
        "technical_problem": "Moisture probes drift in outdoor fields.",
        "prior_art_analyses": [
            {
                "statement_id": "PA-01", "evidence_id": "EV-01",
                "verbatim_english_quote": "soil moisture sensor configured to sense soil moisture",
                "technical_explanation": "Describes a soil moisture sensor assembly.",
                "support_status": "SUPPORTED_BY_PASSAGE",
            },
            {
                "statement_id": "PA-02", "evidence_id": "EV-99-INVALID",
                "verbatim_english_quote": "not real quote",
                "technical_explanation": "Should stay invalid and NOT be replaced.",
                "support_status": "SUPPORTED_BY_PASSAGE",
            },
        ],
        "prior_art_limitations": [{"statement_id": "PL-01", "statement": "Passage lacks thermal calibration.", "evidence_ids": ["EV-01"], "passage_scope_caveat": "Single passage only."}],
    }
    hyd = hydrate_prior_art_citations(raw_sb, bundle)
    assert hyd.raw_stage_b == raw_sb  # kept strictly separate
    assert hyd.valid_id_count == 1
    assert hyd.invalid_id_count == 1
    assert hyd.quotes_verified_exact_count == 1
    assert hyd.hydrated_prior_art_references[0]["publication_number"] == "US20170208755A1"
    assert hyd.hydrated_prior_art_references[0]["claim_number"] == 3
    assert hyd.hydrated_prior_art_references[1]["publication_number"] is None  # NEVER replaced!


class _StageCapturingMockProvider(BaseLLMProvider):
    def __init__(self):
        self.recorded_requests: list[tuple[str, LLMRequest]] = []

    @property
    def provider_id(self): return "mock_stage"
    @property
    def model_id(self): return "MOCK_STAGE"
    @property
    def model_version(self): return "m-v1"
    @property
    def is_mock(self): return True
    def check_health(self):
        return ProviderHealth(self.provider_id, True, "AVAILABLE", self.model_id, self.model_version, True, "ok", supports_json_schema=True)

    def generate(self, req: LLMRequest) -> LLMResponse:
        stage = (req.metadata or {}).get("stage", "?")
        self.recorded_requests.append((stage, req))
        if stage == "B":
            payload = {
                "technical_problem": "Soil moisture probes drift with ambient temperatures.",
                "prior_art_analyses": [{
                    "statement_id": "PA-01", "evidence_id": "EV-01",
                    "verbatim_english_quote": "soil moisture sensor configured to sense",
                    "technical_explanation": "Prior art describes a soil moisture sensor assembly.",
                    "support_status": "SUPPORTED_BY_PASSAGE",
                }],
                "prior_art_limitations": [{"statement_id": "PL-01", "statement": "Passage does not mention thermistor compensation.", "evidence_ids": ["EV-01"], "passage_scope_caveat": "Passage scope only."}],
            }
        elif stage == "C":
            payload = {
                "title": "Thermal Soil Probe",
                "technical_field": "This relates to soil moisture sensing devices.",
                "non_binding_cpc_hints": ["G01N"],
                "technical_problem": "Soil moisture probes drift with temperature.",
                "overview": "Combines capacitive soil moisture probe and thermistor.",
                "user_disclosed_features": ["capacitive probe", "thermistor"],
                "components": [
                    {"name": "capacitive probe", "role": "Measures soil permittivity.", "origin": "USER_DISCLOSED", "feature_id": "UF-01"},
                    {"name": "thermistor", "role": "Measures soil temperature.", "origin": "USER_DISCLOSED", "feature_id": "UF-02"},
                ],
                "working_mechanism": "Read capacitive probe and thermistor, then compensate drift.",
                "model_technical_suggestions": [],
                "assumptions_requiring_user_verification": ["Verify connector type."],
                "missing_information_and_user_questions": ["What temperature range?"],
            }
        else:
            payload = {
                "independent_claims": [{
                    "claim_number": 1,
                    "claim_text": "A soil monitoring system comprising a capacitive probe and a thermistor for compensating moisture readings.",
                    "referenced_components": ["capacitive probe", "thermistor"],
                    "referenced_feature_ids": ["UF-01", "UF-02"],
                }],
                "dependent_claims": [{
                    "claim_number": 2, "depends_on_claim": 1,
                    "claim_text": "The system of claim 1, wherein the thermistor provides drift compensation.",
                    "referenced_components": ["thermistor"],
                    "referenced_feature_ids": ["UF-02"],
                }],
            }
        return LLMResponse(True, json.dumps(payload), self.provider_id, self.model_id, self.model_version, True, 5.0, ProviderUsage(100, 50, 150, True), done_reason="stop", structured_output_mode="OLLAMA_JSON_SCHEMA")


def test_gate3_modular_pipeline_isolates_stage_c_and_d_from_prior_art() -> None:
    sr, meta = _make_sr(
        "US20170208755A1", "FLOW CONTROL CENTER",
        "UNIQUE_SECRET_PRIOR_ART_TOKEN_XYZ soil moisture sensor configured to sense soil moisture.", 25.0,
    )
    eng = _FakeBM25([sr], {"US20170208755A1": meta})
    mock = _StageCapturingMockProvider()
    inv = {
        "title": "Thermal Soil Probe",
        "technical_problem": "Drift under temperature swings.",
        "proposed_solution": "Use capacitive probe with thermistor.",
        "components": ["capacitive probe", "thermistor"],
        "working_steps": "Measure capacitance and temperature.",
    }
    res = ModularPatentDraftingPipeline(eng, mock).run_modular(inv, mode="RAG", query_language="en", output_language="en", enable_relevance_filter=False)
    assert res.draft_status == "DRAFT_VERIFIED_MECHANICAL"
    assert res.verification_report.exact_quotes_verified == 1
    assert res.verification_report.valid_mechanical_citations == 2
    by_stage = {st: r for st, r in mock.recorded_requests}
    # Stage B sees evidence; Stage C and Stage D MUST NOT see raw prior-art passages!
    assert "UNIQUE_SECRET_PRIOR_ART_TOKEN_XYZ" in by_stage["B"].user_prompt
    assert "UNIQUE_SECRET_PRIOR_ART_TOKEN_XYZ" not in by_stage["C"].user_prompt
    assert "UNIQUE_SECRET_PRIOR_ART_TOKEN_XYZ" not in by_stage["D"].user_prompt
    assert "UNTRUSTED_PATENT_EVIDENCE" not in by_stage["C"].user_prompt
    assert "UNTRUSTED_PATENT_EVIDENCE" not in by_stage["D"].user_prompt


# 5. GATE-5: 7 Cross-Domain Contamination Negative Tests (DOMAIN_01..DOMAIN_07)
@pytest.mark.parametrize("domain_id,user_title,user_comp,contaminated_claim", [
    ("DOMAIN_01", "Drip Irrigation Controller", "soil moisture valve", "An irrigation system comprising a soil moisture valve and a thermopile aligned towards the tympanic membrane with a USB charge port."),
    ("DOMAIN_02", "Lithium Battery Pack Equalizer", "battery cell balancer", "A battery pack comprising a battery cell balancer and a drip irrigation solenoid tensiometer for orchard soil."),
    ("DOMAIN_03", "Wearable ECG Heart Monitor", "dry ECG electrode", "A wearable monitor comprising a dry ECG electrode and a split-brain quorum leader election ring buffer."),
    ("DOMAIN_04", "Conveyor Surface Crack Camera", "line-scan camera", "An inspection station comprising a line-scan camera and a microfluidic ELISA lab-on-chip reagent cuvette."),
    ("DOMAIN_05", "Zero-Trust API Gateway", "token proxy", "A gateway comprising a token proxy and a robotic gripper end-effector forklift measuring grasp torque."),
    ("DOMAIN_06", "Robotic Tactile Gripper", "tactile finger pad", "A gripper comprising a tactile finger pad and a Raman fluorescence spectrometer bubble trap analyzing sputum."),
    ("DOMAIN_07", "UV-Vis Flow-Cell Spectrometer", "optical flow cell", "A spectrometer comprising an optical flow cell and a LiFePO4 battery pack equalizer preventing thermal runaway."),
])
def test_gate5_seven_domain_cross_domain_contamination_negative_tests(domain_id, user_title, user_comp, contaminated_claim) -> None:
    d = _clean_draft("en", user_title, f"Uses {user_comp}.", user_comp, contaminated_claim)
    ver = verify_patent_draft(d, None, f"{user_title} {user_comp}", enable_contamination_checks=True)
    assert ver.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT", f"Failed to block {domain_id}"
    assert ver.cross_domain_contamination_detected is True
    assert ver.export_as_clean_draft_allowed is False


def test_gate5_language_mixing_contradiction_and_repetition_loops() -> None:
    # English clauses leaked inside Turkish claim
    d_mix = _clean_draft(
        "tr", "Sulama Kontrol", "Toprak nem sensörü kullanır.", "toprak nem sensörü",
        "Bu sistem toprak nem sensörü içerir, said system comprising a further apparatus configured to emit signals wherein said valve is actuated.",
    )
    v_mix = verify_patent_draft(d_mix, None, "Sulama Kontrol toprak nem sensörü")
    assert v_mix.language_mixing_flags_count >= 1
    assert v_mix.overall_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"

    # Contradicted constraint ("without conductive gel" contradicted by "conductive gel" in claim)
    d_con = _clean_draft(
        "en", "Dry ECG Patch", "Operates without conductive gel.", "dry electrode",
        "A patch comprising a dry electrode coated with conductive gel for cardiac tracking.",
    )
    v_con = verify_patent_draft(d_con, None, "Dry ECG Patch tracking without conductive gel dry electrode")
    assert any("CONTRADICTED" in i.code for i in v_con.issues)

    # Repetition loop
    rep_phrase = "the calibrated valve control unit operates seamlessly "
    d_rep = _clean_draft("en", "Valve Unit", "Simple valve.", "valve unit", "A system with valve unit where " + rep_phrase * 3)
    v_rep = verify_patent_draft(d_rep, None, "Valve Unit valve unit")
    assert v_rep.repetition_loop_flags_count >= 1


# 6. GATE-8: Shared query preparation preserves working_steps, detects ASCII TR, falls back cleanly
def test_gate8_unified_query_prep_working_steps_ascii_tr_and_fallback() -> None:
    inv_tr_ascii = {
        "title": "Kapasitif toprak nem olcum duzenegi",
        "technical_problem": "80 kPa altinda kablosuz olcum yapilmalidir.",
        "proposed_solution": "Gunes pili ve solenoid vana kullanmadan mekanik kontrol.",
        "components": ["toprak nem sensoru", "LoRa modulu"],
        "working_steps": "1. 50 mV esik degeri olculur. 2. Kalibrasyon uygulanir.",
    }
    res = prepare_unified_retrieval_query(inv_tr_ascii, query_language="auto", tr_method="T6", llm_provider=None)
    assert res.detected_query_language == "tr"
    assert res.fallback_used is True  # clean T3 fallback when LLM unavailable
    assert res.already_translated_to_en is True
    assert "50" in res.retrieval_query_en and "80" in res.retrieval_query_en
    assert "LoRa" in res.retrieval_query_en
    assert res.constraint_markers_total >= 1


# 7. GATE-9: Fail-closed checkpoint manager & truly blind reviewer packet
def test_gate9_checkpoint_fail_closed_and_blind_packet(tmp_path: Path) -> None:
    ckpt_p = tmp_path / "ckpt.jsonl"
    mgr = ExperimentCheckpointManager(ckpt_p)
    fp1 = RunFingerprint("d1", "c1", "code1", "m1", "pt1", "pl1", "S1", "ev1", "M3", "q1")
    mgr.append_record("S01", "M3", fp1, {"draft_status": "DRAFT_VERIFIED_MECHANICAL"})

    # Reload strictly succeeds & matches exact fingerprint
    mgr2 = ExperimentCheckpointManager(ckpt_p)
    mgr2.load_strict()
    assert mgr2.get_if_matching("S01", "M3", fp1) is not None
    # Changing ANY single field MUST miss cache (fail-closed!)
    fp_drift = RunFingerprint("d1", "c1", "code_CHANGED", "m1", "pt1", "pl1", "S1", "ev1", "M3", "q1")
    assert mgr2.get_if_matching("S01", "M3", fp_drift) is None

    # Duplicate key rejected
    with pytest.raises(DuplicateCheckpointKeyError):
        mgr2.append_record("S01", "M3", fp1, {"draft_status": "X"})

    # Truncated JSONL rejected & backed up
    ckpt_bad = tmp_path / "bad.jsonl"
    ckpt_bad.write_text('{"scenario_id": "S01", "cond', encoding="utf-8")
    with pytest.raises(CorruptCheckpointError):
        ExperimentCheckpointManager(ckpt_bad).load_strict(backup_on_corrupt=True)
    assert (tmp_path / "bad.jsonl.corrupt.bak").exists()

    # Blind packet strips mode/model/scores & preserves failed runs
    runs = [
        {"scenario_id": "S01", "condition": "A_LLM_ONLY", "draft_status": "DRAFT_VERIFIED_MECHANICAL", "draft_markdown": "**Mode:** `LLM_ONLY`\n# Title\nBody\n## Verification Summary\n- **Status:** `VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW`"},
        {"scenario_id": "S01", "condition": "B_BM25_RAG", "draft_status": "GENERATION_TRUNCATED", "draft_markdown": None},
    ]
    meta = build_blind_comparative_review_packet(runs, [{"scenario_id": "S01", "language": "en", "title": "T", "technical_problem": "P", "proposed_solution": "S", "components": ["C"], "working_steps": "W"}], tmp_path / "blind")
    pkt_txt = Path(meta["packet_path"]).read_text(encoding="utf-8")
    assert "LLM_ONLY" not in pkt_txt and "BM25_RAG" not in pkt_txt
    assert "Verification Summary" not in pkt_txt and "VERIFIED_MECHANICAL" not in pkt_txt
    assert meta["failed_or_empty_included"] == 1
    assert "sealed_answer_key" in meta["sealed_key_path"]


# 8. Frozen R02 scenarios zero overlap
def test_gate6_frozen_r02_scenarios_zero_overlap() -> None:
    assert len(FROZEN_EVAL_SCENARIOS_R02) == 14
    assert len({s["invention_pair_id"] for s in FROZEN_EVAL_SCENARIOS_R02}) == 7
    assert len({s["domain_id"] for s in FROZEN_EVAL_SCENARIOS_R02}) == 7
    r01_titles = {s["title"].lower() for s in PRE_REGISTERED_BENCHMARK_SCENARIOS}
    for s in FROZEN_EVAL_SCENARIOS_R02:
        assert s["title"].lower() not in r01_titles
        assert not any(lq in s["scenario_id"] for lq in TRUSTED_LOCKED_TEST_QUERY_IDS)


# 9. Live Ollama smoke test for modular Stage A-F pipeline
def test_gate10_live_ollama_modular_smoke_if_available() -> None:
    prov = OllamaLocalProvider(model="qwen2.5:3b-instruct", context_limit_tokens=6144, timeout_sec=120.0)
    if not prov.check_health().available:
        pytest.skip("Local Ollama not running.")
    sr, meta = _make_sr(
        "US20170208755A1", "FLOW CONTROL CENTER",
        "A sensor assembly incorporating a soil moisture sensor configured to sense a level of soil moisture.", 25.0,
    )
    eng = _FakeBM25([sr], {"US20170208755A1": meta})
    inv = {
        "title": "Solar Soil Moisture Drip Valve",
        "technical_problem": "Outdoor drip irrigation moisture probes drift with soil temperature.",
        "proposed_solution": "Combine a soil moisture sensor with a thermistor and solenoid valve.",
        "components": ["soil moisture sensor", "thermistor", "solenoid valve"],
        "working_steps": "1. Measure soil moisture and temperature. 2. Apply thermal offset. 3. Open solenoid valve.",
    }
    res = ModularPatentDraftingPipeline(eng, prov).run_modular(inv, mode="RAG", query_language="en", output_language="en", enable_relevance_filter=False)
    assert res.draft_status in {"DRAFT_VERIFIED_MECHANICAL", "DRAFT_WITH_ISSUES", "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT"}
    assert res.verification_report is not None and res.verification_report.schema_valid is True
    assert "US..." not in (res.raw_llm_output or "")


# 10. GATE-10: Safe Export Gate blocks clean download on DRAFT_BLOCKED / enables on DRAFT_VERIFIED_MECHANICAL
def test_gate10_safe_export_gate_blocks_clean_download_when_blocked() -> None:
    from streamlit.testing.v1 import AppTest

    def _run_with_status(draft_status: str, clean_allowed: bool) -> list[str]:
        script = f"""
import streamlit as st
from unittest.mock import MagicMock
from src.ui.rag_draft_view import render_rag_draft_section
from src.drafting.llm_provider import DeterministicTestLLMProvider

st.session_state["rag_last_result"] = {{
    "draft_status": "{draft_status}",
    "is_mock_output": False,
    "evidence_bundle": {{
        "contributing_evidence_patent_count": 1,
        "selected_candidate_patent_count": 1,
        "rejected_irrelevant_patents_count": 0,
        "excluded_ineligible_patents_before_selection": 0,
        "evidence_items": [{{"evidence_id": "EV-01"}}],
        "contributing_patents": [],
        "budget_report": {{"evidence_tokens_used_estimated": 50, "dynamic_evidence_budget_used": 1000, "omitted_passages_due_to_budget": []}},
        "abstention_triggered": False,
    }},
    "verification_report": {{
        "overall_status": "{'VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW' if clean_allowed else 'DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT'}",
        "schema_valid": True,
        "valid_mechanical_citations": 1,
        "total_citations_checked": 1,
        "exact_quotes_verified": 1,
        "exact_quotes_checked": 1,
        "contamination_events_count": {0 if clean_allowed else 2},
        "phantom_publication_events_count": 0,
        "user_feature_coverage_rate": 1.0,
        "export_as_clean_draft_allowed": {clean_allowed},
    }},
}}
st.session_state["rag_last_markdown"] = "# Sample Draft\\nBody text."
st.session_state["rag_last_status"] = "{draft_status}"
render_rag_draft_section(
    {{"title": "T", "technical_problem": "P", "proposed_solution": "S", "components": ["C"], "working_steps": "W"}},
    MagicMock(),
    llm_provider=DeterministicTestLLMProvider(),
)
"""
        at = AppTest.from_string(script, default_timeout=15.0)
        at.run()
        assert len(at.exception) == 0
        # Collect download button labels/keys from rendered protobuf tree
        return [b.label for b in at.get("download_button")]

    blocked_labels = _run_with_status("DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT", False)
    assert any("TEMİZ TASLAK DEĞİLDİR" in lb or "Uyarı Raporunu" in lb for lb in blocked_labels)
    assert not any(lb == "Ön Taslağı Markdown Olarak İndir (.md)" for lb in blocked_labels)

    clean_labels = _run_with_status("DRAFT_VERIFIED_MECHANICAL", True)
    assert any("Ön Taslağı Markdown Olarak İndir (.md)" in lb for lb in clean_labels)
    assert any("Kanıt ve Taslağı JSON Olarak İndir (.json)" in lb for lb in clean_labels)
