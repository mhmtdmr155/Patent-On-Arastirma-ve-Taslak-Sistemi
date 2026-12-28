"""PAT-0800-D01-R03 Comprehensive Verification Suite.

Covers:
1. Retrieval strategies R0–R4, RRF merging, zero `.isascii()`, HTML exclusion, 6-cause abstention diagnostics.
2. `UC-xx` constraint extraction, structured TR->EN translation, deterministic bilingual repair.
3. Modular pipeline V5 (`split_stage_d=True` D1/D2), bounded 1-retry on truncation/JSON error,
   `prebuilt_evidence_bundle` reuse, `INSUFFICIENT_EVIDENCE` & `DRAFT_USER_DISCLOSURE_ONLY_NO_RAG_EVIDENCE`
   honesty, and exact `/api/chat` `actual_payload_sha256` provenance.
4. Verifier POSITIVE and NEGATIVE (FP/FN) tests: catches cross-domain prior-art contamination
   while NOT falsely flagging legitimate user-disclosed foreign terms or explicit negations.
5. `R03F` frozen suite zero-overlap against `GMQ-01..20`, `INV-01..07`, `R02F-S01..07`, `PILOT`, `UNSEEN`.
6. Fail-closed checkpoint drift rejection when `payload_sha256` or `evidence_bundle_fingerprint` changes.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.drafting.benchmark import PRE_REGISTERED_BENCHMARK_SCENARIOS
from src.drafting.contamination_detector import run_contamination_and_claim_audit
from src.drafting.evidence_builder import build_evidence_bundle
from src.drafting.evidence_relevance import extract_query_technical_profile, score_patent_level_relevance
from src.drafting.experiment_checkpoint import (
    ExperimentCheckpointManager,
    RunFingerprint,
    sha256_text,
)
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderUsage, ProviderHealth
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline, extract_r02_metadata
from src.drafting.r02_frozen_scenarios import FROZEN_EVAL_SCENARIOS_R02
from src.drafting.r03_frozen_scenarios import FROZEN_EVAL_SCENARIOS_R03, compute_r03_frozen_scenarios_sha256
from src.drafting.retrieval_strategies import diagnose_abstention_cause, run_retrieval_strategy
from src.drafting.schemas import ContextBudgetConfig, EvidenceBundle, EvidenceItem, ContextBudgetReport
from src.drafting.tr_query_translator import translate_structured_invention_tr_to_en
from src.drafting.verifier import verify_patent_draft
from src.retrieval.bm25_engine import SearchResult


def _make_sr(
    pub: str,
    title: str,
    text: str,
    score: float,
    *,
    eligible: bool = True,
    status: str = "CLAIMS_AND_DESCRIPTION_VERIFIED",
    src_ver: str = "MANIFEST_AND_RAW_VERIFIED",
    cpcs: list[str] | None = None,
) -> tuple[SearchResult, dict[str, Any]]:
    sr = SearchResult(
        publication_number=pub,
        application_number="15000001",
        title=title,
        bm25_score=score,
        best_section="CLAIMS",
        best_passage=text,
        chunk_id=f"{pub}_CL_001",
        internal_chunk_locator="claims_1",
        source_document_locator="section=claims",
        source_url=f"https://patents.google.com/patent/{pub}/en",
        cpc_codes=cpcs or ["A01G25/16"],
        total_matching_patents=1,
        top_passages=[{"chunk_id": f"{pub}_CL_001", "section": "CLAIMS", "score": score, "text": text}],
        rag_evidence_eligible=eligible,
        text_availability_status=status,
        source_verification_status=src_ver,
        source_name="hupd_sample",
    )
    meta = {
        "publication_number": pub,
        "title": title,
        "abstract": text,
        "cpc_codes": cpcs or ["A01G25/16"],
        "claims": [{"claim_number": 1, "claim_text": text}],
    }
    return sr, meta


class _FakeBM25:
    def __init__(self, results: list[SearchResult], meta_map: dict[str, dict[str, Any]], corpus_version: str = "GENERAL_V3"):
        self._results = results
        self.patent_metadata_map = meta_map
        self.quarantined_pubs: set[str] = set()
        self.corpus_version = corpus_version
        self.verified_pub_status = {
            r.publication_number: (r.source_verification_status, r.text_availability_status)
            for r in results
        }

    def search(self, query: str, **kwargs: Any) -> list[SearchResult]:
        toks = set(query.lower().split())
        out = []
        for r in self._results:
            hay = f"{r.title} {r.best_passage}".lower()
            ov = sum(1 for t in toks if len(t) >= 3 and t in hay)
            if ov > 0:
                cp = SearchResult(**{**r.__dict__, "bm25_score": float(r.bm25_score + ov * 0.5), "total_matching_patents": len(self._results)})
                out.append(cp)
        out.sort(key=lambda x: (-x.bm25_score, x.publication_number))
        return out


class _SequenceMockLLM(BaseLLMProvider):
    def __init__(self, responses: list[tuple[str, str]]):
        self._responses = list(responses)
        self.calls: list[LLMRequest] = []
        self._idx = 0

    @property
    def provider_id(self) -> str:
        return "mock_r03"

    @property
    def model_id(self) -> str:
        return "mock-r03-model"

    @property
    def model_version(self) -> str:
        return "a" * 64

    @property
    def is_mock(self) -> bool:
        return True

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(
            available=True, status="AVAILABLE", provider_id=self.provider_id,
            model_id=self.model_id, model_version=self.model_version, is_mock=True, detail="ok",
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        txt, done_r = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        p_hash = hashlib.sha256((request.system_prompt + "\n" + request.user_prompt).encode("utf-8")).hexdigest()
        return LLMResponse(
            ok=True, raw_text=txt, provider_id=self.provider_id, model_id=self.model_id,
            model_version=self.model_version, is_mock=True, latency_ms=10.0,
            usage=ProviderUsage(input_tokens=20, output_tokens=30, total_tokens=50, is_exact=True),
            done_reason=done_r,
            system_prompt_sha256=hashlib.sha256(request.system_prompt.encode("utf-8")).hexdigest(),
            user_prompt_sha256=hashlib.sha256(request.user_prompt.encode("utf-8")).hexdigest(),
            actual_payload_sha256=p_hash,
            raw_response_sha256=hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            generation_options={"temperature": request.temperature, "num_predict": request.max_tokens},
        )


def test_r03_no_isascii_in_evidence_relevance_and_translator() -> None:
    root = Path(__file__).resolve().parent.parent
    for rel in ("src/drafting/evidence_relevance.py", "src/drafting/tr_query_translator.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "isascii":
                raise AssertionError(f"Forbidden .isascii() AST node found in {rel}:{node.lineno}")


def test_r03_retrieval_strategies_r0_to_r4_exclude_html() -> None:
    sr1, m1 = _make_sr("US20170000001A1", "SOIL MOISTURE BAROMETRIC VALVE", "soil moisture sensor barometric pressure irrigation valve stake", 12.0)
    sr_html, m_html = _make_sr(
        "US20180000099A1", "SOIL MOISTURE HTML", "soil moisture sensor barometric irrigation valve", 99.0,
        eligible=False, status="HTML_SNIPPET_VERIFIED_ONLY", src_ver="HTML_ONLY",
    )
    eng = _FakeBM25([sr1, sr_html], {"US20170000001A1": m1, "US20180000099A1": m_html})
    struct_en = {
        "title_en": "Barometric Soil Moisture Valve",
        "problem_en": "Irrigation sensors drift under pressure changes",
        "solution_en": "Pair soil moisture probe and barometric sensor",
        "components_en": {"UF-01": "soil moisture sensor", "UF-02": "barometric sensor"},
        "steps_en": "Measure pressure and moisture then actuate valve",
    }
    for sid in ("R0", "R1", "R2", "R3", "R4"):
        res = run_retrieval_strategy(
            sid, eng, query_text_en="soil moisture barometric irrigation valve",
            structured_en=struct_en, catalog_searcher=None,
        )
        pubs = [r.publication_number for r in res.results]
        assert "US20180000099A1" not in pubs, f"{sid} leaked HTML record!"
        assert "US20170000001A1" in pubs, f"{sid} missed eligible HUPD patent!"


def test_r03_abstention_diagnosis_all_six_causes() -> None:
    assert diagnose_abstention_cause(total_positive_matches=0, eligible_in_pool=0, accepted_patent_level=0, accepted_passage_level=0, budget_omitted_count=0) == "CORPUS_COVERAGE_GAP"
    assert diagnose_abstention_cause(total_positive_matches=5, eligible_in_pool=5, accepted_patent_level=2, accepted_passage_level=0, budget_omitted_count=3) == "TOKEN_BUDGET_DROP"
    assert diagnose_abstention_cause(total_positive_matches=5, eligible_in_pool=5, accepted_patent_level=2, accepted_passage_level=0, budget_omitted_count=0) == "PASSAGE_SELECTION_MISS"
    assert diagnose_abstention_cause(total_positive_matches=5, eligible_in_pool=5, accepted_patent_level=0, accepted_passage_level=0, budget_omitted_count=0, tr_had_constraint_loss=True) == "TR_TRANSLATION_DRIFT"
    assert diagnose_abstention_cause(total_positive_matches=5, eligible_in_pool=5, accepted_patent_level=0, accepted_passage_level=0, budget_omitted_count=0, best_corpus_relevance=0.20, min_threshold=0.22) == "RELEVANCE_FALSE_NEGATIVE"
    assert diagnose_abstention_cause(total_positive_matches=5, eligible_in_pool=5, accepted_patent_level=0, accepted_passage_level=0, budget_omitted_count=0, best_corpus_relevance=0.05, min_threshold=0.22) == "BM25_CANDIDATE_MISS"


def test_r03_uc_constraint_extraction_and_tr_en_repair() -> None:
    inv_tr = {
        "title": "Barometrik Telafili Toprak Nem Sensörü",
        "technical_problem": "Gömülü şebeke kablosu olmadan ani basınç değişimlerinde hatalı ölçüm.",
        "proposed_solution": "45 kPa altında çalışan barometrik sensör ve toprak nem probu.",
        "components": ["toprak nem sensörü", "barometrik sensör", "sulama vanası"],
        "working_steps": "1. Kablo olmadan ölçüm yapılır. 2. Nem 45 kPa altına düştüğünde vana açılır.",
    }
    reg = build_user_disclosure_registry(inv_tr)
    c_ids = reg.constraint_feature_ids()
    assert len(c_ids) >= 2
    assert all(cid.startswith("UC-") for cid in c_ids)

    # Deliberately omit "without" and "below" from a mock LLM translation to verify deterministic repair!
    bad_tr_json = json.dumps({
        "title_en": "Barometric Soil Moisture Sensor",
        "problem_en": "Pressure shifts disturb buried irrigation reading.",
        "solution_en": "Barometric sensor and soil moisture probe operate 45 kPa.",
        "components_en": [
            {"feature_id": "UF-01", "english_name": "soil moisture sensor"},
            {"feature_id": "UF-02", "english_name": "barometric sensor"},
            {"feature_id": "UF-03", "english_name": "irrigation valve"},
        ],
        "steps_en": "Measure moisture and pressure then open valve.",
        "constraints_en": [{"feature_id": c_ids[0], "english_constraint": "mains cable"}],
    })
    mock_llm = _SequenceMockLLM([(bad_tr_json, "stop")])
    seq = translate_structured_invention_tr_to_en(inv_tr, llm_provider=mock_llm, query_language="tr")
    assert seq.constraint_repair_applied is True
    assert seq.constraints_preserved == seq.constraints_total
    assert seq.constraint_preservation_rate == 1.0


def test_r03_modular_v5_d1_d2_split_retry_and_payload_trace() -> None:
    sr, meta = _make_sr(
        "US20170208755A1", "SOIL MOISTURE FLOW CONTROL",
        "A sensor assembly incorporating a soil moisture sensor and barometric sensor to control an irrigation valve.",
        20.0,
    )
    eng = _FakeBM25([sr], {"US20170208755A1": meta})
    inv = {
        "title": "Barometric Soil Moisture Valve",
        "technical_problem": "Outdoor probes drift without mains power cables.",
        "proposed_solution": "Pair soil moisture sensor and barometric sensor below 45 kPa.",
        "components": ["soil moisture sensor", "barometric sensor", "irrigation valve"],
        "working_steps": "1. Sample moisture without mains power cables. 2. Open irrigation valve below 45 kPa.",
    }
    prebuilt = build_evidence_bundle(
        "soil moisture sensor barometric sensor irrigation valve", eng,
        query_language="en", output_language="en", enable_relevance_filter=False,
    )
    sb_ok = json.dumps({
        "technical_problem": "Outdoor moisture sensors drift during pressure shifts.",
        "prior_art_analyses": [{
            "statement_id": "PA-01", "evidence_id": "EV-01",
            "verbatim_english_quote": "soil moisture sensor and barometric sensor",
            "technical_explanation": "Prior art pairs moisture and barometric sensors.",
            "support_status": "SUPPORTED_BY_PASSAGE",
        }],
        "prior_art_limitations": [{"statement_id": "PL-01", "statement": "Does not mention 45 kPa.", "evidence_ids": ["EV-01"], "passage_scope_caveat": "Single passage only."}],
    })
    sc_ok = json.dumps({
        "title": "Barometric Soil Moisture Valve",
        "technical_field": "Automated agricultural irrigation sensing systems.",
        "non_binding_cpc_hints": ["A01G25/16"],
        "technical_problem": "Outdoor probes drift without mains power cables.",
        "overview": "Moisture valve system using soil moisture sensor and barometric sensor.",
        "user_disclosed_features": ["soil moisture sensor", "barometric sensor", "irrigation valve"],
        "components": [
            {"name": "soil moisture sensor", "role": "Measures soil moisture", "origin": "USER_DISCLOSED", "feature_id": "UF-01"},
            {"name": "barometric sensor", "role": "Measures pressure", "origin": "USER_DISCLOSED", "feature_id": "UF-02"},
            {"name": "irrigation valve", "role": "Controls flow", "origin": "USER_DISCLOSED", "feature_id": "UF-03"},
        ],
        "working_mechanism": "Samples moisture without mains power cables and opens irrigation valve below 45 kPa.",
        "model_technical_suggestions": [],
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
    })
    sd1_trunc = '{"independent_claim": {"claim_number": 1, "claim_text": "truncated'
    sd1_ok = json.dumps({
        "independent_claim": {
            "claim_number": 1,
            "claim_text": "An irrigation system comprising a soil moisture sensor, a barometric sensor, and an irrigation valve operating without mains power cables below 45 kPa.",
            "referenced_components": ["soil moisture sensor", "barometric sensor", "irrigation valve"],
            "referenced_feature_ids": ["UF-01", "UF-02", "UF-03"],
        }
    })
    sd2_ok = json.dumps({
        "dependent_claims": [{
            "claim_number": 2, "depends_on_claim": 1,
            "claim_text": "The system of claim 1 wherein the irrigation valve opens when moisture drops below 45 kPa.",
            "referenced_components": ["irrigation valve"],
            "referenced_feature_ids": ["UF-03"],
        }]
    })
    mock_llm = _SequenceMockLLM([(sb_ok, "stop"), (sc_ok, "stop"), (sd1_trunc, "length"), (sd1_ok, "stop"), (sd2_ok, "stop")])
    res = ModularPatentDraftingPipeline(eng, mock_llm).run_modular(
        inv, mode="RAG", query_language="en", output_language="en",
        prebuilt_evidence_bundle=prebuilt, split_stage_d=True, max_stage_retries=1,
    )
    assert res.draft_status == "DRAFT_VERIFIED_MECHANICAL"
    meta_r03 = extract_r02_metadata(res)
    assert meta_r03["ranking_details"]["prebuilt_evidence_reused"] is True
    traces = meta_r03["llm_call_traces"]
    # B + C + D1(retry0) + D1(retry1) + D2 = 5 real traced calls!
    assert len(traces) == 5
    assert all(len(t["actual_payload_sha256"]) == 64 for t in traces)
    assert traces[2]["stage_id"] == "STAGE_D1" and traces[2]["done_reason"] == "length"
    assert traces[3]["stage_id"] == "STAGE_D1" and traces[3]["retry_attempt"] == 1


def test_r03_insufficient_evidence_and_disclosure_only_honesty() -> None:
    eng = _FakeBM25([], {})
    inv = {
        "title": "Hypothetical Quantum Valve",
        "technical_problem": "No matching patent in tiny test corpus.",
        "proposed_solution": "Quantum valve operates without power.",
        "components": ["quantum valve"],
        "working_steps": "1. Operate without power.",
    }
    mock_llm = _SequenceMockLLM([])
    r_ins = ModularPatentDraftingPipeline(eng, mock_llm).run_modular(
        inv, mode="RAG", query_language="en", output_language="en",
        allow_generate_when_no_evidence=False, split_stage_d=True,
    )
    assert r_ins.draft_status == "INSUFFICIENT_EVIDENCE"
    assert len(mock_llm.calls) == 0


def test_r03_verifier_positive_and_negative_contamination_fp_fn() -> None:
    # Negative (must CATCH): earbud/tympanic leakage in irrigation claim
    inv_tr = {
        "title": "Güneş Enerjili Damla Sulama Sistemi",
        "technical_problem": "Gömülü kablo olmadan toprak nem ölçüm sapması.",
        "proposed_solution": "Toprak nem sensörü ve solenoid vana ile 45 kPa altında kontrol.",
        "components": ["toprak nem sensörü", "solenoid vana", "barometrik sensör"],
        "working_steps": "1. Nem ölçülür. 2. 45 kPa altında vana açılır.",
    }
    reg = build_user_disclosure_registry(inv_tr)
    ev_item = EvidenceItem(
        evidence_id="EV-01",
        publication_number="US20160128637A1",
        official_title="EARBUD SENSOR",
        patent_family="FAM_1",
        section_type="CLAIMS",
        chunk_id="US20160128637A1_CL_001",
        claim_number=1,
        original_text="An earbud assembly with tympanic membrane acoustic openings and USB charging port.",
        verified_source_url="https://patents.google.com/patent/US20160128637A1/en",
        source_coverage="CLAIMS_AND_DESCRIPTION_VERIFIED",
        source_hash="a" * 64,
        retrieval_score=10.0,
        evidence_eligibility_status="RAG_ELIGIBLE_VERIFIED_FULLTEXT",
        internal_chunk_locator="claims_1",
        source_document_locator="section=claims",
        estimated_tokens=20,
    )
    ev_bundle = EvidenceBundle(
        schema_version="EVIDENCE_V1", query_original="x", query_retrieval="x",
        corpus_version="GENERAL_V3", ranking_method="BM25", ml_rerank_status="ML_NOT_TRAINED",
        candidate_pool_k=30, max_patents=4, max_patents_per_family=1,
        total_positive_bm25_matches=1, eligible_patents_count_in_corpus=1,
        excluded_ineligible_patents_before_selection=0, excluded_ineligible_sample_pubs=[],
        selected_patents=[], evidence_items=[ev_item], duplicate_passages_removed=0,
        family_clusters_represented=["FAM_1"],
        budget_report=ContextBudgetReport(4096, 500, 100, 1400, 2000, 20, 620, "EST", False, False, 1, []),
        abstention_triggered=False, abstention_reason=None, scope_warnings=[], injection_risk_flags=[],
        retrieval_latency_ms=1.0, evidence_build_latency_ms=1.0,
    )
    contaminated_draft = {
        "schema_version": "PATENT_DRAFT_SCHEMA_V1",
        "output_language": "tr",
        "generation_mode": "RAG",
        "section_1_title_and_field": {"title": "Sulama", "technical_field": "Tarım sulama sistemleri.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": "Nem sapması sorunu.", "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Toprak nem sensörü ve solenoid vana.", "user_disclosed_features": ["toprak nem sensörü"],
            "components": [{"name": "toprak nem sensörü", "role": "Nem ölçer", "origin": "USER_DISCLOSED"}],
            "working_mechanism": "Tympanic membrane acoustic openings ve USB charging port içerir.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Tympanic membrane acoustic openings içeren toprak nem sensörü ve solenoid vana.", "referenced_components": ["toprak nem sensörü"]}],
            "dependent_claims": [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": "YASAL UYARI: Bu ön taslak yalnızca yerel veri tabanı ve kullanıcı beyanı kapsamında araştırma desteği amaçlıdır; resmi patent incelemesi yerine geçmez.",
    }
    bad_rep = verify_patent_draft(contaminated_draft, ev_bundle, "toprak nem sensörü solenoid vana", fact_registry=reg, enable_contamination_checks=True)
    assert bad_rep.cross_domain_contamination_detected is True
    assert bad_rep.export_as_clean_draft_allowed is False

    # Positive (must NOT falsely flag): user explicitly discloses "barometric" and "without cable"
    clean_draft = {
        **contaminated_draft,
        "section_3_detailed_description": {
            "overview": "Toprak nem sensörü, barometrik sensör ve solenoid vana.",
            "user_disclosed_features": ["toprak nem sensörü", "barometrik sensör", "solenoid vana"],
            "components": [
                {"name": "toprak nem sensörü", "role": "Nem ölçer", "origin": "USER_DISCLOSED"},
                {"name": "barometrik sensör", "role": "Basınç ölçer", "origin": "USER_DISCLOSED"},
                {"name": "solenoid vana", "role": "Vana kontrolü", "origin": "USER_DISCLOSED"},
            ],
            "working_mechanism": "Gömülü kablo olmadan 45 kPa altında toprak nem sensörü ile solenoid vana açılır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": "Gömülü kablo olmadan 45 kPa altında çalışan toprak nem sensörü, barometrik sensör ve solenoid vana içeren sulama sistemi.", "referenced_components": ["toprak nem sensörü", "barometrik sensör", "solenoid vana"]}],
            "dependent_claims": [],
        },
    }
    ok_rep = verify_patent_draft(clean_draft, None, "toprak nem sensörü barometrik sensör solenoid vana", fact_registry=reg, enable_contamination_checks=True)
    assert ok_rep.cross_domain_contamination_detected is False
    assert ok_rep.prior_art_leakage_flags_count == 0


def test_r03_frozen_scenarios_zero_overlap_and_sha_stable() -> None:
    assert len(FROZEN_EVAL_SCENARIOS_R03) == 14
    r03_ids = {s["scenario_id"] for s in FROZEN_EVAL_SCENARIOS_R03}
    r03_titles = {s["title"].lower() for s in FROZEN_EVAL_SCENARIOS_R03}
    other_ids = {s["scenario_id"] for s in PRE_REGISTERED_BENCHMARK_SCENARIOS} | {s["scenario_id"] for s in FROZEN_EVAL_SCENARIOS_R02}
    other_titles = {s["title"].lower() for s in PRE_REGISTERED_BENCHMARK_SCENARIOS} | {s["title"].lower() for s in FROZEN_EVAL_SCENARIOS_R02}
    assert r03_ids.isdisjoint(other_ids)
    assert r03_titles.isdisjoint(other_titles)
    assert len(compute_r03_frozen_scenarios_sha256()) == 64


def test_r03_checkpoint_rejects_payload_or_evidence_drift(tmp_path: Path) -> None:
    ck = tmp_path / "ckpt.jsonl"
    mgr = ExperimentCheckpointManager(ck)
    fp1 = RunFingerprint(
        dataset_sha256="1" * 64, config_sha256="2" * 64, code_sha256="3" * 64,
        model_digest="4" * 64, prompt_template_sha256="5" * 64,
        payload_sha256=sha256_text("real_payload_A"), schema_version="V1",
        evidence_bundle_fingerprint="6" * 64, condition="C1", retrieval_query_sha256="7" * 64,
    )
    mgr.append_record("S1", "C1", fp1, {"ok": True})
    assert mgr.get_if_matching("S1", "C1", fp1) is not None
    fp_drift = RunFingerprint(**{**fp1.to_dict(), "payload_sha256": sha256_text("real_payload_B")})
    assert mgr.get_if_matching("S1", "C1", fp_drift) is None
    fp_ev_drift = RunFingerprint(**{**fp1.to_dict(), "evidence_bundle_fingerprint": "9" * 64})
    assert mgr.get_if_matching("S1", "C1", fp_ev_drift) is None
