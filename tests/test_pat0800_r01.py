"""PAT-0800-D01-R01 Audit Remediation, Security, Resilience & Live Ollama Tests.

Covers all ChatGPT independent audit findings (A–F) and required negative tests:
- Schema-invalid output fail-closed early return (null, list, string, wrong nested types, bool claim_number)
- Renderer crash-safety on malformed drafts
- Unified context budget enforcement (`INPUT_TOO_LONG` & `CONTEXT_LIMIT_EXCEEDED`, zero silent truncation)
- `done_reason == "length"` -> `GENERATION_TRUNCATED`
- Loopback URL hardening (rejects userinfo, query, fragment, unexpected path, non-loopback)
- HTTP redirect blocked fail-closed (`REDIRECT_BLOCKED`) & env proxy bypassed (`trust_env=False`)
- Contributing evidence patent vs selected candidate patent separation
- Invalid citation rate strictly bounded in [0.0, 1.0] or None (phantom pubs separated!)
- TR query translator T1–T6 fallback & numeric/unit preservation
- Mixed language query handling
- Stale-draft invalidation & controlled error UI in Streamlit
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.drafting.evidence_builder import build_evidence_bundle
from src.drafting.llm_provider import (
    DeterministicTestLLMProvider,
    LLMRequest,
    OllamaLocalProvider,
)
from src.drafting.pipeline import PatentDraftingPipeline
from src.drafting.schemas import ContextBudgetConfig, render_draft_markdown
from src.drafting.tr_query_translator import prepare_turkish_query_method
from src.drafting.verifier import verify_patent_draft
from src.retrieval.bm25_engine import SearchResult


class _FakeBM25:
    def __init__(self, results, meta):
        self.corpus_version = "FAKE_R01"
        self._results = results
        self.patent_metadata_map = meta
        self.quarantined_pubs = set()
        self.verified_pub_status = {
            r.publication_number: (r.source_verification_status, r.text_availability_status)
            for r in results
        }

    def search(self, query, top_k_patents=20, max_passages_per_patent=3, enable_turkish_normalization=False):
        return list(self._results)[:top_k_patents]

    def search_with_coverage(self, *args, **kwargs):
        return self.search(args[0] if args else ""), None


def _make_sr(pub: str, score: float, text: str = "Capacitive moisture probe dielectric sensor circuit.") -> tuple[SearchResult, dict]:
    sr = SearchResult(
        publication_number=pub,
        application_number="15000001",
        title=f"Patent {pub}",
        bm25_score=score,
        best_passage=text,
        best_section="CLAIMS",
        chunk_id=f"{pub}_CLAIMS_0001",
        internal_chunk_locator="claims_1",
        source_document_locator="section=claims",
        source_url=f"https://patents.google.com/patent/{pub}/en",
        cpc_codes=["G01N27/22"],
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
    meta = {"publication_number": pub, "raw_source_sha256": "b" * 64, "claims": [{"claim_number": 1, "claim_text": text}]}
    return sr, meta


def _sample_inv() -> dict:
    return {
        "title": "Thermal Soil Probe",
        "technical_problem": "Drift with temperature swings.",
        "proposed_solution": "Add thermistor compensation to capacitive probe.",
        "components": ["capacitive probe", "thermistor"],
        "working_steps": "Measure capacitance and temperature, then compensate.",
    }


def test_finding_b_verifier_and_renderer_never_crash_on_malformed_outputs() -> None:
    malformed_samples = [
        None,
        "just a string",
        12345,
        ["a", "list"],
        {},
        {"section_1_title_and_field": "not_a_dict", "section_2_background_and_problem": None},
        {
            "schema_version": "V1",
            "output_language": "en",
            "generation_mode": "RAG",
            "section_1_title_and_field": {"title": "ABC", "technical_field": "Some long enough field.", "non_binding_cpc_hints": []},
            "section_2_background_and_problem": {"prior_art_references": "bad_str", "technical_problem": "Long enough prob.", "prior_art_limitations": []},
            "section_3_detailed_description": {"overview": "Long enough ov.", "user_disclosed_features": [], "components": [{"name": "A", "role": "Role A", "origin": "USER_DISCLOSED"}], "working_mechanism": "Long enough mech.", "model_technical_suggestions": []},
            "section_4_draft_claims": {"independent_claims": [{"claim_number": True, "claim_text": "Claim text here.", "referenced_components": []}], "dependent_claims": []},
            "assumptions_requiring_user_verification": [],
            "missing_information_and_user_questions": [],
            "legal_disclaimer": "This is a valid length legal disclaimer text.",
        },
    ]
    for bad in malformed_samples:
        rep = verify_patent_draft(bad, None, "")
        assert rep.schema_valid is False
        assert rep.overall_status == "SCHEMA_INVALID"
        md = render_draft_markdown(bad, None, rep)
        assert isinstance(md, str) and "SCHEMA_INVALID" in md

    # Pipeline path with schema_invalid_types mock
    sr, m = _make_sr("US20160000001A1", 5.0)
    res = PatentDraftingPipeline(_FakeBM25([sr], {"US20160000001A1": m}), DeterministicTestLLMProvider("schema_invalid_types")).run(_sample_inv())
    assert res.draft_status == "DRAFT_WITH_ISSUES"
    assert res.verification_report.overall_status == "SCHEMA_INVALID"


def test_finding_c_context_budget_input_too_long_and_truncation() -> None:
    sr, m = _make_sr("US20160000002A1", 5.0)
    engine = _FakeBM25([sr], {"US20160000002A1": m})

    # Very long user disclosure MUST trigger INPUT_TOO_LONG without silent truncation
    huge_inv = {
        "title": "Long Disclosure",
        "technical_problem": "word " * 1500,
        "proposed_solution": "sol " * 1500,
        "components": ["sensor"],
        "working_steps": "step " * 500,
    }
    res_long = PatentDraftingPipeline(engine, DeterministicTestLLMProvider(context_limit_tokens=2048)).run(
        huge_inv,
        budget_config=ContextBudgetConfig(model_context_limit_tokens=2048, output_reserve_tokens=600),
    )
    assert res_long.draft_status == "INPUT_TOO_LONG"
    assert res_long.error_code == "INPUT_TOO_LONG_EXCEEDS_CONTEXT_LIMIT"

    # done_reason == "length" MUST trigger GENERATION_TRUNCATED
    res_trunc = PatentDraftingPipeline(engine, DeterministicTestLLMProvider("truncated_length")).run(_sample_inv())
    assert res_trunc.draft_status == "GENERATION_TRUNCATED"
    assert res_trunc.error_code == "OLLAMA_DONE_REASON_LENGTH"


def test_finding_d_loopback_url_hardening_proxy_and_redirect_blocking() -> None:
    bad_urls = [
        "https://api.openai.com/v1",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:11434?redirect=evil.com",
        "http://127.0.0.1:11434#frag",
        "http://127.0.0.1:11434/unexpected/path",
    ]
    for u in bad_urls:
        with pytest.raises(ValueError):
            OllamaLocalProvider(base_url=u)

    prov = OllamaLocalProvider(base_url="http://127.0.0.1:11434")
    assert prov._session.trust_env is False

    # Simulate HTTP 302 redirect -> fail-closed REDIRECT_BLOCKED
    fake_resp = MagicMock()
    fake_resp.status_code = 302
    prov._session.request = MagicMock(return_value=fake_resp)
    health = prov.check_health()
    assert health.available is False
    assert health.status == "REDIRECT_BLOCKED"
    # Confirm allow_redirects=False and proxies={"http": None, "https": None}
    _, kwargs = prov._session.request.call_args
    assert kwargs["allow_redirects"] is False
    assert kwargs["proxies"] == {"http": None, "https": None}


def test_finding_e_contributing_vs_selected_patent_counts() -> None:
    s1, m1 = _make_sr("US20160000011A1", 10.0, text="short passage " * 20)
    s2, m2 = _make_sr("US20160000012A1", 9.0, text="huge passage " * 300)  # will miss budget
    engine = _FakeBM25([s1, s2], {"US20160000011A1": m1, "US20160000012A1": m2})
    bcfg = ContextBudgetConfig(
        model_context_limit_tokens=2000,
        system_instruction_reserve_tokens=400,
        schema_reserve_tokens=400,
        user_invention_reserve_tokens=400,
        output_reserve_tokens=500,  # evidence budget = 300
        max_tokens_per_patent=300,
    )
    bundle = build_evidence_bundle("short passage", engine, max_patents=2, budget_config=bcfg)
    assert bundle.selected_candidate_patent_count == 2
    assert bundle.contributing_evidence_patent_count == 1
    assert len(bundle.contributing_patents) == 1
    assert bundle.contributing_patents[0]["publication_number"] == "US20160000011A1"


def test_finding_f_phantom_publications_do_not_inflate_invalid_citation_rate_over_1() -> None:
    sr, m = _make_sr("US20160000021A1", 8.0)
    engine = _FakeBM25([sr], {"US20160000021A1": m})
    res = PatentDraftingPipeline(engine, DeterministicTestLLMProvider()).run(_sample_inv(), mode="RAG")
    draft = json.loads(json.dumps(res.draft_data))
    # Inject 3 phantom patent numbers while keeping the 1 real citation valid!
    draft["section_3_detailed_description"]["overview"] += " Compare with US91111111B2, EP9222222A1, WO2099012345A1 and US91111111B2."
    ver = verify_patent_draft(draft, res.evidence_bundle, "thermal probe")
    assert ver.phantom_publication_events_count == 3  # deduplicated!
    assert ver.invalid_citations_count == 0
    assert ver.invalid_citation_rate == 0.0
    assert 0.0 <= ver.citation_validity_rate <= 1.0
    assert ver.overall_status == "INVALID_CITATION"

    # Zero-denominator citations -> rates are None (N/A), never 0/0 error
    draft_llm = json.loads(json.dumps(res.draft_data))
    draft_llm["generation_mode"] = "LLM_ONLY"
    draft_llm["section_2_background_and_problem"]["prior_art_references"] = []
    draft_llm["section_2_background_and_problem"]["prior_art_limitations"] = []
    ver_llm = verify_patent_draft(draft_llm, None, "thermal probe")
    assert ver_llm.total_citations_checked == 0
    assert ver_llm.citation_validity_rate is None
    assert ver_llm.invalid_citation_rate is None


def test_tr_translator_fallbacks_and_mixed_language_preservation() -> None:
    mixed = "Sıcaklık telafili 50 mV ve 2.4 GHz IoT BMS batarya dengeleme devresi"
    t1 = prepare_turkish_query_method(mixed, "T1")
    t2 = prepare_turkish_query_method(mixed, "T2")
    t3 = prepare_turkish_query_method(mixed, "T3")
    t4_fb = prepare_turkish_query_method(mixed, "T4", llm_provider=None)
    t5_fb = prepare_turkish_query_method(mixed, "T5", llm_provider=None)
    t6_fb = prepare_turkish_query_method(mixed, "T6", llm_provider=None)
    assert t1.method_id == "T1" and t2.method_id == "T2" and t3.method_id == "T3"
    assert t4_fb.fallback_used is True and t5_fb.fallback_used is True and t6_fb.fallback_used is True
    assert t3.number_unit_preservation_rate == 1.0
    assert "IoT" in t3.retrieval_query_en and "BMS" in t3.retrieval_query_en


def test_schema_passed_to_llm_provider_in_both_rag_and_llm_only() -> None:
    sr, m = _make_sr("US20160000031A1", 8.0)
    engine = _FakeBM25([sr], {"US20160000031A1": m})
    mock = DeterministicTestLLMProvider()
    pipe = PatentDraftingPipeline(engine, mock)
    pipe.run(_sample_inv(), mode="RAG")
    pipe.run(_sample_inv(), mode="LLM_ONLY")
    assert len(mock.calls) == 2
    assert all(c["has_schema"] is True for c in mock.calls)


def test_real_ollama_provider_smoke_when_available() -> None:
    prov = OllamaLocalProvider(model="qwen2.5:3b-instruct", context_limit_tokens=4096, timeout_sec=60.0)
    health = prov.check_health()
    if not health.available:
        pytest.skip(f"Local Ollama unavailable: {health.status}")
    assert len(health.model_digest_full or "") == 64
    resp = prov.generate(
        LLMRequest(
            system_prompt='Return ONLY JSON: {"ok": true}',
            user_prompt="ping",
            output_language="en",
            mode="LLM_ONLY",
            temperature=0.0,
            max_tokens=40,
            response_schema={"type": "object", "required": ["ok"], "additionalProperties": False, "properties": {"ok": {"type": "boolean"}}},
            seed=42,
            timeout_sec=30.0,
        )
    )
    assert resp.ok is True
    assert resp.done_reason == "stop"
    assert json.loads(resp.raw_text)["ok"] is True


def test_stale_draft_signature_changes_on_invention_or_setting_update() -> None:
    from src.ui.rag_draft_view import _compute_settings_signature

    inv1 = _sample_inv()
    inv2 = {**inv1, "title": "Different Invention Title"}
    sig_base = _compute_settings_signature(inv1, "en", "en", "BM25", "T6", 30, 5, "qwen2.5:3b-instruct")
    sig_inv = _compute_settings_signature(inv2, "en", "en", "BM25", "T6", 30, 5, "qwen2.5:3b-instruct")
    sig_lang = _compute_settings_signature(inv1, "en", "tr", "BM25", "T6", 30, 5, "qwen2.5:3b-instruct")
    sig_rank = _compute_settings_signature(inv1, "en", "en", "EXPERIMENTAL_ML", "T6", 30, 5, "qwen2.5:3b-instruct")
    assert len({sig_base, sig_inv, sig_lang, sig_rank}) == 4
