"""Zero-LLM Comprehensive Unit & Integration Tests for PAT-0800-D01-R08.

Covers:
1. UR technical relations (Codex Findings A-C): unrelated pair, shared-word disambiguation,
   contrast boundary splitting, split-claim vs valid depends_on_claim anaphora inheritance,
   negated placement, opposite spatial placement, directed active/passive SIGNAL_DATA_FLOW,
   forward/reversed/ambiguous PROCESS_SEQUENCE (including same-actor distinct operations),
   audit fields, and hard clean-export blocking.
2. UC constraints & repair routing: R07 S01-TR, S05-TR 4-word qualifier preservation,
   S07-EN "eliminates the need for" vs real contradiction, S07-TR micro-dose injector vs
   manual pipette loading, concrete affected_field_path routing (never generic "section_3_4"),
   and non-degrading repair acceptance gate.
3. TR/EN consistency: saved R07 live f2_tr_to_en ("yan yana", "LT 45 kPa") and f3_en_to_tr
   ("sensoresinin", "stake", "sensori", "without buried mains cables") caught & blocked;
   verbatim quotes/pub IDs/units/acronyms preserved; audit_rendered_markdown().
4. S06-TR retrieval: domain-agnostic English stemming (slippage->slip, gripping->grip,
   limiter->limit, clamping->clamp), glossary anchors across all 7 domains, prompt injection
   of glossary_anchors into translate_structured_invention_tr_to_en(), negative control
   INSUFFICIENT_EVIDENCE, and 0 HTML leakage.
5. USPTO ODP v1.1.0: AppTest fake-transport Query A->B resets consent checkbox, zero outbound
   calls when unconfirmed/no-key/disabled/consent-mismatch, preview==outbound query,
   phone/email/URL/path/secret/ID redaction + non-guarantee privacy notice, HTTP 200/empty/
   401/403/429-Retry-After/timeout/offline/malformed JSON/invalid count/non-list bag, and
   strict CoverageReport/RAG separation.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
from streamlit.testing.v1 import AppTest

from src.data.providers.base import ProviderAccessStatus
from src.data.providers.uspto_odp import (
    USPTO_ODP_SEARCH_URL,
    USPTOOpenDataPortalProvider,
    preview_external_query,
)
from src.drafting.constraint_verifier import extract_structured_constraints, verify_structured_constraints
from src.drafting.contamination_detector import (
    audit_rendered_markdown,
    run_contamination_and_claim_audit,
)
from src.drafting.evidence_relevance import _light_stem
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.language import DRAFTING_EXTENDED_TR_GLOSSARY_V1
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import (
    PROMPT_VERSION_MODULAR_V8_R08,
    ModularPatentDraftingPipeline,
)
from src.drafting.relation_verifier import (
    canonical_cue_for_language,
    verify_structured_relations,
)
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_EN,
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
)
from src.drafting.tr_query_translator import translate_structured_invention_tr_to_en
from src.drafting.verifier import verify_patent_draft

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")
R07_DELIV_DIR = ROOT_DIR / "outputs" / "teslimat" / "PAT-0800-D01-R07"
R07_EX_DIR = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R07" / "examples"


def _soil_inv() -> dict[str, Any]:
    return {
        "title": "Dual Sensor Soil Stake",
        "technical_problem": "Sensors drift apart without buried mains cables.",
        "proposed_solution": (
            "Soil moisture sensor and barometric sensor mounted side-by-side on a soil stake "
            "feed a flow control center regulating an irrigation valve."
        ),
        "components": [
            "soil moisture sensor",
            "barometric sensor",
            "soil stake",
            "flow control center",
            "irrigation valve",
        ],
        "working_steps": "1. Read soil moisture sensor. 2. Open irrigation valve.",
    }


def _empty_draft(ind_claims: list[dict[str, Any]], dep_claims: list[dict[str, Any]] | None = None, *, mech: str = "Sensors measure data and regulate the valve accordingly.", overview: str = "A dual sensor agricultural stake system for field monitoring.", lang: str = "en") -> dict[str, Any]:
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": lang,
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {
            "title": "Dual Sensor Soil Stake",
            "technical_field": "Agricultural irrigation sensing.",
            "non_binding_cpc_hints": ["A01G 25/00"],
        },
        "section_2_background_and_problem": {
            "prior_art_references": [],
            "technical_problem": "Sensors drift apart without buried mains cables.",
            "prior_art_limitations": [],
        },
        "section_3_detailed_description": {
            "overview": overview,
            "user_disclosed_features": [
                "soil moisture sensor", "barometric sensor", "soil stake",
                "flow control center", "irrigation valve",
            ],
            "components": [
                {"name": "soil moisture sensor", "role": "Measures soil moisture.", "origin": "USER_DISCLOSED"},
                {"name": "barometric sensor", "role": "Measures atmospheric pressure.", "origin": "USER_DISCLOSED"},
                {"name": "soil stake", "role": "Supports the sensors.", "origin": "USER_DISCLOSED"},
                {"name": "flow control center", "role": "Controls flow.", "origin": "USER_DISCLOSED"},
                {"name": "irrigation valve", "role": "Regulates water flow.", "origin": "USER_DISCLOSED"},
            ],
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


def _mock_http_resp(raw_bytes: bytes, status: int = 200):
    class _Resp(io.BytesIO):
        def __init__(self, data: bytes, st: int):
            super().__init__(data)
            self.status = st

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()
            return False

    return _Resp(raw_bytes, status)


# ==============================================================================
# 1. UR TECHNICAL RELATIONS (Codex Findings A-C)
# ==============================================================================

def test_ur_finding_a_unrelated_pair_contrast_and_shared_word_rejected() -> None:
    inv = _soil_inv()
    reg = build_user_disclosure_registry(inv)
    sbs_rels = [r for r in reg.relations if r.relation_subtype == "ADJACENT_SIDE_BY_SIDE"]
    assert sbs_rels

    # Unrelated pair placed side-by-side behind contrast boundary
    d_unrel = _empty_draft([{
        "claim_number": 1,
        "claim_text": (
            "A system wherein the flow control center and irrigation valve are placed side-by-side "
            "on the soil stake, while the soil moisture sensor and barometric sensor operate remotely."
        ),
        "referenced_components": ["soil moisture sensor", "barometric sensor", "flow control center", "irrigation valve"],
    }])
    res = verify_structured_relations(sbs_rels, d_unrel, component_features=reg.component_features())
    assert all(not d.preserved_mechanical for d in res.details)
    assert res.missing_mandatory_in_claims == len(sbs_rels)

    # Full verifier must block clean export!
    vr = verify_patent_draft(d_unrel, None, " ".join(str(v) for v in inv.values()), fact_registry=reg)
    assert vr.export_as_clean_draft_allowed is False
    assert any(i.code in {"TECHNICAL_RELATION_MISSING_IN_CLAIMS", "TECHNICAL_RELATION_REVERSED"} for i in vr.issues)

    # Shared word ("sensor") alone must NOT match two distinct sensor components
    d_shared = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein a soil moisture sensor is mounted side-by-side on the soil stake.",
        "referenced_components": ["soil moisture sensor", "soil stake"],
    }])
    res_shared = verify_structured_relations(sbs_rels, d_shared, component_features=reg.component_features())
    assert all(not d.preserved_mechanical for d in res_shared.details)


def test_ur_split_claim_vs_valid_anaphora_inheritance() -> None:
    inv = _soil_inv()
    reg = build_user_disclosure_registry(inv)
    sbs_rels = [r for r in reg.relations if r.relation_subtype == "ADJACENT_SIDE_BY_SIDE"]

    # Valid parent-claim anaphora inheritance in dependent claim 2
    d_inherit = _empty_draft(
        ind_claims=[{
            "claim_number": 1,
            "claim_text": "A system comprising a soil moisture sensor and a barometric sensor without buried mains cables.",
            "referenced_components": ["soil moisture sensor", "barometric sensor"],
        }],
        dep_claims=[{
            "claim_number": 2,
            "depends_on_claim": 1,
            "claim_text": "The system of claim 1, wherein said sensors are mounted side-by-side on the soil stake.",
            "referenced_components": ["soil moisture sensor", "barometric sensor", "soil stake"],
        }],
    )
    res_inh = verify_structured_relations(sbs_rels, d_inherit, component_features=reg.component_features())
    assert any(d.preserved_mechanical and d.inherited_from_claim == 1 for d in res_inh.details)

    # Dependent claim referencing only unrelated components with NO valid anaphora must NOT pass
    d_bad_split = _empty_draft(
        ind_claims=[{
            "claim_number": 1,
            "claim_text": "A system comprising a soil moisture sensor, barometric sensor, flow control center, and irrigation valve.",
            "referenced_components": ["soil moisture sensor", "barometric sensor", "flow control center", "irrigation valve"],
        }],
        dep_claims=[{
            "claim_number": 2,
            "depends_on_claim": 1,
            "claim_text": "The system of claim 1, wherein the two components are side-by-side.",
            "referenced_components": ["flow control center", "irrigation valve"],
        }],
    )
    res_bad = verify_structured_relations(sbs_rels, d_bad_split, component_features=reg.component_features())
    assert all(not d.preserved_mechanical for d in res_bad.details)


def test_ur_finding_b_negated_and_opposite_spatial_blocked() -> None:
    inv = _soil_inv()
    reg = build_user_disclosure_registry(inv)
    sbs_rels = [r for r in reg.relations if r.relation_subtype == "ADJACENT_SIDE_BY_SIDE"]

    # Negated placement -> CONTRADICTED, ERROR, clean export blocked
    d_neg = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein the soil moisture sensor and barometric sensor are NOT positioned side-by-side.",
        "referenced_components": ["soil moisture sensor", "barometric sensor"],
    }])
    res_neg = verify_structured_relations(sbs_rels, d_neg, component_features=reg.component_features())
    assert any(d.status == "CONTRADICTED" and d.polarity == "NEGATED" and not d.preserved_mechanical for d in res_neg.details)
    vr_neg = verify_patent_draft(d_neg, None, " ".join(str(v) for v in inv.values()), fact_registry=reg)
    assert vr_neg.export_as_clean_draft_allowed is False
    assert any(i.code == "TECHNICAL_RELATION_CONTRADICTED" and i.severity == "ERROR" for i in vr_neg.issues)

    # Opposite spatial ("mounted apart") -> REVERSED
    d_apart = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein the soil moisture sensor and barometric sensor are mounted apart on the soil stake.",
        "referenced_components": ["soil moisture sensor", "barometric sensor", "soil stake"],
    }])
    res_apart = verify_structured_relations(sbs_rels, d_apart, component_features=reg.component_features())
    assert any(d.status == "REVERSED" and d.polarity == "REVERSED" for d in res_apart.details)

    # Opposite IN_SERIES vs "in parallel"
    ser_inv = {
        "title": "Battery Bus",
        "technical_problem": "Drift.",
        "proposed_solution": "An equalization bus and cell current sensor connected in series isolate faults.",
        "components": ["equalization bus", "cell current sensor"],
        "working_steps": "1. Monitor equalization bus. 2. Read cell current sensor.",
    }
    ser_reg = build_user_disclosure_registry(ser_inv)
    ser_rels = [r for r in ser_reg.relations if r.relation_subtype == "IN_SERIES"]
    assert ser_rels
    d_par = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A battery bus wherein the equalization bus and cell current sensor are connected in parallel.",
        "referenced_components": ["equalization bus", "cell current sensor"],
    }])
    res_par = verify_structured_relations(ser_rels, d_par, component_features=ser_reg.component_features())
    assert any(d.status == "REVERSED" for d in res_par.details)


def test_ur_directed_signal_flow_active_and_passive() -> None:
    inv = {
        "title": "Signal Direction Apparatus",
        "technical_problem": "Drift.",
        "proposed_solution": "A soil moisture sensor feeds a flow control center.",
        "components": ["soil moisture sensor", "flow control center"],
        "working_steps": "1. Read soil moisture sensor.",
    }
    reg = build_user_disclosure_registry(inv)
    sig_rels = [r for r in reg.relations if r.relation_type == "SIGNAL_DATA_FLOW"]
    assert sig_rels

    # Active forward: OK
    d_fwd = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein the soil moisture sensor feeds the flow control center.",
        "referenced_components": ["soil moisture sensor", "flow control center"],
    }])
    res_fwd = verify_structured_relations(sig_rels, d_fwd, component_features=reg.component_features())
    assert any(d.preserved_mechanical and d.direction_verified is True for d in res_fwd.details)

    # Active reversed: REVERSED
    d_rev = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein the flow control center feeds the soil moisture sensor.",
        "referenced_components": ["soil moisture sensor", "flow control center"],
    }])
    res_rev = verify_structured_relations(sig_rels, d_rev, component_features=reg.component_features())
    assert any(d.status == "REVERSED" and d.direction_verified is False for d in res_rev.details)

    # Passive forward ("flow control center is fed by soil moisture sensor"): OK!
    d_pass_fwd = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein the flow control center is fed by the soil moisture sensor.",
        "referenced_components": ["soil moisture sensor", "flow control center"],
    }])
    res_pf = verify_structured_relations(sig_rels, d_pass_fwd, component_features=reg.component_features())
    assert any(d.preserved_mechanical and d.direction_verified is True for d in res_pf.details)

    # Passive reversed ("soil moisture sensor is fed by flow control center"): REVERSED!
    d_pass_rev = _empty_draft([{
        "claim_number": 1,
        "claim_text": "A system wherein the soil moisture sensor is fed by the flow control center.",
        "referenced_components": ["soil moisture sensor", "flow control center"],
    }])
    res_pr = verify_structured_relations(sig_rels, d_pass_rev, component_features=reg.component_features())
    assert any(d.status == "REVERSED" and d.direction_verified is False for d in res_pr.details)


def test_ur_finding_c_process_sequence_forward_reversed_and_ambiguous() -> None:
    inv = _soil_inv()
    reg = build_user_disclosure_registry(inv)
    seq_rels = [r for r in reg.relations if r.relation_type == "PROCESS_SEQUENCE"]
    assert seq_rels

    # Reversed sequence -> REVERSED, preserved_mechanical=False, ERROR blocks clean export
    d_rev = _empty_draft(
        ind_claims=[{"claim_number": 1, "claim_text": "First open the irrigation valve, then read the soil moisture sensor.", "referenced_components": ["soil moisture sensor", "irrigation valve"]}],
        mech="1. Open irrigation valve. 2. Read soil moisture sensor.",
    )
    res_rev = verify_structured_relations(seq_rels, d_rev, component_features=reg.component_features())
    assert any(d.status == "REVERSED" and not d.preserved_mechanical and d.direction_verified is False for d in res_rev.details)
    vr_rev = verify_patent_draft(d_rev, None, " ".join(str(v) for v in inv.values()), fact_registry=reg)
    assert vr_rev.export_as_clean_draft_allowed is False
    assert any(i.code == "TECHNICAL_RELATION_REVERSED" and i.severity == "ERROR" for i in vr_rev.issues)

    # Forward sequence -> PRESERVED_SEQUENCE_MECHANICAL
    d_fwd = _empty_draft(
        ind_claims=[{"claim_number": 1, "claim_text": "First read the soil moisture sensor, then open the irrigation valve.", "referenced_components": ["soil moisture sensor", "irrigation valve"]}],
        mech="1. Read soil moisture sensor. 2. Open irrigation valve.",
    )
    res_fwd = verify_structured_relations(seq_rels, d_fwd, component_features=reg.component_features())
    assert any(d.status == "PRESERVED_SEQUENCE_MECHANICAL" and d.preserved_mechanical and d.direction_verified is True for d in res_fwd.details)

    # Ambiguous (no sequential connector, no numbering) -> NEEDS_HUMAN_SEMANTIC_REVIEW, preserved_mechanical=False!
    d_amb = _empty_draft(
        ind_claims=[{"claim_number": 1, "claim_text": "A system with a soil moisture sensor and an irrigation valve.", "referenced_components": ["soil moisture sensor", "irrigation valve"]}],
        mech="The soil moisture sensor is read and the irrigation valve opens.",
    )
    res_amb = verify_structured_relations(seq_rels, d_amb, component_features=reg.component_features())
    assert any(d.status == "NEEDS_HUMAN_SEMANTIC_REVIEW" and not d.preserved_mechanical for d in res_amb.details)

    # Same-actor distinct operations: Step 1 calibrate valve, Step 2 open valve
    same_actor_inv = {
        "title": "Self Calibrating Valve",
        "technical_problem": "Valve drifts.",
        "proposed_solution": "An irrigation valve calibrates and opens.",
        "components": ["irrigation valve"],
        "working_steps": "1. Calibrate irrigation valve. 2. Open irrigation valve.",
    }
    sa_reg = build_user_disclosure_registry(same_actor_inv)
    sa_seq = [r for r in sa_reg.relations if r.relation_type == "PROCESS_SEQUENCE"]
    assert sa_seq
    d_sa_rev = _empty_draft(
        ind_claims=[{"claim_number": 1, "claim_text": "An irrigation valve.", "referenced_components": ["irrigation valve"]}],
        mech="1. Open irrigation valve. 2. Calibrate irrigation valve.",
    )
    res_sa_rev = verify_structured_relations(sa_seq, d_sa_rev, component_features=sa_reg.component_features())
    assert any(d.status == "REVERSED" for d in res_sa_rev.details)

    # Canonical EN cue never contains Turkish
    assert canonical_cue_for_language("ADJACENT_SIDE_BY_SIDE", "en") == "side-by-side"
    assert canonical_cue_for_language("ADJACENT_SIDE_BY_SIDE", "tr") == "yan yana"


# ==============================================================================
# 2. UC CONSTRAINTS, QUALIFIERS & REPAIR ROUTING
# ==============================================================================

def test_uc_s05_tr_4word_qualifier_and_s07_elimination_and_field_path() -> None:
    # S05-TR 4-word qualifier preserved in extraction
    s05_constraints = extract_structured_constraints(
        [("proposed_solution", "Düz metin oturum anahtarı saklamadan kimlik doğrulama yapılır.")],
        component_features=[],
    )
    assert s05_constraints
    assert any("duz metin" in (c.qualifier_scope or "").lower() or "düz metin" in c.original_user_text.lower() for c in s05_constraints)
    # Dropping "düz metin" must NOT falsely preserve!
    reg_s05 = build_user_disclosure_registry({
        "title": "Kriptografik Doğrulayıcı",
        "technical_problem": "Düz metin oturum anahtarı saklamadan çalışma.",
        "proposed_solution": "Doğrulayıcı düz metin oturum anahtarı saklamadan çalışır.",
        "components": ["kimlik doğrulayıcı"],
        "working_steps": "1. Düz metin oturum anahtarı saklamadan doğrula.",
    })
    d_s05_miss = _empty_draft(
        [{"claim_number": 1, "claim_text": "Kimlik doğrulayıcı içerir.", "referenced_components": ["kimlik doğrulayıcı"]}],
        lang="tr",
    )
    vr_s05 = verify_patent_draft(d_s05_miss, None, "düz metin oturum anahtarı saklamadan", fact_registry=reg_s05)
    assert vr_s05.export_as_clean_draft_allowed is False
    uc_issues = [i for i in vr_s05.issues if i.code.startswith("UC_")]
    assert uc_issues
    # Must be concrete field path — NEVER generic "section_3_4"!
    assert all(i.field_path != "section_3_4" for i in uc_issues)

    # S07-EN "eliminates the need for manual pipette loading" MUST NOT be false-positive CONTRADICTED!
    s07_en_inv = {
        "title": "Capillary Electrophoresis Micro-Chip Analyzer",
        "technical_problem": "Manual loading drifts without manual pipette loading.",
        "proposed_solution": "An absorbance detector cell operates without manual pipette loading.",
        "components": ["absorbance detector cell", "reference photodiode"],
        "working_steps": "1. Measure absorbance without manual pipette loading.",
    }
    s07_en_cs = extract_structured_constraints(
        [("proposed_solution", s07_en_inv["proposed_solution"]), ("working_steps", s07_en_inv["working_steps"])],
        component_features=build_user_disclosure_registry(s07_en_inv).component_features(),
        source_language="en",
    )
    d_s07_en = _empty_draft(
        [{"claim_number": 1, "claim_text": "An analyzer comprising an absorbance detector cell and reference photodiode.", "referenced_components": ["absorbance detector cell"]}],
        overview=(
            "This invention describes a capillary electrophoresis micro-chip analyzer that "
            "eliminates the need for manual pipette loading by using an absorbance detector cell."
        ),
        lang="en",
    )
    res_s07_en = verify_structured_constraints(s07_en_cs, d_s07_en)
    assert all(det.status != "CONTRADICTED" for det in res_s07_en.details)
    assert all(det.affected_field_path and det.affected_field_path != "section_3_4" for det in res_s07_en.details)

    # Real contradiction ("uses manual pipette loading") MUST still be caught as INVERTED/CONTRADICTED!
    d_s07_en_bad = _empty_draft(
        [{"claim_number": 1, "claim_text": "An analyzer using manual pipette loading with an absorbance detector cell.", "referenced_components": ["absorbance detector cell"]}],
        lang="en",
    )
    res_bad = verify_structured_constraints(s07_en_cs, d_s07_en_bad)
    assert any(det.status in {"INVERTED", "CONTRADICTED"} for det in res_bad.details)

    # S07-TR: "Mikro doz enjektörü ile numune yüklenen" must NOT falsely trigger INVERTED on "Manuel pipet yüklemesi"
    s07_tr_inv = {
        "title": "Kapiler Mikroçip Analizör",
        "technical_problem": "Manuel pipet yüklemesi olmadan çalışır.",
        "proposed_solution": "Soğurma dedektörü hücresi manuel pipet yüklemesi olmadan analiz yapar.",
        "components": ["soğurma dedektörü hücresi"],
        "working_steps": "1. Manuel pipet yüklemesi olmadan ölçüm yap.",
    }
    s07_tr_cs = extract_structured_constraints(
        [("proposed_solution", s07_tr_inv["proposed_solution"]), ("working_steps", s07_tr_inv["working_steps"])],
        component_features=build_user_disclosure_registry(s07_tr_inv).component_features(),
        source_language="tr",
    )
    d_s07_tr = _empty_draft(
        [{"claim_number": 1, "claim_text": "Mikro doz enjektörü ile numune yüklenen kapiler mikroçip soğurma dedektörü hücresi.", "referenced_components": ["soğurma dedektörü hücresi"]}],
        lang="tr",
    )
    res_s07_tr = verify_structured_constraints(s07_tr_cs, d_s07_tr)
    assert all(det.status != "INVERTED" for det in res_s07_tr.details)
    assert any(det.status == "MISSING" for det in res_s07_tr.details)


def test_modular_pipeline_v8_non_degrading_repair_gate() -> None:
    """Verify V8 prompt version and that a repair introducing a new error is REJECTED."""
    inv = _soil_inv()

    class _RepairMockProvider(BaseLLMProvider):
        provider_id = "MOCK_R08"
        model_id = "mock:7b"
        model_version = "v1"
        is_mock = True

        def __init__(self):
            self.calls: list[str] = []

        def check_health(self) -> ProviderHealth:
            return ProviderHealth(available=True, status="AVAILABLE", provider_id="MOCK_R08", model_id="mock:7b", model_version="v1", is_mock=True, detail="ok")

        def generate(self, req: LLMRequest) -> LLMResponse:
            props = set(((req.response_schema or {}).get("properties") or {}).keys())
            if "components" in props and "working_mechanism" in props:
                self.calls.append("STAGE_C")
                data = {
                    "title": "Dual Sensor Soil Stake",
                    "technical_field": "Agricultural irrigation sensing.",
                    "non_binding_cpc_hints": ["A01G"],
                    "overview": "Soil moisture sensor and barometric sensor sit side-by-side on a soil stake.",
                    "working_mechanism": "1. Read soil moisture sensor. 2. Open irrigation valve.",
                    "components": [
                        {"feature_id": "UF-01", "name": "soil moisture sensor", "role": "Measures soil moisture.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-02", "name": "barometric sensor", "role": "Measures pressure.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-03", "name": "soil stake", "role": "Supports sensors.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-04", "name": "flow control center", "role": "Controls flow.", "origin": "USER_DISCLOSED"},
                        {"feature_id": "UF-05", "name": "irrigation valve", "role": "Regulates water.", "origin": "USER_DISCLOSED"},
                    ],
                    "model_technical_suggestions": [],
                    "assumptions_requiring_user_verification": [],
                    "missing_information_and_user_questions": [],
                }
            elif "independent_claim" in props:
                self.calls.append("STAGE_D1")
                if self.calls.count("STAGE_D1") == 1:
                    txt = "A system without buried mains cables comprising a soil moisture sensor, barometric sensor, soil stake, flow control center, and irrigation valve."
                else:
                    txt = "A system without buried mains cables wherein soil moisture sensor and barometric sensor are yan yana with LT 45 kPa."
                data = {
                    "independent_claim": {
                        "claim_number": 1,
                        "claim_text": txt,
                        "referenced_components": ["soil moisture sensor", "barometric sensor", "soil stake", "flow control center", "irrigation valve"],
                        "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05"],
                    }
                }
            elif "dependent_claims" in props:
                self.calls.append("STAGE_D2")
                if self.calls.count("STAGE_D2") == 1:
                    txt = "The system of claim 1, wherein the flow control center regulates the irrigation valve."
                else:
                    txt = "The system of claim 1, wherein the sensors are yan yana with LT 45 kPa."
                data = {
                    "dependent_claims": [{
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": txt,
                        "referenced_components": ["flow control center", "irrigation valve"],
                        "referenced_feature_ids": ["UF-04", "UF-05"],
                    }]
                }
            else:
                data = {}
            return LLMResponse(
                ok=True,
                raw_text=json.dumps(data),
                provider_id="MOCK_R08",
                model_id="mock:7b",
                model_version="v1",
                is_mock=True,
                usage=ProviderUsage(input_tokens=10, output_tokens=10, total_tokens=20, is_exact=True),
                latency_ms=1.0,
                done_reason="stop",
                structured_output_mode="JSON_SCHEMA",
            )

    prov = _RepairMockProvider()
    pipe = ModularPatentDraftingPipeline(None, llm_provider=prov)
    res = pipe.run_modular(inv, mode="LLM_ONLY", output_language="en", split_stage_d=True, enable_single_repair=True)
    assert PROMPT_VERSION_MODULAR_V8_R08 == "PATENT_DRAFT_MODULAR_PROMPT_V8_R08"
    assert res.verification_report.export_as_clean_draft_allowed is False
    # Ensure degrading repair with "yan yana" / "LT 45 kPa" was NOT accepted!
    final_claims_txt = json.dumps(res.draft_data.get("section_4_draft_claims") or {})
    assert "yan yana" not in final_claims_txt.lower()
    assert "LT 45 kPa" not in final_claims_txt


# ==============================================================================
# 3. TR/EN CONSISTENCY & MARKDOWN AUDIT (Saved R07 Live Downloads)
# ==============================================================================

def test_tr_en_detector_catches_saved_r07_f2_and_f3_leaks() -> None:
    # f2_tr_to_en: "yan yana" + "LT 45 kPa"
    f2_path = R07_DELIV_DIR / "f2_tr_to_en_patent_draft_preliminary.json"
    f2_md_path = R07_DELIV_DIR / "f2_tr_to_en_patent_draft_preliminary.md"
    if f2_path.exists() and f2_md_path.exists():
        f2_d = json.loads(f2_path.read_text(encoding="utf-8"))
        tr_inv = {
            "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
            "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
            "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
            "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
            "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
        }
        reg = build_user_disclosure_registry(tr_inv)
        cont = run_contamination_and_claim_audit(f2_d["draft_data"], None, " ".join(str(v) for v in tr_inv.values()), fact_registry=reg)
        assert cont.language_mixing_flags_count >= 1
        assert any(f.code == "INTERNAL_OPERATOR_LEAK" for f in cont.findings)
        md_findings = audit_rendered_markdown(f2_md_path.read_text(encoding="utf-8"), output_language="en")
        assert any(f.code == "TR_EN_LANGUAGE_MIXING" for f in md_findings)
        assert any(f.code == "INTERNAL_OPERATOR_LEAK" for f in md_findings)

    # f3_en_to_tr: "sensoresinin" + "stake" + "sensori" + "without buried mains cables"
    f3_md_path = R07_DELIV_DIR / "f3_en_to_tr_patent_draft_preliminary.md"
    if f3_md_path.exists():
        f3_md = f3_md_path.read_text(encoding="utf-8")
        md_tr_findings = audit_rendered_markdown(f3_md, output_language="tr")
        assert any(f.code == "TURKISH_TERMINOLOGY_CORRUPTION" for f in md_tr_findings)

    # Verbatim English quote & publication ID & units inside Turkish Markdown must NOT trigger error
    clean_tr_md = (
        "# Barometrik Telafili Sistem\n\n"
        "Sistem 45 kPa altında çalışır (US20170208755A1).\n"
        "- **Original Verbatim Quote**: \"mounted side-by-side without buried mains cables\"\n\n"
        "---\n"
        "YASAL UYARI: Ön taslaktır.\n"
    )
    assert audit_rendered_markdown(clean_tr_md, output_language="tr") == []


# ==============================================================================
# 4. S06-TR RETRIEVAL STEMMING & GLOSSARY ANCHORS
# ==============================================================================

def test_s06_domain_agnostic_stemming_and_glossary_anchors() -> None:
    assert _light_stem("slippage") == "slip"
    assert _light_stem("gripping") == "grip"
    assert _light_stem("clamping") == "clamp"
    assert _light_stem("limiter") == "limit"
    assert _light_stem("limiting") == "limit"

    # Glossary anchors cover key TR terms across multiple domains
    for tr_term, en_term in (
        ("uyumlu", "compliant"),
        ("kayma", "slip"),
        ("kuvvet sınırlama", "force cap"),
        ("kuvvet sınırlayıcı", "force limiter"),
        ("kavrama çenesi", "gripping jaw"),
        ("montaj kolu", "assembly arm"),
        ("soğurma", "absorbance"),
    ):
        assert DRAFTING_EXTENDED_TR_GLOSSARY_V1.get(tr_term) == en_term

    # Verify translate_structured_invention_tr_to_en injects matched glossary_anchors into LLM prompt
    captured: dict[str, Any] = {}

    class _TransSpy(BaseLLMProvider):
        provider_id = "SPY"
        model_id = "spy"
        model_version = "v1"
        is_mock = True

        def check_health(self) -> ProviderHealth:
            return ProviderHealth(available=True, status="AVAILABLE", provider_id="SPY", model_id="spy", model_version="v1", is_mock=True, detail="ok")

        def generate(self, req: LLMRequest) -> LLMResponse:
            captured["user_prompt"] = req.user_prompt
            payload = {
                "title_en": "Dual-Finger Pneumatic Assembly Gripper with Optical Slip Detector and Force Cap",
                "technical_problem_en": "Slippage occurs during assembly without external strain gauges.",
                "proposed_solution_en": "Compliant gripping jaws and optical slip detector regulate force cap valve.",
                "components_en": ["compliant gripping jaws", "optical slip detector", "force cap valve"],
                "cpc_hints": ["B25J 15/08"],
            }
            return LLMResponse(ok=True, raw_text=json.dumps(payload), provider_id="SPY", model_id="spy", model_version="v1", is_mock=True, usage=ProviderUsage(input_tokens=10, output_tokens=10, total_tokens=20, is_exact=True), latency_ms=1.0, done_reason="stop", structured_output_mode="JSON_SCHEMA")

    inv_s06_tr = {
        "title": "Optik Kayma Dedektörlü ve Kuvvet Sınırlamalı Çift Parmaklı Pnömatik Montaj Kavrayıcısı",
        "technical_problem": "Harici gerinim ölçer olmadan parçada kayma oluşmaktadır.",
        "proposed_solution": "Uyumlu kavrama çenesi ve optik kayma dedektörü kuvvet sınırlama vanasını sürer.",
        "components": ["uyumlu kavrama çenesi", "optik kayma dedektörü", "kuvvet sınırlama vanası"],
        "working_steps": "1. Kayma algılanır. 2. Kuvvet sınırlanır.",
    }
    res = translate_structured_invention_tr_to_en(inv_s06_tr, llm_provider=_TransSpy())
    assert res is not None
    assert "glossary_anchors" in captured["user_prompt"]
    assert '"kayma": "slip"' in captured["user_prompt"]
    assert '"uyumlu": "compliant"' in captured["user_prompt"]


# ==============================================================================
# 5. USPTO ODP v1.1.0 HARDENING & CONSENT BINDING
# ==============================================================================

def test_uspto_odp_preview_redaction_and_non_guarantee_notice() -> None:
    synthetic_sk = "sk-" + "1234567890abcdef12345678"
    raw = (
        "Confidential invention: call +90 532 123 45 67 or (202) 555-1234, email a@b.com, "
        rf"see C:\Users\alice\secret.txt https://internal.example/doc {synthetic_sk} ID 12345678901"
    )
    prev = preview_external_query(raw)
    sq = prev["sanitized_query"]
    for leaked in ("+90", "532 123", "555-1234", "a@b.com", "alice", "internal.example", synthetic_sk[:9], "12345678901"):
        assert leaked not in sq
    assert prev["redacted_email"] is True
    assert prev["redacted_phone"] is True
    assert prev["redacted_paths_or_urls"] is True
    assert prev["redacted_secrets"] is True
    assert prev["redacted_ids"] is True
    assert prev["any_redaction_applied"] is True
    assert prev["confidential_disclosure_warning"] is True
    assert "garantisi DEĞİLDİR" in prev["privacy_notice"]


def test_uspto_odp_transport_edge_cases_and_consent_mismatch() -> None:
    seen_urls: list[str] = []

    def _ok_transport(req: Request, timeout: float):
        seen_urls.append(req.full_url)
        body = json.dumps({
            "count": 1,
            "requestIdentifier": "req-001",
            "patentFileWrapperDataBag": [{
                "applicationNumberText": "17123456",
                "applicationMetaData": {"inventionTitle": "Soil Probe", "patentNumber": "US12345678B2"},
            }],
        }).encode("utf-8")
        return _mock_http_resp(body, 200)

    # Zero calls when unconfirmed / no key / consent mismatch
    p_nokey = USPTOOpenDataPortalProvider(api_key="", transport=_ok_transport, min_interval_seconds=0.0)
    r_nokey = p_nokey.discover_with_status("soil probe", user_confirmed=True)
    assert r_nokey["status"] == ProviderAccessStatus.API_KEY_REQUIRED.value
    assert p_nokey.requests_made == 0

    p = USPTOOpenDataPortalProvider(api_key="demo-key", transport=_ok_transport, min_interval_seconds=0.0)
    r_unconf = p.discover_with_status("soil probe", user_confirmed=False)
    assert r_unconf["status"] == ProviderAccessStatus.CONSENT_REQUIRED.value
    assert p.requests_made == 0

    r_mis = p.discover_with_status("beta query", user_confirmed=True, expected_sanitized_query="alpha query")
    assert r_mis["status"] == "CONSENT_MISMATCH"
    assert p.requests_made == 0

    r_ok = p.discover_with_status("alpha query", user_confirmed=True, expected_sanitized_query="alpha query", expected_target_endpoint=USPTO_ODP_SEARCH_URL)
    assert r_ok["status"] == "OK"
    assert r_ok["total_count"] == 1
    assert r_ok["results"][0].metadata["rag_evidence_eligible"] is False
    assert "alpha+query" in seen_urls[-1]

    # Malformed payloads: non-list bag, non-integer count, boolean count, invalid JSON
    for bad_body in (
        b'{"count": 1, "patentFileWrapperDataBag": "oops"}',
        b'{"count": "bad", "patentFileWrapperDataBag": []}',
        b'{"count": true, "patentFileWrapperDataBag": []}',
        b"{not-json",
    ):
        pb = USPTOOpenDataPortalProvider(api_key="k", transport=lambda r, t, b=bad_body: _mock_http_resp(b, 200), max_retries=0, min_interval_seconds=0.0)
        rb = pb.discover_with_status("q", user_confirmed=True)
        assert rb["status"] == "MALFORMED_RESPONSE"

    # Empty valid response
    pe = USPTOOpenDataPortalProvider(api_key="k", transport=lambda r, t: _mock_http_resp(b'{"count": 0, "patentFileWrapperDataBag": []}', 200), min_interval_seconds=0.0)
    assert pe.discover_with_status("q", user_confirmed=True)["status"] == "OK"
    assert pe.discover_with_status("q", user_confirmed=True)["results"] == []

    # 401/403, 429 Retry-After, Timeout, Offline
    for code, expected in ((401, "ACCESS_BLOCKED"), (403, "ACCESS_BLOCKED")):
        def _http_err(req, timeout, c=code):
            raise HTTPError(req.full_url, c, "Denied", {}, None)
        ph = USPTOOpenDataPortalProvider(api_key="k", transport=_http_err, max_retries=0, min_interval_seconds=0.0)
        assert ph.discover_with_status("q", user_confirmed=True)["status"] == expected

    def _err_429(req, timeout):
        raise HTTPError(req.full_url, 429, "Rate", {"Retry-After": "0.1"}, None)
    p429 = USPTOOpenDataPortalProvider(api_key="k", transport=_err_429, max_retries=1, min_interval_seconds=0.0)
    assert p429.discover_with_status("q", user_confirmed=True)["status"] == "RATE_LIMITED"
    assert p429.requests_made == 2

    def _err_timeout(req, timeout):
        raise TimeoutError("timed out")
    pt = USPTOOpenDataPortalProvider(api_key="k", transport=_err_timeout, max_retries=0, min_interval_seconds=0.0)
    assert pt.discover_with_status("q", user_confirmed=True)["status"] == "TIMEOUT"

    def _err_offline(req, timeout):
        raise URLError("offline")
    po = USPTOOpenDataPortalProvider(api_key="k", transport=_err_offline, max_retries=0, min_interval_seconds=0.0)
    assert po.discover_with_status("q", user_confirmed=True)["status"] == "OFFLINE"

    # Official metadata docs verified date
    st_rep = p.report_status()
    assert st_rep["docs_verified_date"] == "2026-12-27"
    assert st_rep["supports_fulltext"] is False


def test_uspto_odp_apptest_consent_resets_when_query_changes() -> None:
    """Changing external search query from Alpha -> Beta MUST reset consent checkbox to False."""
    at = AppTest.from_file(APP_PATH, default_timeout=20.0)
    at.run()
    # Save a valid local invention so the search & Layer C external discovery panel renders
    at.session_state["current_invention"] = _soil_inv()
    at.run()
    # Enable external discovery checkbox (key="external_discovery_enabled_chk")
    ext_chk = next(c for c in at.checkbox if c.key == "external_discovery_enabled_chk")
    ext_chk.set_value(True)
    at.run()

    # Set Query Alpha and check consent
    q_input = next(ti for ti in at.text_input if "uspto" in ti.label.lower() or "harici" in ti.label.lower() or "sorgu" in ti.label.lower())
    q_input.set_value("soil moisture sensor alpha")
    at.run()

    chk = next(c for c in at.checkbox if c.key and c.key.startswith("external_user_confirmed_chk_"))
    key_alpha = chk.key
    chk.set_value(True)
    at.run()
    assert at.session_state["external_user_confirmed"] is True

    # Change Query to Beta -> binding changes -> consent MUST automatically reset to False!
    q_input2 = next(ti for ti in at.text_input if "uspto" in ti.label.lower() or "harici" in ti.label.lower() or "sorgu" in ti.label.lower())
    q_input2.set_value("robotic gripper beta")
    at.run()
    chk_beta = next(c for c in at.checkbox if c.key and c.key.startswith("external_user_confirmed_chk_"))
    assert chk_beta.key != key_alpha
    assert chk_beta.value is False
    assert at.session_state["external_user_confirmed"] is False


def test_r07f14_all_mandatory_relations_have_bound_actors() -> None:
    """Every mandatory_in_claims=True UR-xx across all 14 R07F_14 scenarios must have bound UF-xx actors."""
    from src.drafting.r07_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R07

    for sc in FROZEN_EVAL_SCENARIOS_R07:
        sid = sc["scenario_id"]
        reg = build_user_disclosure_registry(sc)
        for rel in reg.relations:
            if rel.mandatory_in_claims:
                assert (rel.source_uf_ids or rel.target_uf_ids), (
                    f"{sid} {rel.ur_id} ({rel.relation_subtype}) is mandatory_in_claims=True with NO bound actors!"
                )
        if sid in {"R07F-S01-EN", "R07F-S02-EN"}:
            actorless_spatial = [
                r for r in reg.relations
                if r.relation_type == "SPATIAL_GEOMETRIC" and not r.source_uf_ids and not r.target_uf_ids
            ]
            assert actorless_spatial == [], f"{sid} emitted duplicate actorless spatial relation: {actorless_spatial}"
