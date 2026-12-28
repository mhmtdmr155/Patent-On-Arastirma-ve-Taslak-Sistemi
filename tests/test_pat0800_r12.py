"""Zero-LLM Deterministic Acceptance & Regression Tests for PAT-0800-D01-R12.

Covers:
1. Saved R11-T3 ('Toprak nem sensörünün beslediği bilgiye göre sulama vanası düzenler ve tetikler.'):
   - 'bilgiye göre' adjunct separated from main verb 'düzenler'/'tetikler'.
   - Irrigation valve (UF-05) MUST NOT match as recipient of 'beslediği'.
   - Saved R11-T3 now passes unified JSON+MD clean export with 0 errors.
   - UR-03 (CONTROLS_REGULATES: UF-04 -> UF-05) is PRESERVED_IN_CLAIMS_MECHANICAL on claim=3.
2. When no other claim satisfies UR-02, 'beslediği bilgiye göre' MUST NOT enter mechanical coverage
   (preserved_mechanical=False, status=NEEDS_HUMAN_SEMANTIC_REVIEW, ambiguous_signal_recipient=True,
   no false RECIPIENT_SUBSTITUTION).
3. Explicit wrong recipient & real object participle counterexamples remain blocked on exact claim & span.
4. Turkish source extraction separates FEEDS_SIGNAL ([UF-02, UF-01] -> [UF-04]) and
   CONTROLS_REGULATES ([UF-04] -> [UF-05], cue='düzenleyen'); R07F-S06-TR extracts UF-02 -> UF-03;
   R07F-S05-TR produces ZERO bogus extraction from 'ani yazma trafiğini sınırlayan'.
5. Wrong actor variants on TR CONTROLS_REGULATES (including 'toprak kazığı gövdesi ... sulama vanasını düzenler',
   with 'bilgiye göre' adjunct, and subject-participle 'düzenleyen toprak kazığı gövdesi') block on claim=3
   with TECHNICAL_RELATION_ACTOR_SUBSTITUTION (UF-03); authorized actor variants pass.
6. Production run_modular() D2 repair preserves unaffected Claim 2 (+ referenced_components) byte-identically,
   repair_stage_b_summaries() preserves untouched refs/quotes/offsets/Sections 1-3-4 byte-identically,
   and PROMPT_VERSION_MODULAR_V12_R12 + compute_modular_v12_prompt_sha256() are valid.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import (
    PROMPT_VERSION_MODULAR_V12_R12,
    ModularPatentDraftingPipeline,
    compute_modular_v12_prompt_sha256,
    extract_r02_metadata,
)
from src.drafting.r07_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R07
from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
    render_draft_markdown,
)
from src.drafting.verifier import evaluate_clean_export_gate, verify_patent_draft

ROOT_DIR = Path(__file__).resolve().parent.parent
R10_EX = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R10" / "examples"
R11_EX = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R11" / "examples"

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


def _assert_unified_blocked(draft: dict[str, Any], vr: Any, lang: str = "tr") -> None:
    assert vr.export_as_clean_draft_allowed is False
    md = render_draft_markdown(draft, verification_report=vr)
    ok, _ = evaluate_clean_export_gate(None, vr, rendered_markdown=md, output_language=lang, draft_dict=draft)
    assert ok is False


def _assert_unified_clean(draft: dict[str, Any], vr: Any, lang: str = "tr") -> None:
    errs = [i for i in vr.issues if i.severity in {"ERROR", "CRITICAL"}]
    assert not errs, f"Unexpected errors: {[(i.code, i.field_path, i.message) for i in errs]}"
    assert vr.export_as_clean_draft_allowed is True
    md = render_draft_markdown(draft, verification_report=vr)
    ok, reasons = evaluate_clean_export_gate(None, vr, rendered_markdown=md, output_language=lang, draft_dict=draft)
    assert ok is True, f"Unified gate unexpectedly blocked: {reasons}"


def _make_tr_draft(claim_text: str, dep_claims: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "output_language": "tr",
        "generation_mode": "LLM_ONLY",
        "section_1_title_and_field": {"title": _LIVE_TR_INV["title"], "technical_field": "Sulama ve kontrol sistemleri alanıdır.", "non_binding_cpc_hints": []},
        "section_2_background_and_problem": {"prior_art_references": [], "technical_problem": _LIVE_TR_INV["technical_problem"], "prior_art_limitations": []},
        "section_3_detailed_description": {
            "overview": "Açık arazi sulama kontrol sistemi gömülü şebeke kablosu olmadan çalışır.",
            "user_disclosed_features": list(_LIVE_TR_INV["components"]),
            "components": [{"name": c, "role": "Sistemde görev yapar.", "origin": "USER_DISCLOSED"} for c in _LIVE_TR_INV["components"]],
            "working_mechanism": "Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür; toprak nemi 45 kPa altına düştüğünde telafi uygulanır.",
            "model_technical_suggestions": [],
        },
        "section_4_draft_claims": {
            "independent_claims": [{"claim_number": 1, "claim_text": claim_text, "referenced_components": list(_LIVE_TR_INV["components"])}],
            "dependent_claims": dep_claims or [],
        },
        "assumptions_requiring_user_verification": [],
        "missing_information_and_user_questions": [],
        "legal_disclaimer": DRAFT_LEGAL_DISCLAIMER_TR,
    }


class _ScriptedMockLLM(BaseLLMProvider):
    provider_id = "MOCK_R12"
    model_id = "mock-r12:7b"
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


def test_r12_saved_r11_t3_bilgiye_gore_separated_and_clean() -> None:
    t3 = json.loads((R11_EX / "R11-T3-LIVE_TR_TR_E2E_PRODUCTION.json").read_text(encoding="utf-8"))
    ev_t3 = _ev_from_dict(t3["evidence_bundle"])
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    dd = copy.deepcopy(t3["draft_data"])

    vr = verify_patent_draft(dd, ev_t3, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
    _assert_unified_clean(dd, vr, "tr")

    ur2 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-02")
    assert ur2["relation_subtype"] == "FEEDS_SIGNAL"
    assert ur2.get("substituted_recipient_uf_id") is None
    assert ur2.get("ambiguous_signal_recipient") is True

    ur3 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-03")
    assert ur3["relation_subtype"] == "CONTROLS_REGULATES"
    assert ur3["source_uf_ids"] == ["UF-04"]
    assert ur3["target_uf_ids"] == ["UF-05"]
    assert ur3["status"] == "PRESERVED_IN_CLAIMS_MECHANICAL"
    assert ur3["preserved_mechanical"] is True
    assert ur3["matched_claim_number"] == 3


def test_r12_bilgiye_gore_without_explicit_recipient_not_added_to_mechanical_coverage() -> None:
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    # Single claim with ONLY the adjunct phrase 'beslediği bilgiye göre' and NO explicit FEEDS_SIGNAL recipient!
    dd = _make_tr_draft(
        "Toprak kazığı gövdesi üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü ile "
        "gömülü şebeke kablosu olmadan 45 kPa altına düştüğünde akış kontrol merkezi toprak nem sensörünün "
        "beslediği bilgiye göre sulama vanasını düzenler."
    )
    vr = verify_patent_draft(dd, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
    assert not any(i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION" for i in vr.issues)

    ur2 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-02")
    assert ur2["preserved_mechanical"] is False
    assert ur2["present_in_claims"] is False
    assert ur2["status"] == "NEEDS_HUMAN_SEMANTIC_REVIEW"
    assert ur2["ambiguous_signal_recipient"] is True
    assert ur2["issue_code"] is None

    ur3 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-03")
    assert ur3["relation_subtype"] == "CONTROLS_REGULATES"
    assert ur3["preserved_mechanical"] is True
    assert ur3["status"] == "PRESERVED_IN_CLAIMS_MECHANICAL"


def test_r12_explicit_wrong_recipient_and_real_participle_still_blocked() -> None:
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    cases = (
        (
            "EXPLICIT_SOV",
            "Toprak nem sensörü sulama vanasını besler.",
            "UF-05",
            "sulama vanasını besler",
        ),
        (
            "REAL_PARTICIPLE_VALVE",
            "Toprak nem sensörünün beslediği sulama vanası toprak nemi 45 kPa altına düştüğünde açılır.",
            "UF-05",
            "beslediği sulama vanası",
        ),
        (
            "REAL_PARTICIPLE_BAROMETRIC",
            "Toprak nem sensörünün beslediği barometrik sensör ile yan yana yerleştirilmiştir.",
            "UF-02",
            "beslediği barometrik sensör",
        ),
    )
    for label, c2_txt, exp_uf, exp_frag in cases:
        dd = _make_tr_draft(
            "Toprak kazığı gövdesinde yan yana yerleştirilmiş barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan 45 kPa altına düştüğünde çalışır.",
            dep_claims=[{
                "claim_number": 2,
                "depends_on_claim": 1,
                "claim_text": c2_txt,
                "referenced_components": ["toprak nem sensörü", "barometrik sensör", "sulama vanası"],
            }],
        )
        vr = verify_patent_draft(dd, None, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
        _assert_unified_blocked(dd, vr, "tr")
        errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION"]
        assert len(errs) == 1, label
        assert errs[0].field_path == "section_4.dependent_claims[claim=2]", label
        ur2 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-02")
        assert ur2["substituted_recipient_uf_id"] == exp_uf, label
        sp = ur2["violation_text_span"]
        assert isinstance(sp, dict) and exp_frag in c2_txt[sp["start"] : sp["end"]].lower(), label


def test_r12_tr_source_extraction_controls_vs_feeds_separate() -> None:
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    sig_rels = [r for r in reg.relations if r.relation_type == "SIGNAL_DATA_FLOW"]
    assert [(r.ur_id, r.relation_subtype, r.source_uf_ids, r.target_uf_ids) for r in sig_rels] == [
        ("UR-02", "FEEDS_SIGNAL", ["UF-02", "UF-01"], ["UF-04"]),
        ("UR-03", "CONTROLS_REGULATES", ["UF-04"], ["UF-05"]),
    ]
    assert sig_rels[1].relation_cue_raw in {"düzenleyen", "duzenleyen"}

    s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S06-TR")
    r_s06 = build_user_disclosure_registry(s06)
    f_s06 = [r for r in r_s06.relations if r.relation_type == "SIGNAL_DATA_FLOW" and r.relation_subtype == "FEEDS_SIGNAL"]
    assert len(f_s06) == 1
    assert f_s06[0].source_uf_ids == ["UF-02"]
    assert f_s06[0].target_uf_ids == ["UF-03"]

    s05 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S05-TR")
    r_s05 = build_user_disclosure_registry(s05)
    assert not any(
        r.relation_type == "SIGNAL_DATA_FLOW" and r.relation_cue_raw in {"sınırlayan", "sinirlayan"}
        for r in r_s05.relations
    )


def test_r12_tr_controls_wrong_actor_blocked_and_authorized_passes() -> None:
    t3 = json.loads((R11_EX / "R11-T3-LIVE_TR_TR_E2E_PRODUCTION.json").read_text(encoding="utf-8"))
    ev_t3 = _ev_from_dict(t3["evidence_bundle"])
    reg = build_user_disclosure_registry(_LIVE_TR_INV)

    for label, c3_txt in (
        ("SOV_DIRECT", "Toprak kazığı gövdesi, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler."),
        ("SOV_WITH_ADJUNCT", "Toprak kazığı gövdesi toprak nem sensörünün beslediği bilgiye göre sulama vanasını düzenler."),
        ("SUBJ_PARTICIPLE", "Toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen toprak kazığı gövdesi."),
    ):
        v = copy.deepcopy(t3["draft_data"])
        v["section_4_draft_claims"]["dependent_claims"][1]["claim_text"] = c3_txt
        vr = verify_patent_draft(v, ev_t3, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
        _assert_unified_blocked(v, vr, "tr")
        errs = [i for i in vr.issues if i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION"]
        assert errs, f"Expected ACTOR_SUBSTITUTION for {label}"
        assert errs[0].severity == "ERROR"
        assert errs[0].field_path == "section_4.dependent_claims[claim=3]"
        ur3 = next(d for d in vr.technical_relation_details if d["ur_id"] == "UR-03")
        assert ur3["substituted_actor_uf_id"] == "UF-03"
        assert ur3["matched_claim_number"] == 3

    for label, ok_c3 in (
        ("AUTH_SOV", "Akış kontrol merkezi, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler."),
        ("AUTH_PARTICIPLE", "Toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezi çalışır."),
    ):
        v_ok = copy.deepcopy(t3["draft_data"])
        v_ok["section_4_draft_claims"]["dependent_claims"][1]["claim_text"] = ok_c3
        vr_ok = verify_patent_draft(v_ok, ev_t3, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
        _assert_unified_clean(v_ok, vr_ok, "tr")


def test_r12_targeted_repair_preserves_unaffected_claims_and_refs() -> None:
    assert PROMPT_VERSION_MODULAR_V12_R12 == "PATENT_DRAFT_MODULAR_PROMPT_V12_R12"
    assert len(compute_modular_v12_prompt_sha256()) == 64

    # 1. Stage D2 repair keeps Claim 2 (+ referenced_components) byte-identical
    c2_orig_text = "Toprak kazığı gövdesi ile yan yana yerleştirilen barometrik sensör, toprak nemi 45 kPa altına düştüğünde sulama vanası tetiklenmesini sağlar."
    c2_orig_refs = ["toprak kazığı gövdesi", "barometrik sensör", "sulama vanası"]

    def _d2_handler(req: LLMRequest) -> dict[str, Any]:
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
                    "claim_text": "Toprak kazığı gövdesinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi sulama vanasını düzenler.",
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
                        "claim_text": "Toprak kazığı gövdesi toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler.",
                        "referenced_components": ["toprak kazığı gövdesi", "sulama vanası"],
                        "referenced_feature_ids": ["UF-03", "UF-05"],
                    },
                ]
            }
        if st in {"D2_REPAIR", "STAGE_D2_REPAIR"}:
            return {
                "dependent_claims": [
                    {
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": "DEĞİŞTİRİLMEMELİDİR.",
                        "referenced_components": ["akış kontrol merkezi"],
                        "referenced_feature_ids": ["UF-04"],
                    },
                    {
                        "claim_number": 3,
                        "depends_on_claim": 1,
                        "claim_text": "Akış kontrol merkezi toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler.",
                        "referenced_components": ["akış kontrol merkezi", "sulama vanası"],
                        "referenced_feature_ids": ["UF-04", "UF-05"],
                    },
                ]
            }
        raise AssertionError(f"Unexpected stage: {st}")

    res = ModularPatentDraftingPipeline(None, llm_provider=_ScriptedMockLLM(_d2_handler)).run_modular(
        _LIVE_TR_INV, mode="LLM_ONLY", output_language="tr", split_stage_d=True, enable_single_repair=True
    )
    assert res.prompt_version.startswith("PATENT_DRAFT_MODULAR_PROMPT_V1")
    ra = extract_r02_metadata(res)["repair_audit"]
    assert ra["target_stage"] == "STAGE_D2_REPAIR"
    assert ra["repaired_claim_numbers"] == [3]
    assert ra["preserved_unaffected_claim_numbers"] == [2]
    assert ra["accepted"] is True
    deps = res.draft_data["section_4_draft_claims"]["dependent_claims"]
    assert deps[0]["claim_text"] == c2_orig_text
    assert deps[0]["referenced_components"] == c2_orig_refs
    assert res.verification_report.export_as_clean_draft_allowed is True

    # 2. Stage B repair keeps untouched metadata/quotes/offsets/Sections 1-3-4 byte-identical
    t4_full = json.loads((R10_EX / "R10-T4-LIVE_TR_TR_E2E_PIPELINE.json").read_text(encoding="utf-8"))
    ev_t4 = _ev_from_dict(t4_full["evidence_bundle"])
    dd_t4 = copy.deepcopy(t4_full["draft_data"])
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    vr0 = verify_patent_draft(dd_t4, ev_t4, _inv_blob(_LIVE_TR_INV), fact_registry=reg)
    sb_errs = [i for i in vr0.issues if "prior_art_references[0]" in i.field_path and i.severity == "ERROR"]
    mock_sb = _ScriptedMockLLM(lambda req: {
        "repaired_summaries": [{
            "ref_index": 0,
            "disclosed_feature": "Bir akış kontrol merkezi, barometrik sensör, en az bir küresel vana düzeneği ve hesaplama cihazı içerebilir.",
            "relevance_to_invention": "Bu özellik sulama sistemindeki akış kontrol merkezi yapısıyla ilgilidir.",
        }]
    })
    cand, info, _ = ModularPatentDraftingPipeline(None, llm_provider=mock_sb).repair_stage_b_summaries(
        dd_t4, ev_t4, reg, sb_errs, output_language="tr"
    )
    assert cand is not None and info["invariants_ok"] is True and info["fallback_used"] is False
    rb = dd_t4["section_2_background_and_problem"]["prior_art_references"][0]
    ra_ref = cand["section_2_background_and_problem"]["prior_art_references"][0]
    for k in ("evidence_id", "publication_number", "claim_number", "chunk_id", "section_type", "quote", "quote_start_char", "quote_end_char", "quote_span_id"):
        assert rb.get(k) == ra_ref.get(k)
    for sec_k in ("section_1_title_and_field", "section_3_detailed_description", "section_4_draft_claims"):
        assert dd_t4[sec_k] == cand[sec_k]
