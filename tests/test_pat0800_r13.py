"""PAT-0800-D01-R13 Focused Deterministic Test Suite.

Covers all 5 R13 verification goals:
1) R12 live Flow 1 Claim 2 fixture ('barometrik sensör ile beslenir') is blocked;
   authorized active + valid passive TR/EN claims pass; wrong passive/actor claims remain blocked.
2) `build_directed_relation_table()` produces domain-agnostic separated DATA / SIGNAL FLOW
   and CONTROL / REGULATION sections in TR and EN (including non-irrigation R07F-S06-TR).
3) `run_modular()` D2 repair omits broken wrong-direction claim (no echo), repairs ONLY the
   failing claim number, preserves unaffected claims (with referenced_components) and Stage B
   quotes/offsets byte-identically, and records PROMPT_VERSION_MODULAR_V13_R13 + STAGE_D2_REPAIR_V5_R13.
4) Standalone `audit_component_role_directions()` catches R12 Flow 1 Section 3 role confusion
   (`toprak nem sensörü` and `sulama vanası`), passes clean directed roles and valid passive hub roles,
   and stays decoupled from `verify_patent_draft()` so R09 `R07F-S02-TR` does not regress.
5) `src/ui/rag_draft_view.py` warning report download includes `prompt_version`,
   `architecture_variant`, `model_id`, `model_version`, `repair_audit`, and `stage_trace_summary`,
   while both R12 TR relation fixes remain intact.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.llm_provider import LLMRequest, LLMResponse, ProviderHealth, ProviderUsage
from src.drafting.modular_pipeline import (
    PROMPT_VERSION_MODULAR_V13_R13,
    ModularPatentDraftingPipeline,
    build_directed_relation_table,
    compute_modular_v13_prompt_sha256,
    extract_r02_metadata,
)
from src.drafting.r07_canonical_scenarios import FROZEN_EVAL_SCENARIOS_R07
from src.drafting.relation_verifier import audit_component_role_directions
from src.drafting.schemas import ContextBudgetReport, EvidenceBundle, EvidenceItem, render_draft_markdown
from src.drafting.verifier import evaluate_clean_export_gate, verify_patent_draft

R11_EX = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R11" / "examples"

_LIVE_TR_INV = {
    "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
    "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
    "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
    "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
    "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
}

_R12_CLAIM2_BROKEN = (
    "Toprak nem sensörü barometrik sensöre yan yana yerleştirilmiş olup, "
    "atmosfer basıncını ölçen barometrik sensör ile beslenir."
)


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


class _ScriptedMockLLM:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.provider_id = "MOCK"
        self.model_id = "mock-r13"
        self.is_mock = True
        self.calls: list[LLMRequest] = []

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(
            provider_id="MOCK",
            available=True,
            status="AVAILABLE",
            model_id="mock-r13",
            model_version="1.0",
            is_mock=True,
            detail="ok",
        )

    def generate(self, req: LLMRequest) -> LLMResponse:
        self.calls.append(req)
        payload = self.handler(req)
        return LLMResponse(
            ok=True,
            raw_text=json.dumps(payload, ensure_ascii=False),
            provider_id="MOCK",
            model_id="mock-r13",
            model_version="1.0",
            is_mock=True,
            done_reason="stop",
            latency_ms=1.0,
            usage=ProviderUsage(input_tokens=100, output_tokens=50, total_tokens=150, is_exact=True),
        )


def test_r13_claim2_fixture_direction_and_passive_cases() -> None:
    t3 = json.loads((R11_EX / "R11-T3-LIVE_TR_TR_E2E_PRODUCTION.json").read_text(encoding="utf-8"))
    ev = _ev_from_dict(t3["evidence_bundle"])
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    blob = _inv_blob(_LIVE_TR_INV)

    def _check(c2_text: str, c3_text: str = "Akış kontrol merkezi, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler."):
        dd = copy.deepcopy(t3["draft_data"])
        dd["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = c2_text
        dd["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = [
            "toprak nem sensörü",
            "barometrik sensör",
            "akış kontrol merkezi",
        ]
        dd["section_4_draft_claims"]["dependent_claims"][1]["claim_text"] = c3_text
        dd["section_4_draft_claims"]["dependent_claims"][1]["referenced_components"] = [
            "akış kontrol merkezi",
            "sulama vanası",
        ]
        vr = verify_patent_draft(dd, ev, blob, fact_registry=reg)
        md = render_draft_markdown(dd, verification_report=vr)
        ok, _ = evaluate_clean_export_gate(None, vr, rendered_markdown=md, output_language="tr", draft_dict=dd)
        return ok, [i for i in vr.issues if i.severity == "ERROR"]

    # R12 live broken Claim 2 must stay blocked on claim=2
    ok_bad, errs_bad = _check(_R12_CLAIM2_BROKEN)
    assert ok_bad is False
    assert any(
        i.code == "TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION" and "claim=2" in i.field_path
        for i in errs_bad
    )

    # Valid active data flow passes
    ok_act, errs_act = _check(
        "Toprak nem sensörü ve barometrik sensör yan yana yerleştirilip akış kontrol merkezini besler."
    )
    assert ok_act is True, errs_act

    # Valid passive data flow passes (hub is fed by both sensors)
    ok_pas, errs_pas = _check(
        "Akış kontrol merkezi, yan yana yerleştirilen barometrik sensör ve toprak nem sensörü ile beslenir."
    )
    assert ok_pas is True, errs_pas

    # Valid passive control flow passes (valve is regulated by hub)
    ok_cpas, errs_cpas = _check(
        "Toprak nem sensörü ve barometrik sensör akış kontrol merkezini besler.",
        "Sulama vanası, toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi tarafından düzenlenir.",
    )
    assert ok_cpas is True, errs_cpas

    # R12 regressions preserved: 'beslediği bilgiye göre' passes; wrong actor on 'düzenler' blocked
    ok_r12_bg, errs_r12_bg = _check(
        "Toprak nem sensörü ve barometrik sensör akış kontrol merkezini besler.",
        "Toprak nem sensörünün beslediği bilgiye göre sulama vanası akış kontrol merkezi tarafından düzenlenir.",
    )
    assert ok_r12_bg is True, errs_r12_bg

    ok_wa, errs_wa = _check(
        "Toprak nem sensörü ve barometrik sensör akış kontrol merkezini besler.",
        "Toprak kazığı gövdesi, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler.",
    )
    assert ok_wa is False
    assert any(i.code == "TECHNICAL_RELATION_ACTOR_SUBSTITUTION" and "claim=3" in i.field_path for i in errs_wa)


def test_r13_directed_relation_table_domain_agnostic() -> None:
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    tbl_tr = build_directed_relation_table(reg_tr, "tr")
    assert "A. DATA / SIGNAL FLOW" in tbl_tr
    assert "B. CONTROL / REGULATION" in tbl_tr
    assert "akış kontrol merkezi" in tbl_tr
    assert "sulama vanası" in tbl_tr
    assert "VERİ KAYNAĞI" in tbl_tr
    assert "KONTROL EDİLEN HEDEF" in tbl_tr
    assert "[UF-" not in tbl_tr and "[UR-" not in tbl_tr

    # Non-irrigation robotic gripper scenario (R07F-S06-TR)
    s06 = next(s for s in FROZEN_EVAL_SCENARIOS_R07 if s["scenario_id"] == "R07F-S06-TR")
    reg_s06 = build_user_disclosure_registry(s06)
    tbl_s06 = build_directed_relation_table(reg_s06, "tr")
    assert "sulama" not in tbl_s06.lower()
    assert "toprak" not in tbl_s06.lower()
    assert "UF-" not in tbl_s06 and "UR-" not in tbl_s06
    assert compute_modular_v13_prompt_sha256() != ""
    assert PROMPT_VERSION_MODULAR_V13_R13 == "PATENT_DRAFT_MODULAR_PROMPT_V13_R13"


def test_r13_d2_repair_no_echo_and_preserves_unaffected_and_stage_b() -> None:
    t3 = json.loads((R11_EX / "R11-T3-LIVE_TR_TR_E2E_PRODUCTION.json").read_text(encoding="utf-8"))
    ev = _ev_from_dict(t3["evidence_bundle"])
    raw_quote_before = ev.evidence_items[0].original_text
    c3_orig_text = "Akış kontrol merkezi, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler."
    c3_orig_refs = ["akış kontrol merkezi", "sulama vanası"]

    captured: dict[str, LLMRequest] = {}

    def _handler(req: LLMRequest) -> dict[str, Any]:
        st = str((req.metadata or {}).get("stage") or "")
        captured[st] = req
        if st == "B":
            span_enum = (
                (((req.response_schema or {}).get("properties") or {}).get("prior_art_analyses") or {})
                .get("items", {})
                .get("properties", {})
                .get("quote_span_id", {})
                .get("enum", [])
            )
            first_span = next((s for s in span_enum if isinstance(s, str)), None)
            return {
                "prior_art_analyses": [
                    {
                        "statement_id": "PA-01",
                        "evidence_id": ev.evidence_items[0].evidence_id,
                        "quote_span_id": first_span,
                        "disclosed_feature": "Barometrik sensör ve akış kontrol merkezi ile sulama sistemi.",
                        "relevance_to_invention": "Toprak nemine göre su akışını düzenlemeye yardımcı olabilir.",
                        "support_status": "SUPPORTED_BY_PASSAGE",
                        "human_review_required": True,
                    }
                ]
            }
        if st == "C":
            return {
                "title": _LIVE_TR_INV["title"],
                "technical_field": "Toprak nem ve telafi sistemleri.",
                "technical_problem": _LIVE_TR_INV["technical_problem"],
                "overview": "Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçen sistem, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler.",
                "components": [
                    {"name": "toprak nem sensörü", "feature_id": "UF-01", "role": "Toprak nemini ölçer ve akış kontrol merkezini besler.", "origin": "USER_DISCLOSED"},
                    {"name": "barometrik sensör", "feature_id": "UF-02", "role": "Atmosfer basıncını ölçer ve akış kontrol merkezini besler.", "origin": "USER_DISCLOSED"},
                    {"name": "toprak kazığı gövdesi", "feature_id": "UF-03", "role": "Sensörlerin yan yana yerleştirildiği gövdedir.", "origin": "USER_DISCLOSED"},
                    {"name": "akış kontrol merkezi", "feature_id": "UF-04", "role": "Sensörlerden beslenir ve sulama vanasını düzenler.", "origin": "USER_DISCLOSED"},
                    {"name": "sulama vanası", "feature_id": "UF-05", "role": "Akış kontrol merkezi tarafından düzenlenir.", "origin": "USER_DISCLOSED"},
                ],
                "working_mechanism": "Barometrik sensör ve toprak nem sensörü akış kontrol merkezini besler; toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi sulama vanasını düzenler.",
                "model_technical_suggestions": [],
                "assumptions_requiring_user_verification": [],
                "missing_information_and_user_questions": [],
            }
        if st == "D1":
            return {
                "independent_claim": {
                    "claim_number": 1,
                    "claim_text": "Toprak kazığı gövdesi üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem sensörü, gömülü şebeke kablosu olmadan toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
                    "referenced_components": ["toprak kazığı gövdesi", "barometrik sensör", "toprak nem sensörü", "akış kontrol merkezi", "sulama vanası"],
                    "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04", "UF-05", "UC-01", "UC-02"],
                }
            }
        if st == "D2":
            return {
                "dependent_claims": [
                    {
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": _R12_CLAIM2_BROKEN,
                        "referenced_components": ["toprak nem sensörü", "barometrik sensör"],
                        "referenced_feature_ids": ["UF-01", "UF-02"],
                    },
                    {
                        "claim_number": 3,
                        "depends_on_claim": 1,
                        "claim_text": c3_orig_text,
                        "referenced_components": list(c3_orig_refs),
                        "referenced_feature_ids": ["UF-04", "UF-05"],
                    },
                ]
            }
        if st == "STAGE_D2_REPAIR":
            return {
                "dependent_claims": [
                    {
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": "Toprak nem sensörü ve barometrik sensör, toprak kazığı gövdesi üzerinde yan yana yerleştirilip akış kontrol merkezini besler.",
                        "referenced_components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi"],
                        "referenced_feature_ids": ["UF-01", "UF-02", "UF-03", "UF-04"],
                    }
                ]
            }
        raise AssertionError(f"Unexpected stage: {st}")

    llm = _ScriptedMockLLM(_handler)
    res = ModularPatentDraftingPipeline(None, llm_provider=llm).run_modular(
        _LIVE_TR_INV,
        mode="RAG",
        output_language="tr",
        split_stage_d=True,
        enable_single_repair=True,
        prebuilt_evidence_bundle=ev,
    )
    assert res.prompt_version == PROMPT_VERSION_MODULAR_V13_R13
    r02m = extract_r02_metadata(res)
    assert r02m["architecture_variant"] == "MODULAR_V13_R13"
    ra = r02m["repair_audit"]
    assert ra["target_stage"] == "STAGE_D2_REPAIR"
    assert ra["repaired_claim_numbers"] == [2]
    assert ra["preserved_unaffected_claim_numbers"] == [3]
    assert ra["accepted"] is True

    # Stage C and D2 initial MUST include authorized directed relation table
    assert "İZİNLİ YÖNLÜ İLİŞKİ TABLOSU" in captured["C"].user_prompt
    assert "İZİNLİ YÖNLÜ İLİŞKİ TABLOSU" in captured["D2"].user_prompt
    # Stage D2 repair MUST use V5_R13 schema and MUST NOT echo broken Claim 2 wording
    rep_req = captured["STAGE_D2_REPAIR"]
    assert rep_req.schema_version == "STAGE_D2_REPAIR_V5_R13"
    assert "İZİNLİ YÖNLÜ İLİŞKİ TABLOSU" in rep_req.user_prompt
    assert _R12_CLAIM2_BROKEN not in rep_req.user_prompt
    assert _R12_CLAIM2_BROKEN not in rep_req.system_prompt
    assert "PREVIOUS CLAIM 2" not in rep_req.system_prompt

    # Unaffected Claim 3 & Stage B verbatim quote / offsets stay untouched
    deps = res.draft_data["section_4_draft_claims"]["dependent_claims"]
    assert deps[1]["claim_text"] == c3_orig_text
    assert deps[1]["referenced_components"] == c3_orig_refs
    ref0 = res.draft_data["section_2_background_and_problem"]["prior_art_references"][0]
    assert ref0["quote"] == raw_quote_before[ref0["quote_start_char"] : ref0["quote_end_char"]]
    assert isinstance(ref0["quote_start_char"], int) and ref0["quote_end_char"] > ref0["quote_start_char"]
    assert ref0.get("quote_span_id")
    assert res.verification_report.export_as_clean_draft_allowed is True
    assert audit_component_role_directions(res.draft_data, build_user_disclosure_registry(_LIVE_TR_INV)) == []


def test_r13_audit_component_role_directions_standalone() -> None:
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    bad_draft = {
        "section_3_detailed_description": {
            "components": [
                {"name": "toprak nem sensörü", "feature_id": "UF-01", "role": "Toprak nemi 45 kPa altına düştüğünü algılar ve akış kontrol merkezine beslenir."},
                {"name": "barometrik sensör", "feature_id": "UF-02", "role": "Barometrik basınç ölçer ve toprak nem sensörünün yan yana yerleştirilmesini sağlar."},
                {"name": "toprak kazığı gövdesi", "feature_id": "UF-03", "role": "Sensörlerin yerleştirildiği platformu oluşturur."},
                {"name": "akış kontrol merkezi", "feature_id": "UF-04", "role": "Sensörlerden beslenir ve sulama vanası tetiklenmesini düzenler."},
                {"name": "sulama vanası", "feature_id": "UF-05", "role": "Akış kontrol merkezine beslenir ve toprak nemi 45 kPa altına düştüğünde açılır."},
            ]
        }
    }
    hits = audit_component_role_directions(bad_draft, reg)
    hit_fids = {h["feature_id"] for h in hits}
    assert "UF-01" in hit_fids
    assert "UF-05" in hit_fids
    assert "UF-02" not in hit_fids
    assert "UF-04" not in hit_fids
    assert all(h["code"] == "COMPONENT_ROLE_DIRECTION_CONFUSION" for h in hits)

    good_draft = {
        "section_3_detailed_description": {
            "components": [
                {"name": "toprak nem sensörü", "feature_id": "UF-01", "role": "Toprak nemini ölçer ve akış kontrol merkezini besler."},
                {"name": "barometrik sensör", "feature_id": "UF-02", "role": "Atmosfer basıncını ölçer ve akış kontrol merkezini besler."},
                {"name": "toprak kazığı gövdesi", "feature_id": "UF-03", "role": "Sensörlerin yan yana yerleştirildiği gövdeyi oluşturur."},
                {"name": "akış kontrol merkezi", "feature_id": "UF-04", "role": "Sensörler tarafından beslenir ve sulama vanasını düzenler."},
                {"name": "sulama vanası", "feature_id": "UF-05", "role": "Akış kontrol merkezi tarafından düzenlenir."},
            ]
        }
    }
    assert audit_component_role_directions(good_draft, reg) == []


def test_r13_warning_json_payload_contains_metadata_fields() -> None:
    src = (ROOT_DIR / "src" / "ui" / "rag_draft_view.py").read_text(encoding="utf-8")
    for key in (
        '"prompt_version": last_res.get("prompt_version")',
        '"architecture_variant": r02m_ui.get("architecture_variant")',
        '"model_id": last_res.get("model_id")',
        '"model_version": last_res.get("model_version")',
        '"repair_audit": r02m_ui.get("repair_audit")',
        '"stage_trace_summary": r02m_ui.get("stage_trace_summary")',
    ):
        assert key in src, f"Missing warning report metadata key: {key}"
