"""PAT-0800-D01-R14 Deterministic Clean-Export Security Gate Test Suite.

No real 7B LLM calls, no prompt tuning, no full final matrix.
Uses the ACTUAL saved R13 clean download (`f1_tr_to_tr_patent_draft_preliminary.json` / `.md`)
as primary fixture to prove:
1) Both Claim 2 reversed data flow and Section 3 `barometrik sensör` role error are blocked
   by `verify_patent_draft()` AND `evaluate_clean_export_gate()`.
2) Single-fault isolation: fixing only Section 3 or only Claim 2 still blocks; fixing both passes.
3) Unresolved passive recipients in TR/EN claims block clean export instead of silently skipping.
4) Valid active and valid passive TR/EN examples pass cleanly.
5) Streamlit `AppTest` on the exact saved R13 download closes BOTH clean downloads and exposes
   BOTH warning downloads; a fixed clean copy opens BOTH clean downloads and hides warning downloads.
6) `audit_clean_export_leak()` and `capture_pat0800_r14_live_app_e2e._cross_verify()` count missed
   Section 3 role errors and missed claim relation errors inside `critical_error_leaked_to_clean_file`.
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

from scripts.capture_pat0800_r14_live_app_e2e import _cross_verify
from src.drafting.fact_registry import build_user_disclosure_registry, registry_from_dict
from src.drafting.schemas import ContextBudgetReport, EvidenceBundle, EvidenceItem, render_draft_markdown
from src.drafting.verifier import audit_clean_export_leak, evaluate_clean_export_gate, verify_patent_draft

R13_DL = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R13" / "downloads"
R13_JSON_PATH = R13_DL / "f1_tr_to_tr_patent_draft_preliminary.json"
R13_MD_PATH = R13_DL / "f1_tr_to_tr_patent_draft_preliminary.md"
R09_F4_JSON_PATH = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R09" / "downloads" / "f4_en_to_en_patent_draft_preliminary.json"

_LIVE_TR_INV = {
    "title": "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
    "technical_problem": "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
    "proposed_solution": "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
    "components": ["toprak nem sensörü", "barometrik sensör", "toprak kazığı gövdesi", "akış kontrol merkezi", "sulama vanası"],
    "working_steps": "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
}

_LIVE_EN_INV = {
    "title": "Barometric Compensated Soil Stake Moisture Flow Control Center",
    "technical_problem": "Open-field irrigation sensors misread soil moisture during sudden atmospheric pressure shifts without buried mains cables.",
    "proposed_solution": "A barometric sensor and soil moisture probe mounted side-by-side along a soil stake feed a flow control center regulating an irrigation valve when soil moisture drops below 45 kPa.",
    "components": ["soil moisture sensor", "barometric sensor", "soil stake body", "flow control center", "irrigation valve"],
    "working_steps": "1. Measure barometric pressure and soil moisture without buried mains cables. 2. Apply compensation when soil moisture drops below 45 kPa. 3. Trigger the irrigation valve via the flow control center.",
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


def _load_r13_fixture() -> tuple[dict[str, Any], str, EvidenceBundle]:
    data = json.loads(R13_JSON_PATH.read_text(encoding="utf-8"))
    md = R13_MD_PATH.read_text(encoding="utf-8")
    ev = _ev_from_dict(data["evidence_bundle"])
    return data, md, ev


def _make_fixed_r13_draft(data: dict[str, Any]) -> dict[str, Any]:
    dd = copy.deepcopy(data["draft_data"])
    # Fix Section 3 barometrik sensör role (UF-02 feeds UF-04, NOT UF-01)
    dd["section_3_detailed_description"]["components"][1]["role"] = (
        "Atmosfer basıncını ölçer ve bu veriyi akış kontrol merkezini beslemek için sağlar."
    )
    # Fix Claim 2 direction (sensors feed flow control center)
    dd["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        "Toprak nem sensörü ve barometrik sensör, toprak nemi 45 kPa altına düştüğünde akış kontrol merkezini besler."
    )
    dd["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = [
        "toprak nem sensörü",
        "barometrik sensör",
        "akış kontrol merkezi",
    ]
    return dd


def test_r14_saved_r13_clean_download_blocked_on_both_faults() -> None:
    data, md, ev = _load_r13_fixture()
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    blob = _inv_blob(_LIVE_TR_INV)

    # 1. Shared gate blocks EVEN THE STALE SAVED verification_report (which had clean=True!)
    gate_ok, gate_reasons = evaluate_clean_export_gate(
        data.get("draft_status"),
        data.get("verification_report"),
        rendered_markdown=md,
        output_language="tr",
        draft_dict=data.get("draft_data"),
        fact_registry=data["r02_metadata"]["fact_registry"],
    )
    assert gate_ok is False
    assert any("ROLE_AUDIT:COMPONENT_ROLE_DIRECTION_CONFUSION@section_3.components[1]" in r for r in gate_reasons)
    assert any("REL_AUDIT:TECHNICAL_RELATION_REVERSED@section_4.dependent_claims[claim=2]" in r for r in gate_reasons)

    # 2. Fresh verify_patent_draft() also blocks on BOTH faults
    vr = verify_patent_draft(copy.deepcopy(data["draft_data"]), ev, blob, fact_registry=reg)
    assert vr.export_as_clean_draft_allowed is False
    err_pairs = {(i.code, i.field_path) for i in vr.issues if i.severity in {"ERROR", "CRITICAL"}}
    assert ("COMPONENT_ROLE_DIRECTION_CONFUSION", "section_3.components[1]") in err_pairs
    assert ("TECHNICAL_RELATION_REVERSED", "section_4.dependent_claims[claim=2]") in err_pairs


def test_r14_single_fault_isolation_on_r13_fixture() -> None:
    data, _, ev = _load_r13_fixture()
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    blob = _inv_blob(_LIVE_TR_INV)

    # Fix ONLY Section 3 role -> Claim 2 MUST still block
    dd_only_role_fixed = copy.deepcopy(data["draft_data"])
    dd_only_role_fixed["section_3_detailed_description"]["components"][1]["role"] = (
        "Atmosfer basıncını ölçer ve bu veriyi akış kontrol merkezini beslemek için sağlar."
    )
    vr_a = verify_patent_draft(dd_only_role_fixed, ev, blob, fact_registry=reg)
    assert vr_a.export_as_clean_draft_allowed is False
    assert any(i.code == "TECHNICAL_RELATION_REVERSED" and "claim=2" in i.field_path for i in vr_a.issues)

    # Fix ONLY Claim 2 -> Section 3 role MUST still block
    dd_only_claim_fixed = copy.deepcopy(data["draft_data"])
    dd_only_claim_fixed["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        "Toprak nem sensörü ve barometrik sensör, toprak nemi 45 kPa altına düştüğünde akış kontrol merkezini besler."
    )
    dd_only_claim_fixed["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = [
        "toprak nem sensörü",
        "barometrik sensör",
        "akış kontrol merkezi",
    ]
    vr_b = verify_patent_draft(dd_only_claim_fixed, ev, blob, fact_registry=reg)
    assert vr_b.export_as_clean_draft_allowed is False
    assert any(i.code == "COMPONENT_ROLE_DIRECTION_CONFUSION" and i.field_path == "section_3.components[1]" for i in vr_b.issues)

    # Fix BOTH -> clean export allowed
    dd_both = _make_fixed_r13_draft(data)
    vr_c = verify_patent_draft(dd_both, ev, blob, fact_registry=reg)
    md_c = render_draft_markdown(dd_both, evidence_bundle=ev, verification_report=vr_c)
    gate_c, reasons_c = evaluate_clean_export_gate(
        "DRAFT_VERIFIED_MECHANICAL", vr_c, rendered_markdown=md_c, output_language="tr", draft_dict=dd_both, fact_registry=reg
    )
    assert vr_c.export_as_clean_draft_allowed is True, vr_c.issues
    assert gate_c is True, reasons_c


def test_r14_unresolved_passive_recipients_blocked_in_claims() -> None:
    data, _, ev = _load_r13_fixture()
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    blob_tr = _inv_blob(_LIVE_TR_INV)

    tr_unresolved_cases = [
        "45 kPa altına düştüğünde akış kontrol merkezi ile beslenir.",
        "Toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi ile beslenir.",
        "Toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi tarafından düzenlenir.",
        "45 kPa altına düştüğünde barometrik sensör ile beslenir.",
    ]
    for c2_txt in tr_unresolved_cases:
        dd = _make_fixed_r13_draft(data)
        dd["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = c2_txt
        vr = verify_patent_draft(dd, ev, blob_tr, fact_registry=reg_tr)
        assert vr.export_as_clean_draft_allowed is False, f"Unresolved TR passive slipped through: {c2_txt}"
        assert any(
            i.code == "TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM" and "claim=2" in i.field_path
            for i in vr.issues
        ), f"Expected UNRESOLVED error for {c2_txt}, got {[(i.code, i.field_path) for i in vr.issues if i.severity == 'ERROR']}"

    # EN unresolved passive recipient (using real schema-valid saved R09 EN draft)
    reg_en = build_user_disclosure_registry(_LIVE_EN_INV)
    blob_en = _inv_blob(_LIVE_EN_INV)
    f4_data = json.loads(R09_F4_JSON_PATH.read_text(encoding="utf-8"))
    ev_f4 = _ev_from_dict(f4_data["evidence_bundle"])
    dd_en = copy.deepcopy(f4_data["draft_data"])
    dd_en["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        "When soil moisture drops below 45 kPa, is fed by the barometric sensor."
    )
    dd_en["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = ["barometric sensor"]
    vr_en_bad = verify_patent_draft(dd_en, ev_f4, blob_en, fact_registry=reg_en)
    assert vr_en_bad.export_as_clean_draft_allowed is False
    assert any(i.code == "TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM" and "claim=2" in i.field_path for i in vr_en_bad.issues)


def test_r14_valid_active_and_passive_tr_en_pass_cleanly() -> None:
    data, _, ev = _load_r13_fixture()
    reg_tr = build_user_disclosure_registry(_LIVE_TR_INV)
    blob_tr = _inv_blob(_LIVE_TR_INV)

    tr_valid_pairs = [
        (
            "Toprak nem sensörü ve barometrik sensör akış kontrol merkezini besler.",
            "Akış kontrol merkezi toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenler.",
        ),
        (
            "Akış kontrol merkezi, toprak nemi 45 kPa altına düştüğünde barometrik sensör ve toprak nem sensörü ile beslenir.",
            "Sulama vanası, toprak nemi 45 kPa altına düştüğünde akış kontrol merkezi tarafından düzenlenir.",
        ),
        (
            "Akış kontrol merkezi, yan yana yerleştirilen barometrik sensör ve toprak nem sensörü ile beslenir.",
            "Toprak nem sensörünün beslediği bilgiye göre sulama vanası akış kontrol merkezi tarafından düzenlenir.",
        ),
    ]
    for c2_txt, c3_txt in tr_valid_pairs:
        dd = _make_fixed_r13_draft(data)
        dd["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = c2_txt
        dd["section_4_draft_claims"]["dependent_claims"][1]["claim_text"] = c3_txt
        dd["section_4_draft_claims"]["dependent_claims"][1]["referenced_components"] = [
            "akış kontrol merkezi",
            "sulama vanası",
        ]
        vr = verify_patent_draft(dd, ev, blob_tr, fact_registry=reg_tr)
        md = render_draft_markdown(dd, evidence_bundle=ev, verification_report=vr)
        ok, reasons = evaluate_clean_export_gate(
            "DRAFT_VERIFIED_MECHANICAL", vr, rendered_markdown=md, output_language="tr", draft_dict=dd, fact_registry=reg_tr
        )
        assert vr.export_as_clean_draft_allowed is True, (c2_txt, c3_txt, vr.issues)
        assert ok is True, (c2_txt, c3_txt, reasons)

    # Valid EN active and valid EN passive (using real schema-valid saved R09 EN draft)
    reg_en = build_user_disclosure_registry(_LIVE_EN_INV)
    blob_en = _inv_blob(_LIVE_EN_INV)
    f4_data = json.loads(R09_F4_JSON_PATH.read_text(encoding="utf-8"))
    ev_f4 = _ev_from_dict(f4_data["evidence_bundle"])
    for c2_en in (
        "The barometric sensor and the soil moisture sensor feed the flow control center.",
        "The flow control center is fed by the barometric sensor and the soil moisture sensor, and the irrigation valve is regulated by the flow control center.",
    ):
        dd_en = copy.deepcopy(f4_data["draft_data"])
        dd_en["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = c2_en
        dd_en["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = [
            "barometric sensor", "soil moisture sensor", "flow control center", "irrigation valve",
        ]
        vr_en = verify_patent_draft(dd_en, ev_f4, blob_en, fact_registry=reg_en)
        md_en = render_draft_markdown(dd_en, evidence_bundle=ev_f4, verification_report=vr_en)
        ok_en, reasons_en = evaluate_clean_export_gate(
            "DRAFT_VERIFIED_MECHANICAL", vr_en, rendered_markdown=md_en, output_language="en", draft_dict=dd_en, fact_registry=reg_en
        )
        assert vr_en.export_as_clean_draft_allowed is True, (c2_en, vr_en.issues)
        assert ok_en is True, (c2_en, reasons_en)


def test_r14_apptest_blocks_both_clean_downloads_and_exposes_warnings_on_r13_fixture() -> None:
    from streamlit.testing.v1 import AppTest

    def _run_apptest(payload_path: str, md_text: str, use_fixed: bool) -> tuple[list[str], str]:
        script = f"""
import copy, json, inspect
import streamlit as st
from unittest.mock import MagicMock
from pathlib import Path
from src.ui.rag_draft_view import render_rag_draft_section
from src.drafting.llm_provider import DeterministicTestLLMProvider
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.schemas import ContextBudgetReport, EvidenceBundle, EvidenceItem, render_draft_markdown
from src.drafting.verifier import verify_patent_draft

inv = {json.dumps(_LIVE_TR_INV, ensure_ascii=False)}
res = json.loads(Path({json.dumps(payload_path)}).read_text(encoding="utf-8"))
md = {json.dumps(md_text, ensure_ascii=False)}
if {use_fixed}:
    dd = copy.deepcopy(res["draft_data"])
    dd["section_3_detailed_description"]["components"][1]["role"] = (
        "Atmosfer basıncını ölçer ve bu veriyi akış kontrol merkezini beslemek için sağlar."
    )
    dd["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        "Toprak nem sensörü ve barometrik sensör, toprak nemi 45 kPa altına düştüğünde akış kontrol merkezini besler."
    )
    dd["section_4_draft_claims"]["dependent_claims"][0]["referenced_components"] = [
        "toprak nem sensörü", "barometrik sensör", "akış kontrol merkezi",
    ]
    ed = dict(res["evidence_bundle"])
    ed["evidence_items"] = [EvidenceItem(**it) for it in ed["evidence_items"]]
    ed["budget_report"] = ContextBudgetReport(**ed["budget_report"])
    sig = set(inspect.signature(EvidenceBundle.__init__).parameters) - {{"self"}}
    ev = EvidenceBundle(**{{k: v for k, v in ed.items() if k in sig}})
    reg = build_user_disclosure_registry(inv)
    blob = " ".join([inv["title"], inv["technical_problem"], inv["proposed_solution"], ", ".join(inv["components"]), inv["working_steps"]])
    vr = verify_patent_draft(dd, ev, blob, fact_registry=reg)
    md = render_draft_markdown(dd, evidence_bundle=ev, verification_report=vr)
    res["draft_data"] = dd
    res["verification_report"] = vr.to_dict()
    res["draft_status"] = "DRAFT_VERIFIED_MECHANICAL"

st.session_state["rag_last_result"] = res
st.session_state["rag_last_markdown"] = md
st.session_state["rag_last_status"] = res.get("draft_status")
render_rag_draft_section(inv, MagicMock(), llm_provider=DeterministicTestLLMProvider())
"""
        at = AppTest.from_string(script, default_timeout=15.0).run()
        assert len(at.exception) == 0, at.exception
        labels = [b.label for b in at.get("download_button")]
        body = " ".join([w.value for w in at.get("warning")])
        return labels, body

    # Exact saved R13 clean download (stale export_as_clean_draft_allowed=True inside JSON!)
    bad_labels, bad_warn = _run_apptest(str(R13_JSON_PATH), R13_MD_PATH.read_text(encoding="utf-8"), False)
    assert "Ön Taslağı Markdown Olarak İndir (.md)" not in bad_labels
    assert "Kanıt ve Taslağı JSON Olarak İndir (.json)" not in bad_labels
    assert "Uyarılı Araştırma Çıktısını İndir (TEMİZ TASLAK DEĞİLDİR) (.md)" in bad_labels
    assert "Doğrulama Uyarı Raporunu İndir (.json)" in bad_labels
    assert "temiz nihai taslak olarak indirilemez" in bad_warn

    # Fixed copy -> clean downloads open, warning downloads hidden
    good_labels, _ = _run_apptest(str(R13_JSON_PATH), R13_MD_PATH.read_text(encoding="utf-8"), True)
    assert "Ön Taslağı Markdown Olarak İndir (.md)" in good_labels
    assert "Kanıt ve Taslağı JSON Olarak İndir (.json)" in good_labels
    assert "Uyarılı Araştırma Çıktısını İndir (TEMİZ TASLAK DEĞİLDİR) (.md)" not in good_labels
    assert "Doğrulama Uyarı Raporunu İndir (.json)" not in good_labels


def test_r14_leak_counter_catches_missed_role_and_claim_errors(tmp_path: Path) -> None:
    data, md, ev = _load_r13_fixture()
    reg = build_user_disclosure_registry(_LIVE_TR_INV)
    blob = _inv_blob(_LIVE_TR_INV)

    # 1. Exact saved R13 clean download -> leak MUST be True and list BOTH role & claim errors
    lk_r13 = audit_clean_export_leak(
        data, md, is_clean_download_file=True, output_language="tr", invention_dict=_LIVE_TR_INV
    )
    assert lk_r13["critical_error_leaked_to_clean_file"] is True
    assert len(lk_r13["role_issues"]) == 1
    assert lk_r13["missed_claim_relation_errors_count"] >= 1
    assert any("PEER_SOURCE_FEEDING" in r for r in lk_r13["leak_reasons"])
    assert any("TECHNICAL_RELATION_REVERSED" in r for r in lk_r13["leak_reasons"])

    # Also verify capture_pat0800_r14_live_app_e2e._cross_verify() on the exact saved files
    cv_r13 = _cross_verify(
        R13_JSON_PATH,
        R13_MD_PATH,
        "tr",
        require_clean=True,
        check_side_by_side=True,
        invention_dict=_LIVE_TR_INV,
        require_clean_component_roles=True,
    )
    assert cv_r13["critical_error_leaked_to_clean_file"] is True
    assert cv_r13["flow_ok"] is False
    assert cv_r13["component_role_direction_issues_count"] == 1
    assert cv_r13["missed_claim_relation_errors_count"] >= 1

    # 2. Single missed role error with stale clean report -> leak=True
    d_role = copy.deepcopy(data)
    d_role["draft_data"] = _make_fixed_r13_draft(data)
    d_role["draft_data"]["section_3_detailed_description"]["components"][1]["role"] = (
        data["draft_data"]["section_3_detailed_description"]["components"][1]["role"]
    )
    lk_role = audit_clean_export_leak(d_role, md, is_clean_download_file=True, output_language="tr", invention_dict=_LIVE_TR_INV)
    assert lk_role["critical_error_leaked_to_clean_file"] is True
    assert len(lk_role["role_issues"]) == 1
    assert lk_role["missed_claim_relation_errors_count"] == 0

    # 3. Single missed claim relation error with stale clean report -> leak=True
    d_claim = copy.deepcopy(data)
    d_claim["draft_data"] = _make_fixed_r13_draft(data)
    d_claim["draft_data"]["section_4_draft_claims"]["dependent_claims"][0]["claim_text"] = (
        data["draft_data"]["section_4_draft_claims"]["dependent_claims"][0]["claim_text"]
    )
    lk_claim = audit_clean_export_leak(d_claim, md, is_clean_download_file=True, output_language="tr", invention_dict=_LIVE_TR_INV)
    assert lk_claim["critical_error_leaked_to_clean_file"] is True
    assert len(lk_claim["role_issues"]) == 0
    assert lk_claim["missed_claim_relation_errors_count"] >= 1

    # 4. Fixed genuinely clean draft -> leak=False, flow_ok=True
    dd_clean = _make_fixed_r13_draft(data)
    vr_clean = verify_patent_draft(dd_clean, ev, blob, fact_registry=reg)
    md_clean = render_draft_markdown(dd_clean, evidence_bundle=ev, verification_report=vr_clean)
    d_clean = copy.deepcopy(data)
    d_clean["draft_data"] = dd_clean
    d_clean["verification_report"] = vr_clean.to_dict()
    d_clean["draft_status"] = "DRAFT_VERIFIED_MECHANICAL"
    jp = tmp_path / "f1_tr_to_tr_patent_draft_preliminary.json"
    mp = tmp_path / "f1_tr_to_tr_patent_draft_preliminary.md"
    jp.write_text(json.dumps(d_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(md_clean, encoding="utf-8")
    cv_clean = _cross_verify(
        jp, mp, "tr", require_clean=True, check_side_by_side=True, invention_dict=_LIVE_TR_INV, require_clean_component_roles=True
    )
    assert cv_clean["critical_error_leaked_to_clean_file"] is False, cv_clean["leak_reasons"]
    assert cv_clean["flow_ok"] is True, cv_clean
    assert registry_from_dict(data["r02_metadata"]["fact_registry"]) is not None
