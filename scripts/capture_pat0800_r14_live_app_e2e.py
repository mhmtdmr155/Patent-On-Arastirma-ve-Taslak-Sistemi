"""Real Live Main `app.py` Gated 6-Flow Chrome CDP End-to-End Acceptance Harness (PAT-0800-D01-R14).

Updated leak counter wires `audit_clean_export_leak()` so `critical_error_leaked_to_clean_file`
counts Section 3 component role direction errors AND missed claim relation errors in addition
to rendered Markdown, citation, quote, and saved report errors.
NOTE: Live Chrome / 7B execution is OUT OF SCOPE for PAT-0800-D01-R14 (deterministic proof only).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.capture_pat0800_r07_live_app_e2e import (
    CHROME_EXE,
    STREAMLIT_EXE,
    _MiniCDP,
    _click_button_containing,
    _click_label_containing,
    _find_free_port,
    _read_streamlit_selectbox_value,
    _save_invention,
    _scroll_to_text,
    _select_streamlit_radio,
    _select_streamlit_selectbox_option,
    _sha256_file,
)
from src.drafting.contamination_detector import audit_rendered_markdown
from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.relation_verifier import audit_component_role_directions
from src.drafting.verifier import audit_clean_export_leak, evaluate_clean_export_gate

STAGE_DIR = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R14"
SHOTS_DIR = STAGE_DIR / "screenshots"
DOWNLOADS_DIR = STAGE_DIR / "downloads"
GATES_DIR = STAGE_DIR / "gates"
LOCK_PATH = GATES_DIR / "r14_frozen_config_lock.json"
CKPT_PATH = STAGE_DIR / "checkpoints" / "r14_live_e2e_checkpoint.json"
FINAL_REPORT_PATH = GATES_DIR / "gate8_live_app_e2e_report.json"

_BAD_TR_TOKENS = (
    "vanaçının", "toprağı kazan gövdesi", "barometrik sensoresi", "sensoresinin", "sensoresi",
    "sensori", "sensorun", "sensorünün", "senzörlerde", "probusunu", "vanağının", "nemiye",
    "merkeziye", "kullanıcıın", "stake", "topuram", "valvasi", "micizi", "topkazığının",
    "topkazığı", "topyeküldüğü", "topyeküldesi", "vavüme", "hesaplamaca",
)
_INTERNAL_TAG_RE = re.compile(r"[\[\(]\s*(?:UF|UC|UR)-[A-Z0-9]{1,8}\s*[\]\)]")

_TR_ARGS = (
    "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
    "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
    "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
    "toprak nem sensörü, barometrik sensör, toprak kazığı gövdesi, akış kontrol merkezi, sulama vanası",
    "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
)

_EN_ARGS = (
    "Barometric Compensated Soil Stake Moisture Flow Control Center",
    "Open-field irrigation sensors misread soil moisture during sudden atmospheric pressure shifts without buried mains cables.",
    "A barometric sensor and soil moisture probe mounted side-by-side along a soil stake feed a flow control center regulating an irrigation valve when soil moisture drops below 45 kPa.",
    "soil moisture sensor, barometric sensor, soil stake body, flow control center, irrigation valve",
    "1. Measure barometric pressure and soil moisture without buried mains cables. 2. Apply compensation when soil moisture drops below 45 kPa. 3. Trigger the irrigation valve via the flow control center.",
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest().lower()


def _verify_frozen_lock() -> dict:
    if not LOCK_PATH.exists():
        raise RuntimeError(f"Frozen config lock missing: {LOCK_PATH}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    body = {k: v for k, v in lock.items() if k != "config_sha256"}
    recomp = _sha256_bytes(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    if recomp != lock.get("config_sha256"):
        raise RuntimeError("LOCK INTEGRITY FAILURE: recomputed config_sha256 mismatch!")
    for rel, exp_h in (lock.get("code_file_sha256") or {}).items():
        fp = ROOT_DIR / rel
        if not fp.exists() or _sha256_file(fp) != exp_h:
            raise RuntimeError(f"LOCK DRIFT on {rel}")
    return lock


def _collect_new_downloads(before_names: set[str], prefix: str, log_downloads: list[dict]) -> dict[str, Path]:
    time.sleep(2.5)
    found: dict[str, Path] = {}
    for f in sorted(DOWNLOADS_DIR.glob("*")):
        if f.name in before_names or not f.is_file() or f.stat().st_size == 0:
            continue
        target = DOWNLOADS_DIR / f"{prefix}_{f.name}"
        if target.exists():
            target.unlink()
        f.rename(target)
        log_downloads.append({"file": target.name, "bytes": target.stat().st_size, "sha256": _sha256_file(target)})
        found[f.name] = target
    return found


def _inv_from_args(args_tuple: tuple[str, str, str, str, str]) -> dict:
    return {
        "title": args_tuple[0],
        "technical_problem": args_tuple[1],
        "proposed_solution": args_tuple[2],
        "components": [c.strip() for c in args_tuple[3].split(",") if c.strip()],
        "working_steps": args_tuple[4],
    }


def _cross_verify(
    json_path: Path | None,
    md_path: Path | None,
    expected_lang: str,
    *,
    require_clean: bool = True,
    check_side_by_side: bool = False,
    check_buried_mains_tr: bool = False,
    require_warning_en: bool = False,
    invention_dict: dict | None = None,
    require_clean_component_roles: bool = False,
) -> dict:
    if not json_path or not json_path.exists():
        return {"ok": False, "flow_ok": False, "error": "missing_json"}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ver = data.get("verification_report") or {}
    ev = data.get("evidence_bundle") or {}
    dd = data.get("draft_data") or {}
    actual_lang = data.get("output_language") or dd.get("output_language")
    md_txt = md_path.read_text(encoding="utf-8") if (md_path and md_path.exists()) else ""
    md_findings = audit_rendered_markdown(md_txt, output_language=expected_lang, draft_dict=dd if dd else None)
    md_audit_errs = sum(1 for f in md_findings if f.severity in {"ERROR", "CRITICAL"})
    md_low = md_txt.lower()
    md_scrub_lines = [
        ln for ln in md_txt.splitlines()
        if not re.match(r"^\s*-\s+\*{1,2}(?:Original Verbatim Quote|Orijinal İngilizce Alıntı)", ln)
    ]
    md_scrub = "\n".join(md_scrub_lines).lower()
    bad_tr_hits = [t for t in _BAD_TR_TOKENS if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", md_scrub)] if expected_lang == "tr" else []
    en_yan_yana_leak = ("yan yana" in md_scrub) if expected_lang == "en" else False
    en_lt_leak = bool(re.search(r"\b(?:LT|GT|LE|GE)\s+\d", "\n".join(md_scrub_lines))) if expected_lang == "en" else False
    md_tags = _INTERNAL_TAG_RE.findall("\n".join(md_scrub_lines))
    contrib_pubs = [p.get("publication_number") for p in (ev.get("contributing_patents") or [])]
    claims_low = " ".join(
        str(c.get("claim_text") or "")
        for k in ("independent_claims", "dependent_claims")
        for c in ((dd.get("section_4_draft_claims") or {}).get(k) or [])
    ).lower()
    has_sbs = any(w in claims_low for w in ("yan yana", "yanyana", "bitişik", "side-by-side", "side by side", "adjacent")) if check_side_by_side else None
    buried_ok = ("gömülü şebeke kablosu olmadan" in md_low) if check_buried_mains_tr else None
    is_clean_dl = bool(md_path is not None and md_path.name.endswith("patent_draft_preliminary.md"))
    leak_audit = audit_clean_export_leak(
        data,
        md_txt,
        is_clean_download_file=is_clean_dl,
        output_language=expected_lang,
        invention_dict=invention_dict,
    )
    gate_ok = bool(leak_audit["gate_ok"])
    gate_reasons = list(leak_audit["gate_reasons"])
    clean_allowed = bool(ver.get("export_as_clean_draft_allowed", False))
    cit_chk = int(ver.get("total_citations_checked") or 0)
    cit_val = int(ver.get("valid_mechanical_citations") or 0)
    cit_inv = int(ver.get("invalid_citations_count") or 0)
    cit_100 = bool(leak_audit["cit_100"])
    q_chk = int(ver.get("exact_quotes_checked") or 0)
    q_ver = int(ver.get("exact_quotes_verified") or 0)
    q_100 = bool(leak_audit["q_100"])
    actor_rec_errs = list(leak_audit["saved_actor_rec_errors"])
    role_issues = list(leak_audit["role_issues"])
    missed_claim_rel_errs = list(leak_audit["missed_claim_relation_errors"])
    leak_reasons = list(leak_audit["leak_reasons"])
    critical_leak_to_clean = bool(leak_audit["critical_error_leaked_to_clean_file"])
    warn_en_ok = True
    if require_warning_en:
        warn_en_ok = (actual_lang == "en") and ("veya" not in md_low) and ("uyarı" not in md_low) and (md_audit_errs == 0)

    r02m = data.get("r02_metadata") or {}
    repair_audit = data.get("repair_audit") if "repair_audit" in data else r02m.get("repair_audit")
    stage_trace_summary = data.get("stage_trace_summary") if "stage_trace_summary" in data else (r02m.get("stage_trace_summary") or [])
    arch_variant = data.get("architecture_variant") or r02m.get("architecture_variant")
    role_check_ok = (len(role_issues) == 0) if require_clean_component_roles else True

    flow_ok = (
        (actual_lang == expected_lang)
        and clean_allowed
        and gate_ok
        and cit_100
        and q_100
        and (len(actor_rec_errs) == 0)
        and (len(missed_claim_rel_errs) == 0)
        and (md_audit_errs == 0)
        and (len(bad_tr_hits) == 0)
        and (not en_yan_yana_leak)
        and (not en_lt_leak)
        and (len(md_tags) == 0)
        and (has_sbs is True if check_side_by_side else True)
        and (buried_ok is True if check_buried_mains_tr else True)
        and role_check_ok
        and ("US20160196758A1" not in contrib_pubs)
        and (not critical_leak_to_clean)
    ) if require_clean else (bool(ver) and (not clean_allowed) and (not gate_ok) and warn_en_ok and (not critical_leak_to_clean))

    return {
        "json_file": json_path.name,
        "md_file": md_path.name if md_path else None,
        "actual_output_language": actual_lang,
        "expected_output_language": expected_lang,
        "lang_matches": (actual_lang == expected_lang),
        "overall_status": ver.get("overall_status"),
        "draft_status": data.get("draft_status"),
        "prompt_version": data.get("prompt_version"),
        "architecture_variant": arch_variant,
        "model_id": data.get("model_id"),
        "model_version": data.get("model_version"),
        "repair_audit": repair_audit,
        "stage_trace_summary": stage_trace_summary,
        "component_role_direction_issues": role_issues,
        "component_role_direction_issues_count": len(role_issues),
        "missed_claim_relation_errors": missed_claim_rel_errs,
        "missed_claim_relation_errors_count": len(missed_claim_rel_errs),
        "leak_reasons": leak_reasons,
        "export_as_clean_draft_allowed": clean_allowed,
        "unified_gate_ok": gate_ok,
        "unified_gate_reasons": gate_reasons,
        "critical_error_leaked_to_clean_file": critical_leak_to_clean,
        "total_citations_checked": cit_chk,
        "valid_mechanical_citations": cit_val,
        "invalid_citations_count": cit_inv,
        "citations_100pct": cit_100,
        "exact_quotes_checked": q_chk,
        "exact_quotes_verified": q_ver,
        "quotes_100pct": q_100,
        "actor_recipient_errors": actor_rec_errs,
        "component_coverage_rate": ver.get("component_coverage_rate"),
        "ur_preserved": ver.get("technical_relations_preserved_mechanical"),
        "ur_total": ver.get("technical_relations_total"),
        "ur_missing_in_claims": ver.get("technical_relations_missing_in_claims"),
        "uc_preserved": ver.get("uc_constraints_preserved"),
        "uc_total": ver.get("uc_constraints_total"),
        "input_contradiction_detected": ver.get("input_contradiction_detected"),
        "rendered_md_audit_error_count": md_audit_errs,
        "rendered_md_audit_findings": [f.to_dict() for f in md_findings],
        "bad_tr_hits_in_md": bad_tr_hits,
        "en_yan_yana_leak": en_yan_yana_leak,
        "en_raw_operator_leak": en_lt_leak,
        "buried_mains_tr_preserved": buried_ok,
        "internal_tags_in_md": md_tags,
        "side_by_side_in_claims": has_sbs,
        "warn_en_ok": warn_en_ok if require_warning_en else None,
        "error_issue_codes": [i.get("code") for i in (ver.get("issues") or []) if i.get("severity") == "ERROR"],
        "flow_ok": flow_ok,
    }


def _launch_app_and_cdp(tmp_prof: str):
    st_port = _find_free_port()
    cdp_port = _find_free_port()
    st_proc = subprocess.Popen(
        [
            str(STREAMLIT_EXE), "run", str(ROOT_DIR / "app.py"),
            "--server.address", "127.0.0.1", "--server.port", str(st_port),
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ],
        cwd=str(ROOT_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ch_proc = None
    for _ in range(60):
        try:
            if urlopen(f"http://127.0.0.1:{st_port}/_stcore/health", timeout=2).read().strip() == b"ok":
                break
        except Exception:
            time.sleep(0.5)
    ch_proc = subprocess.Popen(
        [
            str(CHROME_EXE), "--headless=new", "--disable-gpu", "--no-sandbox",
            "--window-size=1440,1080", f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={tmp_prof}", f"http://127.0.0.1:{st_port}",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ws_url = None
    for _ in range(40):
        try:
            tabs = json.loads(urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2).read())
            pg = next((t for t in tabs if t.get("type") == "page"), None)
            if pg and pg.get("webSocketDebuggerUrl"):
                ws_url = pg["webSocketDebuggerUrl"]
                break
        except Exception:
            time.sleep(0.4)
    if not ws_url:
        ch_proc.terminate()
        st_proc.terminate()
        raise RuntimeError("Could not connect to Chrome CDP endpoint.")
    cdp = _MiniCDP(ws_url)
    cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1080, "deviceScaleFactor": 1, "mobile": False})
    cdp.call("Page.enable")
    cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(DOWNLOADS_DIR.resolve())})
    cdp.wait_for_text("Buluş Bilgileri Giriş Formu", timeout=35.0)
    return st_proc, ch_proc, cdp


def _run_flow1(lock: dict) -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DOWNLOADS_DIR.exists():
        shutil.rmtree(DOWNLOADS_DIR)
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    tmp_prof = tempfile.mkdtemp(prefix="pat_r13_f1_")
    st_proc = ch_proc = cdp = None
    ckpt: dict = {
        "task_code": "PAT-0800-D01-R13",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": lock["config_sha256"],
        "model_digest": lock["model_digest"],
        "prompt_version": lock["prompt_version"],
        "flow1_passed": False,
        "dom_values": {},
        "screenshots": [],
        "downloads": [],
        "flows": {},
    }
    try:
        st_proc, ch_proc, cdp = _launch_app_and_cdp(tmp_prof)
        _save_invention(cdp, *_TR_ARGS)
        b1, h1 = cdp.screenshot(SHOTS_DIR / "01_live_tr_saved.png")
        ckpt["screenshots"].append({"file": "01_live_tr_saved.png", "bytes": b1, "sha256": h1})

        _click_label_containing(cdp, "Opsiyonel RAG Ön Taslak Asistanını Göster")
        cdp.wait_for_text("Kanıt Topla ve Gerçek Taslak Hazırla", timeout=30.0)

        v_tr_tr = _read_streamlit_selectbox_value(cdp, "Taslak Çıktı Dili")
        ckpt["dom_values"]["tr_to_tr"] = v_tr_tr
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Kanıt Topla ve Gerçek Taslak Hazırla")
        cdp.wait_for_any_text(["Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu", "Yetersiz Doğrulanmış Kanıt", "Taslak oluşturulamadı"], timeout=480.0)
        _scroll_to_text(cdp, "Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls = _collect_new_downloads(before, "f1_tr_to_tr", ckpt["downloads"])
        f1_res = _cross_verify(
            dls.get("patent_draft_preliminary.json") or dls.get("verification_warning_report.json"),
            dls.get("patent_draft_preliminary.md") or dls.get("unverified_research_output_with_warnings.md"),
            "tr",
            require_clean=True,
            check_side_by_side=True,
            invention_dict=_inv_from_args(_TR_ARGS),
            require_clean_component_roles=True,
        )
        f1_res["wall_sec"] = round(time.time() - t0, 2)
        ckpt["flows"]["TR_TO_TR"] = f1_res
        ckpt["flow1_passed"] = bool(f1_res.get("flow_ok"))
        b2, h2 = cdp.screenshot(SHOTS_DIR / "02_live_tr_to_tr_verified.png")
        ckpt["screenshots"].append({"file": "02_live_tr_to_tr_verified.png", "bytes": b2, "sha256": h2})
        ra1 = f1_res.get("repair_audit") or {}
        print(
            f"[R13 FLOW 1 TR->TR] ok={f1_res.get('flow_ok')} ver={f1_res.get('prompt_version')} clean={f1_res.get('export_as_clean_draft_allowed')} "
            f"cit={f1_res.get('valid_mechanical_citations')}/{f1_res.get('total_citations_checked')} "
            f"q={f1_res.get('exact_quotes_verified')}/{f1_res.get('exact_quotes_checked')} "
            f"ar_errs={f1_res.get('actor_recipient_errors')} role_errs={f1_res.get('component_role_direction_issues_count')} "
            f"rep={ra1.get('attempted')}/{ra1.get('target_stage')}/{ra1.get('repaired_claim_numbers')}/acc={ra1.get('accepted')} "
            f"md_err={f1_res.get('rendered_md_audit_error_count')} bad_tr={f1_res.get('bad_tr_hits_in_md')} "
            f"leak={f1_res.get('critical_error_leaked_to_clean_file')} ({f1_res['wall_sec']}s)",
            flush=True,
        )
    finally:
        if cdp:
            cdp.close()
        if ch_proc:
            ch_proc.terminate()
        if st_proc:
            st_proc.terminate()
        CKPT_PATH.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_remaining_5(lock: dict) -> None:
    if not CKPT_PATH.exists():
        raise RuntimeError(f"Flow 1 checkpoint missing: {CKPT_PATH}")
    ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
    if ckpt.get("config_sha256") != lock["config_sha256"]:
        raise RuntimeError("Checkpoint config_sha256 does not match frozen lock!")
    if not ckpt.get("flow1_passed"):
        raise RuntimeError("Flow 1 (TR->TR) did NOT pass; refusing to run remaining 5 flows!")

    tmp_prof = tempfile.mkdtemp(prefix="pat_r13_r5_")
    st_proc = ch_proc = cdp = None
    report: dict = {
        "task_code": "PAT-0800-D01-R13",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": lock["config_sha256"],
        "model_digest": lock["model_digest"],
        "prompt_version": lock["prompt_version"],
        "entry_point": "app.py (REAL MAIN APPLICATION — NO WRAPPER)",
        "flow1_reused_from_checkpoint": True,
        "ui_radio_synced_output_lang_to_en": False,
        "dom_values": dict(ckpt.get("dom_values") or {}),
        "flows": dict(ckpt.get("flows") or {}),
        "screenshots": list(ckpt.get("screenshots") or []),
        "downloads": list(ckpt.get("downloads") or []),
        "all_screenshot_sha256_unique": False,
        "critical_error_leaked_to_any_clean_file": False,
        "status": "FAILED",
    }
    try:
        st_proc, ch_proc, cdp = _launch_app_and_cdp(tmp_prof)
        # FLOW 2: TR -> EN
        _save_invention(cdp, *_TR_ARGS)
        _click_label_containing(cdp, "Opsiyonel RAG Ön Taslak Asistanını Göster")
        cdp.wait_for_text("Kanıt Topla ve Gerçek Taslak Hazırla", timeout=30.0)
        _select_streamlit_selectbox_option(cdp, "Taslak Çıktı Dili", "en")
        time.sleep(0.6)
        report["dom_values"]["tr_to_en"] = _read_streamlit_selectbox_value(cdp, "Taslak Çıktı Dili")
        pg_warn_2 = cdp.eval_js("document.body ? document.body.innerText : ''") or ""
        warn_vis_2 = ("Algılanan buluş dili" in pg_warn_2) or ("differs from selected draft output language" in pg_warn_2)
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Kanıt Topla ve Gerçek Taslak Hazırla")
        time.sleep(2.5)
        cdp.wait_for_any_text(["Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu", "Yetersiz Doğrulanmış Kanıt", "Taslak oluşturulamadı"], timeout=480.0)
        _scroll_to_text(cdp, "Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls = _collect_new_downloads(before, "f2_tr_to_en", report["downloads"])
        f2_res = _cross_verify(
            dls.get("patent_draft_preliminary.json") or dls.get("verification_warning_report.json"),
            dls.get("patent_draft_preliminary.md") or dls.get("unverified_research_output_with_warnings.md"),
            "en", require_clean=True, check_side_by_side=False,
            invention_dict=_inv_from_args(_TR_ARGS),
            require_clean_component_roles=True,
        )
        f2_res["wall_sec"] = round(time.time() - t0, 2)
        f2_res["mismatch_warning_visible"] = warn_vis_2
        report["flows"]["TR_TO_EN"] = f2_res
        b3, h3 = cdp.screenshot(SHOTS_DIR / "03_live_tr_to_en_export.png")
        report["screenshots"].append({"file": "03_live_tr_to_en_export.png", "bytes": b3, "sha256": h3})
        print(f"[R13 FLOW 2 TR->EN] ok={f2_res.get('flow_ok')} clean={f2_res.get('export_as_clean_draft_allowed')} role_errs={f2_res.get('component_role_direction_issues_count')} cit={f2_res.get('valid_mechanical_citations')}/{f2_res.get('total_citations_checked')} q={f2_res.get('exact_quotes_verified')}/{f2_res.get('exact_quotes_checked')} md_err={f2_res.get('rendered_md_audit_error_count')} ({f2_res['wall_sec']}s)", flush=True)

        # Save EN invention & verify radio sync -> 'en'
        _save_invention(cdp, *_EN_ARGS)
        _select_streamlit_radio(cdp, "en")
        cdp.wait_for_text("Retrieve Evidence & Generate Draft", timeout=20.0)
        time.sleep(0.8)
        v_auto_en = _read_streamlit_selectbox_value(cdp, "Draft Output Language")
        report["dom_values"]["after_radio_toggle_to_en"] = v_auto_en
        report["ui_radio_synced_output_lang_to_en"] = bool(v_auto_en and v_auto_en.strip().lower() == "en")

        # FLOW 3: EN -> TR
        _select_streamlit_selectbox_option(cdp, "Draft Output Language", "tr")
        time.sleep(0.6)
        report["dom_values"]["en_to_tr"] = _read_streamlit_selectbox_value(cdp, "Draft Output Language")
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Retrieve Evidence & Generate Draft")
        time.sleep(2.5)
        cdp.wait_for_any_text(["Citation, Contamination & Mechanical Verification Report", "Insufficient relevant verified RAG evidence found", "Taslak oluşturulamadı"], timeout=480.0)
        _scroll_to_text(cdp, "Citation, Contamination & Mechanical Verification Report")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls = _collect_new_downloads(before, "f3_en_to_tr", report["downloads"])
        f3_res = _cross_verify(
            dls.get("patent_draft_preliminary.json") or dls.get("verification_warning_report.json"),
            dls.get("patent_draft_preliminary.md") or dls.get("unverified_research_output_with_warnings.md"),
            "tr", require_clean=True, check_side_by_side=True, check_buried_mains_tr=True,
            invention_dict=_inv_from_args(_EN_ARGS),
            require_clean_component_roles=True,
        )
        f3_res["wall_sec"] = round(time.time() - t0, 2)
        report["flows"]["EN_TO_TR"] = f3_res
        b4, h4 = cdp.screenshot(SHOTS_DIR / "04_live_en_to_tr_export.png")
        report["screenshots"].append({"file": "04_live_en_to_tr_export.png", "bytes": b4, "sha256": h4})
        print(f"[R13 FLOW 3 EN->TR] ok={f3_res.get('flow_ok')} clean={f3_res.get('export_as_clean_draft_allowed')} role_errs={f3_res.get('component_role_direction_issues_count')} uf={f3_res.get('component_coverage_rate')} buried={f3_res.get('buried_mains_tr_preserved')} bad_tr={f3_res.get('bad_tr_hits_in_md')} md_err={f3_res.get('rendered_md_audit_error_count')} ({f3_res['wall_sec']}s)", flush=True)

        # FLOW 4: EN -> EN
        _select_streamlit_selectbox_option(cdp, "Draft Output Language", "en")
        time.sleep(0.6)
        report["dom_values"]["en_to_en"] = _read_streamlit_selectbox_value(cdp, "Draft Output Language")
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Retrieve Evidence & Generate Draft")
        time.sleep(2.5)
        cdp.wait_for_any_text(["Citation, Contamination & Mechanical Verification Report", "Insufficient relevant verified RAG evidence found", "Taslak oluşturulamadı"], timeout=480.0)
        _scroll_to_text(cdp, "Citation, Contamination & Mechanical Verification Report")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls = _collect_new_downloads(before, "f4_en_to_en", report["downloads"])
        f4_res = _cross_verify(
            dls.get("patent_draft_preliminary.json") or dls.get("verification_warning_report.json"),
            dls.get("patent_draft_preliminary.md") or dls.get("unverified_research_output_with_warnings.md"),
            "en", require_clean=True, check_side_by_side=True,
            invention_dict=_inv_from_args(_EN_ARGS),
            require_clean_component_roles=True,
        )
        f4_res["wall_sec"] = round(time.time() - t0, 2)
        report["flows"]["EN_TO_EN"] = f4_res
        b5, h5 = cdp.screenshot(SHOTS_DIR / "05_live_en_to_en_verified.png")
        report["screenshots"].append({"file": "05_live_en_to_en_verified.png", "bytes": b5, "sha256": h5})
        print(f"[R13 FLOW 4 EN->EN] ok={f4_res.get('flow_ok')} clean={f4_res.get('export_as_clean_draft_allowed')} role_errs={f4_res.get('component_role_direction_issues_count')} sbs={f4_res.get('side_by_side_in_claims')} md_err={f4_res.get('rendered_md_audit_error_count')} ({f4_res['wall_sec']}s)", flush=True)

        # FLOW 5: INSUFFICIENT_EVIDENCE
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        _save_invention(
            cdp,
            "Cryogenic Superconducting Tokamak Plasma Divertor Nozzle",
            "Fusion reactor tokamak plasma exhaust melts tungsten divertor tiles without magnetic flux detachment.",
            "Cryogenic helium-cooled superconducting divertor nozzle injects neon gas pulses below 15 K.",
            "superconducting coil, cryogenic nozzle, tungsten tile, tokamak divertor, helium manifold",
            "1. Cool coil below 15 K. 2. Inject neon gas pulse. 3. Detach plasma exhaust.",
        )
        _click_button_containing(cdp, "Retrieve Evidence & Generate Draft")
        matched_g = cdp.wait_for_any_text(["Insufficient relevant verified RAG evidence found", "INSUFFICIENT_EVIDENCE"], timeout=120.0)
        pg_txt = cdp.eval_js("document.body ? document.body.innerText : ''") or ""
        clean_vis_5 = "Download Preliminary Draft (.md)" in pg_txt
        _click_button_containing(cdp, "Evidence Bundle")
        dls5 = _collect_new_downloads(before, "f5_insufficient", report["downloads"])
        report["flows"]["INSUFFICIENT_EVIDENCE"] = {
            "matched": matched_g,
            "clean_export_hidden": not clean_vis_5,
            "critical_error_leaked_to_clean_file": False,
            "files": list(dls5.keys()),
            "flow_ok": (matched_g is not None) and (not clean_vis_5),
        }
        _scroll_to_text(cdp, "INSUFFICIENT_EVIDENCE")
        time.sleep(0.6)
        b6, h6 = cdp.screenshot(SHOTS_DIR / "06_live_insufficient_evidence.png")
        report["screenshots"].append({"file": "06_live_insufficient_evidence.png", "bytes": b6, "sha256": h6})
        print(f"[R13 FLOW 5 INSUFF] ok={report['flows']['INSUFFICIENT_EVIDENCE']['flow_ok']} hidden={not clean_vis_5}", flush=True)

        # FLOW 6: TECHNICAL_CONTRADICTION_BLOCKED
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        _save_invention(
            cdp,
            "Solar Soil Moisture Valve With Self-Contradicting Power Constraint",
            "Outdoor irrigation valves must operate strictly without battery in remote orchards.",
            "A soil moisture sensor powered by a lithium battery opens an irrigation valve when soil moisture drops below 45 kPa and closes it above 45 kPa.",
            "soil moisture sensor, lithium battery, irrigation valve, barometric sensor, flow control center",
            "1. Operate strictly without battery. 2. Power the sensor using a lithium battery. 3. Trigger irrigation valve below 45 kPa.",
        )
        _click_button_containing(cdp, "Retrieve Evidence & Generate Draft")
        matched_c = cdp.wait_for_any_text(["Citation, Contamination & Mechanical Verification Report", "PRE-GENERATION INPUT SELF-CONTRADICTION", "verification_warning_report"], timeout=480.0)
        pg_txt6 = cdp.eval_js("document.body ? document.body.innerText : ''") or ""
        clean_vis_6 = "Download Preliminary Draft (.md)" in pg_txt6
        input_warn_vis_6 = "PRE-GENERATION INPUT SELF-CONTRADICTION" in pg_txt6
        _scroll_to_text(cdp, "Citation, Contamination & Mechanical Verification Report")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls6 = _collect_new_downloads(before, "f6_contradiction", report["downloads"])
        f6_res = _cross_verify(
            dls6.get("verification_warning_report.json") or dls6.get("patent_draft_preliminary.json"),
            dls6.get("unverified_research_output_with_warnings.md") or dls6.get("patent_draft_preliminary.md"),
            "en", require_clean=False, require_warning_en=True,
        )
        f6_res["clean_export_hidden"] = not clean_vis_6
        f6_res["input_contradiction_banner_visible"] = input_warn_vis_6
        f6_res["matched"] = matched_c
        f6_res["flow_ok"] = bool(f6_res["flow_ok"]) and (not clean_vis_6) and input_warn_vis_6
        report["flows"]["TECHNICAL_CONTRADICTION_BLOCKED"] = f6_res
        b7, h7 = cdp.screenshot(SHOTS_DIR / "07_live_contradiction_blocked_export.png")
        report["screenshots"].append({"file": "07_live_contradiction_blocked_export.png", "bytes": b7, "sha256": h7})
        print(f"[R13 FLOW 6 CONTRADICTION] ok={f6_res['flow_ok']} hidden={not clean_vis_6} input_banner={input_warn_vis_6} warn_en_ok={f6_res.get('warn_en_ok')} errs={f6_res.get('error_issue_codes')}", flush=True)

        shas = [s["sha256"] for s in report["screenshots"]]
        report["all_screenshot_sha256_unique"] = (len(shas) == 7 and len(set(shas)) == 7)
        report["critical_error_leaked_to_any_clean_file"] = any(
            bool(v.get("critical_error_leaked_to_clean_file")) for v in report["flows"].values()
        )
        all_ok = (
            len(report["flows"]) == 6
            and report["all_screenshot_sha256_unique"]
            and report["ui_radio_synced_output_lang_to_en"]
            and (not report["critical_error_leaked_to_any_clean_file"])
            and all(v.get("flow_ok") for v in report["flows"].values())
        )
        report["status"] = "PASS" if all_ok else "PARTIAL"
        print(
            f"[R13 LIVE E2E {report['status']}] unique={len(set(shas))}/7 "
            f"radio_sync_en={report['ui_radio_synced_output_lang_to_en']} "
            f"clean_leak={report['critical_error_leaked_to_any_clean_file']} "
            f"flows_ok={sum(1 for v in report['flows'].values() if v.get('flow_ok'))}/6",
            flush=True,
        )
    finally:
        if cdp:
            cdp.close()
        if ch_proc:
            ch_proc.terminate()
        if st_proc:
            st_proc.terminate()
        FINAL_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["flow1_only", "remaining_5"])
    args = ap.parse_args()
    lock = _verify_frozen_lock()
    if args.mode == "flow1_only":
        _run_flow1(lock)
    else:
        _run_remaining_5(lock)


if __name__ == "__main__":
    main()
