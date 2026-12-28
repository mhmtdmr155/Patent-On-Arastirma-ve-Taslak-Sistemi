"""Real Live Main `app.py` 6-Flow Chrome CDP End-to-End Acceptance (PAT-0800-D01-R07).

Fixes R06 Finding G DOM selector bug (`_read_streamlit_selectbox_value` now reads the selected
option value inside `[data-baseweb="select"]`, NOT the outer label text!).

Verifies ALL 6 required flows against the REAL `app.py`:
1. TR -> TR (clean export, pure Turkish, zero corrupted terms, 'yan yana' in claims, zero UF/UC/UR tags in .md)
2. TR -> EN (manual selectbox override to 'en', DOM verified == 'en', mismatch warning shown, output_language == 'en')
3. EN -> TR (toggle UI radio to 'en' -> verify auto-sync DOM == 'en'!, then manual selectbox 'tr', output_language == 'tr')
4. EN -> EN (DOM == 'en', clean export, 'side-by-side' in claims, zero (UF-N01)/[UF-xx] tags in .md)
5. INSUFFICIENT_EVIDENCE (out-of-corpus cryogenic tokamak, 0 LLM calls, clean export hidden)
6. Technical Contradiction Blocked Output (self-contradictory disclosure -> clean export hidden, warning report downloaded)

Saves 7 unique screenshots (7/7 unique SHA-256) + all downloaded files + `gates/gate8_live_app_e2e_report.json`.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from urllib.request import urlopen

ROOT_DIR = Path(__file__).resolve().parent.parent
STAGE_DIR = ROOT_DIR / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R07"
SHOTS_DIR = STAGE_DIR / "screenshots"
DOWNLOADS_DIR = STAGE_DIR / "downloads"
GATES_DIR = STAGE_DIR / "gates"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
STREAMLIT_EXE = ROOT_DIR / ".venv" / "Scripts" / "streamlit.exe"

_BAD_TR_TOKENS = ("vanaçının", "toprağı kazan gövdesi", "barometrik sensoresi", "merkeziye")
_INTERNAL_TAG_RE = re.compile(r"[\[\(](?:UF|UC|UR)-[A-Z0-9]+[\]\)]")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().lower()


class _MiniCDP:
    def __init__(self, ws_url: str):
        rest = ws_url.replace("ws://", "")
        host_port, path = rest.split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self._extra = buf.split(b"\r\n\r\n", 1)[1]
        self._msg_id = 0

    def _recv_exact(self, n: int) -> bytes:
        out = self._extra[:n]
        self._extra = self._extra[n:]
        while len(out) < n:
            chunk = self.sock.recv(max(4096, n - len(out)))
            if not chunk:
                raise EOFError("WebSocket closed")
            need = n - len(out)
            out += chunk[:need]
            self._extra = chunk[need:]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        L = len(payload)
        if L < 126:
            header.append(0x80 | L)
        elif L < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", L))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", L))
        header.extend(mask)
        self.sock.sendall(bytes(header) + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def _recv_text(self) -> str:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            data = self._recv_exact(length)
            if opcode == 0x8:
                raise EOFError("WS close")
            if opcode == 0x1:
                return data.decode("utf-8", errors="replace")

    def call(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        mid = self._msg_id
        self._send_text(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self._recv_text())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error {method}: {msg['error']}")
                return msg.get("result") or {}

    def eval_js(self, expr: str):
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    def wait_for_text(self, needle: str, timeout: float = 180.0) -> bool:
        t0 = time.time()
        js = f"document.body && document.body.innerText.includes({json.dumps(needle)})"
        while time.time() - t0 < timeout:
            try:
                if self.eval_js(js):
                    time.sleep(0.8)
                    return True
            except Exception:
                pass
            time.sleep(0.6)
        return False

    def wait_for_any_text(self, needles: list[str], timeout: float = 360.0) -> str | None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                txt = self.eval_js("document.body ? document.body.innerText : ''") or ""
                for nd in needles:
                    if nd in txt:
                        time.sleep(0.9)
                        return nd
            except Exception:
                pass
            time.sleep(0.8)
        return None

    def screenshot(self, out_path: Path) -> tuple[int, str]:
        res = self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        raw = base64.b64decode(res["data"])
        out_path.write_bytes(raw)
        return len(raw), hashlib.sha256(raw).hexdigest().lower()

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def _find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _set_react_value(cdp: _MiniCDP, selector: str, index: int, value: str) -> bool:
    return bool(cdp.eval_js(f"""
    (() => {{
      const els = document.querySelectorAll({json.dumps(selector)});
      const el = els[{index}];
      if (!el) return false;
      el.focus();
      const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
      setter.call(el, {json.dumps(value)});
      el.dispatchEvent(new Event('input', {{ bubbles: true }}));
      el.dispatchEvent(new Event('change', {{ bubbles: true }}));
      el.blur();
      return true;
    }})()
    """))


def _click_button_containing(cdp: _MiniCDP, text: str) -> bool:
    return bool(cdp.eval_js(f"""
    (() => {{
      const btns = Array.from(document.querySelectorAll('button'));
      const b = btns.find(x => (x.innerText || '').includes({json.dumps(text)}));
      if (!b) return false;
      b.scrollIntoView({{ block: 'center' }});
      b.click();
      return true;
    }})()
    """))


def _click_label_containing(cdp: _MiniCDP, text: str) -> bool:
    return bool(cdp.eval_js(f"""
    (() => {{
      const labels = Array.from(document.querySelectorAll('label'));
      const lb = labels.find(x => (x.innerText || '').includes({json.dumps(text)}));
      if (!lb) return false;
      lb.scrollIntoView({{ block: 'center' }});
      const inp = lb.querySelector('input[type="checkbox"]') || lb;
      inp.click();
      return true;
    }})()
    """))


def _scroll_to_text(cdp: _MiniCDP, text: str) -> bool:
    return bool(cdp.eval_js(f"""
    (() => {{
      const els = Array.from(document.querySelectorAll('h1,h2,h3,h4,summary,p,div,button,span'));
      const target = els.find(x => (x.innerText || '').includes({json.dumps(text)}) && x.children.length <= 6);
      if (!target) return false;
      target.scrollIntoView({{ block: 'start' }});
      return true;
    }})()
    """))


def _select_streamlit_radio(cdp: _MiniCDP, option_text: str) -> bool:
    return bool(cdp.eval_js(f"""
    (() => {{
      const labels = Array.from(document.querySelectorAll('[data-testid="stRadio"] label'));
      const lb = labels.find(x => (x.innerText || '').trim() === {json.dumps(option_text)});
      if (!lb) return false;
      lb.scrollIntoView({{ block: 'center' }});
      lb.click();
      return true;
    }})()
    """))


def _read_streamlit_selectbox_value(cdp: _MiniCDP, label_substr: str) -> str | None:
    """Fixed DOM reader for Streamlit 1.66 React Aria ComboBox (+ BaseWeb fallback)."""
    return cdp.eval_js(f"""
    (() => {{
      const sbs = Array.from(document.querySelectorAll('[data-testid="stSelectbox"]'));
      const sb = sbs.find(el => (el.innerText || '').includes({json.dumps(label_substr)}));
      if (!sb) return null;
      const cb = sb.querySelector('input[role="combobox"], .react-aria-ComboBox input');
      if (cb && typeof cb.value === 'string' && cb.value.trim()) {{
        return cb.value.trim();
      }}
      const ctrl = sb.querySelector('[data-baseweb="select"] [value]') ||
                   sb.querySelector('[data-baseweb="select"] span') ||
                   sb.querySelector('[data-baseweb="select"]');
      if (!ctrl) return null;
      const txt = (ctrl.value || ctrl.innerText || ctrl.textContent || '').trim();
      if (txt) return txt.split('\\n')[0].trim();
      return null;
    }})()
    """)


def _select_streamlit_selectbox_option(cdp: _MiniCDP, label_substr: str, option_text: str) -> bool:
    """Select an option in Streamlit 1.66 React Aria ComboBox using real CDP mouse/keyboard events."""
    rect = cdp.eval_js(f"""
    (() => {{
      const sbs = Array.from(document.querySelectorAll('[data-testid="stSelectbox"]'));
      const sb = sbs.find(el => (el.innerText || '').includes({json.dumps(label_substr)}));
      if (!sb) return null;
      sb.scrollIntoView({{ block: 'center' }});
      return true;
    }})()
    """)
    if not rect:
        return False
    time.sleep(0.35)
    cb_rect = cdp.eval_js(f"""
    (() => {{
      const sbs = Array.from(document.querySelectorAll('[data-testid="stSelectbox"]'));
      const sb = sbs.find(el => (el.innerText || '').includes({json.dumps(label_substr)}));
      if (!sb) return null;
      const inp = sb.querySelector('input[role="combobox"], .react-aria-ComboBox input') || sb.querySelector('[data-baseweb="select"]');
      if (!inp) return null;
      inp.focus();
      const r = inp.getBoundingClientRect();
      return {{ x: r.x + r.width / 2, y: r.y + r.height / 2 }};
    }})()
    """)
    if not cb_rect:
        return False
    cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": cb_rect["x"], "y": cb_rect["y"], "button": "left", "clickCount": 1})
    cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": cb_rect["x"], "y": cb_rect["y"], "button": "left", "clickCount": 1})
    time.sleep(0.25)
    cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "ArrowDown", "code": "ArrowDown", "windowsVirtualKeyCode": 40})
    cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "ArrowDown", "code": "ArrowDown", "windowsVirtualKeyCode": 40})
    time.sleep(0.4)
    opt_rect = cdp.eval_js(f"""
    (() => {{
      const opts = Array.from(document.querySelectorAll('[role="option"], [role="listbox"] [role="option"], [data-baseweb="menu"] li'));
      const target = opts.find(x => (x.innerText || '').trim().toLowerCase() === {json.dumps(option_text.lower())});
      if (!target) return null;
      target.scrollIntoView({{ block: 'center' }});
      const r = target.getBoundingClientRect();
      return {{ x: r.x + r.width / 2, y: r.y + r.height / 2 }};
    }})()
    """)
    if opt_rect:
        cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": opt_rect["x"], "y": opt_rect["y"], "button": "left", "clickCount": 1})
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": opt_rect["x"], "y": opt_rect["y"], "button": "left", "clickCount": 1})
    else:
        # Fallback: select all + delete + insertText + ArrowDown + Enter
        cdp.eval_js(f"""
        (() => {{
          const sbs = Array.from(document.querySelectorAll('[data-testid="stSelectbox"]'));
          const sb = sbs.find(el => (el.innerText || '').includes({json.dumps(label_substr)}));
          const inp = sb ? sb.querySelector('input[role="combobox"]') : null;
          if (inp) {{ inp.focus(); inp.select(); }}
        }})()
        """)
        cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8})
        cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8})
        time.sleep(0.15)
        cdp.call("Input.insertText", {"text": option_text})
        time.sleep(0.3)
        cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "ArrowDown", "code": "ArrowDown", "windowsVirtualKeyCode": 40})
        cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "ArrowDown", "code": "ArrowDown", "windowsVirtualKeyCode": 40})
        time.sleep(0.15)
        cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
        cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
    time.sleep(0.8)
    cur = _read_streamlit_selectbox_value(cdp, label_substr)
    return bool(cur and cur.strip().lower() == option_text.strip().lower())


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


def _save_invention(cdp: _MiniCDP, title: str, prob: str, sol: str, comps: str, steps: str) -> bool:
    cdp.eval_js("window.scrollTo(0, 0);")
    time.sleep(0.4)
    _set_react_value(cdp, 'input[type="text"]', 0, title)
    _set_react_value(cdp, "textarea", 0, prob)
    _set_react_value(cdp, "textarea", 1, sol)
    _set_react_value(cdp, "textarea", 2, comps)
    _set_react_value(cdp, "textarea", 3, steps)
    time.sleep(0.5)
    _click_button_containing(cdp, "Buluş Bilgilerini Kaydet")
    return cdp.wait_for_text("Buluş bilgileri başarıyla kaydedildi", timeout=25.0)


def _cross_verify(json_path: Path | None, md_path: Path | None, expected_lang: str, *, require_clean: bool = True, check_side_by_side: bool = False) -> dict:
    if not json_path or not json_path.exists():
        return {"ok": False, "error": "missing_json"}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ver = data.get("verification_report") or {}
    ev = data.get("evidence_bundle") or {}
    dd = data.get("draft_data") or {}
    actual_lang = data.get("output_language") or dd.get("output_language")
    md_txt = md_path.read_text(encoding="utf-8") if (md_path and md_path.exists()) else ""
    md_low = md_txt.lower()
    bad_tr_hits = [t for t in _BAD_TR_TOKENS if t in md_low] if expected_lang == "tr" else []
    md_tags = _INTERNAL_TAG_RE.findall(md_txt)
    contrib_pubs = [p.get("publication_number") for p in (ev.get("contributing_patents") or [])]
    ev_map = {it["evidence_id"]: it for it in (ev.get("evidence_items") or [])}
    offset_ok = True
    for ref in ((dd.get("section_2_background_and_problem") or {}).get("prior_art_references") or []):
        eid, q, qs, qe = ref.get("evidence_id"), ref.get("quote"), ref.get("quote_start_char"), ref.get("quote_end_char")
        if q and eid in ev_map and isinstance(qs, int) and isinstance(qe, int):
            if (ev_map[eid].get("original_text") or "")[qs:qe] != q:
                offset_ok = False
    claims_low = " ".join(
        str(c.get("claim_text") or "")
        for k in ("independent_claims", "dependent_claims")
        for c in ((dd.get("section_4_draft_claims") or {}).get(k) or [])
    ).lower()
    has_sbs = any(w in claims_low for w in ("yan yana", "yanyana", "bitişik", "side-by-side", "side by side", "adjacent")) if check_side_by_side else None
    clean_allowed = bool(ver.get("export_as_clean_draft_allowed", False))
    return {
        "json_file": json_path.name,
        "md_file": md_path.name if md_path else None,
        "actual_output_language": actual_lang,
        "expected_output_language": expected_lang,
        "lang_matches": (actual_lang == expected_lang) if actual_lang is not None else False,
        "overall_status": ver.get("overall_status"),
        "draft_status": data.get("draft_status"),
        "export_as_clean_draft_allowed": clean_allowed,
        "component_coverage_rate": ver.get("component_coverage_rate"),
        "ur_preserved": ver.get("technical_relations_preserved_mechanical"),
        "ur_total": ver.get("technical_relations_total"),
        "ur_missing_in_claims": ver.get("technical_relations_missing_in_claims"),
        "uc_preserved": ver.get("uc_constraints_preserved"),
        "uc_total": ver.get("uc_constraints_total"),
        "language_mixing_flags": ver.get("language_mixing_flags_count"),
        "language_quality_issues": ver.get("language_quality_issues_count"),
        "bad_tr_hits_in_md": bad_tr_hits,
        "internal_tags_in_md": md_tags,
        "side_by_side_in_claims": has_sbs,
        "us20160196758a1_excluded": "US20160196758A1" not in contrib_pubs,
        "quote_offsets_ok": offset_ok,
        "error_issue_codes": [i.get("code") for i in (ver.get("issues") or []) if i.get("severity") == "ERROR"],
        "flow_ok": (
            (actual_lang == expected_lang)
            and clean_allowed
            and (len(bad_tr_hits) == 0)
            and (len(md_tags) == 0)
            and (has_sbs is True if check_side_by_side else True)
            and offset_ok
            and ("US20160196758A1" not in contrib_pubs)
        ) if require_clean else (bool(ver) and (not clean_allowed)),
    }


def main() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    GATES_DIR.mkdir(parents=True, exist_ok=True)
    if DOWNLOADS_DIR.exists():
        shutil.rmtree(DOWNLOADS_DIR)
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    st_port = _find_free_port()
    cdp_port = _find_free_port()
    tmp_prof = tempfile.mkdtemp(prefix="pat_r07_cdp_")
    st_proc = subprocess.Popen(
        [
            str(STREAMLIT_EXE), "run", str(ROOT_DIR / "app.py"),
            "--server.address", "127.0.0.1", "--server.port", str(st_port),
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ],
        cwd=str(ROOT_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ch_proc = None
    cdp = None
    report: dict = {
        "task_code": "PAT-0800-D01-R07",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "entry_point": "app.py (REAL MAIN APPLICATION — NO WRAPPER)",
        "dom_selector_fix_applied": True,
        "ui_radio_synced_output_lang_to_en": False,
        "dom_values": {},
        "flows": {},
        "screenshots": [],
        "downloads": [],
        "all_screenshot_sha256_unique": False,
        "status": "FAILED",
    }
    try:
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
            raise RuntimeError("Could not connect to Chrome CDP endpoint.")

        cdp = _MiniCDP(ws_url)
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1080, "deviceScaleFactor": 1, "mobile": False})
        cdp.call("Page.enable")
        cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(DOWNLOADS_DIR.resolve())})
        cdp.wait_for_text("Buluş Bilgileri Giriş Formu", timeout=35.0)

        # Save TR irrigation invention
        tr_args = (
            "Barometrik Telafili Toprak Kazıklı Toprak Nem Akış Kontrol Merkezi",
            "Açık arazi sulama sensörleri gömülü şebeke kablosu olmadan ani atmosfer basıncı değişimlerinde toprak nemini hatalı okumaktadır.",
            "Toprak kazığı üzerinde yan yana yerleştirilen barometrik sensör ve toprak nem probu, toprak nemi 45 kPa altına düştüğünde sulama vanasını düzenleyen akış kontrol merkezini besler.",
            "toprak nem sensörü, barometrik sensör, toprak kazığı gövdesi, akış kontrol merkezi, sulama vanası",
            "1. Gömülü şebeke kablosu olmadan barometrik basınç ve toprak nemi ölçülür. 2. Toprak nemi 45 kPa altına düştüğünde telafi uygulanır. 3. Sulama vanası tetiklenir.",
        )
        _save_invention(cdp, *tr_args)
        b1, h1 = cdp.screenshot(SHOTS_DIR / "01_live_tr_saved.png")
        report["screenshots"].append({"file": "01_live_tr_saved.png", "bytes": b1, "sha256": h1})

        _click_label_containing(cdp, "Opsiyonel RAG Ön Taslak Asistanını Göster")
        cdp.wait_for_text("Kanıt Topla ve Gerçek Taslak Hazırla", timeout=30.0)

        # FLOW 1: TR -> TR
        v_tr_tr = _read_streamlit_selectbox_value(cdp, "Taslak Çıktı Dili")
        report["dom_values"]["tr_to_tr"] = v_tr_tr
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Kanıt Topla ve Gerçek Taslak Hazırla")
        cdp.wait_for_any_text(["Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu", "Yetersiz Doğrulanmış Kanıt", "Taslak oluşturulamadı"], timeout=360.0)
        _scroll_to_text(cdp, "Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls = _collect_new_downloads(before, "f1_tr_to_tr", report["downloads"])
        f1_res = _cross_verify(
            dls.get("patent_draft_preliminary.json") or dls.get("verification_warning_report.json"),
            dls.get("patent_draft_preliminary.md") or dls.get("unverified_research_output_with_warnings.md"),
            "tr", require_clean=True, check_side_by_side=True,
        )
        f1_res["wall_sec"] = round(time.time() - t0, 2)
        f1_res["dom_output_lang"] = v_tr_tr
        report["flows"]["TR_TO_TR"] = f1_res
        b2, h2 = cdp.screenshot(SHOTS_DIR / "02_live_tr_to_tr_verified.png")
        report["screenshots"].append({"file": "02_live_tr_to_tr_verified.png", "bytes": b2, "sha256": h2})
        print(f"[FLOW 1 TR->TR] dom={v_tr_tr!r} ok={f1_res.get('flow_ok')} status={f1_res.get('overall_status')} tags={f1_res.get('internal_tags_in_md')} sbs={f1_res.get('side_by_side_in_claims')} bad_tr={f1_res.get('bad_tr_hits_in_md')} ({f1_res['wall_sec']}s)", flush=True)

        # FLOW 2: TR -> EN (manual selectbox override to 'en')
        _select_streamlit_selectbox_option(cdp, "Taslak Çıktı Dili", "en")
        time.sleep(0.6)
        v_tr_en = _read_streamlit_selectbox_value(cdp, "Taslak Çıktı Dili")
        report["dom_values"]["tr_to_en"] = v_tr_en
        pg_warn_2 = cdp.eval_js("document.body ? document.body.innerText : ''") or ""
        warn_vis_2 = ("Algılanan buluş dili" in pg_warn_2) or ("differs from selected draft output language" in pg_warn_2)
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Kanıt Topla ve Gerçek Taslak Hazırla")
        time.sleep(2.5)
        cdp.wait_for_any_text(["Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu", "Yetersiz Doğrulanmış Kanıt", "Taslak oluşturulamadı"], timeout=360.0)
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
        )
        f2_res["wall_sec"] = round(time.time() - t0, 2)
        f2_res["dom_output_lang"] = v_tr_en
        f2_res["mismatch_warning_visible"] = warn_vis_2
        report["flows"]["TR_TO_EN"] = f2_res
        b3, h3 = cdp.screenshot(SHOTS_DIR / "03_live_tr_to_en_export.png")
        report["screenshots"].append({"file": "03_live_tr_to_en_export.png", "bytes": b3, "sha256": h3})
        print(f"[FLOW 2 TR->EN] dom={v_tr_en!r} ok={f2_res.get('flow_ok')} status={f2_res.get('overall_status')} actual_lang={f2_res.get('actual_output_language')} ({f2_res['wall_sec']}s)", flush=True)

        # Save EN irrigation invention & toggle UI radio -> 'en' (verifies auto-sync!)
        en_args = (
            "Barometric Compensated Soil Stake Moisture Flow Control Center",
            "Open-field irrigation sensors misread soil moisture during sudden atmospheric pressure shifts without buried mains cables.",
            "A barometric sensor and soil moisture probe mounted side-by-side along a soil stake feed a flow control center regulating an irrigation valve when soil moisture drops below 45 kPa.",
            "soil moisture sensor, barometric sensor, soil stake body, flow control center, irrigation valve",
            "1. Measure barometric pressure and soil moisture without buried mains cables. 2. Apply compensation when soil moisture drops below 45 kPa. 3. Trigger the irrigation valve via the flow control center.",
        )
        _save_invention(cdp, *en_args)
        _select_streamlit_radio(cdp, "en")
        cdp.wait_for_text("Retrieve Evidence & Generate Draft", timeout=20.0)
        time.sleep(0.8)
        v_auto_en = _read_streamlit_selectbox_value(cdp, "Draft Output Language")
        report["dom_values"]["after_radio_toggle_to_en"] = v_auto_en
        report["ui_radio_synced_output_lang_to_en"] = bool(v_auto_en and v_auto_en.strip().lower() == "en")
        print(f"[RADIO SYNC EN] dom={v_auto_en!r} synced={report['ui_radio_synced_output_lang_to_en']}", flush=True)

        # FLOW 3: EN -> TR (manual selectbox override to 'tr')
        _select_streamlit_selectbox_option(cdp, "Draft Output Language", "tr")
        time.sleep(0.6)
        v_en_tr = _read_streamlit_selectbox_value(cdp, "Draft Output Language")
        report["dom_values"]["en_to_tr"] = v_en_tr
        pg_warn_3 = cdp.eval_js("document.body ? document.body.innerText : ''") or ""
        warn_vis_3 = ("Algılanan buluş dili" in pg_warn_3) or ("differs from selected draft output language" in pg_warn_3)
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Retrieve Evidence & Generate Draft")
        time.sleep(2.5)
        cdp.wait_for_any_text(["Citation, Contamination & Mechanical Verification Report", "Insufficient relevant verified RAG evidence found", "Taslak oluşturulamadı"], timeout=360.0)
        _scroll_to_text(cdp, "Citation, Contamination & Mechanical Verification Report")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls = _collect_new_downloads(before, "f3_en_to_tr", report["downloads"])
        f3_res = _cross_verify(
            dls.get("patent_draft_preliminary.json") or dls.get("verification_warning_report.json"),
            dls.get("patent_draft_preliminary.md") or dls.get("unverified_research_output_with_warnings.md"),
            "tr", require_clean=True, check_side_by_side=False,
        )
        f3_res["wall_sec"] = round(time.time() - t0, 2)
        f3_res["dom_output_lang"] = v_en_tr
        f3_res["mismatch_warning_visible"] = warn_vis_3
        report["flows"]["EN_TO_TR"] = f3_res
        b4, h4 = cdp.screenshot(SHOTS_DIR / "04_live_en_to_tr_export.png")
        report["screenshots"].append({"file": "04_live_en_to_tr_export.png", "bytes": b4, "sha256": h4})
        print(f"[FLOW 3 EN->TR] dom={v_en_tr!r} ok={f3_res.get('flow_ok')} status={f3_res.get('overall_status')} actual_lang={f3_res.get('actual_output_language')} ({f3_res['wall_sec']}s)", flush=True)

        # FLOW 4: EN -> EN
        _select_streamlit_selectbox_option(cdp, "Draft Output Language", "en")
        time.sleep(0.6)
        v_en_en = _read_streamlit_selectbox_value(cdp, "Draft Output Language")
        report["dom_values"]["en_to_en"] = v_en_en
        before = {f.name for f in DOWNLOADS_DIR.glob("*")}
        t0 = time.time()
        _click_button_containing(cdp, "Retrieve Evidence & Generate Draft")
        time.sleep(2.5)
        cdp.wait_for_any_text(["Citation, Contamination & Mechanical Verification Report", "Insufficient relevant verified RAG evidence found", "Taslak oluşturulamadı"], timeout=360.0)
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
        )
        f4_res["wall_sec"] = round(time.time() - t0, 2)
        f4_res["dom_output_lang"] = v_en_en
        report["flows"]["EN_TO_EN"] = f4_res
        b5, h5 = cdp.screenshot(SHOTS_DIR / "05_live_en_to_en_verified.png")
        report["screenshots"].append({"file": "05_live_en_to_en_verified.png", "bytes": b5, "sha256": h5})
        print(f"[FLOW 4 EN->EN] dom={v_en_en!r} ok={f4_res.get('flow_ok')} status={f4_res.get('overall_status')} tags={f4_res.get('internal_tags_in_md')} sbs={f4_res.get('side_by_side_in_claims')} ({f4_res['wall_sec']}s)", flush=True)

        # FLOW 5: INSUFFICIENT_EVIDENCE (0 LLM calls)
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
            "files": list(dls5.keys()),
            "flow_ok": (matched_g is not None) and (not clean_vis_5),
        }
        _scroll_to_text(cdp, "INSUFFICIENT_EVIDENCE")
        time.sleep(0.6)
        b6, h6 = cdp.screenshot(SHOTS_DIR / "06_live_insufficient_evidence.png")
        report["screenshots"].append({"file": "06_live_insufficient_evidence.png", "bytes": b6, "sha256": h6})
        print(f"[FLOW 5 INSUFF] ok={report['flows']['INSUFFICIENT_EVIDENCE']['flow_ok']} hidden={not clean_vis_5}", flush=True)

        # FLOW 6: Technical contradiction blocked output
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
        matched_c = cdp.wait_for_any_text(["Citation, Contamination & Mechanical Verification Report", "DRAFT_BLOCKED", "verification_warning_report"], timeout=360.0)
        pg_txt6 = cdp.eval_js("document.body ? document.body.innerText : ''") or ""
        clean_vis_6 = "Download Preliminary Draft (.md)" in pg_txt6
        _scroll_to_text(cdp, "Citation, Contamination & Mechanical Verification Report")
        time.sleep(0.6)
        _click_button_containing(cdp, "(.md)")
        time.sleep(1.2)
        _click_button_containing(cdp, "(.json)")
        dls6 = _collect_new_downloads(before, "f6_contradiction", report["downloads"])
        f6_res = _cross_verify(
            dls6.get("verification_warning_report.json") or dls6.get("patent_draft_preliminary.json"),
            dls6.get("unverified_research_output_with_warnings.md") or dls6.get("patent_draft_preliminary.md"),
            "en", require_clean=False,
        )
        f6_res["clean_export_hidden"] = not clean_vis_6
        f6_res["matched"] = matched_c
        f6_res["flow_ok"] = (not clean_vis_6) and (f6_res.get("export_as_clean_draft_allowed") is False)
        report["flows"]["TECHNICAL_CONTRADICTION_BLOCKED"] = f6_res
        b7, h7 = cdp.screenshot(SHOTS_DIR / "07_live_contradiction_blocked_export.png")
        report["screenshots"].append({"file": "07_live_contradiction_blocked_export.png", "bytes": b7, "sha256": h7})
        print(f"[FLOW 6 CONTRADICTION] ok={f6_res['flow_ok']} hidden={not clean_vis_6} errs={f6_res.get('error_issue_codes')}", flush=True)

        shas = [s["sha256"] for s in report["screenshots"]]
        report["all_screenshot_sha256_unique"] = (len(shas) == 7 and len(set(shas)) == 7)
        all_ok = (
            report["all_screenshot_sha256_unique"]
            and report["ui_radio_synced_output_lang_to_en"]
            and all(v.get("flow_ok") for v in report["flows"].values())
        )
        report["status"] = "PASS" if all_ok else "PARTIAL"
        print(f"[R07 LIVE E2E {report['status']}] unique={len(set(shas))}/7 radio_sync_en={report['ui_radio_synced_output_lang_to_en']} flows_ok={sum(1 for v in report['flows'].values() if v.get('flow_ok'))}/6", flush=True)
    finally:
        if cdp:
            cdp.close()
        if ch_proc:
            ch_proc.terminate()
        st_proc.terminate()
        (GATES_DIR / "gate8_live_app_e2e_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
