"""Feature-Flagged Modular RAG & Patent Draft View (PAT-0800-D01-R02 GATE-10).

Guarantees:
- Uses `ModularPatentDraftingPipeline` (Stage A Fact Registry -> B Cited Prior Art + Hydration ->
  C Isolated Description -> D Isolated Claims -> E Programmatic Assembly -> F Contamination Verifier).
- Uses shared `prepare_unified_retrieval_query()` (same API as benchmarks, zero double-stripping).
- Safe Export Gate:
  * `DRAFT_VERIFIED_MECHANICAL` -> allows standard `patent_draft_preliminary.md` / `.json` export.
  * `DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT` or `DRAFT_WITH_ISSUES` -> BLOCKS clean draft
    download and offers ONLY explicitly labeled warning research output / verification report!
- Clearly separates 26,857 metadata catalog, 609 local full-text, 560 RAG-eligible HUPD,
  and 49 HTML-limited records.
- Keeps Production ML (`ML_NOT_TRAINED / NOT_READY`) and Experimental ML (`AI_EXPERIMENTAL_ONLY`)
  strictly separate; `BM25` remains the default.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from src.drafting.fact_registry import build_user_disclosure_registry
from src.drafting.language import detect_text_language
from src.drafting.llm_provider import BaseLLMProvider, OllamaLocalProvider
from src.drafting.modular_pipeline import ModularPatentDraftingPipeline, extract_r02_metadata
from src.drafting.pipeline import DraftingResult, format_invention_text
from src.drafting.schemas import ContextBudgetConfig
from src.drafting.tr_query_translator import translate_structured_invention_tr_to_en
from src.drafting.verifier import evaluate_clean_export_gate
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.catalog_search import DEFAULT_DB_PATH, PatentCatalogSearcher

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXP_ARTIFACT_DIR = (
    PROJECT_ROOT / "data" / "staging" / "ml_experiments" / "PAT-0710-AI-D01-R01" / "model_artifact"
)
DEFAULT_EXP_PINNED_SHA256 = "b58e1c5dffe1cf024a5f6e740360948a6032e6a05461fe02c6868ba961315a1d"
CANDIDATE_OLLAMA_MODELS = ("qwen2.5:7b-instruct", "qwen2.5:3b-instruct")
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"
MODEL_MODE_LABELS: dict[str, dict[str, str]] = {
    "tr": {
        "qwen2.5:7b-instruct": "Kaliteli Mod — 7B (qwen2.5:7b-instruct, ~2–3 dk)",
        "qwen2.5:3b-instruct": "Hızlı Mod — 3B (qwen2.5:3b-instruct, ~25–45 sn)",
    },
    "en": {
        "qwen2.5:7b-instruct": "Quality Mode — 7B (qwen2.5:7b-instruct, ~2–3 min)",
        "qwen2.5:3b-instruct": "Fast Mode — 3B (qwen2.5:3b-instruct, ~25–45 s)",
    },
}
STAGE_LABELS_TR: dict[str, str] = {
    "STAGE_A_REGISTRY": "Aşama A — Buluş Özellik ve Kısıt Defteri (UF/UC)",
    "RETRIEVAL_AND_RELEVANCE": "Kanıt Arama ve Alan-Bağımsız İlgililik Filtresi",
    "STAGE_B_PRIOR_ART": "Aşama B — Önceki Teknik Analizi ve Span-ID Atıf Seçimi",
    "STAGE_C_DESCRIPTION": "Aşama C — İzole Teknik Açıklama Yazımı",
    "STAGE_D1_IND_CLAIM": "Aşama D1 — Bağımsız İstem Yazımı",
    "STAGE_D2_DEP_CLAIMS": "Aşama D2 — Bağımlı İstem Yazımı",
    "STAGE_E_ASSEMBLY_POLISH": "Aşama E — Birleştirme ve Sınırlı Terminoloji Düzeltmesi",
    "STAGE_F_VERIFICATION": "Aşama F — Yapısal UC, Atıf, Yokluk ve Kontaminasyon Doğrulaması",
}
STAGE_LABELS_EN: dict[str, str] = {
    "STAGE_A_REGISTRY": "Stage A — Disclosure Fact & Constraint Registry (UF/UC)",
    "RETRIEVAL_AND_RELEVANCE": "Evidence Retrieval & Domain-Agnostic Relevance Filter",
    "STAGE_B_PRIOR_ART": "Stage B — Prior-Art Analysis & Span-ID Citation Selection",
    "STAGE_C_DESCRIPTION": "Stage C — Isolated Technical Description",
    "STAGE_D1_IND_CLAIM": "Stage D1 — Independent Claim Drafting",
    "STAGE_D2_DEP_CLAIMS": "Stage D2 — Dependent Claims Drafting",
    "STAGE_E_ASSEMBLY_POLISH": "Stage E — Assembly & Bounded Terminology Polish",
    "STAGE_F_VERIFICATION": "Stage F — Structured UC, Citation, Absence & Contamination Verification",
}
DEFAULT_RETRIEVAL_STRATEGY = "R1"
DEFAULT_CONTEXT_LIMIT = 4096
DEFAULT_OUTPUT_RESERVE = 1400
DEFAULT_TIMEOUT_SEC = 360.0


def _resolve_default_model_and_strategy() -> tuple[str, str]:
    """Read verified R03 Stage 1/2 locks if present; fall back deterministically."""
    model_choice = DEFAULT_OLLAMA_MODEL
    strat_choice = DEFAULT_RETRIEVAL_STRATEGY
    r03_root = PROJECT_ROOT / "data" / "staging" / "rag_experiments" / "PAT-0800-D01-R03"
    lock_r1 = r03_root / "gates" / "gate1_retrieval_selection_lock.json"
    if lock_r1.exists():
        try:
            d = json.loads(lock_r1.read_text(encoding="utf-8"))
            if d.get("selected_strategy") in {"R0", "R1", "R2", "R3", "R4"}:
                strat_choice = str(d["selected_strategy"])
        except Exception:
            pass
    lock_m = r03_root / "tables" / "gate6_model_3b_vs_7b_comparison.json"
    if lock_m.exists():
        try:
            dm = json.loads(lock_m.read_text(encoding="utf-8"))
            if dm.get("selected_model_for_r03") in CANDIDATE_OLLAMA_MODELS:
                model_choice = str(dm["selected_model_for_r03"])
        except Exception:
            pass
    return model_choice, strat_choice

_UI_TEXT: dict[str, dict[str, str]] = {
    "tr": {
        "heading": "Modüler ve Kanıta Dayalı RAG Ön Taslak Asistanı (Yerel LLM)",
        "caption": (
            "Aşama A–F modüler üretim: yalnızca ilgililik eşiğini geçen doğrulanmış HUPD tam metinleri "
            "(560 uygun / 49 HTML dışlandı). Üretim ML: `ML_NOT_TRAINED / NOT_READY`."
        ),
        "q_lang": "Sorgu / Buluş Dili",
        "out_lang": "Taslak Çıktı Dili",
        "ranker": "Sıralama Yöntemi",
        "tr_mode": "Türkçe Arama Çeviri Yöntemi",
        "opt_bm25": "BM25 (Üretim Varsayılanı)",
        "opt_exp_ml": "EXPERIMENTAL — AI_EXPERIMENTAL_ONLY (SAFE_LINEAR_JSON_V1)",
        "pool_k": "RAG Aday Havuzu (Top-K)",
        "max_patents": "Maks. Kanıt Patent",
        "run_btn": "Kanıt Topla ve Gerçek Taslak Hazırla",
        "spinner": "Modüler Aşama A–F çalışıyor (ilgililik filtresi + yerel LLM)...",
        "llm_banner_missing": (
            "Yerel LLM sağlayıcısı (Ollama) hazır değil (`{status}`). "
            "Doğrulanmış kanıt toplama çalışır; sahte taslak üretilmez."
        ),
        "llm_banner_ready": "Yerel LLM hazır: `{model}` (digest `{ver}` — loopback `127.0.0.1`, proxy/redirect kapalı).",
        "ev_heading": "Kanıt Özeti: {contrib}/{sel} Patent Katkı Verdi ({n} pasaj, {rej} ilgisiz elendi)",
        "excluded_note": "Top-K öncesi dışlanan HTML/uygun olmayan kayıt: **{n}**",
        "budget_note": "Tahmini Kanıt Bütçesi: **{used} / {budget}** token | Bütçe dışı pasaj: **{omitted}**",
        "ver_heading": "Atıf, Kontaminasyon ve Mekanik Doğrulama Raporu",
        "export_clean_md": "Ön Taslağı Markdown Olarak İndir (.md)",
        "export_clean_json": "Kanıt ve Taslağı JSON Olarak İndir (.json)",
        "export_warn_md": "Uyarılı Araştırma Çıktısını İndir (TEMİZ TASLAK DEĞİLDİR) (.md)",
        "export_warn_json": "Doğrulama Uyarı Raporunu İndir (.json)",
        "export_ev_json": "Doğrulanmış Kanıt Paketini İndir (.json)",
        "draft_heading": "Oluşturulan 4 Bölümlü Patent Ön Taslağı",
        "no_ev_msg": "İlgililik eşiğini geçen doğrulanmış RAG kanıtı bulunamadı (bu durum buluşun yeni olduğunu KANITLAMAZ).",
    },
    "en": {
        "heading": "Modular Evidence-Grounded RAG Draft Assistant (Local LLM)",
        "caption": (
            "Stage A–F modular drafting: ONLY relevance-filtered verified HUPD full-text patents "
            "(560 eligible / 49 HTML excluded). Production ML: `ML_NOT_TRAINED / NOT_READY`."
        ),
        "q_lang": "Query / Disclosure Language",
        "out_lang": "Draft Output Language",
        "ranker": "Ranking Method",
        "tr_mode": "Turkish Query Translation Mode",
        "opt_bm25": "BM25 (Production Default)",
        "opt_exp_ml": "EXPERIMENTAL — AI_EXPERIMENTAL_ONLY (SAFE_LINEAR_JSON_V1)",
        "pool_k": "RAG Candidate Pool (Top-K)",
        "max_patents": "Max Evidence Patents",
        "run_btn": "Retrieve Evidence & Generate Draft",
        "spinner": "Running modular Stages A–F (relevance filter + local LLM)...",
        "llm_banner_missing": (
            "Local LLM runtime (Ollama) is not ready (`{status}`). "
            "Verified evidence retrieval works normally; NO fake draft is generated."
        ),
        "llm_banner_ready": "Local LLM ready: `{model}` (digest `{ver}` — loopback `127.0.0.1`, no proxy/redirect).",
        "ev_heading": "Evidence Summary: {contrib}/{sel} Contributing Patents ({n} passages, {rej} irrelevant rejected)",
        "excluded_note": "HTML/ineligible records excluded prior to Top-K: **{n}**",
        "budget_note": "Estimated Evidence Budget: **{used} / {budget}** tokens | Budget-omitted passages: **{omitted}**",
        "ver_heading": "Citation, Contamination & Mechanical Verification Report",
        "export_clean_md": "Download Preliminary Draft (.md)",
        "export_clean_json": "Download Draft & Evidence (.json)",
        "export_warn_md": "Download Warning Research Output (NOT A CLEAN DRAFT) (.md)",
        "export_warn_json": "Download Verification Warning Report (.json)",
        "export_ev_json": "Download Verified Evidence Bundle (.json)",
        "draft_heading": "Generated 4-Section Preliminary Patent Draft",
        "no_ev_msg": "Insufficient relevant verified RAG evidence found (does NOT establish novelty).",
    },
}


def get_live_llm_status_badge() -> tuple[str, str]:
    """Return concise truthful `(label, streamlit_status_state)` for the main `app.py` overview."""
    def_model, _ = _resolve_default_model_and_strategy()
    try:
        for cand_m in (def_model, *[m for m in CANDIDATE_OLLAMA_MODELS if m != def_model]):
            prov = OllamaLocalProvider(
                model=cand_m,
                context_limit_tokens=DEFAULT_CONTEXT_LIMIT,
                timeout_sec=5.0,
            )
            health = prov.check_health()
            if health.available:
                return (
                    f"Aktif — Yerel LLM Hazır ({health.model_id}, Ollama {health.ollama_version})",
                    "complete",
                )
        return (
            f"Modüler Altyapı Aktif — Yerel LLM Hazır Değil (UNAVAILABLE)",
            "running",
        )
    except Exception:
        return ("Modüler Altyapı Aktif — Yerel LLM Kontrol Edilemedi", "running")


def format_unverified_warning_banner(draft_status: str, output_language: str) -> str:
    """Build language-matched unverified warning Markdown banner (zero TR leaks on EN drafts)."""
    if str(output_language or "tr").lower() == "en":
        return (
            "> **WARNING — NOT A CLEAN DRAFT (`"
            + str(draft_status)
            + "`):** Automated verification detected contamination or citation/schema/language warnings. "
            "This file was downloaded strictly for research review.\n\n"
        )
    return (
        "> **UYARI — TEMİZ TASLAK DEĞİLDİR (`"
        + str(draft_status)
        + "`):** Otomatik doğrulama kontaminasyon veya atıf/şema/dil uyarısı tespit etmiştir. "
        "Bu dosya yalnızca araştırma incelemesi amacıyla indirilmiştir.\n\n"
    )


def _compute_settings_signature(
    invention: dict[str, Any],
    q_lang: str,
    out_lang: str,
    rank_choice: str,
    tr_mode: str,
    pool_k: int,
    max_pats: int,
    model_id: str,
) -> str:
    payload = json.dumps(
        {
            "inv": invention,
            "ql": q_lang,
            "ol": out_lang,
            "rk": rank_choice,
            "trm": tr_mode,
            "k": pool_k,
            "mp": max_pats,
            "m": model_id,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def render_rag_draft_section(
    current_invention: dict[str, Any],
    bm25_engine: BM25SearchEngine,
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    ml_artifact_dir: Optional[Path] = None,
    expected_model_sha256: Optional[str] = None,
) -> None:
    """Render the optional modular RAG evidence retrieval, real local LLM drafting, and safe export UI."""
    ui_lang_sel = st.radio(
        "RAG Arayüz Dili / UI Language",
        options=["tr", "en"],
        index=0 if st.session_state.get("rag_ui_lang", "tr") == "tr" else 1,
        horizontal=True,
        key="rag_ui_lang_radio",
    )
    prev_ui_lang = st.session_state.get("_rag_prev_ui_lang")
    if prev_ui_lang is not None and prev_ui_lang != ui_lang_sel:
        st.session_state["rag_output_lang_select"] = ui_lang_sel
    elif "rag_output_lang_select" not in st.session_state:
        st.session_state["rag_output_lang_select"] = ui_lang_sel
    st.session_state["_rag_prev_ui_lang"] = ui_lang_sel
    st.session_state["rag_ui_lang"] = ui_lang_sel
    t = _UI_TEXT[ui_lang_sel]

    st.markdown(f"### {t['heading']}")
    st.caption(t["caption"])

    def_model, def_strategy = _resolve_default_model_and_strategy()
    col_m1, col_m2 = st.columns([2, 1])
    with col_m1:
        selected_model = st.selectbox(
            "Yerel LLM Modu / Model Seçimi" if ui_lang_sel == "tr" else "Local LLM Mode / Model",
            options=list(CANDIDATE_OLLAMA_MODELS),
            index=list(CANDIDATE_OLLAMA_MODELS).index(def_model) if def_model in CANDIDATE_OLLAMA_MODELS else 0,
            format_func=lambda m: MODEL_MODE_LABELS[ui_lang_sel].get(m, m),
            disabled=(llm_provider is not None),
            key="rag_model_select",
        )
        st.caption(
            "Mod adlandırması R03 mekanik bulgularına dayanır (7B: 12/14 vs 3B: 7/14, TR–EN farkı 0% vs 42.9%); "
            "7B'nin her senaryoda daha iyi olduğu garanti edilmez. Güvenlik doğrulayıcıları her iki modda da aynı sıkılıktadır."
            if ui_lang_sel == "tr"
            else "Mode labels reflect R03 mechanical benchmarks (7B: 12/14 vs 3B: 7/14, TR–EN gap 0% vs 42.9%); "
            "7B is NOT guaranteed better on every scenario. Identical strict verifiers run on both modes."
        )
    with col_m2:
        selected_strategy = st.selectbox(
            "Arama Stratejisi" if ui_lang_sel == "tr" else "Retrieval Strategy",
            options=["R1", "R2", "R3", "R4", "R0"],
            index=["R1", "R2", "R3", "R4", "R0"].index(def_strategy) if def_strategy in {"R0", "R1", "R2", "R3", "R4"} else 0,
            key="rag_strategy_select",
        )

    provider = (
        llm_provider
        if llm_provider is not None
        else OllamaLocalProvider(
            model=selected_model,
            context_limit_tokens=DEFAULT_CONTEXT_LIMIT,
            timeout_sec=DEFAULT_TIMEOUT_SEC,
        )
    )
    health = provider.check_health()
    if health.available:
        short_d = (health.model_digest_full or health.model_version)[:12]
        st.success(t["llm_banner_ready"].format(model=health.model_id, ver=short_d))
    else:
        st.info(t["llm_banner_missing"].format(status=health.status))

    col_l1, col_l2, col_l3, col_l4 = st.columns(4)
    with col_l1:
        q_lang = st.selectbox(t["q_lang"], options=["auto", "tr", "en"], index=0, key="rag_query_lang_select")
    with col_l2:
        out_lang = st.selectbox(
            t["out_lang"],
            options=["tr", "en"],
            key="rag_output_lang_select",
        )
    with col_l3:
        rank_choice = st.selectbox(
            t["ranker"],
            options=["BM25", "EXPERIMENTAL_ML"],
            format_func=lambda x: t["opt_bm25"] if x == "BM25" else t["opt_exp_ml"],
            key="rag_ranker_select",
        )
    with col_l4:
        tr_mode = st.selectbox(
            t["tr_mode"],
            options=["T6", "T4", "T3"],
            index=0,
            format_func=lambda x: {"T6": "T6 Hybrid (Sözlük+LLM)", "T4": "T4 LLM Çeviri", "T3": "T3 Sözlük"}[x],
            key="rag_tr_mode_select",
        )

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        pool_k = st.slider(t["pool_k"], min_value=20, max_value=50, value=30, step=5, key="rag_pool_k_slider")
    with col_p2:
        max_pats = st.slider(t["max_patents"], min_value=4, max_value=8, value=5, step=1, key="rag_max_patents_slider")

    inv_txt_chk = format_invention_text(current_invention)
    if inv_txt_chk.strip():
        det_inv_lang = detect_text_language(inv_txt_chk)
        if det_inv_lang in {"tr", "en"} and det_inv_lang != out_lang:
            st.warning(
                (
                    f"Algılanan buluş dili (`{det_inv_lang.upper()}`) ile seçili taslak çıktı dili (`{out_lang.upper()}`) "
                    "farklı. Çapraz dil üretim istiyorsanız devam edebilirsiniz; aksi halde 'Taslak Çıktı Dili'ni değiştirin."
                    if ui_lang_sel == "tr"
                    else f"Detected invention language (`{det_inv_lang.upper()}`) differs from selected draft output language "
                    f"(`{out_lang.upper()}`). Change 'Draft Output Language' unless cross-language drafting is intended."
                )
            )

    cur_sig = _compute_settings_signature(
        current_invention, q_lang, out_lang, rank_choice, tr_mode, pool_k, max_pats, provider.model_id
    )
    run_clicked = st.button(t["run_btn"], type="primary", use_container_width=True, key="rag_run_btn")

    last_sig = st.session_state.get("rag_last_settings_sig")
    if not run_clicked and last_sig is not None and last_sig != cur_sig:
        st.session_state["rag_last_result"] = None
        st.session_state["rag_last_markdown"] = None
        st.session_state["rag_last_status"] = None
        st.session_state["rag_last_settings_sig"] = None

    if run_clicked:
        art_dir = ml_artifact_dir if ml_artifact_dir is not None else DEFAULT_EXP_ARTIFACT_DIR
        pinned_sha = (
            expected_model_sha256
            if expected_model_sha256 is not None
            else (DEFAULT_EXP_PINNED_SHA256 if art_dir == DEFAULT_EXP_ARTIFACT_DIR else None)
        )
        stage_labels = STAGE_LABELS_TR if ui_lang_sel == "tr" else STAGE_LABELS_EN
        status_title = (
            f"Gerçek yerel üretim çalışıyor ({MODEL_MODE_LABELS[ui_lang_sel].get(provider.model_id, provider.model_id)})..."
            if ui_lang_sel == "tr"
            else f"Running real local generation ({MODEL_MODE_LABELS[ui_lang_sel].get(provider.model_id, provider.model_id)})..."
        )
        with st.status(status_title, expanded=True) as status_box:
            stage_log: list[str] = []

            def _on_stage(stage_key: str, phase: str, details: dict[str, Any]) -> None:
                lbl = stage_labels.get(stage_key, stage_key)
                if phase == "start":
                    status_box.update(label=f"⏳ {lbl}...", state="running")
                elif phase == "done":
                    lat_txt = f" ({details['latency_ms'] / 1000.0:.1f} sn)" if details.get("latency_ms") else ""
                    extra = ""
                    if stage_key == "RETRIEVAL_AND_RELEVANCE":
                        extra = f" — {details.get('contributing_patents', 0)} patent, {details.get('passages', 0)} pasaj, {details.get('rejected_irrelevant', 0)} elendi"
                    elif stage_key == "STAGE_B_PRIOR_ART":
                        extra = f" — {details.get('quotes_verified', 0)} span alıntısı doğrulandı"
                    elif stage_key == "STAGE_E_ASSEMBLY_POLISH" and details.get("polish_edits"):
                        extra = f" — {details.get('polish_edits')} yazım düzeltmesi"
                    elif stage_key == "STAGE_F_VERIFICATION":
                        extra = f" — {details.get('overall_status', '')}"
                    line = f"✅ {lbl}{lat_txt}{extra}"
                    stage_log.append(line)
                    st.write(line)

            cat_searcher = PatentCatalogSearcher(db_path=DEFAULT_DB_PATH) if DEFAULT_DB_PATH.exists() else None
            mod_pipe = ModularPatentDraftingPipeline(
                bm25_engine,
                llm_provider=provider,
                catalog_searcher=cat_searcher,
            )
            bcfg = ContextBudgetConfig(
                model_context_limit_tokens=DEFAULT_CONTEXT_LIMIT,
                output_reserve_tokens=DEFAULT_OUTPUT_RESERVE,
                max_tokens_per_patent=650,
            )
            struct_en_dict: Optional[dict[str, Any]] = None
            if health.available or q_lang in {"tr", "auto"}:
                try:
                    status_box.update(label="⏳ TR→EN yapısal sorgu çevirisi..." if ui_lang_sel == "tr" else "⏳ Structured TR→EN query translation...", state="running")
                    seq = translate_structured_invention_tr_to_en(
                        current_invention,
                        llm_provider=(provider if health.available else None),
                        query_language=q_lang,
                        timeout_sec=90.0,
                    )
                    struct_en_dict = seq.to_dict()
                except Exception:
                    struct_en_dict = None

            res: DraftingResult = mod_pipe.run_modular(
                current_invention,
                mode="RAG",
                query_language=q_lang,
                output_language=out_lang,
                tr_method=tr_mode,
                candidate_pool_k=pool_k,
                max_patents=max_pats,
                max_passages_per_patent=2,
                budget_config=bcfg,
                enable_relevance_filter=True,
                min_relevance_threshold=0.22,
                enable_contamination_checks=True,
                use_experimental_ml=(rank_choice == "EXPERIMENTAL_ML"),
                ml_artifact_dir=str(art_dir) if rank_choice == "EXPERIMENTAL_ML" else None,
                expected_model_sha256=pinned_sha if rank_choice == "EXPERIMENTAL_ML" else None,
                timeout_sec=DEFAULT_TIMEOUT_SEC,
                allow_generate_when_no_evidence=False,
                retrieval_strategy=selected_strategy,
                structured_en=struct_en_dict,
                split_stage_d=True,
                allow_ungrounded_fallback_draft=False,
                max_stage_retries=1,
                progress_callback=_on_stage,
            )
            status_box.update(
                label=f"Tamamlandı: {res.draft_status}" if ui_lang_sel == "tr" else f"Finished: {res.draft_status}",
                state="complete" if res.draft_status == "DRAFT_VERIFIED_MECHANICAL" else "error",
            )
            exp_dict = res.to_export_dict(include_raw_output=False)
            r02m = extract_r02_metadata(res)
            if r02m:
                stage_trace_summary = [
                    {
                        "stage_id": tr.get("stage_id"),
                        "retry_attempt": tr.get("retry_attempt"),
                        "ok": tr.get("ok"),
                        "done_reason": tr.get("done_reason"),
                        "latency_ms": tr.get("latency_ms"),
                        "input_tokens": tr.get("input_tokens"),
                        "output_tokens": tr.get("output_tokens"),
                        "tokens_per_sec": tr.get("tokens_per_sec"),
                        "error_code": tr.get("error_code"),
                        "system_prompt_sha256": tr.get("system_prompt_sha256"),
                        "user_prompt_sha256": tr.get("user_prompt_sha256"),
                        "raw_response_sha256": tr.get("raw_response_sha256"),
                    }
                    for tr in (r02m.get("llm_call_traces") or [])
                    if isinstance(tr, dict)
                ]
                exp_dict["r02_metadata"] = {
                    "architecture_variant": r02m.get("architecture_variant"),
                    "retrieval_strategy": r02m.get("retrieval_strategy"),
                    "evidence_bundle_sha256": r02m.get("evidence_bundle_sha256"),
                    "fact_registry": r02m.get("fact_registry"),
                    "structured_en_meta": r02m.get("structured_en_meta"),
                    "llm_call_count": len(r02m.get("llm_call_traces") or []),
                    "stage_trace_summary": stage_trace_summary,
                    "polish_report": r02m.get("polish_report"),
                    "stage_log": stage_log,
                    "hydration_report": {
                        k: v for k, v in (r02m.get("hydration_report") or {}).items()
                        if k != "raw_stage_b"
                    } if r02m.get("hydration_report") else None,
                    "stage_latencies_ms": r02m.get("stage_latencies_ms"),
                    "tr_query_translation": r02m.get("tr_query_translation"),
                    "ranking_details": r02m.get("ranking_details"),
                    "repair_audit": r02m.get("repair_audit"),
                }
            st.session_state["rag_last_result"] = exp_dict
            st.session_state["rag_last_markdown"] = res.draft_markdown
            st.session_state["rag_last_status"] = res.draft_status
            st.session_state["rag_last_settings_sig"] = cur_sig
        st.rerun()

    last_res = st.session_state.get("rag_last_result")
    if not last_res:
        return

    ev_b = last_res.get("evidence_bundle") or {}
    ev_items = ev_b.get("evidence_items") or []
    contrib_pats = ev_b.get("contributing_patents") or []
    bud = ev_b.get("budget_report") or {}
    r02m_ui = last_res.get("r02_metadata") or {}

    if ev_b.get("fallback_used"):
        st.warning(f"Experimental ML fallback to BM25: {ev_b.get('fallback_reason')}")

    trm = r02m_ui.get("tr_query_translation")
    if trm and trm.get("detected_query_language") == "tr":
        st.caption(
            f"TR→EN ({trm.get('method_id')}, fallback={trm.get('fallback_used')}): "
            f"`{trm.get('retrieval_query_en', '')}`"
        )

    st.markdown(
        f"#### {t['ev_heading'].format(contrib=ev_b.get('contributing_evidence_patent_count', len(contrib_pats)), sel=ev_b.get('selected_candidate_patent_count', 0), n=len(ev_items), rej=ev_b.get('rejected_irrelevant_patents_count', 0))}"
    )
    st.caption(
        t["excluded_note"].format(n=ev_b.get("excluded_ineligible_patents_before_selection", 0))
        + " | "
        + t["budget_note"].format(
            used=bud.get("evidence_tokens_used_estimated", 0),
            budget=bud.get("dynamic_evidence_budget_used", bud.get("evidence_budget_tokens", 0)),
            omitted=len(bud.get("omitted_passages_due_to_budget") or []),
        )
    )

    # Compact User Disclosure Fact Registry summary (UF-xx components + UR-xx relations + UC-xx constraints)
    reg_ui = r02m_ui.get("fact_registry") or {}
    reg_feats = [f for f in (reg_ui.get("features") or []) if f.get("feature_type") == "COMPONENT"]
    reg_cons = [f for f in (reg_ui.get("features") or []) if f.get("feature_type") == "CONSTRAINT"]
    reg_rels = list(reg_ui.get("relations") or [])
    ev_sha_short = str(r02m_ui.get("evidence_bundle_sha256") or "")[:16]
    if ev_sha_short:
        st.caption(
            f"Mimari: `{r02m_ui.get('architecture_variant', 'MODULAR_V9_R09')}` | "
            f"Strateji: `{r02m_ui.get('retrieval_strategy', 'R1')}` | "
            f"Kanıt SHA-256: `{ev_sha_short}...` | "
            f"LLM Çağrı: `{r02m_ui.get('llm_call_count', 0)}`"
        )
    if reg_feats or reg_cons or reg_rels:
        with st.expander(f"Kullanıcı Buluş Özellik, İlişki ve Kısıt Defteri (`UF-xx`: {len(reg_feats)}, `UR-xx`: {len(reg_rels)}, `UC-xx`: {len(reg_cons)})", expanded=False):
            for rf in reg_feats:
                st.markdown(f"- **`[{rf['feature_id']}]`** {rf['original_user_text']} (`{rf['user_confirmed_status']}`)")
            for rr in reg_rels:
                mand_lbl = " *(İstemlerde Zorunlu)*" if rr.get("mandatory_in_claims") else ""
                st.markdown(f"- **`[{rr['ur_id']}]`** *({rr['relation_type']}:{rr['relation_subtype']}){mand_lbl}* {rr['original_user_text']}")
            for rc in reg_cons:
                st.markdown(f"- **`[{rc['feature_id']}]`** *(Kısıt)* {rc['original_user_text']} (`{rc['source_field']}`)")

    if ev_b.get("abstention_triggered"):
        st.warning(f"{t['no_ev_msg']} (`{ev_b.get('abstention_reason')}`)")
    else:
        for pat in contrib_pats:
            with st.container(border=True):
                pub = pat["publication_number"]
                url = pat.get("source_url")
                head = f"[{pub}]({url}) — {pat['official_title']}" if url else f"{pub} — {pat['official_title']}"
                st.markdown(f"**{head}**")
                st.caption(
                    f"Aile: `{pat['patent_family']}` | Durum: `{pat['text_availability_status']}` | "
                    f"İstemler: `{'VAR' if pat.get('has_claims') else 'YOK'}` ({pat.get('claims_count', 0)}) | "
                    f"RAG Uygun: **`{pat.get('rag_evidence_eligible')}`** | "
                    f"Pasaj: {pat.get('included_evidence_passages', 0)}"
                )

    ver = last_res.get("verification_report")
    md_text = st.session_state.get("rag_last_markdown")
    if md_text:
        st.markdown(f"#### {t['draft_heading']}")
        if last_res.get("is_mock_output"):
            st.warning("TEST_MOCK_ONLY — Deterministik test çıktısıdır, gerçek LLM sonucu değildir.")

        draft_status = last_res.get("draft_status")
        draft_out_lang = str(
            last_res.get("output_language")
            or (last_res.get("draft_data") or {}).get("output_language")
            or out_lang
            or "tr"
        ).lower()
        input_contras = list(
            (reg_ui.get("input_contradictions") or [])
            or ((ver or {}).get("input_contradiction_details") or [])
        )
        if input_contras:
            msg_hdr = (
                "PRE-GENERATION INPUT SELF-CONTRADICTION DETECTED: Clean draft export is blocked."
                if draft_out_lang == "en"
                else "ÜRETİM ÖNCESİ KULLANICI GİRDİ ÇELİŞKİSİ TESPİT EDİLDİ: Temiz taslak dışa aktarımı engellendi."
            )
            st.error(
                f"**{msg_hdr}**\n\n"
                + "\n".join(f"- `[{ic.get('uc_id', 'INPUT')}]` {ic.get('reason', '')}" for ic in input_contras[:5])
            )
        clean_export_ok, gate_reasons = evaluate_clean_export_gate(
            draft_status,
            ver,
            rendered_markdown=md_text,
            output_language=draft_out_lang,
            draft_dict=last_res.get("draft_data"),
            fact_registry=(
                reg_ui
                if reg_ui
                else (build_user_disclosure_registry(current_invention) if isinstance(current_invention, dict) else None)
            ),
        )
        if draft_status == "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT":
            st.error(
                "DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT: Ağır teknik kontaminasyon, önceki teknik "
                "sızıntısı veya dil karışması tespit edildi. **Temiz patent taslağı indirmesi engellendi.**"
            )
        elif draft_status == "DRAFT_WITH_ISSUES" or not clean_export_ok:
            st.warning(
                (
                    f"Verification warnings detected (`{ver.get('overall_status') if ver else 'ISSUES'}`). "
                    "This output cannot be downloaded as a clean final draft; only a warning research output is available."
                    if draft_out_lang == "en"
                    else f"Doğrulama uyarıları tespit edildi (`{ver.get('overall_status') if ver else 'ISSUES'}`). "
                    "Bu çıktı temiz nihai taslak olarak indirilemez; yalnızca uyarılı araştırma çıktısı verilir."
                )
            )

        st.markdown(md_text)

        if ver:
            with st.expander(t["ver_heading"], expanded=True):
                st.markdown(
                    f"- **Durum:** `{ver.get('overall_status')}` | **Şema:** `{ver.get('schema_valid')}` | "
                    f"**Atıf:** {ver.get('valid_mechanical_citations')}/{ver.get('total_citations_checked')} | "
                    f"**Alıntı:** {ver.get('exact_quotes_verified')}/{ver.get('exact_quotes_checked')} | "
                    f"**Bileşen (UF):** {ver.get('component_coverage_rate', ver.get('user_feature_coverage_rate'))} | "
                    f"**İlişki (UR):** {ver.get('technical_relations_preserved_mechanical', 0)}/{ver.get('technical_relations_total', 0)} "
                    f"(İnceleme: {ver.get('technical_relations_needs_human_review', 0)}) | "
                    f"**UC Kısıtları:** {ver.get('uc_constraints_preserved', 0)}/{ver.get('uc_constraints_total', 0)} | "
                    f"**Yokluk Aşımı:** {ver.get('whole_patent_absence_flags_count', 0)} | "
                    f"**Kontaminasyon:** {ver.get('contamination_events_count', 0)} | "
                    f"**Hayalet Yayın No:** {ver.get('phantom_publication_events_count', 0)} | "
                    f"**Temiz Export İzni:** `{clean_export_ok}`"
                )
                with st.expander("Ham Doğrulama JSON Detayları", expanded=False):
                    st.json(ver)

        col_d1, col_d2 = st.columns(2)
        if clean_export_ok:
            with col_d1:
                st.download_button(
                    t["export_clean_md"],
                    data=md_text,
                    file_name="patent_draft_preliminary.md",
                    mime="text/markdown",
                    key="rag_dl_md_btn",
                )
            with col_d2:
                st.download_button(
                    t["export_clean_json"],
                    data=json.dumps(last_res, indent=2, ensure_ascii=False),
                    file_name="patent_draft_preliminary.json",
                    mime="application/json",
                    key="rag_dl_json_btn",
                )
        else:
            warn_banner = format_unverified_warning_banner(str(draft_status), draft_out_lang)
            with col_d1:
                st.download_button(
                    t["export_warn_md"],
                    data=warn_banner + md_text,
                    file_name="unverified_research_output_with_warnings.md",
                    mime="text/markdown",
                    key="rag_dl_warn_md_btn",
                )
            with col_d2:
                st.download_button(
                    t["export_warn_json"],
                    data=json.dumps(
                        {
                            "output_language": draft_out_lang,
                            "draft_status": draft_status,
                            "prompt_version": last_res.get("prompt_version"),
                            "architecture_variant": r02m_ui.get("architecture_variant"),
                            "model_id": last_res.get("model_id"),
                            "model_version": last_res.get("model_version"),
                            "repair_audit": r02m_ui.get("repair_audit"),
                            "stage_trace_summary": r02m_ui.get("stage_trace_summary") or [],
                            "clean_draft_export_blocked": True,
                            "clean_export_gate_reasons": gate_reasons,
                            "input_contradiction_detected": bool((ver or {}).get("input_contradiction_detected", False)),
                            "verification_report": ver,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    file_name="verification_warning_report.json",
                    mime="application/json",
                    key="rag_dl_warn_json_btn",
                )
    else:
        err_status = last_res.get("draft_status")
        if err_status in {"LLM_ERROR", "MALFORMED_JSON", "GENERATION_TRUNCATED", "INPUT_TOO_LONG", "CONTEXT_LIMIT_EXCEEDED"}:
            st.error(
                f"Taslak oluşturulamadı (`{err_status}` / `{last_res.get('error_code')}`): "
                f"{last_res.get('error_message') or ''}"
            )
        elif err_status == "INSUFFICIENT_EVIDENCE":
            st.warning(
                f"Yetersiz Doğrulanmış Kanıt (`INSUFFICIENT_EVIDENCE` / `{last_res.get('error_code')}`): "
                "İlgililik eşiğini geçen doğrulanmış HUPD tam metin patenti bulunamadığı için "
                "ilgisiz kaynakla boşluk doldurulmamış ve RAG taslağı durdurulmuştur. "
                "**Bu durum buluşun yeni olduğunu kanıtlamaz.**"
            )
        else:
            st.info(
                f"Taslak durumu: `{err_status}` "
                f"({last_res.get('error_code') or 'NO_LLM'}) — {last_res.get('error_message') or ''}"
            )
        st.download_button(
            t["export_ev_json"],
            data=json.dumps(last_res, indent=2, ensure_ascii=False),
            file_name="rag_evidence_bundle.json",
            mime="application/json",
            key="rag_dl_ev_json_btn",
        )
