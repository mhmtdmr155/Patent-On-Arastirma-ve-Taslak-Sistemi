"""
Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Ön Taslağı Hazırlama Sistemi
Ana Streamlit Uygulaması (PAT-0005 / PAT-0305 / PAT-0610-D01 Gate A6 / PAT-0620-D01 Katman A-B-C).

Üç açık ve birbirinden ayrılmış arama katmanı sunar:
- Katman A (BROAD_DISCOVERY): SQLite FTS5 genel metadata kataloğunda alan bağımsız aday keşfi.
- Katman B (TECHNICAL_EVIDENCE_SEARCH): Doğrulanmış yerel tam metin pasaj korpuslarında (BASELINE_V1, MULTIDOMAIN_V2, GENERAL_V3) BM25 arama.
- Katman C (İzinli Harici Keşif): Varsayılan kapalı, kullanıcı onaylı ve öngörünümlü USPTO Open Data Portal (ODP) metadata keşfi (RAG kanıtı değildir).
"""

import hashlib
from pathlib import Path
from typing import Any, Optional
import uuid
import streamlit as st

from src.data.providers.uspto_odp import USPTOOpenDataPortalProvider, preview_external_query
from src.retrieval.bm25_engine import BM25SearchEngine, CORPUS_VERSIONS, get_corpus_state_signature
from src.retrieval.catalog_search import (
    DEFAULT_DB_PATH,
    PatentCatalogSearcher,
    normalize_turkish_technical_query,
)
from src.retrieval.coverage import (
    apply_external_discovery_to_coverage,
    deduplicate_cross_source_results,
    generate_coverage_report,
)


def clean_components(raw_input: str) -> list[str]:
    """
    Kullanıcının girdiği bileşen metnini temizler.
    Virgül veya yeni satır ile ayrılmış girdileri ayıklar,
    boşlukları temizler ve sırayı koruyarak boş olmayanları döndürür.
    """
    if not raw_input or not isinstance(raw_input, str):
        return []

    normalized = raw_input.replace("\n", ",")
    tokens = normalized.split(",")

    cleaned: list[str] = []
    seen: set[str] = set()

    for item in tokens:
        stripped = item.strip()
        if stripped and stripped not in seen:
            cleaned.append(stripped)
            seen.add(stripped)

    return cleaned


def validate_invention_data(
    title: str,
    technical_problem: str,
    proposed_solution: str,
    components_raw: str,
    working_steps: str,
) -> tuple[bool, dict[str, str], dict[str, Any] | None]:
    """
    Buluş formu alanlarını doğrular.
    Zorunlu alanların dolu olduğunu, yalnızca boşluk içermediğini ve
    en az bir geçerli bileşen bulunduğunu denetler.
    """
    errors: dict[str, str] = {}

    cleaned_title = title.strip() if isinstance(title, str) else ""
    if not cleaned_title:
        errors["title"] = "Buluş başlığı boş bırakılamaz."

    cleaned_problem = technical_problem.strip() if isinstance(technical_problem, str) else ""
    if not cleaned_problem:
        errors["technical_problem"] = "Teknik problem alanı boş bırakılamaz."

    cleaned_solution = proposed_solution.strip() if isinstance(proposed_solution, str) else ""
    if not cleaned_solution:
        errors["proposed_solution"] = "Önerilen çözüm alanı boş bırakılamaz."

    cleaned_components_list = clean_components(components_raw)
    if not cleaned_components_list:
        errors["components"] = "En az bir geçerli temel bileşen girilmelidir."

    cleaned_steps = working_steps.strip() if isinstance(working_steps, str) else ""
    if not cleaned_steps:
        errors["working_steps"] = "Çalışma adımları alanı boş bırakılamaz."

    if errors:
        return False, errors, None

    validated_invention: dict[str, Any] = {
        "title": cleaned_title,
        "technical_problem": cleaned_problem,
        "proposed_solution": cleaned_solution,
        "components": cleaned_components_list,
        "working_steps": cleaned_steps,
    }

    return True, {}, validated_invention


def initialize_session_state() -> None:
    """
    Session State anahtarlarını başlangıç değerleriyle tanımlar.
    Mevcut state değerlerini ezmez.
    """
    defaults: dict[str, Any] = {
        "current_invention": None,
        "current_query": "",
        "search_results": [],
        "coverage_report": None,
        "query_normalization_info": None,
        "search_error": None,
        "search_mode": "TECHNICAL_EVIDENCE_SEARCH",
        "corpus_version": "GENERAL_V3",
        "fts_match_mode": "OR",
        "enable_tr_norm": False,
        "last_search_context": None,
        "external_discovery_enabled": False,
        "external_user_confirmed": False,
        "external_session_nonce": uuid.uuid4().hex[:12],
        "external_consent_binding": None,
        "external_results": [],
        "external_unique_results": [],
        "external_duplicate_results": [],
        "external_search_status": "EXTERNAL_SEARCH_NOT_ATTEMPTED",
        "external_error": None,
        "external_query_preview": None,
        "comparison_data": {},
        "generated_draft": None,
        "edited_draft": None,
        "selected_ranking_method": "BM25",
        "generation_settings": {"language": "tr"},
        "rag_feature_enabled": False,
        "rag_ui_lang": "tr",
        "rag_last_result": None,
        "rag_last_markdown": None,
        "rag_last_status": None,
        "form_feedback_msg": None,
        "form_feedback_type": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource
def get_search_engine(corpus_version: str = "GENERAL_V3", state_sig: Optional[tuple] = None) -> BM25SearchEngine:
    """Seçilen sürümlü yerel tam metin korpusu için BM25 arama motorunu yükler (manifest/korpus değişiminde yenilenir)."""
    return BM25SearchEngine.from_corpus_version(corpus_version)


@st.cache_resource
def get_catalog_searcher(db_path_str: str = str(DEFAULT_DB_PATH)) -> PatentCatalogSearcher:
    """SQLite FTS5 genel metadata kataloğu arama motorunu yükler."""
    p = Path(db_path_str)
    if not p.exists():
        raise FileNotFoundError(f"Katalog veritabanı bulunamadı: {p}")
    return PatentCatalogSearcher(db_path=p)


def _clear_external_state() -> None:
    """Harici keşif katmanına ait oturum alanlarını ve sorgu-bağlı onayı temizler."""
    st.session_state["external_user_confirmed"] = False
    st.session_state["external_consent_binding"] = None
    st.session_state["external_results"] = []
    st.session_state["external_unique_results"] = []
    st.session_state["external_duplicate_results"] = []
    st.session_state["external_search_status"] = "EXTERNAL_SEARCH_NOT_ATTEMPTED"
    st.session_state["external_error"] = None
    st.session_state["external_query_preview"] = None


def reset_invention_state() -> None:
    """
    Yeni buluş girişi için aktif buluş ve bağımlı sonuç alanlarını sıfırlar.
    """
    st.session_state["current_invention"] = None
    st.session_state["current_query"] = ""
    st.session_state["search_results"] = []
    st.session_state["coverage_report"] = None
    st.session_state["query_normalization_info"] = None
    st.session_state["search_error"] = None
    st.session_state["last_search_context"] = None
    _clear_external_state()
    st.session_state["external_discovery_enabled"] = False
    st.session_state["comparison_data"] = {}
    st.session_state["generated_draft"] = None
    st.session_state["edited_draft"] = None
    st.session_state["rag_last_result"] = None
    st.session_state["rag_last_markdown"] = None
    st.session_state["rag_last_status"] = None
    st.session_state["form_feedback_msg"] = "Buluş formu temizlendi. Yeni buluş bilgilerini girebilirsiniz."
    st.session_state["form_feedback_type"] = "info"


def save_invention(
    title: str,
    technical_problem: str,
    proposed_solution: str,
    components_raw: str,
    working_steps: str,
) -> bool:
    """
    Form girdilerini doğrular ve geçerliyse Session State'e kaydeder.
    Eğer buluş içeriği değişmişse önceki arama ve taslak sonuçlarını temizler.
    """
    is_valid, errors, validated_data = validate_invention_data(
        title=title,
        technical_problem=technical_problem,
        proposed_solution=proposed_solution,
        components_raw=components_raw,
        working_steps=working_steps,
    )

    if not is_valid:
        error_msgs = "\n".join(f"• {msg}" for msg in errors.values())
        st.session_state["form_feedback_msg"] = f"Lütfen formdaki eksik alanları tamamlayınız:\n{error_msgs}"
        st.session_state["form_feedback_type"] = "error"
        return False

    previous_invention = st.session_state.get("current_invention")

    if previous_invention != validated_data:
        st.session_state["current_query"] = ""
        st.session_state["search_results"] = []
        st.session_state["coverage_report"] = None
        st.session_state["query_normalization_info"] = None
        st.session_state["search_error"] = None
        st.session_state["last_search_context"] = None
        _clear_external_state()
        st.session_state["comparison_data"] = {}
        st.session_state["generated_draft"] = None
        st.session_state["edited_draft"] = None
        st.session_state["rag_last_result"] = None
        st.session_state["rag_last_markdown"] = None
        st.session_state["rag_last_status"] = None

    st.session_state["current_invention"] = validated_data
    st.session_state["form_feedback_msg"] = f"Buluş bilgileri başarıyla kaydedildi: \"{validated_data['title']}\""
    st.session_state["form_feedback_type"] = "success"
    return True


def execute_search(
    query_text: str,
    search_mode: str,
    corpus_version: str = "GENERAL_V3",
    fts_match_mode: str = "OR",
    enable_tr_norm: bool = False,
    catalog_db_path: Optional[Path] = None,
) -> None:
    """
    Seçilen arama moduna göre gerçek arama yürütür.
    Katalog veya korpus eksikse açık hata durumu yazar; eski korpusa sessizce düşmez.
    Türkçe genişletilmiş sorguyu aramaya uygular; orijinal sorguyu ve retrieved/displayed sayılarını ayrı saklar.
    """
    cleaned_query = (query_text or "").strip()
    if not cleaned_query:
        st.session_state["current_query"] = ""
        st.session_state["search_results"] = []
        st.session_state["coverage_report"] = None
        st.session_state["query_normalization_info"] = None
        st.session_state["search_error"] = None
        st.session_state["last_search_context"] = None
        _clear_external_state()
        return

    st.session_state["current_query"] = cleaned_query
    st.session_state["search_mode"] = search_mode
    st.session_state["corpus_version"] = corpus_version
    st.session_state["fts_match_mode"] = fts_match_mode
    st.session_state["enable_tr_norm"] = enable_tr_norm
    st.session_state["search_error"] = None
    _clear_external_state()

    norm_info = normalize_turkish_technical_query(cleaned_query) if enable_tr_norm else None
    st.session_state["query_normalization_info"] = norm_info
    effective_query = (
        norm_info["expanded_query"]
        if (norm_info and norm_info.get("is_expanded"))
        else cleaned_query
    )

    active_ctx = {
        "query": cleaned_query,
        "search_mode": search_mode,
        "corpus_version": corpus_version,
        "fts_match_mode": fts_match_mode,
        "enable_tr_norm": enable_tr_norm,
    }

    try:
        if search_mode == "BROAD_DISCOVERY":
            db_target = Path(catalog_db_path) if catalog_db_path else DEFAULT_DB_PATH
            if not db_target.exists():
                raise FileNotFoundError(
                    f"Genel metadata kataloğu bulunamadı: {db_target}. "
                    "Lütfen önce `scripts/build_patent_catalog.py` betiğini çalıştırın."
                )
            searcher = get_catalog_searcher(str(db_target))
            raw_results, coverage = searcher.search(
                query=effective_query,
                match_mode=fts_match_mode,
                limit=5,
                enable_turkish_normalization=False,
                original_query=cleaned_query,
                displayed_count=5,
            )
            local_dicts = []
            for r in raw_results:
                d = r.to_dict()
                d["source_layer"] = "A_LOCAL_METADATA"
                d["rag_evidence_eligible"] = False
                local_dicts.append(d)
            st.session_state["search_results"] = local_dicts
            st.session_state["coverage_report"] = coverage.to_dict()
            st.session_state["last_search_context"] = active_ctx
        else:
            # TECHNICAL_EVIDENCE_SEARCH: seçilen sürümlü tam metin korpusuna bağlanır; sessiz fallback yok!
            engine = get_search_engine(
                corpus_version,
                state_sig=get_corpus_state_signature(corpus_version),
            )
            raw_results, coverage = engine.search_with_coverage(
                cleaned_query,
                top_k_patents=20,
                enable_turkish_normalization=enable_tr_norm,
                displayed_count=5,
            )
            local_dicts = []
            for r in raw_results[:5]:
                d = r.to_dict()
                d["source_layer"] = "B_LOCAL_PASSAGE"
                local_dicts.append(d)
            st.session_state["search_results"] = local_dicts
            st.session_state["coverage_report"] = coverage.to_dict()
            st.session_state["last_search_context"] = active_ctx
    except Exception as exc:
        st.session_state["search_results"] = []
        st.session_state["coverage_report"] = None
        st.session_state["last_search_context"] = None
        st.session_state["search_error"] = f"Arama indeksi/kaynak hatası ({search_mode} / {corpus_version}): {exc}"


def execute_external_discovery(
    query_text: str,
    user_confirmed: bool = False,
    provider: Optional[USPTOOpenDataPortalProvider] = None,
    limit: int = 5,
    expected_sanitized_query: Optional[str] = None,
    expected_target_endpoint: Optional[str] = None,
) -> dict[str, Any]:
    """
    Katman C (İzinli Harici Keşif): USPTO ODP üzerinden yalnızca kullanıcı onayı ve
    önizlemeli/kısaltılmış sorgu ile bibliyografik metadata keşfi yürütür.
    Yerel skorlarla harici sonuçları asla birleştirmez; harici veriyi RAG kanıtı saymaz.
    """
    cleaned_query = (query_text or "").strip()
    if not cleaned_query:
        st.session_state["external_results"] = []
        st.session_state["external_unique_results"] = []
        st.session_state["external_duplicate_results"] = []
        st.session_state["external_search_status"] = "EMPTY_QUERY"
        st.session_state["external_error"] = "Harici arama için en az bir teknik terim girilmelidir."
        st.session_state["external_query_preview"] = None
        return {"status": "EMPTY_QUERY", "results": [], "error": st.session_state["external_error"]}

    prov = provider if provider is not None else USPTOOpenDataPortalProvider()
    preview = preview_external_query(cleaned_query, target_endpoint=prov.search_url)
    st.session_state["external_query_preview"] = preview
    st.session_state["current_query"] = cleaned_query

    outcome = prov.discover_with_status(
        query=cleaned_query,
        limit=limit,
        user_confirmed=user_confirmed,
        expected_sanitized_query=expected_sanitized_query,
        expected_target_endpoint=expected_target_endpoint,
    )
    status = outcome.get("status", "UNKNOWN")
    raw_ext = [
        r.to_dict() if hasattr(r, "to_dict") else dict(r)
        for r in outcome.get("results", [])
    ]

    local_results = st.session_state.get("search_results", []) or []
    dedup = deduplicate_cross_source_results(local_results, raw_ext)
    ordered_ext = dedup["unique_external_results"] + dedup["overlapping_external_results"]

    st.session_state["external_results"] = ordered_ext
    st.session_state["external_unique_results"] = dedup["unique_external_results"]
    st.session_state["external_duplicate_results"] = dedup["overlapping_external_results"]
    st.session_state["external_search_status"] = status
    st.session_state["external_error"] = outcome.get("error")

    existing_cov = st.session_state.get("coverage_report")
    if isinstance(existing_cov, dict):
        updated_cov = apply_external_discovery_to_coverage(
            existing_cov,
            external_provider_name=prov.name,
            external_search_status=status,
            external_results_count=len(ordered_ext),
            external_query_sent=preview["sanitized_query"] if status == "OK" else None,
            deduplicated_overlap_count=dedup["overlap_count"],
            external_error_note=outcome.get("error"),
        )
        st.session_state["coverage_report"] = updated_cov
    else:
        ext_cov = generate_coverage_report(
            query_text=cleaned_query,
            total_matching=0,
            returned_count=0,
            displayed_count=0,
            corpus_version="external_only_no_local_search",
            search_mode="EXTERNAL_DISCOVERY_ONLY",
            technical_match_type="EXTERNAL_API_METADATA_ONLY",
            retrieval_strategy="USPTO Open Data Portal Permitted Bibliographic Discovery",
            scanned_sources=[],
            external_provider_name=prov.name,
            external_search_status=status,
            external_results_count=len(ordered_ext),
            external_query_sent=preview["sanitized_query"] if status == "OK" else None,
            deduplicated_overlap_count=dedup["overlap_count"],
            external_error_note=outcome.get("error"),
        )
        st.session_state["coverage_report"] = ext_cov.to_dict()

    return {**outcome, "dedup": dedup}


def render_ui() -> None:
    """Streamlit kullanıcı arayüzünü oluşturur."""
    st.set_page_config(
        page_title="Patent Ön Araştırma Sistemi",
        page_icon="📄",
        layout="wide",
    )

    initialize_session_state()

    st.title("Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Ön Taslağı Hazırlama Sistemi")
    st.caption("Buluş bilgilerinizi girerek genel katalog keşfi ve doğrulanmış tam metin pasaj araması yapabilirsiniz.")

    st.info(
        "📌 **Sistem Durumu:** `26.857` metadata kataloğu (`BROAD_DISCOVERY`), `609` yerel tam metin patenti "
        "(`560` RAG-uygun HUPD tam metin + `49` sınırlı HTML kaydı) ve opsiyonel **Modüler Yerel-LLM RAG Ön Taslak** "
        "modülü aktiftir. Varsayılan arama: **BM25**. Üretim ML: **`ML_NOT_TRAINED / NOT_READY`** "
        "(deneysel `AI_EXPERIMENTAL_ONLY` ayrıdır). İnsan uzman değerlendirmesi: `HUMAN_EXPERT_REVIEW_PENDING`."
    )

    if st.session_state.get("form_feedback_msg"):
        fb_type = st.session_state.get("form_feedback_type", "info")
        msg = st.session_state["form_feedback_msg"]
        if fb_type == "success":
            st.success(msg)
        elif fb_type == "error":
            st.error(msg)
        else:
            st.info(msg)

    col_form, col_summary = st.columns([1.1, 0.9], gap="large")
    current_inv = st.session_state.get("current_invention")

    with col_form:
        st.subheader("1. Buluş Bilgileri Giriş Formu")

        default_title = current_inv.get("title", "") if current_inv else ""
        default_problem = current_inv.get("technical_problem", "") if current_inv else ""
        default_solution = current_inv.get("proposed_solution", "") if current_inv else ""
        default_components = ", ".join(current_inv.get("components", [])) if current_inv else ""
        default_steps = current_inv.get("working_steps", "") if current_inv else ""

        with st.form(key="invention_form", clear_on_submit=False):
            title_input = st.text_input(
                label="Buluş Başlığı *",
                value=default_title,
                placeholder="Örnek: Sensör Tabanlı Sulama Kontrolü",
                help="Buluşun teknik amacını belirten kısa ve net başlık.",
            )

            problem_input = st.text_area(
                label="Teknik Problem *",
                value=default_problem,
                placeholder="Örnek: Tarımsal alanlarda kontrolsüz ve gereksiz su tüketiminin azaltılması.",
                help="Buluşun çözmeyi amaçladığı temel teknik zorluk.",
                height=100,
            )

            solution_input = st.text_area(
                label="Önerilen Çözüm *",
                value=default_solution,
                placeholder="Örnek: Toprak nemine ve sıcaklık verisine göre sulamanın otomatik kontrol edilmesi.",
                help="Teknik probleme getirilen somut mühendislik çözümü.",
                height=100,
            )

            components_input = st.text_area(
                label="Temel Bileşenler (Virgül veya yeni satır ile ayırınız) *",
                value=default_components,
                placeholder="Örnek: Toprak nem sensörü, Mikrodenetleyici, Solenoid vana, Röle modülü",
                help="Buluşu meydana getiren donanım, yazılım veya yapısal parçalar.",
                height=90,
            )

            steps_input = st.text_area(
                label="Çalışma Adımları *",
                value=default_steps,
                placeholder="Örnek: 1. Sensör verisi okunur. 2. Mikrodenetleyici eşik değerle kıyaslar. 3. Vana tetiklenir.",
                help="Bileşenlerin birlikte nasıl çalıştığını adım adım açıklayınız.",
                height=110,
            )

            submit_btn = st.form_submit_button(
                label="Buluş Bilgilerini Kaydet",
                use_container_width=True,
                type="primary",
            )

            if submit_btn:
                save_invention(
                    title=title_input,
                    technical_problem=problem_input,
                    proposed_solution=solution_input,
                    components_raw=components_input,
                    working_steps=steps_input,
                )
                st.rerun()

        if current_inv is not None:
            if st.button("Yeni Buluş Girişi (Formu Temizle)", use_container_width=True):
                reset_invention_state()
                st.rerun()

    with col_summary:
        st.subheader("2. Oturumda Kayıtlı Buluş Bilgileri")

        if current_inv is not None:
            st.markdown(f"### 📋 {current_inv['title']}")

            with st.container(border=True):
                st.markdown("**Teknik Problem:**")
                st.write(current_inv["technical_problem"])

                st.markdown("**Önerilen Çözüm:**")
                st.write(current_inv["proposed_solution"])

                st.markdown("**Temel Bileşenler:**")
                for comp in current_inv["components"]:
                    st.markdown(f"- {comp}")

                st.markdown("**Çalışma Adımları:**")
                st.write(current_inv["working_steps"])

            st.caption("🔒 Bu bilgiler yalnızca bu oturum süresince bellekte (Session State) tutulmaktadır. Harici bir servise gönderilmez.")
        else:
            st.info("Henüz kaydedilmiş bir buluş bilgisi bulunmamaktadır. Lütfen soldaki formu doldurarak 'Kaydet' butonuna basınız.")

    if current_inv is not None:
        st.markdown("---")
        st.subheader("2. Katmanlı Patent Ön Araştırması (A: Metadata, B: Tam Metin Pasaj, C: İzinli Harici Keşif)")
        st.caption(
            "Katman A (genel yerel metadata kataloğu), Katman B (doğrulanmış yerel tam metin pasajları) ve "
            "Katman C (opsiyonel izinli USPTO ODP harici metadata keşfi) sonuçları birbirinden ayrı sunulur; skorlar birleştirilmez."
        )

        st.info(
            "⚠️ **Hukuki / Değerlendirme Uyarısı:** Bu arama yalnızca yerel patent korpusundaki/kataloğundaki "
            "metinlerin BM25 terim eşleşmesine dayalı istatistiksel benzerlik sıralamasıdır. "
            "Kesin bir patentlenebilirlik, yenilik (novelty) veya patent ihlali (infringement) analizi niteliği taşımaz."
        )

        col_m1, col_m2, col_m3 = st.columns([1.2, 1.3, 1.0])
        with col_m1:
            mode_options = ["TECHNICAL_EVIDENCE_SEARCH", "BROAD_DISCOVERY"]
            cur_mode = st.session_state.get("search_mode", "TECHNICAL_EVIDENCE_SEARCH")
            mode_idx = mode_options.index(cur_mode) if cur_mode in mode_options else 0
            selected_mode = st.radio(
                "Arama Modu",
                options=mode_options,
                index=mode_idx,
                format_func=lambda m: (
                    "TECHNICAL_EVIDENCE_SEARCH (Katman B: Tam Metin Pasaj)"
                    if m == "TECHNICAL_EVIDENCE_SEARCH"
                    else "BROAD_DISCOVERY (Katman A: Metadata Kataloğu)"
                ),
                key="search_mode_radio",
            )
            st.session_state["search_mode"] = selected_mode

        with col_m2:
            if selected_mode == "TECHNICAL_EVIDENCE_SEARCH":
                ver_options = list(CORPUS_VERSIONS.keys())
                cur_ver = st.session_state.get("corpus_version", "GENERAL_V3")
                ver_idx = ver_options.index(cur_ver) if cur_ver in ver_options else 0
                selected_corpus = st.selectbox(
                    "Tam Metin Korpus Sürümü",
                    options=ver_options,
                    index=ver_idx,
                    format_func=lambda v: CORPUS_VERSIONS[v]["label"],
                    key="corpus_version_select",
                )
                st.session_state["corpus_version"] = selected_corpus
                selected_match_mode = st.session_state.get("fts_match_mode", "OR")
            else:
                selected_corpus = st.session_state.get("corpus_version", "GENERAL_V3")
                match_opts = ["OR", "AND"]
                cur_match = st.session_state.get("fts_match_mode", "OR")
                match_idx = match_opts.index(cur_match) if cur_match in match_opts else 0
                selected_match_mode = st.radio(
                    "Terim Kapsama Modu (FTS5)",
                    options=match_opts,
                    index=match_idx,
                    format_func=lambda x: "OR (Geniş Aday Keşfi)" if x == "OR" else "AND (Tüm Terimler Zorunlu)",
                    key="fts_match_mode_radio",
                )
                st.session_state["fts_match_mode"] = selected_match_mode

        with col_m3:
            enable_tr = st.checkbox(
                "Türkçe Teknik Terim Desteği",
                value=st.session_state.get("enable_tr_norm", False),
                help="Sınırlı yerel teknik sözlükle Türkçe terimleri İngilizce karşılıklarıyla genişletir (tam çeviri değildir).",
                key="enable_tr_norm_chk",
            )
            st.session_state["enable_tr_norm"] = enable_tr

        col_q, col_btn = st.columns([4, 1], gap="medium")
        with col_q:
            default_q = st.session_state.get("current_query", "")
            query_text = st.text_input(
                label="İngilizce veya Türkçe Teknik Arama Sorgusu *",
                value=default_q,
                placeholder="Örnek: soil moisture sensor wireless irrigation controller",
                help="Teknik terimleri giriniz. Türkçe teknik sözlük seçeneği işaretlenebilir.",
                key="search_query_input",
            )
        with col_btn:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            search_clicked = st.button(
                label="Patent Ara (BM25)",
                type="primary",
                use_container_width=True,
                key="search_btn",
            )

        # Mod / korpus / eşleşme modu / sorgu değiştiğinde önceki aramaya ait bayat sonuçları temizle
        last_ctx = st.session_state.get("last_search_context")
        current_ui_ctx = {
            "query": query_text.strip(),
            "search_mode": selected_mode,
            "corpus_version": selected_corpus,
            "fts_match_mode": selected_match_mode,
            "enable_tr_norm": enable_tr,
        }
        if not search_clicked and last_ctx is not None and last_ctx != current_ui_ctx:
            st.session_state["search_results"] = []
            st.session_state["coverage_report"] = None
            st.session_state["query_normalization_info"] = None
            st.session_state["search_error"] = None
            st.session_state["last_search_context"] = None
            st.session_state["current_query"] = ""
            _clear_external_state()

        if search_clicked:
            cleaned_query = query_text.strip()
            if not cleaned_query:
                st.warning("Lütfen arama yapmak için en az bir teknik terim giriniz.")
                execute_search("", selected_mode, selected_corpus, selected_match_mode, enable_tr)
            else:
                execute_search(cleaned_query, selected_mode, selected_corpus, selected_match_mode, enable_tr)
                st.rerun()

        # Katman C: Opsiyonel ve Varsayılan Kapalı İzinli Harici Keşif (USPTO ODP)
        ext_enabled = st.checkbox(
            "Katman C: İzinli Harici Patent Keşfini Etkinleştir (USPTO Open Data Portal — Varsayılan Kapalı)",
            value=st.session_state.get("external_discovery_enabled", False),
            help="Varsayılan olarak kapalıdır. Etkinleştirilse bile açık onayınız ve USPTO_ODP_API_KEY olmadan dış ağ çağrısı yapılmaz.",
            key="external_discovery_enabled_chk",
        )
        st.session_state["external_discovery_enabled"] = ext_enabled

        if ext_enabled:
            ext_provider = USPTOOpenDataPortalProvider()
            ext_access = ext_provider.check_access()
            preview_obj = preview_external_query(query_text.strip(), target_endpoint=ext_provider.search_url)
            st.session_state["external_query_preview"] = preview_obj
            sess_nonce = str(st.session_state.get("external_session_nonce") or "")
            cur_binding = hashlib.sha256(
                f"{sess_nonce}|{preview_obj['target_endpoint']}|{preview_obj['sanitized_query']}".encode("utf-8")
            ).hexdigest().lower()
            if st.session_state.get("external_consent_binding") != cur_binding:
                st.session_state["external_user_confirmed"] = False
                st.session_state["external_consent_binding"] = cur_binding

            with st.container(border=True):
                st.markdown("**Katman C — USPTO ODP Harici Metadata Keşfi (Gizlilik Önizlemesi & Açık Onay)**")
                st.caption(
                    f"Sağlayıcı Durumu: `{ext_access.value}` | Hedef: `{preview_obj['target_endpoint']}` | "
                    "Not: Harici sonuçlar yalnızca bibliyografik metadatadır ve **RAG kanıtı olarak kullanılmaz**."
                )
                st.code(preview_obj["sanitized_query"] or "(Sorgu metni henüz boş)", language="text")
                st.caption(preview_obj["privacy_notice"])
                if preview_obj.get("confidential_disclosure_warning") or preview_obj.get("any_redaction_applied"):
                    st.warning(
                        "⚠️ Gizlilik uyarısı: Sorgu kırpıldı veya maskelendi. Kırpma/maskeleme tek başına gizlilik "
                        "garantisi değildir; gizli buluş metni veya kişisel bilgi göndermeyin."
                    )

                if ext_access.value != "AVAILABLE":
                    st.info(
                        f"Harici sağlayıcı şu anda kullanılamıyor (`{ext_access.value}`). "
                        "Ücretsiz USPTO.gov hesabı ile `USPTO_ODP_API_KEY` tanımlandığında etkinleşir; yerel arama normal şekilde çalışmaya devam eder."
                    )

                ext_confirm_key = f"external_user_confirmed_chk_{cur_binding[:12]}"
                ext_confirm = st.checkbox(
                    "Yukarıdaki kısaltılmış teknik sorgunun yalnızca USPTO ODP API'sine gönderilmesini onaylıyorum",
                    value=bool(st.session_state.get("external_user_confirmed", False)),
                    key=ext_confirm_key,
                )
                st.session_state["external_user_confirmed"] = ext_confirm

                ext_btn_clicked = st.button(
                    label="Harici USPTO ODP Keşfi Çalıştır",
                    use_container_width=False,
                    key="external_search_btn",
                )
                if ext_btn_clicked:
                    cleaned_ext_q = query_text.strip()
                    if not cleaned_ext_q:
                        st.warning("Harici keşif için lütfen önce bir arama sorgusu giriniz.")
                    else:
                        execute_external_discovery(
                            cleaned_ext_q,
                            user_confirmed=ext_confirm,
                            provider=ext_provider,
                            expected_sanitized_query=preview_obj["sanitized_query"],
                            expected_target_endpoint=preview_obj["target_endpoint"],
                        )
                        st.rerun()

        if st.session_state.get("search_error"):
            st.error(st.session_state["search_error"])

        norm_info = st.session_state.get("query_normalization_info")
        if norm_info and (norm_info.get("is_expanded") or norm_info.get("unsupported_terms")):
            st.caption(
                f"🌐 Türkçe Sınırlı Sözlük: Orijinal `{norm_info['original_query']}` → Uygulanan `{norm_info['expanded_query']}` | "
                f"Sözlük dışı/çevrilmeyen terimler: {norm_info['unsupported_terms'] or 'Yok'} ({norm_info['translation_notice']})"
            )

        cov = st.session_state.get("coverage_report")
        if cov:
            with st.expander("📊 Kapsam Raporu (CoverageReport & ML Durumu)", expanded=False):
                st.markdown(
                    f"- **Arama Modu / Eşleşme Türü:** `{cov.get('search_mode')}` / `{cov.get('technical_match_type')}`\n"
                    f"- **Toplam Katalog:** {cov.get('total_catalog_size')} | **Yerel Tam Metin:** {cov.get('total_local_fulltext_corpus_size')} "
                    f"(**Claims+Desc Doğrulanmış:** {cov.get('claims_and_description_verified_count')}, **Yalnızca Desc:** {cov.get('description_only_count')})\n"
                    f"- **Eşleşen Toplam / Getirilen Aday / Ekranda Gösterilen:** "
                    f"{cov.get('total_matching')} / {cov.get('retrieved_count')} / {cov.get('displayed_count')} "
                    f"(**Sonuçta Tam Metin:** {cov.get('fulltext_in_returned_count')})\n"
                    f"- **Taranan Kaynaklar:** {', '.join(cov.get('scanned_sources', []))}\n"
                    f"- **Tarih Aralığı:** {cov.get('investigated_date_range')} | **Yetki Alanları:** {', '.join(cov.get('investigated_jurisdictions', []))}\n"
                    f"- **Harici Arama:** `{cov.get('external_search_status')}` "
                    f"(Sağlayıcı: `{cov.get('external_provider_name') or 'Yok'}`, Sonuç: {cov.get('external_results_count', 0)}, "
                    f"Çapraz Örtüşme: {cov.get('deduplicated_overlap_count', 0)}) | **ML Durumu:** `{cov.get('ml_reranker_status')}`"
                )
                st.caption(cov.get("legal_disclaimer", ""))

        results = st.session_state.get("search_results", [])
        if results:
            ranking_method = st.session_state.get("selected_ranking_method", "BM25")
            total_matching = (
                cov.get("total_matching", len(results))
                if cov
                else results[0].get("total_matching_patents", len(results))
            )
            retrieved_cnt = cov.get("retrieved_count", len(results)) if cov else len(results)
            displayed_results = results[:5]
            layer_heading = (
                "Katman A — Yerel Metadata Keşfi (SQLite FTS5)"
                if selected_mode == "BROAD_DISCOVERY"
                else "Katman B — Yerel Teknik Pasaj Araması (Doğrulanmış BM25)"
            )
            st.markdown(
                f"### 🎯 {layer_heading}: Eşleşen Toplam {total_matching} Patent Adayı "
                f"(Getirilen: {retrieved_cnt}, Gösterilen İlk {len(displayed_results)} Sonuç | "
                f"Sıralama: {ranking_method} | ML: `ML_NOT_TRAINED`)"
            )
            for idx, res in enumerate(displayed_results, start=1):
                with st.container(border=True):
                    r_header, r_metric = st.columns([4, 1])
                    with r_header:
                        pub_num = res["publication_number"]
                        doc_uri = res.get("document_source_uri") or res.get("source_url")
                        if doc_uri:
                            st.markdown(f"**{idx}. [{pub_num}]({doc_uri}) — {res['title']}**")
                        else:
                            st.markdown(f"**{idx}. {pub_num} — {res['title']}** *(Doğrulanmış belge URI yok)*")

                        app_num = res.get("application_number") or "N/A"
                        src_name = res.get("source_name") or res.get("provenance") or "Bilinmeyen Kaynak"
                        src_verif = res.get("source_verification_status") or res.get("identity_verification_status") or "UNVERIFIED"
                        text_stat = res.get("text_availability_status", "UNKNOWN")
                        claims_flag = f"VAR ({res.get('claims_count', 0)} istem)" if res.get("has_claims") else "YOK"
                        dom_val = res.get("technical_domain") or ", ".join(res.get("matched_domains", [])) or "Genel"
                        rag_badge = "RAG Kanıtı Uygun" if res.get("rag_evidence_eligible") else "RAG Hariç / Yalnızca Keşif"

                        st.caption(
                            f"Başvuru No: `{app_num}` | Kaynak: {src_name} (`{src_verif}`) | "
                            f"Durum: `{text_stat}` (`{rag_badge}`) | İstemler: **{claims_flag}** | Alan: `{dom_val}`"
                        )
                        if res.get("inventors") or res.get("assignee"):
                            inv_str = ", ".join(res.get("inventors", [])) or "Belirtilmemiş"
                            ass_str = res.get("assignee") or "Belirtilmemiş"
                            doc_loc = res.get("source_document_locator") or "section=description"
                            st.caption(f"Mucitler: {inv_str} | Hak Sahibi: {ass_str} | Konum: `{doc_loc}`")
                    with r_metric:
                        score_val = res.get("bm25_score", 0.0)
                        score_lbl = "FTS5 BM25" if selected_mode == "BROAD_DISCOVERY" else "BM25 Skoru"
                        st.metric(label=score_lbl, value=f"{score_val:.4f}")

                    if res.get("best_passage"):
                        section_name = res.get("best_section", "description").upper()
                        chunk_id = res.get("chunk_id", "")
                        internal_loc = res.get("internal_chunk_locator", "")
                        matching_count = len(res.get("top_passages", []))

                        st.markdown(
                            f"**En İlgili Pasaj Bölümü:** `{section_name}` | "
                            f"**İç Konum Belirteci:** `{internal_loc}` | "
                            f"**Eşleşen Pasaj:** {matching_count}"
                        )
                        with st.expander(f"📄 En İyi Pasaj Metnini Görüntüle ({chunk_id})"):
                            st.write(res.get("best_passage", ""))
                    else:
                        cpcs = ", ".join(res.get("cpc_codes", [])[:5]) or "Belirtilmemiş"
                        st.caption(f"🔎 Metadata Keşif Eşleşmesi (Başlık & CPC: `{cpcs}`). Tam metin pasajı mevcut değil.")
        elif st.session_state.get("current_query") and not st.session_state.get("search_error") and not st.session_state.get("external_results"):
            st.info(
                f"\"{st.session_state['current_query']}\" sorgusu için taranan yerel korpusta eşleşen ve pozitif skor üreten patent bulunamadı. "
                "Bu sonuç buluşun kesinlikle yeni (novel) veya patentlenebilir olduğu anlamına GELMEZ; resmi inceleme yerine geçmez."
            )

        # Katman C Sonuç Alanı (Yerel sonuçlardan ve yerel BM25/FTS5 skorlarından kesinlikle ayrı)
        ext_status = st.session_state.get("external_search_status", "EXTERNAL_SEARCH_NOT_ATTEMPTED")
        ext_results = st.session_state.get("external_results", [])
        if st.session_state.get("external_error"):
            st.warning(f"Katman C Harici Keşif Durumu (`{ext_status}`): {st.session_state['external_error']}")
        if ext_results:
            ext_unique = st.session_state.get("external_unique_results", [])
            ext_dups = st.session_state.get("external_duplicate_results", [])
            st.markdown(
                f"### 🌐 Katman C — İzinli Harici Patent Keşfi (USPTO ODP Metadata Only): "
                f"{len(ext_results)} Sonuç (Yeni: {len(ext_unique)}, Yerelle Örtüşen/Tekilleştirilmiş: {len(ext_dups)})"
            )
            st.caption(
                "Harici sonuçlar yalnızca bibliyografik metadatadır (`EXTERNAL_METADATA_ONLY`); tam metin/RAG kanıtı olarak kabul edilmez ve yerel BM25 skorlarıyla birleştirilmez."
            )
            for idx, eres in enumerate(ext_results[:5], start=1):
                with st.container(border=True):
                    e_id = eres.get("identifier", "N/A")
                    e_uri = eres.get("source_uri")
                    e_title = eres.get("title", "")
                    if e_uri:
                        st.markdown(f"**{idx}. [{e_id}]({e_uri}) — {e_title}**")
                    else:
                        st.markdown(f"**{idx}. {e_id} — {e_title}**")
                    dup_badge = (
                        f" | ⚠️ Yerel Sonuçlarla Örtüşme (`{', '.join(eres.get('matched_local_sources', []))}`)"
                        if eres.get("also_in_local")
                        else ""
                    )
                    st.caption(
                        f"Katman: `C_EXTERNAL_DISCOVERY` | Sağlayıcı: `{eres.get('provider_name')}` | "
                        f"Durum: `{eres.get('text_availability_status')}` | RAG Kanıtı: **HAYIR (`rag_evidence_eligible=False`)** | "
                        f"Skor: **Birleştirilmedi**{dup_badge}"
                    )
                    if eres.get("snippet"):
                        st.caption(eres["snippet"])

        # Opsiyonel Feature-Flagged RAG Ön Taslak Modülü (Varsayılan Kapalı — PAT-0800-D01)
        st.markdown("---")
        rag_enabled = st.checkbox(
            "Opsiyonel RAG Ön Taslak Asistanını Göster (Doğrulanmış HUPD Kanıtları — Deneysel)",
            value=st.session_state.get("rag_feature_enabled", False),
            help="Varsayılan kapalıdır. Yalnızca yerel olarak doğrulanmış 560 HUPD belgesini RAG kanıtı olarak kullanır; LLM yoksa sahte taslak üretmez.",
            key="rag_feature_enabled_chk",
        )
        st.session_state["rag_feature_enabled"] = rag_enabled
        if rag_enabled:
            from src.ui.rag_draft_view import render_rag_draft_section
            try:
                rag_engine = get_search_engine(
                    "GENERAL_V3",
                    state_sig=get_corpus_state_signature("GENERAL_V3"),
                )
                render_rag_draft_section(current_inv, rag_engine)
            except Exception as rag_exc:
                st.error(f"RAG modülü başlatılamadı (GENERAL_V3): {rag_exc}")

    st.markdown("---")
    st.subheader("3. Sistem Modül Durumları")

    col_m1, col_m2, col_m3 = st.columns(3)

    with col_m1:
        st.markdown("#### Katman 1: Patent Arama & Sıralama")
        st.status("BM25 Aktif (26.857 Katalog / 609 Yerel) | Üretim ML: ML_NOT_TRAINED", state="complete")
        st.caption(
            "Varsayılan sıralama: `BM25Okapi` (`560` RAG-uygun HUPD + `49` HTML sınırlı). "
            "Deneysel ML (`AI_EXPERIMENTAL_ONLY`) ayrı tutulur."
        )

    with col_m2:
        st.markdown("#### Katman 2: Modüler RAG & Patent Ön Taslağı")
        from src.ui.rag_draft_view import get_live_llm_status_badge
        rag_lbl, rag_state = get_live_llm_status_badge()
        st.status(rag_lbl, state=rag_state)
        st.caption("Aşama A–F modüler üretim, ilgililik filtresi, metadata hydration ve kontaminasyon doğrulayıcısı aktif.")

    with col_m3:
        st.markdown("#### Katman 3: Bilimsel Değerlendirme")
        st.status("Otomatik Deneyler Aktif | İnsan Uzman: HUMAN_EXPERT_REVIEW_PENDING", state="running")
        st.caption("0 gerçek insan etiketi; 77 kilitli final test adayı dokunulmadan korunmaktadır.")


if __name__ == "__main__":
    render_ui()
