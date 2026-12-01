"""
İnsan Denetimli Patent İlgililik Etiketleme Arayüzü (PAT-0404 / PAT-0500 / PAT-0700-D01).
Yerel Streamlit aracı: Bilimsel ML modeli eğitimi için insan denetçilerin
sorgu-patent çiftlerini inceleyip 0/1/2 ilgililik etiketi vermesini sağlar.

Çalışma Havuzları:
- POOL_A: Başlangıç Etiketleme Havuzu (200 çiftlik dengeli alt küme -> kanonik 680 kuyruk)
- POOL_B: Tüm Etiketleme Kuyruğu (680 çiftlik V1 baseline)
- POOL_C: Çok Alanlı Ön İzleme Havuzu (Multidomain V2 birleşik korpus, 330 çift)
- POOL_D: Çok Alanlı ML Eğitim Havuzu (GENERAL_V3, 7 teknik alan, 220 dondurulmuş çift)

PAT-0700-D01 İyileştirmeleri:
- Varsayılan kör mod: BM25 skoru, sırası ve örnekleme tabakası varsayılan olarak gizlidir.
- Varsayılan etiket seçimi yoktur; "Emin Değilim / Sonraya Bırak" etiketsiz atlar.
- Kaynak doğrulama sınırlamaları (HTML vs HUPD JSON) şeffaf gösterilir.
- Read-only korpus yüklemeleri önbelleğe alınırken aktif etiket deposu her zaman atomik okunur/yazılır.
"""

from pathlib import Path
import csv
import hashlib
import json
import sys
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.dataset import PatentMLDataset
from src.ml.label_store import ConcurrentUpdateError, LabelStore


def build_blind_display_order(records: list[dict], seed: int = 20261201, enabled: bool = True) -> list[dict]:
    """
    Returns records in a deterministic, unbiased display order keyed by SHA-256(seed:pair_id)
    so BM25 sampling blocks (HIGH -> MID_LOW -> HARD_NEGATIVE -> ZERO_BM25) are never
    presented sequentially during blind human labeling, while keeping order stable across reruns.
    """
    if not enabled or len(records) <= 1:
        return list(records)
    return sorted(
        records,
        key=lambda r: hashlib.sha256(f"{seed}:{r.get('pair_id', '')}".encode("utf-8")).hexdigest(),
    )


def select_blind_passages(pub_chunks: list[dict], max_passages: int = 4) -> list[dict]:
    """
    Selects representative passages deterministically from REAL document sections ONLY
    (BACKGROUND, DESCRIPTION, CLAIMS) WITHOUT ever inspecting evidence_chunk_id,
    bm25_score, bm25_rank, or sampling_stratum. Guarantees identical passage-selection
    rules for ZERO_BM25 and positive-BM25 candidates.
    """
    if not pub_chunks or max_passages <= 0:
        return []
    ordered = sorted(
        pub_chunks,
        key=lambda c: (int(c.get("chunk_order") or 0), str(c.get("chunk_id") or "")),
    )
    body = [c for c in ordered if str(c.get("section") or "").strip().upper() not in {"TITLE", "ABSTRACT"}]
    pool = body if body else ordered

    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    def _pick_from_section(section_name: str, quota: int) -> None:
        taken = 0
        for ch in pool:
            if taken >= quota or len(chosen) >= max_passages:
                break
            cid = str(ch.get("chunk_id") or "")
            if cid in chosen_ids:
                continue
            if str(ch.get("section") or "").strip().upper() == section_name:
                chosen.append(ch)
                if cid:
                    chosen_ids.add(cid)
                taken += 1

    _pick_from_section("BACKGROUND", 1)
    _pick_from_section("DESCRIPTION", 2)
    _pick_from_section("CLAIMS", 1)

    for ch in pool:
        if len(chosen) >= max_passages:
            break
        cid = str(ch.get("chunk_id") or "")
        if cid and cid in chosen_ids:
            continue
        chosen.append(ch)
        if cid:
            chosen_ids.add(cid)

    chosen.sort(key=lambda c: (int(c.get("chunk_order") or 0), str(c.get("chunk_id") or "")))
    return chosen

POOL_DEFINITIONS = {
    "POOL_A": {
        "id": "POOL_A",
        "display_name": "🎯 Başlangıç Etiketleme Havuzu (200 çift)",
        "queries_path": ROOT_DIR / "data" / "annotations" / "queries.csv",
        "patents_path": ROOT_DIR / "data" / "processed" / "patents.jsonl",
        "chunks_path": ROOT_DIR / "data" / "processed" / "chunks.jsonl",
        "queue_path": ROOT_DIR / "data" / "annotations" / "labeling_queue.csv",
        "canonical_queue_path": ROOT_DIR / "data" / "annotations" / "labeling_queue.csv",
        "manifest_path": ROOT_DIR / "data" / "annotations" / "balanced_candidate_pool_200.csv",
        "description": "Baseline V1: Akıllı sulama alanı, 200 dengeli başlangıç adayı (Kanonik 680 kuyruğunun filtrelenmiş görünümü).",
    },
    "POOL_B": {
        "id": "POOL_B",
        "display_name": "📚 Tüm Etiketleme Kuyruğu (680 çift)",
        "queries_path": ROOT_DIR / "data" / "annotations" / "queries.csv",
        "patents_path": ROOT_DIR / "data" / "processed" / "patents.jsonl",
        "chunks_path": ROOT_DIR / "data" / "processed" / "chunks.jsonl",
        "queue_path": ROOT_DIR / "data" / "annotations" / "labeling_queue.csv",
        "canonical_queue_path": ROOT_DIR / "data" / "annotations" / "labeling_queue.csv",
        "manifest_path": None,
        "description": "Baseline V1: Akıllı sulama alanı, 680 aday çiftlik tam kanonik kuyruk.",
    },
    "POOL_C": {
        "id": "POOL_C",
        "display_name": "🌐 Çok Alanlı Ön İzleme Havuzu (V2)",
        "queries_path": ROOT_DIR / "data" / "staging" / "multidomain_v2" / "multidomain_queries.csv",
        "patents_path": ROOT_DIR / "data" / "staging" / "multidomain_v2" / "preview_patents_combined.jsonl",
        "chunks_path": ROOT_DIR / "data" / "staging" / "multidomain_v2" / "preview_chunks_combined.jsonl",
        "queue_path": ROOT_DIR / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv",
        "canonical_queue_path": ROOT_DIR / "data" / "staging" / "multidomain_v2" / "multidomain_labeling_queue.csv",
        "manifest_path": None,
        "description": "Multidomain V2: Batarya, giyilebilir sağlık ve endüstriyel vizyon dahil çok alanlı havuz.",
    },
    "POOL_D": {
        "id": "POOL_D",
        "display_name": "🌍 Çok Alanlı ML Eğitim Havuzu (220 çift / V3)",
        "queries_path": ROOT_DIR / "data" / "annotations" / "general_multidomain_queries.csv",
        "patents_path": ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        "chunks_path": ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
        "queue_path": ROOT_DIR / "data" / "annotations" / "general_multidomain_labeling_queue.csv",
        "canonical_queue_path": ROOT_DIR / "data" / "annotations" / "general_multidomain_labeling_queue.csv",
        "manifest_path": None,
        "description": "General V3: 7 teknik alanı (Yazılım/YZ, IoT/Robotik, Enerji, Sulama, Sağlık, Vizyon, Bilim) kapsayan 20 sorgu x 11 aday = 220 çiftlik ana ML etiketleme havuzu.",
    },
}


@st.cache_resource(show_spinner=False)
def _load_corpus_assets_cached(
    queries_path_str: str,
    patents_path_str: str,
    chunks_path_str: str,
    q_mtime: int,
    p_mtime: int,
    c_mtime: int,
) -> dict:
    """Loads read-only queries, patents, and passage lookup by publication once per corpus version."""
    _ = (q_mtime, p_mtime, c_mtime)
    queries: dict[str, dict] = {}
    qp = Path(queries_path_str)
    if qp.exists():
        with open(qp, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                queries[row["query_id"]] = row

    patents: dict[str, dict] = {}
    pp = Path(patents_path_str)
    if pp.exists():
        for line in pp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                patents[p["publication_number"]] = p

    chunks_by_id: dict[str, dict] = {}
    chunks_by_pub: dict[str, list[dict]] = {}
    cp = Path(chunks_path_str)
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ch = json.loads(line)
                cid = ch.get("chunk_id")
                pub = str(ch.get("publication_number") or "").strip().upper()
                if cid:
                    chunks_by_id[cid] = ch
                if pub:
                    chunks_by_pub.setdefault(pub, []).append(ch)

    return {"queries": queries, "patents": patents, "chunks_by_id": chunks_by_id, "chunks_by_pub": chunks_by_pub}


def _mtime_ns(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else 0


def initialize_session_state() -> None:
    """Etiketleme oturumu için state değişkenlerini ilklendirir."""
    if "active_pool_id" not in st.session_state:
        st.session_state["active_pool_id"] = "POOL_A"
    if "current_index" not in st.session_state:
        st.session_state["current_index"] = 0
    if "reviewer_id" not in st.session_state:
        st.session_state["reviewer_id"] = "human_evaluator"
    if "notification_msg" not in st.session_state:
        st.session_state["notification_msg"] = None
    if "notification_type" not in st.session_state:
        st.session_state["notification_type"] = "info"
    if "last_filter_sig" not in st.session_state:
        st.session_state["last_filter_sig"] = ""
    if "show_bm25_debug" not in st.session_state:
        st.session_state["show_bm25_debug"] = False
    if "blind_order_seed" not in st.session_state:
        st.session_state["blind_order_seed"] = 20261201


def render_labeling_app() -> None:
    st.set_page_config(
        page_title="Patent İlgililik Etiketleme Aracı (PAT-0700-D01)",
        page_icon="🏷️",
        layout="wide",
    )

    initialize_session_state()

    with st.sidebar:
        st.subheader("⚙️ Havuz ve Ayarlar")

        ordered_pool_ids = ["POOL_A", "POOL_B"]
        if POOL_DEFINITIONS["POOL_C"]["queue_path"].exists():
            ordered_pool_ids.append("POOL_C")
        if POOL_DEFINITIONS["POOL_D"]["queue_path"].exists():
            ordered_pool_ids.append("POOL_D")

        pool_options = [POOL_DEFINITIONS[pid]["display_name"] for pid in ordered_pool_ids]
        active_id = st.session_state.get("active_pool_id", "POOL_A")
        current_pool_idx = ordered_pool_ids.index(active_id) if active_id in ordered_pool_ids else 0

        selected_pool_name = st.radio(
            "Çalışma Havuzu",
            options=pool_options,
            index=current_pool_idx,
            help="İncelemek istediğiniz veri havuzunu seçin. Çok alanlı ML eğitimi için POOL_D (220 çift / V3) önerilir.",
        )

        new_pool_id = next(
            (pid for pid in ordered_pool_ids if POOL_DEFINITIONS[pid]["display_name"] == selected_pool_name),
            "POOL_A",
        )

        if new_pool_id != st.session_state.get("active_pool_id"):
            st.session_state["active_pool_id"] = new_pool_id
            st.session_state["current_index"] = 0
            st.session_state["last_filter_sig"] = ""
            st.session_state["notification_msg"] = None
            st.rerun()

        reviewer_input = st.text_input(
            "Denetçi Adı / Kimliği *",
            value=st.session_state["reviewer_id"],
            help="Etiketi kaydeden araştırmacının rumuzu veya kimliği.",
        )
        st.session_state["reviewer_id"] = reviewer_input.strip() or "human_evaluator"

        filter_status = st.radio(
            "İnceleme Durumu Filtresi",
            options=["Tümü", "Yalnızca Bekleyenler", "Yalnızca İncelenenler"],
            index=0,
        )

        show_bm25_debug = st.checkbox(
            "🔎 Denetim Modu: BM25 Skoru / Örnekleme Tabakasını Göster (Salt Okunur)",
            value=st.session_state.get("show_bm25_debug", False),
            key="show_bm25_debug_chk",
            help="Bilimsel kör etiketleme için varsayılan kapalıdır. Denetim modu açıldığında etiket kaydetme ve silme salt-okunur kilitlenir.",
        )
        st.session_state["show_bm25_debug"] = show_bm25_debug

    custom_path = st.session_state.get("custom_queue_path")
    if custom_path:
        queue_path = Path(custom_path)
        canonical_queue_path = queue_path
        manifest_path = None
        queries_path = Path(st.session_state.get("custom_queries_path") or (ROOT_DIR / "data" / "annotations" / "queries.csv"))
        patents_path = Path(st.session_state.get("custom_patents_path") or (ROOT_DIR / "data" / "processed" / "patents.jsonl"))
        chunks_path = Path(st.session_state.get("custom_chunks_path") or (ROOT_DIR / "data" / "processed" / "chunks.jsonl"))
        display_title_pool = f"Özel Test Havuzu ({queue_path.name})"
    else:
        pool_cfg = POOL_DEFINITIONS[st.session_state["active_pool_id"]]
        queue_path = pool_cfg["queue_path"]
        canonical_queue_path = pool_cfg.get("canonical_queue_path", queue_path)
        manifest_path = pool_cfg.get("manifest_path")
        queries_path = pool_cfg["queries_path"]
        patents_path = pool_cfg["patents_path"]
        chunks_path = pool_cfg["chunks_path"]
        display_title_pool = pool_cfg["display_name"]

    store = LabelStore(queue_path=canonical_queue_path)
    assets = _load_corpus_assets_cached(
        str(queries_path),
        str(patents_path),
        str(chunks_path),
        _mtime_ns(queries_path),
        _mtime_ns(patents_path),
        _mtime_ns(chunks_path),
    )

    all_records = store.load_records()
    if manifest_path and Path(manifest_path).exists():
        manifest_store = LabelStore(queue_path=Path(manifest_path))
        manifest_pids = {r["pair_id"] for r in manifest_store.load_records()}
        all_records = [r for r in all_records if r.get("pair_id") in manifest_pids]

    has_pilot_col = any(str(r.get("pilot_batch") or "").strip() == "PILOT_SESSION_01" for r in all_records)
    has_domain_col = any(str(r.get("domain_id") or "").strip() for r in all_records)
    default_shuffle = (not custom_path and st.session_state.get("active_pool_id") == "POOL_D") or has_pilot_col or bool(
        st.session_state.get("custom_blind_shuffle", False)
    )

    with st.sidebar:
        blind_shuffle = st.checkbox(
            "🔀 Tarafsız Karıştırılmış Gösterim Sırası",
            value=default_shuffle,
            key=f"blind_shuffle_chk_{st.session_state.get('active_pool_id', 'POOL_A')}_{bool(custom_path)}_{has_pilot_col}",
            help="HIGH/MID/LOW/ZERO tabakalarının ardışık gelmesini önlemek için çiftleri deterministik karıştırır (oturumlar arası sıra korunur).",
        )
        pilot_only = False
        if has_pilot_col:
            pilot_only = st.checkbox(
                "🧪 Yalnızca İlk Pilot Oturumu (28 aday / 7 alan)",
                value=False,
                key="pilot_session_only_chk",
                help="Başlangıç kalibrasyon oturumu için 7 teknik alandan dengeli seçilmiş 28 adayı filtreler.",
            )

        selected_domain = "Tüm Alanlar"
        if has_domain_col:
            domains_list = sorted({str(r.get("domain_id")).strip() for r in all_records if r.get("domain_id")})
            selected_domain = st.selectbox("Alan Filtresi", options=["Tüm Alanlar"] + domains_list)

        queries_list = sorted(list({r["query_id"] for r in all_records}))
        selected_query = st.selectbox("Sorgu Filtresi", options=["Tüm Sorgular"] + queries_list)

        patents_list = sorted(list({r["publication_number"] for r in all_records}))
        selected_patent = st.selectbox("Patent Filtresi", options=["Tüm Patentler"] + patents_list)

        st.markdown("---")
        st.markdown("### 📊 Etiket Dağılımı (Seçili Havuz)")
        pool_reviewed = sum(1 for r in all_records if str(r.get("human_relevance_label", "")).strip() in {"0", "1", "2"})
        dist_0 = sum(1 for r in all_records if str(r.get("human_relevance_label", "")).strip() == "0")
        dist_1 = sum(1 for r in all_records if str(r.get("human_relevance_label", "")).strip() == "1")
        dist_2 = sum(1 for r in all_records if str(r.get("human_relevance_label", "")).strip() == "2")
        st.write(f"- **0 (İlgisiz):** {dist_0}")
        st.write(f"- **1 (Kısmen ilgili):** {dist_1}")
        st.write(f"- **2 (Doğrudan ilgili):** {dist_2}")
        st.caption(f"Seçili havuzda {pool_reviewed} / {len(all_records)} etiketlendi.")
        st.caption(f"📁 Kanonik Depo: `{queue_path.name}`")

    st.title("🏷️ İnsan Denetimli Patent İlgililik Etiketleme Arayüzü")
    st.caption(f"KSÜ Bilgisayar Mühendisliği — {display_title_pool}")

    st.info(
        "📌 **Bilimsel Kör Etiketleme İlkesi:** Bu oturum patentlenebilirlik/ihlal incelemesi DEĞİLDİR. "
        "Yalnızca verilen teknik sorgu ile patent arasındaki mühendislik ilgililik düzeyini "
        "(0: İlgisiz, 1: Kısmen ilgili, 2: Doğrudan ilgili) nesnel olarak ölçer. "
        "İnsan kararının yanlılıktan etkilenmemesi için BM25 skor ve sıralama bilgisi varsayılan olarak gizlidir."
    )

    total = len(all_records)
    reviewed = pool_reviewed
    pending = total - reviewed
    pct = (reviewed / total * 100.0) if total > 0 else 0.0

    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    col_stat1.metric("Toplam Çift", total)
    col_stat2.metric("İncelenen", reviewed)
    col_stat3.metric("Bekleyen", pending)
    col_stat4.metric("Tamamlanma", f"%{pct:.1f}")

    st.progress(pct / 100.0 if total > 0 else 0.0)

    if st.session_state.get("notification_msg"):
        ntype = st.session_state.get("notification_type", "info")
        if ntype == "success":
            st.success(st.session_state["notification_msg"])
        elif ntype == "error":
            st.error(st.session_state["notification_msg"])
        else:
            st.info(st.session_state["notification_msg"])

    filter_sig = (
        f"{st.session_state['active_pool_id']}_{filter_status}_{selected_domain}_"
        f"{selected_query}_{selected_patent}_{pilot_only}_{blind_shuffle}"
    )
    if st.session_state.get("last_filter_sig") != filter_sig:
        st.session_state["last_filter_sig"] = filter_sig
        st.session_state["current_index"] = 0

    ordered_records = build_blind_display_order(
        all_records,
        seed=int(st.session_state.get("blind_order_seed", 20261201)),
        enabled=blind_shuffle,
    )

    filtered_records: list[dict] = []
    for r in ordered_records:
        lbl = str(r.get("human_relevance_label", "")).strip()
        is_reviewed = lbl in {"0", "1", "2"}

        if filter_status == "Yalnızca Bekleyenler" and is_reviewed:
            continue
        if filter_status == "Yalnızca İncelenenler" and not is_reviewed:
            continue
        if pilot_only and str(r.get("pilot_batch") or "").strip() != "PILOT_SESSION_01":
            continue
        if selected_domain != "Tüm Alanlar" and str(r.get("domain_id") or "").strip() != selected_domain:
            continue
        if selected_query != "Tüm Sorgular" and r["query_id"] != selected_query:
            continue
        if selected_patent != "Tüm Patentler" and r["publication_number"] != selected_patent:
            continue

        filtered_records.append(r)

    if not filtered_records:
        st.warning("Seçilen filtre kriterlerine uygun kayıt bulunamadı.")
        return

    if st.session_state["current_index"] >= len(filtered_records):
        st.session_state["current_index"] = max(0, len(filtered_records) - 1)

    idx = st.session_state["current_index"]
    current_pair = filtered_records[idx]
    pair_id = current_pair["pair_id"]

    col_nav1, col_nav2, col_nav3 = st.columns([2.5, 1, 1.2])
    with col_nav1:
        pilot_badge = " | 🧪 `PILOT_SESSION_01`" if current_pair.get("pilot_batch") == "PILOT_SESSION_01" else ""
        st.markdown(f"### Kayıt {idx + 1} / {len(filtered_records)} (`{pair_id}`{pilot_badge})")
    with col_nav2:
        first_pending_idx = next(
            (i for i, rec in enumerate(filtered_records) if str(rec.get("human_relevance_label", "")).strip() not in {"0", "1", "2"}),
            None,
        )
        if first_pending_idx is not None and first_pending_idx != idx:
            if st.button("📍 İlk Bekleyen Kayda Git", use_container_width=True):
                st.session_state["current_index"] = first_pending_idx
                st.session_state["notification_msg"] = None
                st.rerun()
    with col_nav3:
        rev_status = current_pair.get("review_status", "PENDING_HUMAN_REVIEW")
        if rev_status == "REVIEWED":
            st.success(f"DURUM: İNCELENDİ (Etiket: {current_pair.get('human_relevance_label')})")
        else:
            st.warning("DURUM: BEKLİYOR")

    col_q, col_p = st.columns([1, 1.15], gap="large")

    with col_q:
        with st.container(border=True):
            q_dom_badge = current_pair.get("domain_id") or ""
            st.markdown(f"#### 🔍 Teknik Arama Sorgusu (`{current_pair['query_id']}` {q_dom_badge})")
            st.markdown(f"### **`{current_pair['query_text']}`**")

            q_obj = assets["queries"].get(current_pair["query_id"])
            if q_obj:
                if q_obj.get("technical_problem"):
                    st.markdown(f"**Mühendislik Problemi (EN):** {q_obj.get('technical_problem')}")
                if q_obj.get("technical_problem_tr"):
                    st.markdown(f"**Mühendislik Problemi (TR Yardım):** {q_obj.get('technical_problem_tr')}")
                if q_obj.get("target_mechanism"):
                    st.markdown(f"**Hedef Çözüm Mekanizması (EN):** {q_obj.get('target_mechanism')}")
                if q_obj.get("target_mechanism_tr"):
                    st.markdown(f"**Hedef Çözüm Mekanizması (TR Yardım):** {q_obj.get('target_mechanism_tr')}")
                if q_obj.get("technical_problem_tr") or q_obj.get("target_mechanism_tr"):
                    st.caption("ℹ️ Türkçe özet yalnızca değerlendirmeyi kolaylaştırır; nihai karar İngilizce kaynak patent metnine dayanmalıdır. Yapay zekâ ilgililik önerisi gösterilmez.")
                st.caption(
                    f"Teknik Odak: `{q_obj.get('domain_label', q_obj.get('technical_focus', q_obj.get('domain', 'Genel')))}` | "
                    f"Sorgu Kaynağı: `{q_obj.get('creation_source', q_obj.get('source_type', 'N/A'))}` "
                    f"(`{q_obj.get('review_status', 'N/A')}`)"
                )

            st.markdown("---")
            st.markdown(f"**Değerlendirme Grubu:** `{current_pair.get('evaluation_group_id')}`")
            fam_str = current_pair.get("family_id") or "UNKNOWN"
            fam_verif = current_pair.get("family_verification_status") or "UNKNOWN"
            st.markdown(f"**Patent Ailesi:** `{fam_str}` (`{fam_verif}`)")

            if show_bm25_debug:
                st.markdown("---")
                st.markdown("#### ⚠️ Gelişmiş BM25 Çıkarım Bilgisi (Yalnızca Denetim)")
                bm_score = float(current_pair.get("bm25_score", 0.0))
                bm_rank = current_pair.get("bm25_rank") or "Sıralama Dışı"
                is_cand = current_pair.get("bm25_candidate") == "True" or current_pair.get("bm25_candidate") is True
                col_b1, col_b2, col_b3 = st.columns(3)
                col_b1.metric("BM25 Skoru", f"{bm_score:.4f}")
                col_b2.metric("BM25 Sırası", bm_rank)
                col_b3.metric("Aday Durumu", "Aday (Skor > 0)" if is_cand else "Aday Değil (Skor = 0)")
                if current_pair.get("sampling_stratum"):
                    st.markdown(f"**Örnekleme Tabakası:** `{current_pair.get('sampling_stratum')}`")
            else:
                st.caption("🔒 Kör Değerlendirme Modu Aktif: BM25 skoru, sırası ve örnekleme tabakası gizlenmiştir.")

    with col_p:
        with st.container(border=True):
            pub_num = current_pair["publication_number"]
            p_title = current_pair["patent_title"]
            s_url = current_pair["source_url"]

            st.markdown(f"#### 📄 [{pub_num}]({s_url}) — {p_title}")

            p_obj = assets["patents"].get(pub_num)
            txt_status = str(current_pair.get("text_availability_status") or (p_obj.get("text_availability_status") if p_obj else "") or "")
            is_html_limited = (
                "HTML" in txt_status.upper()
                or "HTML Mirror" in str(current_pair.get("source_name") or (p_obj.get("source_name") if p_obj else ""))
            )
            if is_html_limited:
                st.warning(
                    "⚠️ **Kaynak Sınırlaması (`HTML_SNIPPET_VERIFIED_ONLY`):** Bu kayıt Google Patents HTML "
                    "aynasından alınmıştır; tam istem/açıklama hukuki kanıtı veya RAG kanıtı değildir (`rag_evidence_eligible=False`)."
                )
            elif txt_status:
                st.caption(f"✅ **Kaynak Doğrulama Durumu:** `{txt_status}` (HUPD JSON Yerel Kayıt)")

            if p_obj:
                app_num = p_obj.get("application_number", "N/A")
                invs = ", ".join(p_obj.get("inventors", [])) or "Belirtilmemiş"
                ass = p_obj.get("assignee") or "Belirtilmemiş"
                dom = p_obj.get("primary_domain") or p_obj.get("technical_domain") or "N/A"
                cpcs = ", ".join((p_obj.get("cpc_codes") or [])[:6]) or "Yok"
                st.caption(f"Başvuru No: `{app_num}` | Mucitler: {invs} | Hak Sahibi: {ass}")
                st.caption(f"Teknik Alan: `{dom}` | CPC: `{cpcs}`")

                st.markdown("**Resmi Patent Özeti (Abstract):**")
                st.write(p_obj.get("abstract", "Özet bulunamadı."))

                pub_chunks = sorted(
                    assets["chunks_by_pub"].get(pub_num.strip().upper(), []),
                    key=lambda c: (int(c.get("chunk_order") or 0), str(c.get("chunk_id") or "")),
                )
                show_full_text = st.checkbox(
                    "📖 Uzun pasaj ve istem metinlerini tam göster (>700 karakter sınırı olmadan)",
                    value=False,
                    key=f"full_text_chk_{pair_id}",
                )
                ev_chunk_id = current_pair.get("evidence_chunk_id")

                if show_bm25_debug:
                    if ev_chunk_id:
                        c_obj = assets["chunks_by_id"].get(ev_chunk_id)
                        if c_obj:
                            with st.expander(f"📑 Kanıt Pasajı (Denetim — {ev_chunk_id})", expanded=True):
                                st.write(c_obj.get("text", ""))
                                st.caption(f"Bölüm: `{c_obj.get('section')}` | Konum: `{c_obj.get('internal_chunk_locator')}`")
                    other_chunks = [c for c in pub_chunks if c.get("chunk_id") != ev_chunk_id]
                    if other_chunks:
                        with st.expander(f"📚 Diğer Belge Pasajları ({len(pub_chunks)} toplam pasajdan {len(other_chunks)} adet)", expanded=(not bool(ev_chunk_id))):
                            for oc in other_chunks[:8]:
                                txt_oc = oc.get("text", "")
                                shown_oc = txt_oc if show_full_text else txt_oc[:600]
                                st.markdown(f"**{oc.get('chunk_id')} (`{oc.get('section')}`):** {shown_oc}")
                else:
                    # Strictly blind & uniform passage selection from REAL document structure (NO evidence_chunk_id!)
                    rep_chunks = select_blind_passages(pub_chunks, max_passages=4)
                    rep_ids = {str(c.get("chunk_id") or "") for c in rep_chunks}
                    remaining_chunks = [c for c in pub_chunks if str(c.get("chunk_id") or "") not in rep_ids]

                    if rep_chunks:
                        with st.expander(f"📑 Belge Teknik Pasajları ({len(rep_chunks)} / {len(pub_chunks)} pasaj)", expanded=True):
                            for rc in rep_chunks:
                                raw_txt = str(rc.get("text", "") or "")
                                disp_txt = raw_txt if (show_full_text or len(raw_txt) <= 700) else f"{raw_txt[:700]}..."
                                st.markdown(f"**Bölüm (`{rc.get('section', 'text')}`):** {disp_txt}")
                                st.caption(f"Konum: `{rc.get('internal_chunk_locator') or rc.get('chunk_id')}`")

                    if remaining_chunks:
                        with st.expander(f"📚 Tüm Kalan Belge Pasajları ({len(remaining_chunks)} pasaj daha)", expanded=False):
                            for rc in remaining_chunks:
                                raw_txt = str(rc.get("text", "") or "")
                                disp_txt = raw_txt if (show_full_text or len(raw_txt) <= 1200) else f"{raw_txt[:1200]}..."
                                st.markdown(f"**Bölüm (`{rc.get('section', 'text')}`):** {disp_txt}")
                                st.caption(f"Konum: `{rc.get('internal_chunk_locator') or rc.get('chunk_id')}`")

                claims = p_obj.get("claims", [])
                if claims:
                    with st.expander(f"📜 Patent İstemleri ({len(claims)} adet)", expanded=False):
                        for c in claims[:5]:
                            c_num = c.get("claim_number")
                            c_text = c.get("claim_text")
                            c_ind = "Bağımsız" if c.get("is_independent") else "Bağımlı"
                            st.markdown(f"**İstem {c_num} ({c_ind}):** {c_text}")
                        if len(claims) > 5:
                            show_all_claims = st.checkbox(
                                f"📜 Kalan {len(claims) - 5} İstemi de Göster",
                                value=False,
                                key=f"all_claims_chk_{pair_id}",
                            )
                            if show_all_claims:
                                for c in claims[5:]:
                                    c_num = c.get("claim_number")
                                    c_text = c.get("claim_text")
                                    c_ind = "Bağımsız" if c.get("is_independent") else "Bağımlı"
                                    st.markdown(f"**İstem {c_num} ({c_ind}):** {c_text}")
            else:
                st.info("Tam metin önbelleğinde kayıt bulunamadı; yalnızca kuyruk metadata bilgileri gösteriliyor.")

    st.markdown("---")
    st.subheader("🎯 İlgililik Kararı ve Atomik Kayıt")

    with st.expander("📖 Bilimsel İlgililik Karar Kılavuzu (0 / 1 / 2)", expanded=False):
        st.markdown(
            """
            - **`0 — İlgisiz`**: Patentin teknik konusu, sorgunun hedeflediği mühendislik problemiyle veya çözüm mekanizmasıyla alakasızdır.
            - **`1 — Kısmen ilgili`**: Patent aynı genel teknoloji alanında yer alır, tamamlayıcı alt sistemdir veya benzer problem için farklı yöntem önerir.
            - **`2 — Doğrudan ilgili`**: Patent, sorgulanan spesifik teknik problemi ve temel çözüm mekanizmasını doğrudan adresler veya önceden açıklar.
            - **`⏭️ Emin Değilim / Sonraya Bırak`**: Hiçbir etiket kaydetmez; kaydı `PENDING_HUMAN_REVIEW` olarak bırakıp sonrakine geçer.
            """
        )

    existing_lbl = str(current_pair.get("human_relevance_label", "")).strip()
    existing_reviewed_at = str(current_pair.get("reviewed_at", "") or "").strip()
    existing_reviewer_id = str(current_pair.get("reviewer_id", "") or "").strip()
    lbl_index = {"0": 0, "1": 1, "2": 2}.get(existing_lbl, None)

    label_options = [
        "0 — İlgisiz (Teknik problem veya temel çözüm mekanizması belirgin şekilde farklı)",
        "1 — Kısmen ilgili (Genel teknoloji alanı benziyor, ancak temel çözüm mekanizması tam örtüşmüyor)",
        "2 — Doğrudan ilgili (Teknik problem ve temel çözüm mekanizması doğrudan sorguyla ilişkili)",
    ]

    radio_key = f"label_radio_{pair_id}"
    notes_key = f"notes_{pair_id}"

    selected_label_str = st.radio(
        "İlgililik Seviyesi Seçimi * (Varsayılan Seçim Yoktur)",
        options=label_options,
        index=lbl_index,
        key=radio_key,
        help="Lütfen karar kılavuzuna göre bilinçli seçim yapınız.",
    )

    existing_notes = current_pair.get("review_notes", "") or ""
    notes_input = st.text_area(
        "İnceleme Notu (Opsiyonel)",
        value=existing_notes,
        height=70,
        key=notes_key,
    )

    if show_bm25_debug:
        st.warning(
            "🛑 **DENETİM (DEBUG) MODU AKTİF — SALT OKUNUR:** Bilimsel kör etiketleme bütünlüğünü korumak "
            "için BM25 skoru/tabakası görünürken insan etiketi kaydetme ve silme işlemleri kilitlidir."
        )

    col_btn_prev, col_btn_save, col_btn_skip, col_btn_next, col_btn_clear = st.columns([1, 2.2, 1.5, 1, 1], gap="small")

    with col_btn_prev:
        if st.button("⬅️ Önceki Kayıt", use_container_width=True, disabled=(idx == 0)):
            st.session_state["current_index"] = max(0, idx - 1)
            st.session_state["notification_msg"] = None
            st.rerun()

    with col_btn_save:
        if st.button("💾 Etiketi Kaydet & İlerle", type="primary", use_container_width=True, disabled=show_bm25_debug):
            if show_bm25_debug:
                st.session_state["notification_msg"] = (
                    "🛑 Denetim modunda etiket kaydedilemez! Lütfen sol menüden BM25 denetim modunu kapatın."
                )
                st.session_state["notification_type"] = "error"
                st.rerun()
                return
            if not selected_label_str:
                st.session_state["notification_msg"] = (
                    "⚠️ Lütfen bir ilgililik seviyesi seçiniz (0, 1 veya 2)! Seçim yapılmadan kayıt yapılamaz."
                )
                st.session_state["notification_type"] = "error"
                st.rerun()

            chosen_val = selected_label_str.split(" — ")[0].strip()
            rev_name = st.session_state["reviewer_id"]

            try:
                success = store.update_label(
                    pair_id=pair_id,
                    label=chosen_val,
                    reviewer_id=rev_name,
                    notes=notes_input,
                    expected_previous_label=existing_lbl,
                    expected_reviewed_at=existing_reviewed_at,
                    expected_reviewer_id=existing_reviewer_id,
                    expected_previous_notes=existing_notes,
                )
            except ConcurrentUpdateError as exc:
                st.session_state["notification_msg"] = f"⚠️ Eşzamanlı güncelleme çakışması: {exc}"
                st.session_state["notification_type"] = "error"
                st.rerun()
                return

            if success:
                st.session_state["notification_msg"] = (
                    f"Kayıt atomik olarak kaydedildi: `{pair_id}` → Etiket: {chosen_val}"
                )
                st.session_state["notification_type"] = "success"
                if filter_status == "Yalnızca Bekleyenler":
                    if idx >= len(filtered_records) - 1:
                        st.session_state["current_index"] = max(0, len(filtered_records) - 2)
                else:
                    if idx < len(filtered_records) - 1:
                        st.session_state["current_index"] = idx + 1
                st.rerun()
            else:
                st.session_state["notification_msg"] = f"Hata: `{pair_id}` güncellenemedi."
                st.session_state["notification_type"] = "error"
                st.rerun()

    with col_btn_skip:
        if st.button("⏭️ Emin Değilim / Sonraya Bırak", use_container_width=True):
            # Never clear or mutate any existing label on disk when skipping!
            if idx < len(filtered_records) - 1:
                st.session_state["current_index"] = idx + 1
                status_note = "mevcut etiketi korunarak" if existing_lbl in {"0", "1", "2"} else "bekliyor olarak"
                st.session_state["notification_msg"] = f"`{pair_id}` atlandı ({status_note} bırakıldı)."
            else:
                st.session_state["current_index"] = 0
                status_note = "mevcut etiketi korunarak" if existing_lbl in {"0", "1", "2"} else "bekliyor olarak"
                st.session_state["notification_msg"] = f"Son kayıt `{pair_id}` atlandı ({status_note} bırakıldı; başa dönüldü)."
            st.session_state["notification_type"] = "info"
            st.rerun()

    with col_btn_next:
        if st.button("➡️ Sonraki Kayıt", use_container_width=True, disabled=(idx >= len(filtered_records) - 1)):
            st.session_state["current_index"] = min(len(filtered_records) - 1, idx + 1)
            st.session_state["notification_msg"] = None
            st.rerun()

    with col_btn_clear:
        if st.button("🗑️ Etiketi Sıfırla", use_container_width=True, disabled=show_bm25_debug):
            if show_bm25_debug:
                st.session_state["notification_msg"] = (
                    "🛑 Denetim modunda etiket silinemez! Lütfen sol menüden BM25 denetim modunu kapatın."
                )
                st.session_state["notification_type"] = "error"
                st.rerun()
                return
            try:
                store.clear_label(
                    pair_id=pair_id,
                    expected_previous_label=existing_lbl,
                    expected_reviewed_at=existing_reviewed_at,
                    expected_reviewer_id=existing_reviewer_id,
                    expected_previous_notes=existing_notes,
                )
            except ConcurrentUpdateError as exc:
                st.session_state["notification_msg"] = f"⚠️ Eşzamanlı güncelleme çakışması: {exc}"
                st.session_state["notification_type"] = "error"
                st.rerun()
                return
            if radio_key in st.session_state:
                del st.session_state[radio_key]
            if notes_key in st.session_state:
                del st.session_state[notes_key]
            st.session_state["notification_msg"] = f"`{pair_id}` etiket kaydı temizlendi (bekliyor durumuna alındı)."
            st.session_state["notification_type"] = "info"
            st.rerun()


if __name__ == "__main__":
    render_labeling_app()
