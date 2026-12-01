# Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi

**Proje Sahibi:** Mehmet Demir  
**Kurum:** Kahramanmaraş Sütçü İmam Üniversitesi (KSÜ), Mühendislik ve Mimarlık Fakültesi, Bilgisayar Mühendisliği Bölümü  
**Çalışma Türü:** Lisans Bitirme Projesi (Bireysel Çalışma)  
**Hedef Repository:** `mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` (`main` dalı — 2026-12-01 kullanıcı kararıyla repository `PUBLIC` olarak kalacak ve yalnızca kamuya açık yayına uygun güvenlik taramasından geçmiş kod/test/belgeler gönderilecektir)

---

## 1. Proje Amacı ve Hukuki Kapsam Sınırları
Bu bitirme projesinin temel amacı; buluş sahipleri, araştırmacılar ve Ar-Ge mühendisleri için **tamamen yerel öncelikli (local-first) ve sıfır maliyetli** bir patent ön araştırma, metinsel benzerlik sıralama ve kaynaklı taslak hazırlama karar destek sistemi geliştirmektir.

> [!IMPORTANT]
> **Hukuki Kapsam ve Sıfır Yanlış Yenilik Uyarısı:**
> Bu sistem resmi bir patent ofisi (TÜRKPATENT, USPTO, EPO), patent vekili veya hukuki karar mercii değildir. Taranan yerel veya harici kaynaklarda benzer patent bulunamaması durumunda asla *"bu buluş kesinlikle yenidir"* veya *"kesinlikle patentlenebilir"* iddiasında **bulunmaz**; her sorguda `CoverageReport` sözleşmesiyle taranan kapsamı, alan temsil düzeyini ve hukuki sınırları açıkça raporlar.

---

## 2. Mimari: Katman A / Katman B / Katman C, Katalog vs Korpus Farkı

| Katman / Bileşen | Kaynak ve Boyut | Rol ve Yetki Sınırı |
|---|---|---|
| **Katman A — Geniş Metadata Kataloğu** (`PatentCatalogSearcher`) | `data/catalog/patent_catalog.sqlite` (`26.857` kayıt: `26.248` HUPD metadata + `609` yerel korpus kaydı) | SQLite FTS5 (`BROAD_DISCOVERY`, `OR` / `AND` modları, CPC A–H teknik alan taraması). **Tam metin veya RAG kanıtı değildir**; eski statik DB etiketi (`575`) çalışma zamanında doğrulanmış etkin sayılardan ayrı raporlanır. |
| **Katman B — Doğrulanmış Yerel Tam Metin Korpusu** (`BM25SearchEngine`) | **Baseline V1** (`34` patent / `1.504` pasaj), **Multidomain V2** (`109` patent / `5.438` pasaj), **General V3 Combined** (`609` patent / `37.506` pasaj) | `BM25Okapi` (`rank-bm25`) ve Unicode/TR sözlük normalizasyonu ile pasaj düzeyinde kanıt araması (`TECHNICAL_EVIDENCE_SEARCH`). Kalite ayrımı: `560` doğrulanmış HUPD tam metin (`CLAIMS_AND_DESCRIPTION_VERIFIED`, `rag_evidence_eligible=True`) ve `49` Google Patents HTML aynası (`HTML_SNIPPET_VERIFIED_ONLY`, `rag_evidence_eligible=False`). |
| **Katman C — Harici Keşif** (`USPTOOpenDataPortalProvider`) | İzinli USPTO ODP istemcisi | Varsayılan **kapalıdır (`API_KEY_REQUIRED`)**; yalnızca kullanıcı açıkça onayladığında (`user_confirmed=True`) metadata keşfi yapar, skorları yerel BM25 ile karıştırılmaz. |

**Katalog vs Tam Metin Korpusu Farkı:** `patent_catalog.sqlite` 26.857 patentin yalnızca başlık, özet, CPC ve başvuru/yayın metadata özetini tarar; tam istem (`claims`) ve detaylı açıklama (`description`) pasajları yalnızca `BM25SearchEngine` üzerindeki doğrulanmış tam metin korpusunda (General V3'te `560` tam metin + `49` HTML ön-parça) bulunur.

---

## 3. Özgün ML Yeniden Sıralama (Reranker) ve Etiketleme Durumu
*   **Mevcut Durum:** **`ML_NOT_TRAINED` (`0` gerçek insan etiketi; sentetik insan etiketi kesinlikle yasaktır).**
*   **Dondurulmuş ML Veri Havuzu (`POOL_D`):** `GENERAL_V3` üzerinden gerçek BM25 ile örneklenmiş **`220` aday çift** (`7` teknik alan × `20` sorgu `GMQ-01..20` × `11` aday; **`28` dengeli pilot çift** `PILOT_SESSION_01`).
*   **Ön Kayıtlı Bilimsel Deney Planı:** [artifacts/PAT-0700-D01-R01_experiment_plan.json](file:///docs/NEXT_SESSION_HANDOFF.md) içinde `13` geliştirme sorgusu (`143` çift) ile `7` kilitli final test sorgusu (`77` çift, pilot çakışması `0`) etiketleme başlamadan kilitlenmiştir.
*   **Sızıntı ve Güvenlik Korumaları (`src/ml/`):**
    *   `readiness.py`: Pilot/eğitim hazırlığını **yalnızca geliştirme (`dev`) etiketlerinden** hesaplar; donmuş deney planı SHA-256, `220` çift manifest üyeliği veya kilitli test sorguları eksik/değiştirilmiş ise fail-closed reddeder.
    *   `family_audit.py`: `VERIFIED` ve `UNKNOWN` kayıtlar arasındaki kimlik/özet/başlık örtüşmelerini aynı `evaluation_group_id` altında birleştirir (`SUSPECTED_CLUSTER_UNVERIFIED`).
    *   `label_store.py`: Süreçler arası `.lock` (canlı PID denetimli), bozuk CSV / eksik sütun / yinelenen başlık / PENDING çelişki reddi (`CorruptQueueError`), mikrosaniye monotonik `reviewed_at` ile eşzamanlı yazım koruması (`ConcurrentUpdateError`) ve yerel yedekleme sunar.
    *   `tools/labeling_app.py`: Deterministik kör karıştırma sırası, `evidence_chunk_id` kullanmadan standart bölüm tabanlı pasaj seçimi, salt-okunur denetim modu ve Türkçe problem/mekanizma yardımcıları içerir.

---

## 4. Kurulum, Çalıştırma ve Etiketleme Komutları

### 4.1 Sanal Ortam ve Bağımlılık Doğrulaması
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### 4.2 Ana Uygulamalar ve Testler
*   **Ana Patent Ön Araştırma Uygulaması (`app.py`):**
    ```powershell
    .\.venv\Scripts\python.exe -m streamlit run app.py
    ```
*   **İnsan Denetimli Kör Etiketleme Aracı (`tools/labeling_app.py`):**
    ```powershell
    .\.venv\Scripts\python.exe -m streamlit run tools/labeling_app.py
    ```
    *Kullanıcı rehberi:* [docs/turkish_labeling_guide.md](file:///docs/turkish_labeling_guide.md) (Tek Streamlit yazıcı oturumu kullanın; `28` pilot çifti tamamlamadan `7` kilitli final test sorgusuna geçmeyin).
*   **Otomatik Doğrulama ve Gizli Veri Taraması:**
    ```powershell
    .\.venv\Scripts\python.exe -m pytest --collect-only
    .\.venv\Scripts\python.exe -m pytest -v
    .\.venv\Scripts\python.exe scripts/scan_secrets.py
    ```

---

## 5. GitHub Dışında Tutulan Yerel Veri Bağımlılıkları
Güvenlik, telif/lisans ve depo boyutu sınırları nedeniyle şu varlıklar `.gitignore` altında GitHub dışında tutulmaktadır:
*   `.env` (gerçek API anahtarları / tokenlar) ve `.venv/`
*   Ham patent dosyaları ve HTML/HUPD JSON aynaları (`data/raw/`, `data/staging/.../hupd_raw/`, `raw/`)
*   İşlenmiş korpus JSONL dosyaları (`data/processed/*.jsonl`, `data/staging/**/*.jsonl`)
*   Yerel SQLite veritabanı ikilileri (`data/catalog/patent_catalog.sqlite`, `*.db`)
*   Aktif/emekli insan anotasyon kuyrukları ve yedekleri (`labeling_queue.csv`, `general_multidomain_labeling_queue.csv`, `balanced_candidate_pool_200.csv`, `multidomain_labeling_queue.csv`, `multidomain_retired_queue.csv`, `data/annotations/backups/`, `Patent_Bitirm_Data_Backup/`)
*   Denetim ZIP paketleri (`artifacts/*.zip`) ve model ağırlıkları

**Bilimsel Yeniden Üretilebilirlik İçin Depoda Korunanlar:** Etiketsiz donmuş manifest (`artifacts/PAT-0700-D01_general_pool_manifest.csv`), kilitli deney planı (`artifacts/PAT-0700-D01-R01_experiment_plan.json`), sorgu tanımları (`data/annotations/queries.csv`, `data/annotations/general_multidomain_queries.csv`) ve teknik durum/denetim raporları.

Yerel veri geri yükleme detayları için [docs/DATA_RESTORE.md](file:///docs/DATA_RESTORE.md), güncel proje durumu için [docs/PROJECT_STATUS_LEDGER.md](file:///docs/PROJECT_STATUS_LEDGER.md) ve sıradaki oturum talimatları için [docs/NEXT_SESSION_HANDOFF.md](file:///docs/NEXT_SESSION_HANDOFF.md) dosyalarına bakınız.

---

## 6. Mevcut Bilimsel Sınırlamalar
1.  **ML Eğitilmemiş (`ML_NOT_TRAINED`):** Gerçek `0/1/2` insan etiketleri henüz toplanmadığı için BM25 vs öğrenilmiş reranker kıyası henüz yapılmamıştır.
2.  **Dar Havuz & Göreli Recall@K:** `220` çiftlik havuzdaki `Recall@K` yalnızca bu örneklenmiş aday kümesi içindeki göreli sıralamayı ölçer; tüm patent evreni için mutlak tarama başarısı değildir.
3.  **HTML Aynası Sınırlaması:** `49` HTML kaydı (`34` V1 + `15` V2) `HTML_SNIPPET_VERIFIED_ONLY` düzeyindedir ve RAG kanıtına uygun değildir (`rag_evidence_eligible=False`).
4.  **Protocol C Çapraz Belge Kısıtı:** Kilitli `13 dev / 7 test` sorgu ayrımında katı 2B aile-sorgu izolasyonu uygulandığında çapraz belge paylaşımı nedeniyle `44` çift dışlanır (`121 dev / 55 kilitli test`).
5.  **Harici Sağlayıcı Kapalı:** USPTO ODP (`API_KEY_REQUIRED`) anahtarsız çalıştırılmadığından harici canlı keşif henüz devre dışıdır.
