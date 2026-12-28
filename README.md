# Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi

- **Proje Sahibi:** Mehmet Demir
- **Kurum:** Kahramanmaraş Sütçü İmam Üniversitesi (KSÜ), Mühendislik ve Mimarlık Fakültesi, Bilgisayar Mühendisliği Bölümü
- **Danışman:** Doç. Dr. Pelin Canbay
- **Çalışma Türü:** Lisans Bitirme Projesi (Bireysel Çalışma)
- **Repository:** `mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` (`PUBLIC`, `main` dalı — yalnızca kamuya açık paylaşıma uygun, güvenlik ve gizlilik taramasından geçmiş kaynak kod, test ve belgeler yayımlanır)
- **Güncel Aşama:** `PAT-0800-D01-R14` (`CLEAN_EXPORT_SECURITY_GATE_CLOSED_DETERMINISTICALLY` + `HUMAN_EXPERT_REVIEW_PENDING`)

---

## 1. Proje Amacı ve Hukuki Kapsam Sınırları

Bu bitirme projesi; buluş sahipleri, araştırmacılar ve Ar-Ge mühendisleri için **tamamen yerel öncelikli (local-first) ve sıfır maliyetli** bir patent ön araştırma, metinsel benzerlik sıralama ve kaynaklandırılmış patent ön taslağı hazırlama karar destek sistemidir.

> [!IMPORTANT]
> **Hukuki Kapsam ve Sıfır Yanlış Yenilik Uyarısı:**
> Bu sistem resmi bir patent ofisi (TÜRKPATENT, USPTO, EPO), patent vekili veya hukuki karar mercii değildir. Taranan yerel veya harici kaynaklarda benzer patent bulunamaması durumunda asla *"bu buluş kesinlikle yenidir"* veya *"kesinlikle patentlenebilir"* iddiasında **bulunmaz**; her sorguda `CoverageReport` sözleşmesiyle taranan kapsamı, alan temsil düzeyini ve hukuki sınırları açıkça raporlar. Mekanik atıf, birebir alıntı, kısıt ve ilişki doğrulamaları **anlamsal doğrulama veya insan uzman değerlendirmesi yerine geçmez**.

---

## 2. Mimari: Katman A / Katman B / Katman C

| Katman / Bileşen | Kaynak ve Boyut | Rol ve Yetki Sınırı |
|---|---|---|
| **Katman A — Geniş Metadata Kataloğu** (`PatentCatalogSearcher`) | `data/catalog/patent_catalog.sqlite` (`26.857` kayıt: `26.248` HUPD metadata + `609` yerel korpus kaydı) | SQLite FTS5 (`BROAD_DISCOVERY`, `OR` / `AND` modları, CPC A–H teknik alan taraması). **Tam metin veya RAG kanıtı değildir**; eski statik DB etiketi (`575`) çalışma zamanında doğrulanmış etkin sayılardan ayrı raporlanır. |
| **Katman B — Doğrulanmış Yerel Tam Metin Korpusu** (`BM25SearchEngine`) | **Baseline V1** (`34` patent / `1.504` pasaj), **Multidomain V2** (`109` patent / `5.438` pasaj), **General V3 Combined** (`609` patent / `37.506` pasaj) | `BM25Okapi` (`rank-bm25`) ve Unicode/TR sözlük normalizasyonu ile pasaj düzeyinde kanıt araması (`TECHNICAL_EVIDENCE_SEARCH`). Kalite ayrımı: `560` doğrulanmış HUPD tam metin (`CLAIMS_AND_DESCRIPTION_VERIFIED`, `rag_evidence_eligible=True`) ve `49` HTML aynası (`HTML_SNIPPET_VERIFIED_ONLY`, `rag_evidence_eligible=False`). |
| **Katman C — İzinli Harici Keşif** (`USPTOOpenDataPortalProvider`) | İzinli USPTO ODP istemcisi (`src/data/providers/uspto_odp.py`) | Varsayılan **kapalıdır (`API_KEY_REQUIRED`)**; yalnızca sorguya özgü açık kullanıcı onayıyla metadata keşfi yapar ve skorları yerel BM25 ile karıştırılmaz. |

**Katalog vs Tam Metin Korpusu Farkı:** `patent_catalog.sqlite` `26.857` patentin yalnızca başlık, özet, CPC ve başvuru/yayın metadata özetini tarar; tam istem (`claims`) ve detaylı açıklama (`description`) pasajları yalnızca `BM25SearchEngine` üzerindeki doğrulanmış tam metin korpusunda (`GENERAL_V3` içinde `560` tam metin + `49` HTML ön-parça) bulunur.

---

## 3. Makine Öğrenimi (ML) ve Etiketleme Durumu

Üretim ML ile deneysel AI ön-etiketleme çalışmaları kesin biçimde ayrı tutulur:

- **Üretim ML Durumu:** **`ML_NOT_TRAINED / NOT_READY`** (`0` gerçek insan etiketi; sentetik insan etiketi üretilmez; `models/` dizini yoktur; varsayılan sıralama motoru **`BM25`**'tir).
- **Dondurulmuş ML Veri Havuzu (`POOL_D`):** `GENERAL_V3` üzerinden gerçek BM25 ile örneklenmiş **`220` aday çift** (`7` teknik alan × `20` sorgu `GMQ-01..20` × `11` aday; `28` dengeli pilot çift `PILOT_SESSION_01`).
- **Ön Kayıtlı Bilimsel Deney Planı:** [artifacts/PAT-0700-D01-R01_experiment_plan.json](artifacts/PAT-0700-D01-R01_experiment_plan.json) içinde `13` geliştirme sorgusu (`143` çift) ile `7` kilitli final test sorgusu (`77` çift, pilot çakışması `0`) etiketleme başlamadan dondurulmuştur. **`77` kilitli final test çiftine erişilmemiştir.**
- **Deneysel AI Reranker (`PAT-0710-AI-D01` / `R01` — `AI_EXPERIMENTAL_ONLY`):**
  - Geliştirme kümesindeki `143` çift yalnızca `AI_MODEL` kaynaklı deneysel ön-etiket olarak ayrı staging alanında tutulur (`0=110`, `1=25`, `2=8`); insan etiketi olarak sunulmaz.
  - Yürütülebilir pickle/joblib yerine güvenli `SAFE_LINEAR_JSON_V1` modeli ile `Protocol A` (`nDCG@5`): **`BM25 = 0.8856`** vs **`Logistic Regression = 0.9557`**; serbest sorgu `V5 = 0.9283`. Bu sonuçlar üretim hazırlığını veya insan uzman doğrulamasını kanıtlamaz.
- **Sızıntı ve Güvenlik Korumaları (`src/ml/`):**
  - `readiness.py`: Hazırlık kontrolünü yalnızca geliştirme etiketlerinden yapar ve manifest/plan hash sapmalarını fail-closed reddeder.
  - `family_audit.py`: Kimlik/özet/başlık örtüşmelerini aynı `evaluation_group_id` altında birleştirir (`SUSPECTED_CLUSTER_UNVERIFIED`).
  - `splitting.py`, `features.py`, `prf_cpc.py`: Protocol A/B/C ayrımları, deterministik özellik çıkarımı ve fail-closed auto-PRF eşleşmesi sağlar.
  - `label_store.py` & `tools/labeling_app.py`: Süreçler arası `.lock`, bozuk CSV/eşzamanlı yazım koruması ve kör etiketleme arayüzü içerir.

---

## 4. Yerel Modüler RAG Patent Taslağı ve Güvenli Dışa Aktarım (`PAT-0800-D01` – `R14`)

Projenin ikinci ana bileşeni olan kaynaklandırılmış patent ön taslağı sistemi `src/drafting/` ve opsiyonel `src/ui/rag_draft_view.py` modülleriyle geliştirilmiştir. Yerel LLM sağlayıcısı yalnızca loopback adresine izin veren `Ollama` adaptörüdür (`qwen2.5:7b-instruct` ve `qwen2.5:3b-instruct`; ücretli veya harici LLM API'si kullanılmaz).

- **Modüler Aşama A–F Mimarisi:** `fact_registry.py` (`UF-xx` bileşenler, `UR-xx` teknik ilişkiler, `UC-xx` yapısal kısıtlar), `evidence_relevance.py` (alan-bağımsız ilgililik filtresi, `49` HTML dışlama), `citation_hydrator.py` (enum `evidence_id` ve birebir alıntı span-ID hidrasyonu), `modular_pipeline.py` (izole Stage B/C/D1/D2 üretimi ve yankısız hedefli onarım), `constraint_verifier.py`, `relation_verifier.py`, `contamination_detector.py`, `draft_polisher.py` ve `verifier.py`.
- **Ortak Temiz İndirme Güvenlik Kapısı (`R14`):** `evaluate_clean_export_gate(..., fact_registry=...)`, `verify_patent_draft()` ve `audit_clean_export_leak()` artık hem Bölüm 3 bileşen rol yönü hatalarını (`COMPONENT_ROLE_DIRECTION_CONFUSION`) hem de ters/çözülemeyen TR/EN edilgen istem ilişkilerini (`TECHNICAL_RELATION_REVERSED`, `TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM`) birlikte denetler. Hatalı bir taslakta temiz JSON ve Markdown indirmeleri kapanır; yalnızca açıkça işaretli uyarılı araştırma çıktıları sunulur.
- **Doğrulanan Güncel Sonuçlar:**
  - **R09 tarihsel görülmüş regresyon (`R07F_14`, `B_BM25_RAG_7B`):** **`12/14`** taslak (`EN=7/7`, `TR=5/7`), **`5/6`** canlı Chrome `app.py` akışı, **`28/28` (%100)** mekanik atıf ve **`14/14` (%100)** birebir alıntı.
  - **R14 temiz indirme güvenlik kapanışı (deterministik, `0` gerçek 7B çağrısı):** Gerçek kayıtlı R13 temiz indirme dosyası üzerinde hem İstem 2 ters veri akışı hem Bölüm 3 `barometrik sensör` rol hatası yakalandı; Streamlit `AppTest` iki temiz indirmeyi kapatıp iki uyarılı indirmeyi açtı; düzeltilmiş örnekte temiz indirmeler geri geldi. Aynı 14 kayıtlı R09 taslağı sıkılaştırılmış kontrolden geçirildiğinde **`11/14`** geçti (`R07F-S02-TR`, daha önce kaçan Bölüm 3 ters rol hatasıyla engellendi; tarihsel R09 `12/14` kaydı korunmuştur).
  - **İzole regresyon paketi:** **`629/629 PASS`** (`4/4` grup, `0` fail, `0` error).
- **Ayrıntılı RAG belgeleri:** [docs/RAG_ARCHITECTURE_AND_USAGE.md](docs/RAG_ARCHITECTURE_AND_USAGE.md)

---

## 5. Kurulum, Çalıştırma ve Doğrulama Komutları

### 5.1 Sanal Ortam ve Bağımlılık Doğrulaması

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### 5.2 Ana Uygulamalar

- **Ana Patent Ön Araştırma ve Opsiyonel RAG Taslak Uygulaması (`app.py`):**

  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  ```

- **İnsan Denetimli Kör Etiketleme Aracı (`tools/labeling_app.py`):**

  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run tools/labeling_app.py
  ```

  *Kullanıcı rehberi:* [docs/turkish_labeling_guide.md](docs/turkish_labeling_guide.md) (Tek Streamlit yazıcı oturumu kullanın; `28` pilot çifti tamamlamadan `7` kilitli final test sorgusuna geçmeyin).

### 5.3 Testler ve Güvenlik Taraması

```powershell
.\.venv\Scripts\python.exe scripts/run_isolated_regression.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/scan_secrets.py
```

---

## 6. GitHub Dışında Tutulan Yerel Veri Bağımlılıkları

Güvenlik, gizlilik, lisans ve depo boyutu sınırları nedeniyle şu varlıklar `.gitignore` veya yayın kapısıyla GitHub dışında tutulmaktadır:

- `.env` (gerçek API anahtarları / tokenlar) ve `.venv/`
- Ham patent dosyaları ve HTML/HUPD JSON aynaları (`data/raw/`, `data/staging/.../hupd_raw/`, `raw/`)
- İşlenmiş korpus JSONL dosyaları ve geçici deney/denetim klasörleri (`data/processed/`, `data/staging/`, `outputs/`)
- Yerel SQLite veritabanı ikilileri (`data/catalog/patent_catalog.sqlite`, `*.db`)
- Aktif/emekli insan anotasyon kuyrukları ve yedekleri (`labeling_queue.csv`, `general_multidomain_labeling_queue.csv`, `balanced_candidate_pool_200.csv`, `data/annotations/backups/`, `Patent_Bitirm_Data_Backup/`)
- Denetim ZIP paketleri (`*.zip`) ve model ağırlıkları (`models/`, `*.gguf`, `*.safetensors`, `*.pt`, `*.pth`, `*.onnx`)
- Özel/ara teslim raporları (`docs/daily/` altındaki yayınlanmamış görev raporları) ve tek seferlik yerel betikler

**Bilimsel Yeniden Üretilebilirlik İçin Depoda Korunanlar:** Etiketsiz donmuş manifest (`artifacts/PAT-0700-D01_general_pool_manifest.csv`), kilitli deney planı ([artifacts/PAT-0700-D01-R01_experiment_plan.json](artifacts/PAT-0700-D01-R01_experiment_plan.json)), sorgu tanımları (`data/annotations/queries.csv`, `data/annotations/general_multidomain_queries.csv`), kaynak kod, testler ve temel teknik dokümantasyon:

- Yerel veri geri yükleme: [docs/DATA_RESTORE.md](docs/DATA_RESTORE.md)
- Güncel durum defteri: [docs/PROJECT_STATUS_LEDGER.md](docs/PROJECT_STATUS_LEDGER.md)
- Sonraki oturum devir notu: [docs/NEXT_SESSION_HANDOFF.md](docs/NEXT_SESSION_HANDOFF.md)
- RAG mimarisi ve kullanımı: [docs/RAG_ARCHITECTURE_AND_USAGE.md](docs/RAG_ARCHITECTURE_AND_USAGE.md)

---

## 7. Mevcut Bilimsel Sınırlamalar

1. **Gerçek İnsan Etiketi Yok (`0` / `ML_NOT_TRAINED`):** Üretim ML modeli eğitilmemiştir; deneysel AI ön-etiket sonuçları insan uzman değerlendirmesinin yerine geçmez.
2. **İnsan Uzman Taslak İncelemesi Bekliyor (`HUMAN_EXPERT_REVIEW_PENDING`):** Mekanik atıf, alıntı, kısıt ve ilişki doğrulamaları hukuki veya anlamsal doğrulama kanıtı değildir.
3. **Final Kapsamı:** R14 güvenlik kapanışı kayıtlı çıktılar ve deterministik uygulama testleriyle doğrulanmıştır; yeni bir tam 7B model matrisi çalıştırılmamıştır.
4. **Dar Havuz & HTML Sınırı:** `220` çiftlik havuzdaki `Recall@K` göreli sıralama ölçüsüdür; `49` HTML kaydı (`HTML_SNIPPET_VERIFIED_ONLY`) RAG kanıtına uygun değildir.
5. **Protocol C Çapraz Belge Kısıtı:** Kilitli `13 dev / 7 test` sorgu ayrımında katı 2B aile-sorgu izolasyonu uygulandığında çapraz belge paylaşımı nedeniyle `44` çift dışlanır (`121 dev / 55 kilitli test`).
6. **Harici Sağlayıcı Kapalı:** USPTO ODP (`API_KEY_REQUIRED`) anahtarsız çalıştırılmadığından harici canlı keşif henüz devre dışıdır.
