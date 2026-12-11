# PAT-ACADEMIC-VIZE-001 — Akademik Vize Raporu İçin Kapsamlı Proje Bilgi, Araştırma, Bulgular ve Teknik Kanıt Kaynağı

- **Proje Adı:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi
- **Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği Bölümü)
- **Danışman:** Doç. Dr. Pelin Canbay
- **Hazırlayan (Teknik Bilgi Sağlayıcı):** Google Antigravity (`Gemini 4 Hydrogen`, tekil bağımsız ajan)
- **Koordinatör ve Akademik Rapor Yazarı:** ChatGPT
- **Belge Türü:** Salt-okunur, kanıtlı akademik vize raporu kaynak bilgi paketi (`PAT-ACADEMIC-VIZE-001`)
- **Ölçüm / Anlık Görüntü Tarihi:** 2026-12-10
- **Repository:** `https://github.com/mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` (`PUBLIC`)

---

## 1. Projenin Temel Kimliği, Amacı ve Kapsam Evrimi

### 1.1 Temel Problem, Zorluklar ve Yapay Zekânın Rolü
1. **Proje Konusunun Ortaya Çıkışı ve Temel Problem:** Buluş sahipleri, akademisyenler ve Ar-Ge mühendisleri yeni bir teknik fikir geliştirdiklerinde mevcut tekniğin (prior art) araştırılması ve resmi başvuru öncesi teknik ön taslak hazırlanması yüksek uzmanlık, zaman ve maliyet gerektirir.
2. **Patent Ön Araştırmasının Zorlukları ve Geleneksel Yöntemlerin Sınırlamaları:**
   - Patent belgeleri hukuki ve teknik jargonu bir arada barındırır; uzun tarifnameler (50+ sayfa) ile kısa özetler arasında ciddi uzunluk ve üslup farkı vardır.
   - Geleneksel anahtar kelime aramaları eşanlamlı teknik mekanizmaları kaçırabilir veya yüksek terim sıklığı yüzünden uzun ama ilgisiz belgeleri üst sıraya çıkarabilir; ayrıca büyük ölçekli ticari veri tabanları maliyetli ve kapalıdır.
   - Türkçe düşünen buluş sahiplerinin küresel İngilizce patent korpuslarını doğrudan taraması dil engeli yaratır.
3. **Yapay Zekâ ve Özgün ML Modelinin Gerekçesi:**
   - Salt klasik leksikal arama (`BM25Okapi`) güçlü bir birinci aşama aday belirleyicidir; ancak başlık/özet/pasaj örtüşmesi, CPC sınıflandırma yakınlığı ve belge uzunluğu gibi çok boyutlu sinyalleri ağırlıklandıramaz.
   - Bu projede özgün ML katkısı, **arama/sıralama katmanında hazır LLM kullanmak yerine**, BM25'in getirdiği adayları alan-bağımsız teknik öznitelikler ve denetimli öğrenme (`scikit-learn` Logistic Regression / GBDT) ile yeniden sıralayan yorumlanabilir bir **ML Reranker** geliştirmektir.
   - Hazır LLM yalnızca ikinci aşamada, doğrulanmış yerel tam metin pasajlarına dayalı **RAG destekli taslak sentezi** için planlanmıştır (arama ve ML sıralamasında LLM kesinlikle yasaktır).
4. **Temel Araştırma Sorusu:** *"Tamamen yerel öncelikli (local-first) ve sıfır bulut maliyetli ($0.00) bir mimaride; bölüm-duyarlı BM25 bilgi erişimi üzerine kurulan, patent ailesi ve sorgu sızıntısından arındırılmış alan-bağımsız bir ML yeniden sıralayıcı ve kanıt-kısıtlı RAG taslak katmanı, çok alanlı patent ön araştırmasında güvenilir, tekrar üretilebilir ve şeffaf bir karar destek sistemi sağlayabilir mi?"*
5. **Nihai Kullanıcılar, Girdiler ve Çıktılar:**
   - **Kullanıcılar:** Buluş sahipleri, Ar-Ge mühendisleri, üniversite araştırmacıları ve teknoloji transfer ofisi (TTO) ön değerlendirme uzmanları.
   - **Girdiler:** Buluş başlığı, çözülmek istenen teknik problem, önerilen çözüm, temel bileşenler, çalışma adımları ve arama sorgusu (hedef sistemde Türkçe ve İngilizce).
   - **Çıktılar:** İlk 20 aday üzerinden sıralanmış kanıtlı patent sonuçları, kaynak pasaj/bölüm/konum bağlantıları, şeffaf `CoverageReport` (taranan kapsam, temsil düzeyi ve hukuki sınır uyarısı) ve final aşamasında 4 bölümlü kaynaklı patent ön taslağı.
6. **Hazır LLM Kullanan Basit Sistemden Farkı:**
   - Salt LLM tabanlı sistemler patent numarası, istem ve teknik açıklama uydurabilir (halüsinasyon), arama/sıralama mantığı şeffaf değildir ve tescil/yenilik hakkında yanıltıcı kesin hükümler verebilir.
   - Bu sistemde arama ve sıralama deterministik/denetlenebilir BM25 + yerel ML altyapısına dayanır; her sonuç SHA-256 doğrulamalı ham pasajlara bağlanır; `CoverageReport` sıfır eşleşmede bile kesinlikle *"buluş yenidir"* iddiasında bulunulmasını yasaklar (`src/retrieval/coverage.py`).
7. **Kapsam Evrimi (Alan Odaklı Başlangıçtan Genel Amaçlı Mimariye Geçiş):**
   - **Başlangıç (`PAT-0104`, `PAT-0208`):** Akademik deney kalitesini ve insan doğrulamasını kontrol altında tutmak için tek pilot alan (**Akıllı Sulama ve Toprak Nem Sensörleri**, `34` patent, `1.504` pasaj) seçildi.
   - **Genişleme (`PAT-0410-V2`, `PAT-0600-D01`, `PAT-0610-D01`):** Tek alana bağımlılığın modelde alan yanlılığı (`TARGET_DOMAIN_CPCS` sulama kilidi) yaratması ve gerçek buluşların CPC A–H tüm sınıflara dağılması nedeniyle 3 katmanlı (**Katman A: 26.857 kayıtlı Metadata Kataloğu, Katman B: 609 tam metin/HTML yerel korpus, Katman C: izinli harici keşif**) alan-bağımsız (`domain-agnostic`) ve çok etiketli mimariye geçildi (`docs/DOMAIN_AGNOSTIC_ARCHITECTURE.md`).
   - **Mevcut Sistem vs Nihai Hedef Sistem Ayrımı:** Bugün Katman A (SQLite FTS5), Katman B (BM25Okapi), `CoverageReport`, 8 boyutlu `GeneralFeatureExtractor`, 3 sızıntısız CV protokolü, `LabelStore`, kör etiketleme arayüzü ve `143` geliştirme çiftlik AI kanıta dayalı ön-etiketleme paketi (`PAT-0700-D04`) çalışır/hazır durumdadır; buna karşın **insan etiketleme (`0` etiket), ML eğitimi (`ML_NOT_TRAINED`), RAG taslak üretimi, tam çift dilli TR/EN arayüz+taslak ve canlı USPTO ODP anahtarlı keşif** henüz tamamlanmamıştır (Final dönemi hedefleri).

---

## 2. Kronolojik Proje Gelişimi ve Ana Aşama (00–09) Durumu

> **Tarih Notu:** `git log` üzerinde yalnızca 2 commit (`fe5403d` [2026-11-20] ve `ce084ca` [2026-12-01]) bulunmaktadır; ara görevlerin gerçek çalışma tarihleri yerel teknik raporlardaki (`docs/`, `docs/daily/`, `data_manifest.json`, `artifacts/`) tarih damgalarından doğrulanmıştır.

| Tarih | Görev Kodu | Amaç | Uygulanan Yöntem & Geliştirme | Karşılaşılan Problem & Çözüm | Ölçülebilir Sonuç & Kanıt | Durum |
|---|---|---|---|---|---|---|
| 2026-11-05 öncesi | `PAT-0001..0006` | İskelet UI, oturum state ve ilk kaynak probu | Streamlit `st.form` buluş girişi, `AppTest` birim testleri, `patent_source_probe.py` | 4 pilot patentin başvuru no hatası düzeltildi; rerun state kaybı çözüldü | `17/17` test PASS; 8 pilot patent doğrulandı (`docs/architecture.md`, `docs/patent_sample_audit.md`) | TAMAMLANDI |
| 2026-11-05 | `PAT-0104..0208` | Baseline V1 korpus & `data_manifest.json` | 34 sulama patenti ayrıştırıldı, bölüm-duyarlı pasajlandı (`chunks.jsonl`) | Ham kaynak doğrulama & tekrarlanan kayıt yasağı | **34** patent, **1.504** pasaj, 28 değerlendirme grubu (`docs/data_quality_report.md`) | TAMAMLANDI (Dondurulmuş) |
| 2026-11-05 | `PAT-0301..0304` | BM25 bilgi erişim motoru | `rank_bm25` (`BM25Okapi`, `k1=1.5, b=0.75`), teknik regex tokenizer, max-pooling | Türkçe sorgu tek harf `'r'` hatası -> Unicode NFC regex + TR uyarısı | 8 doğrulama senaryosu; deterministik Top-20 (`docs/retrieval_design.md`) | TAMAMLANDI |
| 2026-11-05 | `PAT-0401..0409` | ML hazırlık, özellikler, splitting, `LabelStore` | 7 boyutlu `FeatureExtractor`, `GroupKFold`, `LabelStore` (`.tmp`+`os.replace`), 160->680 kuyruk, 12 önkoşullu `readiness.py` | 140->160->680 hayatta kalma yanlılığı ve tekil `"SINGLETON"` küme hatası çözüldü | `0` sentetik etiket; `NOT_READY` kapısı (`docs/ml_preparation_report.md`) | TAMAMLANDI |
| 2026-11-20 | `PAT-0410..0500-D01` | Çok alanlı V2 Preview & kaynak fizibilitesi | 6 toplu kaynak kıyaslandı; HUPD `6.66 MB` Feather + 30 Google HTML toplandı (15 `IN_SCOPE`, 7 `BORDERLINE`, 8 `OUT_OF_SCOPE`) | Regex ondalık istem bölme, `[:500]` kesme ve sahte singleton aileleri Gate 1 ile kapatıldı | **109** patent (`34+75`), **5.438** pasaj, **471** doğrulanmış istem (`docs/multidomain_pilot_results.md`, `multidomain_v2_data_quality.md`) | TAMAMLANDI |
| 2026-11-21..30 | `PAT-0600-D01` | 25.000+ genel metadata kataloğu & sağlayıcı sözleşmesi | `patent_catalog.sqlite` (`SQLite FTS5`), `BasePatentProvider`, `audit_hupd_scope.py` | Gate 0A/0B sahte kapsam kabulü & kuyruk çökmesi kapatıldı; emekli kuyruk atomikleşti | **26.808 -> 26.857** katalog kaydı, `test_pat0600_catalog.py` (27 test) | TAMAMLANDI |
| 2026-11-30 | `PAT-0610-D01` | `GENERAL_V3` +500 HUPD tam metin & 2 modlu UI | `GeneralV3Harvester` (`sample-jan-2016`), `DOMAIN_05` (200), `06` (150), `07` (150); `app.py` 2 mod + TR sözlük | Sabit kök yol, CPC array parse ve stale sonuç temizleme kapatıldı | **609** patent / **37.506** pasaj (`108.61 MB` ağ / `325.97 MB` disk) (`general_v3_manifest.json`) | TAMAMLANDI |
| 2026-11-30..12-01 | `PAT-0610-D01-R01/R02` & `PAT-0620-D01` | Fiziksel 500 V3 denetimi, içerik sadakati, Katman A/B/C & USPTO ODP | `validate_raw_mirror()` (başlık/özet/açıklama/istem), `chunks_sha256`, HTML `rag_evidence_eligible=False`, SQLite `backup()` WAL swap, `USPTOOpenDataPortalProvider` | Sahte URL önek onayı, kanıtsız `VERIFIED` damgası ve SQLite WAL silme kapatıldı | **500/500** V3 fiziksel denetim PASS; `USPTO ODP` anahtar kapısıyla (`API_KEY_REQUIRED`) eklendi | TAMAMLANDI |
| 2026-12-01 | `PAT-0700-D01/R01/R02` & `EOD` | `POOL_D` (`220`), `13/7` deney planı, kör UI, domain-agnostic ML | `GeneralFeatureExtractor` (8 özellik), `Protocol A/B/C`, `build_blind_display_order()`, `LabelStore` PID kilidi, `create_audit_zip.py` dışlama | Sulama CPC yanlılığı, `evidence_chunk_id` sızıntısı, plan takası ve eski statik 575 DB etiketi kapatıldı | **428/428** pytest PASS; temiz PUBLIC GitHub push (`ce084ca`) (`PAT-EOD-20261201-PUSH-R01`) | TAMAMLANDI |
| 2026-12-06 | `PAT-0700-D02` | Yeni oturum devri ve pilot güvenlik kapısı | Git/hash/pilot-test izolasyon/arayüz denetimi, Streamlit `labeling_app.py` başlatma | Satır istatistiği farkı & eski `git push origin main` kuralı bulguları raporlandı | `PILOT_READY`, 13 değişmez dosya doğrulandı (`PAT-0700-D02_report.md`) | TAMAMLANDI |
| 2026-12-06 | `PAT-0700-D03` & `D03-R01` | 28 pilot adayın çift geçişli AI incelemesi ve kalite düzeltmeleri | `AI_MODEL` çift geçiş + uzlaştırma, 6 aşamalı kanıt doğrulayıcı, sürümlü ortak JSON şema, atomik checkpoint, kör görünüm v2 | `25` null `claim_number`, `GMQ-01_US9804113B2` (`2->1`, `HIGH_REVIEW_REQUIRED`), `checkpoint` senkronizasyonu ve `patent_domain` çıkarımı çözüldü | R01 Final `0=21, 1=4, 2=3`; Kappa `0.916667`; **210/210** kanıt PASS; R01 `5/5` izole test PASS | TAMAMLANDI (Koşullu Onaylı) |
| 2026-12-06..09 | `PAT-0700-D04` | Gate-0 + 115 kalan geliştirme adayının çift geçişli AI etiketlemesi + 143 birleştirme | Gate-0 (4 karşı örnek kapatıldı), çalışma zamanı `RECORDED_DURING_RUN` bölüm logu, kör Pass B + uzlaştırma | `GMQ-17_US20160212004A1` (`1 vs 0 -> 0` ham istemlerden çözüldü); R01 vs D04 tek-süreç `sys.modules` çakışması izole doğrulandı | **115/115** D04 (`0=89, 1=21, 2=5`, Kappa `0.976559`); **143** birleşik (`0=110, 1=25, 2=8`, Kappa `0.963632`); **826/826** kanıt PASS; **438+5** pytest PASS | TAMAMLANDI (Denetim Bekliyor) |

### 2.1 `00–09` Ana Proje Aşamalarının Güncel Sınıflandırması (`docs/PROJECT_STATUS_LEDGER.md` ve `2026-12-10` Fiziksel Durum)

| Faz | Kapsam | Durum Sınıfı | Kanıt Özeti |
|---|---|---|---|
| **00** | Proje Çekirdeği, Yönetişim, Local-First & `$0.00` Mimari | **TAMAMLANDI** | `GEMINI.md`, `docs/WORKFLOW_RULES.md`, sıfır bulut servisi |
| **01** | Baseline V1 Korpus (`34` HTML) & `680`/`200` Kuyruk | **TAMAMLANDI** | `data/processed/patents.jsonl`, 5 hash sabitlendi (`LEVEL_A`) |
| **02** | Çok Alanlı V2 & V3 Genişleme (`609` patent / `37.506` pasaj) | **TAMAMLANDI** | `560` HUPD + `49` HTML (`general_v3_manifest.json`) |
| **03** | Genel Metadata Kataloğu (`26.857` kayıt, SQLite FTS5) | **TAMAMLANDI** | `data/catalog/patent_catalog.sqlite` aktif (`66.37 ms` OR / `2.45 ms` AND) |
| **04** | Kaynak Güvenilirliği, Fiziksel Denetim & Gate-0 | **TAMAMLANDI** | `500/500` HUPD sadakati, `chunks_sha256`, HTML kısıtı |
| **05** | 3 Katmanlı Arama & UI (`app.py`, `CoverageReport`) | **KISMEN TAMAMLANDI** | Katman A/B aktif; TR-EN tam arayüz & Katman C canlı anahtar eksik |
| **06** | İzinli Harici Keşif (`USPTOOpenDataPortalProvider`) | **BLOKE** | Kod/sözleşme hazır, canlı ortamda `API_KEY_REQUIRED` |
| **07** | Etiketleme Altyapısı, Kör UI, `POOL_D`, AI Ön-Etiketleme (`143/220`) | **DEVAM EDİYOR** | `143` dev adayı `AI_MODEL` ile etiketlendi (denetim bekliyor); `0` gerçek insan etiketi; `77` test adayı kilitli |
| **08** | Özgün ML Eğitimi (`ML Reranker`) & RAG Patent Taslak Üretimi | **BAŞLANMADI** | `ML_NOT_TRAINED`; `src/drafting/` veya RAG LLM modülü yok |
| **09** | Bilimsel Değerlendirme (BM25 vs ML, Salt LLM vs RAG) & Final Rapor | **BAŞLANMADI** | Yalnızca ön-kayıtlı deney planı (`Protocol A/B/C`) hazır |

---

## 3. Literatür ve Projede İncelenmiş Kaynaklar Envanteri

> **Bilimsel Dürüstlük Notu:** Bu projede şimdiye kadar incelenen kaynaklar ağırlıklı olarak **resmi patent kurumu belgeleri ve açık veri seti dokümantasyonlarıdır**; akademik dergi makaleleri/DOI'ler için proje belgelerinde tam bibliyografik künye kayıtlı olmadığından eksik alanlar `UNKNOWN` olarak işaretlenmiştir (ChatGPT tarafından akademik yazım sırasında doğrulanıp tamamlanacaktır).

### 3.1 Veri Setleri ve Akademik Kaynaklar

| Kaynak Adı | Yazar / Kurum | Yıl | Tür | DOI / Resmi URL | Projede Kullanılan Bilgi & Bağlantılı Dosya | Doğrulama |
|---|---|---|---|---|---|---|
| **HUPD (Harvard USPTO Patent Dataset)** | Mirac Suzgun, Luke Melas-Kyriazi, Suproteem Sarkar, Scott Duke Kominers, Stuart Shieber (Harvard) — *proje belgelerinde yazar detayı `UNKNOWN`, kurum Harvard* | 2022 (`UNKNOWN` belgede) | Akademik Veri Seti | `https://patentdataset.org/` ; `https://huggingface.co/datasets/HUPD/hupd` (DOI: `UNKNOWN`) | `sample-jan-2016` ve `hupd_metadata_sample.feather` üzerinden 560 tam metin patent + 26.248 metadata; `CC BY-NC-SA 4.0` vs `CC BY-SA 4.0` lisans çelişkisi tespiti (`docs/source_feasibility.md`, `src/data/general_v3_harvester.py`) | `LEVEL_A` (Fiziksel veri & URL belgelerde) |
| **BIGPATENT** | Eva Sharma, Chen Li, Lu Wang (`UNKNOWN` belgede) | 2019 (`UNKNOWN` belgede) | Akademik Veri Seti | `UNKNOWN` (HF/TF) | 1.3M patent özetleme veri seti; **claims içermemesi** nedeniyle elendi (`docs/patent_bulk_source_comparison.md`) | `LEVEL_B` |
| **Okapi BM25 (`BM25Okapi` / `rank-bm25`)** | Robertson & Zaragoza (teori `UNKNOWN` belgede); `rank-bm25 0.2.2` Python paketi | `UNKNOWN` | Bilgi Erişim Algoritması / Kütüphane | `UNKNOWN` | Terim doygunluğu (`k1=1.5`) ve belge uzunluğu normalizasyonu (`b=0.75`) ile pasaj arama (`docs/retrieval_design.md`, `src/retrieval/bm25_engine.py`) | `LEVEL_A` (Kodda aktif) |
| **GroupKFold / LODO / Bilgi Erişimi Metrikleri (P@5, MAP, nDCG@5, MRR)** | Standart ML & IR literatürü (`scikit-learn`) | `UNKNOWN` | Metodoloji | `UNKNOWN` | Aile ve sorgu sızıntısını önleme (`src/ml/splitting.py`), değerlendirme protokolü (`docs/multidomain_evaluation_protocol.md`) | `LEVEL_A` (Splitting kodu) / `LEVEL_C` (Metrikler) |
| **Cohen's Kappa & Weighted Kappa** | Cohen (1960 / 1968 — belgede atıfsız `UNKNOWN`) | `UNKNOWN` | İstatistiksel Tutarlılık Ölçütü | `UNKNOWN` | Tekil ajan Pass A vs Pass B iç tutarlılık ölçümü (`sklearn.metrics.cohen_kappa_score`, `PAT-0700-D03` & `D04`) | `LEVEL_A` |

### 3.2 Resmi Kurum Belgeleri ve Patent Sağlayıcı Dokümanları

| Kaynak Adı | Kurum | Yıl | Resmi URL | Projede Kullanılan Bilgi & Dosya | Doğrulama |
|---|---|---|---|---|---|
| **USPTO Open Data Portal (ODP) & Bulk Data (BDSS / PTGRXML / APPXML)** | USPTO | 2026 (1 Mayıs 2026 duyurusu) | `https://data.uspto.gov/bulkdata/datasets` ; `https://api.uspto.gov` ; `https://www.uspto.gov/about-us/news-updates/uspto-open-data-portal-require-registration-access-beginning-june-18-2026` | 18 Haziran 2026 zorunlu kayıt/API key gereksinimi ve `USPTOOpenDataPortalProvider` (`src/data/providers/uspto_odp.py`, `docs/source_feasibility.md`) | `LEVEL_A` |
| **PatentsView API v1** | USPTO / AIR | 2024–2026 | `https://patentsview.org/` ; `https://search.patentsview.org/docs/` | Eski API emekliliği ve ODP geçişi (`20 Mart 2026` notu, `X-Api-Key` zorunluluğu, API'de tam açıklama olmaması) (`docs/patent_bulk_source_comparison.md`) | `LEVEL_B` |
| **EPO Open Patent Services (OPS)** | European Patent Office | `UNKNOWN` | `UNKNOWN` | Aylık 4 GB kotası, OAuth 2.0 karmaşıklığı ve INPADOC aile bilgisi (`docs/patent_bulk_source_comparison.md`) | `LEVEL_B` |
| **WIPO PATENTSCOPE / Lens.org / PQAI** | WIPO / Cambia / PQAI | `UNKNOWN` | `UNKNOWN` | `PAT-0620-D01` harici sağlayıcı fizibilitesinde incelendi; anahtarsız aktif resmi REST API olmaması nedeniyle elendi (`docs/PROJECT_STATUS_LEDGER.md`) | `LEVEL_B` |

### 3.3 Genel İnternet Kaynakları ve Kamu Aynaları

| Kaynak Adı | Sağlayıcı | Resmi URL | Projede Kullanılan Bilgi & Dosya | Doğrulama |
|---|---|---|---|---|
| **Google Patents Public HTML Mirror** | Google | `https://patents.google.com/` | V1 (`34`) ve V2 Preview (`15` yeni + `15` karantina) HTML kayıtları; `source_family_id`, resmi URL formatı (`https://patents.google.com/patent/{pub}/en`) | `LEVEL_A` |
| **Google Patents Public Datasets (BigQuery)** | Google Cloud | `https://github.com/google/patents-public-data` ; `https://docs.cloud.google.com/bigquery/public-data` | Ücretli bulut tarama riski (`$6.25/TB`) ve Local-First kuralı nedeniyle **kesin olarak elendi** (`docs/source_feasibility.md`) | `LEVEL_B` |

---

## 4. Kullanılan Teknolojiler ve Geliştirme Ortamı

> **Ayrım Notu:** Uygulamanın çalışma zamanı teknolojileri aşağıdadır; geliştirme/ön-etiketleme sırasında kullanılan Google Antigravity (`Gemini 4 Hydrogen`) geliştirme aracı/AI modeli uygulamanın son kullanıcı çalışma zamanı bağımlılığı değildir.

| Teknoloji | Doğrulanmış Sürüm (`LEVEL_A`) | Kullanıldığı Modül / Dosya | Kullanım Amacı & Tercih Nedeni | Durum |
|---|---|---|---|---|
| **Python** | `3.12.10` (Windows 11 64-bit) | Tüm proje (`.venv`) | Ana geliştirme dili; standart kütüphane (`sqlite3`, `hashlib`, `json`, `csv`, `re`, `unicodedata`) | Aktif |
| **Streamlit** | `1.66.1` | `app.py`, `tools/labeling_app.py` | Hızlı yerel web arayüzü, `st.form` rerun güvenliği, `AppTest` UI testi | Aktif |
| **rank-bm25** | `0.2.2` | `src/retrieval/bm25_engine.py` | `BM25Okapi` pasaj düzeyinde leksikal arama (`k1=1.5, b=0.75`) | Aktif |
| **scikit-learn** | `1.9.1` | `src/ml/splitting.py`, `PAT-0700-D03/D04` (`cohen_kappa_score`) | `GroupKFold`, `TfidfVectorizer` ve Kappa metrikleri; ileride `LogisticRegression` | Kısmen Aktif (Eğitim Yok) |
| **NumPy / Pandas** | `2.5.4` / `3.1.1` | `src/ml/features.py`, `src/ml/splitting.py`, veri araçları | Sayısal özellik vektörleri, standartlaştırma, tablo işleme | Aktif |
| **PyArrow** | `26.0.1` | `src/data/patent_discovery.py` (Feather/Parquet okuma) | `hupd_metadata_sample.feather` (`26.808` kayıt) okuma | Aktif |
| **SQLite + FTS5** | Python `sqlite3` yerleşik FTS5 | `data/catalog/patent_catalog.sqlite`, `src/retrieval/catalog_search.py` | `26.857` patent metadata indeksi, sub-100ms OR/AND sorgulama, WAL backup swap | Aktif |
| **Requests** | `2.34.2` | `src/data/providers/uspto_odp.py`, `scripts/patent_source_probe.py` | Kontrollü HTTP istekleri (yalnız izinli/açık kaynak probu) | Aktif |
| **jsonschema** | `4.26.0` | `PAT-0700-D03-R01` & `PAT-0700-D04` `schema_validator.py` | AI ön-etiketleme JSONL kayıtlarının Draft 2020-12 şema doğrulaması | Aktif (Staging) |
| **Pytest** | `9.2.0` | `tests/`, `PAT-0700-D03/R01/D04` testleri | Otomatik regresyon, bütünlük, sızıntı ve UI testleri | Aktif |
| **Depolama Biçimleri** | JSONL, CSV, JSON, SQLite | `data/`, `artifacts/` | Satır akışlı korpus (`JSONL`), etiketleme kuyrukları (`CSV`), manifest/plan (`JSON`) | Aktif |
| **Git & GitHub** | `publish/public-main` / `main` | Yerel çalışma alanı + `mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` | Sürüm kontrolü, `.gitignore` veri izolasyonu, PUBLIC güvenlik kapısı | Aktif |
| **LLM / RAG Bileşenleri** | `YOK (Planlanan)` | `src/drafting/` (henüz yok) | Nihai aşamada doğrulanmış pasajlardan 4 bölümlü patent ön taslağı üretimi | Planlanan |

*Not:* `beautifulsoup4` ve `lxml` aktif `.venv` içinde **kurulu değildir (`NOT_INSTALLED`)**; HTML ayrıştırma standart Python regex/DOM kalıplarıyla (`hupd_adapter.py`, `patent_source_probe.py`) yapılmaktadır.

---

## 5. Sistem Mimarisi (Mevcut vs Hedef) ve 3 Arama Katmanı

### 5.1 Üç Arama Kaynağı Katmanı (A / B / C)
1. **Katman A — Geniş Metadata Kataloğu (`src/retrieval/catalog_search.py` -> `PatentCatalogSearcher`):**
   - **Girdi:** Kullanıcı sorgusu, opsiyonel alan/tarih/tam-metin filtreleri, `match_mode` (`OR`/`AND`).
   - **İşleme:** 44 maddelik `TURKISH_TECHNICAL_GLOSSARY` ile TR->EN normalizasyon + SQLite FTS5 `patent_fts MATCH ?` sorgusu (`patent_documents` ile JOIN).
   - **Çıktı:** Sıralı `CatalogSearchResult` listesi + `CoverageReport` (`BROAD_DISCOVERY`).
   - **Sınır:** Tam istem/açıklama metni ve RAG kanıtı içermez (`26.857` metadata özeti).
2. **Katman B — Doğrulanmış Yerel Tam Metin Korpusu (`src/retrieval/bm25_engine.py` -> `BM25SearchEngine`):**
   - **Girdi:** Sorgu metni, `corpus_version` (`BASELINE_V1`, `MULTIDOMAIN_V2`, `GENERAL_V3`), `top_k_patents=20`.
   - **İşleme:** `tokenize()` (Unicode NFC, teknik regex, 34 minimal English stopword) -> `BM25Okapi` pasaj puanlama -> patent bazında **Max-Pooling** (`score = max(chunk_scores)`) -> deterministik tie-breaking (`-score, publication_number`).
   - **Çıktı:** İlk 20 aday patent (UI'da Top-5 / en fazla 3 kanıt pasajı), `text_availability_status` (`CLAIMS_AND_DESCRIPTION_VERIFIED` vs `HTML_SNIPPET_VERIFIED_ONLY`), `rag_evidence_eligible` ve `CoverageReport`.
   - **Sınır:** `GENERAL_V3` içinde `609` patent (`560` HUPD tam metin + `49` HTML ön-parça); ilk yükleme+tokenizasyon `~6.45 s` sürer.
3. **Katman C — Harici Keşif Sağlayıcısı (`src/data/providers/uspto_odp.py` -> `USPTOOpenDataPortalProvider`):**
   - **Girdi:** Kullanıcı onaylı (`user_confirmed=True`) metadata keşif sorgusu ve `USPTO_ODP_API_KEY`.
   - **İşleme:** PII/uzunluk önizlemesi (`preview_external_query()`), ardışık kilit, timeout/429 backoff.
   - **Çıktı:** Yalnızca harici metadata (`fetch_fulltext() = UNSUPPORTED`); skorları BM25 ile asla birleştirilmez (`deduplicate_cross_source_results`).
   - **Durum:** Varsayılan kapalı / canlı anahtarsız `BLOCKED (API_KEY_REQUIRED)`.

### 5.2 Mevcut Sistem Veri Akışı ve Mimari Diyagramı (Mermaid)
```mermaid
flowchart TD
    U["Kullanici (Streamlit app.py)"] --> F["Bulus Formu (5 Alan) + Session State"]
    F --> M{"Arama Modu Secimi"}
    M -->|"Katman A: BROAD_DISCOVERY"| CAT["PatentCatalogSearcher (SQLite FTS5, 26.857 kayit)"]
    M -->|"Katman B: TECHNICAL_EVIDENCE_SEARCH"| BM["BM25SearchEngine (rank-bm25, 609 patent / 37.506 pasaj)"]
    M -->|"Katman C: Opsiyonel Dis Kesif"| ODP["USPTOOpenDataPortalProvider (API_KEY_REQUIRED - Kapali)"]
    CAT --> DEDUP["Capraz Kaynak Tekillestirme (Skor Birlestirmesiz)"]
    BM --> DEDUP
    ODP -.-> DEDUP
    DEDUP --> COV["CoverageReport (Taranan Kaynaklar + Sifir-Match Yenilik Yasagi)"]
    COV --> UI["Sonuc Kartlari + Kaynak Pasajlari + Google Patents URL"]
```

### 5.3 Hedef Sistem Mimarisi (Final Dönemi Planı — Henüz Uygulanmayan Düğümler İşaretli)
```mermaid
flowchart TD
    Q["TR/EN Bulus Girisi + Sorgu"] --> NORM["TR/EN Teknik Terim Normalizasyonu"]
    NORM --> L1["Katman B: BM25Okapi Top-20 / Top-50"]
    NORM --> L1A["Katman A: SQLite FTS5 + Katman C: Izinli ODP/Acik Kaynak"]
    L1 --> FE["GeneralFeatureExtractor (8 Alan-Bagimsiz Oznitelik)"]
    FE --> ML["[PLANLANAN] Egitilmis ML Reranker (LogReg / GBDT)"]
    ML --> TOP["Top-5 Kanitli Patent + CoverageReport"]
    TOP --> ELIG{"rag_evidence_eligible == True?"}
    ELIG -->|"Evet (HUPD Tam Metin)"| RAG["[PLANLANAN] RAG Baglam Olusturucu + Hazir LLM"]
    ELIG -->|"Hayir (HTML_SNIPPET_ONLY)"| WARN["Taslak Kanitindan Dislama + Uyari"]
    RAG --> DRAFT["[PLANLANAN] 4 Bolumlu TR/EN Patent On Taslagi"]
```

---

## 6. Patent Veri Kaynakları, Veri Seti Evrimi ve 7 Teknik Alan

### 6.1 Veri Seti Sürümleri Karşılaştırması (Fiziksel Doğrulanmış `LEVEL_A`)

| Sürüm | Tarih | Toplam Patent | Yeni Patent | Pasaj Sayısı | HUPD Tam Metin | HTML Sınırlı | Alan | Sorgu / Aday | Dosya Boyutu (JSONL) | Durum |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **İlk Pilot** | 2026-11-05 öncesi | 8 | 8 | 256 | 0 | 8 | 1 | 20 (`Q01..Q20`) / 160 | — | Yerini V1 aldı |
| **Baseline V1** | 2026-11-05 | **34** | +26 | **1.504** | 0 | **34** | 1 | 20 / 680 (`200` alt havuz) | `2.62 MB` + `3.06 MB` | Dondurulmuş (`SHA-256` sabit) |
| **Multidomain V2 Preview** | 2026-11-20 | **109** | +75 (`60` HUPD + `15` HTML) | **5.438** | **60** | **49** (`34+15`) | 4 | 30 taslak / 330 (`68` emekli) | `7.63 MB` + `10.12 MB` | Dondurulmuş V2 önizleme |
| **General V3 Combined** | 2026-11-30 | **609** | +500 HUPD | **37.506** (`+32.068`) | **560** | **49** | 7 | 20 (`GMQ-01..20`) / **220** (`POOL_D`) | `92.22 MB` + `66.37 MB` | Aktif tam metin korpus |
| **Genel Metadata Kataloğu** | 2026-11-30 | **26.857** (metadata) | +26.248 HUPD metadata | FTS5 indeks | — (bağlantılı `560`) | — (bağlantılı `49`) | A–H | `BROAD_DISCOVERY` | `~67.92 MB` (`patent_catalog.sqlite`) | Aktif metadata kataloğu |

> **Önemli Not:** `34`, `109` ve `609` kümülatiftir (ör. `609 = 34 V1 + 75 V2 + 500 V3`); `26.857` ise bu `609` tam metin kaydını da içeren metadata indeksidir — toplanarak şişirilemez.

### 6.2 General V3 / `POOL_D` İçindeki 7 Teknik Alan (`src/data/domain_classifier.py`, `general_v3_manifest.json`, `PAT-0700-D01_general_pool_summary.json`)

| Alan Kodu | Tam Adı | Kullanılan CPC Ön-Ekleri | V3 Yeni HUPD Patent | `POOL_D` ML Sorgusu | `POOL_D` Aday Çifti (`11/sorgu`) |
|---|---|---|---:|---:|---:|
| `DOMAIN_01` | Smart Irrigation and Soil Moisture Sensors | `A01G25`, `A01G27`, `A01G29`, `E02B13` | (V1: 34) | 3 (`GMQ-01..03`) | 33 |
| `DOMAIN_02` | Battery Management Systems and Energy Storage | `H01M`, `H02J7`, `B60L58`, `H02H7/18` | (V2: HUPD+HTML) | 3 (`GMQ-04..06`) | 33 |
| `DOMAIN_03` | Wearable Health Sensors and Physiological Monitoring | `A61B5`, `G16H`, `A61N1`, `A61B5/02`, `04`, `11` | (V2: HUPD+HTML) | 3 (`GMQ-07..09`) | 33 |
| `DOMAIN_04` | Industrial Machine Vision and Automated Defect Detection | `G01N21`, `G06T7`, `B07C5`, `G01B11` | (V2: HUPD+HTML) | 3 (`GMQ-10..12`) | 33 |
| `DOMAIN_05` | Software and Information Systems | `G06F8`, `G06F9`, `G06F11`, `G06F16`, `G06F21`, `H04L67` | **200** | 3 (`GMQ-13..15`) | 33 |
| `DOMAIN_06` | Technology, IoT, and Autonomous Robotics | `B25J`, `G05B`, `H04W`, `H04L`, `G05D1`, `B60W` | **150** | 3 (`GMQ-16..18`) | 33 |
| `DOMAIN_07` | Science, Materials, and Chemical Research Technology | `G01N`, `B01D`, `B01J`, `C12M`, `C07`, `C08`, `C12Q` | **150** | 2 (`GMQ-19..20`) | 22 |
| **TOPLAM** | **7 Öncelikli Alan (+ `OTHER_TECHNICAL_DOMAIN`)** | **CPC A–H Açık** | **609 toplam** | **20** | **220** (`143` dev + `77` test) |

### 6.3 Sıfır Bulut Maliyeti ve Kaynak Tercihleri
- **Sıfır Bulut Maliyeti (`$0.00`):** BigQuery, GCS, Dataproc, AlloyDB gibi ücretli bulut servisleri hiç kullanılmamıştır (`PAT-0610-D01` V3 indirmesi `108.61 MB` ağ / `325.97 MB` disk ile `250 MB` / `1 GB` sınırlarının altında kalmıştır). *Not: Antigravity geliştirme aracının AI aboneliği, uygulamanın sıfır çalışma maliyetinden ayrıdır.*
- **HUPD Tercih Nedeni:** Yapılandırılmış 34 JSON alanı (`abstract`, `description`, `background`, `claims`) ve Hugging Face üzerinden streaming/örneklem (`sample-jan-2016`) ile ücretsiz yerel indirilebilmesi.
- **Google Patents HTML Kullanımı & Sınırı:** V1 ve V2 pilotlarında tescilli B1/B2 patentler için kullanıldı; ancak HTML kazımasında istemlerin eksik/kesik olabilmesi nedeniyle `PAT-0620-D01` ve `PAT-0700-D01` ile tüm `49` HTML kaydı `HTML_SNIPPET_VERIFIED_ONLY` (`rag_evidence_eligible=False`) olarak daraltıldı.

---

## 7. Veri Ön İşleme, Kalite Kontrolü ve Arama Algoritmaları

1. **Ön İşleme ve Kalite Kapıları (`src/data/chunker.py`, `hupd_adapter.py`, `general_v3_harvester.py`):**
   - **Bölüm Duyarlı Pasajlama (`chunker.py`):** Cümle sınırlarına saygılı `target_min_words=100`, `target_max_words=300` kelimelik pencereler (`TITLE`, `ABSTRACT`, `BACKGROUND`, `DESCRIPTION`, `CLAIMS` ayrı tutulur; V1'de `CLAIMS` hariç `1.504` pasaj, V3'te `37.506` pasaj).
   - **V3 Reddedilen Kayıt İstatistikleri (`general_v3_manifest.json`):** `7.886` tar üyesi taranarak `500` geçerli patent kabul edilmiş; `67` adet `FIRST_CLAIM_NOT_1`, `28` adet `NON_SEQUENTIAL_CLAIM`, `14` adet `CLAIMS_REJECTED:OK` (eksik yapı/açıklama) ve `7` adet `DUPLICATE_EXISTING_OR_BATCH` otomatik elenmiştir.
   - **Kimlik ve İçerik Sadakati (`PAT-0610-D01-R01/R02`):** `normalize_application_number()` + `check_identity_compatibility()`, ham dosya bayt SHA-256 + `chunks_sha256` doğrulaması, `title/abstract/description/claims` içerik sadakati kontrolü (`500/500 PASSED`, `0` karantina).
   - **Aile Gruplama (`src/ml/family_audit.py`):** `609` yayında `49` doğrulanmış aile üyesi (`3` çoklu aile: `FAM_US_IRR_WIRELESS_01`, `FAM_US_DRESSELHAUS_SOIL_01`, `FAM_US_ACCLIMA_TDR_01`), `4` şüpheli küme (`8` yayın, `SUSPECTED_CLUSTER_UNVERIFIED`) ve `552` `UNKNOWN` ayrılmıştır (`0` kimlik çelişkisi).
2. **BM25 (`src/retrieval/bm25_engine.py`, `tokenizer.py`) & SQLite FTS5 (`catalog_search.py`):**
   - **BM25Okapi Formülü:** `rank_bm25` varsayılan parametreleri `k1=1.5`, `b=0.75`, `epsilon=0.25`. Tokenizasyon regexi `[^\W_]+(?:[/\-_][^\W_]+)*` (`re.UNICODE`), `34` İngilizce stopword (`ENGLISH_STOPWORDS`), patent düzeyi skor `max(pasaj skorları)`, deterministik sıralama `(-score, publication_number)`, varsayılan `top_k_patents=20`.
   - **Türkçe Normalizasyon (`catalog_search.py`):** `44` teknik terimlik `TURKISH_TECHNICAL_GLOSSARY` + `16` `TURKISH_STOPWORDS`; eşleşmeyen Türkçe tokenlar `unsupported_terms` ile kullanıcıya bildirilir.
   - **Canlı Ölçülen Performans (`2026-12-10`, `LEVEL_A`):**
     - `SQLite FTS5` (`26.857` kayıt): İngilizce `OR` (`501` eşleşme): **`66.37 ms`** | İngilizce `AND` (`2` eşleşme): **`2.45 ms`** | Türkçe genişletmeli `OR` (`44` eşleşme): **`2.83 ms`**.
     - `BM25SearchEngine` (`GENERAL_V3`, `609` patent / `37.506` pasaj): Başlangıç indeks kurulumu **`6,446.92 ms`** (`~6.45 s`), İngilizce arama (`220` eşleşme): **`438.68 ms`**, Türkçe normalizasyonlu arama (`72` eşleşme): **`37.25 ms`**.

---

## 8. Makine Öğrenmesi Altyapısı ve Bilimsel Deneyler (`ML_NOT_TRAINED`)

> **Durum Doğrulaması:** Gerçek insan etiketi sayısı **`0`** olduğu için **`ML_NOT_TRAINED`** durumu geçerlidir. Hiçbir model ağırlığı, F1, Accuracy, NDCG veya MAP eğitim skoru üretilmemiştir.

1. **Problem Tanımı:** İki aşamalı yeniden sıralama (two-stage reranking): BM25 ile gelen Top-20 adayı, `(sorgu, patent)` çifti için çıkarılan 8 boyutlu sayısal öznitelik vektörü üzerinden `0` (ilgisiz) vs `1/2` (ilgili) veya kademeli ilgililik sırasına göre yeniden sıralamak.
2. **Domain-Agnostic 8 Öznitelik (`src/ml/features.py` -> `GeneralFeatureExtractor`):**
   - Eski 7 öznitelikteki sabit sulama CPC yanlılığı (`TARGET_DOMAIN_CPCS`) kaldırılmış, `fit()` yalnızca eğitim katmanı üzerinde ortalama kelime sayısı ve z-score `mean/std` hesaplayacak şekilde sızıntısızlaştırılmıştır:
     1. `bm25_score_raw`: `max(raw_bm25, 0.0)` (`[0, inf)`)
     2. `bm25_score_query_norm`: `raw / max(query_max_bm25, raw, 1e-6)` (`[0, 1]`)
     3. `title_token_overlap`: `|Q ∩ Title| / |Q|` (`[0, 1]`)
     4. `abstract_token_overlap`: `|Q ∩ Abstract| / |Q|` (`[0, 1]`)
     5. `best_passage_overlap`: `|Q ∩ BestPassage| / |Q|` (`[0, 1]`)
     6. `technical_term_coverage`: `|Q ∩ (Title ∪ Abstract ∪ BestPassage)| / |Q|` (`[0, 1]`)
     7. `query_cpc_alignment`: Sorgu hedef CPC ön-ekleriyle patent CPC eşleşme oranı (`[0, 1]`)
     8. `patent_length_norm`: `patent_word_count / train_fold_avg_word_count` (`(0, inf)`)
3. **Veri Ayrımı ve Sızıntı Önleme (`src/ml/splitting.py`, `PAT-0700-D01-R01_experiment_plan.json`):**
   - **Dondurulmuş Havuz (`POOL_D`):** `220` çift (`177` benzersiz patent, `173` değerlendirme grubu, `20` sorgu).
   - **Geliştirme (`dev`) vs Kilitli Nihai Test Ayrımı:** **`13` dev sorgusu (`143` çift, içinde `28` pilot)** ile **`7` kilitli test sorgusu (`77` çift: `GMQ-03,06,09,12,15,18,20`)** etiketleme öncesi kilitlenmiştir.
   - **Protokol A (`query_aware_kfold_split`, 4-fold dev):** Sıfır sorgu örtüşmesi (`99/44`, `110/33`, `110/33`, `110/33`).
   - **Protokol B (`family_aware_kfold_split`, 3-fold dev):** Sıfır `evaluation_group_id` örtüşmesi (`95/48`, `95/48`, `96/47`).
   - **Protokol C (`joint_query_family_split`):** Yoğun iki parçalı grafta tek bağlı bileşen (`1`) oluştuğu için 220 havuzda sınır-çifti dışlamasıyla `165 train / 38 test` (`17` çift dışlanır); katı dev-vs-locked-test 2B ayrımında **`121 dev / 55 locked test`** (`44` çapraz sınır çifti dışlanır, `19` paylaşılan grup).
4. **Eğitim Hazırlık Kapısı (`src/ml/readiness.py`):** Minimum `50` doğrulanmış dev insan etiketi, minimum `5` sorgu, pozitif (`1|2`) + negatif (`0`) sınıf çeşitliliği, `GroupKFold` yapılabilirliği ve sabit SHA-256 doğrulaması (`863604...` plan, `802e8a...` manifest, `c21488...` sorgular).

---

## 9. Etiketleme Veri Seti ve AI Ön-Etiketleme Deneyleri (`PAT-0700-D03`, `D03-R01`, `D04`)

> **Kritik Bilimsel Ayrım:** `AI_MODEL` etiketleri `human_verified=false` olarak ayrı `data/staging/ai_annotation/` alanında tutulmaktadır. İnsan etiketleme kuyruğu (`general_multidomain_labeling_queue.csv`) halen **`0` insan etiketi** içermektedir. AI modelinin Pass A vs Pass B Kappa değerleri **ajan içi tutarlılıktır**, gerçek insan doğruluğu değildir.

- **Kör Etiketleme Tasarımı (`tools/labeling_app.py`, `blind_view_builder.py`):** BM25 skoru, sıralama, örnekleme tabakası (`HIGH_BM25`, `MID_LOW_BM25`, `HARD_NEGATIVE_CONTROL`, `ZERO_BM25_CONTROL`), `evidence_chunk_id` ve R01'den itibaren `patent_domain` etiketleyici görünümünden gizlenmiştir.
- **Pilot Deney (`PAT-0700-D03` & `D03-R01`, `28` çift):**
  - `D03`: Pass A `{0:20, 1:4, 2:4}`, Pass B `{0:21, 1:3, 2:4}`, Final `{0:21, 1:3, 2:4}` (`ABSTAIN=0`). Ham uyum `27/28 (0.964286)`, Unweighted Kappa `0.916667`, Linear `0.944000`, Quadratic `0.966184`.
  - `D03-R01` Kalite Düzeltmeleri: `25` null `claim_number` tam sayıya çözüldü; `210/210` kanıt 6 aşamalı doğrulamayı geçti; `GMQ-01_US9804113B2` `2 -> 1` (`MEDIUM`, `HIGH_REVIEW_REQUIRED`) güncellendi -> R01 Final **`{0:21, 1:4, 2:3}`**.
- **Geliştirme Havuzu Tamamlanması (`PAT-0700-D04`, `115` yeni + `28` pilot = `143` dev çifti):**
  - Gate-0 (`4/4` test PASS) sonrasında 115 yeni çift çift-geçişli incelendi: Pass A `{0:88, 1:22, 2:5}`, kör Pass B `{0:89, 1:21, 2:5}`, Final **`{0:89, 1:21, 2:5}`** (`ABSTAIN=0`), tek uyuşmazlık `GMQ-17_US20160212004A1` (`1 vs 0 -> 0`). Ham uyum `114/115 (0.991304)`, Unweighted Kappa `0.976559`, Linear `0.980142`, Quadratic `0.984790`.
  - Birleşik `143` dev çifti (`PAT-0700-D04_dev_combined_143.jsonl`): Final **`{0:110, 1:25, 2:8}`**, Ham uyum `141/143 (0.986014)`, Unweighted Kappa `0.963632`, Linear `0.970894`, Quadratic `0.979200`.
  - 6 aşamalı kanıt doğrulaması (`PAT-0700-D04_evidence_verification.json`): **`826 / 826` (`ALL_CHECKS_PASSED`)**, `0` hata.
  - `77` kilitli final test adayı kesinlikle incelenmedi (`locked_final_test_pairs_touched = 0`).

---

## 10. RAG, Patent Taslağı ve Türkçe–İngilizce Çift Dil Durumu

1. **RAG ve Taslak Hazırlama:** Henüz kodlanmamıştır (`src/drafting/` yok). Tasarım (`docs/PROJECT_MASTER_PLAN.md`, `docs/architecture.md`) gereği yalnızca `rag_evidence_eligible=True` olan doğrulanmış HUPD tam metin pasajları bağlam olarak verilecek; `49` HTML kaydı taslak kanıtından dışlanacaktır. Hedef 4 bölüm: (1) Teknik Alan ve Arka Plan, (2) Buluşun Özeti ve Çözdüğü Teknik Problem, (3) Ayrıntılı Açıklama ve Uygulama Örnekleri, (4) Taslak Patent İstemleri (not: erken `docs/architecture.md` sürümünde istemler hariç tutulmuşken `PROJECT_MASTER_PLAN.md` ve güncel kabul kriterinde taslak istemleri eklenmiştir — **belge evrimi/çelişkisi**).
2. **Türkçe ve İngilizce Desteği Güncel Durumu:**
   - **Çalışan/Kısmi:** Türkçe buluş giriş arayüzü (`app.py`), Türkçe etiketleme arayüzü ve rehberi (`tools/labeling_app.py`, `docs/turkish_labeling_guide.md`), 44 terimlik TR->EN teknik sözlük (`catalog_search.py`).
   - **Uygulanmayan / Planlanan:** İngilizce UI seçeneği, tam TR<->EN çapraz dilli patent araması, çok dilli ML, TR/EN araştırma raporu ve TR/EN patent taslağı çıktısı (proje sahibi kararıyla sonraki aşamaların zorunlu kabul kriteri). İki dilde resmi sıralama kıyası (Recall/nDCG) henüz yapılmamıştır.

---

## 11. Yazılım Testlerinin Kronolojik Gelişimi ve Karşılaşılan Problemler

- **Test Evrimi:** `17` test (`PAT-0005`, `tests/test_app.py`) -> `428/428` PASS (`PAT-EOD-20261201`, `182.03 s`) -> `438/438` PASS (`PAT-0700-D04` Gate-0 + `D03` + `tests/`, `162.65 s`) + `5/5` PASS (`PAT-0700-D03-R01` izole, `5.07 s`). *(Not: D04 ve R01 aynı pytest sürecinde toplandığında eş isimli staging modülleri yüzünden `sys.modules` çakışmasıyla `440 passed, 3 failed` oluşmaktadır; her biri izole oturumda %100 geçer).*
- **Çözülen Başlıca Mühendislik Problemleri:** (1) Başvuru no uyuşmazlıkları (`PAT-0006`), (2) BM25 `'r'` Türkçe karakter bölünmesi (`PAT-0301`), (3) 140->160->680 hayatta kalma yanlılığı & `"SINGLETON"` sızıntısı (`PAT-0404/0405`), (4) Regex ondalık istem kesme & `[:500]` sessiz kırpma (`PAT-0500-D01`), (5) Sahte URL/tam-metin damgalama & SQLite WAL silme hatası (`PAT-0610-R01/R02`), (6) HTML 49 kaydın RAG'dan yalıtılması (`PAT-0620/0700-D01`), (7) Sulama CPC domain yanlılığı & `evidence_chunk_id` sızıntısı (`PAT-0700-D01/R02`), (8) Pilot `claim_number=null` & checkpoint desenkronizasyonu (`D03-R01` & `D04 Gate-0`), (9) PUBLIC GitHub güvenlik kapısı (`PAT-EOD-20261201-PUSH-R01`).

---

## 12. Grafik ve Tablo İçin Makine Tarafından Okunabilir Sayısal Veri Paketi (TABLO A – Q)

### TABLO A & B — Tarihsel Patent, Pasaj ve Veri Seti Sürümleri
| Sürüm | Tarih | Patent | Pasaj | HUPD Tam Metin | HTML Sınırlı | Metadata Katalog | Kaynak Dosya |
|---|---|---:|---:|---:|---:|---:|---|
| Pilot-0 | 2026-11-05 öncesi | 8 | 256 | 0 | 8 | 0 | `docs/retrieval_design.md` |
| Baseline V1 | 2026-11-05 | 34 | 1504 | 0 | 34 | 0 | `data_manifest.json` |
| Multidomain V2 Preview | 2026-11-20 | 109 | 5438 | 60 | 49 | 100 | `docs/multidomain_v2_data_quality.md` |
| General V3 Combined | 2026-11-30 | 609 | 37506 | 560 | 49 | 26857 | `general_v3_manifest.json`, `patent_catalog.sqlite` |

### TABLO C — Patent Veri Kaynakları Karşılaştırması
| Kaynak | Erişim | Maliyet | Tam Metin / İstem | İndirilen / Kullanılan | Durum |
|---|---|---|---|---|---|
| HUPD (`sample-jan-2016` + Feather) | HF / Yerel JSON | $0.00 | Var (Claims + Desc) | 26.248 metadata + 560 tam metin | Aktif (Lisans notlu) |
| Google Patents Public HTML | HTML Ayna | $0.00 | Kısmi (`NO_CLAIMS` / kesik olabilir) | 49 aktif + 15 karantina | Aktif (RAG dışı) |
| USPTO ODP (`api.uspto.gov`) | REST + API Key | $0.00 (kayıtlı) | Desteklenmiyor (yalnız metadata) | 0 | Bloklu (`API_KEY_REQUIRED`) |
| PatentsView / EPO OPS | REST + Key/OAuth | $0.00 (kotalı) | PatentsView API yok; OPS 4GB/ay | 0 | Elendi |
| Google BigQuery / BIGPATENT | GCP SQL / HF | Ücretli ($6.25/TB) / $0 | BigQuery var / BIGPATENT claims YOK | 0 | Kesin Elendi |

### TABLO D, E, F — Alan, Sorgu ve Kaynak Tamlığı Dağılımı (`POOL_D` 220 & Dev 143)
| Alan / Kesit | `POOL_D` Sorgu | `POOL_D` Aday | D04+R01 Dev (143) | Dev `0` | Dev `1` | Dev `2` | HUPD | HTML |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DOMAIN_01` | 3 | 33 | 22 | 13 | 9 | 0 | — | — |
| `DOMAIN_02` | 3 | 33 | 22 | 19 | 2 | 1 | — | — |
| `DOMAIN_03` | 3 | 33 | 22 | 15 | 4 | 3 | — | — |
| `DOMAIN_04` | 3 | 33 | 22 | 19 | 3 | 0 | — | — |
| `DOMAIN_05` | 3 | 33 | 22 | 17 | 4 | 1 | — | — |
| `DOMAIN_06` | 3 | 33 | 22 | 17 | 3 | 2 | — | — |
| `DOMAIN_07` | 2 | 22 | 11 | 10 | 0 | 1 | — | — |
| **TOPLAM (Dev 143)** | **13 dev (+7 kilitli)** | **143 dev (+77 kilitli)** | **143** | **110** | **25** | **8** | **110** | **33** |

### TABLO G, H, I, J, K — Etiketleme Havuzları, Pilot D03 vs R01, D04 ve Kappa Metrikleri
| Deney / Havuz | Kapsam (Çift) | Pass A `(0/1/2)` | Pass B `(0/1/2)` | Final `(0/1/2)` | Ham Uyum | Unweighted Kappa | Linear Kappa | Quadratic Kappa | Kanıt Doğrulama |
|---|---:|---|---|---|---|---:|---:|---:|---|
| `PAT-0700-D03` (Pilot) | 28 | 20 / 4 / 4 | 21 / 3 / 4 | 21 / 3 / 4 | 27/28 (0.964286) | 0.916667 | 0.944000 | 0.966184 | 209/209 (25 null claim) |
| `PAT-0700-D03-R01` (Düzeltme) | 28 | 20 / 4 / 4 | 21 / 3 / 4 | **21 / 4 / 3** | 27/28 (0.964286) | 0.916667 | 0.944000 | 0.966184 | **210/210** (0 null claim) |
| `PAT-0700-D04` (Yeni Dev) | 115 | 88 / 22 / 5 | 89 / 21 / 5 | **89 / 21 / 5** | 114/115 (0.991304) | 0.976559 | 0.980142 | 0.984790 | **826/826** (`105` patent, `6543` pasaj) |
| `D04` Birleşik Dev | 143 | 108 / 26 / 9 | 110 / 24 / 9 | **110 / 25 / 8** | 141/143 (0.986014) | 0.963632 | 0.970894 | 0.979200 | R01 + D04 doğrulamalı |

### TABLO L, M — Test Tarihçesi ve Canlı Arama Performansı
| Ölçüm / Koşum | Tarih | Kapsam | Sonuç / Süre | Kaynak |
|---|---|---|---|---|
| `PAT-0005` İlk UI | 2026-11-05 öncesi | `tests/test_app.py` | `17/17 PASS` | `docs/requirements_traceability.md` |
| `PAT-EOD-20261201` Tam Depo | 2026-12-01 | `tests/` | `428/428 PASS` (`182.03 s`) | `docs/daily/PAT-EOD-20261201_report.md` |
| `PAT-0700-D04` + `D03` + Depo | 2026-12-09 | `D04 Gate0` + `D03` + `tests/` | `438/438 PASS` (`162.65 s`) | `PAT-0700-D04_pytest_results.txt` |
| `PAT-0700-D03-R01` İzole | 2026-12-09 | `test_pat0700_d03_r01_remediation.py` | `5/5 PASS` (`5.07 s`) | `PAT-0700-D04_pytest_results.txt` |
| Canlı FTS5 (`26.857` kayıt) | 2026-12-10 | `OR` / `AND` / `TR OR` | `66.37 ms` / `2.45 ms` / `2.83 ms` | Bu oturum canlı ölçüm (`LEVEL_A`) |
| Canlı BM25 (`GENERAL_V3`) | 2026-12-10 | İndeks / `EN` / `TR` | `6.45 s` / `438.68 ms` / `37.25 ms` | Bu oturum canlı ölçüm (`LEVEL_A`) |

*(TABLO N: 9 çözülmüş problem + 4 açık borç; TABLO O: 00–09 faz matrisi Bölüm 2.1'de; TABLO P: Final dönem planı Bölüm 14'te; TABLO Q: Yukarıdaki tüm deneyler `LEVEL_A`/`LEVEL_B` ile verilmiştir.)*

---

## 13. Kanıt ve Kaynak İzlenebilirliği Matrisi (Örneklem)

| İddia / Bulgu | Gerçek Değer | Tarih | Görev | Kaynak Dosya | Doğrulama | Seviye |
|---|---|---|---|---|---|---|
| V3 birleşik korpus boyutu | `609` patent, `37.506` pasaj | 2026-12-10 | `PAT-0610-D01` | `data/staging/general_v3/general_v3_combined_*.jsonl` | Fiziksel satır sayımı | `LEVEL_A` |
| Katalog FTS5 kayıt sayısı | `26.857` | 2026-12-10 | `PAT-0610-D01` | `data/catalog/patent_catalog.sqlite` | Salt-okunur `SELECT COUNT(*)` | `LEVEL_A` |
| Gerçek insan etiketi sayısı | `0` | 2026-12-10 | `PAT-0700-D04` | `data/annotations/general_multidomain_labeling_queue.csv` | CSV tarama | `LEVEL_A` |
| ML eğitim durumu | `ML_NOT_TRAINED` | 2026-12-10 | `PAT-0700-D04` | `data/staging/ai_annotation/PAT-0700-D04/PAT-0700-D04_summary.json` | Fiziksel dosya & `models/` | `LEVEL_A` |
| D04 115 + 28 birleşik Kappa | `0.976559` / `0.963632` | 2026-12-09 | `PAT-0700-D04` | `PAT-0700-D04_summary.json` | `sklearn.metrics.cohen_kappa_score` | `LEVEL_A` |
| Uzak `origin/main` SHA | `ce084ca6be2fdf824d184996fea418b9137056ba` | 2026-12-10 | `PAT-EOD-PUSH-R01` | `git ls-remote origin` | Git komutu | `LEVEL_A` |
| RAG taslak üretimi | Uygulanmadı | 2026-12-10 | Faz 08 | `docs/PROJECT_MASTER_PLAN.md` | Kod inceleme (`src/drafting/` yok) | `LEVEL_C` |

---

## 14. Final Dönemi Çalışma Planı ve ChatGPT İçin 3 Kesin Sınıf

### 14.1 Önerilen Final Dönemi İş Sırası
1. `PAT-0700-D04` ChatGPT denetim onayı -> `77` kilitli test adayı veya izole AI ML deneyi (`PAT-0710-AI`) kararı *(Öncelik: Çok Yüksek)*.
2. Gerçek insan uzman etiketlemesi (`28` pilot -> `143` dev -> `220` tam havuz) *(Öncelik: Yüksek; risk: uzman zamanı)*.
3. Özgün ML Reranker eğitimi, HPO ve BM25 vs ML (P@5, MAP, nDCG@5, MRR) bilimsel kıyası *(Öncelik: Çok Yüksek)*.
4. RAG katmanı (`src/drafting/`), 4 bölümlü patent ön taslağı ve LLM-only vs RAG kıyası *(Öncelik: Yüksek)*.
5. Çift dilli TR/EN arayüz, sorgu, rapor ve taslak desteği + isteğe bağlı USPTO ODP API anahtarı entegrasyonu *(Öncelik: Orta-Yüksek)*.

### 14.2 ChatGPT'ye Üç Kesin Bilgi Sınıfı

1. **RAPORDA KESİNLİKLE KULLANILABİLECEK DOĞRULANMIŞ BİLGİLER:**
   - V1 (`34`/`1.504`), V2 Preview (`109`/`5.438`), V3 (`609`/`37.506`, `560` HUPD + `49` HTML), Katalog (`26.857`, `66.37 ms` OR / `2.45 ms` AND), BM25 V3 canlı gecikme (`438.68 ms`), `POOL_D` (`220` çift, `13` dev / `7` kilitli test), `ML_NOT_TRAINED`, `0` gerçek insan etiketi, `PAT-0700-D03/R01/D04` AI ön-etiketleme istatistikleri (`826/826` kanıt PASS), `438+5` pytest başarısı, `$0.00` bulut maliyeti.
2. **RAPORDA SINIRLAMALARIYLA BİRLİKTE KULLANILMASI GEREKEN BİLGİLER:**
   - `PAT-0700-D03/R01/D04` etiketlerinin kaynağı `AI_MODEL` (`human_verified=false`) olup Kappa değerleri tekil ajan içi yeniden değerlendirme tutarlılığıdır; gerçek insan doğruluğu değildir.
   - `49` HTML kaydı (`33` adedi 143 dev içinde) eksik/kesik istem sınırlaması taşır (`rag_evidence_eligible=False`).
   - `220` çiftlik havuzdaki göreli sıralama tüm patent evrenini temsil etmez; Protocol C katı 2B izolasyonunda `44` çapraz sınır çifti düşmektedir.
3. **HENÜZ TAMAMLANMAMIŞ VE FİNAL DÖNEMİNE BIRAKILACAK ÇALIŞMALAR:**
   - Gerçek insan etiketlerinin toplanması, ML modelinin eğitilmesi ve hiperparametre optimizasyonu, BM25 vs ML sıralama metrikleri (nDCG/MAP/MRR), RAG patent taslağı üretimi (`src/drafting/`), LLM-only vs RAG kıyası, tam çift dilli TR/EN desteği ve anahtarlı USPTO ODP canlı sorgulama.

### 14.3 Bilgi Eksikliği Bulunan Alanlar ve ChatGPT'nin Doğrulaması Gereken Akademik Kaynaklar
- **Eksik/Arşivlenmemiş Bilgiler:** `artifacts/PAT-0600-D01_scenario_queries_results.json` yerel diskte bulunamamıştır; `docs/requirements_traceability.md` erken fazdan kalma olup güncel `PAT-0700` durumunu yansıtmamaktadır; projede resmi uygulama sonuç ekranı PNG'si (`docs/screenshots/`) henüz yoktur.
- **ChatGPT Tarafından Doğrulanacak Kaynaklar:** Robertson & Zaragoza (2009, Okapi BM25), Suzgun et al. (2022, HUPD), Sharma et al. (2019, BIGPATENT), Cohen (1960/1968, Kappa), Järvelin & Kekäläinen (2002, nDCG) için resmi DOI/yayın künyeleri.

---

## 15. Son Güncel Proje Durumu Özeti (`2026-12-10`)
- **Aktif Yerel Dal / Commit:** `publish/public-main` (`ce084ca6be2fdf824d184996fea418b9137056ba`) | **Uzak `origin/main`:** `ce084ca6be2fdf824d184996fea418b9137056ba` (`PUBLIC`).
- **Son Tamamlanan Geliştirme/Etiketleme Görevi:** `PAT-0700-D04` (`AI_DEV_143_COMPLETED_AWAITING_AUDIT`, ChatGPT denetimi bekliyor).
- **Şu Anda Yürütülen Görev:** `PAT-ACADEMIC-VIZE-001` (salt-okunur vize raporu bilgi paketi teslimi).
- **Aktif Blokerler:** `USPTO ODP` için `API_KEY_REQUIRED`; ML eğitimi için `0` gerçek insan etiketi.
