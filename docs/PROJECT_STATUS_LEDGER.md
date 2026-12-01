# PROJECT STATUS LEDGER & AUDIT COMPLIANCE RECORD
**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi)  
**Doküman Kodu:** LEDGER-EOD-20261201-PUSH  
**Sürüm:** 5.4.4 (PAT-EOD-20261201-PUSH İtibarıyla)

---

## 1. GÜNCEL PROJE DURUM TABLOSU

| Parametre | Baseline V1 (Dondurulmuş) | Multidomain V2 Preview | General V3 (`PAT-0610-D01`) | Genel Katalog (`patent_catalog.sqlite`) |
|---|---|---|---|---|
| **Patent Sayısı** | 34 | 109 (34 V1 + 75 V2 Preview) | 609 (109 V2 + 500 Yeni HUPD) | **26,857** (`26,248` Metadata + `609` Tam Metin) |
| **Pasaj (Chunk) Sayısı** | 1,504 | 5,438 | 37,506 (`32,068` Yeni V3 Pasajı) | Metadata FTS5 (`26,857` Kayıt) |
| **Tam Metin Kalite Ayrımı** | `34` HTML Snippet Limited | `60` HUPD Claims&Desc + `49` HTML Limited | `560` HUPD Claims&Desc + `49` HTML Limited | Eski DB statik: `575`+`34`; Etkin runtime: `560`+`49` |
| **Teknik Alan Sayısı** | 1 (Akıllı Sulama) | 4 (`DOMAIN_01` - `DOMAIN_04`) | +3 (`DOMAIN_05`: 200, `06`: 150, `07`: 150) | Tüm Teknik Alanlar (CPC A-H) |
| **Sorgu / Senaryo Sayısı** | 20 (Q01-Q20) | 30 Taslak (MDQ-001 - MDQ-030) | **20 Çok Alanlı ML (`GMQ-01..20`, 7 Alan)** | Çift Mod (`BROAD_DISCOVERY` & `TECHNICAL_EVIDENCE`) |
| **Etiketleme Çifti (Queue)** | 680 Çift (200 Alt Görünüm) | 330 Çift (68 Emekli Arşivli) | **220 Dondurulmuş Çift (`POOL_D`, 28 Pilot)** | Katalog Keşif Seviyesi |
| **İnsan Etiketi Sayısı** | 0 (Sentetik Üretim Yasak) | 0 (Sentetik Üretim Yasak) | 0 (Sentetik Üretim Yasak) | 0 Gerçek Etiket |
| **ML Eğitim Durumu** | `ML_NOT_TRAINED` | `ML_NOT_TRAINED` | `ML_NOT_TRAINED` | Eğitim Yasak |
| **Bulut Maliyeti** | $0.00 (Local-First) | $0.00 (Local-First) | $0.00 (108.61 MB Ağ / 325.97 MB Disk) | $0.00 (SQLite FTS5 Local, 67.92 MB) |

---

## 2. DEĞİŞMEZ BASELINE V1 DOSYA HASH TABLOSU (GATE 1)

Aşağıdaki 5 temel dosya projenin resmi bilimsel referansıdır ve hash özetleri asla değiştirilemez:

```text
1. data/processed/patents.jsonl
   SHA-256: E0A8C15EF271D729FB0034AC5A78622EF0C6F2586AF5F7EE07093757D9CFCB83 (2,623,638 byte)
2. data/processed/chunks.jsonl
   SHA-256: 0EC04CD24991FA7F8106ECB37E3F1948479AC3E5855004B0FAC9A6DC3C774747 (3,056,159 byte)
3. data/annotations/queries.csv
   SHA-256: FE29B10308F2B60A784342C43EAE092C73C33B416E4989767A05464235F3430C (1,834 byte)
4. data/annotations/labeling_queue.csv
   SHA-256: A155DAF62A82A3D597F19382F9D91749E94E6D405FB14BEE06F0902F12DFC4C6 (175,845 byte)
5. data/annotations/balanced_candidate_pool_200.csv
   SHA-256: 1C76E63EEA69AE66E0B8E6E497EDB76275E6CCAB0E6CEF1BA23839100AFD201B (66,683 byte)
```

Tüm hash değerleri otomatik testler tarafından doğrulanmakta ve %100 uyuşmaktadır.

---

## 3. CHATGPT BAĞIMSIZ DENETİM BULGULARI DÜZELTME DEFTERİ (PAT-0600-D01 GÜNCELLEMESİ)

| Bulgu Kodu | Denetim Konusu | Kök Neden ve Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **Gate 0A** | Kapsam Denetimi ve Sahte Kabul Açığı | `audit_hupd_scope.py` içinde metni olmayan seramik kupaların otomatik kabulü engellendi. Kanıtsız kayıtlara `NEEDS_HUMAN_SCOPE_REVIEW` atandı; metin halüsinasyonu sıfırlandı. | `tests/test_pat0600_gate0.py` (4 test), `PAT-0600-D01_scope_audit.csv` |
| **Gate 0B** | Kuyruk Üretimi Çalışma Zamanı Çökmesi | `generate_multidomain_labeling_queue.py` içinde `dom_candidates` tanımsız değişken hatası giderildi; sahte sıfır skorlar ve yinelenen `pair_id`ler engellendi. | `tests/test_pat0600_gate0.py` (3 test), `PAT-0600-D01_production_queue_integrity_report.json` |
| **Kuyruk Arşivi** | Emekli Kuyruk Dosyası Güvenliği | `multidomain_retired_queue.csv` atomik yazım (`.tmp` + `replace`) ve mikrosaniye zaman damgalı yedekleme altına alındı. Tarihsel 450 çiftin akıbeti tam mutabakatla belgelendi. | `artifacts/PAT-0600-D01_queue_lifecycle_manifest_450.csv`, `test_gate0_retired_queue_atomic_write_and_backup` |
| **Katalog İnşası** | Genel Amaçlı 25.000+ Patent İndeksi | HUPD örnek veri kümesinden 26,808 patent metadata kaydı `patent_catalog.sqlite` içine aktarıldı. FTS5 BM25 tabanlı tam metin arama kuruldu. | `artifacts/PAT-0600-D01_catalog_import_manifest.json`, `tests/test_pat0600_catalog.py` (27 test) |
| **Alan Bağımsız Arama** | Çapraz Alan Keşfi (S1 - S7) | Yazılım, Robotik, Spektroskopi, Yakıt Pilleri, Tekstil ve Sensör alanlarında 7 teknik senaryo çalıştırıldı; zengin sonuçlar elde edildi. | `artifacts/PAT-0600-D01_scenario_queries_results.json`, `artifacts/PAT-0600-D01_coverage_contract_examples.json` |
| **Sağlayıcı Sözleşmesi** | Dış Kaynak Arayüzü ve Sıfır Maliyet | `BasePatentProvider` ile yerel ve harici arama sözleşmesi tanımlandı; ücretli bulut ve yetkisiz ağ çağrıları kesin olarak izole edildi. | `src/data/providers/base.py`, `test_t26_provider_contracts` |

---

## 3B. PAT-0610-D01 GÜNCELLEMESİ (GATE A & GATE B)

| Bulgu / Kapı | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **Gate A1-A2** | Üretim/Test İzolasyonu & Köprü | `generate_labeling_queue.py`, `audit_hupd_scope.py` ve `generate_multidomain_labeling_queue.py` CLI parametreleriyle izole edildi; tarihsel artifact ezilmesi ve `ZERO_SCORE` çift sayımı kaldırıldı. `PROJECT_ROOT` dinamik çözüldü; 560 örtüşen + 49 yerel patent bağlandı. | `tests/test_pat0404_d03_safety.py`, `tests/test_pat0610_gate_a.py` |
| **Gate A3-A5** | Kimlik, Kaynakça & CPC Doğruluğu | Geçersiz ID'ler (`INVALID_ID`) reddedildi, sahte `"A1"` üretimi kaldırıldı, `patent_sources` tablosu ve 5 tam metin durum kodu eklendi. `domain_classifier.py` numpy/array/slash-free CPC kodlarını destekledi. | `HUPDLocalProvider.fetch_fulltext()`, `test_gate_a5_cpc_parsing_and_slash_normalization` |
| **Gate A6-A9** | İki Modlu UI, Birleşik Coverage & Güvenlik | `app.py` içine `TECHNICAL_EVIDENCE_SEARCH` (V1/V2/V3) + `BROAD_DISCOVERY` (OR/AND) + TR Sözlük eklendi. `CoverageReport` `src/retrieval/coverage.py` altında birleştirildi; `balanced_candidate_pool_200.csv` `.gitignore`'a eklendi. | `tests/test_app.py`, `tests/test_pat0610_gate_a.py`, `docs/pat0610_d01_ml_scientific_debt.md` |
| **Gate B** | 500+ Yeni Tam Metin Patent (`GENERAL_V3`) | HUPD `sample-jan-2016` akışından `DOMAIN_05` (200), `DOMAIN_06` (150), `DOMAIN_07` (150) olmak üzere **500** yeni patent (`108.61 MB` ağ / `325.97 MB` disk, `0` çakışma) edinildi; katalog `26,857` kayıt ve `609` tam metin ile güncellendi. | `data/staging/general_v3/general_v3_manifest.json`, `artifacts/PAT-0610-D01_catalog_import_manifest.json`, `tests/test_pat0610_gate_b.py` |

---

## 3C. PAT-0610-D01-R01 GÜNCELLEMESİ (K1, K2, SAĞLAYICI & FİZİKSEL KABUL)

| Bulgu / Alan | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **K1 (`hupd_adapter.py`)** | Sahte Fulltext Doğrulama Açığı | `validate_raw_mirror()` (gerçek dosya varlığı + bayt SHA-256 + ham içerik uyumu) ve `validate_claims_list()` (sıralı 1..N, tek-karakter reddi) eklendi; URL önek sahte doğrulaması kaldırıldı. | `tests/test_pat0610_d01_r01.py` (T01–T03, T06) |
| **K2 (`hupd_adapter.py`)** | Kimlik Çatışması & Sıkı Regex | `normalize_application_number()` + `check_identity_compatibility()` eklendi; çelişki halinde `SOURCE_IDENTITY_CONFLICT` + `patent_identity_conflicts` kaydı, biçim farkı toleransı, `US123456A9` reddi ve `APP_UNVERIFIED` kaldırma. | `tests/test_pat0610_d01_r01.py` (T04–T05), `PAT-0610-D01-R01_identity_conflict_report.json` |
| **Sağlayıcı (`providers/base.py`)** | JSONL Hash & Bütünlük Kontrolü | `HUPDLocalProvider.fetch_fulltext()` içinde path traversal reddi, JSONL SHA-256 doğrulama, bozuk JSONL reddi, başvuru numarası uyumu ve canlı kalite/ham hash denetimi zorunlu kılındı. | `tests/test_pat0610_d01_r01.py` (T07) |
| **Fiziksel 500 V3 Denetimi** | Yeniden İndirmeden Tam Denetim | Mevcut 500 V3 belgenin tamamı ham SHA-256, kimlik, sequential claims, açıklama, chunk, katalog ve V1/V2 çakışmasızlığı açısından doğrulandı (`500/500 PASSED`, `0` karantina). | `artifacts/PAT-0610-D01-R01_general_v3_physical_audit_manifest.csv`, `T14` |
| **Harvester & Katalog** | Kayıt-Bazlı Resume & Atomik Swap | `GeneralV3Harvester` tüm yolları `self.v3_dir`'e bağladı, kayıt-bazlı checkpoint/resume ekledi. `build_patent_catalog.py --rebuild` staging DB'de tam doğrulama yapmadan canlı DB'yi değiştirmez. | `tests/test_pat0610_d01_r01.py` (T08–T10) |
| **Ana Uygulama (`app.py`)** | `GENERAL_V3` Varsayılan & TR & Coverage | Varsayılan `GENERAL_V3`, `BROAD_DISCOVERY`'de genişletilmiş TR sorgusu + gizlenmeyen ASCII `unsupported_terms`, `total_matching`/`retrieved_count`/`displayed_count` ve bayat sonuç temizleme. | `tests/test_pat0610_d01_r01.py` (T11–T13), `tests/test_app.py` |

---

## 3D. PAT-0610-D01-R02 GÜNCELLEMESİ (KAYNAK İÇERİK SADAKATİ, CHUNK EŞLEME & K4 BM25 DOĞRULAMA)

| Bulgu / Alan | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **K1 (`hupd_adapter.py`)** | Raw SHA-256 vs İçerik Sadakati Ayrımı | `validate_raw_mirror()` ve `evaluate_local_record_quality()` içine `title`, `abstract`, `description` (`background+summary+full_description`) ve `parse_hupd_claims_text()` sıralı istem içerik kıyaslaması (`_normalize_fidelity_text` + `_kinds_compatible`) eklendi. | `tests/test_pat0610_d01_r02.py` (Test A, B) |
| **K2 (`hupd_adapter.py`)** | Ham Kimlik, HTML Tag & Uzantı Sertleştirme | Ham `publication_number` / `application_number` zorunlu kılındı; JSON dışı kök tipler ve `.json`/`.html`/`.htm` dışı uzantılar reddedildi; HTML'de yalnızca çıplak substring yerine kanonik patent etiketleri zorunlu tutuldu; `build_raw_sha_lookup()` kök dizin dışını reddetti. | `tests/test_pat0610_d01_r02.py` (Test C) |
| **K3 (`audit_general_v3_physical.py`)** | Deterministik Chunk & Locator Denetimi | `chunk_patent_record(PatentRecord(...))` ile 500 V3 belgesinin **32,068** pasajı (`chunk_id`, `section`, `text`, `source_url`, `source_document_locator`, `internal_chunk_locator`) yeniden üretilip doğrulandı; sabit 500 zorlaması olmadan **500/500 PASSED**, V1/V2 referansları `project_root`'a bağlandı ve 14 HUPD Feather-Raw başlık tadilatı raporlandı. | `artifacts/PAT-0610-D01-R02_general_v3_physical_audit_manifest.csv`, `tests/test_pat0610_d01_r02.py` (Test D, E, F) |
| **K4 (`bm25_engine.py`, `app.py`)** | Kanıtsız `CLAIMS_AND_DESCRIPTION_VERIFIED` Üretiminin Durdurulması | `SearchResult` üzerinde `text_presence_status` ile `source_verification_status` / `text_availability_status` ayrıldı; doğrulanmamış JSONL kendi kendini `VERIFIED` damgalayamaz (`UNVERIFIED_UNBACKED_SOURCE` / `UNVERIFIED_LOCAL_TEXT`), karantinadaki yayınlar aramadan dışlanır ve `get_corpus_state_signature()` manifest/korpus değişiminde önbelleği otomatik tazeler. | `tests/test_pat0610_d01_r02.py` (Test G), `BASELINE_V1`/`MULTIDOMAIN_V2`/`GENERAL_V3` |
| **Bölüm 05 (`build_patent_catalog.py`)** | Canlı SQLite WAL Güvenliği & `backup()` Swap | Canlı `-wal`/`-shm` dosyalarını silen kod kaldırıldı; `_safe_swap_sqlite_via_wal_lock()` ile `PRAGMA wal_checkpoint(TRUNCATE)`, `BEGIN EXCLUSIVE`, `sqlite3.Connection.backup()` ve geri alma anlık görüntüsü eklendi. Kilitli veritabanında eski DB zarar görmeden durur. | `tests/test_pat0610_d01_r02.py` (Test H) |

---

## 3E. PAT-0620-D01 GÜNCELLEMESİ (GATE 0, İZİNLİ HARİCİ KEŞİF, A-B-C AYRIMI & PAT-0700 HAZIRLIK)

| Bulgu / Alan | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **Gate 0A (`bm25_engine.py`, `audit_general_v3_physical.py`)** | Pasaj-Seviyesi Kriptografik Manifest Bağlaması & Eksik Hash Reddi | CSV manifestlerde boş/eksik `record_hash` geçişi kapatıldı; her yayın için deterministik `chunks_sha256` ve yardımcı `_physical_audit_summary.json` (`combined_patents_sha256`, `combined_chunks_sha256`, `combined_relation_verified=True` + V1/V2 manifest zinciri) doğrulaması zorunlu kılındı. `rag_evidence_eligible` alanı eklendi; manifest uyuşmazlığında `UNVERIFIED_MANIFEST_MISMATCH` / `UNVERIFIED_LOCAL_TEXT` / `rag_evidence_eligible=False` döner. | `artifacts/PAT-0620-D01_general_v3_physical_audit_manifest.csv`, `tests/test_pat0620_d01.py` (Gate 0), `tests/test_pat0610_d01_r02.py` |
| **Gate 0B (`hupd_adapter.py`, `providers/base.py`)** | HTML Ön-Parça Daraltma & 14 Feather-Raw Notu | `.html`/`.htm` aynaları `LOCAL_HTML_SNIPPET_VERIFIED_ONLY` / `TEXT_STATUS_HTML_SNIPPET_VERIFIED` (`LIMITED_HTML_SNIPPET_VERIFIED`, `rag_evidence_eligible=False`) düzeyine daraltıldı; tam istem/açıklama sadakati veya RAG uygunluğu iddia edilmez. 14 Feather-Raw başlık farkı resmi ofis belgesi olmadan USPTO tadilatı sayılmaksızın nötr notla kaydedildi. | `src/data/catalog_sources/hupd_adapter.py`, `src/data/providers/base.py`, `tests/test_pat0620_d01.py` |
| **Harici Sağlayıcı Fizibilitesi & USPTO ODP (`uspto_odp.py`)** | Tek Minimal İzinli Harici Keşif İntegrasyonu | USPTO ODP (`api.uspto.gov`), PatentsView (20 Mart 2026 emekli -> ODP), EPO OPS, WIPO PATENTSCOPE, Lens.org, PQAI, Google Patents belgeleri incelendi. Anahtarsız aktif resmi REST API bulunmadığı doğrulandı; ücretsiz kayıtlı `USPTOOpenDataPortalProvider` (varsayılan kapalı, `user_confirmed=True` kapısı, `preview_external_query()` PII/uzunluk kesme, ardışık kilit, timeout/retry/429 backoff, `fetch_fulltext()=UNSUPPORTED`) entegre edildi. Canlı ortamda anahtar olmadığından `BLOCKED (API_KEY_REQUIRED)` dürüstçe raporlandı. | `src/data/providers/uspto_odp.py`, `artifacts/PAT-0620-D01_external_provider_status.json`, `tests/test_pat0620_d01.py` |
| **Katmanlı Arama & Coverage (`app.py`, `coverage.py`)** | Katman A/B/C Ayrımı & Çapraz Tekilleştirme | Katman A (Yerel Metadata FTS5), Katman B (Doğrulanmış Yerel Tam Metin BM25) ve Katman C (Harici USPTO ODP Metadata) birbirinden ayrıldı. `deduplicate_cross_source_results()` eşleşen yayınları skor birleştirmeden ve harici veriyi RAG kanıtı yapmadan çapraz bağlar; `CoverageReport` harici durum ve 0-eşleşmede yenilik yasağını bildirir. | `app.py`, `src/retrieval/coverage.py`, `tests/test_pat0620_d01.py`, `tests/test_app.py` |
| **PAT-0700 İnsan Etiketleme Planı** | Sıfır Değişiklikle Hazırlık Planı | `tools/labeling_app.py` (POOL_A 200 / POOL_B 680 / POOL_C 330), `0/1/2` kuralları, `readiness.py` (10 ön koşul), V3 aile belirsizliği (`3` başlık kümesi, `0` aile doğrulaması) ve `features.py` F6 sulama yanlılığı borcu planlandı. Hiçbir sahte/insan etiketi yazılmadı, ML eğitilmedi. | `docs/pat0620_d01_technical_report.md`, `artifacts/PAT-0620-D01_hash_comparison.json` |

---

## 3F. PAT-0700-D01 GÜNCELLEMESİ (HTML TUTARLILIĞI, ÇOK ALANLI HAVUZ, KÖR ARAYÜZ & DOMAIN-AGNOSTIC ML HAZIRLIĞI)

| Bulgu / Alan | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **Bölüm 01 (`bm25_engine.py`, `catalog_search.py`)** | V1/V2/V3 HTML Ayna Tutarlılığı & Eski DB Ayrımı | `_load_verification_registry()` içindeki `has_claims_expected=True` atlama açığı kapatıldı; `_is_html_mirror_record()` ile `34` V1 + `15` V2 HTML aynası tüm sürümlerde `HTML_SNIPPET_VERIFIED_ONLY` (`rag_evidence_eligible=False`) yapıldı. Etkin sayılar (`V1: 0/34`, `V2: 60/49`, `V3: 560/49`) eski SQLite statik sayısından (`575`) `CoverageReport` içinde ayrıldı. Harici sağlayıcı borçları (`count="invalid"` / beklenmeyen şema) belgelendi. | `tests/test_pat0700_d01.py`, `tests/test_pat0610_d01_r02.py` |
| **Bölüm 02–04 (`generate_general_labeling_pool.py`)** | Havuz Koruması & `220` Çiftlik Çok Alanlı Havuz (`POOL_D`) | Eski kuyruklar korundu; gerçek kullanıcı etiketlemesi başladığında sahte hata veren eski sıfır-etiket testleri düzeltildi. 7 teknik alandan `20` sorgu (`GMQ-01..20`) × `11` gerçek BM25 adayı (`HIGH_BM25`: 60, `MID_LOW_BM25`: 80, `HARD_NEGATIVE_CONTROL`: 40, `ZERO_BM25_CONTROL`: 40) = `220` dondurulmuş çift (`28` pilot, `0` etiket) üretildi. | `data/annotations/general_multidomain_queries.csv`, `artifacts/PAT-0700-D01_general_pool_manifest.csv` |
| **Bölüm 05 (`family_audit.py`, `splitting.py`)** | İhtiyatlı Aile Kümeleme & 3 Deney Protokolü | `609` patentte `49` doğrulanmış, `4` şüpheli küme (`8` yayın, `SUSPECTED_CLUSTER_UNVERIFIED`) ve `552` `UNKNOWN` ayrıldı. `splitting.py` içine Protokol A (`query`), B (`family`) ve C (`joint_query_family_split` + kilitli test sorgusu izolasyonu) eklendi. | `src/ml/family_audit.py`, `src/ml/splitting.py`, `tests/test_pat0700_d01.py` |
| **Bölüm 06 (`tools/labeling_app.py`)** | Hızlı Kör Etiketleme Arayüzü (`POOL_D`) | Varsayılan BM25 skoru/sırası/tabakası gizlendi, varsayılan seçim yok (`None`), `"Emin Değilim / Sonraya Bırak"` etiketsiz atlama, `"Kaydet & İlerle"`, HTML sınırlama uyarısı ve ilk `28` pilot filtresi eklendi. | `tests/test_pat0700_d01.py`, `tests/test_labeling.py` |
| **Bölüm 07–08 (`features.py`, `readiness.py`, `turkish_labeling_guide.md`)** | Domain-Agnostic Özellikler & Türkçe Kullanıcı Rehberi | `GeneralFeatureExtractor` (sabit `TARGET_DOMAIN_CPCS` sulama yanlılığı olmadan `query_cpc_alignment` + eğitim-katmanı `fit()`) eklendi; `readiness.py` sınıf/sorgu/alan/aile çeşitliliğini raporladı (`ML_NOT_TRAINED`). | `src/ml/features.py`, `src/ml/readiness.py`, `docs/turkish_labeling_guide.md` |

---

## 3G. PAT-0700-D01-R01 GÜNCELLEMESİ (İNSAN ETİKETLEME ÖNCESİ SON GÜVENLİK & BİLİMSEL DENETİM)

| Bulgu / Bölüm | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **Bölüm 01 (`test_pat0700_d01.py`)** | Gerçek İnsan Etiketleriyle Test Uyumluluğu | Donmuş `PAT-0700-D01_general_pool_manifest.csv` ile aktif `general_multidomain_labeling_queue.csv` ayrıldı; `0/1/2 + REVIEWED + reviewer_id + reviewed_at` geçerli insan etiketlerinde üretim testinin sahte hata vermesi kaldırıldı; sıfır etiket şartı izole fixture'lara taşındı. | `tests/test_pat0700_d01.py` (`test_r01_01`, `test_section03_04`) |
| **Bölüm 02 (`generate_general_labeling_pool.py`, `label_store.py`)** | Havuz Koruması, Fail-Closed Üretim & Kilitli Eşzamanlı Yazım | `overwrite_existing=False` varsayılan koruması, bozuk CSV/yinelenen `pair_id` reddi, seed/aday kaybında `RuntimeError`, sorgu metni değişiminde eski etiketi taşımayan `ValueError`, `.lock` + `RLock` eşzamanlı yazım kilidi, `ConcurrentUpdateError` ve `create_backup()` mikro-zamanlı yedekleme eklendi. | `tests/test_pat0700_d01.py` (`test_r01_02` A–F), `src/ml/label_store.py` |
| **Bölüm 03 (`tools/labeling_app.py`, `queries.csv`)** | Gerçek Kör Karıştırma, Standart Pasajlar & TR Yardım | `build_blind_display_order()` (SHA-256 deterministik, oturumlar arası sabit sıra), `ZERO`/`HIGH` tek tip `Belge Teknik Pasajları` görünümü, `technical_problem_tr`/`target_mechanism_tr` yardımcı alanları (AI kararı olmadan), son kayıtta da çalışan ve var olan etiketi silmeyen atlama eklendi. | `tests/test_pat0700_d01.py` (`test_r01_03`), `docs/turkish_labeling_guide.md` |
| **Bölüm 04 (`family_audit.py`)** | `VERIFIED` + `UNKNOWN` Yakın Kopya Sızıntısı | Union-Find tüm yayınlar üzerinde (`VERIFIED` + `UNKNOWN` birlikte) çalıştırıldı; eşleşenler aynı `evaluation_group_id` altında birleştirilirken `UNKNOWN` kayıtlar asla `VERIFIED` yapılmadı (`SUSPECTED_CLUSTER_UNVERIFIED`), çelişkiler loglandı (`0` drift on 220 pairs). | `tests/test_pat0700_d01.py` (`test_r01_04`), `src/ml/family_audit.py` |
| **Bölüm 05 (`create_experiment_plan.py`, `readiness.py`)** | Önceden Kilitli Bilimsel Deney Planı & 220 Çiftlik BM25 Denetimi | `7` bağımsız nihai test sorgusu (`77` çift; pilotla `0` çakışma) `13` dev sorgudan (`143` çift) etiketleme öncesi kilitlendi. Tüm `20` sorgu × `220` çift canlı BM25 ile doğrulandı; `readiness.py` pilot vs bilimsel nihai değerlendirme uygunluğunu ayırdı. | `artifacts/PAT-0700-D01-R01_experiment_plan.json`, `tests/test_pat0700_d01.py` (`test_section04_full_220`, `test_r01_05`) |
| **Bölüm 06 (`create_audit_zip.py`)** | ZIP Güvenliği & İşlenmiş Patent Metni Dışlama | Tüm `.jsonl` patent/pasaj dosyaları ve aktif kuyruklar (`labeling_queue.csv`, `general_multidomain_labeling_queue.csv`, `multidomain_labeling_queue.csv`) ZIP oluşturucudan yasak uzantı/ad olarak kesin biçimde dışlandı. | `tests/test_pat0700_d01.py` (`test_r01_06`), `scripts/create_audit_zip.py` |

---

## 3I. PAT-0700-D01-R02 GÜNCELLEMESİ (SON ETİKET GÜVENLİĞİ & ML İZOLASYON DÜZELTMESİ)

| Bulgu / Bölüm | Konu | Uygulanan Çözüm | Doğrulama Kanıtı |
|---|---|---|---|
| **Bölüm 01 (`readiness.py`)** | Test Etiketi Sızıntısı & Fail-Closed Plan Doğrulama | `assess_ml_readiness()` içinde geliştirme etiketleri ile kilitli test sorguları başlangıçta kesin ayrıldı; pilot/sınıf/CV hazırlığı yalnızca dev etiketlerine dayanır. `GENERAL_POOL_D_WITH_LOCKED_TEST` vs `V1_BASELINE_LEGACY` ayrıldı; eksik/boş/bilinmeyen `locked_test_query_ids` veya plan/manifest/test aday eksikliklerinde fail-closed reddeder. | `tests/test_pat0700_d01.py` (`test_r02_01`, 8/8 zorunlu senaryo) |
| **Bölüm 02 (`label_store.py`)** | Eksik Sütun / Yinelenen Başlık Reddi & Sub-Second Concurrency | Fiziksel olarak eksik CSV sütunları (`None` değer), fazla sütunlar, yinelenen başlıklar, REVIEWED/PENDING çelişkileri `CorruptQueueError` ile reddedilir (dosya SHA-256 değişmez). `update_label()` ve `clear_label()` mikrosaniye monotonik `reviewed_at` + `reviewer_id` + `review_notes` sürüm denetimi yapar; aktif PID kilidi yalnızca >30 sn geçti diye silinmez (`OpenProcess`/`STILL_ACTIVE`). | `tests/test_pat0700_d01.py` (`test_r02_02`), `src/ml/label_store.py` |
| **Bölüm 03 (`generate_general_labeling_pool.py`, `create_experiment_plan.py`)** | Dondurulmuş Üretim Havuzu & Kilitli Plan Koruması | Üretim `POOL_D` dosyalarının (`DEFAULT_QUEUE_PATH`, `DEFAULT_SAFE_MANIFEST_PATH`, `DEFAULT_QUERIES_PATH`, `DEFAULT_SUMMARY_PATH`) üzerine yazma/yeniden üretme ve `preserve_existing_labels=False` `PermissionError` ile tamamen engellendi; `DEFAULT_PLAN_PATH` için varsayılan koruma ve salt-okunur `verify_frozen_general_pool_integrity()` eklendi. | `tests/test_pat0700_d01.py` (`test_r02_03`) |
| **Bölüm 04 (`labeling_app.py`, `turkish_labeling_guide.md`)** | `evidence_chunk_id` Olmadan Kör Pasaj & Salt-Okunur Debug Modu | Kör modda `select_blind_passages()` yalnızca gerçek belge bölümlerinden (`BACKGROUND`/`DESCRIPTION`/`CLAIMS`) seçim yapar (`evidence_chunk_id` kullanılmaz). 700 karakter ötesi tam metin ve tüm kalan pasaj/istemler erişime açıldı; BM25 debug modu salt-okunur kilitlendi; rehbere tek Streamlit yazıcı ve pilot öncesi test sorgusuna geçmeme kuralı eklendi. | `tests/test_pat0700_d01.py` (`test_r02_04`), `docs/turkish_labeling_guide.md` |
| **Bölüm 05 (`create_audit_zip.py`)** | Emekli Anotasyon Deposu Dışlama | `data/staging/multidomain_v2/multidomain_retired_queue.csv` denetim ZIP'inden ve `INCLUDED_FILES` listesinden çıkarılarak `FORBIDDEN_NAMES` içine alındı. | `tests/test_pat0700_d01.py` (`test_r01_06`), `scripts/create_audit_zip.py` |

---

## 3J. PAT-EOD-20261201 GÜN SONU KAPANIŞI & GÜVENLİK KAPISI

| Alan | Konu | Uygulanan Çözüm ve Kanıt | Doğrulama |
|---|---|---|---|
| **Readiness Güvenilir Plan & 220-Çift Bütünlüğü (`readiness.py`)** | Takas Edilmiş Plan & Eksik Dev Adayı Kapatması | `_verify_frozen_general_plan_and_manifest()` güvenilir sabit SHA-256 (`863604...` plan, `802e8a...` manifest, `c21488...` sorgular), dev/test küme bütünlüğü ve `220` adayın tamamının üyelik/kimlik kontrolünü zorunlu kılar; bozuk/eksik planda eğitim hazırlığı da (`frozen_plan_and_pool_integrity`) fail-closed engellenir. | `tests/test_pat0700_d01.py` (`test_eod_01`) |
| **500 `hupd_raw` Fiziksel SHA-256 Kanıtı** | R01 vs R02 Toplu Digest Açıklaması | Tüm `500/500` ham HUPD JSON dosyası hem `PAT-0610-D01-R02` hem `PAT-0620-D01` fiziksel manifestleriyle bayt-bayt eşleşti (`0` dosya değişikliği); fark yalnızca toplu digest hesaplama yönteminden kaynaklanmıştır. | `artifacts/PAT-EOD-20261201_hash_comparison.json` |
| **Dokümantasyon & Handoff** | `README.md`, `PROJECT_STATUS_LEDGER.md`, `NEXT_SESSION_HANDOFF.md` | Güncel mimari (Katman A/B/C), katalog vs tam metin farkı, kurulum/etiketleme komutları ve `28` pilot adayla sonraki oturum devir planı güncellendi. | `README.md`, `docs/NEXT_SESSION_HANDOFF.md` |
| **GitHub Güvenlik & Görünürlük Kapısı** | `PUBLIC` Uzak Depo Push Blokajı | `gh repo view` sorgusu uzak deponun `PUBLIC` (`isPrivate: false`) olduğunu doğruladı; `PAT-EOD-20261201` Bölüm 07 ve `GEMINI.md` Kalıcı Kural 7/8 uyarınca güvenli yerel commit alındı ancak `PUSH_BLOCKED_REPOSITORY_NOT_PRIVATE` nedeniyle push durduruldu. | `docs/daily/PAT-EOD-20261201_report.md` |

---

## 3K. PAT-EOD-20261201-PUSH (2026-12-01 KULLANICI KARARI: PUBLIC REPO POLİTİKASI)

* **Kullanıcı Kararı (2026-12-01):** Proje sahibi repository'nin `PUBLIC` olarak kalmasını açıkça onaylamış, önceki `PRIVATE` zorunluluğu kaldırılmıştır.
* **Güncellenen Kural & Temiz Yayın (`PAT-EOD-20261201-PUSH-R01`):** `GEMINI.md`, `README.md`, `NEXT_SESSION_HANDOFF.md`, `DATA_RESTORE.md`, `turkish_labeling_guide.md`, `labeling_user_guide.md` ve `backup_corpus_data.py` `PUBLIC` yayın politikasına göre göreceli yollarla temizlenmiştir. Eski gönderilmemiş commitler yerel `backup/eod-20261201-before-public-cleanup` ve `main` dalında korunur; GitHub `origin/main` üzerine yalnızca `origin/main` tabanlı temiz PUBLIC commit gönderilir.

---

## 3H. PROJE MODÜL DURUM MATRİSİ (00–09)

| Modül / Faz | Kapsam | Güncel Durum (`PAT-EOD-20261201`) |
|---|---|---|
| **00 — Proje Çekirdeği & Yönetişim** | `GEMINI.md`, yerel mimari, `$0.00` maliyet | **TAMAMLANDI / AKTİF** |
| **01 — Baseline V1 Korpus & Kuyruk** | 34 HTML patent (`HTML_SNIPPET_VERIFIED_ONLY`), 680/200 kuyruk | **DONDURULMUŞ / HTML SINIRLI (`0` RAG)** |
| **02 — Çok Alanlı V2 & V3 Genişleme** | `60` V2 HUPD + `500` V3 HUPD (`560` RAG uygun, `49` HTML sınırlı) | **DOĞRULANDI (`560` HUPD + `49` HTML)** |
| **03 — Genel Metadata Kataloğu** | `patent_catalog.sqlite` (`26,857` kayıt, FTS5, `p95 < 100 ms`) | **AKTİF (Eski DB statik 575 vs runtime 560 ayrık)** |
| **04 — Kaynak Güvenilirliği (Gate 0)** | Pasaj + özet + tüm sürümlerde HTML daraltma tutarlı | **KAPATILDI (`fail-closed`)** |
| **05 — Arama & 3 Katmanlı UI (`app.py`)** | Katman A (`BROAD_DISCOVERY`), Katman B (`TECHNICAL_EVIDENCE`), Katman C (Kapalı) | **AKTİF (Skor birleştirme yok)** |
| **06 — İzinli Harici Keşif** | `USPTOOpenDataPortalProvider` (`api.uspto.gov`) | **KAPALI / BLOKLU (`API_KEY_REQUIRED`, teknik borç kayıtlı)** |
| **07 — İnsan Etiketleme & ML Veri Hazırlığı** | `POOL_D` (`220` çift / `28` pilot), kör UI, domain-agnostic özellikler & 3 split | **KULLANICI ETİKETLEMESİNE HAZIR (`0` etiket / `ML_NOT_TRAINED`)** |
| **08 — RAG & Patent Taslak Üretimi** | Kaynaklı pasajlarla (`rag_evidence_eligible=True`) taslak üretimi | **HENÜZ BAŞLANMADI (GELECEK AŞAMA)** |
| **09 — Bilimsel Değerlendirme** | BM25 vs ML, Salt LLM vs RAG | **HENÜZ BAŞLANMADI (GELECEK AŞAMA)** |

---

## 4. BİLİMSEL VE YASAL UYARI
Bu projenin resmi bir patent ofisi (TÜRKPATENT, USPTO, EPO) incelemesi yerine geçmediği ve tescil/yenilik garantisi vermediği `CoverageReport` sözleşmesiyle her sorgu sonucunda şeffafça sunulmaktadır.
