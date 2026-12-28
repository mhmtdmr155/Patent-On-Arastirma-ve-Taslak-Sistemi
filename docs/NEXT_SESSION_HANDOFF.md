# SONRAKİ OTURUM DEVİR TESLİM BELGESİ (`NEXT_SESSION_HANDOFF.md`)

**Tarih:** 2026-12-28 (`PAT-0800-D01-R14` — Temiz İndirme Güvenlik Kapanışı, Deterministik Doğrulama)
**Proje Sahibi:** Mehmet Demir (KSÜ Bilgisayar Mühendisliği Bölümü)
**Hedef Uzak Depo:** `mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` (`PUBLIC`, `publish/public-main -> origin/main`)
**Son Doğrulanan Uzak Commit SHA:** `19f5887d89cdf03f3e352c847d0c2f73d0d83442`

---

## 1. Projenin Güncel Amacı
Kullanıcının CPC A–H teknik sınıflarından getirdiği herhangi bir teknik buluş fikri için **tamamen yerel öncelikli (local-first) ve sıfır maliyetli** olarak:
1. Geniş metadata kataloğunda (`patent_catalog.sqlite`) ve doğrulanmış yerel tam metin korpusunda (`GENERAL_V3`) ön araştırma yapmak,
2. Kapsam sınırlarını `CoverageReport` sözleşmesiyle dürüstçe raporlamak (`0` yanlış yenilik iddiası),
3. İnsan etiketli bilimsel veri seti (`POOL_D`) ve açıkça ayrılmış deneysel AI ön-etiketleme dalıyla özgün ML yeniden sıralayıcı (reranker) geliştirmek ve doğrulanmış pasajlara dayalı RAG patent ön taslağı üretmektir.

---

## 2. Tamamlanan Görevler Özeti (`PAT-0700` – `PAT-0700-D05-R01`)
*   **`PAT-0700-D01 / R01 / R02`:** HTML ayna daraltma tutarlılığı, `220` çiftlik çok alanlı `POOL_D` havuzu (`143` dev / `77` kilitli final test, `28` pilot), kör etiketleme UI (`tools/labeling_app.py`), `GeneralFeatureExtractor`, `family_audit.py`, `Protocol A/B/C` ve dondurulmuş deney planı tamamlandı.
*   **`PAT-EOD-20261201-PUSH-R01`:** Kullanıcı kararıyla repository `PUBLIC` olarak tutularak `origin/main` tabanlı temiz yayın dalı (`publish/public-main`) oluşturuldu ve gönderildi (`backup/eod-20261201-before-public-cleanup` ve eski yerel `main` yerelde korundu).
*   **`PAT-0700-D02`:** Bağlam devri, veri/manifest bütünlük kontrolü ve `PILOT_SESSION_01` hazırlığı doğrulandı (`PILOT_READY`).
*   **`PAT-0700-D03` & `PAT-0700-D03-R01`:** İlk `28` pilot aday için iki geçişli `AI_MODEL` ön-etiketlemesi ve kalite/şema/kanıt/checkpoint/körleme iyileştirmeleri tamamlandı (`0=21, 1=4, 2=3`).
*   **`PAT-0700-D04`:** Gate-0 kapanışı sonrası kalan `115` geliştirme adayı iki geçişle incelenip `28` R01 pilotuyla birleştirildi -> **`143` benzersiz geliştirme çifti** (`826/826` kanıt kontrolü `PASS`, `GMQ-01_US9804113B2` pilot resolution uygulandı, `77` kilitli test dokunulmadı).
*   **`PAT-ACADEMIC-VIZE-001` & `PAT-GIT-PUSH-20261211`:** Vize raporu kaynak paketi oluşturuldu; güvenli 6 belge/rapor `19f5887d89cdf03f3e352c847d0c2f73d0d83442` commit'iyle `origin/main` dalına gönderildi.
*   **`PAT-0700-D05`:** ML öncesi tam durum ve hazırlık denetimi yapıldı (`REMEDIATION_REQUIRED`: eksik ML/metrik kodu, `0` insan etiketi, izole AI yükleyici eksikliği, `test_t24` timeout, `D04`/`R01` `sys.modules` çakışması ve belge senkronizasyon farkları).
*   **`PAT-0700-D05-R01`:** `test_t24`/`test_t25` soğuk başlangıç `AppTest` zaman aşımı `15.0s` olarak düzeltildi; `scripts/run_isolated_regression.py` subprocess izolatörü eklendi; belgeler senkronize edildi (`REMEDIATION_PASSED`).
*   **`PAT-0710-AI-D01`:** İzole `AI_EXPERIMENTAL_ONLY` yükleyici, etiketsiz özellik hattı, IR metrikleri, `LODO`/`Strict LODO`, 6 ikili + 2 çok sınıflı + 3 baseline ve 17 dual PNG+SVG grafik tamamlandı (`459/459` test `PASS`).
*   **`PAT-0710-AI-D01-R01`:** ChatGPT denetim bulguları (`A–E`) giderildi; ortak `extract_canonical_features()` + `rank_tie_break_key()` ile uçtan uca parity (`117` çift `0.0` feature diff, `0` rank uyumsuzluğu), executable-free `SAFE_LINEAR_JSON_V1` (`0.0` sklearn diff), serbest sorgu CPC `V1–V5`, `Top-10/20/50` gerçek BM25 kapsama, TR/EN proxy, `GMQ-10` LOO (`+0.034260`) + bootstrap 95% GA, `37` kör öncelikli insan doğrulama paketi ve `PAT-0800-D01` RAG uygulama planı tamamlandı (`466/466` test `PASS`, `22/22` hash `MATCH`). **`ML_ROBUSTNESS_VALIDATED_AWAITING_AUDIT`**.
*   **`PAT-0800-D01`:** Ortak deterministik `src/ml/prf_cpc.py` (`PYTHONHASHSEED` sabit, `117` çift fail-closed auto-PRF parity `PASS`), sabitlenmiş SHA-256 + `BM25_FALLBACK`, uçtan uca `src/drafting/` paketi (`language`, `schemas`, `evidence_builder`, `llm_provider`, `verifier`, `pipeline`, `benchmark`), opsiyonel feature-flagged Streamlit RAG arayüzü (`src/ui/rag_draft_view.py`), `14` yeni bağımsız senaryo gerçek retrieval/TR-EN testi (`0` HTML, ort. TR/EN örtüşme `0.3095`) ve `docs/RAG_ARCHITECTURE_AND_USAGE.md` tamamlandı (`RAG_INFRA_READY_LLM_PENDING`).
*   **`PAT-0800-D01-R01`:** Resmi `Ollama v0.40.25` loopback üzerine kuruldu ve `qwen2.5:3b-instruct` ile ChatGPT bulguları A–F kapatıldı; `T1–T6` Türkçe arama testinde `UNSEEN_7` Top-10 örtüşme `T1=0.3143` → `T6=0.5714` ölçüldü; `42/42` `A/B/C` koşusu ve `6` ekran görüntüsü tamamlandı (`REAL_RAG_COMPARATIVE_EXPERIMENT_COMPLETED_AWAITING_AUDIT`).
*   **`PAT-0800-D01-R02`:** R01 sulama/kulak sensörü kontaminasyonu kalıcı regresyon fixture'ı yapıldı; alan-bağımsız ilgililik filtresi (`evidence_relevance.py`), `UserDisclosureRegistry` (`fact_registry.py`), `evidence_id` enum + metadata hydration (`citation_hydrator.py`), izole modüler Aşama A–F (`modular_pipeline.py`), 7 alanlı kontaminasyon/dil karışması doğrulayıcısı (`contamination_detector.py`), ortak TR/EN API, 10-alanlı fail-closed checkpoint & gerçekten kör paket (`experiment_checkpoint.py`), `app.py` güvenli export kapısı ve gerçek canlı E2E test tamamlandı (`MODEL_UPGRADE_RECOMMENDED`).
*   **`PAT-0800-D01-R03` *(Durum Düzeltildi — Bulgu A)*:** R02 denetim bulgularının tamamı (`A–H`) doğrulandı; `R0–R4` + RRF, `.isascii()` kaldırma, `UC-xx`, `MODULAR_V5_D1D2` ve `qwen2.5:7b-instruct` yükseltmesi tamamlandı. Stage 4 (`FROZEN_R03_14`, `7B`, `R1`): `A=14/14`, `B=10/14`, `C=11/14`. **ChatGPT denetim düzeltmesi (orijinal R03 dosyaları değiştirilmeden):** `>= 12/14` hedefi kaçırıldığı için doğru durum **`RAG_PARTIALLY_IMPROVED_REMEDIATION_REQUIRED + LOCAL_HARDWARE_LIMITATION`** olarak kaydedilmiştir.
*   **`PAT-0800-D01-R04`:** `9/9` ChatGPT bulgusu (`A–I`) `CONFIRMED`; `31/31` korunan dosya `0` sapma. Yapısal yerel-cümle `UC-xx` doğrulayıcı (`constraint_verifier.py` + hard export block), deterministik `quote_span_id` + `(start_char, end_char)` hidrasyonu (`citation_hydrator.py`, `minItems: 1`), tüm-patent yokluk aşımı engeli (`WHOLE_PATENT_ABSENCE_OVERCLAIM`), alan-bağımsız ilgililik V2 + pasaj düzeyi filtre (`US20160196758A1` canlı sulamadan elendi), sınırlı terminoloji düzeltici (`draft_polisher.py`), kanonik `R04F_14`, `Kaliteli Mod — 7B` / `Hızlı Mod — 3B` + gerçek `st.status`, **Finding I `8/8`**, **Finding H UTF-8**, GATE-8 kör formları (`form1=28`, `form2=12`). **`R04F_14`:** `A=12/14`, `B=3/14`, `C=0/14` (`RAG_REMEDIATION_REQUIRED`).
*   **`PAT-0800-D01-R05`:** `5/5` ChatGPT R04 bulgusu (`A–E`) `CONFIRMED`; `33/33` korunan dosya `0` sapma. İnce-taneli büyüklük ayrımı (`soil_moisture_tension != atmospheric_pressure`), çapraz-istem çelişki engeli, `structured_r05=True` Stage B (serbest yokluk iddiası kaldırıldı, pasaj-kapsamlı deterministik TR/EN şablon), `FOOD_PREPARATION_KITCHEN` dışlama, `maxLength` `280→1200`, `TRUNCATED_OR_INCOMPLETE_TEXT`, `NON_TARGET_SCRIPT_CONTAMINATION`, `USER_FEATURE_COVERAGE_INCOMPLETE`, `CLAIM_MECHANISM_CONTRADICTION` ve tek sınırlı onarım (`STAGE_C/D1/D2_REPAIR`) tamamlandı. **Tek seferlik `R05F_14` (`42` koşu, `7B`):** **`B_BM25_RAG_7B = 10/14`** (`init=7, rep=7/3`, **`cit=32/32 %100`, `q=17/17 %100`, `clean_uc=30/30`, `abs=0`, `trunc=0`, `phantom=0`, `html=0`, `crit_clean=0`, `uf=1.0`**), `A=8/14` (atıfsız), `C=8/14` (`cit=29/29 %100`, `q=15/15 %100`, `abs=0`, `trunc=0`). **`18/18` yeniden hesaplanabilir LLM çağrı hash `MATCH`**. **Canlı `app.py` E2E (`PARTIAL`):** `6/6` benzersiz görüntü, **gerçek TR temiz export doğrulandı** (`live_tr_patent_draft_preliminary.json/.md`, `uc=2/2`, `uf=1.0`, `cit=2/2`, `US20160196758A1` dışlandı), `blocked_hidden=True`; EN selectbox tıklaması `tr`'de kaldığından EN çıktısı güvenlik kapısıyla haklı olarak engellendi. **GATE-6 kör formlar:** `form1=28` (paketli), `form2=12` (kısmi kör + `N/A`, `0` insan etiketi). **Nihai Durum:** `B=10/14 < 12/14` nedeniyle **`RAG_REMEDIATION_REQUIRED + LOCAL_HARDWARE_LIMITATION + HUMAN_EXPERT_REVIEW_PENDING`**. Üretim ML **`ML_NOT_TRAINED / NOT_READY`**, insan etiketi **`0`**, `77` kilitli final test dokunulmadı.
*   **`PAT-0800-D01-R06`:** Hızlı hedefli düzeltmeler (`42` koşuluk `R05F_14` tekrarlanmadı; tarihsel oranlar `A=8/14`, `B=10/14`, `C=8/14` değişmedi; `35/35` korunan dosya `0` sapma). `src/ui/rag_draft_view.py` UI dil radyo ↔ çıktı dili senkronizasyonu; `contamination_detector.py` + `verifier.py` bileşen rolü dil karışması kontrolü; `modular_pipeline.py` alan-bağımsız Türkçe rol istemi; `constraint_verifier.py` `<sayı><birim> (and|ve)` bölmesi (`4/4` hedefli `7B`, `9/9` hash `MATCH`).
*   **`PAT-0800-D01-R08`:** **`39/39` korunan dosya `0` sapma**, Codex bulguları yeniden üretildi. **`R07F_14` görülmüş regresyon (`B_BM25_RAG_7B`, `7B`, `timeout_sec=360.0`, Attempt 1: 4 kesilmiş koşu arşivli):** mekanik `10/14` (`TR=7/7`, `EN=3/7`), birleşik JSON+MD `9/14`, `cit=28/28`, `q=14/14`. Canlı E2E `2/6` (`TR->TR` `kullanıcıın` ve `FLOW 6` çelişki temiz export'a sızdı).
*   **`PAT-0800-D01-R09` (Tarihsel Baz — Korundu):** **`41/41` korunan dosya `0` sapma**, **`7/7` Codex R08 bulgusu `CONFIRMED`**. Tek otoritatif `evaluate_clean_export_gate()` + yapısal `audit_rendered_markdown()`, daraltılmış Stage B Türkçe yazım düzelticisi, yönlü `UC-xx` / `UR-xx`, `translate_structured_invention_en_to_tr()`, `scripts/scan_secrets.py` (`exit 1/0`) ve fail-closed gate checks. **Deneme 2:** **`596/596` regresyon**, canlı 6-akış E2E **`5/6`** (`clean_leak=False`), **`R07F_14` görülmüş regresyon `12/14` (%85,71; `EN=7/7`, `TR=5/7`; `cit=28/28`, `q=14/14`, `uc=42/42`, `25/25` hash `MATCH`)**, `13/13` final kapı `PASS`.
*   **`PAT-0800-D01-R10` (Tarihsel Hedefli Ölçüm — Korundu):** **`43/43` korunan dosya `0` sapma**, **`7/7` Codex R10 bulgusu `CONFIRMED`**. `relation_verifier.py` ortak aktör+eylem+alıcı+yön+koşul (`ACTOR_SUBSTITUTION`/`RECIPIENT_SUBSTITUTION` → **`ERROR`**, exact span, `f3` `claim=1` `'beslenerek'` eskalasyonu, en sıkı bileşen kümesi, TR SOV konum/araç/ortaç ve `-da/-de/-nda/-nde` eki süzgeci); `contamination_detector.py` (`senzörlerde*`, `probusunu*`, `vanağının*`, `nemiye`); `draft_polisher.py` (yalnızca kesin yazımlar); `modular_pipeline.py` (`MODULAR_V10_R10`). **Deneme 2 (`5d51586d...`):** **`4/4 PASS`**, `7/7` çağrı hash `MATCH`. **İzole regresyon:** **`605/605 PASS` (`4/4` grup)**; **`12/12` final kapı `PASS`**.
*   **`PAT-0800-D01-R11` (Tarihsel Ölçüm — Korundu):** **`45/45` korunan dosya `0` sapma**, `6/6` Codex R11 bulgusu `CONFIRMED`. **İzole regresyon:** **`612/612 PASS`**, `12/12` final kapı `PASS`. Deneme 3 `T1`/`T2` temiz, `T3` `-diği` ortaç muhafazakâr yanlış pozitif nedeniyle `NOT_READY_REMEDIATION_REQUIRED`.
*   **`PAT-0800-D01-R12` (Tarihsel Ölçüm — Flow 1 Kapısında Durduruldu):** **`47/47` korunan dosya `0` sapma**, `2/2` başlangıç bulgusu `CONFIRMED`. **İzole regresyon `618/618 PASS`**. Chrome canlı **Flow 1 (`TR→TR`, `381.32s`)** **`ok=False`** (`"barometrik sensör ile beslenir"` İstem 2 hatası engellendi; `11/11` durdurulmuş kapı `PASS`).
*   **`PAT-0800-D01-R13` (Tarihsel Ölçüm — Flow 1 Kapısında Durduruldu):** **`49/49` korunan dosya `0` sapma**, `4/4` başlangıç bulgusu `CONFIRMED`. **İzole regresyon `623/623 PASS`**. Chrome canlı **Flow 1 (`TR→TR`, `298.0s`)** **`ok=False`** (`role_errs=1` + İstem 2 ters yön/nicelik `SKIP` sızıntısı; `9/9` durdurulmuş kapı `PASS`).
*   **`PAT-0800-D01-R14` (bu güncelleme — Deterministik Temiz İndirme Güvenlik Kapanışı):** **`51/51` korunan dosya `0` sapma**, **`modular_pipeline.py` byte-değişmez** (prompt/7B/final matrisi kapsam dışı), `4/4` başlangıç bulgusu `CONFIRMED`. `fact_registry.py` (`registry_from_dict()`), `relation_verifier.py` (`_is_full_component_surface`, çözülemeyen TR/EN edilgen alıcılarda `UNRESOLVED_PARTICIPANT`, EN `", and <X> is <participle> by"` koordinasyon sınırı, `audit_component_role_directions()` dict desteği), `verifier.py` (`COMPONENT_ROLE_DIRECTION_CONFUSION` `ERROR`, `evaluate_clean_export_gate(..., fact_registry=...)`, `audit_clean_export_leak()`), `rag_draft_view.py` (`fact_registry` ortak kapıya iletildi), `capture_pat0800_r14_live_app_e2e.py` (sızıntı sayacı güncellendi). **`r06–r14` `77/77 PASS`**, Streamlit `AppTest` gerçek kayıtlı R13 temiz indirmesinde **iki temiz indirmeyi kapattı, iki uyarılı indirmeyi açtı**, **`R13 Flow1` → `verify=False, gate=False, leak=True, role_hits=1, claim_errs=1`**, `R09 clean=11/14` (`R07F-S02-TR` gerçek Bölüm 3 ters rol hatası; tarihsel R09 `12/14` ve `5/6` korundu), **`629/629` izole regresyon (`4/4` grup)**, **`10/10` R14 kapı `PASS`**. `0` gerçek 7B çağrısı, `USPTO ODP = API_KEY_REQUIRED`, üretim ML `ML_NOT_TRAINED / NOT_READY`, insan etiketi `0`, `77` kilitli final test dokunulmadı.

---

## 3. Güncel Veri ve Korpus Sayıları
*   **Baseline V1 (Dondurulmuş):** `34` patent (`34` `HTML_SNIPPET_VERIFIED_ONLY`, `0` RAG uygun), `1.504` pasaj, `20` sorgu, `680` kuyruk (`200` alt görünüm).
*   **Multidomain V2 Preview:** `109` patent (`60` HUPD doğrulanmış + `49` HTML), `5.438` pasaj, `330` kuyruk (`68` emekli kuyruk ayrı).
*   **General V3 Combined:** **`609` patent** (`560` HUPD `CLAIMS_AND_DESCRIPTION_VERIFIED` + `49` HTML `HTML_SNIPPET_VERIFIED_ONLY`), **`37.506` pasaj**.
*   **Genel Metadata Kataloğu:** `data/catalog/patent_catalog.sqlite` — **`26.857` kayıt** (SQLite FTS5; eski statik `575` vs çalışma zamanı etkin `560` ayrı).
*   **Dondurulmuş `POOL_D` Havuzu:** **`220` çift** (`20` sorgu × `11` aday, `7` alan, `177` benzersiz patent, `173` değerlendirme grubu; **`143` dev** + **`77` kilitli final test — dokunulmadı**).
*   **Deneysel AI Geliştirme Etiketleri (`PAT-0700-D04_dev_combined_143.jsonl`):** **`143` çift** (`annotation_source=AI_MODEL`, `human_verified=false`; dağılım: `0=110 (%76.9)`, `1=25 (%17.5)`, `2=8 (%5.6)`, `ABSTAIN=0`; `30` `HIGH_REVIEW_REQUIRED`; `33` `HTML_SNIPPET_VERIFIED_ONLY`).
*   **Gerçek İnsan Etiketi Sayısı:** **`0`** (insan etiketleme kuyruğu tamamen boştur).
*   **ML Eğitim Durumu:** **Üretim: `ML_NOT_TRAINED / NOT_READY`** (`models/` dizini yoktur) | **Deneysel (`data/staging/ml_experiments/PAT-0710-AI-D01/`): `AI_EXPERIMENT_TRAINED` (`AI_EXPERIMENTAL_ONLY`)**.

---

## 4. Çift Dilli (TR/EN) Destek Mevcut Eksikleri
*   **Mevcut:** İngilizce BM25/tokenizasyon çalışır durumda; `app.py` ve `tools/labeling_app.py` yalnızca Türkçe arayüz metinleri içerir; `catalog_search.py` içinde `44` terimlik `TURKISH_TECHNICAL_GLOSSARY` ve `16` stopword vardır.
*   **Eksik (Henüz Uygulanmadı):** `app.py` TR/EN dil seçici yoktur; `src/ml/features.py` içinde Türkçe normalizasyon yoktur; TR/EN sorgu sıralama kıyası yapılmamıştır; TR/EN RAG patent taslağı (`src/drafting/`) henüz geliştirilmemiştir.

---

## 5. Korunan Manifestlerin ve Planların SHA-256 Hashleri
*   `artifacts/PAT-0700-D01-R01_experiment_plan.json` : `86360474fb2215df8db8612a4833cd48ca6c9e6ea6e7c219e321929546393c73`
*   `artifacts/PAT-0700-D01_general_pool_manifest.csv`   : `802e8a4cc9495bc99f73eb6819adc3b3199fab6d0fbae927c4cb667e3aaa2b55`
*   `data/annotations/general_multidomain_queries.csv`  : `c21488f47d40c2575c1248cc3c5fd7fcb079670998c796c05310dd77cc835986`
*   `data/processed/patents.jsonl`                      : `e0a8c15ef271d729fb0034ac5a78622ef0c6f2586af5f7ee07093757d9cfcb83`
*   `data/processed/chunks.jsonl`                       : `0ec04cd24991fa7f8106ecb37e3f1948479ac3e5855004b0fac9a6dc3c774747`
*   `data/annotations/labeling_queue.csv`               : `a155daf62a82a3d597f19382f9d91749e94e6d405fb14bee06f0902f12dfc4c6`

---

## 6. Sonraki Görev (`PAT-0710-AI-D01`) Zorunlu ML Güvenlik Kabul Kriterleri (Henüz Uygulanmadı — ChatGPT Kararları)

> Aşağıdaki maddeler **uygulanmış özellikler değildir**; `PAT-0710-AI-D01` görevi ChatGPT tarafından onaylandığında uygulanacak **zorunlu kabul kriterleridir**.

### A. Etiketlerden Bağımsız Öznitelik Çıkarımı
*   AI annotation kayıtlarından gelen `evidence_chunk_id`, kanıt alıntısı, gerekçe, güven düzeyi, `review_status` ve etiket bilgileri **model özniteliği veya pasaj seçiminde kesinlikle kullanılmayacaktır**.
*   `best_passage_text` yalnızca sorgu ve bağımsız retrieval algoritması üzerinden belirlenecektir.
*   Etiketleme verilerindeki kanıt pasajlarını doğrudan model girdisine dönüştürmek yasaktır.

### B. Eğitim ve Değerlendirme İzolasyonu
*   Öznitelik dönüşümleri her fold içinde **yalnızca eğitim örnekleri (`train_idx`) üzerinde** fit edilecektir.
*   Patent ailesi (`evaluation_group_id`) ve sorgu grubu (`query_id`) sızıntısı her fold için programatik olarak kontrol edilecektir.
*   Protocol A, Protocol B ve Protocol C sonuçları birbirinden **ayrı yorumlanacaktır** (varsa `LODO` da ayrı raporlanacaktır).
*   Sorgunun eksik adayları üzerinde hesaplanan metrikler, tam sorgu değerlendirmesi gibi sunulmayacaktır.
*   BM25 ve ML modelleri **tam olarak aynı değerlendirme adayları üzerinde** karşılaştırılacaktır.
*   Protocol C'nin 2B çapraz sınır dışlama kuralları korunacaktır.
*   `77` kilitli final test adayı (`GMQ-03, GMQ-06, GMQ-09, GMQ-12, GMQ-15, GMQ-18, GMQ-20`) kesinlikle açılmayacaktır.

### C. AI ve İnsan Referansı Ayrımı
*   `AI_EXPERIMENTAL_ONLY` deneyleri insan etiketleme kuyruğundan (`general_multidomain_labeling_queue.csv`) ve insan readiness kapısından (`src/ml/readiness.py`) tamamen bağımsız olacaktır.
*   AI etiketleri üzerinden alınan performans **insan uzman referansına karşı doğrulanmış başarı olarak sunulmayacaktır**; her raporda deneysel `AI_MODEL` gözetimi sınırlaması açıkça yazılacaktır.

---

## 7. Açık Teknik Borçlar
1.  **Harici USPTO ODP Anahtarı (`API_KEY_REQUIRED`):** Canlı ortamda anahtar olmadığından Katman C keşif sağlayıcısı kapalıdır.
2.  **Eski SQLite Statik Sayım (`575` vs `560`):** `patent_catalog.sqlite` yeniden inşa edildiğinde güncellenebilir; çalışma zamanında `CoverageReport` doğru `560` sayısını raporlar.
3.  **Protocol C 2B Sınır Kaybı:** Kilitli `13 dev / 7 test` ayrımında katı aile-sorgu ayrıklığı `44` çifti düşürür (`121 dev / 55 kilitli test`).
4.  **ML & Sıralama Metrik Modülleri Eksik:** `src/ml/metrics.py` (`P@K`, `nDCG@K`, `MAP@K`, `MRR`), `LODO` (`LeaveOneGroupOut`), izole `AI_EXPERIMENTAL_ONLY` yükleyicisi ve model eğitim hattı henüz yazılmamıştır (`PAT-0710-AI-D01` kapsamında).
5.  **İnsan Referans Eksikliği:** `0` gerçek insan etiketi nedeniyle `30` `HIGH_REVIEW_REQUIRED` adayın öncelikli insan doğrulaması önerilmektedir.
6.  **Staging Test İzolasyonu:** `D03-R01` ve `D04` orijinal dosyaları değiştirilmediği için doğrudan aynı `pytest` sürecinde toplanmamalı; `scripts/run_isolated_regression.py` ile bağımsız subprocess süreçlerinde çalıştırılmalıdır.

---

## 8. Sonraki Oturumun İlk Görevi
*   **Bekleyen Adım:** `PAT-0800-D01-R12_AUDIT.zip` ve `PAT-0800-D01-R12_report.md` için **Codex bağımsız denetim incelemesi** (Bölüm 1 `618/618 PASS` + `R11-T3` temizlendi; Bölüm 2 Flow 1 `TR→TR` canlı Chrome doğrulamasında İstem 2 gerçek `'barometrik sensör ile beslenir'` hatası nedeniyle kapıda durduruldu, `11/11` durdurulmuş kapı `PASS`; R09 `12/14`, `5/6` tarihsel baz korundu).
*   **Final Kabulüne Kalan İşler:** (1) `qwen2.5:7b-instruct` modelinin İstem 2'de tekrarlayan `"barometrik sensör ile beslenir"` (`UF-02→UF-01`) hatasını önlemek için Stage D2 ilk üretim ve onarım isteminde yönlü TR `besler`/`beslenir` kuralını sertleştirmek (artı `Section 3` bileşen rollerinde `"merkezine beslenir"` ve `<SOH>`/`<EOH>` alıntı hijyeni notu); (2) Yeni kilit altında Flow 1 `TR→TR` geçerse kalan 5 canlı akış ve tek seferlik 14 koşuluk `B` matrisi (`>=12/14 B`, `6/6` canlı, `%100` atıf/alıntı, `0` kritik sızıntı); (3) `USPTO_ODP_API_KEY` temini sonrası canlı ODP testi (`API_KEY_REQUIRED`); (4) Gerçek insan uzman değerlendirmesi (`0` gerçek insan etiketi) ve yetkili dondurulmuş protokol altında `77` kilitli final test yürütmesi.

---

## 9. Kesinlikle Yapılmaması Gereken İşlemler
*   **Sentetik veya otomatik insan etiketi üretmek; AI etiketlerini insan etiketi olarak kaydetmek.**
*   **`77` kilitli final test adayını açmak veya değerlendirmeye dahil etmek.**
*   **ChatGPT onayı olmadan `PAT-0710-AI-D01` eğitimine başlamak.**
*   **Üretimdeki `POOL_D`, `V1` (`34` / `680`), `GENERAL_V3` veya önceki `AUDIT.zip` dosyalarını değiştirmek.**
*   **Ücretli bulut servisleri (BigQuery, GCS, Dataproc vb.) kullanmak.**
*   **`git push --force`, `git reset --hard`, `git clean -fd` çalıştırmak, eski `main`/`backup` dallarını göndermek veya repo görünürlüğünü tek taraflı değiştirmek.**
