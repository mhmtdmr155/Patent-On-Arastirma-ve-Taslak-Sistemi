# PAT-0700-D03-R01 — Pilot Etiketleme Kalite ve Bütünlük Düzeltmeleri Teknik Raporu

- **Görev Kodu:** `PAT-0700-D03-R01`
- **Görev Adı:** Pilot Etiketleme Kalite ve Bütünlük Düzeltmeleri (`PAT-0700-D03` Koşullu Onay Bulgularının İyileştirilmesi)
- **Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi
- **Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği)
- **Denetçi ve Koordinatör:** ChatGPT
- **Uygulayıcı:** Google Antigravity (`Gemini 4 Hydrogen Medium`, tekil bağımsız ajan)
- **Durum:** **`AI_PILOT_REMEDIATED_AWAITING_AUDIT`**
- **Tarih (UTC):** 2026-12-06

---

## 0. Yönetici Özeti ve Değişmezlik Güvencesi

`PAT-0700-D03` teslimatı üzerindeki 6 bağımsız ChatGPT denetim bulgusunun tamamı (`BULGU 01` – `BULGU 06`), orijinal `PAT-0700-D03` dosyalarına dokunulmadan izole `data/staging/ai_annotation/PAT-0700-D03-R01/` (gitignored) dizininde giderilmiştir.

- **Orijinal `PAT-0700-D03` Dosyaları:** `27+` orijinal dosya + `docs/daily/PAT-0700-D03_report.md` (`_d03_original_hashes.json`) bayt boyutu ve SHA-256 özetleriyle **%100 değiştirilmeden korunmuştur**.
- **13 Temel Değişmez Dosya:** Deney planı (`artifacts/PAT-0700-D01-R01_experiment_plan.json`), dondurulmuş havuz manifesti (`artifacts/PAT-0700-D01_general_pool_manifest.csv`), sorgular, insan kuyruğu (`data/annotations/general_multidomain_labeling_queue.csv`: **`0` insan etiketi**), ham V3 patent/pasaj korpusu **%100 değişmemiştir**.
- **Bilimsel ve Kapsam Sınırları:**
  - `annotation_source = "AI_MODEL"`, `human_verified = false`.
  - `models/`: **`ML_NOT_TRAINED`**, sentetik insan etiketi üretilmemiştir.
  - Kalan `115` dev adayı etiketlenmemiş, `77` kilitli nihai test adayına (`GMQ-03, GMQ-06, GMQ-09, GMQ-12, GMQ-15, GMQ-18, GMQ-20`) dokunulmamıştır.
  - Git commit/push yapılmamıştır (`GEMINI.md` Kalıcı Kural 5).

---

## 1. Denetim Bulgularının Çözüm Özeti (`BULGU 01` – `BULGU 06`)

### BULGU 01 — Kaynak Kapsamı, Belge Bütünlüğü Ayrımı ve 7 HTML Adayının Yeniden Değerlendirilmesi

"28 patentin tamamı eksiksiz incelendi" ifadesi bilimsel netlik açısından dört ayrı kategoriye ayrılmıştır (`PAT-0700-D03-R01_coverage_audit.json`):

1. **Erişilebilir yerel içeriğin incelenmesi:** `28 / 28` patentin yerel V3 indeksinde bulunan tüm pasajlarına (`1,496` pasaj, `1,947,608` karakter) erişilip karar verilmiştir.
2. **Tam istem ve açıklama içeriği (`CLAIMS_AND_DESCRIPTION_VERIFIED` — HUPD):** `21 / 28` patentte yerel tam açıklama + kesilmemiş `377` istem (`FULL_CLAIMS_LOCAL`) mevcuttur.
3. **Sınırlı HTML içerik incelemesi (`HTML_SNIPPET_VERIFIED_ONLY` — Google Patents):** `7 / 28` patentte yerel tam açıklama metni (`20,053` – `107,279` gövde karakteri) mevcuttur; ancak:
   - `6 / 7` kayıtta yerel ayrıştırılmış istem yoktur (`NO_CLAIMS_LOCAL`, `0` istem): `US9301461B2`, `US10107738B2`, `US7133749B2`, `US9804113B2`, `US8706307B2`, `US7884620B2`.
   - `1 / 7` kayıtta (`US10646124B2`) `11` HTML istemi yer alır; ancak bağımsız istemler (`Claim 1`, `Claim 7`, `Claim 10`) HTML kazıma kaydında kesiktir (`TRUNCATED_INDEPENDENT_CLAIMS`).
4. **Gerçekten eksiksiz resmi patent belgesi (çizimler/PDF/kovuşturma dosyası dahil):** **`0 / 28`** — HUPD kayıtları dahi çizim şekillerini (`FIG. 1..N` görselleri) ve yasal kovuşturma tarihçesini içermez (`TEXT_EXTRACT_NO_FIGURES_OR_PROSECUTION_HISTORY`).

#### 7 HTML Adayının Bağımsız Kaynak Kanıtı İncelemesi (`20 KB` – `107 KB` Gövde Metni)

| `pair_id` | D03 Nihai | R01 Nihai | Güven | İstem / Durum | Teknik Kanıt Özeti ve İnceleme Durumu |
|---|---:|---:|---|---|---|
| `GMQ-19_US9301461B2` | `0` | **`0`** | `MEDIUM` | `0` (`NO_CLAIMS_LOCAL`) | `107,279` gövde karakteri çim sulama zamanlama denetleyicisi (`irrigat=349`, `spectro=0`); çapraz alan. `SUFFICIENT_WITH_HTML_CAP` |
| `GMQ-01_US10107738B2` | `1` | **`1`** | `MEDIUM` | `0` (`NO_CLAIMS_LOCAL`) | `34,396` gövde karakteri ADR/TDR saksı drenaj oranı `theta(t)` sensörü (`capacit=0`); farklı yöntem. `SUFFICIENT_WITH_HTML_CAP` |
| `GMQ-07_US10646124B2` | `1` | **`1`** | `MEDIUM` | `11` (`TRUNCATED_INDEPENDENT_CLAIMS`) | `44,329` karakter + İstem 2,5 ve Summary: tek fotoelektrik sensör + FFT spektral dinlenme kapılaması (`dual=0`, `wavelength=0`, `adaptive=0`). `SUFFICIENT_WITH_HTML_CAP` |
| `GMQ-16_US7133749B2` | `0` | **`0`** | `MEDIUM` | `0` (`NO_CLAIMS_LOCAL`) | `84,761` gövde karakteri tablo tabanlı çim sulama denetleyicisi (`robot/kinematic=0`); çapraz alan. `SUFFICIENT_WITH_HTML_CAP` |
| `GMQ-01_US9804113B2` | `2` | **`1`** | `MEDIUM` | `0` (`NO_CLAIMS_LOCAL`) | **D03 `2` -> R01 `1` (`HIGH_REVIEW_REQUIRED`)**. Aşağıda ayrıntılandırılmıştır. |
| `GMQ-01_US8706307B2` | `0` | **`0`** | `MEDIUM` | `0` (`NO_CLAIMS_LOCAL`) | `99,344` gövde karakteri fıskiye valf zamanlayıcı arayüzü (`capacit=0`, `permittiv=0`). `SUFFICIENT_WITH_HTML_CAP` |
| `GMQ-13_US7884620B2` | `0` | **`0`** | `MEDIUM` | `0` (`NO_CLAIMS_LOCAL`) | `40,013` gövde karakteri toprak nem/tuzluluk sensörü; `GMQ-13` (dağıtık bellek indeksleme) ile tamamen ilgisiz. `SUFFICIENT_WITH_HTML_CAP` |

#### `GMQ-01_US9804113B2` Bağımsız Teknik Kararı (`2` -> `1`, `HIGH_REVIEW_REQUIRED`)

- **Sorgu (`GMQ-01`):**
  - `query_text`: `"capacitive soil moisture measurement"`
  - `technical_problem`: `"Accurate non-destructive soil water content sensing under variable salinity and temperature."`
  - `target_mechanism`: `"Capacitive dielectric permittivity sensor electrode and measurement circuit."`
- **Kaynak Bulgusu (`13` parça, `20,073` karakter tam açıklama + `Summary of the Invention`):**
  - **Örtüşen Mekanizma:** `US9804113B2_ABSTRACT_0002`, `DESCRIPTION_0005`, `DESCRIPTION_0008`, `DESCRIPTION_0010`; paralel plakalı kapasitif toprak elektrotları (`150, 155`) ve düşen kenar `~310 kHz` PWM rezonanslı seri RLC devresi + akım-gerilim dönüştürücü + ADC ile doğrudan `target_mechanism` gereksinimini karşılamaktadır.
  - **Karşılanmayan Teknik Problem Koşulu:** Tüm `20,073` karakterde **`salin=0`, `salt=0`, `temperat=0`, `thermal=0`, `compensat=0`, `drift=0`** tespit edilmiştir. Üstelik `DESCRIPTION_0009` toprak dielektrik sabitinin dışarıdan kullanıcı/I/O tarafından girildiğini varsayar ve `DESCRIPTION_0011` yüksek frekans/faz kayması/karmaşık empedans ayrıştırmasını maliyet gerekçesiyle bilinçli olarak devre dışı bırakır; tek frekanslı (~310 kHz) akım genliği ölçümü değişken tuzluluk kaynaklı iyonik iletkenlik ve sıcaklık kaymasına açıktır.
  - **Neden `ABSTAIN` değil?** `20,073` karakterlik eksiksiz açıklama (`SUMMARY OF THE INVENTION` dahil) devrenin kapsamını ve tuzluluk/sıcaklık telafisinin yokluğunu şüphe bırakmaksızın ortaya koymaktadır (35 U.S.C. § 112 gereği eksik HTML istemleri açıklamanın hiç öğretmediği yeni tuzluluk/sıcaklık telafisi maddesi ekleyemez).
  - **Karar:** `technical_problem` + `target_mechanism` birleşik koşulu sıkı uygulandığında D03'teki `2` gerekçesi yetersiz bulunmuş, R01 nihai etiketi **`1`** (`MEDIUM` güven, **`review_status = HIGH_REVIEW_REQUIRED`**) olarak güncellenmiştir.

---

### BULGU 02 — Kanıt İzlenebilirliği ve 6 Aşamalı Bağımsız Doğrulayıcı

- **D03 -> R01 İstem Numarası Düzeltmesi:**
  - D03 Pass B ve Final kayıtlarındaki `25` adet `CLAIMS` kanıtındaki `claim_number = null` eksikliği (`_blind_parts` şablonundaki `[CLAIM ? | ...]` satırından kaynaklanmıştı) uydurma yapılmadan kaynak pasajların `source_document_locator` (`section=claims&claim=N`), `internal_chunk_locator` (`claim_cN_pM`) ve metin ön-eklerinden (`Claim N (...):`) deterministik biçimde çözülerek **25/25 tam sayıya (`int`)** çevrilmiştir (D03 Pass A'daki dizge `"1"` değerleri de `int` tipine normalize edilmiştir).
  - R01 Final toplam `48/48` `CLAIMS` kanıtında (`210` toplam kanıt içinde `101/101` `CLAIMS` kanıtı across all 3 passes) **`null` veya tutarsız `claim_number` sayısı `0`dır**.
  - İstem numarası kaynak metinden güvenilir biçimde çıkarılamayan kayıtlar için sayı uydurmak yerine **`CLAIM_NUMBER_UNAVAILABLE`** + zorunlu gerekçe alanı kuralı `evidence_verifier.py` ve `schema_validator.py` ile uygulanmış ve izole sahte parça testiyle kanıtlanmıştır.
- **Eklenen Kanıt Kaynak Konumu Alanları:** Tüm kanıt ögelerine `source_document_locator`, `internal_chunk_locator`, `source_record_sha256` (hem `general_v3_combined_patents.jsonl` hem `data/catalog/patent_catalog.sqlite` ile 28/28 doğrulanmış), `chunk_record_sha256`, `claim_number_status`, `claim_number_unavailable_reason` eklenmiştir.
- **6 Ayrı Programatik Kanıt Kontrolü (`PAT-0700-D03-R01_evidence_verification.json`):**
  - Toplam `210` kanıt ögesi (`66` Pass A, `44` Pass B, `100` Final) için **`210 / 210` (%100, `0` hata)**:
    1. `1_publication_id_match`: `210 PASS / 0 FAIL`
    2. `2_chunk_id_and_hash_match`: `210 PASS / 0 FAIL`
    3. `3_exact_substring_match`: `210 PASS / 0 FAIL`
    4. `4_section_type_match`: `210 PASS / 0 FAIL`
    5. `5_claim_number_consistency`: `210 PASS / 0 FAIL`
    6. `6_source_location_and_provenance_match`: `210 PASS / 0 FAIL`
  - **Bilimsel Sınır Notu:** Doğrulayıcı açıkça raporlamaktadır ki metin eşleşmesi yalnızca konum/alıntı sadakatini kanıtlar; `0/1/2/ABSTAIN` teknik karar doğruluğunu kanıtlamaz.

---

### BULGU 03 — Atomik Checkpoint Eşitlemesi ve Kesinti / Çökme Kurtarma

- D03'teki `second_pass_completed_pair_ids = []` ve `final_completed_pair_ids = []` uyumsuzluğu giderildi.
- `PAT-0700-D03-R01_checkpoint.json` içerisinde `first_pass_completed_pair_ids` (`28`), `second_pass_completed_pair_ids` (`28`), `final_completed_pair_ids` (`28`), `stage_counts` ve `stage_sha256` özetleri diskteki JSONL dosyalarıyla birebir eşitlendi ve `verify_checkpoint_consistency()` ile doğrulandı.
- `checkpoint_manager.py` modülünde `os.fsync` + `os.replace` atomik yazım, kesilmiş son JSONL satırını `.truncated_tail.bak` yedeğine ayırıp güvenli kurtarma, iç satır bozulmasında fail-closed (`CorruptedInteriorLineError`), özdeş yinelenen `pair_id` temizliği vs çelişkili yinelenede fail-closed (`ConflictingDuplicatePairError`), mevcut kararın üzerine yazmayı engelleyen `ExistingDecisionProtectedError` ve yeniden başlatmada yalnızca bekleyen adayları döndüren `compute_pending_pair_ids()` uygulandı (izole `tmp_path` testleriyle doğrulandı — `115` dev ve `77` test oturumları için hazır).

---

### BULGU 04 — Sürümlü Ortak JSON Şeması (`PAT-0700-D03-R01-v1.0`)

- `PAT-0700-D03-R01_annotation_schema.json` (JSON Schema Draft 2020-12) + `schema_validator.py` oluşturuldu.
- Pass A, Pass B ve Final kayıtlarının tamamı birebir aynı sürümlü şema (`record_stage` = `first_pass` | `second_pass` | `final_annotation`) ve tiplere dönüştürüldü:
  - `patent_sections_available` ve `patent_sections_reviewed`: Pass B ve Final'daki `"ABSTRACT|BACKGROUND|..."` dizgesinden kanonik **`list[str]`** yapısına çevrildi (`{TITLE, ABSTRACT, BACKGROUND, DESCRIPTION, CLAIMS}`).
  - `evidence_limitations` ve `important_technical_differences`: Pass A'daki tekil dizgeden **`list[str]`** yapısına çevrildi.
  - `label`, `abstain_flag`, `abstain_reason`, `confidence_level`, `review_status`, `independent_claims_available/reviewed_count`, `dependent_claims_available/reviewed_count`, `annotated_at` (`...Z` UTC) tüm geçişlerde birleştirildi.

---

### BULGU 05 — Gerçek İnceleme Kapsamı vs Envanter vs Programatik Doğrulama Ayrımı

`coverage_auditor.py` -> `PAT-0700-D03-R01_coverage_audit.json` ve `PAT-0700-D03-R01_source_coverage.csv` ile 5 katman ayrı ayrı ölçüldü:

1. **Envanter kapsamı:** `28` patent, `1,496` pasaj, `1,947,608` karakter, `388` istem (`51` bağımsız + `337` bağımlı).
2. **Modelin raporladığı inceleme kapsamı:** `1,496` pasaj, `51/51` bağımsız istem, `337/337` bağımlı istem (`matches_source_claim_counts_exact = true`); Pass A'daki kanonik olmayan etiketler (`EMBODIMENTS`, `SUMMARY`, `TECHNICAL_FIELD`, `CLAIMS_PARTIAL`) şeffaf biçimde `legacy_d03_non_canonical_sections` içinde belgelendi.
3. **Programatik doğrulama kapsamı:**
   - `_blind_parts` (`79` dosya) envanterdeki **`1,496 / 1,496`** pasajı içermektedir (`1,468` `[chunk_id=...]` etiketli pasaj + `28` başlık satırındaki `TITLE`). Ancak bu yalnızca girdi dosyalarının paketlendiğini doğrular, modelin tüm cümleleri okuduğunu kanıtlamaz.
   - Tüm 3 geçiş boyunca en az bir birebir alıntıyla (`verbatim_quote`) doğrudan doğrulanan benzersiz pasaj sayısı **`74 / 1,496` (`%4.95`)**'tir.
   - Geçmişe dönük çalışma zamanı bölüm okuma logu **YOKTUR**; sahte log **ÜRETİLMEMİŞTİR** (`section_review_log.status = "RETROSPECTIVELY_UNAVAILABLE_IN_D03"`, `entries = []`).
4. **Kanıtla desteklenen teknik çıkarımlar:** `28/28` çift için hangi bölüm/istemlerin hangi alıntılarla desteklendiği çift bazında kaydedildi.
5. **Doğrulanamayan inceleme iddiaları:** Alıntılanmamış `1,422` ara pasaj için çalışma zamanı okuma makbuzunun bulunmaması, `6` `NO_CLAIMS_LOCAL` + `1` kesik bağımsız istemli (`US10646124B2`) HTML kaydının eksik yasal istemleri ve `0/28` resmi şekil/PDF varlığı açıkça listelendi. Gelecek `115` ve `77` görevlerinde `RECORDED_DURING_RUN` altında bölüm bazlı `section_review_log` tutulması şemada zorunlu kılındı.

---

### BULGU 06 — Körleme İyileştirmesi ve Bağlam İzolasyonu Sınırı

- `blind_view_builder.py` -> `PAT-0700-D03-R01_blind_pilot_candidates_v2.json` üretildi: **`patent_domain`** alanı (ve tüm BM25/reranker/stratum/evidence_chunk_id alanları) kör çalışma görünümünden tamamen çıkarıldı; yalnızca sorgu teknik alanı + patent metninden gelen nesnel sınıflandırma kodları korundu. Enjekte edilmiş `patent_domain` ile çalışan negatif test eklendi ve geçti.
- Mevcut `_blind_dossiers/*.txt` ve `_blind_parts/*.txt` metin dosyalarının hiçbirinde yasaklı sızıntı deseni bulunmadığı taramayla doğrulandı.
- **Pass A / Pass B Bağlam İzolasyonu Sınırı:** D03'te Pass A ve Pass B aynı ajan (`Gemini 4 Hydrogen Extra High`) tarafından ardışık olarak yürütüldüğünden ve bağımsız API oturumu/kriptografik bağlam izolasyonu kanıtları diskte saklanmadığından, **geçmiş bağlam izolasyonu kesin olarak kanıtlanamaz**. Pass A/B uyum metrikleri yalnızca tekil ajanın yeniden değerlendirme iç tutarlılığıdır; bağımsız uzman uyumu değildir.

---

## 2. D03 vs R01 Karşılaştırması ve Kappa Metrikleri

- **Pass A Dağılımı (28 çift):** D03 `{"0": 20, "1": 4, "2": 4}` -> R01 normalize `{"0": 20, "1": 4, "2": 4}`
- **Pass B Dağılımı (28 çift):** D03 `{"0": 21, "1": 3, "2": 4}` -> R01 normalize `{"0": 21, "1": 3, "2": 4}`
- **Nihai Dağılım (28 çift):**
  - D03 Final: `{"0": 21, "1": 3, "2": 4}` (`ABSTAIN = 0`)
  - **R01 Final:** **`{"0": 21, "1": 4, "2": 3}`** (`ABSTAIN = 0`, tek etiket değişimi `GMQ-01_US9804113B2`: `2 -> 1`, `HIGH_REVIEW_REQUIRED`)
- **Pass A vs Pass B İç Tutarlılık (`scikit-learn` ile doğrulanmış):**
  - Ham Uyum: `27 / 28 = 0.964286`
  - Unweighted Cohen's Kappa: `0.916667`
  - Linear Weighted Kappa: `0.944000`
  - Quadratic Weighted Kappa: `0.966184`
- **D03 Final vs R01 Final Değişim Uyumu (`scikit-learn` ile doğrulanmış):**
  - Ham Uyum: `27 / 28 = 0.964286`
  - Unweighted Cohen's Kappa: `0.912226`
  - Linear Weighted Kappa: `0.939914`
  - Quadratic Weighted Kappa: `0.963158`

---

## 3. Gerçek Pytest Doğrulama Sonucu (`PAT-0700-D03-R01_pytest_results.txt`)

- **Komut:** `.\.venv\Scripts\python.exe -m pytest -v data/staging/ai_annotation/PAT-0700-D03-R01/test_pat0700_d03_r01_remediation.py data/staging/ai_annotation/PAT-0700-D03/test_pat0700_d03_integrity.py tests/test_labeling.py tests/test_ml_preparation.py tests/test_pat0700_d01.py tests/test_pat0450_d03_real_lifecycle.py`
- **Sonuç:** **`78 passed in 72.08s (0:01:12)`** (`0` failed, `0` skipped — `test_pat0700_d03_r01_remediation.py`: 5/5, `test_pat0700_d03_integrity.py`: 6/6, `test_labeling.py`: 26/26, `test_ml_preparation.py`: 13/13, `test_pat0700_d01.py`: 16/16, `test_pat0450_d03_real_lifecycle.py`: 12/12).

---

## 4. Proje İçin Ek Kabul Kriteri (Sonraki Aşama Planlaması)

Proje sahibi Mehmet Demir'in güncel kararı doğrultusunda, **nihai sistemin sonraki geliştirme aşamalarında** aşağıdaki çift dilli (Türkçe ve İngilizce) kabul kriteri zorunlu hedef olarak kayıt altına alınmıştır *(not: bu R01 görevinde çift dilli altyapı kodlamasına başlanmamıştır)*:

1. **Türkçe ve İngilizce buluş fikri girişi**
2. **Türkçe ve İngilizce patent araştırması**
3. **Türkçe ve İngilizce kullanıcı arayüzü**
4. **Türkçe ve İngilizce teknik rapor ve patent taslağı çıktısı**

---

## 5. R01 Teslimat Dosyaları ve SHA-256 Özetleri (`data/staging/ai_annotation/PAT-0700-D03-R01/`)

| Dosya | Boyut (byte) | SHA-256 |
|---|---:|---|
| `PAT-0700-D03-R01_annotation_schema.json` | 9,956 | `2cdbe07e87dba80da75c46fff008040912b3adae1dc9b78ea6b52b3a6b8b39bd` |
| `PAT-0700-D03-R01_blind_pilot_candidates_v2.json` | 48,797 | `20299c29f84e7645cc6330b28bc39f82902d679f2d8431cd89c7c835b82b2524` |
| `PAT-0700-D03-R01_change_comparison.json` | 10,440 | `5c3b9ab3679b62fdb154e06a57851b20bc23929157a280e55f9bf0882291205a` |
| `PAT-0700-D03-R01_checkpoint.json` | 3,654 | `4cef8c1c756c3fffbfb196684de6f8d78942b0d786975ace7fada27d1645e893` |
| `PAT-0700-D03-R01_coverage_audit.json` | 131,342 | `c4901ccd7a66e7f5b504bb6ac9ce4e6ca84fb3f53d11418ef014220a9e0bd6c2` |
| `PAT-0700-D03-R01_evidence_verification.json` | 91,623 | `6c687709151dc1557c53baf778bc2af2e7c588adf3638e637790f057dabb8438` |
| `PAT-0700-D03-R01_pilot_final_annotations.jsonl` | 215,669 | `bfc08d2d014618e683a58b4ab51c3d112ffe68c849258081208ca00da19183f5` |
| `PAT-0700-D03-R01_pilot_first_pass.jsonl` | 175,153 | `a17842e02948a39d49337d34166247ed8015c732a89cd46bd99aedf941a32afd` |
| `PAT-0700-D03-R01_pilot_second_pass.jsonl` | 146,444 | `954666c63c836f4f8afac61af0b6e1018b3c1add687c85058da5f9fe95aaa613` |
| `PAT-0700-D03-R01_pilot_summary.json` | 8,591 | `3e8c8d50fa78f19c2a3ea23cde954dec4fad9927700ff4e6851c03bca3438c38` |
| `PAT-0700-D03-R01_pytest_results.txt` | 16,618 | `5cde739d6d7cd5d0fbfca2cca83becbf1d3b43a9a01bff342b3f19e8d43a01f2` |
| `PAT-0700-D03-R01_source_coverage.csv` | 11,039 | `145cbacde83db2bebdab43b15c660a1a3496e3d8d06c54058b01e5b5dd1faf4e` |
| `schema_validator.py` | 11,328 | `ec947760eccf28e826ec1bb19b1cc53b9b3581b226ab6cdbe682ede297bd7dd5` |
| `checkpoint_manager.py` | 13,825 | `476d50adaf267c2e1da220a4c11b9f18625f686a3bd7f895f682a0b2610fbbaa` |
| `blind_view_builder.py` | 5,407 | `9063db0ce0c6c0da1805c19e67812297fed96b51cf0d711a67dd558eb55258fe` |
| `evidence_verifier.py` | 11,312 | `62297d6c0398432db240e463c44220f564579a72b3e8d3a6aa0fd715318d2e82` |
| `coverage_auditor.py` | 17,098 | `20af9d9e2a3ae5b11aee8bdf8472737527da04cc9862df179c9e6811e668fb52` |
| `build_r01_remediation.py` | 36,975 | `3fa01ddbfd6349d00038387760e60f5dc1932d12d5ce3dcdd5004c8e1ea03a3b` |
| `test_pat0700_d03_r01_remediation.py` | 16,281 | `bc941cec11895f0828ee425741ca28876fccd6c39867d8f7ffa112a7bfde1074` |
| `_d03_original_hashes.json` | 25,889 | `74ef2789459431f66a38d48930a619d510d0a376bb4894b1dbeb2eeb9df4a807` |
