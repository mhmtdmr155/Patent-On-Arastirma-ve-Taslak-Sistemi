# PAT-0700-D03 — Derinlemesine Patent İncelemesi ve Pilot Etiketleme Teknik Raporu

- **Görev Kodu:** PAT-0700-D03
- **Görev Adı:** Derinlemesine Patent İncelemesi ve Pilot Etiketleme (`PILOT_SESSION_01`)
- **Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi
- **Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği)
- **Teknik Koordinatör ve Denetçi:** ChatGPT
- **Uygulayıcı:** Google Antigravity (`Gemini 4 Hydrogen Extra High`, tekil ajan)
- **Tarih / Saat (UTC):** 2026-12-06

---

## 1. Kapsam, Körleme ve Bilimsel Sınırlar Doğrulaması

- **Kapsam:** `artifacts/PAT-0700-D01_general_pool_manifest.csv` içindeki **`PILOT_SESSION_01`** grubuna ait **28 sorgu-patent çifti** (7 mühendislik sorgusu x 4 aday; 7 farklı teknik alan `DOMAIN_01`..`DOMAIN_07`; 28 benzersiz patent).
- **Tam Metin Okuma Bütünlüğü:** Tüm 28 benzersiz patent baştan sona incelendi (79 kör parça, `<= 36 KB` bölünmüş dosyalar; 21 adet `CLAIMS_AND_DESCRIPTION_VERIFIED` HUPD kaydı, 7 adet `HTML_SNIPPET_VERIFIED_ONLY` Google Patents kaydı).
- **Körleme & Sızıntı İzolasyonu:**
  - `LOCKED_FINAL_TEST` sorguları (`GMQ-03, GMQ-06, GMQ-09, GMQ-12, GMQ-15, GMQ-18, GMQ-20`) ve kalan 115 dev adayı incelenmedi ve dokunulmadı (`0` sızıntı).
  - Sıralama/örnekleme meta verileri (`bm25`, `bm25_score`, `sampling_stratum`, `heuristic_score`, `reranker_score`, `candidate_score`, `retrieval_rank`) kör çalışma dosyalarından tamamen dışlandı.
  - Pass B kör incelemesi `PAT-0700-D03_pilot_second_pass.jsonl` disk üzerinde tamamlanıp doğrulanana kadar Pass A etiketleri okunmadan yürütüldü.
- **Gerçek Kaynak ve Model Durumu:**
  - `annotation_source = "AI_MODEL"` (`human_verified = false`).
  - `data/annotations/general_multidomain_labeling_queue.csv`: **`0` gerçek insan etiketi** (orijinal kuyruk değiştirilmedi).
  - `models/`: **`ML_NOT_TRAINED`** (hiçbir model eğitilmedi, sentetik insan etiketi üretilmedi).
  - Git durumu: Yalnızca yerel çalışma, commit/push **YAPILMADI**.

---

## 2. Etiket Dağılımı, İki Geçiş Tutarlılığı ve Çatışma Çözümü

- **Dondurulmuş Protokol:** `data/staging/ai_annotation/PAT-0700-D03/PAT-0700-D03_ai_annotation_protocol.json` (`6,281` byte, SHA-256: `dfb575bbb3c26f8257290423e261d0d8ace025dd584d621f322caf7f783a5c42`).
- **Pass A Dağılımı (28 çift):** `{"0": 20, "1": 4, "2": 4}` (`ABSTAIN = 0`)
- **Pass B Dağılımı (28 çift):** `{"0": 21, "1": 3, "2": 4}` (`ABSTAIN = 0`)
- **Nihai Uzlaştırılmış Dağılım (28 çift):** **`{"0": 21, "1": 3, "2": 4}` (`ABSTAIN = 0`)**
- **Güven Düzeyi Dağılımı (Nihai):** `HIGH = 20`, `MEDIUM = 8`, `LOW = 0`.
  - **HTML_SNIPPET_VERIFIED_ONLY Kuralı:** `7/7` HTML kaydında `confidence_level` katı biçimde `MEDIUM` olarak sınırlandı (`HIGH = 0` ihlal).

### Tekil Ajan İki-Geçiş İç Tutarlılığı (Pass A vs Kör Pass B)

> **Bilimsel Yorumlama Uyarısı:** Aşağıdaki Cohen's Kappa değerleri yalnızca tek bir ajan (`Gemini 4 Hydrogen Extra High`) tarafından yürütülen Pass A ve kör Pass B değerlendirmeleri arasındaki **iç tutarlılığı** ölçer. Bağımsız insan uzmanlar arası uyumu veya gerçek insan referans doğruluğunu göstermez. `confidence_level` kalibre edilmiş olasılık değildir.

- **Ham Uyum Oranı:** `27 / 28 = 0.964286` (`%96.43`)
- **Unweighted Cohen's Kappa:** `0.916667` (`sklearn` ile `6` ondalık basamakta birebir doğrulandı)
- **Linear Weighted Cohen's Kappa:** `0.944000` (`sklearn` ile birebir doğrulandı)
- **Quadratic Weighted Cohen's Kappa:** `0.966184` (`sklearn` ile birebir doğrulandı)
- **3x3 Çapraz Tablo (Satır = Pass A, Sütun = Pass B):**
  - `0 -> {0: 20, 1: 0, 2: 0}`
  - `1 -> {0: 1, 1: 3, 2: 0}`
  - `2 -> {0: 0, 1: 0, 2: 4}`

### Çatışma Adjudication Kaydı (Pass A vs Pass B)

- **Tek Çatışmalı Çift:** `GMQ-04_US20160226270A1` (`DOMAIN_02` — *active cell balancing capacitive charge shuttling multi-cell battery pack*)
  - **Pass A Kararı:** `"1"` (`MEDIUM`) — `US20160226270A1_DESCRIPTION_0015` içindeki `"controls balancing of the battery cell 11"` cümlesi ve BMS/akım/direnç bileşenleri nedeniyle tamamlayıcı BMS kapsamına `1` verdi.
  - **Kör Pass B Kararı:** `"0"` (`MEDIUM`) — Tüm 20 istemin (`Claims 1-20`) yalnızca iç direnç kararlılığı (`<= %10`) ile basamaklı `CC_i/CV_i` hızlı şarj geçişini kapsadığını, `DESCRIPTION_0014` metninin tek hücreli (`at least one cell 11`) bataryayı kapsadığını ve 47 parçalık metnin hiçbir yerinde hücre dengeleme devresi/anahtarı/kapasitör aktarımı öğretilmediğini tespit etti.
  - **Nihai Adjudication (`RESOLVED_TO_SECOND_PASS`):** Protokolün `0` kriteri (yalnızca alan/kelime çakışması; çekirdek hücre voltaj dengesizliği problemine veya anahtarlamalı kapasitör yük aktarım mekanizmasına anlamlı teknik katkı olmaması) uyarınca `final_ai_label = "0"`, `confidence_level = "MEDIUM"`, `pass_agreement = false` olarak `PAT-0700-D03_pilot_final_annotations.jsonl` dosyasına işlendi; `first_pass.jsonl` ve `second_pass.jsonl` üzerine yazılmadan korundu.

---

## 3. Alan / Sorgu Bazlı Sonuç Özeti (`28/28`)

| # | `pair_id` | Alan | Kaynak Durumu | İstem | Pass A | Pass B | Nihai | Güven | Kanıt |
|---|---|---|---|---:|:---:|:---:|:---:|---:|---:|
| 01 | `GMQ-04_US20160165499A1` | `DOMAIN_02` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 15 | 0 | 0 | **0** | HIGH | 2 |
| 02 | `GMQ-19_US9301461B2` | `DOMAIN_07` | `HTML_SNIPPET_VERIFIED_ONLY` | 0 | 0 | 0 | **0** | MEDIUM | 2 |
| 03 | `GMQ-01_US10107738B2` | `DOMAIN_01` | `HTML_SNIPPET_VERIFIED_ONLY` | 0 | 1 | 1 | **1** | MEDIUM | 6 |
| 04 | `GMQ-07_US10646124B2` | `DOMAIN_03` | `HTML_SNIPPET_VERIFIED_ONLY` | 11 | 1 | 1 | **1** | MEDIUM | 5 |
| 05 | `GMQ-13_US20170195178A1` | `DOMAIN_05` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 0 | 0 | **0** | HIGH | 2 |
| 06 | `GMQ-01_US20160269162A1` | `DOMAIN_01` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 0 | 0 | **0** | HIGH | 1 |
| 07 | `GMQ-16_US20160117212A1` | `DOMAIN_06` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 18 | 0 | 0 | **0** | HIGH | 3 |
| 08 | `GMQ-19_US20160203968A1` | `DOMAIN_07` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 0 | 0 | **0** | HIGH | 3 |
| 09 | `GMQ-04_US20160162849A1` | `DOMAIN_02` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 18 | 0 | 0 | **0** | HIGH | 2 |
| 10 | `GMQ-10_US20160168286A1` | `DOMAIN_04` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 15 | 0 | 0 | **0** | HIGH | 1 |
| 11 | `GMQ-16_US7133749B2` | `DOMAIN_06` | `HTML_SNIPPET_VERIFIED_ONLY` | 0 | 0 | 0 | **0** | MEDIUM | 2 |
| 12 | `GMQ-13_US20160210053A1` | `DOMAIN_05` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 27 | 2 | 2 | **2** | HIGH | 7 |
| 13 | `GMQ-04_US20160226270A1` | `DOMAIN_02` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 1 | 0 | **0** | MEDIUM | 4 |
| 14 | `GMQ-10_US20160226244A1` | `DOMAIN_04` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 10 | 0 | 0 | **0** | HIGH | 3 |
| 15 | `GMQ-16_US20160218788A1` | `DOMAIN_06` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 10 | 0 | 0 | **0** | HIGH | 3 |
| 16 | `GMQ-10_US20160146736A1` | `DOMAIN_04` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 23 | 0 | 0 | **0** | HIGH | 3 |
| 17 | `GMQ-01_US9804113B2` | `DOMAIN_01` | `HTML_SNIPPET_VERIFIED_ONLY` | 0 | 2 | 2 | **2** | MEDIUM | 7 |
| 18 | `GMQ-04_US20170214847A1` | `DOMAIN_02` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 10 | 0 | 0 | **0** | HIGH | 3 |
| 19 | `GMQ-10_US20160128637A1` | `DOMAIN_04` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 0 | 0 | **0** | HIGH | 3 |
| 20 | `GMQ-07_US20170193232A1` | `DOMAIN_03` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 0 | 0 | **0** | HIGH | 3 |
| 21 | `GMQ-13_US20160256117A1` | `DOMAIN_05` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 20 | 0 | 0 | **0** | HIGH | 3 |
| 22 | `GMQ-07_US20160196758A1` | `DOMAIN_03` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 21 | 0 | 0 | **0** | HIGH | 3 |
| 23 | `GMQ-16_US20160135909A1` | `DOMAIN_06` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 14 | 2 | 2 | **2** | HIGH | 6 |
| 24 | `GMQ-07_US20160220122A1` | `DOMAIN_03` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 11 | 1 | 1 | **1** | HIGH | 7 |
| 25 | `GMQ-19_US20160370284A1` | `DOMAIN_07` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 21 | 2 | 2 | **2** | HIGH | 7 |
| 26 | `GMQ-01_US8706307B2` | `DOMAIN_01` | `HTML_SNIPPET_VERIFIED_ONLY` | 0 | 0 | 0 | **0** | MEDIUM | 2 |
| 27 | `GMQ-19_US20170199028A1` | `DOMAIN_07` | `CLAIMS_AND_DESCRIPTION_VERIFIED` | 24 | 0 | 0 | **0** | HIGH | 3 |
| 28 | `GMQ-13_US7884620B2` | `DOMAIN_05` | `HTML_SNIPPET_VERIFIED_ONLY` | 0 | 0 | 0 | **0** | MEDIUM | 3 |

---

## 4. Kanıt Doğrulama, Testler ve Değişmezlik Denetimi

- **Programatik Alıntı Doğrulaması:** Pass A, Pass B ve Final Annotations dosyalarının tamamında yer alan **`209` `verbatim_quote`** (`99` adet nihai uzlaştırılmış kanıt girişi dahil) `data/staging/general_v3/general_v3_combined_chunks.jsonl` içindeki birebir `chunk_id` ve alt-dizgi (exact substring) ile **%100 (`209/209`, `0` hata)** doğrulandı.
- **13 Değişmez Dosya Denetimi:** `_initial_baseline_hashes.json` içindeki tüm 13 başlangıç dosyasının SHA-256 özetleri ve byte boyutları görev sonunda **13/13** birebir eşleşti.
- **Pytest Çalıştırma Çıktısı (son düzenlemelerden sonra):**
  - Komut: `.\.venv\Scripts\python.exe -m pytest -v data/staging/ai_annotation/PAT-0700-D03/test_pat0700_d03_integrity.py tests/test_labeling.py tests/test_ml_preparation.py tests/test_pat0700_d01.py tests/test_pat0450_d03_real_lifecycle.py`
  - Sonuç: **`73 passed in 94.49s (0:01:34)`** (`0` failed, `0` skipped — `test_pat0700_d03_integrity.py` 6/6, `test_labeling.py` 26/26, `test_ml_preparation.py` 13/13, `test_pat0700_d01.py` 16/16, `test_pat0450_d03_real_lifecycle.py` 12/12).

---

## 5. Teslimat Dosyaları ve SHA-256 Özetleri (`data/staging/ai_annotation/PAT-0700-D03/`)

| Dosya | Boyut (byte) | SHA-256 |
|---|---:|---|
| `PAT-0700-D03_ai_annotation_protocol.json` | 6,281 | `dfb575bbb3c26f8257290423e261d0d8ace025dd584d621f322caf7f783a5c42` |
| `PAT-0700-D03_patent_analyses.jsonl` | 84,246 | `fb42ac44f670b8d21c5d7d54664d4194733c75cc805fdca3b5acbd4d116b174d` |
| `PAT-0700-D03_pilot_first_pass.jsonl` | 127,001 | `638305307b869aba97b0a5406660493209c7a5bba052ca85f0e98d3c8e10e10f` |
| `PAT-0700-D03_pilot_second_pass.jsonl` | 103,889 | `4dd8e268033c0a75faf27a532008803defb4d24ae6817fd1a58027e9c0fdbe71` |
| `PAT-0700-D03_pilot_final_annotations.jsonl` | 151,723 | `5fc2d7d4a27b56ca0dbbbd1aa8905f46006ed374f5d2d508499d179dc9d533e3` |
| `PAT-0700-D03_evidence_verification.json` | 34,070 | `b4a800cfd0774c6fe73beacf5220d69878d9c052b661f887f2c915b38fc76853` |
| `PAT-0700-D03_source_coverage.csv` | 8,344 | `2506494614d9ebd1dae17365acf13d26db02d8138a29037f23fc79b1d399ba1a` |
| `PAT-0700-D03_pilot_summary.json` | 6,438 | `2d4bfe41b20245d1476807b9b868102619d88d0b3b47a40459320ba2d9dffb1a` |
