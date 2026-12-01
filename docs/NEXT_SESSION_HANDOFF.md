# SONRAKİ OTURUM DEVİR TESLİM BELGESİ (`NEXT_SESSION_HANDOFF.md`)

**Tarih:** 2026-12-01 (Gün Sonu Kapanışı — `PAT-EOD-20261201`)  
**Proje Sahibi:** Mehmet Demir (KSÜ Bilgisayar Mühendisliği Bölümü)  
**Hedef Uzak Depo:** `mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` (`main`)

---

## 1. Projenin Güncel Amacı
Kullanıcının CPC A–H teknik sınıflarından getirdiği herhangi bir teknik buluş fikri için **tamamen yerel öncelikli (local-first) ve sıfır maliyetli** olarak:
1. Geniş metadata kataloğunda (`patent_catalog.sqlite`) ve doğrulanmış yerel tam metin korpusunda (`GENERAL_V3`) ön araştırma yapmak,
2. Kapsam sınırlarını `CoverageReport` sözleşmesiyle dürüstçe raporlamak (`0` yanlış yenilik iddiası),
3. İnsan etiketli bilimsel veri seti (`POOL_D`) ile özgün ML yeniden sıralayıcı (reranker) eğitmek ve kaynaklı pasajlara dayalı RAG patent ön taslağı üretmektir.

---

## 2. Bugün Tamamlanan Görevler
*   **`PAT-0700-D01`:** V1/V2/V3 HTML ayna daraltma tutarlılığı sağlandı, `220` çiftlik çok alanlı `POOL_D` havuzu ve `28` pilot alt kümesi oluşturuldu, kör etiketleme UI (`tools/labeling_app.py`), `GeneralFeatureExtractor`, `family_audit.py` ve `docs/turkish_labeling_guide.md` hazırlandı.
*   **`PAT-0700-D01-R01`:** Aktif kuyruk testleri gerçek `0/1/2` insan etiketleriyle uyumlu hâle getirildi, havuz üreticisine A–F fail-closed korumaları eklendi, `build_blind_display_order()` ve Türkçe problem/mekanizma yardımcıları eklendi, `VERIFIED + UNKNOWN` yakın kopya sızıntısı kapatıldı, `PAT-0700-D01-R01_experiment_plan.json` (`13 dev / 7 kilitli test`) donduruldu ve `.jsonl`/aktif kuyruklar denetim ZIP'inden çıkarıldı.
*   **`PAT-0700-D01-R02`:** `readiness.py` içinde dev/test etiket ayrımı kuruldu; `label_store.py` eksik sütun/yinelenen başlık/PENDING çelişkisi reddi, mikrosaniye monotonik sürüm kilidi ve canlı PID kilit denetimiyle sertleştirildi; üretim `POOL_D` ve plan üzerine yazma `PermissionError`/`FileExistsError` ile donduruldu; `select_blind_passages()` ile `evidence_chunk_id` bağımlılığı kaldırıldı ve debug modu salt-okunur kilitlendi; `multidomain_retired_queue.csv` ZIP dışına alındı.
*   **`PAT-EOD-20261201`:** `_verify_frozen_general_plan_and_manifest()` güvenilir sabit SHA-256 doğrulaması ve `220` adayın tamamının kimlik/üyelik kontrolüyle kapatıldı (`GMQ-02`/`GMQ-03` takası ve eksik dev adayı karşı örnekleri çözüldü), `500/500 hupd_raw` fiziksel dosya SHA-256 doğrulaması kanıtlandı, dokümantasyon/handoff güncellendi ve GitHub görünürlük/güvenlik kapısı işletildi.

---

## 3. Çözülen ChatGPT Denetim Bulguları (Özet)
1.  **Test Etiketi Sızıntısı & Plan Manipülasyonu:** `0 dev + 77 test` artık kesin `NOT_READY`; plan dev/test üyelik takası veya `220` adaydan herhangi birinin eksikliği eğitim ve final değerlendirme hazırlığını fail-closed durdurur.
2.  **CSV Bozulması & Eşzamanlı Yazım:** `p1,q1,pub1,2,REVIEWED` eksik sütunlu CSV artık `CorruptQueueError` fırlatır (dosya SHA-256 değişmez); `update_label()` ve `clear_label()` aynı saniye/aynı etiket güncellemelerini yakalar; aktif PID kilidi >30 sn geçti diye kırılmaz.
3.  **Dondurulmuş Üretim Havuzu Koruması:** `POOL_D` üretim dosyaları ve `preserve_existing_labels=False` `PermissionError` ile tamamen kilitlendi.
4.  **Kör Pasaj Seçimi:** `select_blind_passages()` `evidence_chunk_id` kullanmadan yalnızca doküman bölümlerine göre çalışır; BM25 debug modu salt-okunur kilitlidir.
5.  **Arşiv/Git Güvenliği:** `.jsonl`, `.sqlite`, aktif/emekli kuyruk CSV'leri (`multidomain_retired_queue.csv` dâhil) ve yedekler dışarıda bırakıldı.

---

## 4. Güncel Veri ve Korpus Sayıları
*   **Baseline V1:** `34` patent (`34` `HTML_SNIPPET_VERIFIED_ONLY`, `0` RAG uygun), `1.504` pasaj, `20` sorgu, `680` kuyruk (`200` dengeli alt görünüm).
*   **Multidomain V2 Preview:** `109` patent (`60` HUPD doğrulanmış + `49` HTML), `5.438` pasaj, `330` kuyruk (`68` emekli kuyruk ayrı).
*   **General V3 Combined:** **`609` patent** (`560` HUPD `CLAIMS_AND_DESCRIPTION_VERIFIED` + `49` HTML sınırlı), **`37.506` pasaj**, `500/500 hupd_raw` fiziksel SHA-256 doğrulamalı.
*   **Genel Metadata Kataloğu:** `data/catalog/patent_catalog.sqlite` — **`26.857` kayıt** (SQLite FTS5; eski statik `575` vs çalışma zamanı etkin `560` ayrı).
*   **ML Etiketleme Havuzu (`POOL_D`):** **`220` çift** (`20` sorgu × `11` aday, `7` alan, `177` benzersiz patent, `173` değerlendirme grubu, **`28` pilot çift**; `13 dev / 143 çift` ve `7 kilitli test / 77 çift`).
*   **Gerçek İnsan Etiketi Sayısı:** **`0`** (5/5 kuyrukta `0`). **ML Durumu:** **`ML_NOT_TRAINED`**.

---

## 5. Son Test Sonuçları
*   Tüm doğrulamalar `PAT-EOD-20261201` kapanış koşusunda `.venv` üzerinde çalıştırılmıştır (exact sayılar ve süre için `artifacts/PAT-EOD-20261201_pytest_stdout.txt` ve gün sonu raporuna bakınız).
*   `pytest --collect-only`, `pytest -v`, `pip check` ve `scripts/scan_secrets.py` geçmeden commit/teslim yapılmamıştır.

---

## 6. Korunan Manifestlerin ve Planların SHA-256 Hashleri
*   `artifacts/PAT-0700-D01-R01_experiment_plan.json` : `86360474fb2215df8db8612a4833cd48ca6c9e6ea6e7c219e321929546393c73`
*   `artifacts/PAT-0700-D01_general_pool_manifest.csv`   : `802e8a4cc9495bc99f73eb6819adc3b3199fab6d0fbae927c4cb667e3aaa2b55`
*   `data/annotations/general_multidomain_queries.csv`  : `c21488f47d40c2575c1248cc3c5fd7fcb079670998c796c05310dd77cc835986`
*   `data/processed/patents.jsonl`                      : `e0a8c15ef271d729fb0034ac5A78622ef0c6f2586af5f7ee07093757d9cfcb83` *(lowercase `e0a8c15ef271d729fb0034ac5a78622ef0c6f2586af5f7ee07093757d9cfcb83`)*
*   `data/processed/chunks.jsonl`                       : `0ec04cd24991fa7f8106ecb37e3f1948479ac3e5855004b0fac9a6dc3c774747`
*   `data/annotations/labeling_queue.csv`               : `a155daf62a82a3d597f19382f9d91749e94e6d405fb14bee06f0902f12dfc4c6`

---

## 7. Kalan Teknik Borçlar
1.  **Harici USPTO ODP Anahtarı (`API_KEY_REQUIRED`):** Canlı ortamda `.env` içinde anahtar olmadığı için Katman C keşif sağlayıcısı kapalıdır; `uspto_odp.py` içindeki şema uyumsuzluğu/esnek yanıt borcu kayıtlıdır.
2.  **Eski SQLite Statik Sayım (`575` vs `560`):** `patent_catalog.sqlite` içindeki statik `575` etiketi `CoverageReport` tarafından çalışma zamanında etkin `560` sayısından ayrılmıştır; tam yeniden inşa edildiğinde güncellenebilir.
3.  **Protocol C 2B Sınır Kaybı:** Kilitli `13 dev / 7 test` ayrımında katı aile-sorgu ayrıklığı `44` çifti düşürür (`121 dev / 55 kilitli test`).
4.  **Depo Yayın Politikası (`PUBLIC` — 2026-12-01 Kullanıcı Kararı):** Kullanıcı kararıyla repository `PUBLIC` olarak kalacaktır; bu nedenle yalnızca kişisel bilgisayar yolu, özel teknik teslim raporu, ham/işlenmiş veri, `.sqlite`, kuyruk, yedek ve ZIP içermeyen temiz commit zinciri GitHub'a gönderilebilir.

---

## 8. İnsan Etiketlemesine Başlama Talimatları
1.  Proje kök dizininde **tek bir terminal ve tek Streamlit yazıcı oturumu** ile başlatın:
    ```powershell
    .\.venv\Scripts\python.exe -m streamlit run tools/labeling_app.py
    ```
2.  Sol menüden **`🌍 Çok Alanlı ML Eğitim Havuzu (220 çift / V3)` (`POOL_D`)** seçin.
3.  İlk oturumda mutlaka **`🧪 Yalnızca İlk Pilot Oturumu (28 aday / 7 alan)`** kutucuğunu işaretleyin (`🔀 Tarafsız Karıştırılmış Gösterim Sırası` açık, `Denetim Modu` kapalı kalmalıdır).
4.  Ayrıntılı kurallar için `docs/turkish_labeling_guide.md` belgesini izleyin (`0`: İlgisiz, `1`: Kısmen ilgili, `2`: Doğrudan ilgili).

---

## 9. Sonraki Oturumun İlk Görevi
*   **İlk İş:** Gerçek kullanıcı tarafından `POOL_D` içindeki **`28` pilot adayın (`PILOT_SESSION_01`)** etiketlenmesi, karar tutarlılığının gözden geçirilmesi ve ardından kalan geliştirme çiftlerinin tamamlanmasıdır.
*   Pilot tamamlanmadan `7` kilitli final test sorgusuna (`GMQ-03, 06, 09, 12, 15, 18, 20`) geçilmeyecektir.

---

## 10. Kesinlikle Yapılmaması Gereken İşlemler
*   **Sentetik veya otomatik insan etiketi üretme.**
*   **Gerçek etiketler tamamlanmadan ML modeli (`PAT-0710`) eğitme.**
*   **Üretimdeki `POOL_D` (`220` aday / `28` pilot / `20` sorgu) veya `V1` (`34` / `680`) verilerini yeniden üretme ya da silme.**
*   **Ücretli bulut servisleri (BigQuery, GCS, Dataproc vb.) kullanma.**
*   **`git push --force`, `git reset --hard`, `git clean -fd` çalıştırma veya repo görünürlüğünü kullanıcı izni olmadan değiştirme.**
