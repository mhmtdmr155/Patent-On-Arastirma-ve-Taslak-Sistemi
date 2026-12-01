# KULLANICI TÜRKÇE ETİKETLEME REHBERİ (`PAT-0700-D01`)

**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Hazırlayan:** Mehmet Demir (KSÜ Bilgisayar Mühendisliği)  

---

## 1. ETİKETLEME ARACINI BAŞLATMA VE TEK YAZICI OTURUMU KURALI

Proje kök dizininde (`<PROJE_KOK_DIZINI>`) şu komutu çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m streamlit run tools/labeling_app.py
```

Tarayıcı otomatik açılmazsa `http://localhost:8501` adresine gidin.

> **Tek Yazıcı Oturumu Kuralı:** Etiketleme oturumu boyunca yalnızca **tek bir aktif Streamlit yazıcı oturumu (tek tarayıcı sekmesi)** kullanın. Aynı anda birden fazla sekmede aynı kayıt üzerinde değişiklik yapılmasına karşı disk kilidi ve eşzamanlı sürüm denetimi aktiftir.

---

## 2. HANGİ HAVUZLA BAŞLANMALI?

Sol kenar çubuğundan (**Çalışma Havuzu**) şu havuzu seçin:
* **`🌍 Çok Alanlı ML Eğitim Havuzu (220 çift / V3)` (`POOL_D`)**

İlk oturumda (kalibrasyon ve karar kuralı kontrolü için) sol menüdeki:
* **`🧪 Yalnızca İlk Pilot Oturumu (28 aday / 7 alan)`** kutucuğunu işaretleyin.
  * Bu seçenek 7 teknik alandan dengeli seçilmiş **28 aday çifti** (alan başına 4 çift) sırayla önünüze getirir (~20–25 dakika).
  * **Pilot Tamamlanma Kuralı:** İlk 28 pilot çift tamamlanmadan ve karar tutarlılığınız gözden geçirilmeden kesinlikle kalan havuza veya **kilitli nihai test sorgularına (`GMQ-03, GMQ-06, GMQ-09, GMQ-12, GMQ-15, GMQ-18, GMQ-20`)** geçmeyin.
  * Pilot tamamlandıktan sonra kutucuğu kaldırıp kalan **192 çifti** oturum başına `25–35` çiftlik kısa dilimlerle etiketleyebilirsiniz.
* **`İnceleme Durumu Filtresi`** seçeneğini **`Yalnızca Bekleyenler`** yaptığınızda yalnızca henüz karar verilmemiş çiftler görünür.
* **`📍 İlk Bekleyen Kayda Git`** butonuyla kaldığınız yerden tek tıkla devam edebilirsiniz.

---

## 3. EKRANDA NELERİ İNCELEYECEKSİNİZ?

1. **Sol Kart — Teknik Sorgu:**
   * Sorgu metni (`query_text`), İngilizce ve Türkçe yardımcı **Mühendislik Problemi** ile **Hedef Çözüm Mekanizması**.
   * **Tam Kör Değerlendirme & Karıştırılmış Sıra:** BM25 skoru, sırası ve örnekleme tabakası varsayılan olarak gizlidir; ayrıca adaylar **`🔀 Tarafsız Karıştırılmış Gösterim Sırası`** ile karıştırılarak oturumlar arasında sabit tutulur (`HIGH`/`ZERO` sırası belli olmaz).
   * **Tarafsız Pasaj Seçimi:** Kör modda pasajlar `evidence_chunk_id` veya BM25 sinyaline göre DEĞİL, her patent için belgenin gerçek bölümlerinden (`BACKGROUND`, `DESCRIPTION`, `CLAIMS`) aynı standart kuralla seçilir. Denetim (BM25 debug) modu açıldığında kaydetme ve sıfırlama salt-okunur kilitlenir.
   * Türkçe problem/mekanizma özeti yalnızca okumayı kolaylaştırmak içindir; karar daima İngilizce kaynak patent metnine göre verilir ve yapay zekâ ilgililik önerisi gösterilmez.
2. **Sağ Kart — Patent Belgesi (İngilizce):**
   * Patent başlığı, yayın numarası (Google Patents dış bağlantısı), **Özet (`Abstract`)**, **Belge Teknik Pasajları**, **Tüm Kalan Belge Pasajları** ve **Patent İstemleri (`Claims`)**.
   * Gerektiğinde **`📖 Uzun pasaj ve istem metinlerini tam göster (>700 karakter sınırı olmadan)`** ve **`📜 Kalan ... İstemi de Göster`** kutucuklarıyla 700 karakterin ötesindeki tüm gerçek belge metinlerine ve istemlere erişebilirsiniz.
   * Eğer üstte **`HTML_SNIPPET_VERIFIED_ONLY`** uyarısı varsa bu kaydın Google Patents HTML aynası olduğunu bilin; yine de başlık, özet ve pasaja bakarak sorguyla ilgililik kararı verebilirsiniz.

---

## 4. `0 / 1 / 2` KARAR KURALLARI VE BUTONLAR

* **`0 — İlgisiz`**: Patent bambaşka bir alandadır veya aynı alanda olsa bile sorgulanan teknik problem ve çözüm mekanizmasıyla ilgisi yoktur.
* **`1 — Kısmen ilgili`**: Patent aynı genel teknoloji alanındadır, benzer problem için farklı bir yöntem kullanır ya da tamamlayıcı bir alt bileşendir (bağlamsal ön teknik).
* **`2 — Doğrudan ilgili`**: Patent, sorgulanan spesifik teknik problemi ve temel çözüm mekanizmasını doğrudan adresler.

**Butonlar:**
* **`💾 Etiketi Kaydet & İlerle`**: Seçiminizi atomik olarak diske kaydeder ve sonraki kayda geçer (varsayılan seçili seçenek yoktur; seçim yapmadan kayıt yapılamaz).
* **`⏭️ Emin Değilim / Sonraya Bırak`**: Hiçbir etiket kaydetmez veya var olan etiketi silmez; kaydı mevcut durumuyla koruyup sonraki kayda (son kayıtta başa) geçer.
* **`⬅️ Önceki Kayıt` / `🗑️ Etiketi Sıfırla`**: Önceki karara dönüp etiketi düzeltebilir veya tamamen temizleyebilirsiniz.

> **Önemli Bilimsel Kural:** Kararlar tamamen size aittir; AI modelleri sizin yerinize etiket üretmez ve testler gerçek etiketlerinizi korur. İlk 28 pilot çift tamamlandıktan sonra kararlarınızı gözden geçirip kalan havuza devam edebilirsiniz.
