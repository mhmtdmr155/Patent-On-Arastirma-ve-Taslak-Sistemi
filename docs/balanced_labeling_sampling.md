# PAT-0410 Dengeli Aday Örnekleme ve İnsan Etiketlemesi Hazırlık Raporu (PAT-0450-D03)

## 1. Giriş ve Amaç

Mevcut korpusumuzda 20 teknik sorgu ve 34 patentten türetilen toplam **680 adet sorgu-patent adayı** (`data/annotations/labeling_queue.csv`) bulunmaktadır. Bilimsel makine öğrenmesi yeniden sıralayıcı (reranker) modelinin eğitimi için tek bir araştırmacının 680 adayın tamamını başlangıç aşamasında tek tek etiketlemesi zaman ve efor açısından yönetilebilir değildir.

Bu nedenle, **PAT-0410** insan etiketlemesi aşaması için toplam **200 çiftten** (her sorgu için 10 çift) oluşan dengeli, tabakalı ve tamamen tekrarlanabilir bir başlangıç aday havuzu (`data/annotations/balanced_candidate_pool_200.csv`) tasarlanmıştır.

> [!NOTE]
> Bu 200 çiftlik alt küme bilimsel bir nihai yeterlilik garantisi değildir; insan denetçinin ilk etapta sürdürülebilir, dengeli ve önyargısız bir etiketleme gerçekleştirmesini sağlayan kontrollü bir çalışma tablosudur. Ana 680 çiftlik kuyruk kesinlikle silinmemiş, bozulmamış ve olduğu gibi korunmuştur.

---

## 2. Doğrulanmış Tabakalı Örnekleme (Stratified Sampling) Mimarisi

Her bir teknik sorgu ($Q_1, \dots, Q_{20}$) için korpustaki 34 patent BM25 alaka puanlarına göre büyükten küçüğe sıralanır ve aşağıdaki tabakalara ayrılır:

| Tabaka | Seçim Kriteri | Sorgu Başına Adet | Toplam Çift | Bilimsel Temsil Amacı |
| :--- | :--- | :---: | :---: | :--- |
| **HIGH_BM25** | BM25 Sırası 1–3 ve Skor > 0 | 3 (Q01-Q19) | 57 | Güçlü sözcüksel örtüşmeye sahip potansiyel pozitif adaylar. |
| **MID_BM25** | BM25 Sırası 4–7 ve Skor > 0 | 4 (Q01-Q19) | 76 | Karar sınırında yer alan bağlamsal/kısmi adaylar. |
| **LOW_BM25** | BM25 Sırası 8+ ve Skor > 0 | Değişken (Q01-Q19) | 52 | Düşük sözcüksel benzerlikli negatif/sınır adayları. |
| **ZERO_BM25** | BM25 Sırası 8+ ve Skor == 0 | Değişken (Q01-Q19) | 5 | Alan içi sorgularda sözcüksel örtüşmesi olmayan zor negatifler. |
| **OOD_CONTROL_ZERO_BM25** | Skor == 0 (Q20 Alan Dışı Negatif Kontrol) | 10 (Q20) | 10 | Alan dışı kontrol sorgusunun (kripto/blokzincir) negatif kalibrasyonu. |
| **TOPLAM** | **Tabakalı Birleşim** | **10** | **200** | **Tüm alaka seviyelerini temsil eden bilimsel havuz.** |

---

## 3. Bilimsel Güvenceler ve Protokol

1. **Tam Sorgu Kapsamı:** 20 sorgunun tamamı havuzda eşit (10'ar çift) temsil edilir.
2. **Q20 Alan Dışı Kontrol Doğruluğu:** Tüm patentlerle skoru 0.0000 olan Q20 sorgusu sahte biçimde "HIGH_BM25" olarak adlandırılmaz; açıkça `OOD_CONTROL_ZERO_BM25` olarak etiketlenir.
3. **Deterministik Tekrarlanabilirlik:** Sıralama dışı/düşük skorlu adayların seçimi `random_seed=42 + query_number` formülüyle sabitlenmiştir. Kod tekrar çalıştırıldığında aynı 200 çift birebir üretilir.
4. **Benzersizlik:** Havuzdaki tüm `pair_id` değerleri tekildir; hiçbir çift yinelenmez.
5. **Aile ve Singleton Çeşitliliği:** Hem çoklu patent aileleri (Dresselhaus [3], Ersavas [4], Acclima [2]) hem de tekil değerlendirme grupları (25 adet `SINGLETON_{pub}`) havuzda yer alır.
6. **Hedef Bilgisi İzolasyonu:** Örnekleme yalnızca BM25 sözcüksel skorları ve patent sıralaması üzerinden yapılmıştır; hiçbir yapay/sentetik insan etiketi üretilmemiş veya modele sızdırılmamıştır.

---

## 4. Etiketleme Karar Kılavuzu (PAT-0402 Özeti)

İnsan denetçi, `tools/labeling_app.py` arayüzünde her çift için aşağıdaki üç seviyeli diskret skalayı kullanır:

- **`0 — İLGİSİZ (Irrelevant)`**: Patent konusu, sorgunun teknik odağı veya mekanizmasıyla alakasızdır.
- **`1 — KISMEN İLGİLİ (Partially Relevant)`**: Patent aynı genel teknoloji alanında yer alır, tamamlayıcı alt sistemdir veya benzer bir problem için farklı bir yöntem sunar (bağlamsal ön teknik / background art).
- **`2 — DOĞRUDAN İLGİLİ (Directly Relevant)`**: Patent, sorgulanan spesifik teknik problemi ve temel çözüm mekanizmasını doğrudan adresler veya önceden açıklar (core anticipation).
