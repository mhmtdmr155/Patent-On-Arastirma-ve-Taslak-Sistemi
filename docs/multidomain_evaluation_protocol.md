# Çok Alanlı Patent Değerlendirme Protokolü (Multidomain Evaluation Protocol)
**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Görev Kodu:** PAT-0410-D01-V2-D01  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği)  
**Tarih:** 20.11.2026  
**Mimari İlke:** Bilimsel Doğruluk, Açıklanabilir Makine Öğrenimi (XAI), Veri Sızıntısı Önleme, Çok Alanlı Genellenebilirlik  

---

## 1. Giriş ve Bilimsel Özgünlük

Bu bitirme projesinin **temel özgün makine öğrenmesi katkısı**:
Patent ön araştırmasında Okapi BM25 leksikal arama motoru ile taranan aday patent pasajlarını, insan uzman etiketleriyle eğitilen ve patent alanına özgü teknik özellikleri kullanan **kendi geliştirdiğimiz açıklanabilir özellik tabanlı makine öğrenmesi modeli (Özgün ML Reranker / Logistic Regression)** ile yeniden sıralamaktır.

Hazır derin öğrenme modelleri (ör. harici Cross-Encoder ağırlıkları), projemizin ana özgün katkısının yerine geçemez; ileride yalnızca ek bir dış karşılaştırma referansı (baseline) olarak değerlendirilebilir.

Sistemimizin başarısı, yalnızca eğitildiği alanda değil; Leave-One-Domain-Out (LODO) çapraz doğrulama ile hiç görmediği farklı teknik alanlardaki genellenebilirliğiyle bilimsel olarak kanıtlanacaktır.

---

## 2. Karşılaştırılacak Yöntemler ve Sistem Mimarisi

```text
+-----------------------------------+     +----------------------------------------------------+
| 1. BM25 Baseline                  |     | 2. Özgün ML Reranker (Projenin Ana Katkısı)        |
|    (Sözcüksel Arama / Okapi BM25) | --> |    (BM25 + Çıkarılan Teknik Özellikler +           |
|    Deterministik Leksikal Taban   |     |     İnsan Etiketiyle Eğitilen Logistic Regression) |
+-----------------------------------+     +----------------------------------------------------+
                                                        |
                                                        v (İleride İsteğe Bağlı Dış Kıyaslama)
                                          +----------------------------------------------------+
                                          | [Opsiyonel Baseline]: BM25 + Harici Cross-Encoder  |
                                          | (ms-marco-MiniLM / bge-reranker Karşılaştırması)   |
                                          +----------------------------------------------------+
                                                        |
                                                        | (Yalnızca Taslak Hazırlama Katmanında)
                                                        v
+-----------------------------------+     +----------------------------------------------------+
| 3. LLM-Only Taslak Baseline       |     | 4. RAG Destekli Patent Taslağı Üretimi             |
|    (Bağlamsız Doğrudan Üretim)    | --> |    (Doğrulanmış Patent Pasajları Bağlamıyla        |
|    Halüsinasyon / Terim Analizi   |     |     Ön Araştırmaya Dayalı Yenilikçi İstem Üretimi) |
+-----------------------------------+     +----------------------------------------------------+
```

### 2.1 Yöntemlerin Ayrıntılı Rolleri
1.  **BM25 Temel Çizgisi (Lexical Baseline):**
    *   Okapi BM25 (`k1=1.5, b=0.75`) algoritmasıyla pasaj düzeyinde sözcüksel benzerlik skorlama.
    *   Hızlı, deterministik, sıfır parametreli referans taban.
2.  **Özgün Özellik Tabanlı ML Yeniden Sıralayıcı (Projemizin Ana Modeli):**
    *   BM25 ile getirilen en iyi adaylar üzerinde hesaplanan patent öznitelikleri (BM25 skoru, başlık kelime örtüşmesi, özet benzerliği, CPC/IPC kod eşleşmesi, pasaj pozisyonu, istem atıf yoğunluğu).
    *   İnsan uzman etiketleriyle (`0`: İlgisiz, `1`: Kısmen İlgili, `2`: Doğrudan İlgili) eğitilen açıklanabilir Logistic Regression / Sıralama modeli.
    *   Katsayıları şeffaf bir şekilde incelenebilir ve karar gerekçesi kullanıcıya sunulabilir.
3.  **İleride İsteğe Bağlı Harici Cross-Encoder Kıyaslaması (External Baseline):**
    *   Özgün modelimizin başarısını literatürdeki hazır sinirsel modellerle (`ms-marco-MiniLM-L-6-v2` veya `bge-reranker-base`) karşılaştırmak üzere tasarlanabilecek isteğe bağlı referans katmanı.
4.  **RAG Destekli Patent Taslağı Üretimi (Yalnızca Taslak Aşamasında):**
    *   RAG ve LLM modelleri arama/sıralama aşamasında değil; Katman 2 taslak metin üretimi aşamasında devreye girer.
    *   Katman 1'in getirdiği en ilgili patentlerin bağımsız istemleri ve teknik arka planı bağlam olarak verilerek buluşun yenilikçi yönlerini vurgulayan taslak üretilir.

---

## 3. Bilimsel Değerlendirme Metrikleri

Bilgi erişim ve yeniden sıralama performansını ölçmek için 3 temel metrik kullanılacaktır:

1.  **Precision@5 (P@5):**
    $$\text{Precision@5} = \frac{\sum_{i=1}^5 \mathbb{I}(\text{etiket}_i \ge 1)}{5}$$
2.  **Normalized Discounted Cumulative Gain at 5 (nDCG@5):**
    $$\text{DCG@5} = \sum_{i=1}^5 \frac{2^{\text{etiket}_i} - 1}{\log_2(i + 1)}, \quad \text{nDCG@5} = \frac{\text{DCG@5}}{\text{IDCG@5}}$$
3.  **Mean Reciprocal Rank (MRR):**
    $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$$

---

## 4. Çapraz Alan Doğrulama ve Veri Sızıntısını Önleme Protokolü

### 4.1 Leave-One-Domain-Out (LODO) Çapraz Doğrulama
*   Özgün ML Reranker modelimiz, 4 teknik alandan 3'ünün insan etiketleriyle eğitilir (ör. Sulama, Batarya, Giyilebilir Sağlık).
*   Test ise modelin eğitimde **HİÇ GÖRMEDİĞİ** 4. alanda (ör. Endüstriyel Görüntü İşleme) gerçekleştirilir.
*   Bu süreç 4 alanın her biri için tekrarlanarak (4-fold LODO rotation) modelimizin alan-bağımsız genellenebilirliği ve ezberlemediği bilimsel olarak kanıtlanır.

### 4.2 Patent Ailesi Tabanlı Grup Bölümleme (Family-Stratified GroupKFold)
*   **Kritik Sızıntı Riski:** Aynı patent ailesine (`source_family_id` / `family_id`) ait patentler benzer teknik terim ve istemlere sahiptir. Eğer bir ailenin bir patenti eğitimde, diğeri testte yer alırsa model "aynı buluşu ezberler" ve sahte yüksek başarı elde eder.
*   **Protokol Kuralı:** Aynı patent ailesini paylaşan tüm patent ve pasajlar İSTİSNASIZ aynı grupta (fold) tutulmalıdır; asla eğitim ve test setleri arasında bölünemez.

### 4.3 Negatif Kontrol Sorguları (Negative Control Testing)
*   Sorgu setlerinde patent alanıyla tamamen ilgisiz negatif kontrol sorguları (ör. Q20: `quantum blockchain cryptocurrency`) çalıştırılır.
*   Modelin bu sorgulara hiçbir yüksek ilgi puanı üretmemesi ve düşük benzerlik skorları vermesi zorunludur.

---

## 5. Uygulama Zaman Çizelgesi ve Önkoşullar

Bu değerlendirme protokolünün işletilebilmesi için:
1.  Pilot verilerin (`data/staging/multidomain_v2/`) alan uygunluk filtresinden geçirilerek yalnızca doğrulanmış patentlerin ana korpusa dahil edilmesi.
2.  Her yeni alan için uzman teknik sorguların tanımlanması.
3.  İnsan etiketleme kuyruğunun genişletilerek gerçek insan etiketlerinin tamamlanması gerekmektedir.
