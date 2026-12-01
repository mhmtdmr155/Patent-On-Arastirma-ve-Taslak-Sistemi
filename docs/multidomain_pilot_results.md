# Çok Alanlı Pilot Korpus Sonuçları Raporu (Multidomain Pilot Results)
**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Görev Kodu:** PAT-0410-D01-V2-D01  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği)  
**Tarih:** 20.11.2026  
**Mimari İlke:** Yerel Öncelikli (Local-First), Sıfır Maliyetli (Zero-Cost), Bilimsel Dürüstlük ve Kanıtlı Raporlama  

---

## 1. Pilot Veri Toplama ve Düzeltme Özeti

PAT-0410-D01-V2-D01 görevi kapsamında, ChatGPT bağımsız denetiminin bulguları doğrultusunda çok alanlı patent pilot verileri ayrıntılı bir teknik ve bilimsel denetimden geçirilmiştir:
1. **İstem (Claims) Sayımı Düzeltmesi:** Önceki rapordaki taslak sayım hatası düzeltilmiş; diskteki ham HTML ve JSONL kayıtlarından gerçek istem sayısı **471** olarak kesinleştirilmiştir (D02: 156, D03: 143, D04: 172).
2. **Kayıpsız Veri Saklama:** İstemlerin yalnızca ilk 3 örneği değil; bağımsız/bağımlı ayrımı, istem numarası, tam metni (`claims`) ve tam açıklama metni (`description_text`) yerel staging JSONL kaydında kayıpsız olarak saklanmıştır.
3. **Alan Uygunluğu (Domain Scope) Denetimi:** 30 patentin tamamı teknik problem ve çözüm açısından incelenmiş; 15'i **IN_SCOPE**, 7'si **BORDERLINE**, 8'i ise **OUT_OF_SCOPE** olarak sınıflandırılmıştır.
4. **Staging İzolasyonu:** `data/staging/` klasörü `.gitignore` kapsamına alınarak GitHub'a ham veya staging verisi sızması %100 engellenmiştir. Ana 34 patentlik korpusa dokunulmamıştır.

---

## 2. Sayısal Metrikler ve Kota Uyumu

| Ölçüm Parametresi | İzin Verilen Tavan | Gerçekleşen Değer | Durum |
| :--- | :--- | :--- | :--- |
| **Toplam Pilot Patent Sayısı** | En fazla 30 patent | **30 patent** (10 x 3 alan) | **BAŞARILI** |
| **Alan Başına Patent Sayısı** | En fazla 10 patent | **10 patent** | **BAŞARILI** |
| **Toplam Ağ İndirme (Oturum)** | < 250 MB | **0.00 MB** (Yerel Önbellek / Cache Kullanıldı) | **BAŞARILI** |
| **Disk Ham HTML Boyutu** | < 1 GB | **12.18 MB** (12,773,382 bayt, 30 HTML) | **BAŞARILI** (Kota kullanım: %1.28) |
| **Staging JSONL Boyutu** | Yerel Staging | **2.11 MB** (2,212,800 bayt, Tam Metinli) | **BAŞARILI** (.gitignore korumalı) |
| **Mali Maliyet** | $0.00 (Sıfır Maliyet) | **$0.00** | **BAŞARILI** |
| **Kullanılan Bulut Servisi** | 0 (Yasak) | **0** (BigQuery, GCS vb. kullanılmadı) | **BAŞARILI** |

---

## 3. Alan Bazlı Dağılım, Doğrulanmış İstem Sayımı ve Alan Uygunluğu

Tüm 30 pilot patent için ham HTML ayrıştırılmış, istem numaralarının 1'den N'e ardışık olduğu doğrulanmış, bağımsız ve bağımlı istem ayrımı yapılmıştır:

| Alan Kodu | Alan Adı | Patent | İstem Oranı | Doğrulanmış İstem | Bağımsız İstem | Bağımlı İstem | IN_SCOPE | BORDERLINE | OUT_OF_SCOPE | Tescil Türü |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DOMAIN_02** | Batarya Yönetim Sistemleri | 10 | %100 | **156** | 26 | 130 | 7 | 2 | 1 | 10 GRANT (B2) |
| **DOMAIN_03** | Giyilebilir Sağlık Sensörleri | 10 | %100 | **143** | 18 | 125 | 4 | 2 | 4 | 10 GRANT (B2) |
| **DOMAIN_04** | Endüstriyel Görüntü İşleme | 10 | %100 | **172** | 26 | 146 | 4 | 3 | 3 | 10 GRANT (B2) |
| **TOPLAM** | **Çok Alanlı Pilot Staging** | **30** | **%100** | **471** | **70** | **401** | **15** | **7** | **8** | **30 GRANT (B2)** |

---

## 4. Dosya Kanıtları ve SHA-256 Özetleri

### 4.1 Staging JSONL Dosyası
*   **Dosya Yolu:** `data/staging/multidomain_v2/multidomain_patents.jsonl`
*   **Kayıt Sayısı:** 30 JSON satırı (Lossless: tam istem listesi `claims`, tam metin `claims_full_text`, tam açıklama `description_text`, kalite statüsü `staging_status`)
*   **Boyut:** 2,212,800 bayt (~2.11 MB)
*   **SHA-256:** `dcf348bbd970b8c34eb40f8e97946fcbce9582efd1369f244433a445e48f6796`

### 4.2 Staging Manifest Dosyası
*   **Dosya Yolu:** `data/staging/multidomain_v2/multidomain_pilot_manifest.json`
*   **Boyut:** 18,488 bayt
*   **SHA-256:** `658eb3336de5e6ac1baefa7a1e5968b22fd23d83462c796e6b2922d1008d8952`

### 4.3 Alan Uygunluğu Denetim Tablosu
*   **Dosya Yolu:** `artifacts/multidomain_domain_scope_audit.csv`
*   **İçerik:** 30 patentin her birinin teknik problemi, çözüm mekanizması, kaynak URL'si ve alan uygunluk statüsü gerekçesi.

---

## 5. Gerçek Başlıklar, Aile Bilgisi ve Alan Uygunluk Değerlendirmesi

Tüm patent bilgileri kaynaktan (Google Patents public mirror) okunarak doğrulanmış; önceki rapordaki şablon kalıntıları temizlenmiştir:

### 5.1 DOMAIN_02: Batarya Yönetim Sistemleri ve Enerji Depolama
1.  `US10664562B2`: "Battery state of charge tracking, equivalent circuit selection and benchmarking" | Aile ID: 51389002 | İstem: 22 (4 Bğsz, 18 Bğml) | **IN_SCOPE** (Doğrudan BMS batarya şarj durumu takibi)
2.  `US8548761B2`: "Method for measuring SOC of a battery management system and the apparatus thereof" | Aile ID: 41336127 | İstem: 15 (3 Bğsz, 12 Bğml) | **IN_SCOPE** (BMS akım ve gerilim tabanlı SOC ölçümü)
3.  `US6983212B2`: "Battery management system and method" | Aile ID: 26974800 | İstem: 2 (2 Bğsz, 0 Bğml) | **IN_SCOPE** (Hücre düzeyinde akım dengeleme kontrolü)
4.  `US9136717B2`: "Semiconductor integrated circuit" | Aile ID: 44656216 | İstem: 19 (3 Bğsz, 16 Bğml) | **BORDERLINE** (Şarj entegre devre koruması; algoritmadan çok silikon donanım)
5.  `US8816644B2`: "Interrupting the charging status of a rechargeable battery" | Aile ID: 50681075 | İstem: 17 (2 Bğsz, 15 Bğml) | **IN_SCOPE** (Zamanlayıcı kontrollü şarj kesme mekanizması)
6.  `US9847656B2`: "Energy storage system and method for driving the same" | Aile ID: 53775789 | İstem: 16 (2 Bğsz, 14 Bğml) | **IN_SCOPE** (Enerji depolama sistemi batarya izleme kontrolü)
7.  `US9583960B2`: "Method for optimally charging an electrochemical battery" | Aile ID: 45999813 | İstem: 10 (1 Bğsz, 9 Bğml) | **IN_SCOPE** (Elektrokimyasal akümülatör optimize şarj profili)
8.  `US10361578B2`: "Techniques for controlling current during power up in hot swap controllers" | Aile ID: 64097444 | İstem: 20 (3 Bğsz, 17 Bğml) | **BORDERLINE** (Devre kartlarında akım sınırlama; kimyasal bataryadan çok genel güç elektroniği)
9.  `US9373966B2`: "Wireless power and communication systems using magnetic vector potential" | Aile ID: 54007204 | İstem: 26 (4 Bğsz, 22 Bğml) | **OUT_OF_SCOPE** (Manyetik vektör potansiyelli kablosuz güç aktarımı; batarya yönetimi değil)
10. `US9018907B2`: "Method for precise power prediction for battery packs" | Aile ID: 43708969 | İstem: 9 (2 Bğsz, 7 Bğml) | **IN_SCOPE** (Elektrikli araç çekiş bataryası güç kestirimi)

### 5.2 DOMAIN_03: Giyilebilir Sağlık Sensörleri ve Fizyolojik Sinyal İzleme
11. `US10136819B2`: "Short-wave infrared super-continuum lasers and similar light sources for imaging applications" | Aile ID: 51021943 | İstem: 23 (3 Bğsz, 20 Bğml) | **OUT_OF_SCOPE** (Süper-sürekli lazer ışık kaynakları; giyilebilir sensör değil, kaba optik masa sistemi)
12. `US9962088B2`: "Non-invasive diagnostic device based on audiometric analysis" | Aile ID: 51988121 | İstem: 6 (1 Bğsz, 5 Bğml) | **BORDERLINE** (El tipi odyometrik rezonans teşhis cihazı; invaziv değil ancak giyilebilir/vücuda takılabilir değil)
13. `US10729337B2`: "Device and method for non-invasive left ventricular end diastolic pressure (LVEDP) measurement" | Aile ID: 57218395 | İstem: 23 (3 Bğsz, 20 Bğml) | **BORDERLINE** (Sol ventrikül basınç tahmini; klinik tanı cihazı niteliğinde)
14. `US10485434B2`: "Non-invasive and non-occlusive blood pressure monitoring devices and methods" | Aile ID: 59385846 | İstem: 14 (1 Bğsz, 13 Bğml) | **IN_SCOPE** (Vücut uzvuna takılan manşonsuz sürekli tansiyon ölçüm sensörü)
15. `US10856754B2`: "Intrauterine balloon apparatus, system, and method for augmenting uterine birthing forces during parturition" | Aile ID: 55960666 | İstem: 10 (1 Bğsz, 9 Bğml) | **OUT_OF_SCOPE** (Doğuma yardımcı cerrahi rahim içi balon; fizyolojik giyilebilir sağlık sensörüyle tamamen ilgisiz)
16. `US10912469B2`: "Electronic fitness device with optical cardiac monitoring" | Aile ID: 64014323 | İstem: 16 (2 Bğsz, 14 Bğml) | **IN_SCOPE** (Optik PPG kalp izlemeli giyilebilir fitness bilekliği)
17. `US10123700B2`: "Ophthalmic apparatus and alignment method for ophthalmic apparatus" | Aile ID: 61241017 | İstem: 8 (2 Bğsz, 6 Bğml) | **OUT_OF_SCOPE** (Masaüstü klinik oftalmoloji göz muayene cihazı; giyilebilir değil)
18. `US9848784B2`: "Method for determining the physical and/or psychological state of a subject" | Aile ID: 45655547 | İstem: 17 (1 Bğsz, 16 Bğml) | **IN_SCOPE** (Giyilebilir sensörden kalp atım hızı değişkenliği - HRV analizi)
19. `US10206584B2`: "Optical coherence tomography probe for crossing coronary occlusions" | Aile ID: 54151240 | İstem: 15 (1 Bğsz, 14 Bğml) | **OUT_OF_SCOPE** (Damar içi tıkanıklıkları geçmek için cerrahi kateter probu; invaziv ameliyat donanımı, giyilebilir sensör değil)
20. `US10646124B2`: "Pulse measurement device, pulse measurement method, and pulse measurement program" | Aile ID: 50278064 | İstem: 11 (3 Bğsz, 8 Bğml) | **IN_SCOPE** (Fotopletismografi ile nabız dalgası ölçüm cihazı)

### 5.3 DOMAIN_04: Endüstriyel Görüntü İşleme ve Otomatik Hata/Kusur Tespiti
21. `US10282830B2`: "Apparatus for image contrast enhancement and method, electronic equipment" | Aile ID: 53523436 | İstem: 15 (3 Bğsz, 12 Bğml) | **BORDERLINE** (Genel görüntü kontrast iyileştirme; doğrudan fabrika üretim hata denetimi değil)
22. `US9710892B2`: "Image enhancement method and image processing apparatus thereof" | Aile ID: 58558617 | İstem: 10 (2 Bğsz, 8 Bğml) | **BORDERLINE** (Genel dijital görüntü keskinleştirme filtresi)
23. `US10311559B2`: "Information processing apparatus, information processing method, and storage medium" | Aile ID: 56141708 | İstem: 13 (4 Bğsz, 9 Bğml) | **IN_SCOPE** (Üretilen parçalarda hata tespit sonucu ve açıklama gerekçesi sunan denetim aparatı)
24. `US10593036B2`: "Sperm inspection method and device" | Aile ID: 54071903 | İstem: 16 (3 Bğsz, 13 Bğml) | **OUT_OF_SCOPE** (Biyolojik sperm hareketliliği analizi; endüstriyel üretim hattı kusur denetimi değil)
25. `US9898818B2`: "Automated measurement of changes in retinal, retinal pigment epithelial, or choroidal disease" | Aile ID: 52390241 | İstem: 21 (2 Bğsz, 19 Bğml) | **OUT_OF_SCOPE** (Tıbbi retina hastalık ilerleme ölçümü; klinik medikal görüntüleme)
26. `US10192305B2`: "Method and system for analyzing test image" | Aile ID: 64459972 | İstem: 23 (3 Bğsz, 20 Bğml) | **IN_SCOPE** (Üretilen devre/parçalarda otomatik optik hata tespiti - AOI)
27. `US9953408B2`: "Methods for monitoring components" | Aile ID: 57326282 | İstem: 18 (2 Bğsz, 16 Bğml) | **IN_SCOPE** (Türbin motoru dış yüzey kusur ve kaplama denetimi)
28. `US10706530B2`: "Object detection" | Aile ID: 65631306 | İstem: 20 (3 Bğsz, 17 Bğml) | **BORDERLINE** (Genel bilgisayarlı görü nesne tespit sınırlayıcı kutuları; üretim hattı kusur denetimi değil)
29. `US10068326B2`: "System and method for enhancing visual inspection of an object" | Aile ID: 59751487 | İstem: 18 (3 Bğsz, 15 Bğml) | **IN_SCOPE** (Nesnelerin yüzey kusurlarını belirlemek için optik denetim sistemi)
30. `US9875540B2`: "Generation of a patient-specific anatomical atlas" | Aile ID: 48790442 | İstem: 18 (3 Bğsz, 15 Bğml) | **OUT_OF_SCOPE** (Hastaya özgü anatomik atlas eşleme; tıbbi radyoloji)

---

## 6. Bilimsel Değerlendirme ve İzolasyon Protokolü

1. **Alan Dışı (OUT_OF_SCOPE) ve Sınırda (BORDERLINE) Patentler:**
   * Bilimsel dürüstlük gereği, sayı 10'a tamamlansın diye alan dışı patentler ana korpusa zorla dahil edilmeyecektir.
   * Bu kayıtlar silinmemiştir; izlenebilirlik amacıyla staging alanında `OUT_OF_SCOPE` ve `BORDERLINE` olarak etiketlenerek saklanmaktadır.
2. **Resmi Kaynak Ayrımı:**
   * Alınan aile kimlikleri Google Patents açık ayna verisinden (`source_family_id`) okunmuş olup, resmi USPTO patent sınavı continuation soy kütüğü yerine doğrudan ikame edilmemektedir.
3. **Korpus İzolasyonu:**
   * Aktif 34 patentlik akıllı sulama korpusu (`data/processed/patents.jsonl`) ve 680 etiketleme çifti (`data/annotations/labeling_queue.csv`) kesinlikle değiştirilmemiştir.
