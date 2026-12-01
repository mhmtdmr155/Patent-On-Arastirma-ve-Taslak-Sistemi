# Çok Alanlı Patent Korpusu Stratejisi (Multidomain Corpus Strategy)
**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Görev Kodu:** PAT-0410-D01-V2  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği)  
**Tarih:** 20.11.2026  
**Mimari İlke:** Yerel Öncelikli (Local-First), Sıfır Maliyetli (Zero-Cost), Bilimsel Bütünlük  

---

## 1. Giriş ve Bilimsel Genişleme Amacı

Bu belge, patent ön araştırma ve patent taslağı hazırlama sistemimizin tek bir alana (akıllı sulama) bağımlı kalmasını önlemek, bilgi erişim (information retrieval) algoritmalarının farklı terminolojik yoğunluklardaki davranışını ölçmek ve ileride geliştirilecek makine öğrenmesi modellerinin alanlar arası genellenebilirliğini (cross-domain generalizability) değerlendirmek amacıyla hazırlanan 4 alanlı korpus stratejisini tanımlar.

---

## 2. Dört Teknik Alanın Tanımı ve Kapsamı

### 2.1 DOMAIN_01: Akıllı Sulama ve Toprak Nem Sensörleri (Mevcut Ana Korpus)
*   **Tanım:** Tarımsal arazilerde ve seralarda toprak nemi, tuzluluk, sıcaklık ölçümü yapan sensörler, kablosuz sensör ağları (WSN, LoRa), otomatik vana kontrolü ve evapotranspirasyon bazlı sulama algoritmaları.
*   **Birincil CPC / IPC Sınıfları:** `A01G 25/16` (sulama kontrolü), `G01N 33/24` (toprak analizi), `G01N 27/04` (elektriksel direnç/TDR), `A01G 25/00`.
*   **Tipik Arama Sorguları:** "soil moisture sensor wireless irrigation control", "TDR volumetric water content probe", "evapotranspiration automated valve scheduler".
*   **Kapsam İçi Örnekler:** Kapasitif toprak nem probları, güneş enerjili sulama vanası, damla sulama otomasyonu.
*   **Kapsam Dışı Örnekler:** Şehir şebekesi su arıtma tesisleri, hidroelektrik baraj kontrol sistemleri.

### 2.2 DOMAIN_02: Batarya Yönetim Sistemleri ve Enerji Depolama (Yeni Alan 1)
*   **Tanım:** Lityum-iyon ve yeni nesil batarya paketlerinde şarj durumu (State of Charge - SOC), sağlık durumu (State of Health - SOH) tahmini, hücre dengeleme (cell balancing), termal yönetim ve aşırı şarj/deşarj koruma sistemleri.
*   **Birincil CPC / IPC Sınıfları:** `H01M 10/42` (akümülatör kontrol/koruma), `H01M 10/48` (akümülatör ölçüm/test), `H02J 7/00` (şarj ve dengeleme devreleri), `B60L 58/10` (elektrikli araç batarya kontrolü).
*   **Tipik Arama Sorguları:** "battery state of charge estimation equivalent circuit", "cell balancing circuit lithium ion battery pack", "thermal runaway protection battery management system".
*   **Kapsam İçi Örnekler:** Genişletilmiş Kalman Filtresi (EKF) ile SOC hesabı, aktif hücre dengeleme anahtarları, batarya paketi sigorta kontrolü.
*   **Kapsam Dışı Örnekler:** Sabit trafo merkezleri, kömür santrali buhar türbinleri, mekanik volan (flywheel) kinetik depolama.

### 2.3 DOMAIN_03: Giyilebilir Sağlık Sensörleri ve Fizyolojik Sinyal İzleme (Yeni Alan 2)
*   **Tanım:** İnsan vücuduna takılan, yapıştırılan veya taşınan; EKG, fotopletismografi (PPG/SpO2), nabız, deri iletkenliği (GSR), vücut ısısı ve sürekli glikoz takibi (CGM) yapan biyomedikal cihazlar ve gürültü filtreleme yöntemleri.
*   **Birincil CPC / IPC Sınıfları:** `A61B 5/00` (biyomedikal ölçüm), `A61B 5/024` (nabız/PPG ölçümü), `A61B 5/145` (glikoz/biyokimyasal izleme), `G16H 40/67` (uzaktan hasta izleme).
*   **Tipik Arama Sorguları:** "wearable photoplethysmography sensor motion artifact reduction", "continuous glucose monitoring subcutaneous patch", "wearable ECG patch wireless physiological monitoring".
*   **Kapsam İçi Örnekler:** Akıllı saat PPG optik sensörü, yapışkanlı kablosuz EKG bandı, non-invaziv laktat sensörü.
*   **Kapsam Dışı Örnekler:** Hastane tipi MR (Manyetik Rezonans) cihazları, dişçi koltukları, ameliyathane anestezi makineleri.

### 2.4 DOMAIN_04: Endüstriyel Görüntü İşleme ve Otomatik Hata Tespiti (Yeni Alan 3)
*   **Tanım:** Üretim hatlarında, metal sac, cam, tekstil veya elektronik kart (PCB) yüzeylerindeki çizik, çatlak, leke, montaj hatası ve deformasyonları kamera, lazer ve derin öğrenme/bilgisayarla görme algoritmalarıyla gerçek zamanlı tespit eden sistemler.
*   **Birincil CPC / IPC Sınıfları:** `G06T 7/00` (görüntü analizi/kusur tespiti), `G01N 21/88` (optik yüzey muayenesi), `B07C 5/342` (optik ayıklama), `G06T 7/70` (konum belirleme).
*   **Tipik Arama Sorguları:** "automated optical inspection PCB surface defect detection", "machine vision surface scratch inspection lighting", "deep learning defect classification manufacturing line".
*   **Kapsam İçi Örnekler:** PCB lehim kontrolü için AOI sistemi, tekstil kumaş dokuma hatası kamerası, metal boru kaynak dikişi çatlak muayenesi.
*   **Kapsam Dışı Örnekler:** Güvenlik mobese kameraları, yüz tanıma kapı kilitleri, video oyunu hareket algılayıcıları.

---

## 3. Patent Seçim ve Kabul Kuralları

Yeni alanlardan korpusa dahil edilecek aday patentler aşağıdaki 6 zorunlu kabul kuralını sağlamalıdır:

1.  **Tam Metin ve İstem Bütünlüğü:** Belgenin özeti (abstract), ayrıntılı açıklaması (description) ve en az 1 bağımsız istemi (independent claim) eksiksiz mevcut olmalıdır. İstem içermeyen kaynaklar reddedilir.
2.  **Belge Türü Açıklığı (Document Kind):** Tescil patentleri (`B1`/`B2` - GRANT) ile yayınlanmış patent başvuruları (`A1` - APPLICATION_PUBLICATION) şemada kesin olarak ayrıştırılmalıdır.
3.  **Patent Ailesi ve Başvuru Numarası:** Patentin resmi başvuru numarası ve varsa patent ailesi kimliği (`family_id`) kaydedilmeli; aynı buluş ailesine ait patentler değerlendirme aşamasında aynı grupta toplanmalıdır.
4.  **Asgari Metin Eşikleri:** Açıklama metni >500 kelime, özet metni >20 kelime olmalıdır.
5.  **Dil Standartı:** Teknik terimlerin homojenliği ve BM25/vektör analizlerinin tutarlılığı için metinler İngilizce (`en`) olmalıdır.
6.  **Sıfır Maliyetli İndirme:** Veriler yalnızca açık kaynaklardan, nezaket gecikmeli yerel betiklerle çekilmelidir.

---

## 4. Korpus İzolasyonu ve Aşamalılık İlkesi

*   **Aşama 1 (Mevcut Durum - Staging):** DOMAIN_02, DOMAIN_03 ve DOMAIN_04 pilot patentleri kesinlikle `data/staging/multidomain_v2/` klasöründe izole tutulur.
*   **Aşama 2 (Koruma):** Aktif 34 patentlik akıllı sulama korpusu (`data/processed/patents.jsonl` ve `chunks.jsonl`) ve 680 adaylık etiketleme kuyruğu (`data/annotations/labeling_queue.csv`) kesinlikle değiştirilmez.
*   **Aşama 3 (Gelecek Entegrasyon):** Yeni alanlar için insan etiketleme protokolü tamamlanıp ChatGPT denetiminden onay alındıktan sonra, 4 alanlı birleşik korpus oluşturulacaktır.
