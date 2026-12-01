# DOMAIN-AGNOSTIC PATENT DISCOVERY ARCHITECTURE
**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi)  
**Doküman Kodu:** ARC-0610-D01  
**Sürüm:** 2.0.0 (PAT-0610-D01 İtibarıyla)

---

## 1. MİMARİ VİZYON VE FELSEFE

Bu sistem yalnızca belirli birkaç teknik alanla sınırlı bir akademik oyuncak veya prototip değildir. Projenin nihai hedefi; kullanıcının getirdiği buluş özeti ve istem taslağı hangi teknik alanda olursa olsun (CPC A-H tüm sınıflar), yerel ve açık patent kaynaklarında güvenilir bir ön araştırma yürüten, ilgili belgeleri bulan ve kapsam sınırlılıklarını bilimsel dürüstlükle raporlayan genel amaçlı bir patent keşif motoru olmaktır. (Not: ML yeniden sıralayıcı insan etiketleri toplanana dek `ML_NOT_TRAINED` durumundadır.)

Sistem 4 veya 7 alana kilitlenmez. 7 öncelikli kıyaslama alanı (`DOMAIN_01`: Akıllı Sulama, `DOMAIN_02`: Batarya Yönetimi, `DOMAIN_03`: Giyilebilir Sağlık, `DOMAIN_04`: Endüstriyel Görüntü İşleme, `DOMAIN_05`: Yazılım/Yapay Zekâ/Siber Güvenlik, `DOMAIN_06`: Robotik/IoT/Otomasyon, `DOMAIN_07`: Biyoteknoloji/Kimya/Malzeme Bilimi) sistemin çok alanlı performansını ölçmek için kullanılan başlangıç çekirdeğidir. Bu alanların dışındaki herhangi bir teknik konu `OTHER_TECHNICAL_DOMAIN` olarak etiketlenir ve açık arama mimarisi üzerinden işlenir.

---

## 2. ÜÇ KATMANLI KEŞİF PİRAMİDİ (THREE-TIER DISCOVERY PYRAMID)

```
+-------------------------------------------------------------+
|                      KULLANICI ARAYÜZÜ                      |
|   Streamlit (TECHNICAL_EVIDENCE_SEARCH + BROAD_DISCOVERY)   |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|        KATMAN B: DOĞRULANMIŞ TAM METİNLİ YEREL KORPUS        |
|  - V1 (34/1,504), V2 (109/5,438), V3 (609 Patent / 37,506 Pasaj)|
|  - İstem + Açıklama Kalite Ayrımı (575 Verified + 34 Desc)  |
|  - BM25 Hiyerarşik İndeks (ML Yeniden Sıralama: Beklemede)  |
+-------------------------------------------------------------+
                              | (Yerel Eşleşme Yetersizse / Keşif İçin)
                              v
+-------------------------------------------------------------+
|             KATMAN A: GENİŞ METADATA KATALOĞU               |
|  - SQLite FTS5 Yerel Katalog: 26,857 Benzersiz Patent       |
|  - 26,248 Metadata-Only + 609 Tam Metin Bağlantılı Kayıt    |
|  - Başlık, Başvuru Sahibi, CPC/IPC, Tarih & Alan Filtreleri |
+-------------------------------------------------------------+
                              | (Harici Tamamlama Planı)
                              v
+-------------------------------------------------------------+
|       KATMAN C: HARİCİ AÇIK KAYNAK TAMAMLAMA (FALLBACK)     |
|  - USPTO Open Data Portal / Google Patents (Sözleşme Katmanı)|
|  - Talep Doğrultusunda Kota Kontrollü Doğrulama (Aktif Değil)|
+-------------------------------------------------------------+
```

### Katman B (Doğrulanmış Yerel Korpus)
- Yerel diskte tam metin olarak bulunan, istem ve açıklamaları ayrıştırılmış, kalite kontrolünden geçmiş ve pasajlara bölünmüş patentler.
- Anlık milisaniye seviyesinde BM25 araması ve ML reranking bu katmanda çalışır.
- Çevrimdışı (offline) ve sıfır maliyetle çalışır.

### Katman A (Geniş Metadata Kataloğu)
- Milyonlarca patentin başlık, özet, CPC sınıfı, başvuru ve yayın tarihlerini içeren hafif metadata dizini.
- Kullanıcı sorgusunun yerel korpusta az temsil edilen bir CPC sınıfına ait olduğunu tespit ettiğinde aday patent numaralarını belirler.

### Katman C (Harici Açık Kaynak Tamamlama)
- Katman A tarafından belirlenen aday patentlerin tam metinlerini sıfır maliyetli açık API ve aynalardan kota kontrollü olarak çeker.
- Çekilen metinler yerel Katman B'ye eklenerek korpus dinamik olarak zenginleştirilir.

---

## 3. ÇOK ETİKETLİ ALAN TAKSONOMİSİ (MULTI-LABEL DOMAIN TAXONOMY)

Modern patentler sıklıkla disiplinlerarasıdır (örneğin elektrikli araç bataryası hem `DOMAIN_02: BATTERY_MANAGEMENT` hem de `DOMAIN_07: CYBER_PHYSICAL_SYSTEMS` veya otomotiv sınıfına girebilir). Bu nedenle patentler tek bir alana zorlanmaz:

1. `primary_domain`: Temel odak alanı (ör. `DOMAIN_02`).
2. `domain_tags`: İlişkili tüm teknik alanlar (ör. `["DOMAIN_02", "DOMAIN_07", "OTHER_TECHNICAL_DOMAIN"]`).
3. `cpc_codes`: Resmi CPC sınıfları (ör. `["H01M10/42", "B60L58/10", "G01R31/36"]`).

---

## 4. KAPSAM SÖZLEŞMESİ VE BİLİMSEL DÜRÜSTLÜK (COVERAGE CONTRACT)

Patent araştırmasında hiçbir zaman "Sistemde benzer patent bulunamadı, dolayısıyla buluşunuz kesinlikle yenidir" iddiasında bulunulamaz. Bu hukuken yanıltıcı, bilimsel olarak geçersizdir.

Sistem her arama yanıtında bir `CoverageReport` üretir:
- **Taranan Kaynaklar:** Katman B yerel korpus, Katman A metadata dizini, harici aynalar.
- **Temsil Düzeyi:** Sorgulanan CPC sınıfının mevcut veri tabanındaki kapsama oranı (`WELL_COVERED`, `PARTIAL_COVERAGE`, `SPARSE_COVERAGE`, `UNCOVERED`).
- **Açık Yasal Uyarı:** "Bu sistem yerel/kısmi patent kaynaklarını taramaktadır; resmi patent incelemesi (TÜRKPATENT, USPTO, EPO) veya hukuki yenilik/patentlenebilirlik tescil görüşü yerine geçmez."
