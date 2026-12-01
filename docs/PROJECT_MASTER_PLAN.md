# PROJE ANA PLANI VE BİLİMSEL YOL HARİTASI (PROJECT MASTER PLAN)

**Proje Kodu:** PAT-0500-D03  
**Proje Adı:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği Bölümü)  
**Proje Niteliği:** Bireysel Lisans Bitirme Projesi  
**Bağımsız Denetçi:** ChatGPT  
**Yerel Model & Geliştirme:** Google Antigravity / Gemini (Flash High)  

---

## 1. AKADEMİK AMAÇ VE NİHAİ VİZYON

Bu bitirme projesinin temel amacı; kullanıcının getirdiği buluş hangi teknik alanda olursa olsun, sistemin erişebildiği yerel ve harici patent kaynaklarında güvenilir bir patent ön araştırması yapması, ilgili patent belgelerini bulması, kendi eğitilmiş makine öğrenmesi (ML) modeliyle yeniden sıralaması (reranking), araştırma kapsamını ve sınırlamalarını şeffaf bir Kapsam Raporu (CoverageReport) ile açıklaması ve doğrulanmış ön teknik kanıtlarına dayalı RAG destekli patent taslağı hazırlamasıdır.

Sistem belirli 4 veya 7 kategoriye hapsedilmeyecek; genel amaçlı teknik buluş sorgularını kabul edebilen, alan-bağımsız (domain-agnostic) ve çok etiketli (multi-label) patent arama mimarisine sahip olacaktır.

---

## 2. ÜÇ VERİ KATMANI MİMARİSİ

Sistem, patent evrenini üç katmanlı hiyerarşik veri modeliyle yönetir:

```
┌─────────────────────────────────────────────────────────────────┐
│ KATMAN A: PATENT METADATA VE AİLE KATALOĞU (Geniş Ölçek)        │
│ 25.000 - 100.000+ patent başlığı, özeti, CPC/IPC, başvuru/yayın │
│ numarası, aile bağları ve erişim durumu                        │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ KATMAN B: DOĞRULANMIŞ TAM METİN KORPUSU (Yerel Çekirdek)        │
│ Başlık, özet, bağımsız/bağımlı istemler, detaylı açıklama,     │
│ doğrulanmış SHA-256 ve bölümlere duyarlı pasaj indeksleri       │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ KATMAN C: İHTİYAÇ ANINDA DIŞ KAYNAK KEŞFİ (Harici Keşif)        │
│ Yerel korpusta eşleşme yetersiz olduğunda API/Bulk kaynaklarına │
│ kontrollü, gizlilik korumalı ve izinli erişim fallback'i       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. BAŞLANGIÇ KATEGORİLERİ VE ÇOKLU ETİKET (MULTI-LABEL) YAPISI

Sistemde tanımlanan 7 kategori, sistemi sınırlayan katı duvarlar değil, kullanıcı arayüzü ve ilk model değerlendirmesi için başlangıç etiketleridir:

1. **DOMAIN_01:** Akıllı Sulama ve Toprak Nem Sensörleri (Aktif 34 patentlik referans korpusu).
2. **DOMAIN_02:** Batarya Yönetim Sistemleri ve Enerji Depolama.
3. **DOMAIN_03:** Giyilebilir Sağlık Sensörleri ve Fizyolojik Sinyal İzleme.
4. **DOMAIN_04:** Endüstriyel Görüntü İşleme ve Otomatik Kusur Tespiti.
5. **DOMAIN_05:** Yazılım ve Bilgisayar Sistemleri (Siber güvenlik, dağıtık sistemler, veri tabanı).
6. **DOMAIN_06:** Teknoloji, Elektronik, IoT ve Robotik.
7. **DOMAIN_07:** Bilimsel Araştırma Teknolojileri (Laboratuvar, spektrometre, analiz cihazları).
8. **OTHER_TECHNICAL_DOMAIN:** Kategori dışı genel teknik buluşlar (ör. denizaltı yakıt hücreleri, tekstil kimyasal işlemleri).

### Çoklu Etiket Kuralı:
Bir patent birden çok kategoride yer alabilir (ör. akıllı saat: HEM giyilebilir sağlık HEM IoT/elektronik). Tekilleştirilmiş patent kaydı fiziksel olarak yalnızca bir kez saklanır; `domain_tags` dizisi içinde birden çok alan etiketi taşır.

---

## 4. VERİ BÜYÜTME VE ÖLÇEKLENME YOL HARİTASI

| Faz | Hedef Kapsam | Veri Türü | Öncelikli Alanlar | Doğrulama & Bütçe |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline V1 (Dondurulmuş)** | 34 Patent / 1,504 Pasaj | Tam Metin (HTML) | Sulama (34) | $0.00 / Tam Yerel (SHA-256 Sabit) |
| **V2 Preview (D03-R02)** | 109 Patent / 5,438 Pasaj | Tam Metin (HTML + HUPD) | Sulama (34), Batarya, Sağlık, Vizyon | $0.00 / Tam Yerel |
| **FAZ A (`PAT-0600`/`0610`)** | 26,857 Kayıt (`patent_catalog.sqlite`) | Metadata + Tam Metin Bağlantılı | Tüm alanlar (CPC A-H, FTS5) | Kota kontrollü / PRAGMA & SHA-256 |
| **FAZ B (`PAT-0610-D01`)** | +500 Yeni Tam Metin (`General V3`: 609 Patent / 37,506 Pasaj) | Doğrulanmış İstem + Açıklama (HUPD) | Yazılım/YZ (200), Robotik/IoT (150), Kimya/Malzeme (150) | Bütçe <250MB ağ / <1GB disk, sıfır çakışma |
| **FAZ C** | 50,000 - 100,000 | Genişletilmiş Katalog | Dünya çapında patentler | İlişki & atıf grafı |
| **FAZ D** | 5,000 - 10,000 | Ölçekli Tam Metin Korpusu| Tüm 7 alan ve genel konular | BM25 + ML ölçekleme |

---

## 5. ÖZGÜN BİLİMSEL KATKI: BM25 + KENDİ EĞİTİLMİŞ ML MODELİ

Projenin temel akademik katkısı, genel amaçlı arama motoru kütüphanelerine yaslanmak yerine **kendi makine öğrenmesi patent ilgililik modelini** geliştirmektir.

```
Kullanıcı Teknik Sorgusu
        │
        ▼
┌──────────────────────────────┐
│ BM25Okapi Pasaj İndeksi       │ ──► Top-20 / Top-50 İlk Aday Havuzu
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ Özellik Mühendisliği         │ ──► BM25 skoru, başlık/özet/istem örtüşmesi,
│ (Feature Extraction)         │     CPC yakınlığı, teknik problem benzerliği
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ Kendi Eğitilmiş ML Reranker  │ ──► Pointwise / Pairwise Yeniden Sıralama
│ (Random Forest / GBDT / MLP) │     (İnsan Etiketleriyle Eğitilmiş)
└──────────────┬───────────────┘
               │
               ▼
Top-5 Nihai Öncelikli Patentler + Kapsam Raporu (CoverageReport)
```

### Bilimsel Etiketleme ve Eğitim İlkesi:
- **0 = İlgisiz**, **1 = Kısmen İlgili**, **2 = Doğrudan İlgili**.
- Asistan kesinlikle kullanıcı yerine sentetik/yapay etiket üretemez.
- İnsan etiketleme tamamlanmadan ve bağımsız kabul kapısı geçilmeden model EĞİTİLEMEZ.
- Model eğitimi aşamasına gelindiğinde eğitim izole veri bölünmeleriyle (train/validation/test) ve aile sızıntısı engellenerek yapılacaktır.

---

## 6. RAG VE DÖRT BÖLÜMLÜ PATENT TASLAĞI KATMANI

Model eğitimi ile patent taslağı hazırlama iki ayrı katmandır:
1. **Arama ve Sıralama:** BM25 + Kendi ML Modeli.
2. **Taslak Metni Üretimi:** Retrieval-Augmented Generation (RAG) + Hazır LLM.

### Akademik Dört Bölümlü Taslak Şeması:
1. **Teknik Alan ve Buluşun Arka Planı (Prior Art):** Buluşun ait olduğu alan ve mevcut teknik durum.
2. **Buluşun Özeti ve Çözdüğü Teknik Problem:** Mevcut tekniğin yetersiz kaldığı problem ve buluşun çözümü.
3. **Ayrıntılı Açıklama ve Uygulama Örnekleri (Embodiments):** Buluşun bileşenleri, çalışma prensipleri ve alternatif varyasyonları.
4. **Taslak Patent İstemleri (Draft Claims):** En az bir bağımsız istem ve hiyerarşik bağımlı istemler.

### Taslak Güvenlik Kuralları:
- Halüsinasyon veya sahte patent numarası kullanımı yasaktır.
- RAG yalnızca doğrulanmış patent pasajlarından beslenir.
- Kullanıcının buluşu mevcut patentlerin kopyası olarak yazılamaz; mevcut teknik ile buluş net biçimde ayrılır.

---

## 7. GÜVENLİK, GİZLİLİK VE ETİK İLKELER

- **Kişisel Buluş Gizliliği:** Kullanıcının yayımlanmamış buluş taslağı asla dış servislere gönderilmez, PUBLIC depoya sızdırılmaz (LOCAL-FIRST).
- **Hukuki Çekince:** Sistem hiçbir koşulda kesin hukuki patentlenebilirlik veya ihlal garantisi veremez.
- **Sıfır Maliyet:** Ücretli bulut hizmetleri (BigQuery, GCS, Dataproc vb.) kullanılmaz.
- **Git Güvenliği:** Gün içinde push yapılmaz; gün sonunda 13 adımlı güvenlik protokolü ve kullanıcı onayı uygulanır.
