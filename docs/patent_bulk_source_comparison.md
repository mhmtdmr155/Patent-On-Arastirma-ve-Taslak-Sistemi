# Toplu Patent Veri Kaynakları Bilimsel Karşılaştırma Raporu
**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi  
**Görev Kodu:** PAT-0410-D01-V2  
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği)  
**Tarih:** 20.11.2026  
**Mimari İlke:** Yerel Öncelikli (Local-First), Sıfır Maliyetli (Zero-Cost), Bilimsel Bütünlük  

---

## 1. Giriş ve Araştırma Amacı

Bu rapor, patent ön araştırma ve taslak hazırlama sistemimizin mevcut 34 patentlik akıllı sulama korpusunun ötesine geçirilmesi sürecinde, dünya çapında erişilebilir toplu patent veri kaynaklarını sistematik, bilimsel ve mühendislik ölçütleriyle karşılaştırmaktadır. 

Bitirme projesinin temel kısıtları doğrultusunda:
1. **Sıfır Maliyet (Zero-Cost):** Lisans ücreti, bulut işlem maliyeti veya API kullanım ücreti gerektirmeyen yöntemler tercih edilecektir.
2. **Yerel Öncelikli (Local-First):** Dış bulut bağımlılıkları (BigQuery, AWS, GCP Dataproc vb.) yerine yerel iş istasyonunda çalıştırılabilen veri formatları benimsenecektir.
3. **Tam Metin ve İstem Erişimi (Full-Text & Claims):** Yalnızca özet (abstract) içeren veri setleri patent taslağı hazırlama ve istem analizi için yetersizdir; bağımsız/bağımlı istemleri ve ayrıntılı açıklamayı (description) eksiksiz sunan kaynaklar esastır.
4. **Patent Ailesi ve Başvuru Bağlantıları:** Değerlendirme veri sızıntısını (evaluation data leakage) engellemek adına patent ailelerinin (family ID) ve başvuru numaralarının (application number) tespit edilebilir olması şarttır.

---

## 2. İncelenen Toplu Patent Veri Kaynakları

Aşağıdaki 6 ana kurumsal ve akademik açık patent veri kaynağı ile ek 1 doğal dil işleme veri seti ayrıntılı olarak incelenmiştir:

1. **HUPD (Harvard USPTO Patent Dataset):** Harvard Üniversitesi tarafından yayınlanan büyük ölçekli patent başvuru veri seti.
2. **USPTO PatentsView (Yeni ODP Altyapısı):** ABD Patent ve Marka Ofisi'nin açık veri portalı ve ilişkisel tabloları.
3. **USPTO PTGRXML (Patent Grant Full Text with Embedded XML):** USPTO tarafından haftalık yayınlanan tescilli patent tam metin XML arşivleri.
4. **USPTO APPXML (Patent Application Full Text with Embedded XML):** USPTO tarafından haftalık yayınlanan patent başvurusu tam metin XML arşivleri.
5. **Google Patents Public Data (BigQuery / Public Cloud):** Google tarafından barındırılan global patent veri ambarı.
6. **EPO OPS (European Patent Office Open Patent Services):** Avrupa Patent Ofisi'nin RESTful web servisleri.
7. **BIGPATENT:** Doğal dil özetleme (abstractive summarization) amaçlı akademik veri seti.

---

## 3. Sistematik Karşılaştırma Matrisi

| Karşılaştırma Boyutu | HUPD (Harvard) | USPTO PatentsView (ODP) | USPTO PTGRXML (Tescil) | USPTO APPXML (Başvuru) | Google Patents BigQuery | EPO OPS | BIGPATENT |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kapsam (Yıllar)** | 2004 – 2018 | 1976 – Günümüz | 1976 – Günümüz (Haftalık) | 2001 – Günümüz (Haftalık) | 1782 – Günümüz (Global) | Global (DocDB) | 1971 – 2018 (US) |
| **Belge Türü** | Başvurular (A1) + Kararlar | Tesciller (Grant) + Başvurular | Tescil Edilen Patentler (B1/B2) | Yayınlanan Başvurular (A1) | Global Patentler (A/B/U) | Global Başvuru/Tescil | Yalnızca Tescil Patentleri |
| **Veri Hacmi** | ~4.5 Milyon Başvuru (~50 GB JSON) | ~8 Milyon Patent (~150 GB TSV) | >10 TB (Haftalık ~1.5 GB zip) | >15 TB (Haftalık ~2.0 GB zip) | Multi-Terabayt Bulut Tabloları | API kotalı sorgulama | 1.3 Milyon Patent (~35 GB) |
| **İstemler (Claims)** | **Var** (Tüm istemler ayrı) | **Var** (Tablolu tsv/txt) | **Var** (Hiyerarşik XML) | **Var** (Hiyerarşik XML) | **Var** (Nested JSON/SQL) | **Var** (Claims endpoint) | **YOK** (Yalnızca desc + abstract) |
| **Açıklama (Description)**| **Var** (Bölümlenmiş) | **Var** (Metin dosyalarında) | **Var** (Tam XML metin) | **Var** (Tam XML metin) | **Var** (Full-text tablosu) | **Var** (Description endpoint)| **Var** (Ham metin) |
| **Özet (Abstract)** | **Var** (Verbatim) | **Var** (Verbatim) | **Var** (Verbatim) | **Var** (Verbatim) | **Var** (Verbatim) | **Var** (Verbatim) | **Var** (Özetleme hedefi) |
| **Patent Ailesi (Family)**| Başvuru No / Karar Bazlı | Başvuru No / Atıf Ağı | Başvuru No / Öncelik Metni | Başvuru No / Öncelik Metni | **Global DOCDB / INPADOC Family** | **INPADOC / DOCDB Family API** | Zayıf / Yok |
| **Format** | JSON / Hugging Face Parquet | TSV / CSV / JSON | ICE DTD v4.x XML | ICE DTD v4.x XML | BigQuery İlişkisel / Nested | XML / JSON REST | JSONL / Text |
| **Erişim Yöntemi** | HF Datasets / Doğrudan İndirme | ODP REST API / Toplu İndirme | Bulk Data Storage HTTP/HTTPS | Bulk Data Storage HTTP/HTTPS | Google Cloud BigQuery SQL | REST OAuth 2.0 | Hugging Face / TensorFlow |
| **Maliyet / Ücret** | **Sıfır ($0)** | **Sıfır ($0)** | **Sıfır ($0)** | **Sıfır ($0)** | **Ücretli** ($6.25/TB tarama) | **Sıfır (Kota aşımı ücretli)**| **Sıfır ($0)** |
| **API Anahtarı Şartı**| Yok (Kamuya Açık) | **Zorunlu** (ODP API Key) | Yok (Toplu zip indirme) | Yok (Toplu zip indirme) | GCP Hesabı + Kredi Kartı | **Zorunlu** (Consumer Key/Secret) | Yok (Açık kaynak) |
| **Hız Sınırı (Rate Limit)**| Yok / CDN kotası | 60 çağrı/dakika (ODP) | Yok (Bant genişliği kısıtı) | Yok (Bant genişliği kısıtı) | BigQuery eşzamanlı sorgu | 4 GB/ay ücretsiz, 2.5MB/çağrı | Yok |
| **Yerel İşleme Kolaylığı**| **Çok Yüksek** (Python/Polars) | **Yüksek** (TSV parse) | **Orta/Düşük** (Büyük XML DTD) | **Orta/Düşük** (Büyük XML DTD) | **Yok** (Bulut zorunlu) | **Düşük** (Sayfa sayfa API) | **Yüksek** (Basit JSONL) |

---

## 4. Kaynakların Ayrıntılı Bilimsel Değerlendirmesi

### 4.1 HUPD (Harvard USPTO Patent Dataset)
- **Güçlü Yönleri:** HUPD, makine öğrenmesi ve NLP araştırmaları için özel olarak hazırlanmıştır. Patent başvurularının metinlerini standart bölümlere (`claims`, `abstract`, `description`, `background`) ayırmıştır. 2004–2018 yılları arasındaki 4.5 milyondan fazla ABD başvurusunu kapsar. Hugging Face `datasets` kütüphanesi üzerinden akış (streaming) moduyla yerel diske tüm veri setini indirmeden alan bazlı (IPC/CPC) filtrelenebilir.
- **Zayıf Yönleri:** Yalnızca patent başvurularını (A1) içerir; tescil edilmiş son patent metinlerini (B2) ve 2018 sonrasını içermez.
- **Projemize Uygunluğu:** Çok alanlı korpus araştırmasında belirli CPC kodlarına göre (ör. H01M batarya, A61B giyilebilir sağlık) kontrollü örneklem çekmek için en temiz ve sıfır maliyetli akademik kaynaktır.

### 4.2 USPTO PatentsView (Yeni Açık Veri Portalı - ODP)
- **Güçlü Yönleri:** USPTO'nun tescilli patentleri, mucitleri, atıfları ve başvuru numaralarını ilişkisel olarak bağlayan en yetkili açık veri kaynağıdır. 1976'dan günümüze tüm tescilleri kapsar.
- **2026 Durumu ve Zayıf Yönleri:** PatentsView eski API'leri (`api.patentsview.org`) 2024–2025 döneminde durdurulmuş, tüm altyapı USPTO Open Data Portal (`data.uspto.gov`) üzerine taşınmıştır. Yeni ODP API'si ücretsiz olmakla birlikte bireysel API anahtarı ve kayıt gerektirmektedir. Toplu TSV indirmeleri ise onlarca gigabaytlık büyük dosyalar halindedir.
- **Projemize Uygunluğu:** Patent ailelerinin çapraz doğrulaması ve başvuru numarası haritalaması için referans kaynak olarak kullanılır.

### 4.3 USPTO PTGRXML ve APPXML (Haftalık Toplu XML Arşivleri)
- **Güçlü Yönleri:** USPTO'nun resmi tescil (PTGRXML) ve başvuru (APPXML) arşivleridir. Tam metin, tüm hiyerarşik istemler, kimyasal formüller ve çizim atıfları orijinal XML (US Patent Grant DTD / Patent Application DTD) formatında eksiksiz bulunur.
- **Zayıf Yönleri:** Her haftalık dosya sıkıştırılmış halde 1.5–2.5 GB, açıldığında 10–20 GB büyüklüğündedir. Yıllık arşivler terabaytlarca yer kaplar. XML DTD ayrıştırıcıları karmaşık ve CPU yoğundur.
- **Projemize Uygunluğu:** Tüm veri tabanını indirmek projemizin "disk < 1 GB" ve sıfır ek donanım kısıtına aykırıdır; ancak hedeflenen patentlerin orijinal ham metnini doğrulamak için tekil belge bazında kullanılabilir.

### 4.4 Google Patents Public Data (BigQuery)
- **Güçlü Yönleri:** Dünyanın en büyük ve en güncel global patent veri ambarıdır (DOCDB, INPADOC, USPTO, EPO, JPO, CNIPA). SQL ile saniyeler içinde CPC, kelime veya aile bazında sorgulama yapılabilir.
- **Zayıf Yönleri:** Google Cloud Platform üzerinde faturalandırma (billing) hesabı ve kredi kartı gerektirir. 1 TB üzeri sorgular ücretlendirilir ($6.25/TB).
- **Projemize Uygunluğu:** Kullanıcının açık talimatı ve Kalıcı Kural 11 uyarınca **SIFIR MALİYET** ve **LOCAL-FIRST** ilkelerine aykırıdır; projemizde KULLANILMAYACAKTIR.

### 4.5 EPO OPS (European Patent Office Open Patent Services)
- **Güçlü Yönleri:** Dünya çapında patent ailelerini (INPADOC extended family) ve yasal durumları (legal status) doğrulamak için en yetkili resmi RESTful servistir.
- **Zayıf Yönleri:** Ücretsiz kullanım sınırı aylık 4 GB ve çağrı başına 2.5 MB ile kısıtlıdır. Karmaşık OAuth 2.0 kimlik doğrulaması gerektirir. Çoklu belge indirmelerinde IP engeli (rate limit) riski yüksektir.
- **Projemize Uygunluğu:** Aile tespiti için ikincil doğrulama servisi olarak değerlendirilebilir.

### 4.6 BIGPATENT Veri Seti
- **Güçlü Yönleri:** 1.3 milyon patent içeren, doğal dil işleme özetleme (summarization) araştırmaları için hazırlanmış temiz bir akademik veri setidir.
- **Kritik Kusuru:** Veri setinde **İSTEMLER (CLAIMS) BULUNMAMAKTADIR**. Yalnızca `description` ve `abstract` alanları yer alır.
- **Projemize Uygunluğu:** Patent ön araştırması ve istem taslağı hazırlama hedefi taşıyan bir sistemde istem metinlerinin bulunmaması bilimsel bir eksikliktir. Bu nedenle ana korpus veya pilot korpus kaynağı olarak KULLANILAMAZ.

---

## 5. Bilimsel Seçim ve Öneri Kararı

Projemizin "Lisans Bitirme Tezi", "Local-First", "Sıfır Maliyet" ve "Hızlı/Yinelenebilir Doğrulama" hedefleri doğrultusunda:

1. **Açık Kaynak Pilot İndirme Motoru:** Google Patents Açık HTML Aynası (`https://patents.google.com/patent/{pub}/en`) üzerinden nezaket gecikmeli (polite delay), kota denetimli ve yerel önbellek destekli indirici kullanılmalıdır. Bu yöntem hem tescilli patentleri (B1/B2) hem başvuruları (A1) istemleri ve aile kimlikleriyle birlikte tam metin olarak sıfır maliyetle sağlamaktadır.
2. **Akademik Genişleme Referansı:** İleride on binlerce patentlik çok alanlı ML eğitimi planlandığında, yerel Python akışıyla `HUPD` veri seti Hugging Face API'si üzerinden CPC filtreli alt kümeler halinde kullanılacaktır.
3. **Dışlanan Servisler:** BigQuery, Dataproc, GCS, AlloyDB gibi ücretli bulut platformları ve istem verisi barındırmayan BIGPATENT veri seti kapsam dışı bırakılmıştır.
