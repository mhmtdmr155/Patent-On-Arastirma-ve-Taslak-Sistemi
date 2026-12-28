# PROJE ÇALIŞMA KURALLARI VE SÜRÜM KONTROL PROTOKOLÜ (WORKFLOW RULES)

Bu belge, **Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi** projesinde Antigravity/Gemini agentic asistanının uymakla yükümlü olduğu kalıcı çalışma kurallarını, denetim ilkelerini ve Git sürüm kontrol protokolünü tanımlar. `GEMINI.md` dosyası ile tam senkronize ve eşdeğerdir.

---

## KALICI PROJE KURALLARI

### KALICI KURAL 1: Proje Mülkiyeti ve Bireysel Kapsam
*   **Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği Bölümü).
*   **Proje Niteliği:** Bu çalışma tek kişilik bir lisans bitirme projesidir.
*   **Kural:** Başka ders projelerinin veya harici çalışmaların ekip üyeleri bu projeye ve belgelerine kesinlikle dahil edilemez.

### KALICI KURAL 2: ChatGPT Koordinasyonu ve Görev Ayrımı
*   **Planlama ve Kritik Denetim:** Bağımsız olarak ChatGPT tarafından yürütülür.
*   **Kod Geliştirme ve Yerel Yürütme:** Google Antigravity / Gemini modeli tarafından gerçekleştirilir.
*   **Çalışma İlkesi:** Antigravity, ChatGPT'nin denetim raporlarındaki bulguları bağımsız olarak kaynak kodda ve veri tabanında doğrular, bilimsel kanıtlara dayalı çözümler üretir.

### KALICI KURAL 3: Görev Takip Kodu ve Kanıtlı Raporlama
*   Tüm görevler resmi **PAT-xxxx** (ör. PAT-0104, PAT-0450, PAT-GIT-0001) kodlarıyla takip edilir.
*   Her görev sonunda varsayımlardan uzak, dosya yolları, test çıktıları, ölçüm metrikleri ve SHA-256 özetleriyle desteklenen ayrıntılı ve kanıtlı teknik rapor hazırlanır.
*   Kanıtlanamayan hiçbir işe "PASS" veya "TAMAMLANDI" denilemez; hata varsa açıkça itiraf edilir.

### KALICI KURAL 4: ChatGPT Teslim Dosyaları Başlığı Zorunluluğu
Her teknik raporun en sonunda MUTLAKA ve İSTİSNASIZ aşağıdaki başlık bulunmalıdır:

```text
CHATGPT'YE TESLİM EDİLECEK DOSYALAR:
[Varsa: Dosya adı, tam yerel dosya yolu, görevi, SHA-256 özeti]
[Yoksa: YOK]
```

### KALICI KURAL 5: Gün İçi Geliştirme ve Git İzolasyonu
*   Normal geliştirme görevlerinin (promptların) sonunda GitHub'a commit veya push YAPILMAZ.
*   Bütün günün değişiklikleri yerel Git çalışma alanında (working directory / local branch) tutulur.
*   Gereksiz commit kalabalığı ve ara durumların GitHub'a sızması önlenir.

### KALICI KURAL 6: Gün Sonu GitHub Gönderim Tetikleyicisi
Kullanıcı aşağıdaki ifadelerden herhangi birini kullandığında:
*   *"Tamam bugünlük bu kadar"*
*   *"Bugünlük yeter"*
*   *"Bugün burada bitirelim"*
*   *"Burada bırakalım"*
*   *"Bugünlük bu kadar, kapatıyoruz"*

Bu ifade, açık ve yetkili bir **GÜN SONU GITHUB GÖNDERİM TALİMATI**dır.
Bu durumda kullanıcıdan tekrar onay istemeden Kalıcı Kural 7'deki 13 adımlı güvenlik iş akışı doğrudan başlatılır.

### KALICI KURAL 7: Gün Sonu Güvenli GitHub Prosedürü (13 Adım)
Gün sonu talimatı alındığında aşağıdaki sıra kesinlikle takip edilir:
1.  **Tüm Günün Değişikliklerini İncele:** `git status` ve `git diff` ile gün boyunca nelerin değiştiğini belirle.
2.  **Gereksiz/Yanlış Dosyaları Ayıkla:** Geçici `.tmp`, `.bak`, `.log` veya deneme dosyalarını temizle.
3.  **.gitignore Kontrolü:** `.gitignore` kurallarının hassas klasörleri koruduğunu doğrula.
4.  **Gizli Veri ve Anahtar Taraması:** API anahtarları, şifreler, token'lar, `.env`, kişisel buluş metinleri ve insan etiketleme CSV'lerinin depoya girmediğini doğrula.
5.  **Testleri Çalıştır:** Proje test paketini (`pytest -v`) çalıştır; kırılan regresyon varsa push'u durdur ve düzelt.
6.  **Gerçek Git Diff İncelemesi:** `git diff` çıktısını gözden geçirerek beklenmeyen satır değişikliklerini engelle.
7.  **Uygun Dosyaları Stage Et:** Yalnızca depoya girmesi onaylanan dosyaları `git add` ile stage et.
8.  **Anlamlı Commit Oluştur:** Conventional Commits standardında (ör. `feat:`, `fix:`, `docs:`, `chore:`) açıklayıcı mesaj yaz.
9.  **Remote Adresini Doğrula:** `git remote -v` ile hedefin `mhmtdmr155/Patent-On-Arastirma-ve-Taslak-Sistemi` olduğunu doğrula.
10. **PUBLIC Repository Yayın Kuralı ve Güvenlik Kapısı:** Repository görünürlüğünü `gh repo view` ile kontrol et. 2026-12-01 tarihli kullanıcı kararıyla repository `PUBLIC` olarak kalacaktır ve görünürlük asistan tarafından tek taraflı değiştirilmeyecektir. Gün içerisinde yerel geliştirme yapılır; kullanıcının gün sonu kapanış talimatı commit/push yetkisi olarak kabul edilir. Kaynak kod ve güvenli proje belgeleri yayımlanır; ham ve işlenmiş büyük patent verileri, insan anotasyonları, API anahtarları/tokenlar/şifreler, `.env`, `.sqlite`/`.db`, yerel yedekler, audit ZIP'leri ve gereksiz kişisel bilgisayar yolları GitHub'a gönderilmez. Ara raporlar ve denetim çıktıları yalnızca kamuya açık paylaşımı uygunsa yayımlanır; yeni lisans kararı kullanıcı adına alınmaz. Kamuya açık yayına uygun olmayan içerik ne yeni değişikliklerde ne de gönderilmemiş commit geçmişinde bulunursa push durdurulur.
11. **Temiz Yayın Dalından Main'e Push Yap:** Güvenlik, gizlilik, lisans, test ve dosya bütünlüğü kontrollerinin tamamı geçtikten sonra temiz yayın dalı (`publish/public-main`) üzerinden force kullanmadan fast-forward push (`git push origin publish/public-main:main`) çalıştır. Eski gönderilmemiş commit zincirini taşıyan yerel `main` ve `backup/eod-20261201-before-public-cleanup` dalları kesinlikle gönderilmez.
12. **GitHub Commit SHA Doğrulaması:** GitHub API veya `gh` CLI üzerinden uzak commit SHA'sını oku.
13. **Raporlama:** `git status` ve yerel/uzak commit eşleşmesini kullanıcıya ve rapora kanıtla sun.

### KALICI KURAL 8: Kesinlikle Yasaklı İşlemler
*   `git push --force` veya `git push -f` KULLANILAMAZ.
*   `git reset --hard` KULLANILAMAZ.
*   `git clean -fd` KULLANILAMAZ.
*   Gizli anahtar (`.env`, token, şifre), ham veri, büyük korpus, `.sqlite`, yerel yedek, audit ZIP veya insan etiketi (`labeling_queue.csv`, `general_multidomain_labeling_queue.csv`, `multidomain_retired_queue.csv`) stage edilemez.
*   Kamuya açık paylaşılması uygun olmayan (kişisel bilgisayar yolu, özel teknik teslim raporu veya lisansı belirsiz) içerik GitHub'a gönderilemez.
*   Hedef dışındaki başka bir repository'ye push yapılamaz.
*   Repository görünürlüğü asistan tarafından tek taraflı değiştirilemez (`PUBLIC` kalacaktır).
*   Kullanıcının yerel veri dosyaları silinemez.
*   Başarısız bir push işlemi asla "başarılı" olarak raporlanamaz.

### KALICI KURAL 9: Rapor Sunum ve Dosya Teslimat Standardı
Bundan sonraki tüm teknik raporlar için istisnasız uygulanacak görsel ve yapısal biçimlendirme kuralları:
1.  **Tek Kod Bloğu Zorunluluğu:** Raporun teknik içeriği başından sonuna kadar MUTLAKA TEK BİR KOD BLOĞU (` ```text ... ``` `) içinde yer almalıdır. Araya serpiştirilmiş veya parçalanmış bloklar yasaktır.
2.  **En Sonda Tıklanabilir Dosya ve Klasör Yolu:** Yanıtın EN SONUNDA (kod bloğunun altında), ChatGPT'ye gönderilecek teslimat dosyasının tam yerel dosya yolu ve bulunduğu klasör tıklanabilir markdown linki (`file:///...`) formatında sunulmalıdır.
3.  **Renkli ve Belirgin Dosya Vurgusu:** Kullanıcının teslim edilecek dosyayı anında ve net görebilmesi için yanıtın en sonundaki bu alert kutusunda (`> [!IMPORTANT]`), dosya adı belirgin renk ve puntoyla (`<span style="color:#00e676; font-size:1.15em; font-weight:bold;">dosya_adi.zip</span>`) açıkça vurgulanmalıdır.
4.  **Tek Teslimat Klasörü Zorunluluğu:** Her görev sonunda ChatGPT'ye teslim edilecek tüm dosyalar (teknik rapor `.md`, denetim paketi `.zip` vb.), orijinal konumları (`docs/daily/`, `data/staging/` vb.) bozulmadan korunarak ayrıca `.gitignore` tarafından korunan tek bir görev klasörüne (`outputs/teslimat/<GÖREV_KODU>/`) kopyalanmalıdır. Yanıtın en sonundaki `> [!IMPORTANT]` kutusu, kullanıcının tüm teslim dosyalarını tek yerden kolayca kopyalayabilmesi için doğrudan bu birleşik teslimat klasörüne ve içindeki dosyalara tıklanabilir link vermelidir.

### KALICI KURAL 10: Bağlam (Context) İzleme ve Düzenli Sıkıştırma Protokolü
*   Her görev (prompt) tamamlandığında bağlam boyutu ve hafıza sağlığı kontrol edilir.
*   Bağlam penceresi uzadığında veya ardışık yoğun test/raporlama döngülerinden sonra kullanıcıya proaktif olarak bilgi verilir ve `/compact` çalıştırması önerilir.
*   Bağlam temiz tutularak modelin odaklanma keskinliği, yanıt hızı ve token verimliliği daima en üst seviyede tutulur.

### KALICI KURAL 11: Yerel Öncelikli (Local-First), Sıfır Maliyetli Mimari ve Ajan İzolasyonu
*   **Local-First ve Sıfır Maliyet:** Proje tamamen yerel kaynaklarla ve sıfır maliyetle geliştirilir.
*   **Yasaklı Ücretli Bulut Servisleri:** BigQuery, GCS (Google Cloud Storage), Dataproc, Spark Cloud, AlloyDB ve diğer tüm ücretli bulut servisleri KULLANILAMAZ.
*   **Açık Veri Kaynakları:** HUPD, USPTO, PatentsView gibi açık patent veri kaynakları yerel ortamda, kontrollü indirmelerle ve kota sınırlarına (indirme < 250 MB, disk < 1 GB) uyularak değerlendirilir.
*   **Ajan Sınırı:** Çoklu ajan (multi-agent) veya Swarm KULLANILAMAZ; tekil bağımsız Google Antigravity / Gemini modeli olarak çalışılır.
*   **Bilimsel Bütünlük:** Sentetik insan etiketi üretilemez, model eğitilemez, aktif 34 patentlik ana korpus ve 680 adaylık etiketleme kuyruğu değiştirilemez.

### KALICI KURAL 12: Genel Amaçlı (Domain-Agnostic) Mimari ve Sıfır Yanlış Yenilik İddiası
*   **Genel Amaçlı Vizyon:** Sistem yalnızca belirli alanlarla kısıtlanamaz; CPC A-H tüm teknik sınıflardaki buluşları işleyebilecek 3 katmanlı (Katman A: Geniş Metadata, Katman B: Doğrulanmış Yerel Tam Metin, Katman C: Açık Kaynak Fallback) mimaride geliştirilir.
*   **Sıfır Yanlış Yenilik İddiası:** Taranan yerel veya harici veri tabanında benzer patent bulunamaması durumunda asla "buluş kesinlikle yenidir" iddiasında bulunulamaz; `CoverageReport` veri sözleşmesi ile taranan kaynaklar, alan temsil düzeyi ve resmi patent incelemesi yerine geçmediğine dair yasal uyarılar daima açıkça sunulur.

### KALICI KURAL 13: Kalite Önceliği, Yapay Süre/Deney Sınırı Yasağı ve Checkpoint Zorunluluğu
*   **Kalite Önceliği:** Çalışma süresine veya bilimsel olarak gerekli deney sayısına yapay sınır konulmaz. Hızdan önce doğruluk, bilimsel güvenilirlik ve yazılım kalitesi gelir.
*   **Yapay Deney Sınırının Kaldırılması:** Önceki maksimum 4 adet 7B koşusu gibi yapay üst sınırlar kaldırılmıştır. Bilimsel olarak gerekli tüm gerçek yerel deneyler eksiksiz tamamlanır; ancak bilimsel katkı sağlamayan gereksiz tekrarlardan kaçınılır.
*   **Checkpoint Zorunluluğu:** Uzun süreli tüm gerçek deney ve değerlendirme koşularında atomik, kaldığı yerden devam ettirilebilir (resumable) checkpoint mekanizması kullanılır.
*   **Bilimsel Dürüstlük:** Başarısız veya engellenen deneyler asla gizlenmez veya paydadan çıkarılmaz; tüm deneme geçmişi şeffaf şekilde kayıt altına alınır.


