# Modüler Kanıta Dayalı RAG Patent Taslağı Mimarisi ve Kullanım Kılavuzu (`PAT-0800-D01-R10`)

**Proje:** Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi
**Proje Sahibi:** Mehmet Demir (Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği Bölümü)
**Modüller:** `src/drafting/` ve `src/ui/rag_draft_view.py`
**Güncel Durum:** **`TARGETED_R10_VERIFIED_FULL_CANDIDATE_MATRIX_PENDING`** + **`HUMAN_EXPERT_REVIEW_PENDING`** _(R10 `MODULAR_V10_R10` aktif; hedefli `4/4` `7B` onarım/canlı koşu `PASS`, `605/605` izole regresyon, `12/12` kapı `PASS`. R09 tarihsel baz [`12/14` `B_BM25_RAG_7B`, `5/6` canlı E2E] korundu; tam 14'lü/6'lı aday matrisi final kabulüne bırakıldı)_
**Üretim ML Durumu:** **`ML_NOT_TRAINED / NOT_READY`** (Varsayılan sıralama: `BM25`; deneysel `AI_EXPERIMENTAL_ONLY` ayrı tutulur)
**Yerel LLM:** `Ollama v0.40.26` — **`Kaliteli Mod — 7B (qwen2.5:7b-instruct)`** (`4.68 GB`, `Q4_K_M`, Apache 2.0, `55%/45% CPU/GPU`) | **`Hızlı Mod — 3B (qwen2.5:3b-instruct)`** (`1.93 GB`, `Q4_K_M`, `100% GPU`) — loopback `127.0.0.1:11434`, proxy/redirect kapalı.

---

## 1. Modüler Aşama A–F (`MODULAR_V7_R07`) Veri Akışı Mimarisi

```text
Kullanıcı Buluş Açıklaması (TR veya EN)
    │
    ▼
[0] Yapılandırılmış TR→EN Çeviri ve Kısıt Koruma (`src/drafting/tr_query_translator.py`)
    • `translate_structured_invention_tr_to_en()` — `.isascii()` tamamen kaldırıldı
    • `UF-xx` bileşenleri ve `UC-xx` kısıt/olumsuzluk/sayısal sınırlar korunur
    • Eksik yön/sayı tespit edilirse deterministik iki dilli onarım uygulanır
    │
    ▼
[A] User Disclosure Fact Registry (`src/drafting/fact_registry.py`)
    • Değişmez `UF-xx` (bileşen, adım, problem, çözüm, sayı) ve `UC-xx` (NEGATION, BOUND, CONDITIONAL)
    • Model önerileri asla `USER_DISCLOSED_VERIFIED` olarak etiketlenmez
    │
    ▼
[1] Arama Stratejileri (`R0–R4`) + İlgililik Katmanı (`retrieval_strategies.py` + `evidence_relevance.py`)
    • Önce `rag_evidence_eligible=True` filtresi (560 HUPD uygun / 49 HTML dışlandı)
    • Varsayılan kilitli `R1`: başlık ve bileşen ağırlıklı tek sorgu (`DEV 14/14`, `mean_top_rel=0.4543`)
    • Top-10 çapa normalizasyonu + `GENERIC_ENGINEERING_STOPWORDS` + sıfır dolgu (zero padding)
    • Yetersiz kanıtta 6-nedenli teşhis (`diagnose_abstention_cause`) ve dürüst `INSUFFICIENT_EVIDENCE`
    │
    ▼
[B] Yapısal Önceki Teknik Analizi + Deterministik Span-ID Hidrasyon (`src/drafting/citation_hydrator.py`, `structured_r05=True`)
    • Yalnızca `<UNTRUSTED_PATENT_EVIDENCE>` blokları, `[EV-01#S1]` numaralı span ID enum'u
    • Serbest `prior_art_limitations` alanı kaldırıldı; model yalnızca `disclosed_feature`,
      `relevance_to_invention`, `support_status`, `human_review_required=true` üretir
    • Pasaj-kapsamlı TR/EN sınırlama metni deterministik eklenir (`WHOLE_PATENT_ABSENCE_OVERCLAIM` hâlâ aktif!)
    │
    ▼
[C] İzole Buluş Açıklaması (HAM ÖNCEKİ PATENT METNİ YOK, `maxLength: 1200`, `minItems = len(UF)`)
    │
    ▼
[D1] Bağımsız İstem 1 (`maxLength: 900`, `max_tokens: 800`, 1 sınırlı retry)
[D2] Bağımlı İstemler 2–3 (`maxLength: 700`, `max_tokens: 850`, 1 sınırlı retry)
    │
    ▼
[E] Programatik Birleştirme + Deterministik `UF/Problem` + Sınırlı Terminoloji Düzeltmesi (`draft_polisher.py`)
    • Aynı dilde `title`, `technical_problem`, `user_disclosed_features` doğrudan `UserDisclosureRegistry`'den
    • `topuram`/`toplak` -> `toprak` gibi tekil yazım bozulmalarını düzeltir; `Section 2`, sayılar byte-değişmez
    │
    ▼
[F] Yapısal `UC-xx` (İnce-Taneli Büyüklük Ayrımı), Metin/Alfabe Bütünlüğü, `UF=1.0`, Atıf ve Tek Sınırlı Onarım
    • `soil_moisture_tension != atmospheric_pressure`, çapraz-istem çelişki engeli (`CONTRADICTED`),
      `TRUNCATED_OR_INCOMPLETE_TEXT`, `NON_TARGET_SCRIPT_CONTAMINATION` (CJK vb.), `USER_FEATURE_COVERAGE_INCOMPLETE`
    • Onarılabilir hatada en fazla **1** sınırlı onarım (`STAGE_C/D1/D2_REPAIR`); ham ve onarım sonrası kayıt ayrı tutulur
    • Herhangi bir `ERROR` bulgusunda `export_as_clean_draft_allowed=False` zorunludur
```

---

## 2. Güvenli Dışa Aktarım (Safe Export Gate)

| Taslak Durumu                                                                                                      | İzin Verilen İndirme                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `DRAFT_VERIFIED_MECHANICAL`                                                                                        | `patent_draft_preliminary.md` ve `patent_draft_preliminary.json`                                                                              |
| `INSUFFICIENT_EVIDENCE`                                                                                            | Temiz taslak üretilmez (0 LLM çağrısı); yalnızca `rag_evidence_bundle.json`                                                                   |
| `DRAFT_USER_DISCLOSURE_ONLY_NO_RAG_EVIDENCE` / `DRAFT_WITH_ISSUES` / `DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT` | Temiz taslak **ENGELLENİR**; yalnızca açık uyarı başlıklı `unverified_research_output_with_warnings.md` ve `verification_warning_report.json` |

---

## 3. Envanter ve Durum Ayrımı

- **Metadata Kataloğu (`BROAD_DISCOVERY`):** `26.857` kayıt (`data/catalog/patent_catalog.sqlite`).
- **Yerel Tam Metin Korpusu (`GENERAL_V3`):** `609` patent (`37.506` pasaj) — `560` RAG-uygun HUPD + `49` HTML sınırlı (dışlandı).
- **Kilitli Final Test:** `77` çift / `7` sorgu (dokunulmadı).
- **Gerçek İnsan Etiketi:** `0` (`HUMAN_EXPERT_REVIEW_PENDING`).
- **Üretim ML:** `ML_NOT_TRAINED / NOT_READY` (`models/` dizini yok).
- **Deneysel ML (`C` koşulu):** `AI_EXPERIMENTAL_ONLY` (`SAFE_LINEAR_JSON_V1`, sabitlenmiş SHA-256).

---

## 4. Çalıştırma

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Arayüzde _"Opsiyonel RAG Ön Taslak Asistanını Göster"_ kutusunu işaretleyin; model seçicisinden **`Kaliteli Mod — 7B (qwen2.5:7b-instruct)`** (~2–3 dk CPU/GPU offload) veya **`Hızlı Mod — 3B (qwen2.5:3b-instruct)`** (~25–45 sn %100 GPU) seçebilirsiniz. `st.status` kutusu her gerçek aşamayı (A → Arama/İlgililik → B → C → D1 → D2 → E+Polish → F) canlı olarak gösterir; güvenlik doğrulayıcıları her iki modda aynı sıkılıkta çalışır. `OllamaLocalProvider` yalnızca loopback adreslerine izin verir; proxy ve redirect kapalıdır.

**PAT-0800-D01-R06 Güncellemesi:**

- **UI Dil Senkronizasyonu (`src/ui/rag_draft_view.py`):** `RAG Arayüz Dili / UI Language` (`rag_ui_lang_radio`) `tr ↔ en` değiştirildiğinde `Taslak Çıktı Dili` (`rag_output_lang_select`) otomatik olarak eşitlenir (`_rag_prev_ui_lang`); kullanıcı çapraz dil (`TR→EN`, `EN→TR`) isterse çıktı dilini manuel olarak değiştirebilir ve algılanan buluş dili seçili çıktı dilinden farklıysa uyarı gösterilir.
- **Sertleştirilmiş TR/EN Dil Karışması Doğrulaması (`contamination_detector.py` + `verifier.py`):** `TR_EN_LANGUAGE_MIXING` artık `section_1.*`, `section_3.components[*].role`, `section_3.overview`, `section_3.working_mechanism`, `section_3.model_technical_suggestions` ve tüm istemleri kapsar. İngilizce sorgu çevirisi (`translated_user_query_en`) dil karışması whitelist'inden çıkarılmıştır (`orig_user_toks`). İngilizce mastar/rol kalıpları (`to measure...`), `snake_case` etiketler (`sensory_input`) ve tekil İngilizce rol kelimeleri (`gripper`) `ERROR` seviyesinde işaretlenerek temiz taslak indirmesini **kesin olarak engeller**.

**PAT-0800-D01-R07 Güncellemesi:**

- **Alan-Bağımsız Teknik İlişki Doğrulaması (`src/drafting/relation_verifier.py` + `USER_DISCLOSURE_REGISTRY_V4`):** Bileşenler (`UF-xx`), teknik ilişkiler (`UR-xx`: `SPATIAL_GEOMETRIC`, `SIGNAL_DATA_FLOW`, `PROCESS_SEQUENCE`, `CONDITIONAL_TRIGGER`, `COMPONENT_ROLE`) ve yapısal kısıtlar (`UC-xx`) ayrı ayrı çıkarılır ve doğrulanır. Zorunlu geometrik konumlar (`yan yana`/`side-by-side`, `eş eksenli`/`coaxial`, seri/paralel, karşılıklı) istemlerde eksikse `TECHNICAL_RELATION_MISSING_IN_CLAIMS` (`ERROR`) ile temiz dışa aktarım engellenir; başka kelimelerle ifade edilen ilişkiler `NEEDS_HUMAN_SEMANTIC_REVIEW` (`INFO`) olarak işaretlenir.
- **Bileşen Rolü Çapraz-Alan, Terminoloji ve Markdown Hijyeni:** `contamination_detector.py` artık `section_3.components[*].role`, `section_1.*` ve `model_technical_suggestions[*]` alanlarında çapraz-alan ve önceki teknik sızıntısını denetler; `TURKISH_TERMINOLOGY_CORRUPTION` (`S1/S3/S4`'te `ERROR`, `S2` özetinde `WARNING`) ve `INTERNAL_REGISTRY_TAG_IN_PROSE` izlenir. `render_draft_markdown()` kullanıcıya sunulan Markdown'dan gereksiz `UF/UC/UR` etiketlerini temizlerken `[EV-xx]` atıflarını ve JSON denetim izlenebilirliğini korur.
- **Çok-Kelimeli Olumsuzluk Düzeltmesi (`constraint_verifier.py`):** Dil-gruplu öbek gövdeleri ve `allowed_uf_ids` sayesinde farklı bir bileşen adı (ör. `"uyumlu temas sensörü"`) ilgisiz olumsuzlukla (`"harici gerinim ölçer olmadan"`) yanlış çelişki üretmez.
- **Canlı Arayüz (`app.py`) E2E:** React Aria `ComboBox` (`Streamlit 1.66.1`) doğrulamasıyla `rag_ui_lang_radio <-> rag_output_lang_select` otomatik senkronizasyonu (`ui_radio_synced_output_lang_to_en=True`) ve uyuşmazlık uyarısı doğrulandı (`5/6` akış `ok=True`, `7/7` benzersiz görüntü; `EN->TR` güvenlik kapısı `UC-01` eksikliğinde temiz export'u haklı olarak engelledi).

> **PAT-0800-D01-R08 Güncellemesi:** `relation_verifier.py` bağsız cue geri dönüşünü kaldırdı, kontrast/alt-cümle bölmesi, span tekilleştirme, ebeveyn istem anafóra kalıtımı, karşıt yerleşim, aktif/pasif yönlü `SIGNAL_DATA_FLOW`, aktör+eylem `PROCESS_SEQUENCE` ve aktörsüz yinelenen zorunlu `UR-xx` korumasını ekledi. `constraint_verifier.py` 4-kelimelik TR niteleyici, `"eliminates the need for"` ve somut `affected_field_path` üretti; `modular_pipeline.py` (`MODULAR_V8_R08`) bozulmayan onarım kabul kapısını ve `.dependent_claims` yönlendirmesini ekledi. `contamination_detector.py` final Markdown denetimi (`audit_rendered_markdown()`) ve `TR->EN` / `EN->TR` çapraz-dil sızıntı kurallarını sertleştirdi. `evidence_relevance.py` (`_collapse_doubled_consonant`) + `language.py` (+29 alan dengeli çapa) + `tr_query_translator.py` (`glossary_anchors`) ile `R07F-S06-TR` eşik `0.22` korunarak **`#42 → #3`** sırasına yükseldi. `src/data/providers/uspto_odp.py` (`v1.1.0`, resmî docs `https://data.uspto.gov/apis`, doğrulama: `2026-12-27`, `API_KEY_REQUIRED`) ve `app.py` nonce+endpoint+sorgu onay bağlaması ile güçlendirildi. `src/ui/rag_draft_view.py` `DEFAULT_TIMEOUT_SEC = 360.0` yapıldı.

> **PAT-0800-D01-R09 Güncellemesi:** `MODULAR_V9_R09` tek otoritatif `evaluate_clean_export_gate()` ve yapısal `audit_rendered_markdown()` (footer-only `---`, yapısal alıntı satırı, `## Verification Summary` ve uyarı başlığı dili + bölüm/alt-bölüm ipuçlu JSON alan eşleme) ile JSON ve Markdown dışa aktarım kararlarını eşitledi. `draft_polisher.py` daraltılmış Stage B Türkçe yazım düzeltmesi (`_polish_stage_b_summary_strict`, alıntı/offset/ID/sayı değişmez) ve `senzör* → sensör*` haritasını ekledi; `contamination_detector.py` tüm TR alanlarında `_EN_UNTRANSLATED_NOUNS_ANY_TR_FIELD` (`stake`, `sensor` vb.) ve bozuk TR kelimelerini (`topyeküldesi`, `topkazığının` vb.) `ERROR` olarak engelledi. `constraint_verifier.py` ön-üretim `USER_INPUT_SELF_CONTRADICTION`, ayrı `positive_evidence`/`negative_evidence` ve yönlü EN/TR olumsuzluk kapsamını uyguladı; `relation_verifier.py` `without <NP>` ayrımını, `S01-EN` `Claim 3` aktör ikamesi uyarısını, `S05-EN` isimleşmiş `routing` düzeltmesini ve `S06-TR` `15 ms içinde` zaman korumasını ekledi. `tr_query_translator.py` `translate_structured_invention_en_to_tr()` ile simetrik EN→TR çeviri ve başlık/bileşen temizliği sağladı. `scripts/scan_secrets.py` gerçek çıkış kodu (`0`/`1`) ve sıfır sır çıktısıyla sertleştirildi.

> **PAT-0800-D01-R10 Güncellemesi:** `MODULAR_V10_R10` istemlerde aktör, eylem, alıcı, yön ve koşulu birlikte denetler (`relation_verifier.py`, `verifier.py`): açık `ACTOR_SUBSTITUTION`/`RECIPIENT_SUBSTITUTION` **`ERROR`** olarak sertleştirildi (doğru istem numarası ve exact span ile JSON+MD birlikte bloklanır), belirsiz TR edilgen `-erek` ifadeleri (`'beslenerek'`) mekanik kapsama yazılmadan insan incelemesine eskalasyon alır, `_match_component_spans()` en sıkı küme eşleşmesi kullanır ve TR SOV çıkarımı/doğrulaması konum (`üzerinde`/`içinde`/`-da/-de/-nda/-nde`), araç (`ile`) ve ortaç öbeklerini eler. `modular_pipeline.py` hataları kaynak aşamaya (`STAGE_B_REPAIR` / `STAGE_D2_REPAIR`) yönlendirir; Stage B onarımında ham `failing_summary` ve CJK/bozuk token örnekleri istemden çıkarılır (`seed+17`), kanıt kimliği/alıntı/span/sayı/Stage C–D byte-değişmez kalır. `contamination_detector.py` `senzörlerde*`, `probusunu*`, `vanağının*`, `nemiye` örneklerini yakalar; `draft_polisher.py` yalnızca kesin yazımları (`senzör*`, `sensoru`/`sensorun`/`sensorunun`) düzeltir.

> **PAT-0800-D01-R11 Güncellemesi:** `MODULAR_V11_R11` aktif/edilgen çok-aktörlü ve çok-alıcılı eşleşmede desteklenen bir katılımcının desteklenmeyen ikinci katılımcıyı maskelemesini engeller; TR `'ile'` sonlu edilgen (`barometrik sensör ile beslenir`), TR `-diği/-dığı` ortaç ve eksik katılımcılı TR SOV (`UNRESOLVED_PARTICIPANT` → `TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM`) kontrollerini ekler; `oldugundan` cümle bölmesini ve virgül-yerel `_TR_PART_MOD_RE` penceresini uygular. `contamination_detector.py` `vavüme`, `hesaplamaca`, `sensorünün/e/ü/de/den`, `armında*`, `bal vav*`, `robot arm*`, `topyekül*`, `topkazı*` bozulmalarını yakalar; `draft_polisher.py` yalnızca kesin `sensorünün/e/ü/de/den` düzeltmesini yapar. `modular_pipeline.py` içinde `run_modular()` artık doğrudan `repair_dependent_claims()` çağırır (etkilenmeyen İstem 2 byte-değişmez), Stage D2 TR yeniden yazımında yankılanan bozuk ifade istemden gizlenir ve Stage B onarımı doğrulanmış alıntı sözlük ipuçlarıyla + uyarı veren sınırlı alıntı-tabanlı yedek özetle (`STAGE_B_SUMMARY_UNCERTAIN_REQUIRES_HUMAN_REVIEW`) güvenceye alınır.

> **PAT-0800-D01-R12 Güncellemesi:** `MODULAR_V12_R12` Türkçe `-diği/-dığı` ortaç kuralında `"beslediği bilgiye göre"` gibi genel edat-ad başlıklarını ana fiilden ayırır (açık alıcı yoksa `NEEDS_HUMAN_SEMANTIC_REVIEW` ve mekanik kapsama eklenmez); `<hedef> düzenleyen <aktör>` özne ortacıyla `CONTROLS_REGULATES` ilişkisini veri akışından ayrı çıkarır ve doğrular; `section_3.components[*]` başlık önekini (`": "`) yönlü `SIGNAL_DATA_FLOW` taramasından ayırır; `_cue_outside_spans` ile bileşen adı içindeki fiil sözcüklerinin (`flow control center` → `control`) yanlış eşleşmesini önler; virgüsüz koşullu TR yan cümle öznelerini (`_TR_COND_SUBJ_TAIL_RE`) dış cümle aktörü olarak geri yüklemez (`SKIP`). Bölüm 1 `618/618 PASS` ve `R11-T3` temizlendi; ancak Chrome canlı Flow 1 (`TR→TR`) koşusunda model İstem 2'de gerçek `"barometrik sensör ile beslenir"` (`UF-02→UF-01`) hatası ürettiği için temiz dışa aktarım engellendi ve kapı kuralı gereği geniş matris başlatılmadı (`HALTED_AFTER_FLOW1_TR_TR_REMEDIATION_REQUIRED`).

> **PAT-0800-D01-R13 Güncellemesi:** `MODULAR_V13_R13` alan-bağımsız `build_directed_relation_table()` fonksiyonunu (`A. FEEDS_SIGNAL/SYNCHRONIZED_WITH`, `B. CONTROLS_REGULATES`, `C. SPATIAL_GEOMETRIC`, rol ayrımı ve TR/EN etkin/edilgen şablonlar) Stage C, Stage D2 ve Stage D2 onarımına bağlar; `repair_dependent_claims()` yankısız yeniden yazım kapsamını (`_REWRITE_FRESH_CODES`, `STAGE_D2_REPAIR_V5_R13`) genişletir (`UF/UC/UR` ID'leri korunur); `relation_verifier.py` bağımsız `audit_component_role_directions()` denetimini ve TR edilgen koşullu/yan cümle filtresini ekler; `src/ui/rag_draft_view.py` hem temiz hem uyarı JSON çıktısına `prompt_version`, `architecture_variant`, `model_id`, `model_version`, `repair_audit` ve `stage_trace_summary` alanlarını yazar. Bölüm 1 `71/71` hedefli ve `623/623` izole regresyondan geçti; ancak canlı Chrome Flow 1 (`TR→TR`, `298.0s`) koşusunda bağımsız rol denetimi Bölüm 3 `barometrik sensör` (`UF-02`) `PEER_SOURCE_FEEDING` hatasını yakaladı (`role_errs=1`) ve manuel incelemede İstem 2'de ters yön + nicelik hatası (`"Toprak nem sensörü 45 kPa altına düştüğünde akış kontrol merkezi ile beslenir."` — virgülsüz koşullu filtrenin `SKIP` döndürmesi nedeniyle `verify_patent_draft` içinden geçti) saptandı (`HALTED_AFTER_FLOW1_TR_TR_REMEDIATION_REQUIRED`).

> **PAT-0800-D01-R14 Güncellemesi:** Temiz indirme güvenlik kapısı deterministik olarak kapatıldı (`modular_pipeline.py` değiştirilmedi, `0` gerçek 7B çağrısı). `relation_verifier.py` TR edilgen (`tarafindan`/`ile`) koşullu/yan cümle sonrası tam-yüzey bileşen kurtarma (`_is_full_component_surface`) ve çözülemeyen TR/EN edilgen alıcılarda sessiz `SKIP` yerine `UNRESOLVED_PARTICIPANT` (`TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM`) engeli ekledi; `", and <X> is <participle> by"` EN koordinasyon sınırı ayrıldı. `audit_component_role_directions()` (`COMPONENT_ROLE_DIRECTION_CONFUSION`, `ERROR`) artık `verify_patent_draft()`, `evaluate_clean_export_gate(..., fact_registry=...)` ve yeni `audit_clean_export_leak()` içinde doğrudan çalışır; `src/ui/rag_draft_view.py` `fact_registry` bilgisini ortak kapıya iletir; `capture_pat0800_r14_live_app_e2e.py` sızıntı sayacı kaçırılan rol ve istem hatalarını da kapsar. Gerçek kayıtlı R13 temiz indirmesi `AppTest` üzerinde her iki temiz indirmeyi kapatıp iki uyarılı indirmeyi açtı (`77/77` hedefli, `629/629` izole regresyon, `10/10` kapı `PASS`).

> **Önemli Bilimsel Uyarı:** Mekanik atıf/hydration/exact-quote başarısı ve `UC-xx` kontrolü, anlamsal veya hukuki patentlenebilirlik desteği **değildir**. Tüm çıktılar insan/uzman incelemesi gerektirir.
