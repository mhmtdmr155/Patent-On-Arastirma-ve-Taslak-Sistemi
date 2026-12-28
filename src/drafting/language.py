"""TR/EN Language Handling & Technical Query Preparation for RAG Drafting (PAT-0800-D01 GATE-4).

Explicitly separates:
- `ui_language` (`tr` | `en`)
- `query_language` (`auto` | `tr` | `en`)
- `retrieval_language` (`en` — local GENERAL_V3 verified corpus is English)
- `output_language` (`tr` | `en`)

Design guarantees:
- Reuses `TURKISH_TECHNICAL_GLOSSARY` (44 terms) from `src/retrieval/catalog_search.py`
  WITHOUT mutating production `catalog_search.py`.
- Keeps `DRAFTING_EXTENDED_TR_GLOSSARY_V1` explicitly separated from R01's dev-set tuned
  dictionary and never reports dev-tuned results as zero-shot Turkish retrieval accuracy.
- Safe Unicode NFC normalization and Turkish-aware lowercasing (`İ->i`, `I->ı` only in
  Turkish contexts) while preserving technical acronyms (`IoT`, `BMS`, `PCB`, `PPG`, `ECG`,
  `MIMO`, etc.) and measurement units (`mV`, `kHz`, `GHz`, `nm`, `µm`, `mAh`, `°C`, `kPa`).
- Never fabricates absent technical features or alters original English patent quotes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any
import unicodedata

from src.retrieval.catalog_search import (
    TURKISH_STOPWORDS,
    TURKISH_TECHNICAL_GLOSSARY,
    _is_likely_untranslated_turkish_token,
)

TURKISH_DIACRITICS = set("çğıöşüÇĞİÖŞÜ")

SUPPORTED_LANGUAGES = ("tr", "en")
SUPPORTED_COMBINATIONS = (("tr", "tr"), ("tr", "en"), ("en", "tr"), ("en", "en"))

# Domain-agnostic engineering glossary extension for RAG drafting query preparation.
# Kept strictly isolated from production `src/retrieval/catalog_search.py` AND separate
# from R01's dev-query tuned glossary.
DRAFTING_EXTENDED_TR_GLOSSARY_V1: dict[str, str] = {
    "sıcaklık": "temperature",
    "sicaklik": "temperature",
    "basınç": "pressure",
    "basinc": "pressure",
    "gerilim": "voltage",
    "akım": "current",
    "akim": "current",
    "güç": "power",
    "guc": "power",
    "enerji": "energy",
    "depolama": "storage",
    "batarya": "battery",
    "hücre": "cell",
    "hucre": "cell",
    "dengeleme": "balancing",
    "şarj": "charging",
    "sarj": "charging",
    "deşarj": "discharging",
    "kapasitif": "capacitive",
    "endüktif": "inductive",
    "direnç": "resistance",
    "elektrot": "electrode",
    "nem": "moisture",
    "toprak": "soil",
    "sulama": "irrigation",
    "damla sulama": "drip irrigation",
    "nemlendirme": "humidification",
    "ölçüm": "measurement",
    "ölçümü": "measurement",
    "olcum": "measurement",
    "olcumu": "measurement",
    "ölçer": "meter",
    "algılama": "sensing",
    "algilama": "sensing",
    "algılayıcı": "sensor",
    "tespit": "detection",
    "tespiti": "detection",
    "hata": "fault",
    "arıza": "fault",
    "kusur": "defect",
    "yüzey": "surface",
    "muayene": "inspection",
    "görüntü": "image",
    "kamera": "camera",
    "mercek": "lens",
    "ışık": "light",
    "isik": "light",
    "dalga boyu": "wavelength",
    "kızılötesi": "infrared",
    "morötesi": "ultraviolet",
    "spektrometre": "spectrometer",
    "numune": "sample",
    "örnek": "sample",
    "çözelti": "solution",
    "katalizör": "catalyst",
    "membran": "membrane",
    "filtre": "filter",
    "filtreleme": "filtering",
    "gürültü": "noise",
    "sinyal": "signal",
    "işleme": "processing",
    "elektrokardiyogram": "electrocardiogram",
    "solunum": "respiration",
    "sıcaklık telafisi": "temperature compensation",
    "kalibrasyon": "calibration",
    "kablosuz": "wireless",
    "haberleşme": "communication",
    "iletişim": "communication",
    "anten": "antenna",
    "yönlendirici": "router",
    "ağ": "network",
    "dağıtık": "distributed",
    "sunucu": "server",
    "istemci": "client",
    "bulut": "cloud",
    "uç bilişim": "edge computing",
    "veri tabanı": "database",
    "veritabanı": "database",
    "sorgu": "query",
    "dizin": "index",
    "indeks": "index",
    "bellek": "memory",
    "işlemci": "processor",
    "mikrodenetleyici": "microcontroller",
    "aktüatör": "actuator",
    "motor": "motor",
    "sürücü": "driver",
    "devre": "circuit",
    "anahtar": "switch",
    "röle": "relay",
    "vana": "valve",
    "pompa": "pump",
    "tork": "torque",
    "kuvvet": "force",
    "eklem": "joint",
    "kavrayıcı": "gripper",
    "robot": "robot",
    "manipülatör": "manipulator",
    "izleme": "monitoring",
    "tahmin": "estimation",
    "sınıflandırma": "classification",
    "eğitim": "training",
    "modeli": "model",
    "anomali": "anomaly",
    "doğrulama": "authentication",
    "kimlik doğrulama": "authentication",
    "anahtar yönetimi": "key management",
    "güvenlik": "security",
    "güvenli": "secure",
    "gizlilik": "privacy",
    "koruma": "protection",
    "termal": "thermal",
    "soğutma": "cooling",
    "ısı": "heat",
    "yalıtım": "insulation",
    "kaplama": "coating",
    "polimer": "polymer",
    "kompozit": "composite",
    "alaşım": "alloy",
    "nano": "nano",
    "akış": "flow",
    "basınçlı": "pressurized",
    "frekans": "frequency",
    "faz": "phase",
    "modülasyon": "modulation",
    "otomatik": "automatic",
    "dinamik": "dynamic",
    "uyarlanabilir": "adaptive",
    "enerji hasadı": "energy harvesting",
    "güneş pili": "solar cell",
    "fotovoltaik": "photovoltaic",
    "kontrolör": "controller",
    "kontrol": "control",
    "geri bildirim": "feedback",
    "zamanlama": "scheduling",
    "optimizasyon": "optimization",
    "kayıt": "logging",
    "depolamak": "storage",
    "okuma": "reading",
    "yapay": "artificial",
    "zekâ": "intelligence",
    "zeka": "intelligence",
    "baskılı devre": "printed circuit",
    "lehim": "solder",
    "yarı iletken": "semiconductor",
    "plaka": "wafer",
    "sürekli": "continuous",
    "uzaktan": "remote",
    "eşik": "threshold",
    "ayarlama": "adjustment",
    "analizör": "analyzer",
    "analiz": "analysis",
    "cihaz": "device",
    "cihazı": "device",
    "yöntemi": "method",
    "düzeneği": "apparatus",
    "düzeneği": "apparatus",
    "yapısı": "structure",
    "katmanı": "layer",
    "modülü": "module",
    "birimi": "unit",
    "sensörü": "sensor",
    "sensörlü": "sensor",
    "vanası": "valve",
    "pili": "battery",
    "paketi": "pack",
    "kartı": "board",
    "çerçevesi": "frame",
    "bileşenleri": "components",
    "bileşen": "component",
    "kullanarak": "using",
    "sağlayan": "providing",
    "algılayan": "sensing",
    "azaltan": "reducing",
    "artıran": "increasing",
    "yüksek": "high",
    "düşük": "low",
    "hızlı": "fast",
    "hassas": "precision",
    "taşınabilir": "portable",
    "esnek": "flexible",
    "çift": "dual",
    "çoklu": "multi",
    "küçük": "compact",
    "gerçek zamanlı": "real-time",
    "gercek zamanli": "real-time",
    # PAT-0800-D01-R08 domain-balanced TR->EN technical anchors across all 7 domains
    "uyumlu": "compliant",
    "kavrama çenesi": "gripping jaw",
    "kavrama çeneleri": "gripping jaws",
    "montaj kolu": "assembly arm",
    "kayma": "slip",
    "kayma dedektörü": "slip detector",
    "kuvvet sınırlama": "force cap",
    "kuvvet sınırlayıcı": "force limiter",
    "tork anahtarı": "torque wrench",
    "soğurma": "absorbance",
    "soğurma dedektörü": "absorbance detector",
    "kapiler": "capillary",
    "mikroçip": "micro-chip",
    "mikro doz enjektörü": "micro-dose injector",
    "hat içi": "inline",
    "sera": "greenhouse",
    "gübreleme": "fertigation",
    "karıştırma manifoldu": "mixing manifold",
    "kesme vanası": "shutoff valve",
    "şebeke pompası": "mains pump",
    "toprak kazığı": "soil stake",
    "dengeleme bara hattı": "equalization bus",
    "sigorta kesicisi": "fuse interrupt",
    "dönem çitleme": "epoch fencing",
    "kuyruk gecikmesi": "tail latency",
    "uç önbellek": "edge cache",
    "ayırma iticisi": "reject pusher",
    "halka kolimatör": "ring collimator",
    "oksijen doygunluk": "oxygen saturation",
    "hareket kapısı": "motion gate",
}

# Acronym/unit patterns preserved verbatim (never Turkish-case-mangled or dropped).
TECHNICAL_ACRONYM_OR_UNIT_RE = re.compile(
    r"\b(?:"
    r"IoT|BMS|PCB|PPG|ECG|EKG|EEG|EMG|MIMO|OFDM|BLE|Wi-?Fi|LoRa|NFC|RFID|TDR|SOC|SOH|OCV|"
    r"LED|OLED|MEMS|CMOS|FPGA|ASIC|DSP|CPU|GPU|NPU|ADC|DAC|PWM|PID|EKF|KF|MPC|SVM|CNN|RNN|"
    r"NMR|HPLC|FTIR|UV-?Vis|Li-?ion|LiFePO4|PEMFC|SOFC|TLS|SSL|AES|RSA|SHA-?256|API|REST|"
    r"AI|ML|NLP|RAG|RF|DC|AC|IR|UV|pH|dBm|dB|ppm|ppb|kPa|MPa|mAh|Ah|Wh|kWh|mV|kV|mA|mW|kW|"
    r"Hz|kHz|MHz|GHz|nm|µm|um|mm|cm|ms|ns|µs|°C"
    r")\b"
)

# Common English function words used to separate EN vs ASCII-Turkish queries cleanly.
_EN_FUNCTION_WORDS = {
    "the", "and", "for", "with", "from", "using", "based", "method", "system",
    "device", "apparatus", "comprising", "wherein", "having", "sensor", "control",
    "circuit", "battery", "network", "optical", "surface", "defect", "detection",
    "monitoring", "analysis", "wireless", "controller", "measurement", "flow",
}

# Expanded ASCII Turkish technical words not always caught by catalog_search heuristic.
_EXTRA_ASCII_TR_WORDS = {
    "kapasitif", "enduktif", "direnc", "sicaklik", "basinc", "olcum", "olcumu",
    "algilama", "yontem", "yontemi", "duzenegi", "modulu", "birimi", "sensoru",
    "vanasi", "batarya", "hucre", "dengeleme", "sarj", "desarj", "izleme",
    "tahmin", "siniflandirma", "dogrulama", "guvenlik", "dagitik", "sunucu",
    "istemci", "bellek", "islemci", "mikrodenetleyici", "aktuator", "surucu",
    "devre", "anahtar", "role", "eklem", "kavrayici", "manipulator", "goruntu",
    "isleme", "muayene", "yuzey", "kusur", "gurultu", "sinyal", "kablosuz",
    "haberlesme", "iletisim", "isik", "dalga", "boyu", "kizilotesi", "numune",
    "ornek", "cozelti", "katalizor", "sogutma", "yalitim", "kaplama", "alasim",
    "akis", "frekans", "modulasyon", "uyarlanabilir", "enerji", "hasadi",
    "gunes", "gercek", "zamanli", "baskili", "lehim", "iletken", "plaka",
    "surekli", "uzaktan", "esik", "ayarlama", "cihaz", "cihazi", "bilesen",
    "bilesenleri", "tasarim", "calisma", "prensibi", "yuksek", "dusuk",
    "tasinabilir", "esnek", "cift", "coklu", "olcer", "saglayan", "azaltan",
    "artiran", "kullanan", "karsilik", "ozellik", "ozelligi", "verimli",
}

EXTRA_TR_STOPWORDS = {
    "veya", "gibi", "göre", "gore", "daha", "olarak", "kadar", "üzerine",
    "uzerine", "içeren", "iceren", "şekilde", "sekilde", "aracılığıyla",
    "araciligiyla", "sırasında", "sirasinda", "olup", "ise", "her", "bu", "şu",
    "su", "da", "de", "ki", "en", "çok", "cok", "ile", "ve", "bir", "olan",
    "için", "icin", "tabanlı", "tabanli", "üzerinden", "uzerinden",
}


def turkish_safe_lower(text: str, *, assume_turkish: bool = False) -> str:
    """Apply Unicode NFC normalization and safe lowercasing preserving acronyms in EN mode."""
    nfc = unicodedata.normalize("NFC", text or "")
    if assume_turkish or any(ch in TURKISH_DIACRITICS for ch in nfc):
        return nfc.replace("İ", "i").replace("I", "ı").lower()
    return nfc.lower()


def extract_preserved_acronyms_and_units(text: str) -> list[str]:
    """Extract unique technical acronyms and measurement units in deterministic order."""
    seen: list[str] = []
    for m in TECHNICAL_ACRONYM_OR_UNIT_RE.finditer(unicodedata.normalize("NFC", text or "")):
        tok = m.group(0)
        if tok not in seen:
            seen.append(tok)
    return seen


def detect_text_language(text: str) -> str:
    """Detect whether text is primarily Turkish (`tr`) or English (`en`)."""
    raw = unicodedata.normalize("NFC", text or "").strip()
    if not raw:
        return "en"
    if any(ch in TURKISH_DIACRITICS for ch in raw):
        return "tr"
    words = [w.lower() for w in re.findall(r"[^\W_]+", raw, re.UNICODE)]
    if not words:
        return "en"
    tr_hits = sum(
        1 for w in words
        if w in TURKISH_STOPWORDS or w in EXTRA_TR_STOPWORDS or w in _EXTRA_ASCII_TR_WORDS
    )
    en_hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
    if tr_hits > 0 and tr_hits >= en_hits:
        return "tr"
    return "en"


def _is_untranslated_tr_word(tok: str, *, assume_turkish: bool) -> bool:
    if any(ch in TURKISH_DIACRITICS for ch in tok):
        return True
    if tok in _EXTRA_ASCII_TR_WORDS:
        return True
    if _is_likely_untranslated_turkish_token(tok):
        return True
    if assume_turkish and tok.isascii() and len(tok) >= 4:
        if tok not in _EN_FUNCTION_WORDS and not re.search(r"\d", tok):
            # Conservative check: don't flag known English acronyms or hyphenated units
            if not TECHNICAL_ACRONYM_OR_UNIT_RE.fullmatch(tok):
                return False
    return False


@dataclass(frozen=True)
class LanguagePreparationResult:
    """Structured language resolution metadata separating UI, query, retrieval, and output languages."""

    ui_language: str
    query_language: str
    retrieval_language: str
    output_language: str
    original_text: str
    retrieval_query: str
    is_expanded: bool
    is_complete_translation: bool
    glossary_source: str
    glossary_size: int
    matched_mappings: list[dict[str, str]] = field(default_factory=list)
    preserved_acronyms_and_units: list[str] = field(default_factory=list)
    unsupported_terms: list[str] = field(default_factory=list)
    language_mismatch_detected: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare_retrieval_query(
    invention_text: str,
    *,
    ui_language: str = "tr",
    query_language: str = "auto",
    output_language: str = "tr",
    use_extended_glossary: bool = True,
) -> LanguagePreparationResult:
    """
    Prepare an English retrieval query from TR or EN invention text without mutating
    production `catalog_search.py`, dropping acronyms/units, or inventing technical terms.
    """
    ui_lang = ui_language if ui_language in SUPPORTED_LANGUAGES else "tr"
    out_lang = output_language if output_language in SUPPORTED_LANGUAGES else "tr"
    raw = unicodedata.normalize("NFC", invention_text or "").strip()
    detected_lang = detect_text_language(raw)
    resolved_q_lang = detected_lang if query_language == "auto" else (
        query_language if query_language in SUPPORTED_LANGUAGES else detected_lang
    )
    mismatch = (query_language in SUPPORTED_LANGUAGES and bool(raw) and query_language != detected_lang)

    preserved_tokens = extract_preserved_acronyms_and_units(raw)
    warnings: list[str] = []
    if mismatch:
        warnings.append(
            f"LANGUAGE_MISMATCH_DETECTED: Declared query_language='{query_language}' "
            f"but detected '{detected_lang}' from text."
        )

    if not raw:
        return LanguagePreparationResult(
            ui_language=ui_lang,
            query_language=resolved_q_lang,
            retrieval_language="en",
            output_language=out_lang,
            original_text="",
            retrieval_query="",
            is_expanded=False,
            is_complete_translation=False,
            glossary_source="NONE",
            glossary_size=0,
            preserved_acronyms_and_units=[],
            unsupported_terms=[],
            language_mismatch_detected=False,
            warnings=["EMPTY_INVENTION_TEXT"],
        )

    # English queries pass straight through preserving acronyms, units, and technical wording.
    if resolved_q_lang == "en" and not any(ch in TURKISH_DIACRITICS for ch in raw):
        return LanguagePreparationResult(
            ui_language=ui_lang,
            query_language="en",
            retrieval_language="en",
            output_language=out_lang,
            original_text=raw,
            retrieval_query=raw,
            is_expanded=False,
            is_complete_translation=True,
            glossary_source="DIRECT_ENGLISH_PASSTHROUGH",
            glossary_size=0,
            matched_mappings=[],
            preserved_acronyms_and_units=preserved_tokens,
            unsupported_terms=[],
            language_mismatch_detected=mismatch,
            warnings=warnings,
        )

    # Build glossary without modifying production TURKISH_TECHNICAL_GLOSSARY (44 terms).
    if use_extended_glossary:
        glossary = {**TURKISH_TECHNICAL_GLOSSARY, **DRAFTING_EXTENDED_TR_GLOSSARY_V1}
        glossary_name = "BASE_44_PLUS_DRAFTING_EXTENDED_V1"
    else:
        glossary = dict(TURKISH_TECHNICAL_GLOSSARY)
        glossary_name = "PRODUCTION_BASE_44_ONLY"

    # Protect technical acronyms/units by restoring exact tokens during TR lowercasing.
    acronym_placeholders: dict[str, str] = {}
    protected = raw
    for idx, tok in enumerate(sorted(preserved_tokens, key=len, reverse=True)):
        ph = f"__TECHTOK{idx}__"
        acronym_placeholders[ph] = tok
        protected = re.sub(rf"(?<!\w){re.escape(tok)}(?!\w)", ph, protected)

    working = turkish_safe_lower(protected, assume_turkish=True)
    matched: list[dict[str, str]] = []
    mapped_en_tokens: set[str] = set()

    for tr_phrase in sorted(glossary.keys(), key=len, reverse=True):
        pat = rf"(?<!\w){re.escape(turkish_safe_lower(tr_phrase, assume_turkish=True))}(?!\w)"
        if re.search(pat, working):
            en_eq = glossary[tr_phrase]
            matched.append({"turkish": tr_phrase, "english": en_eq})
            for et in re.findall(r"[^\W_]+", en_eq.lower(), re.UNICODE):
                mapped_en_tokens.add(et)
            working = re.sub(pat, f" {en_eq} ", working)

    # Restore protected acronyms/units verbatim (case preserved).
    restored_tokens_lower: set[str] = set()
    for ph, orig_tok in acronym_placeholders.items():
        working = working.replace(ph.lower(), f" {orig_tok} ")
        working = working.replace(ph, f" {orig_tok} ")
        restored_tokens_lower.add(orig_tok.lower())

    raw_tokens = re.findall(r"[^\W_]+(?:[/\-°µ.][^\W_]+)*", working, re.UNICODE)
    stopwords = TURKISH_STOPWORDS | EXTRA_TR_STOPWORDS
    unsupported: list[str] = []
    final_tokens: list[str] = []
    seen_lower: set[str] = set()

    for tok in raw_tokens:
        tl = tok.lower()
        if tl in restored_tokens_lower:
            if tl not in seen_lower:
                final_tokens.append(tok)
                seen_lower.add(tl)
            continue
        if tl in stopwords:
            continue
        if tl in mapped_en_tokens:
            if tl not in seen_lower:
                final_tokens.append(tok)
                seen_lower.add(tl)
            continue
        if _is_untranslated_tr_word(tl, assume_turkish=(resolved_q_lang == "tr")):
            if tok not in unsupported:
                unsupported.append(tok)
            continue
        # Keep numeric/unit tokens and valid English technical terms untouched.
        if re.search(r"\d", tok) or tl in _EN_FUNCTION_WORDS or tok.isascii():
            if tl not in seen_lower:
                final_tokens.append(tok)
                seen_lower.add(tl)
        else:
            if tok not in unsupported:
                unsupported.append(tok)

    retrieval_q = " ".join(final_tokens).strip()
    if not retrieval_q:
        retrieval_q = raw
        warnings.append("ALL_TERMS_UNSUPPORTED_BY_GLOSSARY_FALLBACK_TO_RAW")

    warnings.append(
        "GLOSSARY_NOT_FULL_TRANSLATOR: Deterministic technical dictionary expansion was applied "
        "without fabricating absent features; unsupported Turkish terms are reported transparently."
    )
    if unsupported:
        warnings.append(f"UNSUPPORTED_TURKISH_TERMS_COUNT:{len(unsupported)}")

    return LanguagePreparationResult(
        ui_language=ui_lang,
        query_language=resolved_q_lang,
        retrieval_language="en",
        output_language=out_lang,
        original_text=raw,
        retrieval_query=retrieval_q,
        is_expanded=len(matched) > 0,
        is_complete_translation=False,
        glossary_source=glossary_name,
        glossary_size=len(glossary),
        matched_mappings=matched,
        preserved_acronyms_and_units=preserved_tokens,
        unsupported_terms=unsupported,
        language_mismatch_detected=mismatch,
        warnings=warnings,
    )
