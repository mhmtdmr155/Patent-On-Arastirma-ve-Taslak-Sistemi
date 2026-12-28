"""Domain-Agnostic Technical Relationship Extractor & Verifier (PAT-0800-D01-R08).

Hardens UR-xx verification against Codex Findings A-C:
- NO unbound cue fallback: a spatial/signal cue NEVER counts as preserved without
  explicitly bound owning components inside the same local sub-clause (or unambiguous
  parent-claim inheritance via `depends_on_claim` + explicit anaphora).
- Contrast/clause boundary splitting prevents `"A and B are side-by-side, while C and D..."`
  from satisfying `(C, D) ADJACENT_SIDE_BY_SIDE`.
- Span-based component disambiguation prevents shared words (`"sensor"`, `"soil"`, `"pressure"`)
  from matching two distinct UF-xx components from one span.
- Explicit negation & opposite-placement polarity checks flag `CONTRADICTED` / `REVERSED`
  with hard clean-export blocking (`ERROR`).
- Directed `SIGNAL_DATA_FLOW` verifies active/passive source->target direction.
- `PROCESS_SEQUENCE` binds both `(actor + action)` and verifies explicit forward/reversed
  sequential connectors or numbering; ambiguous sequences escalate to
  `NEEDS_HUMAN_SEMANTIC_REVIEW` with `preserved_mechanical=False`.
- Target-language canonical cues prevent Turkish `"yan yana"` from leaking into EN prompts.

DISCLAIMER: Rule-based structured check (`NOT_COMPLETE_SEMANTIC_VERIFICATION`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Optional
import unicodedata

RELATION_VERIFICATION_DISCLAIMER = (
    "RULE_BASED_TECHNICAL_RELATION_CHECK_NOT_COMPLETE_SEMANTIC_VERIFICATION: "
    "Verifies explicit spatial/geometric placements, directed signal/control cues, "
    "actor+action step sequences, and polarity mechanically against user-disclosed UR-xx records; "
    "abstract paraphrases and ambiguous relations escalate to NEEDS_HUMAN_SEMANTIC_REVIEW."
)

# (subtype, mandatory_in_claims, tr_cues, en_cues)
_SPATIAL_SUBTYPE_DEFS: tuple[tuple[str, bool, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "ADJACENT_SIDE_BY_SIDE",
        True,
        ("yan yana", "yanyana", "bitişik", "bitisik", "komşu konum", "yanında konum"),
        ("side-by-side", "side by side", "adjacent", "co-located", "colocated", "next to each other", "beside each other"),
    ),
    (
        "COAXIAL",
        True,
        ("eş eksenli", "es eksenli", "eksenel hizalı", "eksenel hizali", "koaksiyel", "aynı eksende"),
        ("coaxial", "coaxially", "aligned coaxially", "co-axial", "along the same axis"),
    ),
    (
        "IN_SERIES",
        True,
        ("seri bağlı", "seri bagli", "seri olarak", "seri dizilmiş"),
        ("in series", "connected in series", "series-connected", "series connected"),
    ),
    (
        "IN_PARALLEL",
        True,
        ("paralel bağlı", "paralel bagli", "paralel yerleştirilen", "paralel konumlandırılan", "paralel olarak", "paralel dizilmiş"),
        ("in parallel", "positioned in parallel", "connected in parallel", "mounted in parallel", "parallel-connected", "arranged in parallel"),
    ),
    (
        "OPPOSING_FACING",
        True,
        ("karşılıklı", "karsilikli", "karşı karşıya", "karsi karsiya", "zıt yüzlerde"),
        ("opposing", "facing each other", "mounted opposing", "opposed to each other", "opposite each other"),
    ),
    (
        "MOUNTED_ON",
        False,
        ("üzerinde yerleştirilen", "uzerinde yerlestirilen", "monte edilen", "üzerine monte", "üzerinde yer alan"),
        ("mounted on", "mounted along", "positioned on", "attached to"),
    ),
    (
        "HOUSED_IN",
        False,
        ("içinde", "icinde", "gövdesinde", "govdesinde", "içerisinde yer alan", "barındırır"),
        ("housed in", "enclosed in", "contained within", "inside the housing"),
    ),
)

_SPATIAL_OPPOSITES: dict[str, tuple[str, ...]] = {
    "ADJACENT_SIDE_BY_SIDE": (
        "apart", "separated", "separately", "distant", "remotely", "opposite ends",
        "ayrı", "ayri", "ayrı ayrı", "ayri ayri", "uzak", "farklı noktalarda", "farkli noktalarda",
    ),
    "IN_SERIES": (
        "in parallel", "parallel-connected", "connected in parallel", "arranged in parallel",
        "paralel bağlı", "paralel bagli", "paralel olarak", "paralel yerleştirilen", "paralel",
    ),
    "IN_PARALLEL": (
        "in series", "series-connected", "connected in series", "arranged in series",
        "seri bağlı", "seri bagli", "seri olarak", "seri dizilmiş", "seri",
    ),
    "COAXIAL": (
        "perpendicular", "orthogonal", "off-axis", "dik eksenli", "eksen dışı", "eksen disi",
    ),
    "OPPOSING_FACING": (
        "side-by-side", "side by side", "coaxial", "yan yana", "aynı yönde", "ayni yonde",
    ),
}

_SIGNAL_SUBTYPE_DEFS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "SYNCHRONIZED_WITH",
        ("senkronize", "eşzamanlı", "eszamanli"),
        ("synchronized with", "synchronized", "in sync with"),
    ),
    (
        "FEEDS_SIGNAL",
        ("besler", "beslenerek", "iletir", "iletilerek", "gönderir", "gonderir", "aktarır", "aktarir", "verisini iletir", "yönlendirir"),
        (
            "feeds", "feed", "feeding", "fed by", "fed from", "supplied by",
            "transmits", "transmit", "transmitting", "transmitted by", "sends", "send", "sending", "sent by",
            "routes", "route", "routing", "routed by", "outputs to", "forwards", "forward", "delivers",
        ),
    ),
    (
        "CONTROLS_REGULATES",
        ("düzenler", "duzenler", "duzenlenerek", "tetikler", "tetiklenerek", "sürer", "surer", "surulerek", "kontrol eder", "kontrol edilerek", "yönetir", "yonetir", "yonetilerek", "açar", "kapatır", "sınırlar", "sinirlar"),
        (
            "regulates", "regulate", "regulating", "regulated by",
            "triggers", "trigger", "triggering", "triggered by",
            "actuates", "actuate", "actuating", "actuated by",
            "drives", "drive", "driving", "driven by",
            "controls", "control", "controlling", "controlled by",
            "limits", "limit", "limiting", "limited by",
            "caps", "capping", "closes", "opens", "adjusts",
        ),
    ),
)

_CONDITIONAL_CUES: tuple[str, ...] = (
    "düştüğünde", "dustugunde", "aşıldığında", "asildiginda", "algılandığında", "algilandiginda",
    "tespit edildiğinde", "tespit edildiginde", "olduğunda", "oldugunda", "geldiğinde",
    "when", "whenever", "upon detecting", "upon", "if exceeding", "if below",
)

_ROLE_VERB_CUES: tuple[str, ...] = (
    "ölçer", "olcer", "ölçülür", "olculur", "algılar", "algilar", "saptar", "izler",
    "filtreler", "dengeler", "yalıtır", "yalitir", "tara", "tarar", "sınıflandırır",
    "dozajlar", "aydınlatır", "aydinlatir", "kaydeder", "senkronize eder", "doğrular",
    "measures", "senses", "detects", "monitors", "filters", "balances", "isolates",
    "scans", "classifies", "meters", "illuminates", "records", "authenticates", "samples",
    "throttles", "switches", "regulates", "controls", "feeds", "triggers", "limits",
)

_TR_POST_NEG_IMMEDIATE: tuple[str, ...] = (
    "degil", "degildir", "olmadan", "olmaksizin", "yerine", "olmayacak sekilde",
)
_TR_POST_NEG_PARTICIPLES: tuple[str, ...] = (
    "yerlestirilmeden", "yerlestirilmeyen", "konumlandirilmadan", "konumlandirilmayan",
    "baglanmadan", "baglanmayan", "hizalanmadan", "hizalanmayan", "monte edilmeden",
    "beslemeden", "duzenlemeden", "tetiklemeden", "kontrol etmeden", "surmeden",
)
_EN_PRE_NEG_CUES: tuple[str, ...] = (
    "not", "never", "no longer", "non-", "instead of", "rather than",
    "neither", "nor", "excluding", "avoiding", "does not", "do not",
    "is not", "are not", "cannot", "can not", "fails to", "lacks",
)
_EN_WITHOUT_VERB_RE = re.compile(
    r"\bwithout\s+(?:being|mounting|placing|positioning|arranging|aligning|connecting|feeding|regulating|controlling|triggering)\b",
    re.IGNORECASE,
)
_PREDICATE_SUBCLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:wherein|where|when|whenever|if|while|whereas|although|though|however|but|ancak|fakat|lakin|oysa|ote yandan|öte yandan|iken)\b|;",
    re.IGNORECASE,
)
_SPATIAL_NP_BOUNDARY_RE = re.compile(
    r"\b(?:carry|carries|carrying|feed|feeds|feeding|regulate|regulates|regulating|control|controls|controlling|"
    r"tasir|besleyen|sinirlamak|sinirlar|duzenler|duzenleyen|wherein|where|when|while|whereas)\b|,",
    re.IGNORECASE,
)
_TIME_UNIT_BEFORE_ICINDE_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:ms|ns|µs|us|s|sn|dk|saat|gun)\s+icinde\b",
    re.IGNORECASE,
)
_EN_PREP_MODIFIER_RE = re.compile(
    r"(?:\b(?:mounted|positioned|arranged|placed|aligned|housed|located|attached|installed|disposed)\s+(?:[a-z0-9-]+\s+){0,5})?"
    r"\b(?:on|in|along|inside|within|upon|onto|at)\s+(?:a|an|the|said)?\s*$",
    re.IGNORECASE,
)
_TR_LOCATIVE_POST_RE = re.compile(
    r"^\s*(?:uzerinde|uzerine|icinde|icerisinde|boyunca|altinda)\b",
    re.IGNORECASE,
)
_EN_IMPERATIVE_SIGNAL_START_RE = re.compile(
    r"^(?:please\s+|then\s+|subsequently\s+)?(?:trigger|close|open|regulate|control|adjust|feed|transmit|send|route|limit|cap|drive|actuate)\b",
    re.IGNORECASE,
)
_EN_INSTRUMENT_PREFIX_RE = re.compile(r"\b(?:via|by|using|through)\s+(?:a|an|the|said)?\s*$", re.IGNORECASE)
_TR_AGENTLESS_PASSIVE_VERB_RE = re.compile(r"\b(?:tetiklenir|kapatilir|acilir|duzenlenir|ayarlanir|sinirlanir|yonetilir|beslenir|iletilir)\b", re.IGNORECASE)

_PASSIVE_EN_RE = re.compile(r"\b(?:is|are|was|were|being|be)\s+(?:\w+\s+)?(?:fed|supplied|driven|controlled|regulated|triggered|actuated|transmitted|sent|routed|limited|capped|adjusted)\s+(?:by|from)\b", re.IGNORECASE)
_PASSIVE_TR_RE = re.compile(r"\btarafindan\b|\btarafından\b|beslenen|kontrol edilen|duzenlenen|düzenlenen|tetiklenen|yonetilen|yönetilen|surulen|sürülen", re.IGNORECASE)
_TR_PASSIVE_ADVERBIAL_CUES: frozenset[str] = frozenset({
    "beslenerek", "iletilerek", "duzenlenerek", "tetiklenerek",
    "kontrol edilerek", "yonetilerek", "surulerek",
})
_TR_PASSIVE_FINITE_CUES_BY_SUBTYPE: dict[str, tuple[str, ...]] = {
    "FEEDS_SIGNAL": (
        "beslenir", "beslenmektedir", "iletilir", "iletilmektedir",
        "gönderilir", "gonderilir", "aktarılır", "aktarilir",
        "yönlendirilir", "yonlendirilir",
    ),
    "CONTROLS_REGULATES": (
        "düzenlenir", "duzenlenir", "tetiklenir", "sürülür", "surulur",
        "kontrol edilir", "yönetilir", "yonetilir",
        "sınırlanır", "sinirlanir", "sınırlandırılır", "sinirlandirilir",
    ),
}
_TR_PASSIVE_FINITE_CUES: frozenset[str] = frozenset(
    c.replace("İ", "i").replace("I", "ı").lower()
    .replace("ı", "i").replace("ğ", "g").replace("ü", "u")
    .replace("ş", "s").replace("ö", "o").replace("ç", "c")
    for cs in _TR_PASSIVE_FINITE_CUES_BY_SUBTYPE.values() for c in cs
)
_TR_REL_PARTICIPLE_CUES_BY_SUBTYPE: dict[str, tuple[str, ...]] = {
    "FEEDS_SIGNAL": (
        "beslediği", "besledigi", "ilettiği", "ilettigi",
        "gönderdiği", "gonderdigi", "aktardığı", "aktardigi",
        "yönlendirdiği", "yonlendirdigi",
    ),
    "CONTROLS_REGULATES": (
        "düzenlediği", "duzenledigi", "tetiklediği", "tetikledigi",
        "sürdüğü", "surdugu", "kontrol ettiği", "kontrol ettigi",
        "yönettiği", "yonettigi", "sınırladığı", "sinirladigi",
    ),
}
_TR_REL_PARTICIPLE_CUES: frozenset[str] = frozenset(
    c.replace("İ", "i").replace("I", "ı").lower()
    .replace("ı", "i").replace("ğ", "g").replace("ü", "u")
    .replace("ş", "s").replace("ö", "o").replace("ç", "c")
    for cs in _TR_REL_PARTICIPLE_CUES_BY_SUBTYPE.values() for c in cs
)
_TR_SUBJ_PARTICIPLE_CUES_BY_SUBTYPE: dict[str, tuple[str, ...]] = {
    "FEEDS_SIGNAL": (
        "besleyen", "ileten", "gönderen", "gonderen",
        "aktaran", "yönlendiren", "yonlendiren",
    ),
    "CONTROLS_REGULATES": (
        "düzenleyen", "duzenleyen", "tetikleyen", "süren", "suren",
        "kontrol eden", "yöneten", "yoneten", "sınırlayan", "sinirlayan",
    ),
}
_TR_SUBJ_PARTICIPLE_CUES: frozenset[str] = frozenset(
    c.replace("İ", "i").replace("I", "ı").lower()
    .replace("ı", "i").replace("ğ", "g").replace("ü", "u")
    .replace("ş", "s").replace("ö", "o").replace("ç", "c")
    for cs in _TR_SUBJ_PARTICIPLE_CUES_BY_SUBTYPE.values() for c in cs
)
_TR_PARTICIPLE_NON_COMP_HEAD_RE = re.compile(
    r"\b(?:gore|dogrultusunda|uyarinca|temelinde|uzerinden|araciligiyla|icin|olarak|"
    r"bilgi(?:ye|yi|si|sine|sini|ler\w*)?|veri(?:ye|yi|si|sine|sini|ler\w*)?|"
    r"sinyal(?:e|i|ine|ini|ler\w*)?|olcum(?:e|u|une|unu|ler\w*)?|"
    r"deger(?:e|i|ine|ini|ler\w*)?|sonuc(?:a|u|una|unu|lar\w*)?|"
    r"cikti(?:ya|yi|sina|sini|lar\w*)?|komut(?:a|u|una|unu|lar\w*)?|"
    r"parametre(?:ye|yi|sine|sini|ler\w*)?|durum(?:a|u|una|unu|lar\w*)?)\b",
    re.IGNORECASE,
)
_TR_SUBORD_ADJUNCT_RE = re.compile(
    r"^\s*(?:[a-z0-9'-]{1,18}\s+)?(?:besledigi|ilettigi|gonderdigi|aktardigi|yonlendirdigi|"
    r"duzenledigi|tetikledigi|surdugu|kontrol\s+ettigi|yonettigi|sinirladigi|"
    r"olctugu|algiladigi|saptadigi|urettigi|sagladigi|kaydettigi|bildirdigi)\b"
    r"[^,]{0,28}"
    r"\b(?:gore|dogrultusunda|uyarinca|temelinde|uzerinden|araciligiyla|icin|olarak|"
    r"bilgi\w*|veri\w*|sinyal\w*|olcum\w*|deger\w*|sonuc\w*|cikti\w*|komut\w*|parametre\w*|durum\w*)\b",
    re.IGNORECASE,
)
_TR_COND_SUBJ_TAIL_RE = re.compile(
    r"^\s*(?:[a-z0-9.,%-]+\s+){0,5}(?:dustugunde|asildiginda|oldugunda|oldugundan|bulundugundan|saglandigindan|algilandiginda|tespit\s+edildiginde)\b",
    re.IGNORECASE,
)
_COORD_STOP_WORDS_RE = re.compile(
    r"\b(?:to|into|for|from|by|upon|when|whenever|while|whereas|wherein|if|tarafindan|icin|uzerinde|icinde|olmadan)\b",
    re.IGNORECASE,
)
_COORD_CONJ_RE = re.compile(r"(?:\band\b|\bve\b|\bveya\b|\bor\b|&)", re.IGNORECASE)
_COORD_BARE_COMMA_RE = re.compile(r",\s*(?:a|an|the|said|bir|bu|soz\s+konusu)?\s*", re.IGNORECASE)
_TR_ILE_AGENT_TAIL_RE = re.compile(
    r"^\s*(?:ile|le|la)(?:\s+(?:birlikte|dogrudan|otomatik\s+olarak))?\s*$",
    re.IGNORECASE,
)
_TR_PART_MOD_RE = re.compile(
    r"\b(?:duzenleyen|tetikleyen|yoneten|sinirlayan|besleyen|ileten|ayarlayan|kontrol\s+eden|izole\s+eden)\b",
    re.IGNORECASE,
)
_INTERVENING_VERB_RE = re.compile(
    r"\b(?:feed|feeds|feeding|fed|besler|besleyen|iletir|gonderir|send|sends|transmit|transmits|"
    r"regulate|regulates|regulating|duzenler|trigger|triggers|triggering|tetikler|control|controls|"
    r"kontrol\s+eder|route|routes|limits?|caps?|opens?|closes?|drives?|actuates?|"
    r"icerir|barindirir|kapsar|olcer|algilar|saglar|comprises|includes|contains)\b",
    re.IGNORECASE,
)
_COND_BOUND_SIG_RE = re.compile(
    r"(?:\b(below|under|less than|above|over|greater than|exceeding|exceeds|within)\s+(\d+(?:[.,]\d+)?)\s*(kpa|mpa|pa|bar|mm|cm|nm|ms|ns|s|w|mw|kw|v|mv|a|ma|hz|khz|mhz|ghz|n|°c|%)\b"
    r"|(\d+(?:[.,]\d+)?)\s*(kpa|mpa|pa|bar|mm|cm|nm|ms|ns|s|w|mw|kw|v|mv|a|ma|hz|khz|mhz|ghz|n|°c|%)\s*(altinda|altina|uzerinde|uzerine|icinde))",
    re.IGNORECASE,
)
_COND_LEAD_COMMA_RE = re.compile(
    r"^(?:\s*whereupon\s+)?(?:when|whenever|if|upon)\b[^,]+,",
    re.IGNORECASE,
)
_COND_TR_COMMA_RE = re.compile(
    r"^[^,]*(?:dustugunde|asildiginda|oldugunda|oldugundan|bulundugundan|saglandigindan|algilandiginda|tespit edildiginde|durumunda)\s*,",
    re.IGNORECASE,
)

_ANAPHORA_CUES: tuple[str, ...] = (
    "said sensors", "the sensors", "these sensors", "the two sensors", "said probes",
    "the probes", "said detectors", "the detectors", "said jaws", "the jaws",
    "said elements", "said components", "both components", "the pair", "them",
    "bu iki sensor", "soz konusu sensorler", "anilan sensorler", "bahsedilen sensorler",
    "soz konusu problar", "bu problar", "bu iki prob", "soz konusu ceneler", "bu dedektorler",
)

_NOISE_WORDS = frozenset({
    "ve", "ile", "bir", "bu", "şu", "olan", "için", "icin", "göre", "gore", "olarak",
    "the", "and", "for", "with", "from", "into", "that", "this", "each", "other", "then",
    "first", "second", "third", "when", "upon", "before", "after", "while", "where", "said",
    "sensor", "sensörü", "sensör", "sensoru", "modülü", "modulu", "birimi", "unit",
    "module", "device", "system", "sistem", "kontrol", "control", "body", "gövdesi",
    "probe", "probu", "cell", "hücresi", "hucre", "valve", "vana", "vanasi", "vanası",
})

_ACTION_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "onto", "that", "this", "each", "other",
    "when", "upon", "before", "after", "while", "then", "first", "second", "without", "above",
    "below", "within", "between", "least", "most", "using", "via", "step", "parts", "data",
    "ve", "ile", "bir", "bu", "icin", "olan", "olarak", "gore", "once", "sonra", "olmadan",
    "uzerinde", "altinda", "icinde", "arasinda", "en", "az", "fazla", "kadar", "uzere",
})

_CONTRAST_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:while|whereas|although|though|however|but|ancak|fakat|lakin|oysa|ote yandan|öte yandan|iken)\b",
    re.IGNORECASE,
)

# Canonical English & Turkish display cues so prompts NEVER leak Turkish into EN outputs
_CANONICAL_CUE_BY_LANG: dict[str, dict[str, str]] = {
    "en": {
        "ADJACENT_SIDE_BY_SIDE": "side-by-side",
        "COAXIAL": "coaxially aligned",
        "IN_SERIES": "connected in series",
        "IN_PARALLEL": "positioned in parallel",
        "OPPOSING_FACING": "mounted opposing each other",
        "MOUNTED_ON": "mounted on",
        "HOUSED_IN": "housed in",
        "SYNCHRONIZED_WITH": "synchronized with",
        "FEEDS_SIGNAL": "feeds",
        "CONTROLS_REGULATES": "regulates",
    },
    "tr": {
        "ADJACENT_SIDE_BY_SIDE": "yan yana",
        "COAXIAL": "eş eksenli",
        "IN_SERIES": "seri bağlı",
        "IN_PARALLEL": "paralel yerleştirilen",
        "OPPOSING_FACING": "karşılıklı yerleştirilen",
        "MOUNTED_ON": "üzerinde yerleştirilen",
        "HOUSED_IN": "gövdesinde",
        "SYNCHRONIZED_WITH": "senkronize",
        "FEEDS_SIGNAL": "besler",
        "CONTROLS_REGULATES": "düzenler",
    },
}


def canonical_cue_for_language(subtype: str, output_language: str, fallback: str = "") -> str:
    lang = "en" if str(output_language).lower() == "en" else "tr"
    return _CANONICAL_CUE_BY_LANG.get(lang, {}).get(subtype, fallback)


def _fold_tr_ascii(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    s = s.replace("İ", "i").replace("I", "ı").lower()
    return (
        s.replace("ı", "i").replace("ğ", "g").replace("ü", "u")
        .replace("ş", "s").replace("ö", "o").replace("ç", "c")
    )


def _split_clauses(text: str) -> list[tuple[str, int, int]]:
    src = unicodedata.normalize("NFC", str(text or ""))
    if not src.strip():
        return []
    out: list[tuple[str, int, int]] = []
    for m in re.finditer(r"(?:[^.;!\n?]|(?<=\d)\.(?=\d))+", src):
        seg = m.group(0).strip()
        if len(seg) >= 4:
            lead = len(m.group(0)) - len(m.group(0).lstrip())
            st = m.start() + lead
            out.append((seg, st, st + len(seg)))
    return out or [(src, 0, len(src))]


def _split_subclauses_for_binding(clause: str) -> list[str]:
    """Split a sentence further at contrast connectors so unrelated actor pairs cannot borrow a cue."""
    parts = [p.strip(" ,") for p in _CONTRAST_SPLIT_RE.split(clause or "") if p.strip(" ,")]
    return parts if parts else [clause]


def _cue_span_in_text(cue: str, text_fold: str) -> Optional[tuple[int, int]]:
    cf = _fold_tr_ascii(cue)
    if not cf:
        return None
    if " " in cf or "-" in cf:
        idx = text_fold.find(cf)
        return (idx, idx + len(cf)) if idx >= 0 else None
    m = re.search(rf"(?<!\w){re.escape(cf)}(?!\w)", text_fold)
    return (m.start(), m.end()) if m else None


def _cue_in_text(cue: str, text_fold: str) -> bool:
    return _cue_span_in_text(cue, text_fold) is not None


def _match_cue_groups(text_fold: str, tr_cues: tuple[str, ...], en_cues: tuple[str, ...]) -> Optional[str]:
    for cue in tr_cues + en_cues:
        if _cue_in_text(cue, text_fold):
            return cue
    return None


def _component_tokens(comp_feat: Any) -> list[str]:
    names = [str(getattr(comp_feat, "original_user_text", "") or "")]
    en_tr = getattr(comp_feat, "translated_en_name", None)
    if en_tr:
        names.append(str(en_tr))
    tr_nm = getattr(comp_feat, "translated_tr_name", None)
    if tr_nm:
        names.append(str(tr_nm))
    toks: list[str] = []
    for nm in names:
        for t in re.findall(r"[a-z0-9]+", _fold_tr_ascii(nm)):
            if len(t) >= 3 and t not in _NOISE_WORDS:
                toks.append(t[:5] if len(t) >= 5 else t)
    return list(dict.fromkeys(toks))


def _component_distinctive_stems_per_name(comp_feat: Any) -> list[list[str]]:
    names = [str(getattr(comp_feat, "original_user_text", "") or "")]
    en_tr = getattr(comp_feat, "translated_en_name", None)
    if en_tr:
        names.append(str(en_tr))
    tr_nm = getattr(comp_feat, "translated_tr_name", None)
    if tr_nm:
        names.append(str(tr_nm))
    groups: list[list[str]] = []
    for nm in names:
        g: list[str] = []
        for t in re.findall(r"[a-z0-9]+", _fold_tr_ascii(nm)):
            if len(t) >= 3 and t not in _NOISE_WORDS:
                st = t[:5] if len(t) >= 5 else t
                if st not in g:
                    g.append(st)
        if g:
            groups.append(g)
    return groups


def _match_component_spans(clause_fold: str, comp_features: list[Any]) -> list[tuple[str, str, int, int, int]]:
    """
    Span-based component matching with overlap deduplication.
    Returns list of `(feature_id, original_user_text, start, end, specificity_score)` sorted by `start`.
    """
    raw_hits: list[tuple[str, str, int, int, int]] = []
    for cf in comp_features or []:
        fid = str(getattr(cf, "feature_id", "") or "")
        orig = str(getattr(cf, "original_user_text", "") or "")
        en_tr = str(getattr(cf, "translated_en_name", "") or "")
        tr_nm = str(getattr(cf, "translated_tr_name", "") or "")
        if not fid or not orig:
            continue
        best: Optional[tuple[int, int, int]] = None
        # Priority 1: exact normalized phrase match
        for nm in [orig] + ([en_tr] if en_tr else []) + ([tr_nm] if tr_nm else []):
            nf = _fold_tr_ascii(nm).strip()
            if nf and len(nf) >= 3:
                m = re.search(rf"(?<!\w){re.escape(nf)}(?!\w)", clause_fold)
                if m:
                    spec = 100 + len(nf)
                    if best is None or spec > best[2]:
                        best = (m.start(), m.end(), spec)
        # Priority 2: strict multi-stem match (single-word name may match 1 distinctive stem; multi-word requires >=2 OR all!)
        if best is None:
            for grp in _component_distinctive_stems_per_name(cf):
                all_hits_per_stem = [
                    [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){re.escape(st)}[a-z0-9]*", clause_fold)]
                    for st in grp
                ]
                matched_stems = [hits for hits in all_hits_per_stem if hits]
                need = 1 if len(grp) == 1 else min(len(grp), 2)
                # For 3+ stem component names (e.g. "seam flaw analyzer" -> ['seam','flaw','analy']),
                # require the trailing head-noun stem prefix (4 chars for Turkish plural/possessive softening
                # such as 'çeneleri' <-> 'çenesi') so plain phenomenon phrases ("seam flaws") cannot
                # falsely impersonate the hardware/analyzer component!
                if len(grp) >= 3 and not all_hits_per_stem[-1]:
                    head_pref = grp[-1][:4] if len(grp[-1]) >= 4 else grp[-1]
                    if not re.search(rf"(?<!\w){re.escape(head_pref)}[a-z0-9]*", clause_fold):
                        continue
                if len(matched_stems) >= need:
                    # Pick the tightest cluster (minimum e0 - s0) so earlier shared tokens (e.g. "toprak kazığı")
                    # never prevent matching a later compound noun phrase ("toprak nem probu").
                    if len(matched_stems) == 1:
                        s0, e0 = matched_stems[0][0]
                    else:
                        best_cl: Optional[tuple[int, int]] = None
                        for anchor in matched_stems[0]:
                            chosen_p = [anchor]
                            for other_list in matched_stems[1:]:
                                chosen_p.append(min(other_list, key=lambda p: abs(p[0] - anchor[0])))
                            cs0 = min(p[0] for p in chosen_p)
                            ce0 = max(p[1] for p in chosen_p)
                            if best_cl is None or (ce0 - cs0) < (best_cl[1] - best_cl[0]):
                                best_cl = (cs0, ce0)
                        assert best_cl is not None
                        s0, e0 = best_cl
                    # Reject wildly spread matches (> 48 chars) so two unrelated words cannot form a fake component span
                    if (e0 - s0) <= 48:
                        spec = 20 * len(matched_stems) + (e0 - s0)
                        if best is None or spec > best[2]:
                            best = (s0, e0, spec)
        if best is not None:
            raw_hits.append((fid, orig, best[0], best[1], best[2]))

    # Greedy deduplication: longest/most specific match owns its span; one span binds to at most one UF-xx
    raw_hits.sort(key=lambda x: (-x[4], x[2]))
    chosen: list[tuple[str, str, int, int, int]] = []
    seen_fids: set[str] = set()
    for hit in raw_hits:
        fid, orig, s, e, spec = hit
        if fid in seen_fids:
            continue
        overlaps = any(not (e <= cs or s >= ce) for _, _, cs, ce, _ in chosen)
        if overlaps:
            continue
        seen_fids.add(fid)
        chosen.append(hit)
    chosen.sort(key=lambda x: x[2])
    return chosen


def _components_in_clause(clause_fold: str, comp_features: list[Any]) -> list[tuple[str, str, int]]:
    return [(fid, orig, st) for fid, orig, st, _, _ in _match_component_spans(clause_fold, comp_features)]


def _collect_coordinated_group(
    spans: list[tuple[str, str, int, int, int]],
    anchor_idx: int,
    direction: int,
    sub_fold: str,
    *,
    allow_bare_comma: bool = True,
) -> list[tuple[str, str, int, int, int]]:
    """Collect coordinated component spans walking left (`-1`) or right (`+1`) from `anchor_idx`."""
    if not spans or anchor_idx < 0 or anchor_idx >= len(spans):
        return []
    group: list[tuple[str, str, int, int, int]] = [spans[anchor_idx]]
    cur = anchor_idx
    while True:
        nxt = cur + direction
        if nxt < 0 or nxt >= len(spans):
            break
        left_h, right_h = (spans[nxt], spans[cur]) if direction < 0 else (spans[cur], spans[nxt])
        between = sub_fold[left_h[3] : right_h[2]]
        if len(between) > 36 or ";" in between:
            break
        if _INTERVENING_VERB_RE.search(between) or _COORD_STOP_WORDS_RE.search(between):
            break
        if (
            direction > 0
            and "," in between
            and re.match(r"^\s*(?:is|are|was|were)\s+(?:\w+\s+)?(?:fed|supplied|driven|controlled|regulated|triggered|actuated|transmitted|sent|routed|limited|capped|adjusted)\b", sub_fold[right_h[3] :])
        ):
            break
        if _COORD_CONJ_RE.search(between) or (allow_bare_comma and _COORD_BARE_COMMA_RE.fullmatch(between.strip())):
            group.append(spans[nxt])
            cur = nxt
            continue
        break
    group.sort(key=lambda h: h[2])
    return group


def _filter_tr_loc_inst(
    spans: list[tuple[str, str, int, int, int]],
    sub_fold: str,
    *,
    drop_ile: bool = True,
) -> list[tuple[str, str, int, int, int]]:
    """Filter Turkish locative substrates (-da/-de/-nda/-nde/-ta/-te, üzerinde/içinde/boyunca/altında) and optional instrumental phrases."""
    out: list[tuple[str, str, int, int, int]] = []
    for h in spans:
        tok_h = sub_fold[h[2] : h[3]]
        orig_f = _fold_tr_ascii(h[1]).strip()
        has_loc_suffix = (
            any(tok_h.endswith(sfx) for sfx in ("nda", "nde", "da", "de", "ta", "te"))
            and not (len(orig_f) >= 2 and tok_h[-2:] == orig_f[-2:])
        )
        if has_loc_suffix:
            continue
        aft_h = sub_fold[h[3] : min(len(sub_fold), h[3] + 22)]
        if _TR_LOCATIVE_POST_RE.match(aft_h):
            continue
        if drop_ile:
            if re.match(r"^\s*ile\b", aft_h):
                continue
            if (
                re.match(r"^(?:le|la)\s+birlikte\b", aft_h)
                or (tok_h.endswith(("le", "la")) and re.match(r"^\s+birlikte\b", aft_h))
            ):
                continue
        out.append(h)
    return out


def _extract_action_stems(step_text: str, comp_features: list[Any]) -> list[str]:
    """Extract distinctive operation/verb stems from a step text (excluding component names & stopwords)."""
    st_fold = _fold_tr_ascii(step_text)
    comp_stems: set[str] = set()
    for cf in comp_features or []:
        comp_stems.update(_component_tokens(cf))
    action_stems: list[str] = []
    for tok in re.findall(r"[a-z]{3,}", st_fold):
        if tok in _ACTION_STOP_WORDS or tok in _NOISE_WORDS:
            continue
        st5 = tok[:5] if len(tok) >= 5 else tok
        if st5 in comp_stems:
            continue
        # Prefer salient verb/operation stems
        if st5 not in action_stems:
            action_stems.append(st5)
    return action_stems[:4]


@dataclass
class StructuredTechnicalRelation:
    """Single explicit technical relationship extracted strictly from user-disclosed text."""

    ur_id: str
    relation_type: str  # SPATIAL_GEOMETRIC | SIGNAL_DATA_FLOW | PROCESS_SEQUENCE | CONDITIONAL_TRIGGER | COMPONENT_ROLE
    relation_subtype: str
    source_uf_ids: list[str]
    target_uf_ids: list[str]
    source_entities: list[str]
    target_entities: list[str]
    relation_cue_raw: str
    source_field: str
    original_text_span: dict[str, int]
    original_user_text: str
    mandatory_in_claims: bool = False
    source_action: str = ""
    target_action: str = ""
    actor_ambiguous: bool = False
    condition_signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_prompt_summary(self, output_language: Optional[str] = None) -> str:
        src = ", ".join(self.source_entities) if self.source_entities else ", ".join(self.source_uf_ids)
        tgt = ", ".join(self.target_entities) if self.target_entities else ", ".join(self.target_uf_ids)
        mand = " [MUST INCLUDE IN CLAIMS]" if self.mandatory_in_claims else ""
        cue_disp = (
            canonical_cue_for_language(self.relation_subtype, output_language, self.relation_cue_raw)
            if output_language
            else self.relation_cue_raw
        )
        if tgt:
            return f"[{self.ur_id}] {self.relation_type}:{self.relation_subtype}{mand} ({src} -> {tgt}) cue=\"{cue_disp}\""
        return f"[{self.ur_id}] {self.relation_type}:{self.relation_subtype}{mand} ({src}) cue=\"{cue_disp}\""


@dataclass
class RelationCheckDetail:
    """Mechanical verification audit record for a single `UR-xx` technical relation."""

    ur_id: str
    relation_type: str
    relation_subtype: str
    source_uf_ids: list[str]
    target_uf_ids: list[str]
    original_user_text: str
    source_field: str
    mandatory_in_claims: bool
    status: str
    preserved_mechanical: bool
    present_in_claims: bool
    needs_human_semantic_review: bool
    matched_clause: Optional[str] = None
    reason: str = ""
    issue_code: Optional[str] = None
    source_action: str = ""
    target_action: str = ""
    matched_section: Optional[str] = None
    matched_claim_number: Optional[int] = None
    polarity: str = "UNKNOWN"  # POSITIVE | NEGATED | REVERSED | UNKNOWN
    direction_verified: Optional[bool] = None
    inherited_from_claim: Optional[int] = None
    substituted_actor_uf_id: Optional[str] = None
    substituted_recipient_uf_id: Optional[str] = None
    matched_text_span: Optional[dict[str, int]] = None
    ambiguous_signal_recipient: bool = False
    violation_claim_number: Optional[int] = None
    violation_section: Optional[str] = None
    violation_text_span: Optional[dict[str, int]] = None
    violation_clause: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RelationVerificationSummary:
    """Aggregate mechanical relation coverage separated from UF component & UC constraint metrics."""

    total: int
    preserved_mechanical: int
    preserved_in_claims: int
    needs_human_semantic_review: int
    missing_mandatory_in_claims: int
    relation_coverage_rate: Optional[float]
    claim_relation_coverage_rate: Optional[float]
    details: list[RelationCheckDetail] = field(default_factory=list)
    disclaimer: str = RELATION_VERIFICATION_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "preserved_mechanical": self.preserved_mechanical,
            "preserved_in_claims": self.preserved_in_claims,
            "needs_human_semantic_review": self.needs_human_semantic_review,
            "missing_mandatory_in_claims": self.missing_mandatory_in_claims,
            "relation_coverage_rate": self.relation_coverage_rate,
            "claim_relation_coverage_rate": self.claim_relation_coverage_rate,
            "details": [d.to_dict() for d in self.details],
            "disclaimer": self.disclaimer,
        }


def extract_structured_relations(
    fields: list[tuple[str, str]],
    component_features: list[Any],
    *,
    source_language: str = "tr",
) -> list[StructuredTechnicalRelation]:
    """Deterministically extract domain-agnostic technical relationships (`UR-xx`) from user disclosure."""
    del source_language
    seen: set[tuple[str, str, tuple[str, ...], tuple[str, ...], str, str]] = set()
    out: list[StructuredTechnicalRelation] = []

    def _add_rel(rel: StructuredTechnicalRelation) -> None:
        key = (
            rel.relation_type,
            rel.relation_subtype,
            tuple(sorted(set(rel.source_uf_ids))),
            tuple(sorted(set(rel.target_uf_ids))),
            rel.source_action,
            rel.target_action,
        )
        if key in seen:
            return
        seen.add(key)
        out.append(rel)

    _field_order = {"proposed_solution": 0, "working_steps": 1, "title": 2}
    focus_fields = sorted(
        [(fn, txt) for fn, txt in fields if fn in _field_order and str(txt or "").strip()],
        key=lambda item: _field_order.get(item[0], 99),
    )
    for fld_name, raw_text in focus_fields:
        for seg, st, en in _split_clauses(raw_text):
            seg_fold = _fold_tr_ascii(seg)
            comp_spans = _match_component_spans(seg_fold, component_features)
            comp_hits = [(fid, orig, st_c) for fid, orig, st_c, _, _ in comp_spans]
            comp_char_ranges = [(st_c, en_c) for _, _, st_c, en_c, _ in comp_spans]

            def _cue_outside_components(c_st: int, c_en: int) -> bool:
                return all(c_en <= rs or c_st >= re_c for rs, re_c in comp_char_ranges)

            # 1. Spatial / Geometric relations
            for subtype, mandatory, tr_cues, en_cues in _SPATIAL_SUBTYPE_DEFS:
                cue = _match_cue_groups(seg_fold, tr_cues, en_cues)
                if not cue:
                    continue
                c_sp = _cue_span_in_text(cue, seg_fold)
                c_pos = c_sp[0] if c_sp else 0
                c_end = c_sp[1] if c_sp else c_pos
                if not _cue_outside_components(c_pos, c_end):
                    continue
                # Temporal guard: Turkish "15 ms içinde" is a time constraint, NOT spatial HOUSED_IN!
                if subtype == "HOUSED_IN" and cue in {"içinde", "icinde"}:
                    pre_ic = seg_fold[max(0, c_pos - 16) : c_end]
                    if _TIME_UNIT_BEFORE_ICINDE_RE.search(pre_ic):
                        continue
                # Local NP/clause scoping for symmetric spatial cues (prevents pairing S06 jaws with slip detector / valve!)
                local_hits = comp_hits
                symmetric_pair = subtype in {
                    "ADJACENT_SIDE_BY_SIDE", "COAXIAL", "IN_SERIES", "IN_PARALLEL", "OPPOSING_FACING",
                }
                if symmetric_pair:
                    # Find tightest sub-segment around cue bounded by finite verbs/commas
                    left_b = 0
                    right_b = len(seg_fold)
                    for bm in _SPATIAL_NP_BOUNDARY_RE.finditer(seg_fold):
                        if bm.end() <= c_pos:
                            left_b = bm.end()
                        elif bm.start() >= c_end:
                            right_b = bm.start()
                            break
                    local_seg_hits = [h for h in comp_spans if left_b <= h[2] < right_b]
                    # Filter Turkish locative substrate ("karıştırma manifoldu üzerinde yan yana yerleştirilen A ve B")
                    after_cue_hits = [h for h in local_seg_hits if h[2] >= c_end]
                    if len(after_cue_hits) >= 2:
                        non_loc = [
                            h for h in local_seg_hits
                            if not _TR_LOCATIVE_POST_RE.match(seg_fold[h[3] : min(len(seg_fold), h[3] + 18)])
                        ]
                        if non_loc:
                            local_seg_hits = non_loc
                    if local_seg_hits:
                        local_hits = [(fid, orig, st_c) for fid, orig, st_c, _, _ in local_seg_hits]

                eff_mandatory = mandatory
                if len(local_hits) >= 2:
                    before_c = [h for h in local_hits if h[2] < c_pos]
                    after_c = [h for h in local_hits if h[2] >= c_end]
                    if symmetric_pair and len(before_c) >= 2:
                        chosen_pair = before_c[-2:]
                    elif symmetric_pair and len(after_c) >= 2:
                        chosen_pair = after_c[:2]
                    else:
                        ranked_by_dist = sorted(local_hits, key=lambda h: abs(h[2] - c_pos))[:2]
                        chosen_pair = sorted(ranked_by_dist, key=lambda h: h[2])
                    src_ids, src_ents = [chosen_pair[0][0]], [chosen_pair[0][1]]
                    tgt_ids, tgt_ents = [chosen_pair[1][0]], [chosen_pair[1][1]]
                elif len(local_hits) == 1:
                    src_ids, src_ents = [local_hits[0][0]], [local_hits[0][1]]
                    tgt_ids, tgt_ents = [], []
                elif mandatory:
                    has_bound_same = any(
                        r.relation_type == "SPATIAL_GEOMETRIC"
                        and r.relation_subtype == subtype
                        and bool(r.source_uf_ids or r.target_uf_ids)
                        for r in out
                    )
                    if has_bound_same:
                        continue
                    src_ids, src_ents, tgt_ids, tgt_ents = [], [], [], []
                    eff_mandatory = False
                else:
                    continue
                _add_rel(
                    StructuredTechnicalRelation(
                        ur_id="",
                        relation_type="SPATIAL_GEOMETRIC",
                        relation_subtype=subtype,
                        source_uf_ids=src_ids,
                        target_uf_ids=tgt_ids,
                        source_entities=src_ents,
                        target_entities=tgt_ents,
                        relation_cue_raw=cue,
                        source_field=fld_name,
                        original_text_span={"start": st, "end": en},
                        original_user_text=seg,
                        mandatory_in_claims=eff_mandatory,
                    )
                )

            # 2. Signal / Data Flow / Control relations (predicate-subclause, modifier, voice & imperative aware!)
            if fld_name in {"proposed_solution", "working_steps"} and comp_hits:
                for psub in [p.strip(" ,") for p in _PREDICATE_SUBCLAUSE_SPLIT_RE.split(seg_fold) if p.strip(" ,")]:
                    psub_spans = _match_component_spans(psub, component_features)
                    if not psub_spans:
                        continue
                    psub_comp_ranges = [(s_c, e_c) for _, _, s_c, e_c, _ in psub_spans]

                    def _cue_outside_psub(c_st: int, c_en: int) -> bool:
                        return all(c_en <= rs or c_st >= re_c for rs, re_c in psub_comp_ranges)

                    for subtype, tr_cues, en_cues in _SIGNAL_SUBTYPE_DEFS:
                        cue = None
                        c_sp = None
                        for cand_c in tr_cues + en_cues:
                            sp_c = _cue_span_in_text(cand_c, psub)
                            if sp_c is not None and _cue_outside_psub(sp_c[0], sp_c[1]) and not _local_negated_around_cue(psub, sp_c[0], sp_c[1]):
                                cue = cand_c
                                c_sp = sp_c
                                break
                        if cue and c_sp is not None:
                            c_pos, c_end = c_sp
                            is_passive_local = bool(
                                _PASSIVE_EN_RE.search(psub[max(0, c_pos - 22) : min(len(psub), c_end + 18)])
                                or _PASSIVE_TR_RE.search(psub[max(0, c_pos - 22) : min(len(psub), c_end + 22)])
                                or (re.search(r"\b(?:by|from)\b", psub[c_end : min(len(psub), c_end + 12)]) and cue.endswith(("ed", "en")))
                            )
                            before_c = [h for h in psub_spans if h[2] < c_pos]
                            after_c = [h for h in psub_spans if h[2] >= c_end]
                            is_imperative = bool(_EN_IMPERATIVE_SIGNAL_START_RE.match(psub)) and not before_c
                            is_tr_agentless_passive = bool(_TR_AGENTLESS_PASSIVE_VERB_RE.search(psub[c_pos : min(len(psub), c_end + 4)])) and not ("tarafindan" in psub or " ile " in psub)

                            actor_ambig = False
                            src_ids_s: list[str] = []
                            src_ents_s: list[str] = []
                            tgt_ids_s: list[str] = []
                            tgt_ents_s: list[str] = []

                            # Intransitive trigger in conditional clause ("when the optical slip detector triggers") -> skip bogus SIGNAL_DATA_FLOW!
                            skip_finite = (not after_c and cue in {"triggers", "trigger", "tetiklendiginde"} and len(psub_spans) == 1)
                            if not skip_finite:
                                if is_imperative:
                                    # Imperative verb ("Trigger the irrigation valve via the flow control center")
                                    obj_hits = [h for h in after_c if not _EN_INSTRUMENT_PREFIX_RE.search(psub[max(0, h[2] - 20) : h[2]])]
                                    inst_hits = [h for h in after_c if _EN_INSTRUMENT_PREFIX_RE.search(psub[max(0, h[2] - 20) : h[2]])]
                                    if obj_hits:
                                        tgt_ids_s = [obj_hits[0][0]]
                                        tgt_ents_s = [obj_hits[0][1]]
                                    if inst_hits:
                                        src_ids_s = [inst_hits[0][0]]
                                        src_ents_s = [inst_hits[0][1]]
                                    else:
                                        actor_ambig = True
                                elif is_tr_agentless_passive:
                                    tgt_ids_s = [psub_spans[-1][0]]
                                    tgt_ents_s = [psub_spans[-1][1]]
                                    actor_ambig = True
                                elif before_c and after_c:
                                    if is_passive_local and subtype != "SYNCHRONIZED_WITH":
                                        # "<target> is regulated by <source>"
                                        src_ids_s = [after_c[0][0]]
                                        src_ents_s = [after_c[0][1]]
                                        tgt_ids_s = [before_c[-1][0]]
                                        tgt_ents_s = [before_c[-1][1]]
                                    else:
                                        # Exclude prepositional placement modifiers (e.g., "on a mixing manifold" in S01-EN!)
                                        non_mod_before = [
                                            h for h in before_c
                                            if not _EN_PREP_MODIFIER_RE.search(psub[max(0, h[2] - 55) : h[2]])
                                        ]
                                        eff_src = non_mod_before if non_mod_before else before_c
                                        if subtype == "SYNCHRONIZED_WITH":
                                            src_ids_s = [eff_src[-1][0]]
                                            src_ents_s = [eff_src[-1][1]]
                                        else:
                                            # Keep ALL coordinated subjects when pure coordination separates them
                                            src_grp = _collect_coordinated_group(eff_src, len(eff_src) - 1, -1, psub, allow_bare_comma=True)
                                            src_ids_s = [h[0] for h in src_grp]
                                            src_ents_s = [h[1] for h in src_grp]
                                        tgt_grp = _collect_coordinated_group(after_c, 0, +1, psub, allow_bare_comma=True)
                                        tgt_ids_s = [h[0] for h in tgt_grp]
                                        tgt_ents_s = [h[1] for h in tgt_grp]
                                elif len(psub_spans) >= 2:
                                    if before_c:
                                        # Turkish SOV branch: filter locative substrates ("üzerinde/içinde/boyunca")
                                        # and instrumental phrases ("ile", "-le/-la birlikte") before selecting actor/target.
                                        non_loc_b = _filter_tr_loc_inst(before_c, psub, drop_ile=True)
                                        eff_b = non_loc_b if len(non_loc_b) >= 2 else before_c
                                        tgt_grp = _collect_coordinated_group(eff_b, len(eff_b) - 1, -1, psub, allow_bare_comma=False)
                                        if len(tgt_grp) >= len(eff_b):
                                            tgt_grp = [eff_b[-1]]
                                        tgt_h = tgt_grp[0]
                                        rem_before_tgt = [h_p for h_p in eff_b if h_p[2] < tgt_h[2]]
                                        pre_tgt = []
                                        for _idx_p, h_p in enumerate(rem_before_tgt):
                                            _next_s = rem_before_tgt[_idx_p + 1][2] if _idx_p + 1 < len(rem_before_tgt) else tgt_h[2]
                                            _seg_p = psub[h_p[3] : min(_next_s, h_p[3] + 28)]
                                            _m_pm = _TR_PART_MOD_RE.search(_seg_p)
                                            _seg_adj_p = psub[h_p[3] : min(_next_s, h_p[3] + 48)]
                                            _m_adj_p = _TR_SUBORD_ADJUNCT_RE.search(_seg_adj_p)
                                            if (
                                                not (_m_pm and "," not in _seg_p[: _m_pm.start()])
                                                and not (_m_adj_p and "," not in _seg_adj_p[: _m_adj_p.start()])
                                            ):
                                                pre_tgt.append(h_p)
                                        if not pre_tgt:
                                            pre_tgt = rem_before_tgt
                                        tgt_ids_s = [h[0] for h in tgt_grp]
                                        tgt_ents_s = [h[1] for h in tgt_grp]
                                        if pre_tgt:
                                            src_grp = _collect_coordinated_group(pre_tgt, len(pre_tgt) - 1, -1, psub, allow_bare_comma=True)
                                            src_ids_s = [h[0] for h in src_grp]
                                            src_ents_s = [h[1] for h in src_grp]
                                        else:
                                            src_ids_s = [eff_b[0][0]]
                                            src_ents_s = [eff_b[0][1]]
                                    else:
                                        src_ids_s = [psub_spans[0][0]]
                                        src_ents_s = [psub_spans[0][1]]
                                        tgt_ids_s = [psub_spans[1][0]]
                                        tgt_ents_s = [psub_spans[1][1]]
                                else:
                                    # Single component only -> cannot establish directed actor->target mechanically!
                                    src_ids_s = [psub_spans[0][0]]
                                    src_ents_s = [psub_spans[0][1]]
                                    actor_ambig = True

                                _add_rel(
                                    StructuredTechnicalRelation(
                                        ur_id="",
                                        relation_type="SIGNAL_DATA_FLOW",
                                        relation_subtype=subtype,
                                        source_uf_ids=src_ids_s,
                                        target_uf_ids=tgt_ids_s,
                                        source_entities=src_ents_s,
                                        target_entities=tgt_ents_s,
                                        relation_cue_raw=cue,
                                        source_field=fld_name,
                                        original_text_span={"start": st, "end": en},
                                        original_user_text=seg,
                                        mandatory_in_claims=False,
                                        source_action=_fold_tr_ascii(cue)[:20],
                                        actor_ambiguous=actor_ambig,
                                        condition_signature=_extract_condition_signature(seg_fold),
                                    )
                                )

                        # Turkish subject relative participle extraction: "<target> <participle(-en/-an)> <actor>"
                        for part_c in _TR_SUBJ_PARTICIPLE_CUES_BY_SUBTYPE.get(subtype, ()):
                            sp_p = _cue_span_in_text(part_c, psub)
                            if sp_p is None:
                                continue
                            p_st, p_en = sp_p
                            if not _cue_outside_psub(p_st, p_en) or _local_negated_around_cue(psub, p_st, p_en):
                                continue
                            p_before = _filter_tr_loc_inst([h for h in psub_spans if h[2] < p_st], psub, drop_ile=True)
                            p_after = [h for h in psub_spans if h[2] >= p_en]
                            if not (p_before and p_after):
                                continue
                            gap_b = psub[p_before[-1][3] : p_st]
                            gap_a = psub[p_en : p_after[0][2]]
                            if (
                                "," in gap_b
                                or _INTERVENING_VERB_RE.search(gap_b)
                                or len(gap_b.strip()) > 18
                                or len(gap_b.strip().split()) > 2
                            ):
                                continue
                            if (
                                "," in gap_a
                                or _INTERVENING_VERB_RE.search(gap_a)
                                or len(gap_a.strip()) > 20
                                or _TR_PARTICIPLE_NON_COMP_HEAD_RE.search(gap_a)
                            ):
                                continue
                            tgt_grp_p = _collect_coordinated_group(p_before, len(p_before) - 1, -1, psub, allow_bare_comma=False)
                            src_grp_p = _collect_coordinated_group(p_after, 0, +1, psub, allow_bare_comma=False)
                            p_tgt_ids = [h[0] for h in tgt_grp_p]
                            p_tgt_ents = [h[1] for h in tgt_grp_p]
                            p_src_ids = [h[0] for h in src_grp_p]
                            p_src_ents = [h[1] for h in src_grp_p]
                            if p_src_ids and p_tgt_ids and set(p_src_ids) != set(p_tgt_ids):
                                _add_rel(
                                    StructuredTechnicalRelation(
                                        ur_id="",
                                        relation_type="SIGNAL_DATA_FLOW",
                                        relation_subtype=subtype,
                                        source_uf_ids=p_src_ids,
                                        target_uf_ids=p_tgt_ids,
                                        source_entities=p_src_ents,
                                        target_entities=p_tgt_ents,
                                        relation_cue_raw=part_c,
                                        source_field=fld_name,
                                        original_text_span={"start": st, "end": en},
                                        original_user_text=seg,
                                        mandatory_in_claims=False,
                                        source_action=_fold_tr_ascii(part_c)[:20],
                                        actor_ambiguous=False,
                                        condition_signature=_extract_condition_signature(seg_fold),
                                    )
                                )
                                break

            # 3. Conditional trigger relations
            if fld_name in {"proposed_solution", "working_steps"}:
                cond_cue = next((c for c in _CONDITIONAL_CUES if _cue_in_text(c, seg_fold)), None)
                if cond_cue and comp_hits:
                    _add_rel(
                        StructuredTechnicalRelation(
                            ur_id="",
                            relation_type="CONDITIONAL_TRIGGER",
                            relation_subtype="CONDITION_ACTION",
                            source_uf_ids=[comp_hits[0][0]],
                            target_uf_ids=[comp_hits[-1][0]] if len(comp_hits) >= 2 else [],
                            source_entities=[comp_hits[0][1]],
                            target_entities=[comp_hits[-1][1]] if len(comp_hits) >= 2 else [],
                            relation_cue_raw=cond_cue,
                            source_field=fld_name,
                            original_text_span={"start": st, "end": en},
                            original_user_text=seg,
                            mandatory_in_claims=False,
                        )
                    )

            # 4. Component role relations (skip cues inside component names or negated noun phrases!)
            if fld_name in {"proposed_solution", "working_steps"} and comp_hits:
                role_cue = None
                for rc in _ROLE_VERB_CUES:
                    sp_r = _cue_span_in_text(rc, seg_fold)
                    if sp_r is not None and _cue_outside_components(sp_r[0], sp_r[1]) and not _local_negated_around_cue(seg_fold, sp_r[0], sp_r[1]):
                        role_cue = rc
                        break
                if role_cue:
                    _add_rel(
                        StructuredTechnicalRelation(
                            ur_id="",
                            relation_type="COMPONENT_ROLE",
                            relation_subtype="DISCLOSED_FUNCTION",
                            source_uf_ids=[comp_hits[0][0]],
                            target_uf_ids=[],
                            source_entities=[comp_hits[0][1]],
                            target_entities=[],
                            relation_cue_raw=role_cue,
                            source_field=fld_name,
                            original_text_span={"start": st, "end": en},
                            original_user_text=seg,
                            mandatory_in_claims=False,
                            source_action=_fold_tr_ascii(role_cue)[:20],
                        )
                    )

    # 5. Process sequence relations from numbered working_steps (binding actor AND operation!)
    for fld_name, raw_text in fields:
        if fld_name != "working_steps" or not str(raw_text or "").strip():
            continue
        numbered = list(re.finditer(r"(?:^|\s)(\d+)\s*[\.\)]\s*(.+?)(?=(?:\s\d+\s*[\.\)]\s*)|$)", str(raw_text), re.DOTALL))
        if len(numbered) >= 2:
            for i in range(len(numbered) - 1):
                s1 = numbered[i].group(2).strip()
                s2 = numbered[i + 1].group(2).strip()
                h1 = _components_in_clause(_fold_tr_ascii(s1), component_features)
                h2 = _components_in_clause(_fold_tr_ascii(s2), component_features)
                a1 = _extract_action_stems(s1, component_features)
                a2 = _extract_action_stems(s2, component_features)
                src_ids = [h1[0][0]] if h1 else [f"STEP_{numbered[i].group(1)}"]
                tgt_ids = [h2[0][0]] if h2 else [f"STEP_{numbered[i + 1].group(1)}"]
                src_ents = [h1[0][1]] if h1 else [s1[:45]]
                tgt_ents = [h2[0][1]] if h2 else [s2[:45]]
                _add_rel(
                    StructuredTechnicalRelation(
                        ur_id="",
                        relation_type="PROCESS_SEQUENCE",
                        relation_subtype=f"STEP_{numbered[i].group(1)}_BEFORE_{numbered[i + 1].group(1)}",
                        source_uf_ids=src_ids,
                        target_uf_ids=tgt_ids,
                        source_entities=src_ents,
                        target_entities=tgt_ents,
                        relation_cue_raw=f"step {numbered[i].group(1)} -> step {numbered[i + 1].group(1)}",
                        source_field="working_steps",
                        original_text_span={"start": numbered[i].start(2), "end": numbered[i + 1].end(2)},
                        original_user_text=f"{numbered[i].group(1)}. {s1} -> {numbered[i + 1].group(1)}. {s2}",
                        mandatory_in_claims=False,
                        source_action="|".join(a1),
                        target_action="|".join(a2),
                    )
                )

    for idx, rel in enumerate(out, start=1):
        rel.ur_id = f"UR-{idx:02d}"
    return out


def _cue_set_for_relation(rel: StructuredTechnicalRelation) -> tuple[str, ...]:
    if rel.relation_type == "SPATIAL_GEOMETRIC":
        for subtype, _, tr_cues, en_cues in _SPATIAL_SUBTYPE_DEFS:
            if subtype == rel.relation_subtype:
                return tr_cues + en_cues
    if rel.relation_type == "SIGNAL_DATA_FLOW":
        for subtype, tr_cues, en_cues in _SIGNAL_SUBTYPE_DEFS:
            if subtype == rel.relation_subtype:
                return (
                    tr_cues
                    + _TR_PASSIVE_FINITE_CUES_BY_SUBTYPE.get(subtype, ())
                    + _TR_REL_PARTICIPLE_CUES_BY_SUBTYPE.get(subtype, ())
                    + _TR_SUBJ_PARTICIPLE_CUES_BY_SUBTYPE.get(subtype, ())
                    + en_cues
                )
    if rel.relation_type == "CONDITIONAL_TRIGGER":
        return _CONDITIONAL_CUES
    if rel.relation_type == "COMPONENT_ROLE":
        return _ROLE_VERB_CUES
    return (rel.relation_cue_raw,) if rel.relation_cue_raw else ()


def _local_negated_around_cue(seg_fold: str, cue_start: int, cue_end: int) -> bool:
    """
    Directionally check negation strictly governing the relation cue itself:
    - EN pre-cue negation ONLY in `left_win` (bounded by `,`, `;`, `and`, `wherein`, `that`, `which`, `while`).
      NEVER flags trailing English `"without <noun phrase>"` (e.g. `"side-by-side without fingertip adhesive tape"`
      or `"opposing each other without external torque wrenches"`).
    - TR post-cue predicate negation ONLY in `right_win` (immediate `değil`/`olmadan` or negated participle).
      NEVER flags preceding Turkish `"<NP> olmadan"` (e.g. `"harici tork anahtarı olmadan karşılıklı"`).
    """
    left_win = seg_fold[max(0, cue_start - 30) : cue_start]
    for delim in (",", ";", " wherein ", " that ", " which ", " while ", " whereas ", " and "):
        if delim in left_win:
            left_win = left_win.rsplit(delim, 1)[-1]
    left_strip = left_win.strip()

    for ng in _EN_PRE_NEG_CUES:
        ng_f = _fold_tr_ascii(ng).strip()
        if " " in ng_f or "-" in ng_f:
            if ng_f in left_win:
                return True
        elif re.search(rf"(?<!\w){re.escape(ng_f)}(?!\w)", left_win):
            return True

    # EN `without` governs the relation ONLY directly before the cue or before a gerund/passive relation verb
    if left_strip.endswith("without") or re.search(r"\bwithout\s+being\s*$", left_win):
        return True
    if _EN_WITHOUT_VERB_RE.search(f"{left_win} {seg_fold[cue_start : min(len(seg_fold), cue_end + 18)]}"):
        return True

    right_win = seg_fold[cue_end : min(len(seg_fold), cue_end + 28)]
    for delim in (",", ";", " ve ", " veya ", " ancak ", " fakat "):
        if delim in right_win:
            right_win = right_win.split(delim, 1)[0]
    right_l = right_win.lstrip()
    for tr_imm in _TR_POST_NEG_IMMEDIATE:
        if re.match(rf"(?:[a-z0-9-]+\s+){{0,1}}{re.escape(tr_imm)}(?!\w)", right_l):
            # Guard against EN-style "<cue> without <noun>" accidentally containing TR? Only TR cues here.
            return True
    for tr_part in _TR_POST_NEG_PARTICIPLES:
        if re.search(rf"(?<!\w){re.escape(tr_part)}(?!\w)", right_win):
            return True
    return False


def _local_opposite_spatial(seg_fold: str, subtype: str) -> Optional[str]:
    opps = _SPATIAL_OPPOSITES.get(subtype, ())
    for op in opps:
        if _cue_in_text(op, seg_fold):
            return op
    return None


def _extract_condition_signature(seg_fold: str) -> str:
    """Extract canonical numeric condition signature (e.g. 'LT:45:kpa') when a condition cue co-occurs."""
    if not any(_cue_in_text(cc, seg_fold) for cc in _CONDITIONAL_CUES):
        return ""
    sigs: list[str] = []
    for m in _COND_BOUND_SIG_RE.finditer(seg_fold):
        if m.group(1):
            raw_op = m.group(1).lower()
            op = "LT" if raw_op in {"below", "under", "less than"} else ("GT" if raw_op in {"above", "over", "greater than", "exceeding", "exceeds"} else "WITHIN")
            num = m.group(2).replace(",", ".")
            unit = m.group(3).lower()
        else:
            num = m.group(4).replace(",", ".")
            unit = m.group(5).lower()
            raw_op = m.group(6).lower()
            op = "LT" if raw_op in {"altinda", "altina"} else ("GT" if raw_op in {"uzerinde", "uzerine"} else "WITHIN")
        sig = f"{op}:{num}:{unit}"
        if sig not in sigs:
            sigs.append(sig)
    return "|".join(sorted(sigs))


def _iter_subclauses_with_offsets(raw_txt: str) -> list[tuple[str, int, int, str]]:
    """
    Split `raw_txt` into predicate sub-clauses preserving exact `[start, end)` offsets
    and carrying enclosing conditional numeric signature onto the main clause.
    """
    out: list[tuple[str, int, int, str]] = []
    src = unicodedata.normalize("NFC", str(raw_txt or ""))
    for clause_raw, c_st, _ in _split_clauses(src):
        pos = 0
        parts: list[tuple[str, int, int, bool]] = []
        cur_cond_delim = False
        for pm in _PREDICATE_SUBCLAUSE_SPLIT_RE.finditer(clause_raw):
            seg = clause_raw[pos : pm.start()]
            lead = len(seg) - len(seg.lstrip(" ,"))
            trail = len(seg) - len(seg.rstrip(" ,"))
            if len(seg) - lead - trail >= 4:
                parts.append((seg[lead : len(seg) - trail], c_st + pos + lead, c_st + pos + len(seg) - trail, cur_cond_delim))
            delim_low = pm.group(0).lower()
            cur_cond_delim = any(cw in delim_low for cw in ("when", "whenever", "if", "upon"))
            pos = pm.end()
        tail = clause_raw[pos:]
        lead = len(tail) - len(tail.lstrip(" ,"))
        trail = len(tail) - len(tail.rstrip(" ,"))
        if len(tail) - lead - trail >= 4:
            parts.append((tail[lead : len(tail) - trail], c_st + pos + lead, c_st + pos + len(tail) - trail, cur_cond_delim))

        for seg_s, seg_st, seg_en, had_cond in parts:
            seg_fold = _fold_tr_ascii(seg_s)
            m_lc = _COND_LEAD_COMMA_RE.match(seg_fold) or _COND_TR_COMMA_RE.match(seg_fold)
            if m_lc is None and had_cond and "," in seg_fold:
                c_pos = seg_fold.find(",")
                if 3 < c_pos < len(seg_s) - 4:
                    cond_part = seg_fold[: c_pos + 1]
                    c_sig = _extract_condition_signature("when " + cond_part)
                    rest = seg_s[c_pos + 1 :]
                    r_lead = len(rest) - len(rest.lstrip(" ,"))
                    r_trail = len(rest) - len(rest.rstrip(" ,"))
                    if len(rest) - r_lead - r_trail >= 4:
                        out.append((cond_part.strip(" ,"), seg_st, seg_st + c_pos, c_sig))
                        out.append((rest[r_lead : len(rest) - r_trail], seg_st + c_pos + 1 + r_lead, seg_en - r_trail, c_sig))
                        continue
            if m_lc and m_lc.end() < len(seg_s) - 4:
                cond_part = seg_fold[: m_lc.end()]
                c_sig = _extract_condition_signature(cond_part)
                rest = seg_s[m_lc.end() :]
                r_lead = len(rest) - len(rest.lstrip(" ,"))
                r_trail = len(rest) - len(rest.rstrip(" ,"))
                if len(rest) - r_lead - r_trail >= 4:
                    out.append((cond_part.strip(" ,"), seg_st, seg_st + m_lc.end(), c_sig))
                    out.append((rest[r_lead : len(rest) - r_trail], seg_st + m_lc.end() + r_lead, seg_en - r_trail, c_sig))
                    continue
            out.append((seg_s, seg_st, seg_en, _extract_condition_signature(("when " if had_cond else "") + seg_fold)))
        # Propagate a trailing conditional clause's numeric signature back to its immediately preceding sibling clause
        # inside the same sentence (e.g. "A and B regulate C when soil moisture rises above 45 kPa").
        sent_start_idx = 0
        for j in range(len(out)):
            if out[j][1] == c_st:
                sent_start_idx = j
                break
        for j in range(sent_start_idx + 1, len(out)):
            s_cur, st_cur, en_cur, cs_cur = out[j]
            if not cs_cur:
                continue
            prev_s, prev_st, prev_en, prev_cs = out[j - 1]
            if not prev_cs and st_cur > prev_en:
                gap_low = src[prev_en:st_cur].lower()
                if any(cw in gap_low for cw in ("when", "whenever", "if", "upon")):
                    out[j - 1] = (prev_s, prev_st, prev_en, cs_cur)
    return out


def _analyze_directed_signal_subclause(
    sub_fold: str,
    cue_str: str,
    cue_start: int,
    cue_end: int,
    spans: list[tuple[str, str, int, int, int]],
    rel: StructuredTechnicalRelation,
    enclosing_cond_sig: str,
    allowed_sources_by_tgt: dict[tuple[str, str], set[str]],
    allowed_targets_by_src: dict[tuple[str, str], set[str]],
    disclosed_by_pair: dict[tuple[str, str, str], set[str]],
) -> tuple[str, Optional[str], Optional[str], str]:
    """
    Jointly verify EVERY explicit actor and EVERY explicit recipient with action, direction,
    voice, and condition on ONE sub-clause. A supported actor/recipient NEVER masks an
    unsupported second actor/recipient, and a dangling Turkish SOV verb with a missing
    second participant returns `UNRESOLVED_PARTICIPANT` rather than silently skipping.

    Returns `(kind, sub_actor_uf, sub_recipient_uf, reason)` where `kind` is one of:
      VALID | REVERSED | ACTOR_SUBSTITUTION | RECIPIENT_SUBSTITUTION |
      UNRESOLVED_PARTICIPANT | AMBIGUOUS_RECIPIENT | CONDITION_MISMATCH | SKIP
    """
    if not spans:
        return "SKIP", None, None, ""
    loc_win = sub_fold[max(0, cue_start - 26) : min(len(sub_fold), cue_end + 26)]
    cue_fold = _fold_tr_ascii(cue_str)

    # 1. Turkish passive adverbial participle without LOCAL 'tarafından' agent (e.g. "barometrik sensöre beslenerek")
    local_agent_win = sub_fold[max(0, cue_start - 40) : cue_start]
    if cue_fold in _TR_PASSIVE_ADVERBIAL_CUES and "tarafindan" not in local_agent_win:
        return (
            "AMBIGUOUS_RECIPIENT",
            None,
            None,
            f"Agentless passive Turkish participle '{cue_str}' leaves signal direction/recipient ambiguous; escalated to human review.",
        )

    is_tr_passive_finite = cue_fold in _TR_PASSIVE_FINITE_CUES
    is_passive = bool(
        _PASSIVE_EN_RE.search(loc_win)
        or _PASSIVE_TR_RE.search(loc_win)
        or cue_fold.endswith((" by", " from"))
        or is_tr_passive_finite
    )
    # Catch passive participle + by/from right before actor when target precedes
    if not is_passive and re.search(r"\b(?:by|from)\b", sub_fold[cue_end : min(len(sub_fold), cue_end + 14)]) and cue_fold.endswith(("ed", "en")):
        is_passive = True

    before_c = [h for h in spans if h[2] < cue_start]
    after_c = [h for h in spans if h[2] >= cue_end]
    # Also recognize passive provider clauses like "the routing of data based on the state provided by X"
    if (not is_passive) and before_c and after_c:
        between_t_s = sub_fold[before_c[-1][3] : after_c[0][2]]
        if re.search(r"\b(?:provided|supplied|generated|output|measured|detected|sent|fed|transmitted)\s+(?:by|from)\b", between_t_s):
            is_passive = True

    # Filter prepositional placement modifiers before active EN verb (e.g. "on a mixing manifold")
    def _filter_mods(hs: list[tuple[str, str, int, int, int]]) -> list[tuple[str, str, int, int, int]]:
        nm = [h for h in hs if not _EN_PREP_MODIFIER_RE.search(sub_fold[max(0, h[2] - 55) : h[2]])]
        return nm if nm else hs

    actors: list[str] = []
    recipients: list[str] = []
    _tr_sov_cues = frozenset({
        "besler", "iletir", "gonderir", "aktarir", "yonlendirir",
        "duzenler", "tetikler", "surer", "kontrol eder", "yonetir", "sinirlar",
    })
    is_tr_sov = bool(before_c) and (not is_passive) and (cue_fold in _tr_sov_cues)

    def _filter_tr_cond_adjunct_spans(cands: list[tuple[str, str, int, int, int]]) -> list[tuple[str, str, int, int, int]]:
        kept: list[tuple[str, str, int, int, int]] = []
        for h_c in cands:
            tail = sub_fold[h_c[3] : min(len(sub_fold), h_c[3] + 56)]
            m_cond = _TR_COND_SUBJ_TAIL_RE.search(tail)
            m_adj = _TR_SUBORD_ADJUNCT_RE.search(tail)
            if m_cond and "," not in tail[: m_cond.start()]:
                continue
            if m_adj and "," not in tail[: m_adj.start()]:
                continue
            kept.append(h_c)
        return kept

    def _is_full_component_surface(h_c: tuple[str, str, int, int, int]) -> bool:
        tail = sub_fold[h_c[3] : min(len(sub_fold), h_c[3] + 56)]
        m_adj = _TR_SUBORD_ADJUNCT_RE.search(tail)
        if m_adj and "," not in tail[: m_adj.start()]:
            return False
        orig_toks = [t for t in re.findall(r"[a-z0-9]+", _fold_tr_ascii(h_c[1])) if len(t) >= 2]
        surf_toks = [t for t in re.findall(r"[a-z0-9]+", sub_fold[h_c[2] : h_c[3]]) if len(t) >= 2]
        if len(orig_toks) >= 2:
            return len(surf_toks) >= len(orig_toks)
        return len(surf_toks) >= 1

    def _unresolved_passive_result(actors_list: list[str]) -> tuple[str, Optional[str], Optional[str], str]:
        if any(a in rel.source_uf_ids or a in rel.target_uf_ids for a in actors_list):
            return (
                "UNRESOLVED_PARTICIPANT",
                None,
                None,
                (
                    f"Unresolved passive {rel.relation_subtype} clause: explicit agent {actors_list} "
                    f"with '{cue_str}' has no resolvable explicit component recipient; blocked from clean export."
                ),
            )
        return "SKIP", None, None, ""

    if is_passive:
        if "tarafindan" in sub_fold:
            tf_idx = sub_fold.find("tarafindan")
            tf_raw_actors = [h for h in spans if h[3] <= tf_idx]
            tf_non_loc = _filter_tr_loc_inst(tf_raw_actors, sub_fold, drop_ile=True)
            eff_tf_actors = tf_non_loc if tf_non_loc else tf_raw_actors
            agent_spans: list[tuple[str, str, int, int, int]] = []
            if eff_tf_actors:
                agent_spans = _collect_coordinated_group(eff_tf_actors, len(eff_tf_actors) - 1, -1, sub_fold, allow_bare_comma=True)
                actors = [h[0] for h in agent_spans]
            agent_set = {(h[2], h[3]) for h in agent_spans}
            rem_raw = [h for h in spans if (h[2], h[3]) not in agent_set and h[2] < cue_start]
            if not rem_raw:
                rem_raw = [h for h in spans if (h[2], h[3]) not in agent_set]
            rem_non_loc = _filter_tr_loc_inst(rem_raw, sub_fold, drop_ile=True)
            eff_rem = rem_non_loc if rem_non_loc else rem_raw
            eff_rem_filtered = _filter_tr_cond_adjunct_spans(eff_rem)
            if eff_rem and not eff_rem_filtered:
                eff_rem_filtered = [h for h in eff_rem if _is_full_component_surface(h)]
            if not eff_rem_filtered:
                return _unresolved_passive_result(actors)
            rec_spans = _collect_coordinated_group(eff_rem_filtered, len(eff_rem_filtered) - 1, -1, sub_fold, allow_bare_comma=False)
            recipients = [h[0] for h in rec_spans]
        elif is_tr_passive_finite:
            # Turkish finite passive with instrumental agent right before verb (e.g. "... barometrik sensör ile beslenir")
            agent_idx: Optional[int] = None
            for idx_b in range(len(before_c) - 1, -1, -1):
                h_cand = before_c[idx_b]
                tail_b = sub_fold[h_cand[3] : cue_start]
                if "," in tail_b or _INTERVENING_VERB_RE.search(tail_b):
                    break
                if _TR_ILE_AGENT_TAIL_RE.match(tail_b):
                    agent_idx = idx_b
                    break
            if agent_idx is None:
                # Truly agentless TR finite passive (e.g. "sulama vanası tetiklenir")
                return "SKIP", None, None, ""
            h_ag = before_c[agent_idx]
            prefix_spans = before_c[: agent_idx + 1]
            # Keep h_ag itself even if followed by `ile`, while dropping locative substrates!
            prefix_non_loc = [
                h_p for h_p in _filter_tr_loc_inst(prefix_spans[:-1], sub_fold, drop_ile=False)
                if not _TR_ILE_AGENT_TAIL_RE.match(sub_fold[h_p[3] : h_ag[2]])
            ] + [h_ag]
            agent_spans_ile = _collect_coordinated_group(prefix_non_loc, len(prefix_non_loc) - 1, -1, sub_fold, allow_bare_comma=True)
            actors = [h[0] for h in agent_spans_ile]
            first_ag_start = agent_spans_ile[0][2]
            rem_before = _filter_tr_loc_inst(
                [h_p for h_p in before_c if h_p[2] < first_ag_start],
                sub_fold,
                drop_ile=True,
            )
            if not rem_before:
                return _unresolved_passive_result(actors)
            rem_before_filtered = _filter_tr_cond_adjunct_spans(rem_before)
            if not rem_before_filtered:
                rem_before_filtered = [h for h in rem_before if _is_full_component_surface(h)]
            if not rem_before_filtered:
                return _unresolved_passive_result(actors)
            rec_spans_ile = _collect_coordinated_group(rem_before_filtered, len(rem_before_filtered) - 1, -1, sub_fold, allow_bare_comma=False)
            recipients = [h[0] for h in rec_spans_ile]
        elif before_c and after_c:
            eff_b = _filter_mods(before_c)
            rec_spans_en = _collect_coordinated_group(eff_b, len(eff_b) - 1, -1, sub_fold, allow_bare_comma=True)
            act_spans_en = _collect_coordinated_group(after_c, 0, +1, sub_fold, allow_bare_comma=True)
            recipients = [h[0] for h in rec_spans_en]
            actors = [h[0] for h in act_spans_en]
        elif (not before_c) and after_c:
            gap_after_cue = sub_fold[cue_end : min(len(sub_fold), cue_end + 16)]
            if re.search(r"\b(?:by|from)\b", gap_after_cue) or cue_fold.endswith((" by", " from")):
                if "," not in sub_fold[after_c[-1][3] :]:
                    act_spans_en = _collect_coordinated_group(after_c, 0, +1, sub_fold, allow_bare_comma=True)
                    return _unresolved_passive_result([h[0] for h in act_spans_en])
            return "SKIP", None, None, ""
        else:
            return "SKIP", None, None, ""
    elif (not is_passive) and (cue_fold in _TR_REL_PARTICIPLE_CUES) and before_c:
        # Turkish object relative participle (e.g. "... beslediği akış kontrol merkezi" / "... beslediği barometrik sensör")
        # Separate adjunct non-component heads (e.g. "... beslediği bilgiye göre sulama vanası ...")!
        non_loc_b = _filter_tr_loc_inst(before_c, sub_fold, drop_ile=True)
        if not non_loc_b:
            return "SKIP", None, None, ""
        tail_after = sub_fold[cue_end : after_c[0][2]] if after_c else sub_fold[cue_end:]
        if (not after_c) or _TR_PARTICIPLE_NON_COMP_HEAD_RE.search(tail_after):
            if any(h[0] in rel.source_uf_ids or h[0] in rel.target_uf_ids for h in non_loc_b):
                return (
                    "AMBIGUOUS_RECIPIENT",
                    None,
                    None,
                    (
                        f"Turkish object participle '{cue_str}' modifies a non-component/adjunct head phrase "
                        f"without an explicit component recipient; escalated to human review and excluded from "
                        f"mechanical coverage."
                    ),
                )
            return "SKIP", None, None, ""
        if "," in tail_after or _INTERVENING_VERB_RE.search(tail_after) or len(tail_after.strip()) > 25:
            return "SKIP", None, None, ""
        act_spans_rp = _collect_coordinated_group(non_loc_b, len(non_loc_b) - 1, -1, sub_fold, allow_bare_comma=True)
        rec_spans_rp = _collect_coordinated_group(after_c, 0, +1, sub_fold, allow_bare_comma=False)
        actors = [h[0] for h in act_spans_rp]
        recipients = [h[0] for h in rec_spans_rp]
    elif (not is_passive) and (cue_fold in _TR_SUBJ_PARTICIPLE_CUES) and before_c and after_c:
        # Turkish subject relative participle: "<target> <participle(-en/-an)> <actor>"
        p_before = _filter_tr_loc_inst(before_c, sub_fold, drop_ile=True)
        if not p_before:
            return "SKIP", None, None, ""
        gap_b = sub_fold[p_before[-1][3] : cue_start]
        gap_a = sub_fold[cue_end : after_c[0][2]]
        if (
            "," in gap_b
            or _INTERVENING_VERB_RE.search(gap_b)
            or len(gap_b.strip()) > 18
            or len(gap_b.strip().split()) > 2
        ):
            return "SKIP", None, None, ""
        if (
            "," in gap_a
            or _INTERVENING_VERB_RE.search(gap_a)
            or len(gap_a.strip()) > 20
            or _TR_PARTICIPLE_NON_COMP_HEAD_RE.search(gap_a)
        ):
            return "SKIP", None, None, ""
        rec_spans_sp = _collect_coordinated_group(p_before, len(p_before) - 1, -1, sub_fold, allow_bare_comma=False)
        act_spans_sp = _collect_coordinated_group(after_c, 0, +1, sub_fold, allow_bare_comma=False)
        recipients = [h[0] for h in rec_spans_sp]
        actors = [h[0] for h in act_spans_sp]
    elif is_tr_sov:
        non_loc_inst = _filter_tr_loc_inst(before_c, sub_fold, drop_ile=True)
        if len(non_loc_inst) >= 2:
            rec_h = non_loc_inst[-1]
            between_rec_cue = sub_fold[rec_h[3] : cue_start]
            if "," in between_rec_cue or _INTERVENING_VERB_RE.search(between_rec_cue):
                return "SKIP", None, None, ""
            rec_spans_tr = _collect_coordinated_group(non_loc_inst, len(non_loc_inst) - 1, -1, sub_fold, allow_bare_comma=False)
            if len(rec_spans_tr) >= len(non_loc_inst):
                rec_spans_tr = [non_loc_inst[-1]]
            rec_first = rec_spans_tr[0]
            rem_actors = [h_p for h_p in non_loc_inst if h_p[2] < rec_first[2]]
            pre_rec = []
            dropped_by_adjunct = False
            dropped_by_cond_subj = False
            for _idx_a, h_p in enumerate(rem_actors):
                _next_s = rem_actors[_idx_a + 1][2] if _idx_a + 1 < len(rem_actors) else rec_first[2]
                _seg_a = sub_fold[h_p[3] : min(_next_s, h_p[3] + 28)]
                _m_pm = _TR_PART_MOD_RE.search(_seg_a)
                _seg_adj = sub_fold[h_p[3] : min(_next_s, h_p[3] + 48)]
                _m_adj = _TR_SUBORD_ADJUNCT_RE.search(_seg_adj)
                if _m_adj and "," not in _seg_adj[: _m_adj.start()]:
                    dropped_by_adjunct = True
                    continue
                _m_cond_subj = _TR_COND_SUBJ_TAIL_RE.search(_seg_adj)
                if _m_cond_subj and "," not in _seg_adj[: _m_cond_subj.start()]:
                    dropped_by_cond_subj = True
                    continue
                if _m_pm and "," not in _seg_a[: _m_pm.start()]:
                    continue
                pre_rec.append(h_p)
            if not pre_rec:
                if dropped_by_adjunct:
                    if rec_first[0] in rel.source_uf_ids or rec_first[0] in rel.target_uf_ids:
                        return (
                            "UNRESOLVED_PARTICIPANT",
                            None,
                            None,
                            (
                                f"Unresolved Turkish SOV signal/control clause: '{rec_first[1]}' precedes "
                                f"'{cue_str}' ({rel.relation_subtype}) with only subordinate adjunct participant(s); "
                                f"escalated to human review and blocked from clean export."
                            ),
                        )
                    return "SKIP", None, None, ""
                if dropped_by_cond_subj:
                    return "SKIP", None, None, ""
                pre_rec = rem_actors
            if not pre_rec:
                return "SKIP", None, None, ""
            act_spans_tr = _collect_coordinated_group(pre_rec, len(pre_rec) - 1, -1, sub_fold, allow_bare_comma=True)
            recipients = [h[0] for h in rec_spans_tr]
            actors = [h[0] for h in act_spans_tr]
        elif len(non_loc_inst) == 1:
            sole_h = non_loc_inst[0]
            between_s = sub_fold[sole_h[3] : cue_start]
            if (
                "," not in between_s
                and not _INTERVENING_VERB_RE.search(between_s)
                and len(between_s.strip()) <= 28
                and (sole_h[0] in rel.source_uf_ids or sole_h[0] in rel.target_uf_ids)
            ):
                return (
                    "UNRESOLVED_PARTICIPANT",
                    None,
                    None,
                    (
                        f"Unresolved Turkish SOV signal/control clause: '{sole_h[1]}' directly precedes "
                        f"'{cue_str}' ({rel.relation_subtype}) with missing or ambiguous second participant; "
                        f"escalated to human review and blocked from clean export."
                    ),
                )
            return "SKIP", None, None, ""
        else:
            if before_c:
                last_h = before_c[-1]
                between_l = sub_fold[last_h[3] : cue_start]
                if (
                    "," not in between_l
                    and not _INTERVENING_VERB_RE.search(between_l)
                    and len(between_l.strip()) <= 20
                    and (last_h[0] in rel.source_uf_ids or last_h[0] in rel.target_uf_ids)
                ):
                    return (
                        "UNRESOLVED_PARTICIPANT",
                        None,
                        None,
                        (
                            f"Unresolved Turkish SOV signal/control clause: '{last_h[1]}' directly precedes "
                            f"'{cue_str}' ({rel.relation_subtype}) with missing or ambiguous second participant; "
                            f"escalated to human review and blocked from clean export."
                        ),
                    )
            return "SKIP", None, None, ""
    elif before_c and after_c:
        eff_b = _filter_mods(before_c)
        act_spans_en_svo = _collect_coordinated_group(eff_b, len(eff_b) - 1, -1, sub_fold, allow_bare_comma=True)
        rec_spans_en_svo = _collect_coordinated_group(after_c, 0, +1, sub_fold, allow_bare_comma=True)
        actors = [h[0] for h in act_spans_en_svo]
        recipients = [h[0] for h in rec_spans_en_svo]
    else:
        return "SKIP", None, None, ""

    actors = list(dict.fromkeys(actors))
    recipients = list(dict.fromkeys(recipients))
    pairs = [(a, r) for a in actors for r in recipients if a != r]
    if not pairs:
        return "SKIP", None, None, ""

    rel_srcs = set(rel.source_uf_ids)
    rel_tgts = set(rel.target_uf_ids)
    touches_tgt = [r for r in recipients if r in rel_tgts]
    touches_src = [a for a in actors if a in rel_srcs]
    is_rev_pair = any(
        a in rel_tgts and r in rel_srcs and (rel.relation_subtype, a, r) not in disclosed_by_pair
        for a, r in pairs
    )
    if not (touches_tgt or touches_src or is_rev_pair):
        return "SKIP", None, None, ""

    # 2. Direct reversal of THIS relation (target acts on source)
    if is_rev_pair:
        return (
            "REVERSED",
            None,
            None,
            f"Directed relation '{rel.relation_subtype}' is REVERSED: {actors} acts on {recipients} instead of {rel.source_uf_ids} -> {rel.target_uf_ids}.",
        )

    # 3. EVERY explicit actor verified for EVERY relevant target (supported actor NEVER masks unsupported second actor!)
    for r in touches_tgt:
        allowed_srcs = allowed_sources_by_tgt.get((rel.relation_subtype, r), set())
        bad_actors = [a for a in actors if a != r and a not in allowed_srcs]
        if bad_actors:
            return (
                "ACTOR_SUBSTITUTION",
                bad_actors[0],
                None,
                f"Unsupported actor(s) {bad_actors} perform '{cue_str}' ({rel.relation_subtype}) on {r} (all actors: {actors}); disclosed actor(s): {sorted(allowed_srcs)}.",
            )
        if enclosing_cond_sig:
            enc_toks = {t for t in enclosing_cond_sig.split("|") if t}
            for a in actors:
                if a == r:
                    continue
                pair_conds = disclosed_by_pair.get((rel.relation_subtype, a, r), set())
                if pair_conds and ("" not in pair_conds):
                    allowed_toks = {t for pc in pair_conds for t in pc.split("|") if t}
                    if not enc_toks.issubset(allowed_toks):
                        return (
                            "CONDITION_MISMATCH",
                            a,
                            None,
                            f"Relation {a} -> {r} ({rel.relation_subtype}) used under undisclosed condition '{enclosing_cond_sig}'.",
                        )

    # 4. EVERY explicit recipient verified for EVERY relevant actor (supported recipient NEVER masks unsupported second recipient!)
    for a in touches_src:
        allowed_tgts = allowed_targets_by_src.get((rel.relation_subtype, a), set())
        bad_recips = [r for r in recipients if r != a and r not in allowed_tgts]
        if bad_recips:
            return (
                "RECIPIENT_SUBSTITUTION",
                None,
                bad_recips[0],
                f"Unsupported recipient(s) {bad_recips} receive '{cue_str}' ({rel.relation_subtype}) from {a} (all recipients: {recipients}); disclosed recipient(s): {sorted(allowed_tgts)}.",
            )
        if enclosing_cond_sig:
            enc_toks = {t for t in enclosing_cond_sig.split("|") if t}
            for r in recipients:
                if r == a:
                    continue
                pair_conds = disclosed_by_pair.get((rel.relation_subtype, a, r), set())
                if pair_conds and ("" not in pair_conds):
                    allowed_toks = {t for pc in pair_conds for t in pc.split("|") if t}
                    if not enc_toks.issubset(allowed_toks):
                        return (
                            "CONDITION_MISMATCH",
                            a,
                            None,
                            f"Relation {a} -> {r} ({rel.relation_subtype}) used under undisclosed condition '{enclosing_cond_sig}'.",
                        )

    # 5. Match with THIS relation strictly when both sides overlap and all actors/recipients passed
    if touches_tgt and touches_src:
        return "VALID", None, None, ""
    return "SKIP", None, None, ""


def _check_directed_signal_order_multi(
    seg_fold: str,
    cue_start: int,
    cue_end: int,
    span_map: dict[str, tuple[int, int]],
    src_ufs: list[str],
    tgt_ufs: list[str],
) -> tuple[Optional[bool], Optional[str]]:
    """
    Verify directed `SIGNAL_DATA_FLOW` locally around `(cue_start, cue_end)`.
    Returns `(direction_ok, substituted_actor_uf_id)`:
    - `True, None`: forward direction matches a disclosed source -> target pair.
    - `False, None`: explicitly reversed (disclosed target acts on disclosed source).
    - `None, <uf_id>`: a different unrelated component acts on disclosed target (actor substitution).
    - `None, None`: ambiguous / insufficient bound actors.
    """
    if not src_ufs or not tgt_ufs:
        return None, None
    present_tgts = [t for t in tgt_ufs if t in span_map]
    if not present_tgts:
        return None, None
    t_uf = present_tgts[0]
    t_pos = span_map[t_uf][0]
    loc_win = seg_fold[max(0, cue_start - 22) : min(len(seg_fold), cue_end + 22)]
    is_passive = bool(_PASSIVE_EN_RE.search(loc_win) or _PASSIVE_TR_RE.search(loc_win))

    present_srcs = [s for s in src_ufs if s in span_map]
    if present_srcs:
        for s_uf in present_srcs:
            s_pos = span_map[s_uf][0]
            if (not is_passive) and t_pos < s_pos:
                pre_s = seg_fold[max(t_pos, s_pos - 40) : s_pos]
                if re.search(r"\b(?:provided|supplied|generated|output|measured|detected|sent|fed|transmitted)\s+(?:by|from)\b", pre_s):
                    is_passive = True
            if s_pos < cue_start < t_pos:
                return (not is_passive), None
            if t_pos < cue_start < s_pos:
                return is_passive, None
            if cue_start >= max(s_pos, t_pos) and not is_passive:
                return (s_pos < t_pos), None
            if cue_start >= max(s_pos, t_pos) and is_passive:
                return (t_pos < s_pos), None

    # Check if an unrelated UF-xx component explicitly acts as the agent on `t_uf` (e.g. mixing manifold regulating shutoff valve)
    other_actors = [fid for fid in span_map if fid != t_uf and fid not in src_ufs]
    for o_uf in other_actors:
        o_pos = span_map[o_uf][0]
        if (not is_passive and o_pos < cue_start < t_pos) or (is_passive and t_pos < cue_start < o_pos):
            return None, o_uf
    return None, None


def _step_span_in_text(
    text_fold: str,
    uf_ids: list[str],
    action_csv: str,
    comp_map: dict[str, Any],
) -> Optional[int]:
    """Locate earliest clause position containing BOTH actor UF-xx (if real) AND distinctive step action stem."""
    real_ufs = [u for u in uf_ids if u.startswith("UF-") and u in comp_map]
    actions = [a for a in (action_csv or "").split("|") if len(a) >= 4]
    if not real_ufs and not actions:
        return None
    # Search per clause first for precision
    for seg, st, _ in _split_clauses(text_fold):
        actor_ok = True
        actor_pos = 0
        if real_ufs:
            spans = _match_component_spans(seg, [comp_map[u] for u in real_ufs])
            actor_ok = len(spans) >= 1
            if spans:
                actor_pos = spans[0][2]
        if not actor_ok:
            continue
        if not actions:
            return st + actor_pos
        act_hits = [m.start() for a in actions for m in re.finditer(rf"(?<!\w){re.escape(a[:4])}", seg)]
        if act_hits:
            return st + min(act_hits)
    return None


def _evaluate_process_sequence(
    rel: StructuredTechnicalRelation,
    text_raw: str,
    comp_map: dict[str, Any],
    matched_section: str,
    claim_num: Optional[int],
) -> Optional[RelationCheckDetail]:
    """
    Verify PROCESS_SEQUENCE binding actor AND operation.
    Returns explicit REVERSED on inverted order, PRESERVED_SEQUENCE_MECHANICAL on verified forward order,
    or None if no verifiable explicit ordering cue exists in `text_raw`.
    """
    text_fold = _fold_tr_ascii(text_raw)
    if not text_fold.strip():
        return None

    # First check numbered steps ("1. ... 2. ...")
    numbered = list(re.finditer(r"(?:^|\s)(\d+)\s*[\.\)]\s*(.+?)(?=(?:\s\d+\s*[\.\)]\s*)|$)", text_fold, re.DOTALL))
    if len(numbered) >= 2:
        p1_idx, p2_idx = None, None
        for idx, nm in enumerate(numbered):
            body = nm.group(2)
            if p1_idx is None and _step_span_in_text(body, rel.source_uf_ids, rel.source_action, comp_map) is not None:
                p1_idx = idx
            if p2_idx is None and _step_span_in_text(body, rel.target_uf_ids, rel.target_action, comp_map) is not None:
                p2_idx = idx
        if p1_idx is not None and p2_idx is not None and p1_idx != p2_idx:
            if p1_idx < p2_idx:
                return RelationCheckDetail(
                    ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                    source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                    source_action=rel.source_action, target_action=rel.target_action,
                    original_user_text=rel.original_user_text, source_field=rel.source_field,
                    mandatory_in_claims=False, status="PRESERVED_SEQUENCE_MECHANICAL",
                    preserved_mechanical=True, present_in_claims=(claim_num is not None),
                    needs_human_semantic_review=False,
                    matched_clause=text_raw[:200], matched_section=matched_section, matched_claim_number=claim_num,
                    polarity="POSITIVE", direction_verified=True,
                    reason=f"Explicit numbered step order preserved (step {p1_idx + 1} before step {p2_idx + 1}).",
                )
            return RelationCheckDetail(
                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                source_action=rel.source_action, target_action=rel.target_action,
                original_user_text=rel.original_user_text, source_field=rel.source_field,
                mandatory_in_claims=False, status="REVERSED",
                preserved_mechanical=False, present_in_claims=False,
                needs_human_semantic_review=True,
                matched_clause=text_raw[:200], matched_section=matched_section, matched_claim_number=claim_num,
                polarity="REVERSED", direction_verified=False,
                reason=f"Explicit numbered step order REVERSED (target step {p2_idx + 1} precedes source step {p1_idx + 1}).",
                issue_code="TECHNICAL_RELATION_REVERSED",
            )

    p1 = _step_span_in_text(text_fold, rel.source_uf_ids, rel.source_action, comp_map)
    p2 = _step_span_in_text(text_fold, rel.target_uf_ids, rel.target_action, comp_map)
    if p1 is None or p2 is None or p1 == p2:
        return None

    # Require explicit sequential connector!
    has_before_kw = bool(re.search(r"\b(?:before|prior to|once|first|ilk olarak)\b", text_fold))
    has_after_kw = bool(re.search(r"\b(?:then|subsequently|thereafter|followed by|after|ardindan|daha sonra|sonrasinda|akabinde|sonra)\b", text_fold))
    if not (has_before_kw or has_after_kw):
        return None

    # Handle "after X, do Y" / "X'den sonra Y" and "do Y before X"
    m_after_lead = re.search(r"\b(?:after|once)\b", text_fold)
    m_before_mid = re.search(r"\b(?:before|prior to)\b", text_fold)
    if m_after_lead and m_after_lead.start() < min(p1, p2):
        # First event after leading 'after'/'once' happens FIRST
        forward = p1 < p2
    elif m_before_mid and min(p1, p2) < m_before_mid.start() < max(p1, p2):
        # "A before B" means A happens FIRST
        forward = p1 < p2
    else:
        forward = p1 < p2

    if forward:
        return RelationCheckDetail(
            ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
            source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
            source_action=rel.source_action, target_action=rel.target_action,
            original_user_text=rel.original_user_text, source_field=rel.source_field,
            mandatory_in_claims=False, status="PRESERVED_SEQUENCE_MECHANICAL",
            preserved_mechanical=True, present_in_claims=(claim_num is not None),
            needs_human_semantic_review=False,
            matched_clause=text_raw[:200], matched_section=matched_section, matched_claim_number=claim_num,
            polarity="POSITIVE", direction_verified=True,
            reason="Explicit sequential order preserved with matching actor and action.",
        )
    return RelationCheckDetail(
        ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
        source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
        source_action=rel.source_action, target_action=rel.target_action,
        original_user_text=rel.original_user_text, source_field=rel.source_field,
        mandatory_in_claims=False, status="REVERSED",
        preserved_mechanical=False, present_in_claims=False,
        needs_human_semantic_review=True,
        matched_clause=text_raw[:200], matched_section=matched_section, matched_claim_number=claim_num,
        polarity="REVERSED", direction_verified=False,
        reason="Explicit sequential order REVERSED: target operation precedes source operation.",
        issue_code="TECHNICAL_RELATION_REVERSED",
    )


def verify_structured_relations(
    relations: list[StructuredTechnicalRelation],
    draft_dict: dict[str, Any],
    *,
    component_features: Optional[list[Any]] = None,
) -> RelationVerificationSummary:
    """
    Strictly verify every disclosed `UR-xx` technical relationship against Section 4 (claims)
    and Section 3 (description/roles) with zero unbound fallbacks, local polarity checks,
    directional signal validation, and actor+action process sequence checks.
    """
    if not relations:
        return RelationVerificationSummary(
            total=0, preserved_mechanical=0, preserved_in_claims=0,
            needs_human_semantic_review=0, missing_mandatory_in_claims=0,
            relation_coverage_rate=None, claim_relation_coverage_rate=None, details=[],
        )

    s3 = draft_dict.get("section_3_detailed_description") or {}
    s4 = draft_dict.get("section_4_draft_claims") or {}
    comp_feats = list(component_features or [])
    comp_map = {str(getattr(cf, "feature_id", "")): cf for cf in comp_feats if getattr(cf, "feature_id", "")}

    # Build indexed claim records preserving claim_number & depends_on_claim
    claim_entries: list[dict[str, Any]] = []
    claim_by_num: dict[int, dict[str, Any]] = {}
    for key, is_ind in (("independent_claims", True), ("dependent_claims", False)):
        for c in (s4.get(key) or []):
            if not isinstance(c, dict):
                continue
            cn = c.get("claim_number")
            txt = str(c.get("claim_text") or "")
            dep = c.get("depends_on_claim") if not is_ind else None
            fp = f"section_4.{'independent_claims' if is_ind else 'dependent_claims'}[claim={cn}]"
            entry = {"claim_number": cn, "depends_on_claim": dep, "is_ind": is_ind, "text": txt, "field_path": fp}
            claim_entries.append(entry)
            if isinstance(cn, int) and not isinstance(cn, bool):
                claim_by_num[cn] = entry

    desc_entries: list[tuple[str, str]] = [
        ("section_3.overview", str(s3.get("overview") or "")),
        ("section_3.working_mechanism", str(s3.get("working_mechanism") or "")),
    ]
    for idx, comp in enumerate(s3.get("components") or []):
        if isinstance(comp, dict):
            desc_entries.append((f"section_3.components[{idx}]", f"{comp.get('name', '')}: {comp.get('role', '')}"))

    # Build global union tables of disclosed SIGNAL_DATA_FLOW pairs across ALL relations
    # so legitimate multi-relation claims (e.g. separate conditions or chains) never false-positive!
    allowed_sources_by_tgt: dict[tuple[str, str], set[str]] = {}
    allowed_targets_by_src: dict[tuple[str, str], set[str]] = {}
    disclosed_by_pair: dict[tuple[str, str, str], set[str]] = {}
    for _r in relations:
        if _r.relation_type != "SIGNAL_DATA_FLOW" or _r.actor_ambiguous:
            continue
        _csig = getattr(_r, "condition_signature", "") or ""
        for _s in _r.source_uf_ids:
            for _t in _r.target_uf_ids:
                allowed_sources_by_tgt.setdefault((_r.relation_subtype, _t), set()).add(_s)
                allowed_targets_by_src.setdefault((_r.relation_subtype, _s), set()).add(_t)
                disclosed_by_pair.setdefault((_r.relation_subtype, _s, _t), set()).add(_csig)

    details: list[RelationCheckDetail] = []
    preserved_mech = 0
    preserved_claims = 0
    needs_review = 0
    missing_mand = 0

    for rel in relations:
        cues = _cue_set_for_relation(rel)
        req_ufs = list(dict.fromkeys(u for u in (rel.source_uf_ids + rel.target_uf_ids) if u.startswith("UF-")))
        req_comps = [comp_map[u] for u in req_ufs if u in comp_map]

        # Handle PROCESS_SEQUENCE strictly with actor + action + connector/numbering
        if rel.relation_type == "PROCESS_SEQUENCE":
            seq_hit: Optional[RelationCheckDetail] = None
            rev_hit: Optional[RelationCheckDetail] = None
            for fp, dtxt in desc_entries:
                if fp == "section_3.working_mechanism" and dtxt.strip():
                    ev = _evaluate_process_sequence(rel, dtxt, comp_map, fp, None)
                    if ev:
                        if ev.status == "REVERSED":
                            rev_hit = ev
                        elif ev.preserved_mechanical and seq_hit is None:
                            seq_hit = ev
            for ce in claim_entries:
                ev = _evaluate_process_sequence(rel, ce["text"], comp_map, ce["field_path"], ce["claim_number"])
                if ev:
                    if ev.status == "REVERSED":
                        rev_hit = ev
                    elif ev.preserved_mechanical and (seq_hit is None or not seq_hit.present_in_claims):
                        seq_hit = ev
            if rev_hit is not None:
                needs_review += 1
                details.append(rev_hit)
            elif seq_hit is not None:
                preserved_mech += 1
                if seq_hit.present_in_claims:
                    preserved_claims += 1
                details.append(seq_hit)
            else:
                needs_review += 1
                details.append(RelationCheckDetail(
                    ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                    source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                    source_action=rel.source_action, target_action=rel.target_action,
                    original_user_text=rel.original_user_text, source_field=rel.source_field,
                    mandatory_in_claims=False, status="NEEDS_HUMAN_SEMANTIC_REVIEW",
                    preserved_mechanical=False, present_in_claims=False,
                    needs_human_semantic_review=True, polarity="UNKNOWN", direction_verified=None,
                    reason="No verifiable explicit actor+action step ordering found; escalated to human review (not counted mechanically).",
                ))
            continue

        # Helper to scan a list of (field_path, claim_number, depends_on, raw_text)
        def _scan_spatial_or_signal(entries: list[tuple[str, Optional[int], Optional[int], str]]) -> tuple[
            Optional[RelationCheckDetail],
            Optional[RelationCheckDetail],
            Optional[RelationCheckDetail],
            Optional[RelationCheckDetail],
            Optional[RelationCheckDetail],
            Optional[RelationCheckDetail],
            Optional[RelationCheckDetail],
        ]:
            best_pos: Optional[RelationCheckDetail] = None
            best_contra: Optional[RelationCheckDetail] = None
            best_rev: Optional[RelationCheckDetail] = None
            best_actor_sub: Optional[RelationCheckDetail] = None
            best_recip_sub: Optional[RelationCheckDetail] = None
            best_unres: Optional[RelationCheckDetail] = None
            best_ambig: Optional[RelationCheckDetail] = None

            # Never mechanically verify an ambiguous/actorless disclosed directed relation!
            if rel.actor_ambiguous and rel.relation_type == "SIGNAL_DATA_FLOW":
                return None, None, None, None, None, None, RelationCheckDetail(
                    ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                    source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                    source_action=rel.source_action, target_action=rel.target_action,
                    original_user_text=rel.original_user_text, source_field=rel.source_field,
                    mandatory_in_claims=False, status="NEEDS_HUMAN_SEMANTIC_REVIEW",
                    preserved_mechanical=False, present_in_claims=False,
                    needs_human_semantic_review=True, polarity="UNKNOWN", direction_verified=None,
                    reason="Source relation actor is ambiguous or omitted; cannot mechanically verify direction.",
                )

            for fp, cn, dep_cn, raw_txt in entries:
                # For `section_3.components[idx]` entries joined as `"<name>: <role>"`,
                # scan ONLY the role prose for directed SIGNAL_DATA_FLOW so the component header
                # label never impersonates a syntactic subject (e.g. "sulama vanası: Akış kontrol merkezinin emri...").
                eff_raw_txt = raw_txt
                if rel.relation_type == "SIGNAL_DATA_FLOW" and fp.startswith("section_3.components[") and ": " in raw_txt:
                    eff_raw_txt = raw_txt.split(": ", 1)[1]
                for sub_raw, sub_st, sub_en, enc_cond_sig in _iter_subclauses_with_offsets(eff_raw_txt):
                    sub_fold = _fold_tr_ascii(sub_raw)
                    spans = _match_component_spans(sub_fold, comp_feats)
                    span_map = {fid: (s, e) for fid, _, s, e, _ in spans}
                    matched_req = [u for u in req_ufs if u in span_map]
                    inherited_from: Optional[int] = None
                    sub_span_dict = {"start": sub_st, "end": sub_en}

                    # Check unambiguous parent-claim anaphora inheritance when dependent claim omits names
                    if len(matched_req) < len(req_ufs) and dep_cn is not None and dep_cn in claim_by_num:
                        has_anaphora = any(_cue_in_text(ac, sub_fold) for ac in _ANAPHORA_CUES)
                        if has_anaphora:
                            p_fold = _fold_tr_ascii(claim_by_num[dep_cn]["text"])
                            p_spans = _match_component_spans(p_fold, comp_feats)
                            p_fids = {fid for fid, _, _, _, _ in p_spans}
                            if all(u in p_fids for u in req_ufs) and len(p_fids) <= max(len(req_ufs), 2):
                                matched_req = list(req_ufs)
                                span_map = {fid: (s, e) for fid, _, s, e, _ in p_spans}
                                spans = p_spans
                                inherited_from = dep_cn

                    # Actor ownership check: for directed SIGNAL_DATA_FLOW enter whenever source OR target is present!
                    if rel.relation_type == "SIGNAL_DATA_FLOW" and rel.relation_subtype != "SYNCHRONIZED_WITH":
                        if not (any(t in span_map for t in rel.target_uf_ids) or any(s in span_map for s in rel.source_uf_ids)):
                            continue
                    else:
                        if req_ufs:
                            if len(req_ufs) >= 2 and len(matched_req) < 2:
                                continue
                            if len(req_ufs) == 1 and len(matched_req) < 1:
                                continue
                        else:
                            continue

                    # Check spatial opposite BEFORE positive cue (catches "placed apart" even without cue)
                    if rel.relation_type == "SPATIAL_GEOMETRIC":
                        opp_hit = _local_opposite_spatial(sub_fold, rel.relation_subtype)
                        if opp_hit and not any(_cue_in_text(c, sub_fold) for c in cues):
                            best_rev = RelationCheckDetail(
                                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                                source_action=rel.source_action, target_action=rel.target_action,
                                original_user_text=rel.original_user_text, source_field=rel.source_field,
                                mandatory_in_claims=rel.mandatory_in_claims, status="REVERSED",
                                preserved_mechanical=False, present_in_claims=False,
                                needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                                matched_section=fp, matched_claim_number=cn,
                                matched_text_span=sub_span_dict,
                                violation_claim_number=cn, violation_section=fp,
                                violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                                polarity="REVERSED", direction_verified=False, inherited_from_claim=inherited_from,
                                reason=f"Opposite spatial placement '{opp_hit}' contradicted disclosed '{rel.relation_subtype}'.",
                                issue_code="TECHNICAL_RELATION_REVERSED",
                            )
                            continue

                    cue_match = None
                    _span_ranges = [(s_c, e_c) for _, _, s_c, e_c, _ in spans]

                    def _cue_outside_spans(c_s: int, c_e: int) -> bool:
                        return all(c_e <= rs or c_s >= re_c for rs, re_c in _span_ranges)

                    for c in cues:
                        if rel.relation_type == "SIGNAL_DATA_FLOW" and c.endswith("ing"):
                            search_pos = 0
                            while True:
                                idx_m = sub_fold.find(c, search_pos)
                                if idx_m < 0:
                                    break
                                sp = _cue_span_in_text(c, sub_fold[search_pos:])
                                if sp is None:
                                    break
                                sp_abs = (search_pos + sp[0], search_pos + sp[1])
                                pre_ger = sub_fold[max(0, sp_abs[0] - 16) : sp_abs[0]]
                                if (
                                    not _cue_outside_spans(sp_abs[0], sp_abs[1])
                                    or re.search(r"\b(?:the|a|an|this|that|said|its|their|data|signal|packet)\s+$", pre_ger)
                                ):
                                    search_pos = sp_abs[1]
                                    continue
                                cue_match = (c, sp_abs[0], sp_abs[1])
                                break
                            if cue_match is not None:
                                break
                            continue
                        search_pos = 0
                        while True:
                            sp = _cue_span_in_text(c, sub_fold[search_pos:])
                            if sp is None:
                                break
                            sp_abs = (search_pos + sp[0], search_pos + sp[1])
                            if rel.relation_type == "SIGNAL_DATA_FLOW" and not _cue_outside_spans(sp_abs[0], sp_abs[1]):
                                search_pos = sp_abs[1]
                                continue
                            cue_match = (c, sp_abs[0], sp_abs[1])
                            break
                        if cue_match is not None:
                            break
                    if cue_match is None:
                        continue

                    c_str, c_st, c_en = cue_match
                    if rel.relation_type in {"SPATIAL_GEOMETRIC", "SIGNAL_DATA_FLOW"} and _local_negated_around_cue(sub_fold, c_st, c_en):
                        best_contra = RelationCheckDetail(
                            ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                            source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                            source_action=rel.source_action, target_action=rel.target_action,
                            original_user_text=rel.original_user_text, source_field=rel.source_field,
                            mandatory_in_claims=rel.mandatory_in_claims, status="CONTRADICTED",
                            preserved_mechanical=False, present_in_claims=False,
                            needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                            matched_section=fp, matched_claim_number=cn,
                            matched_text_span=sub_span_dict,
                            violation_claim_number=cn, violation_section=fp,
                            violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                            polarity="NEGATED", direction_verified=False, inherited_from_claim=inherited_from,
                            reason=f"Relation '{rel.relation_subtype}' (cue='{c_str}') is NEGATED in {fp}.",
                            issue_code="TECHNICAL_RELATION_CONTRADICTED",
                        )
                        continue

                    dir_ok: Optional[bool] = True
                    if rel.relation_type == "SIGNAL_DATA_FLOW" and rel.relation_subtype != "SYNCHRONIZED_WITH" and rel.source_uf_ids and rel.target_uf_ids:
                        kind, s_act, s_rec, a_reason = _analyze_directed_signal_subclause(
                            sub_fold, c_str, c_st, c_en, spans, rel, enc_cond_sig,
                            allowed_sources_by_tgt, allowed_targets_by_src, disclosed_by_pair,
                        )
                        if kind == "SKIP":
                            continue
                        if kind == "UNRESOLVED_PARTICIPANT":
                            if best_unres is None:
                                best_unres = RelationCheckDetail(
                                    ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                                    source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                                    source_action=rel.source_action, target_action=rel.target_action,
                                    original_user_text=rel.original_user_text, source_field=rel.source_field,
                                    mandatory_in_claims=rel.mandatory_in_claims, status="UNRESOLVED_CLAIM_RELATION",
                                    preserved_mechanical=False, present_in_claims=False,
                                    needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                                    matched_section=fp, matched_claim_number=cn,
                                    matched_text_span=sub_span_dict,
                                    ambiguous_signal_recipient=True,
                                    violation_claim_number=cn, violation_section=fp,
                                    violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                                    polarity="UNKNOWN", direction_verified=None, inherited_from_claim=inherited_from,
                                    reason=a_reason,
                                    issue_code="TECHNICAL_RELATION_UNRESOLVED_IN_CLAIM",
                                )
                            continue
                        if kind == "AMBIGUOUS_RECIPIENT":
                            if best_ambig is None:
                                best_ambig = RelationCheckDetail(
                                    ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                                    source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                                    source_action=rel.source_action, target_action=rel.target_action,
                                    original_user_text=rel.original_user_text, source_field=rel.source_field,
                                    mandatory_in_claims=rel.mandatory_in_claims, status="NEEDS_HUMAN_SEMANTIC_REVIEW",
                                    preserved_mechanical=False, present_in_claims=False,
                                    needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                                    matched_section=fp, matched_claim_number=cn,
                                    matched_text_span=sub_span_dict,
                                    ambiguous_signal_recipient=True,
                                    violation_claim_number=cn, violation_section=fp,
                                    violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                                    polarity="UNKNOWN", direction_verified=None, inherited_from_claim=inherited_from,
                                    reason=a_reason,
                                )
                            continue
                        if kind == "REVERSED":
                            best_rev = RelationCheckDetail(
                                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                                source_action=rel.source_action, target_action=rel.target_action,
                                original_user_text=rel.original_user_text, source_field=rel.source_field,
                                mandatory_in_claims=rel.mandatory_in_claims, status="REVERSED",
                                preserved_mechanical=False, present_in_claims=False,
                                needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                                matched_section=fp, matched_claim_number=cn,
                                matched_text_span=sub_span_dict,
                                violation_claim_number=cn, violation_section=fp,
                                violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                                polarity="REVERSED", direction_verified=False, inherited_from_claim=inherited_from,
                                reason=a_reason,
                                issue_code="TECHNICAL_RELATION_REVERSED",
                            )
                            continue
                        if kind in {"ACTOR_SUBSTITUTION", "CONDITION_MISMATCH"}:
                            best_actor_sub = RelationCheckDetail(
                                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                                source_action=rel.source_action, target_action=rel.target_action,
                                original_user_text=rel.original_user_text, source_field=rel.source_field,
                                mandatory_in_claims=rel.mandatory_in_claims, status="ACTOR_SUBSTITUTION",
                                preserved_mechanical=False, present_in_claims=False,
                                needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                                matched_section=fp, matched_claim_number=cn,
                                matched_text_span=sub_span_dict,
                                substituted_actor_uf_id=s_act,
                                violation_claim_number=cn, violation_section=fp,
                                violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                                polarity="UNKNOWN", direction_verified=False, inherited_from_claim=inherited_from,
                                reason=a_reason,
                                issue_code="TECHNICAL_RELATION_ACTOR_SUBSTITUTION",
                            )
                            continue
                        if kind == "RECIPIENT_SUBSTITUTION":
                            best_recip_sub = RelationCheckDetail(
                                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                                source_action=rel.source_action, target_action=rel.target_action,
                                original_user_text=rel.original_user_text, source_field=rel.source_field,
                                mandatory_in_claims=rel.mandatory_in_claims, status="RECIPIENT_SUBSTITUTION",
                                preserved_mechanical=False, present_in_claims=False,
                                needs_human_semantic_review=True, matched_clause=sub_raw[:200],
                                matched_section=fp, matched_claim_number=cn,
                                matched_text_span=sub_span_dict,
                                substituted_recipient_uf_id=s_rec,
                                violation_claim_number=cn, violation_section=fp,
                                violation_text_span=sub_span_dict, violation_clause=sub_raw[:200],
                                polarity="UNKNOWN", direction_verified=False, inherited_from_claim=inherited_from,
                                reason=a_reason,
                                issue_code="TECHNICAL_RELATION_RECIPIENT_SUBSTITUTION",
                            )
                            continue

                    cand_det = RelationCheckDetail(
                        ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                        source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                        source_action=rel.source_action, target_action=rel.target_action,
                        original_user_text=rel.original_user_text, source_field=rel.source_field,
                        mandatory_in_claims=rel.mandatory_in_claims,
                        status="PRESERVED_IN_CLAIMS_MECHANICAL" if cn is not None else "PRESERVED_IN_DESC_NEEDS_CLAIM_REVIEW",
                        preserved_mechanical=True, present_in_claims=(cn is not None),
                        needs_human_semantic_review=(cn is None),
                        matched_clause=sub_raw[:200], matched_section=fp, matched_claim_number=cn,
                        matched_text_span=sub_span_dict,
                        polarity="POSITIVE", direction_verified=dir_ok, inherited_from_claim=inherited_from,
                        reason=(
                            f"Bound {rel.relation_subtype} relation verified in {fp}"
                            + (f" (inherited from Claim {inherited_from})." if inherited_from else ".")
                        ),
                    )
                    if best_pos is None or (cand_det.present_in_claims and not best_pos.present_in_claims):
                        best_pos = cand_det

            return best_pos, best_contra, best_rev, best_actor_sub, best_recip_sub, best_unres, best_ambig

        claim_scan_entries = [(ce["field_path"], ce["claim_number"], ce["depends_on_claim"], ce["text"]) for ce in claim_entries]
        desc_scan_entries = [(fp, None, None, txt) for fp, txt in desc_entries]

        c_pos, c_con, c_rev, c_act_sub, c_rec_sub, c_unres, c_amb = _scan_spatial_or_signal(claim_scan_entries)
        d_pos, d_con, d_rev, d_act_sub, d_rec_sub, d_unres, d_amb = _scan_spatial_or_signal(desc_scan_entries)

        # Strict Fail-Closed Priority: ANY claim contradiction/reversal/actor-sub/recipient-sub/unresolved overrides c_pos!
        if c_con or d_con:
            needs_review += 1
            if rel.mandatory_in_claims:
                missing_mand += 1
            details.append(c_con or d_con)  # type: ignore[arg-type]
        elif c_rev or d_rev:
            needs_review += 1
            if rel.mandatory_in_claims:
                missing_mand += 1
            details.append(c_rev or d_rev)  # type: ignore[arg-type]
        elif c_act_sub:
            needs_review += 1
            details.append(c_act_sub)
        elif c_rec_sub:
            needs_review += 1
            details.append(c_rec_sub)
        elif c_unres:
            needs_review += 1
            details.append(c_unres)
        elif c_amb and (not c_pos):
            needs_review += 1
            details.append(c_amb)
        elif c_pos:
            preserved_mech += 1
            preserved_claims += 1
            if c_amb is not None:
                c_pos.ambiguous_signal_recipient = True
                c_pos.needs_human_semantic_review = True
                c_pos.violation_claim_number = c_amb.violation_claim_number
                c_pos.violation_section = c_amb.violation_section
                c_pos.violation_text_span = c_amb.violation_text_span
                c_pos.violation_clause = c_amb.violation_clause
            details.append(c_pos)
        elif rel.mandatory_in_claims:
            missing_mand += 1
            needs_review += 1
            details.append(RelationCheckDetail(
                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                source_action=rel.source_action, target_action=rel.target_action,
                original_user_text=rel.original_user_text, source_field=rel.source_field,
                mandatory_in_claims=True,
                status="MISSING_IN_CLAIMS_PRESENT_IN_DESC" if d_pos else "MISSING_IN_CLAIMS",
                preserved_mechanical=False, present_in_claims=False,
                needs_human_semantic_review=True,
                matched_clause=d_pos.matched_clause if d_pos else None,
                matched_section=d_pos.matched_section if d_pos else "section_4.independent_claims[claim=1]",
                matched_claim_number=1,
                polarity="UNKNOWN", direction_verified=False,
                reason=(
                    f"Mandatory bound geometric relation '{rel.relation_subtype}' "
                    f"is missing from Section 4 claims"
                    + (f" (found only in {d_pos.matched_section})." if d_pos else ".")
                ),
                issue_code="TECHNICAL_RELATION_MISSING_IN_CLAIMS",
            ))
        elif d_pos:
            preserved_mech += 1
            needs_review += 1
            details.append(d_pos)
        elif d_amb or d_act_sub or d_rec_sub or d_unres:
            needs_review += 1
            esc = d_amb or d_act_sub or d_rec_sub or d_unres
            assert esc is not None
            esc.status = "NEEDS_HUMAN_SEMANTIC_REVIEW"
            esc.issue_code = None
            details.append(esc)
        else:
            needs_review += 1
            details.append(RelationCheckDetail(
                ur_id=rel.ur_id, relation_type=rel.relation_type, relation_subtype=rel.relation_subtype,
                source_uf_ids=rel.source_uf_ids, target_uf_ids=rel.target_uf_ids,
                source_action=rel.source_action, target_action=rel.target_action,
                original_user_text=rel.original_user_text, source_field=rel.source_field,
                mandatory_in_claims=False, status="NEEDS_HUMAN_SEMANTIC_REVIEW",
                preserved_mechanical=False, present_in_claims=False,
                needs_human_semantic_review=True, polarity="UNKNOWN", direction_verified=None,
                reason="Relation cue and owning actors not jointly verified in same sub-clause; escalated to human review.",
            ))

    total = len(relations)
    return RelationVerificationSummary(
        total=total,
        preserved_mechanical=preserved_mech,
        preserved_in_claims=preserved_claims,
        needs_human_semantic_review=needs_review,
        missing_mandatory_in_claims=missing_mand,
        relation_coverage_rate=round(preserved_mech / total, 4) if total > 0 else None,
        claim_relation_coverage_rate=round(preserved_claims / total, 4) if total > 0 else None,
        details=details,
    )


_ROLE_PASSIVE_FEED_RE = re.compile(
    r"\b(?:beslenir|beslenerek|beslenip|beslendigi|beslenmesi|"
    r"is\s+fed\s+by|are\s+fed\s+by|fed\s+by|"
    r"receives?\s+(?:signal|signals|data|input)\s+from)\b",
    re.IGNORECASE,
)
_ROLE_ACTIVE_FEED_RE = re.compile(
    r"\b(?:besler|besleyerek|besleyip|feeds?|supplies?\s+(?:signal|signals|data)\s+to)\b",
    re.IGNORECASE,
)
_ROLE_ANY_FEED_RE = re.compile(
    r"\b(?:beslenir|beslenerek|beslenip|beslendigi|beslenmesi|besler|besleyerek|besleyip|"
    r"is\s+fed\s+by|are\s+fed\s+by|fed\s+by|feeds?|receives?\s+(?:signal|signals|data|input)\s+from)\b",
    re.IGNORECASE,
)


def audit_component_role_directions(
    draft_dict: dict[str, Any],
    fact_registry: Any,
) -> list[dict[str, Any]]:
    """Domain-agnostic audit for reversed/confused signal & control roles in Section 3.

    Accepts either a `UserDisclosureRegistry` instance or its exported dict.
    Wired into `verify_patent_draft()`, `evaluate_clean_export_gate()`, and `audit_clean_export_leak()`
    as of PAT-0800-D01-R14 so erroneous sensor/target roles block clean downloads.
    """
    if not isinstance(draft_dict, dict) or fact_registry is None:
        return []
    sec3 = draft_dict.get("section_3_detailed_description") or {}
    comps = sec3.get("components") or []
    if isinstance(fact_registry, dict):
        from types import SimpleNamespace
        relations = [SimpleNamespace(**r) for r in (fact_registry.get("relations") or []) if isinstance(r, dict)]
        comp_feats = [
            SimpleNamespace(**f)
            for f in (fact_registry.get("features") or [])
            if isinstance(f, dict) and f.get("feature_type") == "COMPONENT"
        ]
    else:
        relations = list(getattr(fact_registry, "relations", None) or [])
        comp_feats = list(fact_registry.component_features() or [])
    if not comps or not relations or not comp_feats:
        return []

    feeds_sources: set[str] = set()
    feeds_targets: set[str] = set()
    ctrl_targets: set[str] = set()
    disclosed_feed_pairs: set[tuple[str, str]] = set()
    for r in relations:
        if getattr(r, "relation_type", "") != "SIGNAL_DATA_FLOW":
            continue
        sub = str(getattr(r, "relation_subtype", "") or "")
        srcs = [str(s) for s in (getattr(r, "source_uf_ids", None) or [])]
        tgts = [str(t) for t in (getattr(r, "target_uf_ids", None) or [])]
        if sub == "FEEDS_SIGNAL":
            feeds_sources.update(srcs)
            feeds_targets.update(tgts)
            for s in srcs:
                for t in tgts:
                    disclosed_feed_pairs.add((s, t))
        elif sub == "CONTROLS_REGULATES":
            ctrl_targets.update(tgts)

    def _comp_aliases(feat: Any) -> list[str]:
        vals = [
            getattr(feat, "original_user_text", None),
            getattr(feat, "translated_en_name", None),
            getattr(feat, "translated_tr_name", None),
        ]
        out: list[str] = []
        for v in vals:
            vf = _fold_tr_ascii(str(v or "")).strip()
            if vf and len(vf) >= 3 and vf not in out:
                out.append(vf)
        return out

    alias_by_fid = {str(f.feature_id): _comp_aliases(f) for f in comp_feats}

    def _resolve_fid(comp_obj: dict[str, Any]) -> Optional[str]:
        fid_raw = str(comp_obj.get("feature_id") or "").strip()
        if fid_raw and fid_raw in alias_by_fid:
            return fid_raw
        nm_fold = _fold_tr_ascii(str(comp_obj.get("name") or "")).strip()
        if not nm_fold:
            return None
        for fid, aliases in alias_by_fid.items():
            if nm_fold in aliases:
                return fid
        # Stem/substring fallback for Turkish inflected variants (longest alias first)
        best: tuple[int, Optional[str]] = (0, None)
        for fid, aliases in alias_by_fid.items():
            for al in aliases:
                if (al in nm_fold or nm_fold in al) and len(al) > best[0]:
                    best = (len(al), fid)
        return best[1]

    def _peer_mentioned_in_clause(clause_fold: str, peer_fid: str) -> bool:
        for al in alias_by_fid.get(peer_fid, []):
            if len(al) < 4:
                continue
            toks = [t for t in re.findall(r"[a-z0-9]+", al) if len(t) >= 3]
            if not toks:
                continue
            stem_hits = sum(
                1 for t in toks
                if re.search(rf"\b{re.escape(t[:max(4, len(t) - 2)])}\w*", clause_fold)
            )
            if al in clause_fold or stem_hits == len(toks):
                return True
        return False

    issues: list[dict[str, Any]] = []
    for idx, comp_obj in enumerate(comps):
        if not isinstance(comp_obj, dict):
            continue
        name = str(comp_obj.get("name") or "").strip()
        role = str(comp_obj.get("role") or "").strip()
        if not role:
            continue
        fid = _resolve_fid(comp_obj)
        if not fid:
            continue
        role_fold = _fold_tr_ascii(role)

        # Rule 1: FEEDS_SIGNAL source-only component written passively as being fed
        if fid in feeds_sources and fid not in feeds_targets and _ROLE_PASSIVE_FEED_RE.search(role_fold):
            issues.append({
                "code": "COMPONENT_ROLE_DIRECTION_CONFUSION",
                "rule": "SOURCE_PASSIVE_BESLENIR",
                "field_path": f"section_3.components[{idx}]",
                "component_name": name,
                "feature_id": fid,
                "role": role,
                "reason": (
                    f"Component {fid} ({name}) is a disclosed FEEDS_SIGNAL source (not a recipient), "
                    "but its Section 3 role uses a passive feeding verb."
                ),
            })
            continue

        # Rule 2: CONTROLS_REGULATES target-only component described with feeding cue
        if (
            fid in ctrl_targets
            and fid not in feeds_sources
            and fid not in feeds_targets
            and _ROLE_ANY_FEED_RE.search(role_fold)
        ):
            issues.append({
                "code": "COMPONENT_ROLE_DIRECTION_CONFUSION",
                "rule": "CONTROL_TARGET_SIGNAL_FLOW",
                "field_path": f"section_3.components[{idx}]",
                "component_name": name,
                "feature_id": fid,
                "role": role,
                "reason": (
                    f"Component {fid} ({name}) is a disclosed controlled target (not a data-flow endpoint), "
                    "but its Section 3 role uses a signal-feeding verb."
                ),
            })
            continue

        # Rule 3: FEEDS_SIGNAL source feeding an undisclosed peer source in the same sub-clause
        if fid in feeds_sources:
            subclauses = [sc.strip() for sc in re.split(r"[,.;]|\bve\b|\band\b", role_fold) if sc.strip()]
            for sc in subclauses:
                if not (_ROLE_ACTIVE_FEED_RE.search(sc) or _ROLE_PASSIVE_FEED_RE.search(sc)):
                    continue
                for peer_fid in sorted(feeds_sources):
                    if peer_fid == fid or (fid, peer_fid) in disclosed_feed_pairs:
                        continue
                    if _peer_mentioned_in_clause(sc, peer_fid):
                        issues.append({
                            "code": "COMPONENT_ROLE_DIRECTION_CONFUSION",
                            "rule": "PEER_SOURCE_FEEDING",
                            "field_path": f"section_3.components[{idx}]",
                            "component_name": name,
                            "feature_id": fid,
                            "role": role,
                            "reason": (
                                f"Source component {fid} ({name}) is coupled with feeding cue and undisclosed "
                                f"peer source {peer_fid} in the same role sub-clause."
                            ),
                        })
                        break
                else:
                    continue
                break

    return issues
