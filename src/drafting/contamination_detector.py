"""Cross-Domain Contamination, Prior-Art Leakage, Language Mixing & Loop Detector (PAT-0800-D01-R02 GATE-5).

Addresses the critical R01 gap where `bench_RAG-S01-TR_B_BM25_RAG.json` passed with
`unsupported_assertions_count=0` despite copying ear/tympanic/USB/acoustic earbud
features from `EV-02` (`US20160128637A1`) directly into an irrigation independent claim!

All checks are deterministic, domain-agnostic (covering all 7 domains + biomedical/
anatomical/acoustic/microfluidic), and fail-closed (`DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Optional

from src.drafting.evidence_relevance import GENERIC_ENGINEERING_STOPWORDS
from src.drafting.fact_registry import UserDisclosureRegistry
from src.drafting.language import TURKISH_DIACRITICS, extract_preserved_acronyms_and_units
from src.drafting.schemas import EvidenceBundle

# Distinctive domain concept clusters used strictly for cross-domain contamination detection
# (flagging foreign concepts injected into claims/description that NEVER appeared in user input!).
DOMAIN_CONCEPT_CLUSTERS: dict[str, frozenset[str]] = {
    "DOMAIN_01_AGRICULTURE_SOIL": frozenset({
        "irrigation", "sulama", "soil", "toprak", "drip", "damla", "moisture", "nem",
        "orchard", "bahce", "bahçe", "fertilizer", "fertigation", "tensiometer", "tansiyometre",
        "matric", "crop", "root-zone", "perm", "permittivity", "solenoid", "greenhouse",
    }),
    "DOMAIN_02_BATTERY_ELECTROCHEM": frozenset({
        "lithium", "lityum", "lifepo4", "electrolyte", "elektrolit", "cathode", "katot",
        "anode", "anot", "equalizer", "dengeleme", "bms", "runaway", "termal kaçak",
        "inductor", "endüktif", "mosfet", "pack", "overcharged", "dielectric coolant",
    }),
    "DOMAIN_03_ANATOMY_BIOMEDICAL": frozenset({
        "tympanic", "earbud", "ear canal", "kulak", "kulak zarı", "thermopile", "cochlea",
        "acoustic aperture", "acoustic apertures", "blood pressure", "pulse wave", "arterial",
        "semen", "sputum", "mucous", "feces", "ecg", "ekg", "arrhythmia", "aritmi",
        "respiration", "solunum", "wristband", "bileklik", "heart-rate", "nabız", "cardiac",
        "physiological", "fizyolojik", "catheter", "implant", "stent", "microorganism",
        "bacterial contaminant", "chemoresponsive", "elisa", "serum", "biopsy", "venous",
    }),
    "DOMAIN_04_INDUSTRIAL_VISION": frozenset({
        "conveyor", "konveyör", "line-scan", "micro-crack", "crack", "çatlak", "kusur",
        "defect segmentation", "hyperspectral", "hiperspektral", "polarizing", "wafer",
        "oblique angle", "sheet", "sorting camera", "pcb inspection", "solder joint",
    }),
    "DOMAIN_05_DISTRIBUTED_SOFTWARE": frozenset({
        "split-brain", "epoch", "fencing", "quorum", "ring buffer", "microservice",
        "mikroservis", "api gateway", "ağ geçidi", "plaintext", "cryptographic token",
        "kriptografik", "zero-trust", "sıfır güven", "leader election", "replication",
        "çoğaltma", "sql", "database index", "veri tabanı", "jwt", "rate limiting",
    }),
    "DOMAIN_06_ROBOTICS_ACTUATION": frozenset({
        "gripper", "kavrayıcı", "end-effector", "tactile", "dokunsal", "forklift",
        "pallet", "palet", "lidar", "obstacle avoidance", "engel kaçınma", "torque",
        "tork", "manipulator", "manipülatör", "servo", "finger link", "end effector",
        "grasp force", "kavrama kuvveti", "robotic arm", "robotik kol",
    }),
    "DOMAIN_07_SPECTROSCOPY_MICROFLUIDICS": frozenset({
        "spectrometer", "spektrometre", "cuvette", "küvet", "absorbance", "uv-vis",
        "fluorescence", "floresans", "microfluidic", "mikroakışkan", "lab-on-chip",
        "çip üzeri", "bubble trap", "collimating", "kolimatör", "chemoresponsive dye",
        "reagent", "assay", "assays", "chromatography", "pipette", "centrifuge",
    }),
    "CONSUMER_AUDIO_CHARGING_HARDWARE": frozenset({
        "usb charge port", "usb port", "usb şarj", "headset", "kulaklık", "speaker",
        "hoparlör", "ear hook", "light-guiding region", "photodetector",
        "sound from the speaker", "acoustical communication", "nuclear energy",
    }),
}

# English patent drafting boilerplate clauses that must NOT appear inside Turkish claims/descriptions
_EN_PATENT_CLAUSE_RE = re.compile(
    r"\b(?:said\s+(?:system|apparatus|method|device|sensor|valve|cover|housing|battery|assembly|unit)|"
    r"comprising\s+a\b|further\s+comprises?\b|wherein\s+said\b|configured\s+to\b|"
    r"through\s+which\s+sound\b|emitting\s+a\s+signal\b|aligned\s+towards\b|"
    r"at\s+least\s+one\s+aperture\b|in\s+optical\s+communication\b|may\s+be\s+charged\s+via\b)\b",
    re.IGNORECASE,
)

# Common English function words, verbs, and nouns for detecting prose/role leakage inside Turkish output.
# Deliberately excludes words spelled identically in Turkish (e.g. kontrol, sistem, motor, servo, vana, valf, prob, filtre, kanal, panel, bar, pil).
_EN_PROSE_WORDS: frozenset[str] = frozenset({
    "the", "and", "with", "from", "that", "this", "which", "said", "wherein", "further",
    "comprises", "comprising", "configured", "through", "such", "other", "also", "least",
    "used", "heat", "light", "sound", "between", "within", "towards", "located", "based",
    "signals", "signal", "sensor", "sensors", "system", "device", "measuring", "control",
    "battery", "charge", "port", "housing", "cover", "material", "region", "subject",
    "to", "for", "of", "in", "on", "by", "an", "as", "at", "or", "is", "are", "be",
    "can", "may", "measure", "measures", "regulate", "regulates", "regulating",
    "house", "houses", "provide", "provides", "monitor", "monitors", "monitoring",
    "detect", "detects", "detecting", "adjust", "adjusts", "trigger", "triggers",
    "store", "stores", "filter", "filters", "limit", "limits", "process", "processes",
    "processing", "water", "flow", "soil", "moisture", "tension", "pressure",
    "atmospheric", "changes", "readings", "irrigation", "valve", "valves",
    "temperature", "force", "torque", "gripper", "actuator", "feedback", "input",
    "output", "sensing", "controlling", "operating", "ensuring", "preventing",
    "reducing", "maintaining", "supplying", "converting", "transmitting", "receiving",
    "capturing", "analyzing", "controller", "processor", "driver", "receiver",
    "transmitter", "optical", "pulse", "green", "adjustable", "photodiode",
    "accelerometer",
})

# English infinitive / prepositional gloss phrases that leak into Turkish descriptions/roles
_EN_INFINITIVE_OR_PREP_ROLE_RE = re.compile(
    r"\b(?:"
    r"to\s+(?:measure|control|regulate|house|sample|detect|filter|limit|monitor|trigger|"
    r"provide|store|route|adjust|apply|reduce|transmit|receive|capture|operate|illuminate|"
    r"record|balance|protect|convert|process|activate|open|close|hold|clamp|sense|read|"
    r"compute|deliver|manage|drive|actuate|stabilize|compensate|prevent|isolate|disconnect|"
    r"verify|encrypt|schedule|sort|classify|segment|guide|align|collect|dispense|mix|cool|"
    r"heat|support|connect|mount|seal|pump|inject|supply|feed|maintain|ensure|minimize|"
    r"maximize|generate|enable|allow|keep|transfer|power|charge|discharge)|"
    r"based\s+on\s+[a-z]{3,}|used\s+to\s+[a-z]{3,}|in\s+order\s+to\s+[a-z]{3,}|"
    r"responsible\s+for\s+[a-z]{3,}|designed\s+to\s+[a-z]{3,}|for\s+[a-z]{3,}ing"
    r")\b",
    re.IGNORECASE,
)

# Code-style snake_case English tags inside Turkish component roles (e.g., sensory_input, actuator_control)
_SNAKE_CASE_ROLE_RE = re.compile(r"\b[a-z]{2,}(?:_[a-z0-9]{2,})+\b")

# Single English role nouns that must not stand alone as a Turkish component role
_EN_SINGLE_ROLE_WORDS: frozenset[str] = frozenset({
    "gripper", "actuator", "controller", "processor", "sensor", "valve", "pump",
    "housing", "battery", "monitor", "regulator", "switch", "display", "receiver",
    "transmitter", "detector", "input", "output", "feedback", "measure", "control",
    "accelerometer",
})

_TR_COMMON_WORDS: frozenset[str] = frozenset({
    "ve", "ile", "bir", "için", "olan", "olarak", "göre", "bu", "şu", "veya", "daha",
    "sistem", "sistemi", "yöntem", "yöntemi", "olup", "burada", "üzerinden", "şekilde",
    "kullanarak", "sağlayan", "içeren", "bileşen", "sensör", "ölçülür", "kontrol",
})

# Negation / constraint contradiction pairs
_CONSTRAINT_NEGATIONS: tuple[tuple[str, str, str], ...] = (
    ("without battery", "battery", "NO_BATTERY_CONSTRAINT_CONTRADICTED"),
    ("bataryasız", "batarya", "NO_BATTERY_CONSTRAINT_CONTRADICTED"),
    ("without conductive gel", "conductive gel", "NO_GEL_CONSTRAINT_CONTRADICTED"),
    ("jel kullanmadan", "iletken jel", "NO_GEL_CONSTRAINT_CONTRADICTED"),
    ("without buried power", "buried power cable", "NO_BURIED_POWER_CONTRADICTED"),
    ("kablosuz", "kablolu", "WIRELESS_VS_WIRED_CONTRADICTION"),
    ("wireless", "wired power", "WIRELESS_VS_WIRED_CONTRADICTION"),
    ("without storing plaintext", "plaintext session", "NO_PLAINTEXT_CONTRADICTED"),
)

_TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+(?:-[a-z0-9çğıöşü]+)?", re.IGNORECASE)

# Generic non-distinctive words used when checking 4-gram prior-art phrase overlap
# so ubiquitous English phrasing (e.g., "contact with an object") does NOT trigger
# false-positive PRIOR_ART_PHRASE_CONTAMINATION.
_GENERIC_PHRASE_WORDS: frozenset[str] = frozenset({
    "object", "objects", "item", "items", "article", "articles", "thing", "things",
    "body", "contact", "surface", "surfaces", "position", "positions", "location",
    "movement", "member", "element", "portion", "state", "condition", "conditions",
    "signal", "value", "level", "time", "point", "force", "pressure", "range",
    "amount", "number", "period", "duration", "direction", "angle", "distance",
    "speed", "status", "result", "error", "fault", "event", "cycle", "target",
    "input", "output", "source", "device", "system", "method", "unit", "module",
    "sensor", "control", "data", "information", "based", "within", "above", "below",
})

# Non-target script intrusion (e.g. Qwen2.5 CJK glitch tokens inside TR/EN prose!)
_NON_TARGET_SCRIPT_RE = re.compile(
    r"[\u4e00-\u9fff\u3000-\u303f\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]+"
)

# Trailing connectors / prepositions indicating truncated prose or claims
_DANGLING_TAIL_WORDS: frozenset[str] = frozenset({
    "ve", "veya", "ile", "bir", "bu", "şu", "için", "olarak", "olan", "göre", "ancak",
    "fakat", "ise", "daha", "çok", "en", "hem", "de", "da", "ki",
    "and", "or", "the", "a", "an", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "by", "that", "which", "from", "has", "have", "into", "as",
    "at", "when", "while", "where", "upon", "before", "after", "under", "over",
})


def _fold_tr_ascii(txt: str) -> str:
    s = (txt or "").replace("İ", "i").replace("I", "ı").lower()
    return (
        s.replace("ı", "i").replace("ğ", "g").replace("ü", "u")
        .replace("ş", "s").replace("ö", "o").replace("ç", "c")
    )


def check_text_completeness_and_script(draft_dict: dict[str, Any]) -> list[ContaminationFinding]:
    """
    Detect non-target script contamination (e.g., CJK glitches 'has达', 'power消耗。')
    and truncated/incomplete prose or claim sentences even when `done_reason='stop'`.
    """
    findings: list[ContaminationFinding] = []
    s1 = draft_dict.get("section_1_title_and_field") or {}
    s2 = draft_dict.get("section_2_background_and_problem") or {}
    s1 = draft_dict.get("section_1_title_and_field") or {}
    s3 = draft_dict.get("section_3_detailed_description") or {}
    s4 = draft_dict.get("section_4_draft_claims") or {}

    script_targets: list[tuple[str, str]] = [
        ("section_1.title", str(s1.get("title") or "")),
        ("section_1.technical_field", str(s1.get("technical_field") or "")),
        ("section_2.technical_problem", str(s2.get("technical_problem") or "")),
        ("section_3.overview", str(s3.get("overview") or "")),
        ("section_3.working_mechanism", str(s3.get("working_mechanism") or "")),
    ]
    for idx, comp in enumerate(s3.get("components") or []):
        if isinstance(comp, dict):
            script_targets.append((f"section_3.components[{idx}].name", str(comp.get("name") or "")))
            script_targets.append((f"section_3.components[{idx}].role", str(comp.get("role") or "")))
    prose_targets: list[tuple[str, str]] = [
        ("section_2.technical_problem", str(s2.get("technical_problem") or "")),
        ("section_3.overview", str(s3.get("overview") or "")),
        ("section_3.working_mechanism", str(s3.get("working_mechanism") or "")),
    ]
    for ic in (s4.get("independent_claims") or []):
        if isinstance(ic, dict):
            fp = f"section_4.independent_claims[claim={ic.get('claim_number')}]"
            txt = str(ic.get("claim_text") or "")
            script_targets.append((fp, txt))
            prose_targets.append((fp, txt))
    for dc in (s4.get("dependent_claims") or []):
        if isinstance(dc, dict):
            fp = f"section_4.dependent_claims[claim={dc.get('claim_number')}]"
            txt = str(dc.get("claim_text") or "")
            script_targets.append((fp, txt))
            prose_targets.append((fp, txt))

    for fp, txt in script_targets:
        m = _NON_TARGET_SCRIPT_RE.search(txt)
        if m:
            findings.append(
                ContaminationFinding(
                    code="NON_TARGET_SCRIPT_CONTAMINATION",
                    severity="ERROR",
                    field_path=fp,
                    message=f"Unexpected non-target script characters detected: '{m.group(0)}'.",
                    matched_terms=[m.group(0)],
                )
            )

    for fp, raw_txt in prose_targets:
        txt = raw_txt.strip()
        if len(txt) < 40:
            continue
        ends_terminal = txt.endswith((".", "!", "?", '."', ".'", ".)", "?”", "!”"))
        last_tok_m = re.search(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)\W*$", txt)
        last_tok = last_tok_m.group(1).lower() if last_tok_m else ""
        bad_tail_punct = txt.endswith((",", ";", ":", "-", "–", "—", "/"))
        if (not ends_terminal) or bad_tail_punct or (not ends_terminal and last_tok in _DANGLING_TAIL_WORDS):
            findings.append(
                ContaminationFinding(
                    code="TRUNCATED_OR_INCOMPLETE_TEXT",
                    severity="ERROR",
                    field_path=fp,
                    message=f"Field appears truncated or incomplete (len={len(txt)}, tail='{txt[-35:]}').",
                    matched_terms=[txt[-35:]],
                )
            )
        elif last_tok in _DANGLING_TAIL_WORDS and len(txt.rstrip(".!?").split()) >= 6:
            # E.g. "... the valve is."
            findings.append(
                ContaminationFinding(
                    code="TRUNCATED_OR_INCOMPLETE_TEXT",
                    severity="ERROR",
                    field_path=fp,
                    message=f"Field ends with dangling word '{last_tok}' (tail='{txt[-35:]}').",
                    matched_terms=[last_tok],
                )
            )
    return findings


# Unambiguous Turkish non-word morphological corruptions flagged as language-quality defects
_TR_CORRUPTED_WORDS: frozenset[str] = frozenset({
    "sensoresi", "sensoresinin", "sensoresine", "sensoresini", "sensoresidir",
    "sensori", "sensoru", "sensorun", "sensorunun", "sensorin",
    "vanaçının", "vanaçını", "vanaçına", "vanaçı",
    "valvası", "valvasını", "valvasının", "valvayı", "valvasini",
    "merkeziye", "merkeziyi", "merkeziyin",
    "komploid", "algladığından", "algladığı", "kullanıcıın",
    "doğrulayıcısısı", "sınırlayıcısısı",
    "topuram", "topurama", "topurmadaki", "toplakta",
    "armunun", "micizi", "micizinin", "micizin",
    "senzör", "senzörü", "senzörün", "senzörüne", "senzörünü", "senzörleri", "senzor", "senzoru",
    "senzörlerde", "senzörlerin", "senzörlerden", "senzörler",
    "probusunu", "probusu", "vanağının", "vanağı", "vanağını", "nemiye",
    "topyeküldesi", "topkazığının", "topkazığı",
    "vavüme", "hesaplamaca",
    "sensorünün", "sensorüne", "sensorünü", "sensoründe", "sensoründen",
    "armında", "armının", "armına", "armını",
})

# Garbled Turkish multi-word translation corruptions observed in small local LLMs
_TR_CORRUPTED_PHRASES_RE = re.compile(
    r"\b(?:bal\s+vav[a-zçğıöşü]*|bal\s+valf[a-zçğıöşü]*|robot\s+arm[a-zçğıöşü]*|topyekül[a-zçğıöşü]*|topkazı[a-zçğıöşü]*)\b",
    re.IGNORECASE,
)

# Short & ASCII Turkish words/phrases that must NOT leak into English generated drafts
_TR_PHRASE_LEAKS_IN_EN_RE = re.compile(
    r"\b(?:"
    r"yan\s+yana|yanyana|es\s+eksenli|eş\s+eksenli|seri\s+bagli|seri\s+bağlı|"
    r"paralel\s+bagli|paralel\s+bağlı|karsilikli|karşılıklı|"
    r"olmadan|kullanmadan|gerektirmeden|saklamadan|"
    r"altinda|altında|uzerinde|üzerinde|icinde|içinde|arasinda|arasında|"
    r"yerlestirilen|yerleştirilen|duzenler|düzenler|tetikler|"
    r"olcer|ölçer|toprak|sulama|vanasi|vanası|basinc|basınç|kazik|kazığı|"
    r"tarafindan|tarafından|saglayan|sağlayan|veya|olarak|iceren|içeren"
    r")\b",
    re.IGNORECASE,
)

# English component nouns that must NOT remain untranslated inside Turkish component names
_EN_COMP_NOUN_LEAKS_IN_TR: frozenset[str] = frozenset({
    "stake", "sensor", "probe", "valve", "gripper", "fixture", "manifold",
    "controller", "switch", "pump", "battery", "cable", "ring", "chip",
    "cell", "injector", "emitter", "detector", "photodiode", "flange",
    "collimator", "pusher", "throttler", "router", "verifier", "monitor",
    "accelerometer", "jaws", "wrench", "bedeni", "in-hole", "moisture", "soil",
})

# Untranslated English nouns that are NEVER valid in ANY Turkish prose/title/claim field
# (explicitly omits 'manifold', 'switch', 'chip', 'ring', 'cell', 'monitor', 'pusher', 'bedeni').
_EN_UNTRANSLATED_NOUNS_ANY_TR_FIELD: frozenset[str] = frozenset({
    "stake", "sensor", "sensors", "probe", "probes", "valve", "valves",
    "gripper", "fixture", "controller", "pump", "battery", "cable", "cables",
    "moisture", "soil", "throttler", "router", "verifier", "detector",
    "photodiode", "collimator", "injector", "emitter", "flange",
    "accelerometer", "jaws", "wrench", "mains",
})

# Raw prompt/schema operator leaks inside user-facing prose/claims (e.g., "tension LT 45 kPa")
_INTERNAL_OPERATOR_LEAK_RE = re.compile(
    r"(?:\b(?:LT|GT|LE|GE)\s+\d+(?:[.,]\d+)?\b|\bNEGATION\b|\bBETWEEN\s+\d+(?:[.,]\d+)?\s*\.\.\s*\d)"
)

_INTERNAL_REG_TAG_RE = re.compile(r"[\[\(]\s*(?:UF|UC|UR)-[A-Z0-9]{1,8}\s*[\]\)]")


def _check_claim_mechanism_contradiction(ind_claims: list[Any], dep_claims: list[Any]) -> list[ContaminationFinding]:
    """Detect direct polarity contradictions (open/close, increase/decrease, connect/disconnect, enable/disable) across claims on the same trigger."""
    findings: list[ContaminationFinding] = []
    if not ind_claims or not dep_claims:
        return findings
    ind_blob = " ".join(_fold_tr_ascii(str(c.get("claim_text") or "")) for c in ind_claims if isinstance(c, dict))
    pairs = (
        (("kapat", "kapati", "kapal", "close", "closes", "shut", "disable", "isolate"), ("ac ", "acar", "acili", "open", "opens", "enable")),
        (("artir", "artt", "yuksel", "increase", "increases", "raise", "raises"), ("azalt", "dusur", "kis", "decrease", "decreases", "reduce", "reduces", "lower", "lowers")),
        (("bagla", "birlestir", "connect", "connects", "couple", "couples"), ("ayir", "kes ", "disconnect", "disconnects", "detach", "unlink")),
        (("etkinlestir", "aktif", "enable", "enables", "activate", "activates"), ("devre disi", "durdur", "disable", "disables", "deactivate", "deactivates")),
    )
    ind_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:mm|cm|kpa|mpa|ms|hz|nw|mw|w|n|°c|%)\b", ind_blob))
    for dc in dep_claims:
        if not isinstance(dc, dict):
            continue
        dt = _fold_tr_ascii(str(dc.get("claim_text") or ""))
        dep_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:mm|cm|kpa|mpa|ms|hz|nw|mw|w|n|°c|%)\b", dt))
        shared_nums = ind_nums & dep_nums
        if not shared_nums:
            continue
        for grp_a, grp_b in pairs:
            # Only flag when the SAME shared numeric threshold sits in opposite verb clauses
            for sn in shared_nums:
                im = re.search(rf".{{0,40}}{re.escape(sn)}.{{0,45}}", ind_blob)
                dm = re.search(rf".{{0,40}}{re.escape(sn)}.{{0,45}}", dt)
                if not im or not dm:
                    continue
                iw, dw = im.group(0), dm.group(0)
                i_a = any(k in iw for k in grp_a) and not any(k in iw for k in grp_b)
                i_b = any(k in iw for k in grp_b) and not any(k in iw for k in grp_a)
                d_a = any(k in dw for k in grp_a) and not any(k in dw for k in grp_b)
                d_b = any(k in dw for k in grp_b) and not any(k in dw for k in grp_a)
                if (i_a and d_b) or (i_b and d_a):
                    findings.append(
                        ContaminationFinding(
                            code="CLAIM_MECHANISM_CONTRADICTION",
                            severity="ERROR",
                            field_path=f"section_4.dependent_claims[claim={dc.get('claim_number')}]",
                            message=f"Opposite actuation verb near shared threshold '{sn}' between independent and dependent claim.",
                            matched_terms=[sn],
                        )
                    )
                    break
    return findings


@dataclass
class ContaminationFinding:
    """Single contamination, prior-art leakage, language mixing, contradiction, or loop finding."""

    code: str
    severity: str  # CRITICAL | ERROR | WARNING
    field_path: str
    message: str
    matched_terms: list[str] = field(default_factory=list)
    evidence_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContaminationAuditResult:
    """Structured result of GATE-5 contamination & claim quality audit."""

    findings: list[ContaminationFinding]
    cross_domain_contamination_detected: bool
    prior_art_leakage_flags_count: int
    language_mixing_flags_count: int
    repetition_loop_flags_count: int
    contradiction_flags_count: int
    unmentioned_claim_terms_count: int
    user_feature_coverage_rate: Optional[float]
    severe_block_triggered: bool
    language_quality_issues_count: int = 0
    internal_tag_leaks_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "findings": [f.to_dict() for f in self.findings],
        }


def _tokens(txt: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(txt or "")]


def _distinctive_ngrams(txt: str, n: int = 4) -> set[str]:
    toks = _tokens(txt)
    if len(toks) < n:
        return set()
    out: set[str] = set()
    for i in range(len(toks) - n + 1):
        ng = toks[i : i + n]
        # Skip pure boilerplate n-grams
        non_gen = sum(1 for t in ng if len(t) >= 4 and t not in GENERIC_ENGINEERING_STOPWORDS)
        if non_gen >= 2:
            out.add(" ".join(ng))
    return out


def _active_user_domains(user_blob_low: str) -> set[str]:
    active: set[str] = set()
    for dom, terms in DOMAIN_CONCEPT_CLUSTERS.items():
        for t in terms:
            if t in user_blob_low:
                if len(t) <= 4:
                    if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", user_blob_low):
                        active.add(dom)
                        break
                else:
                    active.add(dom)
                    break
    return active


def _find_repeated_phrases(text: str, min_words: int = 6) -> list[str]:
    toks = _tokens(text)
    seen: dict[str, int] = {}
    reps: list[str] = []
    for i in range(len(toks) - min_words + 1):
        ph = " ".join(toks[i : i + min_words])
        seen[ph] = seen.get(ph, 0) + 1
        if seen[ph] == 2:
            reps.append(ph)
    return reps[:5]


def run_contamination_and_claim_audit(
    draft_dict: dict[str, Any],
    evidence_bundle: Optional[EvidenceBundle],
    user_invention_text: str,
    *,
    fact_registry: Optional[UserDisclosureRegistry] = None,
    translated_user_query_en: str = "",
) -> ContaminationAuditResult:
    """
    Execute strict deterministic contamination, prior-art leakage, language-mixing,
    contradiction, repetition-loop, and user-feature-coverage checks on Section 3 & 4.
    """
    findings: list[ContaminationFinding] = []
    out_lang = str(draft_dict.get("output_language") or "tr").lower()

    # Build original-language user knowledge base strictly WITHOUT translated_user_query_en
    # so English query translations never whitelist English prose/role leaks inside Turkish drafts!
    orig_user_parts = [user_invention_text or ""]
    if fact_registry is not None:
        orig_user_parts.append(fact_registry.title)
        orig_user_parts.append(fact_registry.technical_problem)
        orig_user_parts.append(fact_registry.proposed_solution)
        orig_user_parts.append(fact_registry.working_steps)
        for f in fact_registry.features:
            orig_user_parts.append(f.original_user_text)
    orig_user_blob_low = " ".join(orig_user_parts).lower()
    orig_user_toks = set(_tokens(orig_user_blob_low))

    # Build normalized user knowledge base (original text + optional translated EN query)
    user_parts = list(orig_user_parts) + [translated_user_query_en or ""]
    if fact_registry is not None:
        for f in fact_registry.features:
            if f.translated_en_name:
                user_parts.append(f.translated_en_name)
    user_blob = " ".join(user_parts)
    user_blob_low = user_blob.lower()
    user_toks = set(_tokens(user_blob_low))
    user_acronyms = {a.lower() for a in extract_preserved_acronyms_and_units(user_blob)}
    user_acronyms.update({
        "kpa", "mpa", "pa", "mw", "kw", "mv", "kv", "ma", "ms", "ns", "hz", "khz",
        "mhz", "ghz", "nm", "mm", "cm", "µl", "ul", "µm", "um", "ml", "ac", "dc",
        "ic", "io", "led", "ble", "bms", "tdr", "sql", "jwt", "lidar", "mems",
        "pcb", "usb", "api", "pwm", "adc", "dac", "soc", "fpga", "cpu", "gpu",
    })
    user_domains = _active_user_domains(user_blob_low)

    s1 = draft_dict.get("section_1_title_and_field") or {}
    s3 = draft_dict.get("section_3_detailed_description") or {}
    s4 = draft_dict.get("section_4_draft_claims") or {}
    ind_claims = s4.get("independent_claims") or []
    dep_claims = s4.get("dependent_claims") or []

    # Collect target fields to inspect
    targets: list[tuple[str, str, bool]] = []  # (field_path, text, is_claim)
    for ic in ind_claims:
        if isinstance(ic, dict):
            targets.append((f"section_4.independent_claims[claim={ic.get('claim_number')}]", str(ic.get("claim_text") or ""), True))
    for dc in dep_claims:
        if isinstance(dc, dict):
            targets.append((f"section_4.dependent_claims[claim={dc.get('claim_number')}]", str(dc.get("claim_text") or ""), True))
    targets.append(("section_3.overview", str(s3.get("overview") or ""), False))
    targets.append(("section_3.working_mechanism", str(s3.get("working_mechanism") or ""), False))

    # Extended target list for prior-art 4-gram leakage & cross-domain concept contamination
    # (Closes R06 Findings A & F: catches irrigation text leaked into robotic gripper components[*].role!)
    extended_domain_targets: list[tuple[str, str, bool]] = list(targets)
    extended_domain_targets.append(("section_1.title", str(s1.get("title") or ""), False))
    extended_domain_targets.append(("section_1.technical_field", str(s1.get("technical_field") or ""), False))
    for idx, comp in enumerate(s3.get("components") or []):
        if isinstance(comp, dict):
            extended_domain_targets.append((f"section_3.components[{idx}].name", str(comp.get("name") or ""), False))
            extended_domain_targets.append((f"section_3.components[{idx}].role", str(comp.get("role") or ""), False))
    for idx, ms in enumerate(s3.get("model_technical_suggestions") or []):
        extended_domain_targets.append((f"section_3.model_technical_suggestions[{idx}]", str(ms or ""), False))

    # 1. Prior-art phrase copying & distinctive term leakage into Section 3/4 (including component roles!)
    prior_art_leak_count = 0
    if evidence_bundle is not None and evidence_bundle.evidence_items:
        user_4grams = _distinctive_ngrams(user_blob_low, n=4)
        for fpath, txt, is_claim in extended_domain_targets:
            if fpath.startswith("section_1."):
                continue
            tgt_4grams = _distinctive_ngrams(txt, n=4)
            tgt_toks = set(_tokens(txt))
            for ev in evidence_bundle.evidence_items:
                ev_4grams = _distinctive_ngrams(ev.original_text, n=4) - user_4grams
                # Ignore 4-grams whose non-generic content words are ALL explicitly in the user's disclosure
                # OR consist solely of ubiquitous generic words (e.g. "contact with an object").
                copied_4g = sorted(
                    ng for ng in (tgt_4grams & ev_4grams)
                    if any(
                        len(tok) >= 5
                        and tok not in GENERIC_ENGINEERING_STOPWORDS
                        and tok not in _GENERIC_PHRASE_WORDS
                        and tok not in user_toks
                        and tok not in user_acronyms
                        for tok in ng.split()
                    )
                )
                if copied_4g:
                    prior_art_leak_count += 1
                    findings.append(
                        ContaminationFinding(
                            code="PRIOR_ART_PHRASE_CONTAMINATION",
                            severity="CRITICAL" if is_claim else "ERROR",
                            field_path=fpath,
                            message=(
                                f"Copied {len(copied_4g)} prior-art 4-gram phrase(s) from "
                                f"{ev.evidence_id} ({ev.publication_number}) into {'claim' if is_claim else 'description'}."
                            ),
                            matched_terms=copied_4g[:5],
                            evidence_id=ev.evidence_id,
                        )
                    )
                # Distinctive single terms present in prior art but absent from user disclosure
                ev_spec = {
                    t for t in _tokens(ev.original_text)
                    if len(t) >= 6
                    and t not in GENERIC_ENGINEERING_STOPWORDS
                    and t not in _GENERIC_PHRASE_WORDS
                    and t not in user_toks
                    and t not in user_acronyms
                }
                leaked_terms = sorted(ev_spec & tgt_toks)
                if len(leaked_terms) >= 2 and is_claim:
                    prior_art_leak_count += 1
                    findings.append(
                        ContaminationFinding(
                            code="PRIOR_ART_TERM_LEAKAGE_IN_CLAIM",
                            severity="CRITICAL",
                            field_path=fpath,
                            message=(
                                f"Claim imports {len(leaked_terms)} non-user distinctive term(s) "
                                f"from {ev.evidence_id} ({ev.publication_number})."
                            ),
                            matched_terms=leaked_terms[:8],
                            evidence_id=ev.evidence_id,
                        )
                    )

    # 2. Cross-domain contamination detector (catches foreign concepts across claims, description, section_1, AND components[*].role!)
    cross_domain_hits = 0
    for fpath, txt, is_claim in extended_domain_targets:
        low_txt = txt.lower()
        for dom, concepts in DOMAIN_CONCEPT_CLUSTERS.items():
            if dom in user_domains:
                continue
            foreign_matched: list[str] = []
            for term in concepts:
                if term in user_blob_low:
                    continue
                if len(term) <= 4 or " " not in term:
                    if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", low_txt):
                        foreign_matched.append(term)
                else:
                    if term in low_txt:
                        foreign_matched.append(term)
            if foreign_matched:
                # Require >=2 terms OR 1 ultra-specific anatomical/consumer-hardware/domain-locked term
                ultra_specific = {
                    "tympanic", "earbud", "ear canal", "kulak", "kulak zarı", "thermopile",
                    "usb charge port", "usb şarj", "acoustic aperture", "acoustic apertures",
                    "semen", "sputum", "feces", "blood pressure", "pulse wave", "arrhythmia",
                    "micro-crack", "split-brain", "leader election", "cuvette", "lab-on-chip",
                    "forklift", "lifepo4", "drip", "tensiometer", "speaker", "headset",
                    "sulama", "irrigation", "tansiyometre", "toprak nem", "robotik kol", "kavrayıcı",
                }
                if len(foreign_matched) >= 2 or any(t in ultra_specific for t in foreign_matched):
                    cross_domain_hits += 1
                    findings.append(
                        ContaminationFinding(
                            code="CROSS_DOMAIN_CONTAMINATION_DETECTED",
                            severity="CRITICAL" if is_claim else "ERROR",
                            field_path=fpath,
                            message=(
                                f"Foreign domain concepts ({dom}) absent from user disclosure "
                                f"appeared in {fpath}: {foreign_matched[:6]}."
                            ),
                            matched_terms=sorted(foreign_matched)[:8],
                        )
                    )

    # 3. TR/EN language mixing in claims, section_1, overview, working_mechanism, components[*].name/.role, and suggestions.
    # For cross-language drafting (source_language != out_lang), do NOT whitelist source-language words!
    # Preserves valid acronyms, SI units, numbers, and publication numbers.
    src_lang_is_same = (fact_registry is None) or (fact_registry.source_language == out_lang)
    cross_whitelist_toks = orig_user_toks if src_lang_is_same else set()
    cross_whitelist_blob = orig_user_blob_low if src_lang_is_same else ""

    lang_targets: list[tuple[str, str, bool, bool]] = [
        (fp, txt, is_c, False) for fp, txt, is_c in targets
    ]
    lang_targets.append(("section_1.title", str(s1.get("title") or ""), False, False))
    lang_targets.append(("section_1.technical_field", str(s1.get("technical_field") or ""), False, False))
    for idx, uf_txt in enumerate(s3.get("user_disclosed_features") or []):
        if isinstance(uf_txt, str):
            lang_targets.append((f"section_3.user_disclosed_features[{idx}]", uf_txt, False, True))
    for idx, comp in enumerate(s3.get("components") or []):
        if isinstance(comp, dict):
            lang_targets.append((f"section_3.components[{idx}].name", str(comp.get("name") or ""), False, True))
            lang_targets.append((f"section_3.components[{idx}].role", str(comp.get("role") or ""), False, True))
    for idx, ms in enumerate(s3.get("model_technical_suggestions") or []):
        lang_targets.append((f"section_3.model_technical_suggestions[{idx}]", str(ms or ""), False, False))

    # PAT-0800-D01-R09: Also audit Section 2 summaries/technical_problem (NEVER verbatim quotes!),
    # assumptions, and user questions for cross-language leaks, non-target script, and raw operators.
    s2 = draft_dict.get("section_2_background_and_problem") or {}
    if isinstance(s2.get("technical_problem"), str) and s2.get("technical_problem").strip():
        lang_targets.append(("section_2.technical_problem", str(s2["technical_problem"]), False, False))
    for r_idx, ref in enumerate(s2.get("prior_art_references") or []):
        if isinstance(ref, dict) and str(ref.get("summary") or "").strip():
            lang_targets.append((f"section_2.prior_art_references[{r_idx}].summary", str(ref["summary"]), False, False))
    for a_idx, a_txt in enumerate(draft_dict.get("assumptions_requiring_user_verification") or []):
        if isinstance(a_txt, str) and a_txt.strip():
            lang_targets.append((f"assumptions_requiring_user_verification[{a_idx}]", a_txt, False, False))
    for q_idx, q_txt in enumerate(draft_dict.get("missing_information_and_user_questions") or []):
        if isinstance(q_txt, str) and q_txt.strip():
            lang_targets.append((f"missing_information_and_user_questions[{q_idx}]", q_txt, False, False))

    lang_mix_count = 0
    for fpath, txt, is_claim, is_role in lang_targets:
        if not txt.strip():
            continue
        is_comp_name = fpath.endswith(".name") or "user_disclosed_features[" in fpath
        if out_lang == "tr":
            clause_hits = [
                m.group(0) for m in _EN_PATENT_CLAUSE_RE.finditer(txt)
                if m.group(0).lower() not in cross_whitelist_blob
            ]
            inf_hits = [
                m.group(0) for m in _EN_INFINITIVE_OR_PREP_ROLE_RE.finditer(txt)
                if m.group(0).lower() not in cross_whitelist_blob
            ]
            snake_hits = (
                [
                    m.group(0) for m in _SNAKE_CASE_ROLE_RE.finditer(txt)
                    if m.group(0).lower() not in cross_whitelist_blob
                ]
                if is_role else []
            )
            words = re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", txt)
            run = 0
            max_run = 0
            for w in words:
                wl = w.lower()
                if wl in _EN_PROSE_WORDS and wl not in cross_whitelist_toks and wl not in user_acronyms:
                    run += 1
                    max_run = max(max_run, run)
                else:
                    run = 0
            single_en_role = (
                is_role
                and len(words) == 1
                and words[0].lower() in _EN_SINGLE_ROLE_WORDS
                and words[0].lower() not in cross_whitelist_toks
                and words[0].lower() not in user_acronyms
            )
            leak_vocab = _EN_COMP_NOUN_LEAKS_IN_TR if is_comp_name else _EN_UNTRANSLATED_NOUNS_ANY_TR_FIELD
            en_comp_leaks = [
                w for w in words
                if w.lower() in leak_vocab
                and w.lower() not in cross_whitelist_toks
                and w.lower() not in user_acronyms
            ]
            triggered = (
                (bool(clause_hits) or bool(inf_hits) or bool(snake_hits) or single_en_role or bool(en_comp_leaks) or max_run >= 2)
                if is_role
                else (bool(clause_hits) or bool(inf_hits) or bool(en_comp_leaks) or max_run >= 4)
            )
            if triggered:
                lang_mix_count += 1
                matched = (clause_hits + inf_hits + snake_hits + en_comp_leaks)[:5]
                if single_en_role and not matched:
                    matched = [words[0]]
                findings.append(
                    ContaminationFinding(
                        code="TR_EN_LANGUAGE_MIXING",
                        severity="CRITICAL" if is_claim else "ERROR",
                        field_path=fpath,
                        message=(
                            f"English prose/component/role leaked into Turkish output "
                            f"(clauses={len(clause_hits)}, infinitives={len(inf_hits)}, "
                            f"snake_case={len(snake_hits)}, comp_leaks={en_comp_leaks}, max_en_run={max_run}, single_en_role={single_en_role})."
                        ),
                        matched_terms=matched,
                    )
                )
        elif out_lang == "en":
            tr_chars = sum(1 for ch in txt if ch in TURKISH_DIACRITICS)
            tr_phrase_hits = [m.group(0) for m in _TR_PHRASE_LEAKS_IN_EN_RE.finditer(txt)]
            tr_words = [
                w.lower()
                for w in re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", txt)
                if w.lower() in _TR_COMMON_WORDS and w.lower() not in cross_whitelist_toks
            ]
            # Strip acronyms/units containing diacritics like µm before checking non-ASCII Turkish letters
            # (Note: TURKISH_DIACRITICS are çğıöşüÇĞİÖŞÜ, none appear in SI units or acronyms!)
            triggered = bool(tr_phrase_hits) or (tr_chars >= 1) or (len(tr_words) >= (1 if is_role else 2))
            if triggered:
                lang_mix_count += 1
                findings.append(
                    ContaminationFinding(
                        code="TR_EN_LANGUAGE_MIXING",
                        severity="ERROR",
                        field_path=fpath,
                        message=(
                            f"Turkish prose/phrase/role leaked into English output "
                            f"(tr_diacritics={tr_chars}, tr_phrases={tr_phrase_hits[:4]}, tr_words={tr_words[:4]})."
                        ),
                        matched_terms=(tr_phrase_hits + tr_words)[:6],
                    )
                )

    # 4. Contradictory working mechanism / constraint checks (also supports UC-xx)
    contradiction_count = 0
    claims_blob_low = " ".join(txt.lower() for _, txt, is_c in targets if is_c)
    for neg_trigger, forbidden_pos, code in _CONSTRAINT_NEGATIONS:
        if neg_trigger in user_blob_low:
            # Make sure the claim isn't merely repeating the negation itself!
            if forbidden_pos in claims_blob_low and neg_trigger not in claims_blob_low:
                # Avoid false hit for "without X" phrased differently ("no X", "free of X", "X-free", "olmadan")
                safe_neg_forms = (
                    f"no {forbidden_pos}",
                    f"without {forbidden_pos}",
                    f"free of {forbidden_pos}",
                    f"non-{forbidden_pos}",
                    f"{forbidden_pos}-free",
                    f"{forbidden_pos} olmadan",
                    f"{forbidden_pos} kullanmadan",
                    f"{forbidden_pos} içermeyen",
                )
                if not any(sn in claims_blob_low for sn in safe_neg_forms):
                    contradiction_count += 1
                    findings.append(
                        ContaminationFinding(
                            code=code,
                            severity="ERROR",
                            field_path="section_4_draft_claims",
                            message=(
                                f"User explicitly constrained '{neg_trigger}', but claim references "
                                f"'{forbidden_pos}' without negation."
                            ),
                            matched_terms=[neg_trigger, forbidden_pos],
                        )
                    )

    # 5. Repetition loop detection (6+ word repeated phrases)
    rep_count = 0
    for fpath, txt, _ in targets:
        reps = _find_repeated_phrases(txt, min_words=6)
        if reps:
            rep_count += 1
            findings.append(
                ContaminationFinding(
                    code="REPETITIVE_SENTENCE_LOOP",
                    severity="WARNING",
                    field_path=fpath,
                    message=f"Repeated 6+ word phrase detected in output: '{reps[0]}'.",
                    matched_terms=reps,
                )
            )

    # 6. User disclosure feature coverage against Fact Registry (components, Turkish morphology-safe!)
    feature_cov_rate: Optional[float] = None
    unmentioned_claim_terms = 0
    if fact_registry is not None and fact_registry.component_features():
        all_claims_and_s3 = _fold_tr_ascii(
            claims_blob_low
            + " "
            + " ".join(str(c.get("name") or "") for c in (s3.get("components") or []) if isinstance(c, dict))
            + " "
            + str(s3.get("overview") or "")
        )
        covered = 0
        comp_feats = fact_registry.component_features()
        for cf in comp_feats:
            names_to_try = [cf.normalized_feature_name]
            if cf.translated_en_name:
                names_to_try.append(cf.translated_en_name.lower())
            tr_nm = getattr(cf, "translated_tr_name", None)
            if out_lang == "tr" and tr_nm:
                names_to_try.append(str(tr_nm).lower())
            hit = False
            for nm in names_to_try:
                nm_f = _fold_tr_ascii(nm)
                toks_f = [t for t in _tokens(nm_f) if len(t) >= 3]
                if nm_f and nm_f in all_claims_and_s3:
                    hit = True
                    break
                if toks_f and sum(1 for t in toks_f if (t[:4] if len(t) >= 4 else t) in all_claims_and_s3) >= max(1, (len(toks_f) + 1) // 2):
                    # Require at least one non-generic head/distinctive token if component has >=2 words
                    if len(toks_f) == 1 or any(
                        (t[:5] if len(t) >= 5 else t) in all_claims_and_s3
                        for t in toks_f if t not in {"sensor", "sensoru", "kontrol", "control", "modulu", "birimi"}
                    ):
                        hit = True
                        break
            if hit:
                covered += 1
        feature_cov_rate = round(covered / len(comp_feats), 4)

        # Check claim referenced_components absent from user registry OR Section 3
        s3_comps_low = {
            str(c.get("name") or "").strip().lower()
            for c in (s3.get("components") or [])
            if isinstance(c, dict) and str(c.get("name") or "").strip()
        }
        for c_obj in list(ind_claims) + list(dep_claims):
            if not isinstance(c_obj, dict):
                continue
            for rc in (c_obj.get("referenced_components") or []):
                rcl = str(rc).strip().lower()
                if rcl and s3_comps_low and rcl not in s3_comps_low:
                    unmentioned_claim_terms += 1

    # 7. Text completeness, non-target script & claim-to-claim mechanism contradiction (R05 GATE-3)
    script_comp_findings = check_text_completeness_and_script(draft_dict)
    findings.extend(script_comp_findings)
    mech_contra_findings = _check_claim_mechanism_contradiction(ind_claims, dep_claims)
    findings.extend(mech_contra_findings)
    contradiction_count += len(mech_contra_findings)

    # 8. Turkish non-word terminology corruptions & internal UF/UC/UR tag leaks (R07 Findings C & D, R09 unified ERROR)
    lang_quality_issues = 0
    if out_lang == "tr":
        for fpath, txt, _, _ in lang_targets:
            if not txt:
                continue
            words_tr = [w.replace("İ", "i").replace("I", "ı").lower() for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", txt)]
            bad_hits = sorted({w for w in words_tr if w in _TR_CORRUPTED_WORDS and w not in orig_user_toks})
            phrase_hits = sorted({
                m.group(0).replace("İ", "i").replace("I", "ı").lower()
                for m in _TR_CORRUPTED_PHRASES_RE.finditer(txt)
                if m.group(0).lower() not in orig_user_blob_low
            })
            all_bad = sorted(set(bad_hits + phrase_hits))
            if all_bad:
                lang_quality_issues += len(all_bad)
                findings.append(
                    ContaminationFinding(
                        code="TURKISH_TERMINOLOGY_CORRUPTION",
                        severity="ERROR",
                        field_path=fpath,
                        message=f"Corrupted Turkish word/morphology detected: {all_bad}.",
                        matched_terms=all_bad,
                    )
                )

    # Also check Section 2 / assumptions / questions for non-target script & raw operators
    extra_s2_targets = [
        (fp, txt) for fp, txt, _, _ in lang_targets
        if fp.startswith(("section_2.", "assumptions_requiring_user_verification", "missing_information_and_user_questions"))
    ]
    for fpath, txt in extra_s2_targets:
        m_ns = _NON_TARGET_SCRIPT_RE.search(txt or "")
        if m_ns:
            findings.append(
                ContaminationFinding(
                    code="NON_TARGET_SCRIPT_CONTAMINATION",
                    severity="ERROR",
                    field_path=fpath,
                    message=f"Unexpected non-target script characters detected: '{m_ns.group(0)}'.",
                    matched_terms=[m_ns.group(0)],
                )
            )
        op_hits_s2 = _INTERNAL_OPERATOR_LEAK_RE.findall(txt or "")
        if op_hits_s2:
            findings.append(
                ContaminationFinding(
                    code="INTERNAL_OPERATOR_LEAK",
                    severity="ERROR",
                    field_path=fpath,
                    message=f"Raw prompt/constraint operator token leaked into text: {op_hits_s2[:5]}.",
                    matched_terms=op_hits_s2[:5],
                )
            )

    internal_tag_leaks = 0
    for fpath, txt, _ in targets:
        t_hits = _INTERNAL_REG_TAG_RE.findall(txt or "")
        if t_hits:
            internal_tag_leaks += len(t_hits)
            findings.append(
                ContaminationFinding(
                    code="INTERNAL_REGISTRY_TAG_IN_PROSE",
                    severity="WARNING",
                    field_path=fpath,
                    message=f"Internal registry tag leaked into prose/claim text: {t_hits[:5]}.",
                    matched_terms=t_hits[:5],
                )
            )
        op_hits = _INTERNAL_OPERATOR_LEAK_RE.findall(txt or "")
        if op_hits:
            internal_tag_leaks += len(op_hits)
            findings.append(
                ContaminationFinding(
                    code="INTERNAL_OPERATOR_LEAK",
                    severity="ERROR",
                    field_path=fpath,
                    message=f"Raw prompt/constraint operator token leaked into prose/claim: {op_hits[:5]}.",
                    matched_terms=op_hits[:5],
                )
            )

    # Severe block triggers ONLY on concrete contamination/leakage/mixing in claims or cross-domain injection
    severe_claim_or_domain = any(
        f.severity == "CRITICAL"
        or f.code in {"CROSS_DOMAIN_CONTAMINATION_DETECTED", "PRIOR_ART_PHRASE_CONTAMINATION", "PRIOR_ART_TERM_LEAKAGE_IN_CLAIM"}
        for f in findings
    )

    return ContaminationAuditResult(
        findings=findings,
        cross_domain_contamination_detected=(cross_domain_hits > 0),
        prior_art_leakage_flags_count=prior_art_leak_count,
        language_mixing_flags_count=lang_mix_count,
        repetition_loop_flags_count=rep_count,
        contradiction_flags_count=contradiction_count,
        unmentioned_claim_terms_count=unmentioned_claim_terms,
        user_feature_coverage_rate=feature_cov_rate,
        severe_block_triggered=severe_claim_or_domain,
        language_quality_issues_count=lang_quality_issues,
        internal_tag_leaks_count=internal_tag_leaks,
    )


_MD_QUOTE_LINE_RE = re.compile(
    r'^\s*-\s+\*{1,2}(?:Original Verbatim Quote|Orijinal İngilizce Alıntı)(?:\s+`\[\d+:\d+\]`)?\*{0,2}:\*{0,2}\s+"([^"]*)"\s*$'
)
_MD_DISCLAIMER_START_RE = re.compile(r"^(?:LEGAL DISCLAIMER|HUKUKİ UYARI|YASAL UYARI)\s*:", re.IGNORECASE)
_MD_VER_SUMMARY_HEAD_RE = re.compile(r"^##\s+(?:Verification Summary|Doğrulama Özeti)\s*$", re.IGNORECASE)
_MD_VER_SUMMARY_LINE_RE = re.compile(
    r"^-\s+(?:\*\*(?:Status|Durum|Component Coverage|Bileşen Kapsaması)|\*Mechanical citation)"
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)\s]+\)")
_MD_BACKTICK_RE = re.compile(r"`[^`]*`")
_MD_SECTION_HEAD_RE = re.compile(r"^##\s+(.*)$")
_MD_SUBSECTION_HEAD_RE = re.compile(r"^###\s+(.*)$")
_MD_COMP_BULLET_RE = re.compile(r"^\s*-\s+\*\*([^*]+)\*\*\s*(?:\(`[^`]+`\))?\s*:\s*(.*)$")


def _locate_json_field_for_snippet(
    draft_dict: Optional[dict[str, Any]],
    token: str,
    *,
    section_hint: Optional[str] = None,
    subsection_hint: Optional[str] = None,
) -> Optional[str]:
    if not isinstance(draft_dict, dict) or not token:
        return None
    tok_low = token.lower()

    def _search_s1() -> Optional[str]:
        s1 = draft_dict.get("section_1_title_and_field") or {}
        for k in ("title", "technical_field"):
            if tok_low in str(s1.get(k) or "").lower():
                return f"section_1.{k}"
        return None

    def _search_s2() -> Optional[str]:
        s2 = draft_dict.get("section_2_background_and_problem") or {}
        if tok_low in str(s2.get("technical_problem") or "").lower():
            return "section_2.technical_problem"
        for idx, ref in enumerate(s2.get("prior_art_references") or []):
            if isinstance(ref, dict) and tok_low in str(ref.get("summary") or "").lower():
                return f"section_2.prior_art_references[{idx}].summary"
        for idx, lim in enumerate(s2.get("prior_art_limitations") or []):
            if isinstance(lim, dict) and tok_low in str(lim.get("statement") or "").lower():
                return f"section_2.prior_art_limitations[{idx}].statement"
        return None

    def _search_s3() -> Optional[str]:
        s3 = draft_dict.get("section_3_detailed_description") or {}
        sub_l = (subsection_hint or "").lower()
        if "bileşen" in sub_l or "component" in sub_l:
            for idx, comp in enumerate(s3.get("components") or []):
                if isinstance(comp, dict):
                    if tok_low in str(comp.get("name") or "").lower():
                        return f"section_3.components[{idx}].name"
                    if tok_low in str(comp.get("role") or "").lower():
                        return f"section_3.components[{idx}].role"
        for k in ("overview", "working_mechanism"):
            if tok_low in str(s3.get(k) or "").lower():
                return f"section_3.{k}"
        for idx, uf in enumerate(s3.get("user_disclosed_features") or []):
            if isinstance(uf, str) and tok_low in uf.lower():
                return f"section_3.user_disclosed_features[{idx}]"
        for idx, comp in enumerate(s3.get("components") or []):
            if isinstance(comp, dict):
                if tok_low in str(comp.get("name") or "").lower():
                    return f"section_3.components[{idx}].name"
                if tok_low in str(comp.get("role") or "").lower():
                    return f"section_3.components[{idx}].role"
        for idx, ms in enumerate(s3.get("model_technical_suggestions") or []):
            if isinstance(ms, str) and tok_low in ms.lower():
                return f"section_3.model_technical_suggestions[{idx}]"
        return None

    def _search_s4() -> Optional[str]:
        s4 = draft_dict.get("section_4_draft_claims") or {}
        for ic in (s4.get("independent_claims") or []):
            if isinstance(ic, dict) and tok_low in str(ic.get("claim_text") or "").lower():
                return f"section_4.independent_claims[claim={ic.get('claim_number')}]"
        for dc in (s4.get("dependent_claims") or []):
            if isinstance(dc, dict) and tok_low in str(dc.get("claim_text") or "").lower():
                return f"section_4.dependent_claims[claim={dc.get('claim_number')}]"
        return None

    def _search_assump() -> Optional[str]:
        for idx, val in enumerate(draft_dict.get("assumptions_requiring_user_verification") or []):
            if isinstance(val, str) and tok_low in val.lower():
                return f"assumptions_requiring_user_verification[{idx}]"
        return None

    def _search_missing() -> Optional[str]:
        for idx, val in enumerate(draft_dict.get("missing_information_and_user_questions") or []):
            if isinstance(val, str) and tok_low in val.lower():
                return f"missing_information_and_user_questions[{idx}]"
        return None

    search_map = {
        "section_1": _search_s1,
        "section_2": _search_s2,
        "section_3": _search_s3,
        "section_4": _search_s4,
        "assumptions": _search_assump,
        "missing_information": _search_missing,
    }
    if section_hint in search_map:
        hit = search_map[section_hint]()
        if hit is not None:
            return hit
    for fn in search_map.values():
        hit = fn()
        if hit is not None:
            return hit
    return None


def _find_footer_disclaimer_start(lines: list[str]) -> Optional[int]:
    """
    Identify the legal disclaimer footer ONLY at the FINAL '---' line whose next non-empty
    line begins with LEGAL DISCLAIMER / HUKUKİ UYARI / YASAL UYARI and has zero subsequent
    `## ` section headings. Earlier '---' separators inside Sections 1–4 are ignored.
    """
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].strip() == "---":
            # Ensure no `## ` headings follow this line
            if any(_MD_SECTION_HEAD_RE.match(ln.strip()) for ln in lines[idx + 1 :]):
                continue
            next_nonempty = next((ln.strip() for ln in lines[idx + 1 :] if ln.strip()), "")
            if _MD_DISCLAIMER_START_RE.match(next_nonempty):
                return idx
    # Standalone disclaimer without preceding '---' on the last non-empty lines
    if lines:
        for idx in range(len(lines) - 1, max(-1, len(lines) - 6), -1):
            st = lines[idx].strip()
            if _MD_DISCLAIMER_START_RE.match(st):
                if not any(_MD_SECTION_HEAD_RE.match(ln.strip()) for ln in lines[idx + 1 :]):
                    return idx
    return None


def _section_label_for_heading(heading: str) -> str:
    h = heading.strip().lower()
    if h.startswith("1."):
        return "section_1"
    if h.startswith("2."):
        return "section_2"
    if h.startswith("3."):
        return "section_3"
    if h.startswith("4."):
        return "section_4"
    if h.startswith("d."):
        return "assumptions"
    if h.startswith("e."):
        return "missing_information"
    if "verification summary" in h or "doğrulama özeti" in h:
        return "verification_summary"
    return "body"


def _scrub_md_inline_metadata(line: str) -> str:
    # Keep link label text, drop URL; strip backtick code spans (e.g. `PATENT_DRAFT_SCHEMA_V1`, `US2017...`, `USER_DISCLOSED`)
    s = _MD_LINK_RE.sub(r"\1", line)
    s = _MD_BACKTICK_RE.sub(" ", s)
    return s


def audit_rendered_markdown(
    md_text: str,
    *,
    output_language: str,
    allowed_quotes: Optional[list[str]] = None,
    draft_dict: Optional[dict[str, Any]] = None,
) -> list[ContaminationFinding]:
    """
    Structurally audit the FINAL rendered Markdown delivered to users:
    - NEVER stops at the first '---' line (only strips the validated final disclaimer footer).
    - Isolates verbatim quotes ONLY on structural quote lines inside Section 2 (or standalone
      minimal snippets with no Section 3/4 heading above them), masking ONLY the quote payload.
    - Isolates Verification Summary ONLY inside its real `## ` block and ONLY for rendered
      summary bullet lines; always resumes scanning if another `## ` heading follows.
    - Scans warning banners (`> **WARNING...**` / `> **UYARI...**`) for output-language parity.
    - Emits traceable `field_path` values mapped back to JSON fields when `draft_dict` is given.
    """
    del allowed_quotes  # Never globally replace quote substrings across unrelated sections!
    findings: list[ContaminationFinding] = []
    if not md_text:
        return findings

    lines = md_text.splitlines()
    footer_idx = _find_footer_disclaimer_start(lines)
    active_lines = lines[:footer_idx] if footer_idx is not None else lines

    cur_section = "header"
    cur_subsection = ""
    in_ver_summary = False
    seen_sections: set[str] = set()
    seen_dedup: set[tuple[str, str, tuple[str, ...]]] = set()

    def _emit(code: str, severity: str, md_loc: str, message: str, matched: list[str]) -> None:
        mapped = (
            _locate_json_field_for_snippet(
                draft_dict,
                matched[0],
                section_hint=cur_section,
                subsection_hint=cur_subsection,
            )
            if (draft_dict and matched)
            else None
        )
        fp = f"rendered_markdown::{mapped}" if mapped else f"rendered_markdown::{md_loc}"
        key = (code, fp, tuple(matched[:5]))
        if key in seen_dedup:
            return
        seen_dedup.add(key)
        findings.append(
            ContaminationFinding(
                code=code,
                severity=severity,
                field_path=fp,
                message=message,
                matched_terms=matched[:6],
            )
        )

    for line_no, raw_line in enumerate(active_lines, start=1):
        st = raw_line.strip()
        if not st or st == "---":
            continue

        m_sec = _MD_SECTION_HEAD_RE.match(st)
        if m_sec:
            cur_section = _section_label_for_heading(m_sec.group(1))
            seen_sections.add(cur_section)
            cur_subsection = ""
            in_ver_summary = bool(_MD_VER_SUMMARY_HEAD_RE.match(st))
            continue

        m_sub = _MD_SUBSECTION_HEAD_RE.match(st)
        if m_sub:
            cur_subsection = m_sub.group(1).strip().lower()
            continue

        # Verification summary isolation: ONLY skip actual rendered summary metric bullets
        if in_ver_summary:
            if _MD_VER_SUMMARY_LINE_RE.match(st):
                continue
            # Non-summary prose accidentally placed under Verification Summary IS scanned!

        # Verbatim quote isolation: ONLY on structural quote lines in Section 2 (or standalone snippet before Sec 3/4)
        m_q = _MD_QUOTE_LINE_RE.match(raw_line)
        if m_q and (cur_section == "section_2" or (cur_section == "header" and "section_3" not in seen_sections and "section_4" not in seen_sections)):
            continue

        md_loc = "warning_banner" if (cur_section == "header" and st.startswith(">")) else cur_section
        cleaned_line = _scrub_md_inline_metadata(raw_line)

        tag_hits = _INTERNAL_REG_TAG_RE.findall(cleaned_line)
        if tag_hits:
            _emit(
                "INTERNAL_REGISTRY_TAG_IN_MD",
                "ERROR",
                md_loc,
                f"Internal registry tag appeared in final Markdown (line {line_no}): {tag_hits[:5]}.",
                tag_hits[:5],
            )

        op_hits = _INTERNAL_OPERATOR_LEAK_RE.findall(cleaned_line)
        if op_hits:
            _emit(
                "INTERNAL_OPERATOR_LEAK",
                "ERROR",
                md_loc,
                f"Raw prompt operator leaked into final Markdown (line {line_no}): {op_hits[:5]}.",
                op_hits[:5],
            )

        ns_m = _NON_TARGET_SCRIPT_RE.search(cleaned_line)
        if ns_m:
            _emit(
                "NON_TARGET_SCRIPT_CONTAMINATION",
                "ERROR",
                md_loc,
                f"Non-target script characters appeared in final Markdown (line {line_no}): '{ns_m.group(0)}'.",
                [ns_m.group(0)],
            )

        if output_language == "en":
            tr_hits = [m.group(0) for m in _TR_PHRASE_LEAKS_IN_EN_RE.finditer(cleaned_line)]
            tr_chars = [ch for ch in cleaned_line if ch in TURKISH_DIACRITICS]
            if tr_hits or tr_chars:
                matched = tr_hits[:5] if tr_hits else ["".join(tr_chars[:4])]
                _emit(
                    "TR_EN_LANGUAGE_MIXING",
                    "ERROR",
                    md_loc,
                    f"Turkish phrase/characters leaked into English Markdown (line {line_no}, phrases={tr_hits[:5]}, diacritics={len(tr_chars)}).",
                    matched,
                )
        elif output_language == "tr":
            # Skip static bilingual metadata label lines like "**Mod:** `RAG` | ..."
            if st.startswith(("**Mod:**", "# ")):
                words_check = cleaned_line
            else:
                words_check = cleaned_line
            words_tr = [
                w.replace("İ", "i").replace("I", "ı").lower()
                for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", words_check)
            ]
            bad_tr = sorted({w for w in words_tr if w in _TR_CORRUPTED_WORDS})
            bad_tr_phrases = sorted({
                m.group(0).replace("İ", "i").replace("I", "ı").lower()
                for m in _TR_CORRUPTED_PHRASES_RE.finditer(cleaned_line)
            })
            all_bad_md = sorted(set(bad_tr + bad_tr_phrases))
            if all_bad_md:
                _emit(
                    "TURKISH_TERMINOLOGY_CORRUPTION",
                    "ERROR",
                    md_loc,
                    f"Corrupted Turkish word/morphology in final Markdown (line {line_no}): {all_bad_md}.",
                    all_bad_md,
                )
            en_any_leaks = sorted({
                w for w in re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", cleaned_line)
                if w.lower() in _EN_UNTRANSLATED_NOUNS_ANY_TR_FIELD
            })
            if en_any_leaks:
                _emit(
                    "TR_EN_LANGUAGE_MIXING",
                    "ERROR",
                    md_loc,
                    f"Untranslated English noun leaked into Turkish Markdown (line {line_no}): {en_any_leaks}.",
                    en_any_leaks,
                )
            # Check English patent/infinitive clauses in Turkish prose (never inside structural quote lines above!)
            clause_hits = [m.group(0) for m in _EN_PATENT_CLAUSE_RE.finditer(cleaned_line)]
            inf_hits = [m.group(0) for m in _EN_INFINITIVE_OR_PREP_ROLE_RE.finditer(cleaned_line)]
            if clause_hits or inf_hits:
                _emit(
                    "TR_EN_LANGUAGE_MIXING",
                    "ERROR",
                    md_loc,
                    f"English clause/phrase leaked into Turkish Markdown (line {line_no}): {(clause_hits + inf_hits)[:5]}.",
                    (clause_hits + inf_hits)[:5],
                )
            # Check English component nouns leaked inside Component bullets (`### Bileşenler`)
            if cur_section == "section_3" and "bileşen" in cur_subsection:
                mc = _MD_COMP_BULLET_RE.match(raw_line)
                if mc:
                    comp_name = mc.group(1)
                    en_nouns = [
                        w for w in re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", comp_name)
                        if w.lower() in _EN_COMP_NOUN_LEAKS_IN_TR
                    ]
                    if en_nouns:
                        _emit(
                            "TR_EN_LANGUAGE_MIXING",
                            "ERROR",
                            md_loc,
                            f"English component noun leaked into Turkish component name (line {line_no}): {en_nouns}.",
                            en_nouns,
                        )

    return findings
