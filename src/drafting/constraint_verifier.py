"""Structured Technical Constraint (UC-xx) Parser & Local-Clause Verifier (PAT-0800-D01-R04 GATE-1).

Remediates ChatGPT Findings B & C:
- Replaces global bag-of-substring constraint checks with structured per-constraint parsing:
  `uc_id`, `linked_uf_id`, `component_or_entity`, `physical_quantity`, `operator`,
  `numeric_value`, `numeric_value_upper`, `unit`, `negation_polarity`, `qualifier_scope`,
  `condition_clause`, `original_user_text`, `verified_translation`.
- Distinguishes exact numeric boundaries (`45 kPa != 145 kPa`), case-sensitive SI unit scales
  (`8 mW != 8 W`, `10 mm != 10 m`, `50 ms != 50 s`), operator polarity inversions
  (`45 kPa altında != üzerinde`, `50 ms içinde != sonrasında`, `en az 10 mm != en fazla 10 mm`),
  negation polarity (`batarya olmadan != batarya ile`), and qualifier scopes
  (`harici kablo olmadan != herhangi bir kablo olmadan`).
- Enforces local clause/sentence window binding so numbers/negations on unrelated Component B
  cannot satisfy Component A's `UC-xx`.
- Tolerates valid Turkish morphological inflections (`altında/altına/altındaki`,
  `üzerinde/üzerine/üzerindeki`, `içinde/içerisinde`, `gerektirmeden/kullanmadan/olmadan`),
  Unicode NFC, Turkish `İ/ı` casing, and TR<->EN bilingual paraphrases.
- DISCLAIMER: Rule-based structured check (`NOT_COMPLETE_SEMANTIC_VERIFICATION`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Optional
import unicodedata

CONSTRAINT_VERIFICATION_DISCLAIMER = (
    "STRUCTURED_RULE_BASED_CONSTRAINT_CHECK_NOT_COMPLETE_SEMANTIC_VERIFICATION: "
    "Verifies structured numeric boundaries, SI units, operator polarity, local clause "
    "entity binding, negation polarity, and qualifier scope; does NOT constitute "
    "complete formal semantic or legal patent claim verification."
)

# Case-sensitive SI/engineering unit token alternation (longest first)
_UNITS_ORDERED = (
    "kWh", "mAh", "GHz", "MHz", "kHz", "kPa", "MPa", "dBm", "ppm", "ppb",
    "mV", "kV", "mA", "mW", "kW", "MW", "Wh", "Ah", "Hz", "nm", "µm", "um",
    "µL", "uL", "mL", "mm", "cm", "km", "ms", "ns", "µs", "us", "°C", "dB",
    "bar", "Pa", "N", "V", "A", "W", "m", "L", "s", "g", "kg", "%",
)
_UNIT_ALT = "|".join(re.escape(u) for u in _UNITS_ORDERED)

# Physical quantity mapping keyed by exact unit symbol
_UNIT_TO_QUANTITY: dict[str, str] = {
    "kPa": "pressure", "MPa": "pressure", "Pa": "pressure", "bar": "pressure",
    "ms": "time", "ns": "time", "µs": "time", "us": "time", "s": "time",
    "mm": "length", "cm": "length", "m": "length", "km": "length",
    "mW": "power", "W": "power", "kW": "power", "MW": "power",
    "mV": "voltage", "V": "voltage", "kV": "voltage",
    "mA": "current", "A": "current",
    "mAh": "charge_capacity", "Ah": "charge_capacity",
    "Wh": "energy", "kWh": "energy",
    "Hz": "frequency", "kHz": "frequency", "MHz": "frequency", "GHz": "frequency",
    "nm": "wavelength", "µm": "wavelength", "um": "wavelength",
    "µL": "volume", "uL": "volume", "mL": "volume", "L": "volume",
    "°C": "temperature",
    "%": "percentage",
    "N": "force",
    "ppm": "concentration", "ppb": "concentration",
    "dBm": "signal_power", "dB": "ratio_db",
    "g": "mass", "kg": "mass",
}

_UNIT_CANON: dict[str, str] = {
    "um": "µm",
    "us": "µs",
    "ul": "µL",
    "uL": "µL",
    "percent": "%",
    "yüzde": "%",
    "yuzde": "%",
    "hz": "Hz",
    "khz": "kHz",
    "mhz": "MHz",
    "ghz": "GHz",
    "kpa": "kPa",
    "mpa": "MPa",
    "pa": "Pa",
    "mw": "mW",
    "kw": "kW",
    "mv": "mV",
    "kv": "kV",
    "ma": "mA",
    "mah": "mAh",
    "ah": "Ah",
    "wh": "Wh",
    "kwh": "kWh",
    "dbm": "dBm",
    "db": "dB",
    "ml": "mL",
    "°c": "°C",
}

# Operator synonyms (bilingual TR/EN, NFC normalized, lowercase)
_OP_POSITIVE_CUES: dict[str, tuple[str, ...]] = {
    "LT": (
        "altında", "altına", "altındaki", "altinda", "altina", "aşağısında", "aşağısına",
        "daha düşük", "daha az", "düşük", "düşerse", "düştüğünde", "indiğinde",
        "below", "under", "less than", "lower than", "drops below", "falls below",
        "sub-", "<",
    ),
    "GT": (
        "üzerinde", "üzerine", "üzerindeki", "uzerinde", "uzerine", "üstünde", "üstüne",
        "ustunde", "daha yüksek", "daha fazla", "aştığında", "aşıldığında", "çıktığında",
        "yukarısında", "above", "over", "greater than", "higher than", "exceeding",
        "exceeds", "exceed", ">",
    ),
    "WITHIN": (
        "içinde", "içerisinde", "içindeki", "icinde", "icerisinde", "zarfında", "süresince",
        "en geç", "en fazla", "kadar", "within", "in under", "inside", "less than", "up to",
        "at most", "<=",
    ),
    "GE": (
        "en az", "asgari", "minimum", "min", "ve üzeri", "ve daha fazla", "altında olmayan",
        "at least", "no less than", "minimum of", ">=",
    ),
    "LE": (
        "en fazla", "azami", "maksimum", "max", "en çok", "en cok", "üzerinde olmayan",
        "at most", "no more than", "maximum of", "up to", "<=",
    ),
}

_OP_INVERTED_CUES: dict[str, tuple[str, ...]] = {
    "LT": (
        "üzerinde", "üzerine", "üzerindeki", "uzerinde", "uzerine", "üstünde", "üstüne",
        "aştığında", "aşıldığında", "çıktığında", "daha yüksek", "daha fazla",
        "above", "over", "greater than", "higher than", "exceeding", "exceeds", ">",
    ),
    "GT": (
        "altında", "altına", "altındaki", "altinda", "altina", "aşağısında", "aşağısına",
        "daha düşük", "daha az", "düştüğünde", "indiğinde",
        "below", "under", "less than", "lower than", "drops below", "falls below", "<",
    ),
    "WITHIN": (
        "sonrasında", "sonra", "geçtikten sonra", "aşan sürede", "üzerinde", "üzerine",
        "uzerinde", "after", "beyond", "later than", "exceeding", "exceeds", "more than",
    ),
    "GE": (
        "en fazla", "azami", "maksimum", "en çok", "en cok", "altında", "altına",
        "at most", "no more than", "maximum of", "less than", "below", "under", "<=",
    ),
    "LE": (
        "en az", "asgari", "minimum", "üzerinde", "üzerine", "aşan",
        "at least", "no less than", "minimum of", "greater than", "more than", "above", "over", ">=",
    ),
}

# Negation cues (bilingual TR/EN — includes semantic elimination/avoidance phrasing such as R07F-S07-EN!)
_NEG_CUES: tuple[str, ...] = (
    "olmadan", "kullanmadan", "kullanılmadan", "gerektirmeden", "gerektirmeyen",
    "içermeyen", "icermeyen", "bulundurmayan", "saklamadan", "barındırmayan",
    "olmayan", "haricinde", "hariç", "yerine", "yoktur", "yok",
    "ortadan kaldırır", "ortadan kaldıran", "ortadan kaldirir", "ortadan kaldiran",
    "gerek bırakmaz", "gerek duymaz", "gerek duymadan", "ihtiyacını giderir", "kaçınır", "kacinir",
    "without", "free of", "free from", "free", "excluding", "omitting", "does not use",
    "does not require", "does not store", "does not contain", "non-", "no ",
    "eliminates the need for", "eliminating the need for", "eliminates", "eliminating", "eliminate",
    "obviates", "obviating", "avoids", "avoiding", "removes the need for", "dispenses with", "no need for",
)

_POS_WITHOUT_NEG_CUES: tuple[str, ...] = (
    "ile", "içeren", "iceren", "kullanarak", "kullanan", "beslenen", "sahip", "barındıran",
    "with", "powered by", "using", "having", "including", "containing", "equipped with",
)

# Qualifier adjectives distinguishing scoped negations (e.g. "harici kablo olmadan" != "herhangi bir kablo olmadan")
_QUALIFIER_MAP: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("harici",), ("harici", "external", "dış", "dis")),
    (("external",), ("external", "harici", "dış", "dis")),
    (("gömülü şebeke", "gomulu sebeke"), ("gömülü", "gomulu", "şebeke", "sebeke", "buried", "mains")),
    (("buried mains",), ("buried", "mains", "gömülü", "şebeke")),
    (("buried power",), ("buried", "power", "gömülü", "şebeke", "kablo")),
    (("ikincil mekanik",), ("ikincil", "mekanik", "secondary", "mechanical")),
    (("secondary mechanical",), ("secondary", "mechanical", "ikincil", "mekanik")),
    (("iletken",), ("iletken", "conductive")),
    (("conductive",), ("conductive", "iletken")),
    (("yapışkan", "yapiskan"), ("yapışkan", "yapiskan", "adhesive")),
    (("adhesive",), ("adhesive", "yapışkan", "yapiskan")),
    (("düz metin", "duz metin"), ("düz metin", "duz metin", "plaintext", "şifresiz", "acik")),
    (("plaintext",), ("plaintext", "düz metin", "duz metin", "şifresiz")),
    (("manuel",), ("manuel", "manual", "elle")),
    (("manual",), ("manual", "manuel", "elle")),
)

_OVERBROAD_TERMS: tuple[str, ...] = (
    "herhangi bir", "hiçbir", "hicbir", "tüm", "bütün", "tamamen",
    "any ", "all ", "no cable", "no cables", "no power", "completely free of any",
)

_NON_ENTITY_NOISE = frozenset({
    "ve", "ile", "bir", "bu", "şu", "olan", "için", "olmadan", "kullanmadan",
    "gerektirmeden", "gerektirmeyen", "içermeyen", "bulundurmayan", "saklamadan",
    "altında", "altına", "üzerinde", "üzerine", "içinde", "içerisinde", "arasında",
    "en", "az", "fazla", "çok", "cok", "sonra", "sonrasında", "kadar", "herhangi",
    "the", "and", "for", "with", "from", "without", "free", "below", "under", "above",
    "over", "within", "between", "least", "most", "after", "when", "upon", "into",
    "that", "this", "during", "while", "before", "not", "does", "use", "using", "storing",
    "store", "require", "requiring", "contain", "containing", "external", "harici",
    "gömülü", "şebeke", "ikincil", "mekanik", "iletken", "manuel", "manual", "buried",
    "mains", "secondary", "mechanical", "conductive", "plaintext", "düz", "metin",
    "drops", "falls", "exceeds", "exceeding", "düştüğünde", "aşıldığında", "algılandığında",
})


def normalize_unicode_text(text: str, lang: str = "tr") -> str:
    """Apply Unicode NFC normalization preserving case for SI unit matching."""
    return unicodedata.normalize("NFC", str(text or ""))


def tr_lower(text: str, lang: str = "tr") -> str:
    """Turkish-aware lowercase conversion handling `İ->i` and `I->ı` cleanly."""
    s = normalize_unicode_text(text, lang)
    if lang == "tr":
        s = s.replace("İ", "i").replace("I", "ı")
    return s.lower()


def _fold_tr_ascii(text: str) -> str:
    """Fold Turkish diacritics strictly for fuzzy morphological matching (never for SI units)."""
    s = tr_lower(text, "tr")
    return (
        s.replace("ı", "i").replace("ğ", "g").replace("ü", "u")
        .replace("ş", "s").replace("ö", "o").replace("ç", "c")
    )


def _normalize_num_str(raw: str) -> tuple[float, str]:
    cleaned = raw.strip().replace(",", ".")
    return float(cleaned), cleaned


def _canon_unit(raw_unit: str) -> str:
    """Preserve SI prefix case (e.g. `mW` stays `mW`, `W` stays `W`, `kPa` stays `kPa`)."""
    u = raw_unit.strip()
    if u in _UNIT_TO_QUANTITY:
        return u
    low = u.lower()
    if low in _UNIT_CANON:
        return _UNIT_CANON[low]
    return u


# Incompatible physical sub-quantities sharing the same SI unit (e.g. kPa: soil moisture tension != atmospheric pressure)
_SUB_QUANTITY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("soil_moisture_tension", (
        "toprak nem", "toprak emiş", "toprak emis", "su gerilim", "nem gerilim",
        "tansiyometr", "tensiometer", "soil moisture", "soil suction", "matric",
        "root-zone moisture", "nem ölçüm", "nem olcum",
    )),
    ("atmospheric_pressure", (
        "atmosfer basınc", "atmosfer basinc", "barometrik", "hava basınc", "hava basinc",
        "atmospheric pressure", "barometric pressure", "ambient pressure", "air pressure",
    )),
    ("contact_pressure", (
        "temas basınc", "temas basinc", "parmak temas", "contact pressure", "finger contact",
    )),
    ("hydraulic_pressure", (
        "hidrolik basınc", "hidrolik basinc", "hat basınc", "hat basinc", "boru basınc",
        "boru basinc", "hydraulic pressure", "line pressure", "fluid pressure", "manifold pressure",
    )),
)

_INCOMPATIBLE_QUANTITIES: dict[str, frozenset[str]] = {
    "soil_moisture_tension": frozenset({"atmospheric_pressure", "contact_pressure", "hydraulic_pressure"}),
    "atmospheric_pressure": frozenset({"soil_moisture_tension", "contact_pressure", "hydraulic_pressure"}),
    "contact_pressure": frozenset({"soil_moisture_tension", "atmospheric_pressure", "hydraulic_pressure"}),
    "hydraulic_pressure": frozenset({"soil_moisture_tension", "atmospheric_pressure", "contact_pressure"}),
}


def _detect_specific_sub_quantity(local_ctx_low: str) -> Optional[str]:
    """
    Detect fine-grained measured quantity in tight local context (folded TR ASCII + EN).
    Returns `None` (neutral fallback) if the SAME tight window mentions two incompatible
    sub-quantities (e.g. 'pair soil moisture sensor and barometric sensor below 45 kPa').
    """
    f = _fold_tr_ascii(local_ctx_low)
    matched: list[str] = []
    for q_name, cues in _SUB_QUANTITY_CUES:
        for cue in cues:
            if _fold_tr_ascii(cue) in f:
                matched.append(q_name)
                break
    # Handle bare Turkish "nem" / "nemi" / "neminin" when NOT paired with atmospheric/barometric words
    if "soil_moisture_tension" not in matched and re.search(r"\bnem(?:i|in|inin|e|de|den)?\b", f) and not any(
        k in f for k in ("atmosfer", "barometr", "hava basinc")
    ):
        matched.append("soil_moisture_tension")
    if len(matched) == 1:
        return matched[0]
    return None


def _infer_quantity(unit: Optional[str], context_low: str, operator: str) -> str:
    if operator == "NEGATION":
        return "absence"
    cu = _canon_unit(unit) if unit else None
    # PAT-0800-D01-R05 GATE-1/3: Check explicit fine-grained sub-quantity in local context
    # ONLY for pressure units (kPa/MPa/Pa/bar) or unitless clauses, so e.g. "12 mm rainfall"
    # in the same sentence as "soil moisture" stays "length" and never collides with soil_moisture_tension!
    if cu is None or cu in {"kPa", "MPa", "Pa", "bar"}:
        sub_q = _detect_specific_sub_quantity(context_low)
        if sub_q is not None:
            return sub_q
    if cu and cu in _UNIT_TO_QUANTITY:
        return _UNIT_TO_QUANTITY[cu]
    if any(k in context_low for k in ("basınç", "basinc", "pressure")):
        return "pressure"
    if any(k in context_low for k in ("sıcaklık", "sicaklik", "temperature")):
        return "temperature"
    if any(k in context_low for k in ("güç", "guc", "power")):
        return "power"
    if any(k in context_low for k in ("süre", "sure", "gecikme", "latency", "time", "duration")):
        return "time"
    if any(k in context_low for k in ("tork", "kuvvet", "torque", "force")):
        return "force"
    return "general"


def _quantity_entity_group(physical_quantity: str, entity: str) -> str:
    """
    Stable dedup group key:
    - Fine-grained incompatible quantities (`soil_moisture_tension` vs `atmospheric_pressure` vs
      `contact_pressure` vs `hydraulic_pressure`) keep their distinct quantity label so they
      are NEVER merged even if they share `(op, val, unit)`!
    - General compatible quantities (`time`, `length`, `temperature`, `percentage`, `force`, etc.)
      collapse onto `physical_quantity` so restating the same threshold across `proposed_solution`
      and `working_steps` does NOT create duplicate `UC-xx` entries.
    """
    if physical_quantity in _INCOMPATIBLE_QUANTITIES:
        return physical_quantity
    return physical_quantity or _fold_tr_ascii(entity or "")[:24]


@dataclass
class StructuredTechnicalConstraint:
    """Structured UC-xx constraint carrying all 11 required semantic-proxy attributes."""

    uc_id: str
    linked_uf_id: Optional[str]
    component_or_entity: str
    physical_quantity: str
    operator: str  # LT | LE | GT | GE | BETWEEN | WITHIN | NEGATION | CONDITIONAL
    numeric_value: Optional[float]
    unit: Optional[str]
    negation_polarity: str  # ABSENCE | PRESENCE | NONE
    condition_clause: Optional[str]
    original_user_text: str
    verified_translation: Optional[str] = None
    verified_translation_tr: Optional[str] = None
    numeric_value_upper: Optional[float] = None
    numeric_raw: Optional[str] = None
    qualifier_scope: Optional[str] = None
    is_critical: bool = True
    source_field: str = ""
    original_text_span: dict[str, int] = field(default_factory=dict)
    allowed_uf_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_prompt_summary(self) -> str:
        bits = [f"[{self.uc_id}]"]
        if self.linked_uf_id:
            bits.append(f"({self.linked_uf_id}: {self.component_or_entity})")
        elif self.component_or_entity:
            bits.append(f"({self.component_or_entity})")
        if self.operator == "BETWEEN" and self.numeric_value is not None and self.numeric_value_upper is not None:
            u = f" {self.unit}" if self.unit else ""
            bits.append(f"BETWEEN {self.numeric_raw or self.numeric_value}{u}..{self.numeric_value_upper}{u}")
        elif self.numeric_value is not None:
            u = f" {self.unit}" if self.unit else ""
            bits.append(f"{self.operator} {self.numeric_raw or self.numeric_value}{u}")
        elif self.operator == "NEGATION":
            q = f"{self.qualifier_scope} " if self.qualifier_scope else ""
            bits.append(f"WITHOUT {q}{self.component_or_entity}")
        else:
            bits.append(self.operator)
        bits.append(f'raw="{self.original_user_text}"')
        if self.verified_translation and self.verified_translation != self.original_user_text:
            bits.append(f'en="{self.verified_translation}"')
        return " ".join(bits)


@dataclass
class ConstraintCheckDetail:
    """Audit result for a single structured UC-xx constraint check."""

    uc_id: str
    status: str  # PRESERVED | MISSING | INVERTED | CONTRADICTED | UNIT_MISMATCH | ENTITY_MISMATCH | QUALIFIER_MISMATCH
    preserved: bool
    operator: str
    component_or_entity: str
    matched_clause: Optional[str] = None
    reason: str = ""
    issue_code: Optional[str] = None
    linked_uf_id: Optional[str] = None
    source_field: str = ""
    original_user_text: str = ""
    affected_field_path: str = "section_4.independent_claims[claim=1]"
    affected_claim_number: Optional[int] = None
    positive_evidence: list[dict[str, Any]] = field(default_factory=list)
    negative_evidence: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConstraintVerificationSummary:
    """Aggregate structured UC-xx verification summary (NOT complete semantic verification)."""

    total: int
    preserved: int
    rate: Optional[float]
    details: list[ConstraintCheckDetail] = field(default_factory=list)
    disclaimer: str = CONSTRAINT_VERIFICATION_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "preserved": self.preserved,
            "rate": self.rate,
            "details": [d.to_dict() for d in self.details],
            "disclaimer": self.disclaimer,
        }


def _split_clauses(text: str) -> list[tuple[str, int, int]]:
    """Split text into sentences/clauses while keeping exact character offsets."""
    txt = normalize_unicode_text(text)
    if not txt.strip():
        return []
    out: list[tuple[str, int, int]] = []
    # Split on sentence punctuation (not decimal dots between digits!), semicolons, newlines
    for m in re.finditer(r"(?:[^.;!\n?]|(?<=\d)\.(?=\d))+", txt):
        seg = m.group(0).strip()
        if len(seg) >= 3:
            lead = len(m.group(0)) - len(m.group(0).lstrip())
            st = m.start() + lead
            out.append((seg, st, st + len(seg)))
    return out or [(txt, 0, len(txt))]


def _detect_qualifier(text_low: str) -> Optional[str]:
    for trig_tuple, _ in _QUALIFIER_MAP:
        for tg in trig_tuple:
            if tg in text_low:
                return tg
    return None


def _match_linked_component(
    clause_low: str,
    component_features: list[Any],
    fallback_entity: str = "",
    *,
    immediate_subject_low: str = "",
    inferred_quantity: str = "",
) -> tuple[Optional[str], str]:
    """Bind a constraint clause to its best-matching `UF-xx` component feature with 3x local-subject weight."""
    best_uf: Optional[str] = None
    best_name = ""
    best_score = 0.0
    clause_fold = _fold_tr_ascii(clause_low)
    subj_fold = _fold_tr_ascii(immediate_subject_low) if immediate_subject_low else ""
    qty_pref_tokens: dict[str, tuple[str, ...]] = {
        "soil_moisture_tension": ("nem", "moisture", "tansiyometr", "tensiometer", "toprak", "soil", "suction"),
        "atmospheric_pressure": ("barometr", "atmosfer", "atmospheric", "hava"),
        "contact_pressure": ("temas", "contact", "kapasitif", "capacitive", "kuvvet", "force"),
        "hydraulic_pressure": ("hidrolik", "hydraulic", "manifold", "vana", "valve", "akış", "flow"),
    }
    pref_toks = qty_pref_tokens.get(inferred_quantity, ())
    anti_toks: tuple[str, ...] = ()
    if inferred_quantity == "soil_moisture_tension":
        anti_toks = ("barometr", "atmosfer", "atmospheric")
    elif inferred_quantity == "atmospheric_pressure":
        anti_toks = ("nem", "moisture", "tansiyometr", "tensiometer")

    for cf in component_features or []:
        fid = getattr(cf, "feature_id", None) or (cf.get("feature_id") if isinstance(cf, dict) else None)
        orig = getattr(cf, "original_user_text", None) or (cf.get("original_user_text") if isinstance(cf, dict) else "")
        en_tr = getattr(cf, "translated_en_name", None) or (cf.get("translated_en_name") if isinstance(cf, dict) else "")
        tr_nm = getattr(cf, "translated_tr_name", None) or (cf.get("translated_tr_name") if isinstance(cf, dict) else "")
        cand_names = [orig] + ([en_tr] if en_tr else []) + ([tr_nm] if tr_nm else [])
        cand_fold_all = _fold_tr_ascii(" ".join(cand_names))
        score = 0.0
        for nm in cand_names:
            nm_fold = _fold_tr_ascii(nm)
            toks = [t for t in re.findall(r"[a-z0-9]+", nm_fold) if len(t) >= 3 and t not in _NON_ENTITY_NOISE]
            if subj_fold:
                if nm_fold and nm_fold in subj_fold:
                    score = max(score, 3.0 * (len(toks) + 2))
                else:
                    sh = sum(1 for t in toks if t[:3] in subj_fold and len(t) == 3 or (len(t) >= 4 and t[:4] in subj_fold))
                    score = max(score, 3.0 * sh)
            if nm_fold and nm_fold in clause_fold:
                score = max(score, float(len(toks) + 2))
            else:
                h = sum(1 for t in toks if len(t) >= 4 and t[:4] in clause_fold)
                score = max(score, float(h))
        if pref_toks and any(pt in cand_fold_all for pt in pref_toks):
            score += 2.5
        if anti_toks and any(at in cand_fold_all for at in anti_toks):
            score -= 4.0
        if score > best_score:
            best_score = score
            best_uf = str(fid) if fid else None
            best_name = str(orig).strip()
    if inferred_quantity == "pressure" and subj_fold:
        # Check if multiple components share the exact same ambiguous subject window (e.g. "soil moisture sensor and barometric sensor below 45 kPa")
        sub_hits = 0
        for cf in component_features or []:
            orig = getattr(cf, "original_user_text", None) or (cf.get("original_user_text") if isinstance(cf, dict) else "")
            nm_fold = _fold_tr_ascii(orig)
            if nm_fold and nm_fold in subj_fold:
                sub_hits += 1
        if sub_hits >= 2:
            return None, fallback_entity.strip()

    if best_uf and best_score >= 1.0:
        return best_uf, best_name
    return None, fallback_entity.strip()


def _extract_entity_from_clause(clause_text: str, match_start: int, match_end: int) -> str:
    """Heuristically extract the nearest target noun phrase bound to a numeric/negation constraint."""
    before = clause_text[max(0, match_start - 45) : match_start].strip(" ,.;:")
    toks = [t for t in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9-]+", before) if len(t) >= 3 and tr_lower(t) not in _NON_ENTITY_NOISE]
    if toks:
        return " ".join(toks[-2:])
    after = clause_text[match_end : min(len(clause_text), match_end + 35)].strip(" ,.;:")
    atoks = [t for t in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9-]+", after) if len(t) >= 3 and tr_lower(t) not in _NON_ENTITY_NOISE]
    return " ".join(atoks[:2]) if atoks else ""


def _immediate_subject_before(fld_text: str, match_start: int, max_chars: int = 35) -> str:
    """Return tight local clause fragment immediately preceding a numeric constraint (bounded by punctuation)."""
    raw_before = fld_text[max(0, match_start - max_chars) : match_start]
    # Cut at the last sentence/clause delimiter so prior sentences/clauses never leak in!
    for delim in (".", ";", "!", "?", "\n", ","):
        pos = raw_before.rfind(delim)
        if pos >= 0:
            raw_before = raw_before[pos + 1 :]
    # Also split after an earlier numeric+unit threshold followed by coordinating 'and'/'ve'
    # (e.g. "soil moisture drops below 40 kPa and rain exceeds " -> "rain exceeds "),
    # while leaving dual-entity phrases without a threshold (e.g. "sensor and barometric sensor ") intact!
    conj_matches = list(
        re.finditer(
            r"\d+(?:[.,]\d+)?\s*(?:%|°C|kPa|MPa|Pa|bar|ms|ns|s|mm|cm|nm|mW|kW|W|mV|kV|V|mA|A|Hz|kHz|MHz|GHz|µL|uL|mL|N|Nm|K)\s+(?:and|ve)\s+",
            raw_before,
            re.IGNORECASE,
        )
    )
    if conj_matches:
        tail = raw_before[conj_matches[-1].end() :]
        if len(tail.strip()) >= 3:
            raw_before = tail
    # Also trim leading numbered step prefix like "2. " if present
    raw_before = re.sub(r"^\s*\d+\s*[\.\)]\s*", "", raw_before)
    return raw_before.strip()


def _parse_single_between_matches(fld_name: str, fld_text: str, comp_features: list[Any], lang: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    # TR: "480 nm ile 560 nm arasında" / "480 ile 560 nm arasında"
    p_tr = re.compile(
        rf"(?<!\d)(\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s*(?:ile|-|–|to|and)\s*(\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})\s*(?:arasında|arasındaki|arasinda)",
        re.UNICODE,
    )
    # EN: "between 480 nm and 560 nm" / "between 480 and 560 nm"
    p_en = re.compile(
        rf"\bbetween\s+(\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s+and\s+(\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})",
        re.IGNORECASE | re.UNICODE,
    )
    for pat in (p_tr, p_en):
        for m in pat.finditer(fld_text):
            v1, r1 = _normalize_num_str(m.group(1))
            v2, r2 = _normalize_num_str(m.group(3))
            u2 = _canon_unit(m.group(4))
            u1 = _canon_unit(m.group(2)) if m.group(2) else u2
            raw_seg = re.sub(r"\s+", " ", m.group(0).strip(" ,.;:"))
            subj_win = _immediate_subject_before(fld_text, m.start(), max_chars=40)
            clause_low = tr_lower(fld_text[max(0, m.start() - 50) : min(len(fld_text), m.end() + 50)], lang)
            subj_low = tr_lower(subj_win, lang)
            ent_fb = _extract_entity_from_clause(fld_text, m.start(), m.end())
            inf_q = _infer_quantity(u1, subj_low or clause_low, "BETWEEN")
            uf_id, ent = _match_linked_component(
                clause_low, comp_features, ent_fb, immediate_subject_low=subj_low, inferred_quantity=inf_q
            )
            found.append({
                "key": ("BETWEEN", v1, v2, u1, _quantity_entity_group(inf_q, ent)),
                "span": (m.start(), m.end()),
                "constraint": StructuredTechnicalConstraint(
                    uc_id="",
                    linked_uf_id=uf_id,
                    component_or_entity=ent or inf_q,
                    physical_quantity=inf_q,
                    operator="BETWEEN",
                    numeric_value=v1,
                    numeric_value_upper=v2,
                    numeric_raw=f"{r1}-{r2}",
                    unit=u1,
                    negation_polarity="NONE",
                    qualifier_scope=None,
                    condition_clause=None,
                    original_user_text=raw_seg,
                    verified_translation=raw_seg if lang == "en" else None,
                    is_critical=True,
                    source_field=fld_name,
                    original_text_span={"start": m.start(), "end": m.end()},
                ),
            })
    return found


def _extract_numeric_bound_matches(fld_name: str, fld_text: str, comp_features: list[Any], lang: str, covered_spans: list[tuple[int, int]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= cs or s >= ce) for cs, ce in covered_spans)

    # TR percent-prefix helper: "%80 üzerinde"
    patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("GE", re.compile(rf"\b(?:en\s+az|asgari|minimum|at\s+least|no\s+less\s+than)\s+(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?(?!\d)", re.IGNORECASE | re.UNICODE)),
        ("LE", re.compile(rf"\b(?:en\s+fazla|azami|maksimum|en\s+çok|en\s+cok|at\s+most|no\s+more\s+than|maximum\s+of|up\s+to)\s+(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?(?!\d)", re.IGNORECASE | re.UNICODE)),
        ("LT", re.compile(rf"\b(?:below|under|less\s+than|lower\s+than|sub-)\s*(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?(?!\d)", re.IGNORECASE | re.UNICODE)),
        ("GT", re.compile(rf"\b(?:above|over|greater\s+than|higher\s+than|exceeding|exceeds)\s+(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?(?!\d)", re.IGNORECASE | re.UNICODE)),
        ("WITHIN", re.compile(rf"\b(?:within|in\s+under|inside)\s+(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?(?!\d)", re.IGNORECASE | re.UNICODE)),
        # TR postfix: "45 kPa altında", "%80 üzerinde", "50 ms içinde"
        ("LT", re.compile(rf"(?<!\d)(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s*(?:altında|altına|altındaki|altinda|altina|aşağısında|daha\s+düşük)(?![\w])", re.UNICODE)),
        ("GT", re.compile(rf"(?<!\d)(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s*(?:üzerinde|üzerine|üzerindeki|uzerinde|uzerine|üstünde|üstüne|aşan|aştığında|aşıldığında)(?![\w])", re.UNICODE)),
        ("WITHIN", re.compile(rf"(?<!\d)(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s*(?:içinde|içerisinde|içindeki|icinde|icerisinde|zarfında|en\s+geç)(?![\w])", re.UNICODE)),
        ("GE", re.compile(rf"(?<!\d)(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s*(?:ve\s+üzeri|en\s+az)(?![\w])", re.UNICODE)),
        ("LE", re.compile(rf"(?<!\d)(%?\d+(?:[.,]\d+)?)\s*({_UNIT_ALT})?\s*(?:en\s+fazla|azami|maksimum|kadar)(?![\w])", re.UNICODE)),
    )

    # First pass for TR postfix & EN prefix; skip if unit is missing and numeric looks like step number
    for op, pat in patterns:
        for m in pat.finditer(fld_text):
            if _overlaps(m.start(), m.end()):
                continue
            raw_num = m.group(1)
            raw_unit = m.group(2)
            unit: Optional[str] = None
            if raw_num.startswith("%"):
                raw_num = raw_num[1:]
                unit = "%"
            elif raw_unit:
                # Re-read exact case from original string!
                unit = _canon_unit(raw_unit)
            if not unit:
                continue  # require explicit unit or % to avoid stray words like "en az 1"
            val, rstr = _normalize_num_str(raw_num)
            raw_seg = re.sub(r"\s+", " ", m.group(0).strip(" ,.;:"))
            # Tight sentence-bounded local context BEFORE match prevents distant nouns ("barometrik sensör")
            # from hijacking "Nem 45 kPa altına düştüğünde", while max_chars=55 captures dual-entity phrases
            # like "Pair soil moisture sensor and barometric sensor below 45 kPa" (still stopping at . ; ! ? \n ,).
            subj_win = _immediate_subject_before(fld_text, m.start(), max_chars=55)
            subj_low = tr_lower(subj_win, lang)
            after_seg = fld_text[m.end() : min(len(fld_text), m.end() + 40)]
            for delim in (".", ";", "!", "?", "\n"):
                dp = after_seg.find(delim)
                if dp >= 0:
                    after_seg = after_seg[:dp]
            clause_win = f"{subj_win} {m.group(0)} {after_seg}".strip()
            clause_low = tr_lower(clause_win, lang)
            inf_q = _infer_quantity(unit, f"{subj_low} {tr_lower(after_seg, lang)}" if not subj_low else subj_low, op)
            ent_fb = _extract_entity_from_clause(fld_text, m.start(), m.end())
            # Prefer immediate subject when it carries an explicit sub-quantity cue!
            if inf_q in _INCOMPATIBLE_QUANTITIES and subj_win:
                ent_fb = subj_win
            uf_id, ent = _match_linked_component(
                clause_low, comp_features, ent_fb, immediate_subject_low=subj_low, inferred_quantity=inf_q
            )
            cond = None
            cm = re.search(r"\b(when\s+[^,.;]{3,50}|upon\s+[^,.;]{3,40}|[^,.;]{3,40}(?:düştüğünde|aşıldığında|algılandığında|tespit edildiğinde|durumunda))", clause_win, re.IGNORECASE)
            if cm:
                cond = re.sub(r"\s+", " ", cm.group(1).strip())
            covered_spans.append((m.start(), m.end()))
            found.append({
                "key": (op, val, unit, _quantity_entity_group(inf_q, ent)),
                "span": (m.start(), m.end()),
                "constraint": StructuredTechnicalConstraint(
                    uc_id="",
                    linked_uf_id=uf_id,
                    component_or_entity=ent or inf_q,
                    physical_quantity=inf_q,
                    operator=op,
                    numeric_value=val,
                    numeric_raw=rstr,
                    unit=unit,
                    negation_polarity="NONE",
                    qualifier_scope=None,
                    condition_clause=cond,
                    original_user_text=raw_seg,
                    verified_translation=raw_seg if lang == "en" else None,
                    is_critical=True,
                    source_field=fld_name,
                    original_text_span={"start": m.start(), "end": m.end()},
                ),
            })
    return found


def _extract_negation_matches(fld_name: str, fld_text: str, comp_features: list[Any], lang: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    # TR: "<up to 3 words> olmadan/kullanmadan/gerektirmeden/gerektirmeyen/içermeyen/bulundurmayan/saklamadan"
    p_tr = re.compile(
        r"((?:[A-Za-zÇĞİÖŞÜçğıöşü0-9/-]{2,}\s+){1,4})(olmadan|kullanmadan|gerektirmeden|gerektirmeyen|içermeyen|icermeyen|bulundurmayan|saklamadan|olmayan)\b",
        re.UNICODE,
    )
    # EN: "without <1-4 words>" / "free of <1-3 words>" / "no external <1-2 words>"
    p_en = re.compile(
        r"\b(without|free\s+of|no\s+external|excluding)\s+([A-Za-z0-9/-]+(?:\s+[A-Za-z0-9/-]+){0,3})",
        re.IGNORECASE | re.UNICODE,
    )
    stop_lead = {"ve", "ile", "bir", "bu", "şu", "için", "olan", "veya", "da", "de", "olarak", "kadar", "sadece", "yani", "hatları", "hatlari"}
    tr_qual_heads = {"duz", "basincli", "harici", "gomulu", "ikincil", "parmak", "manuel", "iletken", "yapiskan"}

    for m in p_tr.finditer(fld_text):
        prefix = m.group(1).strip()
        neg_word = m.group(2)
        p_toks = [t for t in prefix.split() if len(t) >= 2]
        # Trim leading connectors so "sensörleri gömülü şebeke kablosu olmadan" -> "gömülü şebeke kablosu olmadan"
        while p_toks and (tr_lower(p_toks[0], "tr") in stop_lead or p_toks[0].lower().endswith(("leri", "ları", "hatları"))):
            if len(p_toks) <= 1:
                break
            p_toks = p_toks[1:]
        # Preserve 4-token qualified phrases (e.g. "düz metin oturum anahtarı saklamadan")!
        if len(p_toks) == 4 and _fold_tr_ascii(p_toks[0]) in tr_qual_heads:
            pass
        elif len(p_toks) > 3:
            p_toks = p_toks[-3:]
            # If trimming cut off a leading qualifier immediately before p_toks, keep 4 words
            orig_tokens = [t for t in prefix.split() if len(t) >= 2]
            if len(orig_tokens) >= 4 and _fold_tr_ascii(orig_tokens[-4]) in tr_qual_heads:
                p_toks = orig_tokens[-4:]
        target_phrase = " ".join(p_toks).strip(" ,.;:")
        if len(target_phrase) < 3:
            continue
        raw_seg = f"{target_phrase} {neg_word}".strip()
        t_low = tr_lower(target_phrase, "tr")
        qual = _detect_qualifier(t_low)
        clause_low = tr_lower(fld_text[max(0, m.start() - 40) : min(len(fld_text), m.end() + 40)], "tr")
        uf_id, _ = _match_linked_component(clause_low, comp_features, target_phrase)
        norm_key = _fold_tr_ascii(target_phrase)
        found.append({
            "key": ("NEGATION", norm_key),
            "span": (m.start(), m.end()),
            "constraint": StructuredTechnicalConstraint(
                uc_id="",
                linked_uf_id=uf_id,
                component_or_entity=target_phrase,
                physical_quantity="absence",
                operator="NEGATION",
                numeric_value=None,
                unit=None,
                negation_polarity="ABSENCE",
                qualifier_scope=qual,
                condition_clause=None,
                original_user_text=raw_seg,
                verified_translation=None,
                is_critical=True,
                source_field=fld_name,
                original_text_span={"start": m.start(), "end": m.end()},
            ),
        })

    for m in p_en.finditer(fld_text):
        neg_kw = m.group(1).strip()
        rest = m.group(2).strip(" ,.;:")
        # Cut off rest at EN boundary verbs/prepositions ("or", "during", "when", "to", "in", "on", "while", "above", "below", "within")
        r_toks = rest.split()
        cut_words = {"or", "and", "during", "when", "while", "before", "after", "above", "below", "within", "between", "to", "for", "from", "into", "onto", "across", "in", "on", "at", "by", "of", "the", "a", "an", "that", "which", "is", "are", "was", "were", "consuming", "feeding", "measuring", "capturing", "throttling", "injecting", "routing"}
        clean_r: list[str] = []
        for idx, tok in enumerate(r_toks):
            tl = tok.lower().strip(".,;:")
            if tl in cut_words and idx >= 1:
                break
            if tl in {"storing", "using", "requiring"} and idx == 0:
                continue  # "without storing plaintext tokens" -> target="plaintext tokens"
            clean_r.append(tok.strip(".,;:"))
        target_phrase = " ".join(clean_r).strip()
        if neg_kw.lower().startswith("no external"):
            target_phrase = f"external {target_phrase}".strip()
        if len(target_phrase) < 3:
            continue
        raw_seg = re.sub(r"\s+", " ", f"{neg_kw} {' '.join(clean_r)}").strip()
        t_low = target_phrase.lower()
        qual = _detect_qualifier(t_low)
        clause_low = fld_text[max(0, m.start() - 40) : min(len(fld_text), m.end() + 40)].lower()
        uf_id, _ = _match_linked_component(clause_low, comp_features, target_phrase)
        norm_key = _fold_tr_ascii(target_phrase)
        found.append({
            "key": ("NEGATION", norm_key),
            "span": (m.start(), m.end()),
            "constraint": StructuredTechnicalConstraint(
                uc_id="",
                linked_uf_id=uf_id,
                component_or_entity=target_phrase,
                physical_quantity="absence",
                operator="NEGATION",
                numeric_value=None,
                unit=None,
                negation_polarity="ABSENCE",
                qualifier_scope=qual,
                condition_clause=None,
                original_user_text=raw_seg,
                verified_translation=raw_seg,
                is_critical=True,
                source_field=fld_name,
                original_text_span={"start": m.start(), "end": m.end()},
            ),
        })
    return found


def extract_structured_constraints(
    fields: list[tuple[str, str]],
    component_features: list[Any],
    *,
    source_language: str = "tr",
) -> list[StructuredTechnicalConstraint]:
    """
    Extract deduplicated structured `UC-xx` constraints from invention disclosure fields.
    Each constraint preserves exact SI units, operator direction, negation polarity,
    qualifier scope, and best-matching `UF-xx` entity link.
    """
    seen_keys: dict[Any, StructuredTechnicalConstraint] = {}
    ordered: list[StructuredTechnicalConstraint] = []

    # Build positive-solution/component vocabulary to avoid misclassifying problem-defect statements
    # like "suffer spikes without dynamic client backpressure" (where backpressure IS the proposed fix!)
    # as constraints forbidding that component/mechanism.
    pos_mechanism_fold = _fold_tr_ascii(
        " ".join(
            [txt for fn, txt in fields if fn in {"proposed_solution", "components", "working_steps"}]
            + [getattr(cf, "original_user_text", "") for cf in component_features]
        )
    )

    for fld_name, raw_text in fields:
        txt = normalize_unicode_text(raw_text, source_language)
        if not txt.strip():
            continue
        covered: list[tuple[int, int]] = []
        between_hits = _parse_single_between_matches(fld_name, txt, component_features, source_language)
        for item in between_hits:
            covered.append(item["span"])
        bound_hits = _extract_numeric_bound_matches(fld_name, txt, component_features, source_language, covered)
        neg_hits = _extract_negation_matches(fld_name, txt, component_features, source_language)

        if fld_name == "technical_problem":
            _defect_verbs = (
                "suffer", "risk", "fail", "stall", "miss", "waste", "lose", "crush", "misread",
                "yaşar", "yaşamaktadır", "kaybeder", "kaybetmektedir", "kaçırır", "kaçırmaktadır",
                "israf", "ezer", "ezmektedir", "durur", "durmaktadır", "maruz", "hatalı",
            )
            filtered_neg_hits: list[dict[str, Any]] = []
            for nh in neg_hits:
                c_obj = nh["constraint"]
                ent_toks = [
                    t for t in re.findall(r"[a-z0-9]+", _fold_tr_ascii(c_obj.component_or_entity))
                    if len(t) >= 5 and t not in _NON_ENTITY_NOISE
                ]
                is_pos_fix = False
                if ent_toks:
                    tail_tok = ent_toks[-1]
                    for pm in re.finditer(rf"(?<!\w){re.escape(tail_tok[:6])}", pos_mechanism_fold):
                        win_before = pos_mechanism_fold[max(0, pm.start() - 35) : pm.start()]
                        if not any(_fold_tr_ascii(ng).strip() in win_before for ng in _NEG_CUES):
                            is_pos_fix = True
                            break
                # Also skip prior-art defect phrasing ("suffer spikes without X") when X is NOT
                # restated as a negation in proposed_solution / working_steps!
                sp_start = int(c_obj.original_text_span.get("start", 0))
                lead_ctx = _fold_tr_ascii(txt[max(0, sp_start - 90) : sp_start])
                neg_restated_in_sol = False
                if ent_toks:
                    tail_tok = ent_toks[-1]
                    for pm in re.finditer(rf"(?<!\w){re.escape(tail_tok[:6])}", pos_mechanism_fold):
                        win_around = pos_mechanism_fold[max(0, pm.start() - 35) : min(len(pos_mechanism_fold), pm.end() + 25)]
                        if any(_fold_tr_ascii(ng).strip() in win_around for ng in _NEG_CUES):
                            neg_restated_in_sol = True
                            break
                is_defect_clause = any(_fold_tr_ascii(dv) in lead_ctx for dv in _defect_verbs) and not neg_restated_in_sol
                if not is_pos_fix and not is_defect_clause:
                    filtered_neg_hits.append(nh)
            neg_hits = filtered_neg_hits

        for item in neg_hits + between_hits + bound_hits:
            key = item["key"]
            c_obj: StructuredTechnicalConstraint = item["constraint"]
            if key in seen_keys:
                # Keep richer metadata (e.g., condition_clause or linked_uf_id) without duplicating UC-xx
                prev = seen_keys[key]
                if not prev.linked_uf_id and c_obj.linked_uf_id:
                    prev.linked_uf_id = c_obj.linked_uf_id
                if not prev.condition_clause and c_obj.condition_clause:
                    prev.condition_clause = c_obj.condition_clause
                if not prev.qualifier_scope and c_obj.qualifier_scope:
                    prev.qualifier_scope = c_obj.qualifier_scope
                continue
            seen_keys[key] = c_obj
            ordered.append(c_obj)

    for idx, c_obj in enumerate(ordered, start=1):
        c_obj.uc_id = f"UC-{idx:02d}"
        # Populate co-actor allowed_uf_ids from user's own clauses mentioning this constraint's value/unit
        allowed: set[str] = {c_obj.linked_uf_id} if c_obj.linked_uf_id else set()
        if c_obj.numeric_value is not None and c_obj.unit:
            for fn, rtxt in fields:
                if fn not in {"proposed_solution", "working_steps"}:
                    continue
                for seg, _, _ in _split_clauses(rtxt):
                    ex_h, _ = _extract_exact_number_unit_occurrences(seg, c_obj.numeric_value, c_obj.unit)
                    if not ex_h:
                        continue
                    seg_fold = _fold_tr_ascii(seg)
                    for cf in component_features or []:
                        fid = getattr(cf, "feature_id", None)
                        orig = getattr(cf, "original_user_text", None) or ""
                        en_tr = getattr(cf, "translated_en_name", None) or ""
                        if not fid:
                            continue
                        for nm in [orig] + ([en_tr] if en_tr else []):
                            nf = _fold_tr_ascii(nm)
                            toks = [t for t in re.findall(r"[a-z0-9]+", nf) if len(t) >= 4 and t not in _NON_ENTITY_NOISE]
                            if (nf and nf in seg_fold) or (toks and sum(1 for t in toks if t[:4] in seg_fold) >= max(1, (len(toks) + 1) // 2)):
                                allowed.add(str(fid))
                                break
        c_obj.allowed_uf_ids = sorted(allowed)
    return ordered


def _extract_exact_number_unit_occurrences(clause: str, target_num: float, target_unit: Optional[str]) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """
    Find exact number+unit matches AND wrong-unit matches for `target_num` with STRICT
    digit boundaries (so `45` NEVER matches `145` or `450`, and `8 mW` != `8 W`).
    Returns `(exact_matches, unit_mismatch_matches)`.
    """
    # Build regex matching exact numeric value (either integer or decimal with . or ,)
    if abs(target_num - round(target_num)) < 1e-9:
        num_pat = re.escape(str(int(round(target_num))))
    else:
        num_s = f"{target_num:g}"
        int_p, _, frac_p = num_s.partition(".")
        num_pat = rf"{re.escape(int_p)}[.,]{re.escape(frac_p)}"

    exact_hits: list[tuple[int, int, str]] = []
    unit_mismatches: list[tuple[int, int, str]] = []

    if target_unit == "%":
        # Match either "80%" / "80 %" OR "%80" / "% 80"
        pat = re.compile(rf"(?:(%)\s*(?<!\d){num_pat}(?![\d.,])|(?<!\d){num_pat}(?![\d.,])\s*(%|percent|yüzde|yuzde)(?![A-Za-z]))", re.IGNORECASE | re.UNICODE)
        for m in pat.finditer(clause):
            exact_hits.append((m.start(), m.end(), "%"))
        return exact_hits, unit_mismatches

    pat_any = re.compile(rf"(?<!\d)({num_pat})(?![\d.,])\s*({_UNIT_ALT})?(?![A-Za-z0-9µ°])", re.UNICODE)
    for m in pat_any.finditer(clause):
        raw_u = m.group(2)
        if not target_unit:
            exact_hits.append((m.start(), m.end(), ""))
            continue
        if not raw_u:
            continue
        cu = _canon_unit(raw_u)
        if cu == target_unit:
            exact_hits.append((m.start(), m.end(), cu))
        else:
            # Exact same number with a different unit or SI prefix (e.g. 8 W vs 8 mW)!
            unit_mismatches.append((m.start(), m.end(), cu))
    return exact_hits, unit_mismatches


def _local_window(clause: str, start: int, end: int, radius: int = 60) -> str:
    return clause[max(0, start - radius) : min(len(clause), end + radius)]


def _check_entity_conflict(
    clause_fold: str,
    constraint: StructuredTechnicalConstraint,
    all_component_features: list[Any],
    *,
    local_win_raw: str = "",
) -> Optional[str]:
    """
    Detect if a clause binds the constraint to an INCOMPATIBLE physical quantity
    (e.g. 'atmosfer basıncı 45 kPa' vs 'toprak nemi 45 kPa' — R05 Finding A!) OR
    exclusively to a DIFFERENT user component rather than `constraint.linked_uf_id`.
    """
    # 1. Check incompatible measured physical quantity inside tight local window FIRST
    if constraint.physical_quantity in _INCOMPATIBLE_QUANTITIES:
        win_to_check = local_win_raw if local_win_raw else clause_fold
        local_q = _detect_specific_sub_quantity(win_to_check)
        if local_q in _INCOMPATIBLE_QUANTITIES.get(constraint.physical_quantity, frozenset()):
            return (
                f"Measured quantity mismatch for [{constraint.uc_id}]: expected "
                f"'{constraint.physical_quantity}' ({constraint.component_or_entity}), "
                f"found incompatible quantity '{local_q}' in '{win_to_check[:140]}'."
            )
        # Also verify the target sub-quantity is actually mentioned when the wider clause names another quantity
        if local_q is None:
            clause_q = _detect_specific_sub_quantity(clause_fold)
            if clause_q in _INCOMPATIBLE_QUANTITIES.get(constraint.physical_quantity, frozenset()):
                return (
                    f"Measured quantity mismatch for [{constraint.uc_id}]: expected "
                    f"'{constraint.physical_quantity}' ({constraint.component_or_entity}), "
                    f"found incompatible quantity '{clause_q}' in clause '{clause_fold[:140]}'."
                )

    if not constraint.linked_uf_id or not all_component_features or len(all_component_features) < 2:
        return None
    target_tokens: set[str] = set()
    ent_fold = _fold_tr_ascii(constraint.component_or_entity)
    target_tokens.update(t[:5] for t in re.findall(r"[a-z0-9]+", ent_fold) if len(t) >= 4 and t not in _NON_ENTITY_NOISE)
    for cf in all_component_features:
        if getattr(cf, "feature_id", None) == constraint.linked_uf_id:
            for nm in (getattr(cf, "original_user_text", ""), getattr(cf, "translated_en_name", "") or ""):
                nf = _fold_tr_ascii(nm)
                target_tokens.update(t[:5] for t in re.findall(r"[a-z0-9]+", nf) if len(t) >= 4 and t not in _NON_ENTITY_NOISE)

    # Check if clause explicitly mentions target entity OR its exact fine-grained quantity
    if target_tokens and any(tok in clause_fold for tok in target_tokens):
        return None
    qty_words = {
        "soil_moisture_tension": ("nem", "moisture", "emis", "suction", "tansiyometr", "tensiometer", "gerilim"),
        "atmospheric_pressure": ("atmosfer", "barometr", "atmospheric", "barometric"),
        "contact_pressure": ("temas", "contact", "kuvvet", "force"),
        "hydraulic_pressure": ("hidrolik", "hydraulic", "hat basinc", "line pressure"),
        "pressure": ("basinc", "pressure"),
        "time": ("sure", "gecikme", "time", "latency", "yanit", "response", "tespit", "detect", "sinirla", "cap"),
        "power": ("guc", "power", "tuket", "consum"),
        "temperature": ("sicaklik", "temperature", "isi"),
        "force": ("tork", "kuvvet", "torque", "force", "grip"),
        "length": ("kalinlik", "uzunluk", "genislik", "width", "length", "height", "defect", "kusur"),
        "frequency": ("frekans", "hiz", "hz", "rate", "capture", "depth"),
        "wavelength": ("dalga", "isik", "aydinlat", "wavelength", "illuminat"),
        "percentage": ("kullanim", "utilization", "queue", "kuyruk", "doluluk"),
    }.get(constraint.physical_quantity, ())
    if qty_words and any(qw in clause_fold for qw in qty_words):
        return None

    # Otherwise check if clause exclusively names a DIFFERENT component from fact registry
    # (excluding legitimate co-actors explicitly listed in allowed_uf_ids from user disclosure!)
    allowed_set = set(constraint.allowed_uf_ids or []) | ({constraint.linked_uf_id} if constraint.linked_uf_id else set())
    other_names: list[str] = []
    for cf in all_component_features:
        fid = getattr(cf, "feature_id", None)
        if fid in allowed_set:
            continue
        for nm in (getattr(cf, "original_user_text", ""), getattr(cf, "translated_en_name", "") or ""):
            nf = _fold_tr_ascii(nm)
            toks = [t for t in re.findall(r"[a-z0-9]+", nf) if len(t) >= 5 and t not in _NON_ENTITY_NOISE]
            if toks and all(t[:5] in clause_fold for t in toks[:2]):
                other_names.append(getattr(cf, "original_user_text", nm))
                break
    if other_names:
        # Also skip if ANY allowed co-actor component appears in this clause
        for cf in all_component_features:
            if getattr(cf, "feature_id", None) in allowed_set:
                for nm in (getattr(cf, "original_user_text", ""), getattr(cf, "translated_en_name", "") or ""):
                    nf = _fold_tr_ascii(nm)
                    toks = [t for t in re.findall(r"[a-z0-9]+", nf) if len(t) >= 4 and t not in _NON_ENTITY_NOISE]
                    if toks and all(t[:4] in clause_fold for t in toks[:2]):
                        return None
        return f"Constraint bound to '{constraint.component_or_entity}' ({constraint.linked_uf_id}) appears exclusively on unrelated component '{other_names[0]}'."
    return None


def _field_path_meta(field_name: str) -> tuple[str, Optional[int]]:
    m = re.search(r"\[claim=(\d+)\]", field_name or "")
    cn = int(m.group(1)) if m else None
    return field_name or "section_4.independent_claims[claim=1]", cn


def _verify_numeric_constraint(
    c: StructuredTechnicalConstraint,
    clauses: list[tuple[str, str]],
    comp_features: list[Any],
) -> ConstraintCheckDetail:
    """
    Scan ALL clauses in Section 3 & 4 (no early return!) so a contradiction or incompatible
    entity/quantity in another claim ALWAYS blocks clean export (PAT-0800-D01-R05/R08).
    """
    assert c.numeric_value is not None
    op = c.operator
    pos_cues = _OP_POSITIVE_CUES.get(op, ())
    inv_cues = _OP_INVERTED_CUES.get(op, ())

    saw_unit_mismatch: Optional[tuple[str, str]] = None
    saw_inversion: Optional[tuple[str, str]] = None
    saw_inversion_in_claim = False
    saw_entity_conflict: Optional[tuple[str, str]] = None
    saw_entity_conflict_in_claim = False
    saw_missing_op: Optional[tuple[str, str]] = None
    best_preserved: Optional[tuple[str, str]] = None  # (field_path, matched_clause)

    for field_name, clause in clauses:
        is_claim = field_name.startswith("section_4.") or field_name.startswith("claim_")
        if op == "BETWEEN" and c.numeric_value_upper is not None:
            h1, u1_mis = _extract_exact_number_unit_occurrences(clause, c.numeric_value, c.unit)
            h2, u2_mis = _extract_exact_number_unit_occurrences(clause, c.numeric_value_upper, c.unit)
            if not h1 and h2:
                h1_bare, _ = _extract_exact_number_unit_occurrences(clause, c.numeric_value, None)
                h1 = h1_bare
            if h1 and h2:
                c_low = tr_lower(clause, "tr")
                c_fold = _fold_tr_ascii(clause)
                if any(k in c_low for k in ("arasında", "arasındaki", "arasinda", "between", "from ", "to ", "-", "–")):
                    ent_err = _check_entity_conflict(c_fold, c, comp_features, local_win_raw=clause)
                    if ent_err:
                        saw_entity_conflict = (field_name, ent_err)
                        if is_claim:
                            saw_entity_conflict_in_claim = True
                        continue
                    if best_preserved is None or (is_claim and not (best_preserved[0].startswith("section_4.") or best_preserved[0].startswith("claim_"))):
                        best_preserved = (field_name, clause[:180])
                    continue
                saw_missing_op = (field_name, clause[:160])
            elif u1_mis or u2_mis:
                bad_u = (u1_mis or u2_mis)[0][2]
                saw_unit_mismatch = (field_name, f"Found number with mismatched unit '{bad_u}' (expected '{c.unit}').")
            continue

        exact_hits, unit_mismatches = _extract_exact_number_unit_occurrences(clause, c.numeric_value, c.unit)
        if not exact_hits:
            if unit_mismatches:
                bad_u = unit_mismatches[0][2]
                saw_unit_mismatch = (field_name, f"Expected '{c.numeric_raw or c.numeric_value} {c.unit}', found '{bad_u}' in '{clause[:140]}'.")
            continue

        for st, en, _ in exact_hits:
            win_raw = _local_window(clause, st, en, radius=55)
            win_low = tr_lower(win_raw, "tr")
            win_fold = _fold_tr_ascii(win_raw)
            clause_fold = _fold_tr_ascii(clause)

            def _has_cue(cues: tuple[str, ...]) -> bool:
                for cue in cues:
                    if cue in {"<", ">", "<=", ">=", "sub-"}:
                        if cue in win_low:
                            return True
                    else:
                        c_f = _fold_tr_ascii(cue)
                        if re.search(rf"(?<!\w){re.escape(c_f)}(?!\w)", win_fold):
                            return True
                return False

            has_pos = _has_cue(pos_cues)
            has_inv = _has_cue(inv_cues)

            if has_inv and not has_pos:
                ent_err_inv = _check_entity_conflict(clause_fold, c, comp_features, local_win_raw=win_raw)
                if ent_err_inv:
                    saw_entity_conflict = (field_name, ent_err_inv)
                    if is_claim:
                        saw_entity_conflict_in_claim = True
                    continue
                saw_inversion = (field_name, f"Inverted operator for [{c.uc_id}] ('{c.original_user_text}') in '{win_raw.strip()}'.")
                if is_claim:
                    saw_inversion_in_claim = True
                continue
            if has_pos:
                ent_err = _check_entity_conflict(clause_fold, c, comp_features, local_win_raw=win_raw)
                if ent_err:
                    saw_entity_conflict = (field_name, ent_err)
                    if is_claim:
                        saw_entity_conflict_in_claim = True
                    continue
                if best_preserved is None or (is_claim and not (best_preserved[0].startswith("section_4.") or best_preserved[0].startswith("claim_"))):
                    best_preserved = (field_name, win_raw.strip()[:180])
                continue
            saw_missing_op = (field_name, win_raw.strip()[:160])

    # Fail-closed priority: contradictions & claim-level entity mismatches override partial matches!
    if saw_inversion and (best_preserved is not None or saw_inversion_in_claim):
        is_cross_claim = best_preserved is not None
        afp, acn = _field_path_meta(saw_inversion[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id,
            status="CONTRADICTED" if is_cross_claim else "INVERTED",
            preserved=False, operator=op, component_or_entity=c.component_or_entity,
            matched_clause=best_preserved[1] if best_preserved else None,
            reason=saw_inversion[1],
            issue_code="UC_CONSTRAINT_CONTRADICTION_ACROSS_CLAIMS" if is_cross_claim else "UC_CONSTRAINT_INVERTED",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
        )
    if saw_entity_conflict and saw_entity_conflict_in_claim:
        afp, acn = _field_path_meta(saw_entity_conflict[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="ENTITY_MISMATCH", preserved=False,
            operator=op, component_or_entity=c.component_or_entity,
            matched_clause=best_preserved[1] if best_preserved else None,
            reason=saw_entity_conflict[1], issue_code="UC_CONSTRAINT_ENTITY_MISMATCH",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
        )
    if best_preserved is not None:
        afp, acn = _field_path_meta(best_preserved[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="PRESERVED", preserved=True,
            operator=op, component_or_entity=c.component_or_entity,
            matched_clause=best_preserved[1],
            reason=f"Exact value/unit, physical quantity, and operator direction matched locally in {best_preserved[0]}.",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
        )
    if saw_inversion:
        afp, acn = _field_path_meta(saw_inversion[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="INVERTED", preserved=False,
            operator=op, component_or_entity=c.component_or_entity,
            reason=saw_inversion[1], issue_code="UC_CONSTRAINT_INVERTED",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
        )
    if saw_unit_mismatch:
        afp, acn = _field_path_meta(saw_unit_mismatch[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="UNIT_MISMATCH", preserved=False,
            operator=op, component_or_entity=c.component_or_entity,
            reason=saw_unit_mismatch[1], issue_code="UC_CONSTRAINT_UNIT_MISMATCH",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
        )
    if saw_entity_conflict:
        afp, acn = _field_path_meta(saw_entity_conflict[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="ENTITY_MISMATCH", preserved=False,
            operator=op, component_or_entity=c.component_or_entity,
            reason=saw_entity_conflict[1], issue_code="UC_CONSTRAINT_ENTITY_MISMATCH",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
        )
    afp, acn = _field_path_meta(saw_missing_op[0] if saw_missing_op else "section_4.independent_claims[claim=1]")
    return ConstraintCheckDetail(
        uc_id=c.uc_id, status="MISSING", preserved=False,
        operator=op, component_or_entity=c.component_or_entity,
        matched_clause=saw_missing_op[1] if saw_missing_op else None,
        reason=(
            f"Operator direction missing near exact value '{c.numeric_raw or c.numeric_value} {c.unit}'."
            if saw_missing_op
            else f"Constraint '{c.original_user_text}' ({op} {c.numeric_raw or c.numeric_value} {c.unit}) not found locally."
        ),
        issue_code="UC_CONSTRAINT_MISSING_OR_WEAKENED",
        linked_uf_id=c.linked_uf_id, source_field=c.source_field,
        original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
    )


_GENERIC_NEG_HEAD_STEMS: frozenset[str] = frozenset({
    "sensor", "senso", "devic", "cihaz", "syste", "siste", "modul", "unit", "birim",
    "bandi", "band", "dozaj", "dosin", "dosag", "valve", "vana", "kontr", "contr",
    "olcer", "meter", "gauge", "proce", "islem", "filte", "filtr", "kayit", "logge",
    "arac", "tool", "kablo", "cable", "pompa", "pump", "kilit", "inter", "load",
    # Generic action/modifier stems (prevents R07F-S07-TR 'yuklenen' -> 'manuel pipet yuklemesi' false match!)
    "yukle", "loadi", "sakla", "stori", "ornek", "sampl", "olcum", "measu",
    "aktar", "kulla", "calis", "besle", "bagla", "tasi", "oturu", "sessi",
    "metin", "plain", "sebek", "mains", "basinc", "press", "duz", "haric", "exter",
    "manue", "manua", "gomul", "burie", "parma", "finge", "parti", "batch",
})


def _negation_target_groups(c: StructuredTechnicalConstraint) -> list[list[str]]:
    """
    Build per-language stem groups for a NEGATION constraint so multi-word phrases
    like 'harici gerinim ölçer' / 'external force sensor' NEVER false-match unrelated
    components sharing only a generic head noun (e.g. 'uyumlu temas sensörü').
    """
    bridges: dict[str, str] = {
        "batarya": "battery", "battery": "batarya",
        "kablo": "cable", "cable": "kablo", "kablolar": "cables",
        "sebeke": "mains", "mains": "sebeke",
        "jel": "gel", "gel": "jel",
        "kilit": "interlock", "interlock": "kilit",
        "kalibrasyon": "recalibration", "recalibration": "kalibrasyon",
        "anahtar": "token", "token": "anahtar", "parola": "credential", "credential": "parola",
        "yuk": "load", "load": "yuk",
        "kartus": "cartridge", "cartridge": "kartus",
        "fan": "fan", "elektrot": "electrode", "electrode": "elektrot",
        "pipet": "pipett", "pipett": "pipet",
        "aktarim": "transfer", "transfer": "aktarim",
        "gerin": "strain", "strain": "gerin",
        "sirin": "syrin", "syrin": "sirin",
        "gogus": "chest", "chest": "gogus",
        "sogut": "cooli", "cooli": "sogut",
        "duz": "plain", "plain": "duz",
    }
    sources = [c.component_or_entity]
    if c.verified_translation and _fold_tr_ascii(c.verified_translation) != _fold_tr_ascii(c.component_or_entity):
        sources.append(c.verified_translation)
    if c.verified_translation_tr and _fold_tr_ascii(c.verified_translation_tr) != _fold_tr_ascii(c.component_or_entity):
        sources.append(c.verified_translation_tr)

    groups: list[list[str]] = []
    for src in sources:
        sf = _fold_tr_ascii(src)
        grp: list[str] = []
        for tok in re.findall(r"[a-z0-9]+", sf):
            if len(tok) >= 3 and tok not in _NON_ENTITY_NOISE:
                st = tok[:5] if len(tok) >= 6 else tok
                if st not in grp:
                    grp.append(st)
        if grp:
            groups.append(grp)
            # Add single-word bilingual bridge equivalents if source is single-word
            if len(grp) == 1:
                for bk, bv in bridges.items():
                    if grp[0].startswith(bk[:4]) and [bv] not in groups:
                        groups.append([bv])
    return groups


def _target_nouns_for_negation(c: StructuredTechnicalConstraint) -> list[str]:
    """Return flat bilingual folded target stems for backwards-compatible callers."""
    flat: list[str] = []
    for grp in _negation_target_groups(c):
        for st in grp:
            if st not in flat:
                flat.append(st)
    return flat


def _clause_matches_negation_target(c_fold: str, groups: list[list[str]], privative_stems: list[str]) -> tuple[bool, bool, Optional[tuple[int, int]]]:
    """
    Return `(matched, matched_via_privative, span_in_clause)`.
    - Single-word group: matches if stem appears in `c_fold` (or Turkish privative form like 'bataryasız').
    - Multi-word group: matches ONLY if ALL non-noise stems co-occur, OR a distinctive
      core noun stem (NOT in `_GENERIC_NEG_HEAD_STEMS`) matches.
      Generic action/modifier words alone ('yukle', 'sakla', 'manue', 'senso') NEVER trigger false matches!
    """
    for st in privative_stems:
        if st in _GENERIC_NEG_HEAD_STEMS:
            continue
        pm = re.search(rf"{re.escape(st)}[a-z]*s[iu]z\b", c_fold)
        if pm:
            return True, True, (pm.start(), pm.end())
    for grp in groups:
        if len(grp) == 1:
            m = re.search(rf"(?<!\w){re.escape(grp[0])}", c_fold)
            if m:
                return True, False, (m.start(), m.end())
        else:
            all_hits = [re.search(rf"(?<!\w){re.escape(st)}", c_fold) for st in grp]
            if all(h is not None for h in all_hits):
                s0 = min(h.start() for h in all_hits if h)
                e0 = max(h.end() for h in all_hits if h)
                return True, False, (s0, e0)
            distinctive = [st for st in grp if st not in _GENERIC_NEG_HEAD_STEMS and len(st) >= 4]
            if distinctive:
                d_hits = [re.search(rf"(?<!\w){re.escape(st)}", c_fold) for st in distinctive]
                first_d = next((h for h in d_hits if h is not None), None)
                if first_d is not None:
                    # Require distinctive core noun; guard ambiguous modifiers
                    if len(grp) >= 2 and all(st in c_fold for st in grp[:2]):
                        return True, False, (first_d.start(), first_d.end())
                    if not any(amb in distinctive for amb in ("sivi", "liqui", "yapis", "adhes", "kablo", "cable")):
                        return True, False, (first_d.start(), first_d.end())
    return False, False, None


_CONTRAST_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:while|whereas|although|though|however|but|ancak|fakat|lakin|oysa|ote yandan|öte yandan|iken)\b|;",
    re.IGNORECASE,
)

_EN_PRENOMINAL_NEG_CUES: tuple[str, ...] = (
    "without", "free of", "free from", "excluding", "omitting",
    "does not use", "does not require", "does not store", "does not contain",
    "do not use", "do not require", "do not store", "do not contain",
    "non-", "no ",
    "eliminates the need for", "eliminating the need for", "eliminates", "eliminating", "eliminate",
    "obviates", "obviating", "avoids", "avoiding", "removes the need for", "dispenses with", "no need for",
)

_TR_POSTNOMINAL_NEG_CUES: tuple[str, ...] = (
    "olmadan", "kullanmadan", "kullanilmadan", "gerektirmeden", "gerektirmeyen",
    "icermeyen", "bulundurmayan", "saklamadan", "olmayan", "haricinde", "haric",
    "yerine", "yoktur", "yok", "ortadan kaldirir", "ortadan kaldiran",
    "gerek birakmaz", "gerek duymaz", "gerek duymadan", "ihtiyacini giderir", "kacinir",
)

_NEG_GUARD_BEFORE_POS_RE = re.compile(r"\b(?:without|not|no|never|avoiding|excluding|omitting)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)


def _find_all_negation_target_matches(
    c_fold: str,
    groups: list[list[str]],
    privative_stems: list[str],
) -> list[tuple[int, int, bool]]:
    """Return ALL non-overlapping `(start, end, is_privative)` occurrences of negated target entity in `c_fold`."""
    raw_hits: list[tuple[int, int, bool]] = []
    for st in privative_stems:
        if st in _GENERIC_NEG_HEAD_STEMS:
            continue
        for pm in re.finditer(rf"(?<!\w){re.escape(st)}[a-z]*s[iu]z\b", c_fold):
            raw_hits.append((pm.start(), pm.end(), True))

    for grp in groups:
        if len(grp) == 1:
            for m in re.finditer(rf"(?<!\w){re.escape(grp[0])}[a-z]*", c_fold):
                raw_hits.append((m.start(), m.end(), False))
        else:
            # All stems present in the clause -> locate tightest span or distinct head stem occurrences
            if all(re.search(rf"(?<!\w){re.escape(st)}", c_fold) for st in grp):
                anchor_st = next((st for st in reversed(grp) if st not in _GENERIC_NEG_HEAD_STEMS), grp[-1])
                for m in re.finditer(rf"(?<!\w){re.escape(anchor_st)}[a-z]*", c_fold):
                    # Also verify remaining stems sit reasonably near this occurrence (within 40 chars)
                    win = c_fold[max(0, m.start() - 40) : min(len(c_fold), m.end() + 40)]
                    if all(re.search(rf"(?<!\w){re.escape(st)}", win) for st in grp):
                        raw_hits.append((m.start(), m.end(), False))
            distinctive = [st for st in grp if st not in _GENERIC_NEG_HEAD_STEMS and len(st) >= 4]
            if distinctive:
                if len(grp) >= 2 and all(st in c_fold for st in grp[:2]):
                    for d_st in distinctive:
                        for m in re.finditer(rf"(?<!\w){re.escape(d_st)}[a-z]*", c_fold):
                            raw_hits.append((m.start(), m.end(), False))
                elif not any(amb in distinctive for amb in ("sivi", "liqui", "yapis", "adhes", "kablo", "cable")):
                    for d_st in distinctive:
                        for m in re.finditer(rf"(?<!\w){re.escape(d_st)}[a-z]*", c_fold):
                            raw_hits.append((m.start(), m.end(), False))

    # Deduplicate overlapping spans (prefer privative & longer spans)
    raw_hits.sort(key=lambda x: (-(1 if x[2] else 0), -(x[1] - x[0]), x[0]))
    chosen: list[tuple[int, int, bool]] = []
    for s, e, priv in raw_hits:
        if any(not (e <= cs or s >= ce) for cs, ce, _ in chosen):
            continue
        chosen.append((s, e, priv))
    chosen.sort(key=lambda x: x[0])
    return chosen


def _subclause_owning_uf_ids(
    sub_fold: str,
    comp_features: list[Any],
    forbidden_groups: list[list[str]],
) -> set[str]:
    """Identify explicit UF-xx component(s) governing a sub-clause, excluding the forbidden target entity itself."""
    owners: set[str] = set()
    forb_stems = {st for grp in forbidden_groups for st in grp}
    for cf in comp_features or []:
        fid = getattr(cf, "feature_id", None) or (cf.get("feature_id") if isinstance(cf, dict) else None)
        if not fid:
            continue
        orig = getattr(cf, "original_user_text", None) or (cf.get("original_user_text") if isinstance(cf, dict) else "")
        en_tr = getattr(cf, "translated_en_name", None) or (cf.get("translated_en_name") if isinstance(cf, dict) else "")
        tr_nm = getattr(cf, "translated_tr_name", None) or (cf.get("translated_tr_name") if isinstance(cf, dict) else "")
        cand_names = [x for x in (orig, en_tr, tr_nm) if x]
        # Skip the forbidden entity component itself (e.g. UF-02 "lithium battery"!)
        is_forbidden_comp = False
        for nm in cand_names:
            ntoks = [t[:5] if len(t) >= 6 else t for t in re.findall(r"[a-z0-9]+", _fold_tr_ascii(nm)) if len(t) >= 3 and t not in _NON_ENTITY_NOISE]
            if ntoks and any(nt in forb_stems for nt in ntoks):
                is_forbidden_comp = True
                break
        if is_forbidden_comp:
            continue
        for nm in cand_names:
            nf = _fold_tr_ascii(nm)
            toks = [t for t in re.findall(r"[a-z0-9]+", nf) if len(t) >= 4 and t not in _NON_ENTITY_NOISE]
            if (nf and nf in sub_fold) or (toks and sum(1 for t in toks if t[:4] in sub_fold) >= max(1, (len(toks) + 1) // 2)):
                owners.add(str(fid))
                break
    return owners


def _is_occurrence_negated_directional(c_fold: str, ms: int, me: int, is_privative: bool) -> bool:
    """
    Directionally check negation strictly governing the target span `(ms, me)`:
    - Privative Turkish suffix (`bataryasız`) -> True.
    - EN pre-nominal cue (`without`, `free of`, `eliminates the need for`, ...) in LEFT window only.
    - EN immediate `-free` / `free` hyphenated suffix right after `me`.
    - TR post-nominal cue (`olmadan`, `kullanmadan`, `gerektirmeyen`, ...) in RIGHT window only.
    """
    if is_privative:
        return True
    left_win = c_fold[max(0, ms - 48) : ms]
    for delim in (",", ";"):
        if delim in left_win:
            left_win = left_win.rsplit(delim, 1)[-1]
    for ng in _EN_PRENOMINAL_NEG_CUES:
        ng_f = _fold_tr_ascii(ng).strip()
        if " " in ng_f or "-" in ng_f:
            if ng_f in left_win:
                # Ensure no finite verb boundary or coordinating 'and' + new verb separates negation from target?
                pos_ng = left_win.rfind(ng_f)
                between = left_win[pos_ng + len(ng_f) :]
                if not re.search(r"\b(?:is|are|was|were|opens|closes|powered|driven|fed|using)\b", between):
                    return True
        else:
            matches = list(re.finditer(rf"(?<!\w){re.escape(ng_f)}(?!\w)", left_win))
            if matches:
                between = left_win[matches[-1].end() :]
                if not re.search(r"\b(?:is|are|was|were|opens|closes|powered|driven|fed|and\s+powered|with)\b", between):
                    return True
    if re.match(r"^-free\b", c_fold[me : me + 6]):
        return True
    right_win = c_fold[me : min(len(c_fold), me + 35)]
    for delim in (",", ";"):
        if delim in right_win:
            right_win = right_win.split(delim, 1)[0]
    for ng in _TR_POSTNOMINAL_NEG_CUES:
        ng_f = _fold_tr_ascii(ng).strip()
        if " " in ng_f:
            if ng_f in right_win:
                return True
        elif re.search(rf"(?<!\w){re.escape(ng_f)}(?!\w)", right_win):
            return True
    return False


def _is_occurrence_positive_predicate(c_fold: str, ms: int, me: int) -> bool:
    """Detect positive presence cue governing `(ms, me)` WITHOUT matching negated phrases like 'without using a battery'."""
    pos_before = c_fold[max(0, ms - 32) : ms]
    for cut in (",", ";"):
        if cut in pos_before:
            pos_before = pos_before.rsplit(cut, 1)[-1]
    pos_after = c_fold[me : min(len(c_fold), me + 22)]
    for cut in (",", ";", " by using ", " via ", " without ", " excluding ", " free of "):
        if cut in pos_after:
            pos_after = pos_after.split(cut, 1)[0]
    # Check pre-target positive cues ignoring those immediately preceded by negation ('without using ...')
    for pc in _POS_WITHOUT_NEG_CUES:
        pc_f = _fold_tr_ascii(pc)
        for m in re.finditer(rf"(?<!\w){re.escape(pc_f)}(?!\w)", pos_before):
            pre_ctx = pos_before[: m.start()]
            if _NEG_GUARD_BEFORE_POS_RE.search(pre_ctx):
                continue
            return True
    # Check post-target Turkish positive cues ('batarya ile', 'batarya içeren', ...)
    for pc in ("ile", "iceren", "beslenen", "kullanan", "kullanarak", "sahip", "barindiran"):
        if re.search(rf"(?<!\w){re.escape(pc)}(?!\w)", pos_after):
            return True
    return False


def _verify_negation_constraint(
    c: StructuredTechnicalConstraint,
    clauses: list[tuple[str, str]],
    component_features: Optional[list[Any]] = None,
) -> ConstraintCheckDetail:
    groups = _negation_target_groups(c)
    target_stems = _target_nouns_for_negation(c)
    comp_feats = list(component_features or [])
    if not groups or not target_stems:
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="MISSING", preserved=False,
            operator="NEGATION", component_or_entity=c.component_or_entity,
            reason=f"Cannot identify target noun for negation '{c.original_user_text}'.",
            issue_code="UC_CONSTRAINT_MISSING_OR_WEAKENED",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text,
            affected_field_path="section_4.independent_claims[claim=1]", affected_claim_number=1,
        )

    qual_eqs: tuple[str, ...] = ()
    if c.qualifier_scope:
        qf = _fold_tr_ascii(c.qualifier_scope)
        for trig_t, eq_t in _QUALIFIER_MAP:
            if any(_fold_tr_ascii(tg) == qf for tg in trig_t):
                qual_eqs = tuple(_fold_tr_ascii(e) for e in eq_t)
                break
        if not qual_eqs:
            qual_eqs = (qf,)

    pos_evidence: list[dict[str, Any]] = []
    neg_evidence: list[dict[str, Any]] = []
    saw_qualifier_mismatch: Optional[tuple[str, str]] = None
    best_preserved: Optional[tuple[str, str]] = None

    for clause_idx, (field_name, clause) in enumerate(clauses):
        is_claim = field_name.startswith("section_4.") or field_name.startswith("claim_")
        sub_parts = [p.strip() for p in _CONTRAST_CLAUSE_SPLIT_RE.split(clause) if p.strip()]
        if not sub_parts:
            sub_parts = [clause]
        for sub_idx, sub_raw in enumerate(sub_parts):
            c_fold = _fold_tr_ascii(sub_raw)
            occs = _find_all_negation_target_matches(c_fold, groups, target_stems)
            if not occs:
                continue
            owners = sorted(_subclause_owning_uf_ids(c_fold, comp_feats, groups))
            for ms, me, is_priv in occs:
                is_neg = _is_occurrence_negated_directional(c_fold, ms, me, is_priv)
                if is_neg:
                    qual_ok = True
                    if qual_eqs:
                        has_qual = any(qe in c_fold for qe in qual_eqs)
                        has_overbroad = any(_fold_tr_ascii(ob) in c_fold for ob in _OVERBROAD_TERMS)
                        if has_overbroad and not has_qual:
                            qual_ok = False
                            saw_qualifier_mismatch = (
                                field_name,
                                f"Negation scope over-broadened: expected qualifier '{c.qualifier_scope}' in '{sub_raw[:160]}'.",
                            )
                        elif not has_qual:
                            qual_ok = False
                            saw_qualifier_mismatch = (
                                field_name,
                                f"Qualifier '{c.qualifier_scope}' missing from negation in '{sub_raw[:160]}'.",
                            )
                    neg_evidence.append({
                        "field_path": field_name,
                        "clause_idx": clause_idx,
                        "sub_idx": sub_idx,
                        "span": [ms, me],
                        "owners": owners,
                        "qualifier_ok": qual_ok,
                        "excerpt": sub_raw[:180],
                    })
                    if qual_ok and (best_preserved is None or (is_claim and not (best_preserved[0].startswith("section_4.") or best_preserved[0].startswith("claim_")))):
                        best_preserved = (field_name, sub_raw[:180])
                elif _is_occurrence_positive_predicate(c_fold, ms, me):
                    pos_evidence.append({
                        "field_path": field_name,
                        "clause_idx": clause_idx,
                        "sub_idx": sub_idx,
                        "span": [ms, me],
                        "owners": owners,
                        "excerpt": sub_raw[:180],
                    })

    # Separate conflicting positive occurrences from legitimately distinct contrasting component scopes!
    same_sentence_conflicts: list[tuple[dict[str, Any], dict[str, Any]]] = []
    cross_clause_conflicts: list[dict[str, Any]] = []
    neg_scoped_owners: set[str] = set()
    for ne in neg_evidence:
        neg_scoped_owners.update(ne.get("owners") or [])
    for pe in pos_evidence:
        pe_owners = set(pe.get("owners") or [])
        # Same sub-clause contradiction (e.g., "powered by a lithium battery without battery operation")
        matched_same_sub = [
            ne for ne in neg_evidence
            if ne["clause_idx"] == pe["clause_idx"] and ne["sub_idx"] == pe["sub_idx"]
        ]
        if matched_same_sub:
            same_sentence_conflicts.append((pe, matched_same_sub[0]))
            continue
        # Contrasting different-component scope (e.g., gateway has battery WHILE sensor operates without battery)
        if pe_owners and neg_scoped_owners and pe_owners.isdisjoint(neg_scoped_owners):
            continue
        cross_clause_conflicts.append(pe)

    if same_sentence_conflicts:
        pe, ne = same_sentence_conflicts[0]
        afp, acn = _field_path_meta(pe["field_path"])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="CONTRADICTED", preserved=False,
            operator="NEGATION", component_or_entity=c.component_or_entity,
            matched_clause=pe["excerpt"],
            reason=(
                f"Same-sentence self-contradiction for '{c.component_or_entity}': both positive "
                f"and negative evidence appear in '{pe['excerpt']}'."
            ),
            issue_code="UC_CONSTRAINT_SAME_SENTENCE_CONTRADICTION",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
            positive_evidence=pos_evidence, negative_evidence=neg_evidence,
        )

    if cross_clause_conflicts and best_preserved is not None:
        pe = cross_clause_conflicts[0]
        afp, acn = _field_path_meta(pe["field_path"])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="CONTRADICTED", preserved=False,
            operator="NEGATION", component_or_entity=c.component_or_entity,
            matched_clause=best_preserved[1],
            reason=f"Target '{c.component_or_entity}' appears positively without negation in '{pe['excerpt']}'.",
            issue_code="UC_CONSTRAINT_CONTRADICTION_ACROSS_CLAIMS",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
            positive_evidence=pos_evidence, negative_evidence=neg_evidence,
        )

    if best_preserved is not None:
        afp, acn = _field_path_meta(best_preserved[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="PRESERVED", preserved=True,
            operator="NEGATION", component_or_entity=c.component_or_entity,
            matched_clause=best_preserved[1],
            reason=f"Negation polarity (and qualifier if required) verified locally in {best_preserved[0]}.",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
            positive_evidence=pos_evidence, negative_evidence=neg_evidence,
        )

    if saw_qualifier_mismatch:
        afp, acn = _field_path_meta(saw_qualifier_mismatch[0])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="QUALIFIER_MISMATCH", preserved=False,
            operator="NEGATION", component_or_entity=c.component_or_entity,
            reason=saw_qualifier_mismatch[1], issue_code="UC_CONSTRAINT_QUALIFIER_MISMATCH",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
            positive_evidence=pos_evidence, negative_evidence=neg_evidence,
        )

    if cross_clause_conflicts:
        pe = cross_clause_conflicts[0]
        afp, acn = _field_path_meta(pe["field_path"])
        return ConstraintCheckDetail(
            uc_id=c.uc_id, status="INVERTED", preserved=False,
            operator="NEGATION", component_or_entity=c.component_or_entity,
            reason=f"Target '{c.component_or_entity}' appears positively without negation in '{pe['excerpt']}'.",
            issue_code="UC_CONSTRAINT_INVERTED",
            linked_uf_id=c.linked_uf_id, source_field=c.source_field,
            original_user_text=c.original_user_text, affected_field_path=afp, affected_claim_number=acn,
            positive_evidence=pos_evidence, negative_evidence=neg_evidence,
        )

    return ConstraintCheckDetail(
        uc_id=c.uc_id, status="MISSING", preserved=False,
        operator="NEGATION", component_or_entity=c.component_or_entity,
        reason=f"Negation constraint '{c.original_user_text}' not preserved in claims/description.",
        issue_code="UC_CONSTRAINT_MISSING_OR_WEAKENED",
        linked_uf_id=c.linked_uf_id, source_field=c.source_field,
        original_user_text=c.original_user_text,
        affected_field_path="section_4.independent_claims[claim=1]", affected_claim_number=1,
        positive_evidence=pos_evidence, negative_evidence=neg_evidence,
    )


def detect_user_input_contradictions(
    fields: list[tuple[str, str]],
    constraints: list[StructuredTechnicalConstraint],
    component_features: list[Any],
) -> list[dict[str, Any]]:
    """
    Detect pre-generation self-contradictions strictly inside the user's own disclosure:
    - A `NEGATION` constraint colliding with a positive component or clause in the SAME scope
      (respecting `qualifier_scope` and distinct contrasting component ownership!).
    - Impossible `BETWEEN` numeric bounds (`low >= high`).
    Does NOT flag distinct actions such as `"opens below 45 kPa and closes above 45 kPa"`.
    """
    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    comp_feats = list(component_features or [])

    for c in constraints:
        if c.operator == "BETWEEN" and c.numeric_value is not None and c.numeric_value_upper is not None:
            if c.numeric_value >= c.numeric_value_upper:
                out.append({
                    "code": "USER_INPUT_SELF_CONTRADICTION",
                    "uc_id": c.uc_id,
                    "entity": c.component_or_entity,
                    "negative_source_field": c.source_field,
                    "negative_clause": c.original_user_text,
                    "positive_source_field": c.source_field,
                    "positive_clause": c.original_user_text,
                    "scope_assessment": "IMPOSSIBLE_NUMERIC_RANGE",
                    "reason": f"Invalid numeric range '{c.original_user_text}' ({c.numeric_value} >= {c.numeric_value_upper}).",
                })
            continue

        if c.operator != "NEGATION":
            continue

        groups = _negation_target_groups(c)
        target_stems = _target_nouns_for_negation(c)
        if not groups or not target_stems:
            continue

        qual_eqs: tuple[str, ...] = ()
        if c.qualifier_scope:
            qf = _fold_tr_ascii(c.qualifier_scope)
            for trig_t, eq_t in _QUALIFIER_MAP:
                if any(_fold_tr_ascii(tg) == qf for tg in trig_t):
                    qual_eqs = tuple(_fold_tr_ascii(e) for e in eq_t)
                    break
            if not qual_eqs:
                qual_eqs = (qf,)

        neg_owners: set[str] = set()
        if c.linked_uf_id:
            # Verify linked_uf_id isn't the forbidden entity component itself
            cand_l = [cf for cf in comp_feats if getattr(cf, "feature_id", None) == c.linked_uf_id]
            if cand_l:
                nm_l = _fold_tr_ascii(getattr(cand_l[0], "original_user_text", ""))
                forb_stems = {st for grp in groups for st in grp}
                if not any(nt in forb_stems for nt in [t[:5] if len(t) >= 6 else t for t in re.findall(r"[a-z0-9]+", nm_l) if len(t) >= 3]):
                    neg_owners.add(str(c.linked_uf_id))
        # Also pull owning component from the FULL source sub-clause containing `c.original_user_text`!
        for fn_s, rtxt_s in fields:
            if fn_s != c.source_field or not rtxt_s:
                continue
            for seg_s, _, _ in _split_clauses(rtxt_s):
                for sub_s in _CONTRAST_CLAUSE_SPLIT_RE.split(seg_s):
                    if _fold_tr_ascii(c.original_user_text) in _fold_tr_ascii(sub_s):
                        neg_owners.update(_subclause_owning_uf_ids(_fold_tr_ascii(sub_s), comp_feats, groups))

        # Check if any positive clause in proposed_solution / working_steps binds this entity to a DISTINCT contrasting component
        distinct_pos_users: set[str] = set()
        same_scope_pos_clause = False
        for fld_name, raw_text in fields:
            if fld_name not in {"proposed_solution", "working_steps"} or not raw_text:
                continue
            for seg, _, _ in _split_clauses(raw_text):
                for part in _CONTRAST_CLAUSE_SPLIT_RE.split(seg):
                    part = part.strip()
                    if not part:
                        continue
                    p_fold = _fold_tr_ascii(part)
                    occs = _find_all_negation_target_matches(p_fold, groups, target_stems)
                    if not occs:
                        continue
                    pos_owners = _subclause_owning_uf_ids(p_fold, comp_feats, groups)
                    for ms, me, is_priv in occs:
                        if _is_occurrence_negated_directional(p_fold, ms, me, is_priv):
                            continue
                        if qual_eqs and not any(qe in p_fold for qe in qual_eqs):
                            continue
                        if _is_occurrence_positive_predicate(p_fold, ms, me):
                            if pos_owners and neg_owners and pos_owners.isdisjoint(neg_owners):
                                distinct_pos_users.update(pos_owners)
                            else:
                                same_scope_pos_clause = True

        # If the user negated entity itself appears in `components` WITHOUT a contradicting qualifier
        # (and is NOT solely scoped to a contrasting component distinct from `neg_owners`) -> flag!
        for fld_name, raw_text in fields:
            if fld_name not in {"components", "proposed_solution", "working_steps"} or not raw_text:
                continue
            if fld_name == "components":
                if distinct_pos_users and not same_scope_pos_clause:
                    continue
                parts = [p.strip() for p in str(raw_text).split(",") if p.strip()]
            else:
                parts = [p.strip() for seg, _, _ in _split_clauses(raw_text) for p in _CONTRAST_CLAUSE_SPLIT_RE.split(seg) if p.strip()]
            for part in parts:
                p_fold = _fold_tr_ascii(part)
                occs = _find_all_negation_target_matches(p_fold, groups, target_stems)
                if not occs:
                    continue
                pos_owners = _subclause_owning_uf_ids(p_fold, comp_feats, groups)
                # Contrasting component scopes (e.g. gateway uses battery while sensor operates without battery)
                if fld_name != "components" and pos_owners and neg_owners and pos_owners.isdisjoint(neg_owners):
                    continue
                for ms, me, is_priv in occs:
                    if _is_occurrence_negated_directional(p_fold, ms, me, is_priv):
                        continue
                    # Respect qualifier_scope: "without external battery" does NOT collide with "internal battery"
                    if qual_eqs and not any(qe in p_fold for qe in qual_eqs):
                        continue
                    if fld_name == "components" or _is_occurrence_positive_predicate(p_fold, ms, me):
                        key = (c.uc_id, fld_name, part[:80].lower())
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        out.append({
                            "code": "USER_INPUT_SELF_CONTRADICTION",
                            "uc_id": c.uc_id,
                            "entity": c.component_or_entity,
                            "negative_source_field": c.source_field,
                            "negative_clause": c.original_user_text,
                            "positive_source_field": fld_name,
                            "positive_clause": part[:180],
                            "scope_assessment": "SAME_SCOPE_CONTRADICTION",
                            "reason": (
                                f"User disclosure specifies '{c.original_user_text}' ({c.source_field}) "
                                f"but also discloses '{part[:120]}' ({fld_name}) within the same scope."
                            ),
                        })
                        break
    return out


def verify_structured_constraints(
    constraints: list[StructuredTechnicalConstraint],
    draft_dict: dict[str, Any],
    *,
    component_features: Optional[list[Any]] = None,
) -> ConstraintVerificationSummary:
    """
    Verify every structured `UC-xx` constraint locally per clause across Section 3 & Section 4.
    Emits exact `affected_field_path` (e.g. `section_3.overview`, `section_4.dependent_claims[claim=2]`).
    """
    if not constraints:
        return ConstraintVerificationSummary(total=0, preserved=0, rate=None, details=[])

    s3 = draft_dict.get("section_3_detailed_description") or {}
    s4 = draft_dict.get("section_4_draft_claims") or {}
    clauses: list[tuple[str, str]] = []
    for ic in (s4.get("independent_claims") or []):
        if isinstance(ic, dict):
            cn = ic.get("claim_number", 1)
            for seg, _, _ in _split_clauses(str(ic.get("claim_text") or "")):
                clauses.append((f"section_4.independent_claims[claim={cn}]", seg))
    for dc in (s4.get("dependent_claims") or []):
        if isinstance(dc, dict):
            cn = dc.get("claim_number", 2)
            for seg, _, _ in _split_clauses(str(dc.get("claim_text") or "")):
                clauses.append((f"section_4.dependent_claims[claim={cn}]", seg))
    for fld in ("overview", "working_mechanism"):
        for seg, _, _ in _split_clauses(str(s3.get(fld) or "")):
            clauses.append((f"section_3.{fld}", seg))

    comp_feats = list(component_features or [])
    details: list[ConstraintCheckDetail] = []
    preserved = 0
    for c in constraints:
        if c.operator == "NEGATION":
            det = _verify_negation_constraint(c, clauses, comp_feats)
        elif c.numeric_value is not None:
            det = _verify_numeric_constraint(c, clauses, comp_feats)
        else:
            det = ConstraintCheckDetail(
                uc_id=c.uc_id, status="MISSING", preserved=False,
                operator=c.operator, component_or_entity=c.component_or_entity,
                reason=f"Unsupported constraint operator '{c.operator}'.",
                issue_code="UC_CONSTRAINT_MISSING_OR_WEAKENED",
            )
        details.append(det)
        if det.preserved:
            preserved += 1

    total = len(constraints)
    return ConstraintVerificationSummary(
        total=total,
        preserved=preserved,
        rate=round(preserved / total, 4) if total > 0 else None,
        details=details,
    )
