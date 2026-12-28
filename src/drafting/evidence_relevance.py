"""Domain-Agnostic Patent Evidence Relevance Layer (PAT-0800-D01-R02 GATE-1).

Prevents generic engineering keywords ("sensor", "battery", "valve", "temperature",
"control") from pulling unrelated cross-domain patents (e.g., physiological earbud
patents for a solar drip-irrigation query) into RAG evidence context.

Design invariants:
- Strictly domain-agnostic across CPC A–H (ZERO irrigation-specific blocklists).
- Unlabeled & deterministic scoring (no trained ML or locked test tuning).
- Zero padding: never adds irrelevant patents just to reach `max_patents`.
- Transparent audit trail of ACCEPTED and REJECTED candidates with exact reasons.
- Optional structured LLM relevance check tagged `AI_EVIDENCE_RELEVANCE` (NOT human truth).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Optional

from src.ml.prf_cpc import estimate_prf_cpcs_unlabeled
from src.retrieval.catalog_search import PatentCatalogSearcher

# Generic cross-domain engineering & patent-boilerplate words that produce false BM25 matches
# across unrelated technical fields when matched alone.
GENERIC_ENGINEERING_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "from", "by", "at",
    "as", "is", "are", "be", "that", "this", "which", "wherein", "comprising", "comprises",
    "including", "includes", "having", "configured", "based", "using", "used", "use", "via",
    "through", "between", "within", "during", "when", "into", "onto", "such", "one", "two",
    "first", "second", "third", "least", "more", "most", "other", "also", "can", "may", "will",
    "further", "said", "according", "thereof", "thereby", "thus", "while", "before", "after",
    "below", "above", "without", "non", "high", "low", "fast", "slow", "real", "time", "new",
    "system", "systems", "method", "methods", "apparatus", "device", "devices", "module",
    "modules", "unit", "units", "assembly", "structure", "element", "component", "components",
    "mechanism", "means", "part", "portion", "section", "stage", "layer", "body", "housing",
    "cover", "frame", "base", "step", "steps", "process", "operation", "mode", "function",
    "sensor", "sensors", "sensing", "probe", "probes", "detector", "detectors", "detecting",
    "detection", "monitor", "monitors", "monitoring", "measure", "measures", "measured",
    "measurement", "measurements", "measuring", "meter", "gauge", "read", "reading", "sample",
    "sampling", "signal", "signals", "data", "information", "value", "values", "level", "rate",
    "output", "input", "response", "feedback", "threshold", "reference", "target", "source",
    "control", "controls", "controlled", "controlling", "controller", "controllers", "automatic",
    "automated", "automates", "dynamic", "adaptive", "smart", "intelligent", "integrated",
    "power", "powered", "energy", "electric", "electrical", "electronic", "battery", "batteries",
    "charge", "charging", "circuit", "circuits", "board", "switch", "switching", "relay",
    "motor", "driver", "actuator", "valve", "valves", "pump", "flow", "fluid", "liquid",
    "water", "air", "gas", "heat", "thermal", "temperature", "temperatures", "pressure",
    "light", "optical", "surface", "speed", "range", "timing", "schedule", "scheduling",
    "network", "wireless", "communication", "communications", "interface", "port", "connection",
    "processing", "processor", "computing", "computer", "software", "hardware", "algorithm",
    "memory", "storage", "display", "user", "remote", "portable", "compact", "flexible",
    "dual", "multi", "single", "inline", "open", "closed", "loop", "active", "passive",
    "change", "changes", "changing", "error", "errors", "loss", "noise", "filter", "filtering",
    "analysis", "analyze", "calculate", "calculated", "adjust", "adjusting", "apply", "applied",
    "generate", "generated", "generating", "provide", "provided", "providing", "emit", "emitting",
    "receive", "receiving", "send", "transmit", "store", "storing", "record", "recording",
    "determine", "determining", "identify", "identifying", "prevent", "preventing", "reduce",
    "reducing", "improve", "improving", "enable", "enabling", "allow", "allowing", "produce",
    "producing", "form", "forming", "connect", "connected", "mounted", "positioned", "aligned",
    "channel", "channels", "path", "window", "line", "zone", "area", "region", "material",
    "type", "cell", "cells", "pack", "array", "node", "nodes", "server", "client", "index",
    "station", "booth", "chamber", "container", "holder", "pair", "set", "plurality",
    # PAT-0800-D01-R04 GATE-3: Domain-agnostic filler, measurement & generic modifier words
    "environmental", "personal", "performance", "optimization", "optimize", "optimized",
    "training", "plan", "plans", "manage", "managing", "management", "history", "center",
    "field", "ground", "side", "placed", "shift", "shifts", "rapid", "outdoor", "indoor",
    "manual", "continuous", "ambient", "regular", "conventional", "traditional", "standard",
    "general", "common", "various", "auxiliary", "main", "primary", "secondary", "external",
    "internal", "rigid", "soft", "sealed", "disposable", "narrow", "wide", "lateral",
    "vertical", "horizontal", "supporting", "provide", "configured", "associated",
    "kpa", "mpa", "mw", "kw", "mv", "kv", "ma", "ms", "ns", "us", "hz", "khz", "mhz", "ghz",
    "nm", "um", "mm", "cm", "km", "ml", "ul", "ppm", "ppb", "db", "dbm", "mah", "wh", "kwh",
})

# Domain-agnostic concept clusters used ONLY to reject patents whose TITLE+ABSTRACT clearly
# belong to a foreign technical domain absent from the user disclosure (CPC A-H balanced).
_FOREIGN_DOMAIN_CLUSTERS: dict[str, frozenset[str]] = {
    "AGRICULTURE_SOIL_IRRIGATION": frozenset({
        "irrigation", "drip irrigation", "soil moisture", "tensiometer", "orchard",
        "fertigation", "sprinkler", "greenhouse", "root zone", "crop watering", "soil probe",
    }),
    "BATTERY_ELECTROCHEMISTRY": frozenset({
        "electrochemical cell", "lithium-ion", "lithium ion", "lifepo4", "electrolyte",
        "cathode", "anode", "battery pack", "secondary battery", "battery separator",
        "fuel cell", "solid-state electrolyte", "contactor weld",
    }),
    "ANATOMY_BIOMEDICAL_CLINICAL": frozenset({
        "tympanic", "earbud", "ear canal", "cochlea", "blood pressure", "pulse wave",
        "arterial", "cardiac", "arrhythmia", "ecg", "eeg", "biopsy", "catheter", "implant",
        "stent", "venous", "serum", "sputum", "semen", "feces", "mucous", "vital signs",
        "photoplethysmography", "wearer physiological", "human body", "patient monitoring",
    }),
    "HUMAN_FITNESS_TRAINING_PERFORMANCE": frozenset({
        "human performance", "performance optimization", "exercise history", "workout",
        "fitness training", "athletic training", "performance plan", "personal training",
        "sports training", "treadmill", "calorie expenditure", "exercise session",
        "training methods", "athlete", "physical activity",
    }),
    "INDUSTRIAL_OPTICAL_INSPECTION": frozenset({
        "line-scan camera", "wafer inspection", "solder joint", "pcb inspection",
        "defect segmentation", "conveyor sorting", "surface crack", "hyperspectral imaging",
    }),
    "DISTRIBUTED_SOFTWARE_STORAGE": frozenset({
        "split-brain", "leader election", "write-ahead log", "quorum consensus",
        "distributed index", "object storage", "key-value store", "api gateway",
        "rate limiting", "plaintext token", "zero-trust", "microservice", "database replication",
    }),
    "ROBOTICS_ACTUATION_MANIPULATION": frozenset({
        "robotic arm", "end-effector", "gripper wrist", "forklift", "pallet handling",
        "manipulator joint", "robotic gripper", "servo wrist", "grasp force",
    }),
    "SPECTROSCOPY_MICROFLUIDICS": frozenset({
        "spectrometer", "cuvette", "absorbance assay", "fluorescence assay",
        "microfluidic cartridge", "lab-on-chip", "chromatography", "pipetting",
    }),
    "CONSUMER_AUDIO_HEADSET": frozenset({
        "earbud", "headset", "ear hook", "acoustic aperture", "hearing aid",
        "earphone", "in-ear", "noise cancelling headphone",
    }),
    "FOOD_PREPARATION_KITCHEN": frozenset({
        "food preparation", "cooking apparatus", "kitchen appliance", "beverage dispenser",
        "frying", "oven cavity", "microwave oven", "refrigerator", "baking",
    }),
}


def _detect_foreign_domain_mismatch(
    query_text_low: str,
    doc_title_abstract_low: str,
    title_specific_overlap: int,
) -> list[str]:
    """
    Domain-agnostic check: reject candidate patents whose title+abstract strongly activate
    a technical domain cluster completely absent from the user disclosure AND whose title
    shares zero specific stems with the user's specific terms.
    """
    if title_specific_overlap >= 2:
        return []
    user_active: set[str] = set()
    for dom, phrases in _FOREIGN_DOMAIN_CLUSTERS.items():
        if any(ph in query_text_low for ph in phrases):
            user_active.add(dom)
    mismatches: list[str] = []
    for dom, phrases in _FOREIGN_DOMAIN_CLUSTERS.items():
        if dom in user_active:
            continue
        matched = [ph for ph in phrases if ph in doc_title_abstract_low]
        if matched and title_specific_overlap == 0:
            mismatches.append(f"FOREIGN_DOMAIN_TITLE_MISMATCH({dom}:{matched[0]})")
    return mismatches

# Keep Turkish connectors out of technical term extraction too
_TR_NOISE_WORDS: frozenset[str] = frozenset({
    "ve", "ile", "bir", "için", "icin", "olan", "olarak", "göre", "gore", "daha",
    "bu", "şu", "su", "veya", "ya", "da", "de", "mi", "mu", "mı", "mü", "üzere",
    "uzere", "tabanlı", "tabanli", "çalışan", "calisan", "kullanan", "sağlayan",
    "sistem", "sistemi", "yöntem", "yöntemi", "düzeneği", "duzenegi", "cihazı",
    "cihazi", "modülü", "modulu", "birimi", "adım", "adim",
})

_TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+(?:-[a-z0-9çğıöşü]+)?", re.IGNORECASE)
_LIGHT_STEM_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ities", "ity", "ages", "age", "ers", "er", "ies", "es", "s")


def _collapse_doubled_consonant(base: str) -> str:
    """Collapse English doubled final consonant after suffix stripping (e.g. 'slipp'->'slip', 'gripp'->'grip')."""
    if len(base) >= 4 and base[-1] == base[-2] and base[-1] in "bcdfglmnprstz":
        return base[:-1]
    return base


def _light_stem(tok: str) -> str:
    """Domain-agnostic deterministic English stemmer for singular/plural, gerund, agent-noun & nominalization variants."""
    t = (tok or "").lower().strip()
    if len(t) <= 4 or any(ch.isdigit() for ch in t):
        return t
    for suf in _LIGHT_STEM_SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            base = t[: -len(suf)]
            if suf == "ies":
                return base + "y"
            if suf in {"age", "ages", "ing", "ings", "er", "ers"}:
                base = _collapse_doubled_consonant(base)
            # Only strip -ing/-er/-age on short stems if original has >= 6 chars (avoids mangling 'ring', 'spring', 'water')
            if len(base) < 4 and suf in {"er", "ers", "ing", "ings", "es", "s"} and len(t) < 6:
                continue
            return base
    return t


def _tokenize_content(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "") if len(m.group(0)) >= 2]


def _is_specific_term(tok: str) -> bool:
    low = tok.lower()
    if low in GENERIC_ENGINEERING_STOPWORDS or low in _TR_NOISE_WORDS:
        return False
    if low.isdigit() or len(low) < 3:
        return False
    st = _light_stem(low)
    if st in GENERIC_ENGINEERING_STOPWORDS:
        return False
    return True


@dataclass
class QueryTechnicalProfile:
    """Weighted, domain-agnostic technical signature extracted from a user invention/query."""

    title_specific_terms: list[str]
    component_specific_terms: list[str]
    body_specific_terms: list[str]
    all_specific_terms: list[str]
    specific_stems: set[str]
    component_stems: set[str]
    title_stems: set[str]
    technical_bigrams: list[str]
    term_weights: dict[str, float]
    estimated_prf_cpcs: list[str] = field(default_factory=list)
    query_context_low: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title_specific_terms": self.title_specific_terms,
            "component_specific_terms": self.component_specific_terms,
            "body_specific_terms": self.body_specific_terms,
            "all_specific_terms": self.all_specific_terms,
            "technical_bigrams": self.technical_bigrams,
            "estimated_prf_cpcs": self.estimated_prf_cpcs,
        }


@dataclass
class EvidenceRelevanceScore:
    """Auditable deterministic relevance decision for a single patent passage candidate."""

    publication_number: str
    chunk_id: str
    section_type: str
    official_title: str
    bm25_score: float
    accepted: bool
    decision: str  # ACCEPTED | REJECTED
    composite_relevance_score: float
    specific_term_overlap_count: int
    specific_term_coverage: float
    matched_specific_terms: list[str]
    phrase_match_count: int
    matched_phrases: list[str]
    title_alignment_score: float
    passage_component_coverage: float
    cpc_alignment_score: float
    rejection_reasons: list[str] = field(default_factory=list)
    source: str = "DETERMINISTIC_RELEVANCE_FILTER_V1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_query_technical_profile(
    query_text_en: str,
    *,
    invention_dict: Optional[dict[str, Any]] = None,
    structured_en: Optional[dict[str, Any]] = None,
    catalog_searcher: Optional[PatentCatalogSearcher] = None,
    use_prf_cpc: bool = True,
) -> QueryTechnicalProfile:
    """
    Extract weighted specific terms and technical bigrams without domain hardcoding.

    PAT-0800-D01-R03 fix (Finding E):
    - ZERO `.isascii()` checks! Field weighting (`title` w=3.0, `components` w=2.5,
      `body` w=1.5) is IDENTICAL for Turkish and English when `structured_en` is supplied.
    """
    title_text = ""
    comp_text = ""
    body_text = query_text_en or ""

    if structured_en:
        title_text = str(structured_en.get("title_en") or "")
        comps_val = structured_en.get("components_en") or {}
        if isinstance(comps_val, dict):
            comp_text = " ".join(str(v) for v in comps_val.values())
        elif isinstance(comps_val, list):
            comp_text = " ".join(str(v) for v in comps_val)
        body_parts = [
            str(structured_en.get("problem_en") or ""),
            str(structured_en.get("solution_en") or ""),
            str(structured_en.get("steps_en") or ""),
            query_text_en or "",
        ]
        body_text = " ".join(p for p in body_parts if p)
    elif invention_dict:
        # Use explicit detected language (NOT .isascii()!)
        from src.drafting.language import detect_text_language
        inv_title = str(invention_dict.get("title") or "")
        inv_comps = " ".join(str(c) for c in (invention_dict.get("components") or []))
        if detect_text_language(f"{inv_title} {inv_comps}") == "en":
            title_text = inv_title
            comp_text = inv_comps

    title_toks = _tokenize_content(title_text)
    comp_toks = _tokenize_content(comp_text)
    body_toks = _tokenize_content(body_text)

    title_spec: list[str] = []
    comp_spec: list[str] = []
    body_spec: list[str] = []
    term_weights: dict[str, float] = {}

    for tok in title_toks:
        if _is_specific_term(tok):
            st = _light_stem(tok)
            if tok not in title_spec:
                title_spec.append(tok)
            term_weights[st] = max(term_weights.get(st, 0.0), 3.0)

    for tok in comp_toks:
        if _is_specific_term(tok):
            st = _light_stem(tok)
            if tok not in comp_spec:
                comp_spec.append(tok)
            term_weights[st] = max(term_weights.get(st, 0.0), 2.5)

    for tok in body_toks:
        if _is_specific_term(tok):
            st = _light_stem(tok)
            if tok not in body_spec:
                body_spec.append(tok)
            term_weights[st] = max(term_weights.get(st, 0.0), 1.5)

    # Multi-word technical bigrams (at least 1 genuinely domain-specific non-generic term!)
    _weak_sensor_heads = {"sensor", "sensors", "module", "modules", "unit", "units", "device", "devices", "system", "systems", "method", "methods", "apparatus", "element", "assembly", "probe", "probes"}
    def _extract_bigrams(tokens: list[str]) -> list[str]:
        bgs: list[str] = []
        noise = {"a", "an", "the", "of", "to", "in", "on", "for", "with", "from", "by", "and", "or", "is", "are", "at", "as", "into", "via", "that", "this", "using", "used", "such", "said", "comprising", "wherein", "without", "below", "above", "within", "between"}
        for i in range(len(tokens) - 1):
            a, b = tokens[i], tokens[i + 1]
            if a in noise or b in noise or a in _TR_NOISE_WORDS or b in _TR_NOISE_WORDS:
                continue
            if a.isdigit() or b.isdigit() or len(a) < 3 or len(b) < 3:
                continue
            a_spec, b_spec = _is_specific_term(a), _is_specific_term(b)
            if not (a_spec or b_spec):
                continue
            # Avoid inflating weak modifier + generic head ("environmental sensor") as sole phrase anchor
            if (a in _weak_sensor_heads and not b_spec) or (b in _weak_sensor_heads and not a_spec):
                continue
            bg = f"{a} {b}"
            if bg not in bgs:
                bgs.append(bg)
        return bgs

    bigrams: list[str] = []
    for src_toks in (title_toks, comp_toks, body_toks):
        for bg in _extract_bigrams(src_toks):
            if bg not in bigrams:
                bigrams.append(bg)
            if len(bigrams) >= 25:
                break

    all_spec: list[str] = []
    seen_st: set[str] = set()
    for lst in (title_spec, comp_spec, body_spec):
        for t in lst:
            st = _light_stem(t)
            if st not in seen_st:
                seen_st.add(st)
                all_spec.append(t)

    # Auxiliary unlabeled CPC estimation via existing Layer-A PRF helper
    prf_cpcs: list[str] = []
    if use_prf_cpc and catalog_searcher is not None and (query_text_en or "").strip():
        try:
            est = estimate_prf_cpcs_unlabeled(
                query_text_en,
                catalog_searcher=catalog_searcher,
                top_k_catalog=15,
                min_freq=2,
                top_n=3,
            )
            if not est.fallback_used:
                prf_cpcs = list(est.prefixes)
        except Exception:
            prf_cpcs = []

    return QueryTechnicalProfile(
        title_specific_terms=title_spec,
        component_specific_terms=comp_spec,
        body_specific_terms=body_spec,
        all_specific_terms=all_spec,
        specific_stems=seen_st,
        component_stems={_light_stem(t) for t in comp_spec},
        title_stems={_light_stem(t) for t in title_spec},
        technical_bigrams=bigrams,
        term_weights=term_weights,
        estimated_prf_cpcs=prf_cpcs,
        query_context_low=f"{title_text} {comp_text} {body_text}".lower(),
    )


def _cpc_prefix4(code: str) -> str:
    c = re.sub(r"\s+", "", str(code or "")).upper()
    return c[:4] if len(c) >= 4 else c


def score_evidence_candidate(
    profile: QueryTechnicalProfile,
    *,
    publication_number: str,
    official_title: str,
    passage_text: str,
    section_type: str,
    chunk_id: str,
    patent_cpcs: list[str],
    bm25_score: float,
    min_relevance_threshold: float = 0.22,
) -> EvidenceRelevanceScore:
    """
    Deterministically score whether a candidate passage is technically relevant enough
    to enter RAG context. Generic-only matches ("sensor", "battery", "valve") are rejected.
    """
    title_low = (official_title or "").lower()
    pass_low = (passage_text or "").lower()
    combined_low = f"{title_low} {pass_low}"

    title_toks = _tokenize_content(official_title)
    pass_toks = _tokenize_content(passage_text)
    title_stems_doc = {_light_stem(t) for t in title_toks}
    pass_stems_doc = {_light_stem(t) for t in pass_toks}
    doc_stems = title_stems_doc | pass_stems_doc

    matched_stems = sorted(profile.specific_stems & doc_stems)
    matched_terms = [t for t in profile.all_specific_terms if _light_stem(t) in doc_stems]

    # R04 anti-inflation guard: floor denominator at 4.5 so 1-2 weak terms in sparse queries
    # cannot artificially score 1.0 weighted coverage!
    sorted_anchor_weights = sorted(
        (profile.term_weights.get(st, 1.5) for st in profile.specific_stems),
        reverse=True,
    )
    top_k_anchors = sorted_anchor_weights[: min(len(sorted_anchor_weights), 10)]
    total_weight = max(4.5, sum(top_k_anchors))
    matched_weight = sum(profile.term_weights.get(st, 1.5) for st in matched_stems)
    weighted_spec_cov = min(1.0, matched_weight / total_weight)

    # Phrase / technical bigram matches (singular/plural tolerant on 2nd token)
    matched_phrases: list[str] = []
    for bg in profile.technical_bigrams:
        parts = bg.split()
        if len(parts) != 2:
            continue
        p1, p2 = parts
        s1, s2 = _light_stem(p1), _light_stem(p2)
        pat = re.compile(rf"\b{re.escape(p1)}\w*\s+{re.escape(p2)}\w*\b", re.IGNORECASE)
        if bg in combined_low or pat.search(combined_low):
            matched_phrases.append(bg)
        elif (s1 in pass_stems_doc and s2 in pass_stems_doc) or (s1 in title_stems_doc and s2 in title_stems_doc):
            # Only treat as exact phrase if contiguous within 3 tokens
            w_pat = re.compile(rf"\b{re.escape(s1)}\w*\W+(?:\w+\W+){{0,2}}{re.escape(s2)}\w*\b", re.IGNORECASE)
            if w_pat.search(combined_low):
                matched_phrases.append(bg)

    # Title alignment (specific terms & phrases appearing in official patent title)
    if profile.title_stems:
        title_hit = len(profile.title_stems & title_stems_doc) / len(profile.title_stems)
        any_spec_in_title = len(profile.specific_stems & title_stems_doc) / max(1, min(len(profile.specific_stems), 6))
        title_align = min(1.0, max(title_hit, 0.7 * any_spec_in_title))
    else:
        title_align = min(1.0, len(profile.specific_stems & title_stems_doc) / max(1, min(len(profile.specific_stems), 4)))

    # Passage component coverage (fraction of user component specific terms covered in passage)
    if profile.component_stems:
        comp_cov = len(profile.component_stems & doc_stems) / len(profile.component_stems)
    else:
        comp_cov = min(1.0, len(matched_stems) / max(1, min(len(profile.specific_stems), 5)))

    # Auxiliary unlabeled CPC alignment (never dominates — weight 0.15)
    doc_cpc4 = {_cpc_prefix4(c) for c in (patent_cpcs or []) if c}
    prf_set = set(profile.estimated_prf_cpcs or [])
    cpc_align = (len(doc_cpc4 & prf_set) / len(prf_set)) if (prf_set and doc_cpc4) else 0.0

    phrase_bonus = min(1.0, len(matched_phrases) / 2.0)
    composite = round(
        min(
            1.0,
            0.35 * weighted_spec_cov
            + 0.25 * phrase_bonus
            + 0.15 * title_align
            + 0.15 * comp_cov
            + 0.10 * cpc_align,
        ),
        4,
    )

    # Deterministic, domain-agnostic acceptance gate
    reasons: list[str] = []
    q_spec_n = len(profile.specific_stems)
    ov_n = len(matched_stems)
    ph_n = len(matched_phrases)

    if q_spec_n == 0:
        reasons.append("NO_SPECIFIC_TERMS_IN_QUERY")
    else:
        has_sufficient_anchor = (
            ov_n >= 2
            or (q_spec_n <= 3 and ov_n >= 1 and ph_n >= 1 and title_align > 0.0)
        )
        if not has_sufficient_anchor:
            if ov_n == 0:
                reasons.append("GENERIC_WORDS_ONLY_ZERO_SPECIFIC_OVERLAP")
            else:
                reasons.append("INSUFFICIENT_SPECIFIC_ANCHOR_SINGLE_TERM_NO_PHRASE")
        if composite < float(min_relevance_threshold):
            reasons.append(f"BELOW_RELEVANCE_THRESHOLD({composite:.3f}<{min_relevance_threshold:.3f})")

    # Domain-agnostic foreign-domain title/abstract mismatch rejection
    if title_low:
        title_ov_n = len(profile.specific_stems & title_stems_doc)
        q_ctx = profile.query_context_low or " ".join(profile.all_specific_terms).lower()
        for fm_reason in _detect_foreign_domain_mismatch(q_ctx, title_low, title_ov_n):
            reasons.append(fm_reason)

    # Guard against passage-only generic drift where passage shares 0 specific stems and title shares 0
    if ov_n == 0 and "GENERIC_WORDS_ONLY_ZERO_SPECIFIC_OVERLAP" not in reasons:
        reasons.append("ZERO_SPECIFIC_TERM_OVERLAP")

    accepted = len(reasons) == 0
    return EvidenceRelevanceScore(
        publication_number=publication_number,
        chunk_id=chunk_id,
        section_type=section_type,
        official_title=official_title,
        bm25_score=round(float(bm25_score), 4),
        accepted=accepted,
        decision="ACCEPTED" if accepted else "REJECTED",
        composite_relevance_score=composite,
        specific_term_overlap_count=ov_n,
        specific_term_coverage=round(weighted_spec_cov, 4),
        matched_specific_terms=matched_terms[:12],
        phrase_match_count=ph_n,
        matched_phrases=matched_phrases[:8],
        title_alignment_score=round(title_align, 4),
        passage_component_coverage=round(comp_cov, 4),
        cpc_alignment_score=round(cpc_align, 4),
        rejection_reasons=reasons,
        source="MECHANICAL_PROXY_RELEVANCE_FILTER_V2",
    )


def score_patent_level_relevance(
    profile: QueryTechnicalProfile,
    *,
    publication_number: str,
    official_title: str,
    abstract_text: str,
    candidate_passages: list[dict[str, Any]],
    patent_cpcs: list[str],
    bm25_score: float,
    min_relevance_threshold: float = 0.22,
) -> tuple[EvidenceRelevanceScore, Optional[dict[str, Any]]]:
    """
    Separate PATENT-level relevance (title + abstract + best passage + auxiliary CPC)
    from PASSAGE-level relevance so valid patents with relevant titles/abstracts are
    evaluated fairly while unrelated noise stays rejected.
    """
    combined_header = f"{official_title or ''} {abstract_text or ''}".strip()
    best_score: Optional[EvidenceRelevanceScore] = None
    best_ch: Optional[dict[str, Any]] = None
    for ch in (candidate_passages or [])[:12]:
        so = score_evidence_candidate(
            profile,
            publication_number=publication_number,
            official_title=combined_header or official_title,
            passage_text=str(ch.get("text") or ""),
            section_type=str(ch.get("section") or "DESCRIPTION").upper(),
            chunk_id=str(ch.get("chunk_id") or ""),
            patent_cpcs=patent_cpcs,
            bm25_score=bm25_score,
            min_relevance_threshold=min_relevance_threshold,
        )
        # Restore true official title for audit readability
        so.official_title = official_title
        if best_score is None or (
            (1 if so.accepted else 0, so.composite_relevance_score, so.phrase_match_count)
            > (1 if best_score.accepted else 0, best_score.composite_relevance_score, best_score.phrase_match_count)
        ):
            best_score = so
            best_ch = ch
    if best_score is None:
        empty = score_evidence_candidate(
            profile,
            publication_number=publication_number,
            official_title=official_title,
            passage_text=abstract_text or "",
            section_type="ABSTRACT",
            chunk_id="NONE",
            patent_cpcs=patent_cpcs,
            bm25_score=bm25_score,
            min_relevance_threshold=min_relevance_threshold,
        )
        return empty, None
    return best_score, best_ch


def score_passage_level_relevance(
    profile: QueryTechnicalProfile,
    *,
    publication_number: str,
    official_title: str,
    passage_text: str,
    section_type: str,
    chunk_id: str,
    patent_cpcs: list[str],
    bm25_score: float,
    min_passage_threshold: float = 0.14,
) -> EvidenceRelevanceScore:
    """Ensure an individual passage entering LLM context actually carries query-specific anchors."""
    so = score_evidence_candidate(
        profile,
        publication_number=publication_number,
        official_title="",  # passage-only check prevents irrelevant passage riding on title!
        passage_text=passage_text,
        section_type=section_type,
        chunk_id=chunk_id,
        patent_cpcs=patent_cpcs,
        bm25_score=bm25_score,
        min_relevance_threshold=min_passage_threshold,
    )
    so.official_title = official_title
    # Also allow a rich passage with >= 1 exact domain phrase OR >= 2 specific stems even if below composite threshold
    if not so.accepted and (so.specific_term_overlap_count >= 2 or so.phrase_match_count >= 1):
        # Clear ONLY the generic anchor/threshold reason if it still has real specific overlap and no foreign mismatch
        non_soft = [r for r in so.rejection_reasons if "FOREIGN_DOMAIN" in r or "ZERO_SPECIFIC" in r or "NO_SPECIFIC" in r]
        if not non_soft and so.composite_relevance_score >= 0.08:
            so.accepted = True
            so.decision = "ACCEPTED"
            so.rejection_reasons = []
    return so


AI_RELEVANCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["verdicts"],
    "additionalProperties": False,
    "properties": {
        "verdicts": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "required": ["publication_number", "relevant", "reason"],
                "additionalProperties": False,
                "properties": {
                    "publication_number": {"type": "string"},
                    "relevant": {"type": "boolean"},
                    "reason": {"type": "string", "maxLength": 180},
                },
            },
        }
    },
}


def run_ai_evidence_relevance_check(
    invention: dict[str, Any],
    candidates: list[dict[str, Any]],
    llm_provider: Any,
    *,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """
    Optional short structured relevance check via local LLM.
    Explicitly labeled `AI_EVIDENCE_RELEVANCE` — NEVER treated as human ground truth!
    """
    from src.drafting.llm_provider import LLMRequest

    if llm_provider is None or not candidates:
        return {
            "source": "AI_EVIDENCE_RELEVANCE",
            "is_human_ground_truth": False,
            "status": "SKIPPED_NO_PROVIDER_OR_CANDIDATES",
            "verdicts": [],
        }

    inv_summary = (
        f"Title: {invention.get('title', '')}\n"
        f"Problem: {invention.get('technical_problem', '')}\n"
        f"Solution: {invention.get('proposed_solution', '')}\n"
        f"Components: {', '.join(str(c) for c in (invention.get('components') or []))}"
    )
    cand_lines = []
    for c in candidates[:8]:
        snip = str(c.get("passage_preview") or c.get("original_text") or "")[:240].replace("\n", " ")
        cand_lines.append(
            f"- {c.get('publication_number')} | Title: {c.get('official_title', '')} | Snippet: {snip}"
        )

    sys_prompt = (
        "You are a strict patent evidence relevance gatekeeper. Decide whether each candidate patent "
        "actually addresses the SAME technical domain/mechanism as the user's invention — NOT merely "
        "sharing generic words like 'sensor', 'battery', 'valve', or 'temperature'. "
        "Output ONLY valid JSON matching the schema."
    )
    usr_prompt = (
        f"USER INVENTION:\n{inv_summary}\n\n"
        "CANDIDATE PATENTS:\n" + "\n".join(cand_lines) + "\n\n"
        "Judge relevance (true/false) for each publication_number with a short 1-sentence reason."
    )
    req = LLMRequest(
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        output_language="en",
        mode="RAG",
        temperature=0.0,
        max_tokens=450,
        repeat_penalty=1.1,
        response_format="json",
        response_schema=AI_RELEVANCE_SCHEMA,
        schema_version="AI_EVIDENCE_RELEVANCE_V1",
        seed=42,
        timeout_sec=timeout_sec,
    )
    resp = llm_provider.generate(req)
    if not resp.ok or resp.done_reason == "length":
        return {
            "source": "AI_EVIDENCE_RELEVANCE",
            "is_human_ground_truth": False,
            "status": "LLM_FAILED_OR_TRUNCATED",
            "error_code": resp.error_code or resp.done_reason,
            "verdicts": [],
        }
    try:
        parsed = json.loads(resp.raw_text.strip())
        verdicts = parsed.get("verdicts") or []
        return {
            "source": "AI_EVIDENCE_RELEVANCE",
            "is_human_ground_truth": False,
            "status": "OK",
            "model_id": resp.model_id,
            "model_digest_full": resp.model_version,
            "latency_ms": resp.latency_ms,
            "verdicts": verdicts,
        }
    except Exception as exc:
        return {
            "source": "AI_EVIDENCE_RELEVANCE",
            "is_human_ground_truth": False,
            "status": f"PARSE_ERROR:{type(exc).__name__}",
            "verdicts": [],
        }
