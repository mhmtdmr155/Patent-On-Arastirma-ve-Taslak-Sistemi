"""
Multi-Label Domain Classifier and CPC/IPC Parser for Patent Metadata (PAT-0600-D01 / PAT-0610-D01).

Fixes Gate A5:
- Safely parses CPC/IPC codes from string, list, tuple, set, numpy ndarray, or pyarrow arrays.
- Preserves original raw CPC/IPC codes without inventing slash positions.
- Normalizes BOTH source codes and prefix rules consistently (strip spaces and slashes, uppercase)
  for comparison only.
- Keeps CPC and IPC codes separated.
- Multi-label architecture allows a single document to carry multiple tags without duplication.
"""

import re
from typing import Any, Optional

DOMAIN_METADATA = {
    "DOMAIN_01": {
        "id": "DOMAIN_01",
        "name": "Smart Irrigation and Soil Moisture Sensors",
        "cpc_prefixes": ["A01G25", "A01G27", "A01G29", "E02B13"],
        "keywords": [r"\birrigation\b", r"\bsoil\s+moisture\b", r"\bsoil\s+sensor\b", r"\bwatering\s+control\b"],
    },
    "DOMAIN_02": {
        "id": "DOMAIN_02",
        "name": "Battery Management Systems and Energy Storage",
        "cpc_prefixes": ["H01M", "H02J7", "B60L58", "H02H7/18"],
        "keywords": [r"\bbattery\b", r"\blithium\b", r"\bbms\b", r"\bcell\s+balance\b", r"\belectrochem\w+\s+cell\b", r"\bstate\s+of\s+charge\b"],
    },
    "DOMAIN_03": {
        "id": "DOMAIN_03",
        "name": "Wearable Health Sensors and Physiological Monitoring",
        "cpc_prefixes": ["A61B5", "G16H", "A61N1", "A61B5/02", "A61B5/04", "A61B5/11"],
        "keywords": [r"\bwearable\b", r"\bphysiological\b", r"\bvital\s+sign\b", r"\bphotoplethysmograph\w*\b", r"\bppg\b", r"\becg\b", r"\bheart\s+rate\b", r"\bbody-worn\b"],
    },
    "DOMAIN_04": {
        "id": "DOMAIN_04",
        "name": "Industrial Machine Vision and Automated Defect Detection",
        "cpc_prefixes": ["G01N21", "G06T7", "B07C5", "G01B11"],
        "keywords": [r"\bdefect\s+inspect\w*\b", r"\bmachine\s+vision\b", r"\boptical\s+sort\w*\b", r"\bsurface\s+defect\b", r"\bautomated\s+inspect\w*\b"],
    },
    "DOMAIN_05": {
        "id": "DOMAIN_05",
        "name": "Software and Information Systems",
        "cpc_prefixes": ["G06F8", "G06F9", "G06F11", "G06F16", "G06F21", "H04L67"],
        "keywords": [r"\bsoftware\b", r"\bsource\s+code\b", r"\bvulnerability\b", r"\bcompiler\b", r"\bdatabase\b", r"\boperating\s+system\b", r"\bcloud\s+comput\w*\b"],
    },
    "DOMAIN_06": {
        "id": "DOMAIN_06",
        "name": "Technology, IoT, and Autonomous Robotics",
        "cpc_prefixes": ["B25J", "G05B", "H04W", "H04L", "G05D1", "B60W"],
        "keywords": [r"\brobot\w*\b", r"\bmanipulat\w*\s+arm\b", r"\bforce\s+feedback\b", r"\biot\b", r"\bautonomous\s+vehicle\b", r"\bwireless\s+network\b"],
    },
    "DOMAIN_07": {
        "id": "DOMAIN_07",
        "name": "Science, Materials, and Chemical Research Technology",
        "cpc_prefixes": ["G01N", "B01D", "B01J", "C12M", "C07", "C08", "C12Q"],
        "keywords": [r"\bspectroscop\w*\b", r"\bchemical\s+process\b", r"\bnanomaterial\b", r"\bchromatograph\w*\b", r"\bmolecular\b", r"\bassimilat\w*\b"],
    },
}

DOMAIN_DEFINITIONS = DOMAIN_METADATA

# Standard patent classification code validation (supports both slashed e.g. A01G25/16 and compact e.g. A61K3334)
CLASSIFICATION_CODE_PATTERN = re.compile(r"^[A-HY]\d{2}[A-Z]\d{1,4}(?:/\d{1,6}|\d{2,6})?$", re.IGNORECASE)


def normalize_classification_for_comparison(code: str) -> str:
    """Normalizes a CPC/IPC code strictly for prefix comparison (strip spaces and slashes, uppercase)."""
    if not code or not isinstance(code, str):
        return ""
    return code.replace("/", "").replace(" ", "").strip().upper()


def is_valid_classification_code(code: str) -> bool:
    """Validates basic CPC/IPC class syntax without inventing missing slashes."""
    if not code or not isinstance(code, str):
        return False
    cleaned = code.replace(" ", "").strip().upper()
    return bool(CLASSIFICATION_CODE_PATTERN.match(cleaned))


def parse_classification_codes(raw_value: Any) -> list[str]:
    """
    Safely parses CPC or IPC codes from heterogeneous types:
    - None / NaN -> []
    - list / tuple / set -> flattened string items
    - numpy.ndarray / pyarrow array (.tolist()) -> flattened items
    - string -> handles comma/semicolon-separated strings and bracketed stringified lists
    Preserves original raw code representation without fabricating slashes.
    """
    if raw_value is None:
        return []

    # Handle numpy/pyarrow arrays or pandas Series
    if hasattr(raw_value, "tolist") and not isinstance(raw_value, (str, bytes)):
        raw_value = raw_value.tolist()

    raw_items: list[str] = []
    if isinstance(raw_value, (list, tuple, set)):
        for elem in raw_value:
            if elem is not None:
                s = str(elem).strip()
                if s and s.lower() not in {"nan", "none", "null"}:
                    raw_items.append(s)
    elif isinstance(raw_value, str):
        s = raw_value.strip()
        if not s or s.lower() in {"nan", "none", "null", "[]"}:
            return []
        # Handle stringified Python/numpy lists e.g. "['H01M10/44', 'B60L58/10']" or "['H01M1044' 'B60L5810']"
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            # Split on commas or whitespace between quoted/unquoted tokens
            tokens = re.findall(r"[A-HY]\d{2}[A-Z][A-Z0-9/]*", inner, re.IGNORECASE)
            raw_items.extend(tokens)
        else:
            for part in re.split(r"[,;]+", s):
                p = part.strip().strip("'\"")
                if p and p.lower() not in {"nan", "none", "null"}:
                    raw_items.append(p)
    else:
        # Scalar float NaN check
        s = str(raw_value).strip()
        if s and s.lower() not in {"nan", "none", "null"}:
            raw_items.append(s)

    # Deduplicate preserving order
    seen: set[str] = set()
    cleaned_codes: list[str] = []
    for item in raw_items:
        code = item.strip().upper()
        if not code or code in seen:
            continue
        if is_valid_classification_code(code):
            seen.add(code)
            cleaned_codes.append(code)
    return cleaned_codes


def classify_document(
    title: str,
    cpc_codes: Any,
    abstract: str = "",
    ipc_codes: Any = None,
) -> list[dict[str, Any]]:
    """
    Assigns zero or more domain tags to a patent document based on CPC/IPC codes and title/abstract text.
    If no specific starting domains match, assigns 'OTHER_TECHNICAL_DOMAIN'.
    Uses normalized slashless comparison consistently for both source codes and prefix rules.
    """
    matched_tags: list[dict[str, Any]] = []
    text_corpus = f"{title or ''} {abstract or ''}".lower()

    parsed_cpcs = parse_classification_codes(cpc_codes)
    parsed_ipcs = parse_classification_codes(ipc_codes)
    all_codes = parsed_cpcs + [c for c in parsed_ipcs if c not in parsed_cpcs]
    comp_codes = [(raw_c, normalize_classification_for_comparison(raw_c)) for raw_c in all_codes]

    for domain_id, cfg in DOMAIN_METADATA.items():
        is_matched = False
        confidence = 0.80
        match_source: list[str] = []

        # Normalized prefix rules (consistent with compact HUPD and slashed Google/USPTO codes)
        norm_prefixes = [normalize_classification_for_comparison(p) for p in cfg["cpc_prefixes"]]

        for raw_c, comp_c in comp_codes:
            for prefix in norm_prefixes:
                if prefix and comp_c.startswith(prefix):
                    is_matched = True
                    confidence = 0.92
                    match_source.append(f"CLASS:{raw_c}")
                    break
            if is_matched:
                break

        # Check title / text keywords
        for kw_pattern in cfg["keywords"]:
            if re.search(kw_pattern, text_corpus):
                is_matched = True
                confidence = max(confidence, 0.88)
                match_source.append("TEXT_KEYWORD")
                break

        if is_matched:
            matched_tags.append({
                "domain_id": domain_id,
                "domain_name": cfg["name"],
                "tag_confidence": confidence,
                "assigned_by": "HEURISTIC_CLASSIFICATION_AND_TEXT_MAPPING",
                "evidence_sources": ";".join(match_source),
            })

    if not matched_tags:
        matched_tags.append({
            "domain_id": "OTHER_TECHNICAL_DOMAIN",
            "domain_name": "General Technical Domain",
            "tag_confidence": 0.50,
            "assigned_by": "FALLBACK_GENERAL_CLASSIFICATION",
            "evidence_sources": "UNCLASSIFIED_CPC_OR_TEXT",
        })

    return matched_tags
