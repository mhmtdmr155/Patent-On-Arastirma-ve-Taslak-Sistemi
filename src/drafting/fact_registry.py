"""User Disclosure Fact Registry (PAT-0800-D01-R02 GATE-2).

Stores ONLY facts explicitly disclosed by the user with immutable `UF-xx` identifiers,
source fields, and character spans. Model suggestions/inferences are strictly barred
from being labeled `USER_DISCLOSED_VERIFIED`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import re
from typing import Any, Optional

from src.drafting.constraint_verifier import detect_user_input_contradictions, extract_structured_constraints
from src.drafting.language import detect_text_language
from src.drafting.relation_verifier import StructuredTechnicalRelation, extract_structured_relations

REGISTRY_VERSION = "USER_DISCLOSURE_REGISTRY_V4"

_NUMERIC_SPEC_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|kPa|MPa|bar|mV|kV|mA|mW|kW|mAh|Ah|Wh|kWh|Hz|kHz|MHz|GHz|nm|µm|um|mm|cm|m|ms|ns|µs|°C|ppm|ppb|dBm|dB|s|req/s)\b",
    re.IGNORECASE,
)


@dataclass
class UserDisclosureFeature:
    """Single verifiable feature/fact extracted strictly from user-submitted disclosure text."""

    feature_id: str  # e.g. UF-01, UF-S01, UF-P01, UF-SOL01, UF-N01
    original_user_text: str
    normalized_feature_name: str
    feature_type: str  # COMPONENT | WORKING_STEP | TECHNICAL_PROBLEM | PROPOSED_SOLUTION | NUMERIC_SPEC
    source_field: str  # components | working_steps | technical_problem | proposed_solution
    original_text_span: dict[str, int]  # {"start": i, "end": j} within source_field text
    user_confirmed_status: str = "USER_DISCLOSED_VERIFIED"
    translated_en_name: Optional[str] = None
    translated_tr_name: Optional[str] = None
    structured_constraint: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UserDisclosureRegistry:
    """Immutable-ID source-of-truth registry derived strictly from user invention fields."""

    registry_version: str
    source_language: str
    title: str
    technical_problem: str
    proposed_solution: str
    working_steps: str
    features: list[UserDisclosureFeature]
    relations: list[StructuredTechnicalRelation] = field(default_factory=list)
    input_contradictions: list[dict[str, Any]] = field(default_factory=list)
    unverified_suggestions: list[dict[str, Any]] = field(default_factory=list)
    registry_sha256: str = ""

    def component_feature_ids(self) -> list[str]:
        return [f.feature_id for f in self.features if f.feature_type == "COMPONENT"]

    def constraint_features(self) -> list[UserDisclosureFeature]:
        return [f for f in self.features if f.feature_type == "CONSTRAINT"]

    def constraint_feature_ids(self) -> list[str]:
        return [f.feature_id for f in self.features if f.feature_type == "CONSTRAINT"]

    def all_feature_ids(self) -> list[str]:
        return [f.feature_id for f in self.features]

    def feature_by_id(self) -> dict[str, UserDisclosureFeature]:
        return {f.feature_id: f for f in self.features}

    def component_features(self) -> list[UserDisclosureFeature]:
        return [f for f in self.features if f.feature_type == "COMPONENT"]

    def to_dict(self) -> dict[str, Any]:
        measured_quantities = []
        for f in self.constraint_features():
            sc = f.structured_constraint if isinstance(f.structured_constraint, dict) else {}
            if sc.get("physical_quantity") and sc.get("physical_quantity") != "absence":
                measured_quantities.append({
                    "uc_id": f.feature_id,
                    "physical_quantity": sc.get("physical_quantity"),
                    "component_or_entity": sc.get("component_or_entity"),
                    "operator": sc.get("operator"),
                    "numeric_value": sc.get("numeric_value"),
                    "numeric_value_upper": sc.get("numeric_value_upper"),
                    "unit": sc.get("unit"),
                    "linked_uf_id": sc.get("linked_uf_id"),
                })
        return {
            "registry_version": self.registry_version,
            "source_language": self.source_language,
            "title": self.title,
            "technical_problem": self.technical_problem,
            "proposed_solution": self.proposed_solution,
            "working_steps": self.working_steps,
            "features": [f.to_dict() for f in self.features],
            "relations": [r.to_dict() for r in self.relations],
            "input_contradictions": list(self.input_contradictions),
            "measured_quantities": measured_quantities,
            "unverified_suggestions": list(self.unverified_suggestions),
            "registry_sha256": self.registry_sha256,
        }


def _norm_feature_name(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _split_working_steps(raw_steps: str) -> list[tuple[str, int, int]]:
    txt = (raw_steps or "").strip()
    if not txt:
        return []
    # Split on numbered step markers ("1. ...", "2. ...") or sentences/newlines
    parts = list(re.finditer(r"(?:\d+\s*[\.\)]\s*)?[^.\n;]+(?:\.[^.\n;]{0,20})?", txt))
    out: list[tuple[str, int, int]] = []
    # Prefer numbered markers when present
    numbered = list(re.finditer(r"(?:^|\s)(\d+\s*[\.\)]\s*)(.+?)(?=(?:\s\d+\s*[\.\)]\s*)|$)", txt, re.DOTALL))
    if len(numbered) >= 2:
        for m in numbered:
            seg = m.group(2).strip()
            if len(seg) >= 3:
                start = m.start(2)
                out.append((seg, start, start + len(seg)))
        return out
    for m in parts:
        seg = m.group(0).strip()
        if len(seg) >= 5:
            out.append((seg, m.start(), m.end()))
    return out or [(txt, 0, len(txt))]


def _compute_registry_hash(reg: UserDisclosureRegistry) -> str:
    blob = json.dumps(
        {
            "version": reg.registry_version,
            "lang": reg.source_language,
            "title": reg.title,
            "features": [f.to_dict() for f in reg.features],
            "relations": [r.to_dict() for r in reg.relations],
            "input_contradictions": list(reg.input_contradictions),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest().lower()


# Domain-agnostic constraint extraction patterns (negations, min/max bounds, conditional triggers)
_CONSTRAINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NEGATION", re.compile(r"(?:[^\s,.;]{2,}\s+){0,3}(?:olmadan|kullanmadan|içermeyen|icermeyen|bulundurmayan|saklamadan|gerektirmeyen|haricinde|olmayan)\b|\b(?:without|free\s+of|no\s+external|excluding|non-storing|does\s+not\s+(?:store|use|require|contain))\s+(?:[^\s,.;]+\s*){1,3}", re.IGNORECASE)),
    ("BOUND", re.compile(r"(?:\d+(?:[.,]\d+)?\s*(?:%|kPa|MPa|bar|mV|kV|mA|mW|kW|mAh|Ah|Wh|kWh|Hz|kHz|MHz|GHz|nm|µm|um|mm|cm|m|ms|ns|µs|°C|ppm|ppb|dBm|dB|s|saat|gün|istek/s|req/s)?\s*(?:altında|altındaki|altinda|üzerinde|üzerindeki|uzerinde|içinde|içerisinde|icinde|en\s+az|en\s+fazla|kadar|arasında|arasındaki|arasinda))|\b(?:below|under|above|over|within|between|at\s+least|at\s+most|less\s+than|greater\s+than|sub-\d+)\s+(?:[^\s,.;]+\s*){1,3}", re.IGNORECASE)),
    ("CONDITIONAL", re.compile(r"\b(?:algılandığında|algilandiginda|tespit\s+edildiğinde|aşıldığında|düştüğünde|durumunda|olduğunda|halinde)\b|\b(?:when|whenever|upon\s+detecting|if\s+exceeding|if\s+below)\s+(?:[^\s,.;]+\s*){1,4}", re.IGNORECASE)),
)


def _extract_constraints_from_fields(fields: list[tuple[str, str]]) -> list[UserDisclosureFeature]:
    constraints: list[UserDisclosureFeature] = []
    seen_norms: set[str] = set()
    c_idx = 0
    for fld_name, fld_text in fields:
        if not fld_text:
            continue
        for c_kind, pat in _CONSTRAINT_PATTERNS:
            for m in pat.finditer(fld_text):
                raw_seg = re.sub(r"\s+", " ", m.group(0).strip(" ,.;:"))
                if len(raw_seg) < 5:
                    continue
                # Avoid tiny standalone conditional words ("halinde") without context
                if c_kind == "CONDITIONAL" and len(raw_seg.split()) == 1:
                    s0 = max(0, m.start() - 35)
                    e0 = min(len(fld_text), m.end() + 25)
                    raw_seg = re.sub(r"\s+", " ", fld_text[s0:e0].strip(" ,.;:"))
                norm_seg = _norm_feature_name(raw_seg)
                if norm_seg in seen_norms:
                    continue
                seen_norms.add(norm_seg)
                c_idx += 1
                constraints.append(
                    UserDisclosureFeature(
                        feature_id=f"UC-{c_idx:02d}",
                        original_user_text=raw_seg,
                        normalized_feature_name=norm_seg,
                        feature_type="CONSTRAINT",
                        source_field=fld_name,
                        original_text_span={"start": m.start(), "end": m.end()},
                        user_confirmed_status="USER_DISCLOSED_VERIFIED",
                    )
                )
    return constraints


def build_user_disclosure_registry(
    invention: dict[str, Any],
    *,
    source_language: Optional[str] = None,
) -> UserDisclosureRegistry:
    """
    Construct a deterministic `UserDisclosureRegistry` strictly from user-submitted fields.
    NEVER fabricates components or attributes unstated features as USER_DISCLOSED.
    """
    title = str(invention.get("title") or "").strip()
    problem = str(invention.get("technical_problem") or "").strip()
    solution = str(invention.get("proposed_solution") or "").strip()
    steps_raw = str(invention.get("working_steps") or "").strip()
    comps = [str(c).strip() for c in (invention.get("components") or []) if str(c).strip()]
    joined_comps = ", ".join(comps)

    combined = " ".join([title, problem, solution, joined_comps, steps_raw])
    lang = source_language if source_language in {"tr", "en"} else detect_text_language(combined)

    features: list[UserDisclosureFeature] = []
    # Components: UF-01 .. UF-k
    cursor = 0
    for idx, comp in enumerate(comps, start=1):
        pos = joined_comps.find(comp, cursor)
        if pos < 0:
            pos = 0
        span = {"start": pos, "end": pos + len(comp)}
        cursor = pos + len(comp)
        features.append(
            UserDisclosureFeature(
                feature_id=f"UF-{idx:02d}",
                original_user_text=comp,
                normalized_feature_name=_norm_feature_name(comp),
                feature_type="COMPONENT",
                source_field="components",
                original_text_span=span,
                user_confirmed_status="USER_DISCLOSED_VERIFIED",
            )
        )

    # Technical problem: UF-P01
    if problem:
        features.append(
            UserDisclosureFeature(
                feature_id="UF-P01",
                original_user_text=problem,
                normalized_feature_name=_norm_feature_name(problem),
                feature_type="TECHNICAL_PROBLEM",
                source_field="technical_problem",
                original_text_span={"start": 0, "end": len(problem)},
                user_confirmed_status="USER_DISCLOSED_VERIFIED",
            )
        )

    # Proposed solution: UF-SOL01
    if solution:
        features.append(
            UserDisclosureFeature(
                feature_id="UF-SOL01",
                original_user_text=solution,
                normalized_feature_name=_norm_feature_name(solution),
                feature_type="PROPOSED_SOLUTION",
                source_field="proposed_solution",
                original_text_span={"start": 0, "end": len(solution)},
                user_confirmed_status="USER_DISCLOSED_VERIFIED",
            )
        )

    # Working steps: UF-S01..
    for s_idx, (seg, st, en) in enumerate(_split_working_steps(steps_raw), start=1):
        features.append(
            UserDisclosureFeature(
                feature_id=f"UF-S{s_idx:02d}",
                original_user_text=seg,
                normalized_feature_name=_norm_feature_name(seg),
                feature_type="WORKING_STEP",
                source_field="working_steps",
                original_text_span={"start": st, "end": en},
                user_confirmed_status="USER_DISCLOSED_VERIFIED",
            )
        )

    # Explicit numeric specs disclosed by the user: UF-N01..
    seen_specs: set[str] = set()
    n_idx = 0
    for fld_name, fld_text in (
        ("title", title),
        ("technical_problem", problem),
        ("proposed_solution", solution),
        ("components", joined_comps),
        ("working_steps", steps_raw),
    ):
        for m in _NUMERIC_SPEC_RE.finditer(fld_text):
            raw_sp = m.group(0).strip()
            norm_sp = _norm_feature_name(raw_sp)
            if norm_sp not in seen_specs:
                seen_specs.add(norm_sp)
                n_idx += 1
                features.append(
                    UserDisclosureFeature(
                        feature_id=f"UF-N{n_idx:02d}",
                        original_user_text=raw_sp,
                        normalized_feature_name=norm_sp,
                        feature_type="NUMERIC_SPEC",
                        source_field=fld_name,
                        original_text_span={"start": m.start(), "end": m.end()},
                        user_confirmed_status="USER_DISCLOSED_VERIFIED",
                    )
                )

    # Mandatory structured technical constraints, negations, bounds (UC-01..)
    comp_feats_only = [f for f in features if f.feature_type == "COMPONENT"]
    structured_uc_list = extract_structured_constraints(
        [
            ("title", title),
            ("technical_problem", problem),
            ("proposed_solution", solution),
            ("components", joined_comps),
            ("working_steps", steps_raw),
        ],
        comp_feats_only,
        source_language=lang,
    )
    for sc_obj in structured_uc_list:
        features.append(
            UserDisclosureFeature(
                feature_id=sc_obj.uc_id,
                original_user_text=sc_obj.original_user_text,
                normalized_feature_name=_norm_feature_name(sc_obj.original_user_text),
                feature_type="CONSTRAINT",
                source_field=sc_obj.source_field,
                original_text_span=dict(sc_obj.original_text_span),
                user_confirmed_status="USER_DISCLOSED_VERIFIED",
                translated_en_name=sc_obj.verified_translation,
                structured_constraint=sc_obj.to_dict(),
            )
        )

    # Explicit domain-agnostic technical relationships (UR-01..)
    extracted_relations = extract_structured_relations(
        [
            ("title", title),
            ("technical_problem", problem),
            ("proposed_solution", solution),
            ("components", joined_comps),
            ("working_steps", steps_raw),
        ],
        comp_feats_only,
        source_language=lang,
    )

    # Pre-generation user input self-contradictions (same-scope negation/positive or invalid range)
    input_contras = detect_user_input_contradictions(
        [
            ("title", title),
            ("technical_problem", problem),
            ("proposed_solution", solution),
            ("components", joined_comps),
            ("working_steps", steps_raw),
        ],
        structured_uc_list,
        comp_feats_only,
    )

    reg = UserDisclosureRegistry(
        registry_version=REGISTRY_VERSION,
        source_language=lang,
        title=title,
        technical_problem=problem,
        proposed_solution=solution,
        working_steps=steps_raw,
        features=features,
        relations=extracted_relations,
        input_contradictions=input_contras,
        unverified_suggestions=[],
    )
    reg.registry_sha256 = _compute_registry_hash(reg)
    return reg


def registry_from_dict(data: Any) -> Optional[UserDisclosureRegistry]:
    """Reconstruct a `UserDisclosureRegistry` from its exported dict (or return existing instance)."""
    if isinstance(data, UserDisclosureRegistry):
        return data
    if not isinstance(data, dict):
        return None
    if "features" not in data and "relations" not in data:
        return None
    from dataclasses import fields as _dc_fields

    feat_fields = {f.name for f in _dc_fields(UserDisclosureFeature)}
    rel_fields = {f.name for f in _dc_fields(StructuredTechnicalRelation)}
    features = [
        UserDisclosureFeature(**{k: v for k, v in fd.items() if k in feat_fields})
        for fd in (data.get("features") or [])
        if isinstance(fd, dict) and fd.get("feature_id")
    ]
    relations = [
        StructuredTechnicalRelation(**{k: v for k, v in rd.items() if k in rel_fields})
        for rd in (data.get("relations") or [])
        if isinstance(rd, dict) and rd.get("ur_id")
    ]
    return UserDisclosureRegistry(
        registry_version=str(data.get("registry_version") or REGISTRY_VERSION),
        source_language=str(data.get("source_language") or "tr"),
        title=str(data.get("title") or ""),
        technical_problem=str(data.get("technical_problem") or ""),
        proposed_solution=str(data.get("proposed_solution") or ""),
        working_steps=str(data.get("working_steps") or ""),
        features=features,
        relations=relations,
        input_contradictions=list(data.get("input_contradictions") or []),
        unverified_suggestions=list(data.get("unverified_suggestions") or []),
        registry_sha256=str(data.get("registry_sha256") or ""),
    )


def verify_feature_in_user_disclosure(candidate_text: str, invention: dict[str, Any]) -> bool:
    """
    Check whether a candidate feature actually exists in the user's raw disclosure.
    Prevents model-inferred features from being mislabeled as `USER_DISCLOSED_VERIFIED`.
    """
    cand = _norm_feature_name(candidate_text)
    if len(cand) < 2:
        return False
    blob = _norm_feature_name(
        " ".join([
            str(invention.get("title") or ""),
            str(invention.get("technical_problem") or ""),
            str(invention.get("proposed_solution") or ""),
            " ".join(str(c) for c in (invention.get("components") or [])),
            str(invention.get("working_steps") or ""),
        ])
    )
    if cand in blob:
        return True
    # Conservative token containment: all non-trivial words (>=3 chars) must appear in user disclosure
    cand_toks = [t for t in re.findall(r"[^\W_]+", cand, re.UNICODE) if len(t) >= 3]
    if not cand_toks:
        return False
    blob_toks = set(re.findall(r"[^\W_]+", blob, re.UNICODE))
    return all(t in blob_toks for t in cand_toks)


def attach_tr_en_feature_translations(
    registry: UserDisclosureRegistry,
    en_translations: dict[str, str],
) -> UserDisclosureRegistry:
    """Attach English translations to existing `UF-xx`/`UC-xx` entries WITHOUT mutating feature IDs."""
    for feat in registry.features:
        en_val = en_translations.get(feat.feature_id)
        if en_val and str(en_val).strip():
            clean_en = str(en_val).strip()
            feat.translated_en_name = clean_en
            if isinstance(feat.structured_constraint, dict):
                feat.structured_constraint["verified_translation"] = clean_en
    registry.registry_sha256 = _compute_registry_hash(registry)
    return registry


def attach_en_tr_feature_translations(
    registry: UserDisclosureRegistry,
    tr_translations: dict[str, str],
) -> UserDisclosureRegistry:
    """Attach verified Turkish translations to existing `UF-xx`/`UC-xx` entries WITHOUT mutating feature IDs."""
    for feat in registry.features:
        tr_val = tr_translations.get(feat.feature_id)
        if tr_val and str(tr_val).strip():
            clean_tr = str(tr_val).strip()
            feat.translated_tr_name = clean_tr
            if isinstance(feat.structured_constraint, dict):
                feat.structured_constraint["verified_translation_tr"] = clean_tr
    registry.registry_sha256 = _compute_registry_hash(registry)
    return registry


def record_unverified_suggestion(
    registry: UserDisclosureRegistry,
    suggestion_text: str,
    *,
    reason: str = "MODEL_INFERRED_NOT_IN_USER_DISCLOSURE",
) -> None:
    """Record a model-proposed idea separately from verified user-disclosed features."""
    txt = (suggestion_text or "").strip()
    if txt:
        registry.unverified_suggestions.append({
            "text": txt,
            "origin": "MODEL_SUGGESTION_UNVERIFIED",
            "reason": reason,
        })


def format_registry_for_prompt(
    registry: UserDisclosureRegistry,
    *,
    include_relations: bool = False,
    output_language: Optional[str] = None,
) -> str:
    """Format verified user disclosure features cleanly with `UF-xx` IDs for modular Stages C & D."""
    lines = [
        f"USER DISCLOSURE FACT REGISTRY ({registry.registry_version}, lang={registry.source_language}):",
        f"- Title: {registry.title}",
        f"- [UF-P01] Technical Problem: {registry.technical_problem}",
        f"- [UF-SOL01] Proposed Solution: {registry.proposed_solution}",
        "- Verified User Components (ONLY these may be labeled USER_DISCLOSED):",
    ]
    for f in registry.component_features():
        en_note = f" (en: {f.translated_en_name})" if f.translated_en_name else ""
        tr_note = f" (tr: {f.translated_tr_name})" if (output_language == "tr" and registry.source_language == "en" and f.translated_tr_name) else ""
        lines.append(f"  * [{f.feature_id}] {f.original_user_text}{en_note}{tr_note}")
    steps = [f for f in registry.features if f.feature_type == "WORKING_STEP"]
    if steps:
        lines.append("- Working Steps:")
        for st in steps:
            lines.append(f"  * [{st.feature_id}] {st.original_user_text}")
    nums = [f for f in registry.features if f.feature_type == "NUMERIC_SPEC"]
    if nums:
        lines.append("- User-Disclosed Numeric Specs (ONLY these numbers may appear in claims/description):")
        lines.append("  * " + ", ".join(f"[{n.feature_id}] {n.original_user_text}" for n in nums))
    cons = registry.constraint_features()
    if cons:
        lines.append("- Mandatory Technical Constraints & Negations (MUST preserve exact value, SI unit, operator direction, entity & polarity):")
        for c in cons:
            sc_dict = c.structured_constraint if isinstance(c.structured_constraint, dict) else None
            if sc_dict:
                op = sc_dict.get("operator", "")
                val = sc_dict.get("numeric_raw") or sc_dict.get("numeric_value")
                unit = sc_dict.get("unit") or ""
                ent = sc_dict.get("component_or_entity") or ""
                qty = sc_dict.get("physical_quantity") or ""
                qual = f" [{sc_dict['qualifier_scope']}]" if sc_dict.get("qualifier_scope") else ""
                val_part = f" {op} {val}{(' ' + unit) if unit else ''}" if val is not None else f" {op}{qual}"
                qty_note = f", quantity: {qty}" if qty else ""
                en_c = f" | en: {c.translated_en_name}" if (c.translated_en_name and c.translated_en_name != c.original_user_text) else ""
                tr_c = f" | tr: {c.translated_tr_name}" if (output_language == "tr" and registry.source_language == "en" and c.translated_tr_name and c.translated_tr_name != c.original_user_text) else ""
                lines.append(f"  * [{c.feature_id}]{val_part} (entity: {ent}{qty_note}) raw=\"{c.original_user_text}\"{en_c}{tr_c}")
            else:
                en_c = f" (en: {c.translated_en_name})" if c.translated_en_name else ""
                lines.append(f"  * [{c.feature_id}] {c.original_user_text}{en_c}")
    if include_relations and registry.relations:
        # Prioritize mandatory geometric relations first, then key signal/control relations (keep compact!)
        mand_rels = [r for r in registry.relations if r.mandatory_in_claims]
        other_rels = [r for r in registry.relations if not r.mandatory_in_claims and r.relation_type in {"SPATIAL_GEOMETRIC", "SIGNAL_DATA_FLOW"}][:4]
        show_rels = mand_rels + other_rels
        if show_rels:
            lines.append("- Disclosed Technical Relations (preserve geometric placements and interactions faithfully; DO NOT print UF/UC/UR tags inside prose or claims):")
            for r in show_rels:
                lines.append(f"  * {r.to_prompt_summary(output_language=output_language)}")
    return "\n".join(lines)
