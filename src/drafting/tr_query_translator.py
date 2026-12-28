"""Turkish-to-English Technical Query Translation & Extraction (`T1–T6`, PAT-0800-D01-R01 GATE-4).

Compares 6 transparent query-preparation strategies:
- T1: Raw Turkish query (no translation)
- T2: Production 44-term glossary (`src/retrieval/catalog_search.py`, untouched)
- T3: Extended drafting glossary (`DRAFTING_EXTENDED_TR_GLOSSARY_V1`)
- T4: Local LLM faithful TR -> EN technical query translation (strict no-fabrication prompt)
- T5: Local LLM structured technical term extraction (JSON schema)
- T6: Hybrid deterministic glossary + LLM translation preserving numbers, units, acronyms, and negations

Fallback guarantee: whenever the local LLM is unavailable, times out, or produces invalid output,
T4/T5/T6 cleanly fall back to T3 (`DRAFTING_EXTENDED_TR_GLOSSARY_V1`) with `fallback_used=True`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
import time
from typing import Any, Optional

from src.drafting.language import (
    extract_preserved_acronyms_and_units,
    prepare_retrieval_query,
)
from src.drafting.llm_provider import BaseLLMProvider, LLMRequest
from src.retrieval.catalog_search import normalize_turkish_technical_query

_NUMBER_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|kPa|MPa|bar|mV|kV|mA|mW|kW|mAh|Ah|Wh|kWh|Hz|kHz|MHz|GHz|nm|µm|um|mm|cm|ms|ns|°C|ppm|dBm|dB)?\b",
    re.IGNORECASE,
)

TRANSLATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["english_query"],
    "additionalProperties": False,
    "properties": {
        "english_query": {"type": "string", "minLength": 2},
    },
}

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["technical_terms_en", "constraints_or_negations_en", "preserved_acronyms_units"],
    "additionalProperties": False,
    "properties": {
        "technical_terms_en": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "constraints_or_negations_en": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "preserved_acronyms_units": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
    },
}


@dataclass
class TranslatedQueryResult:
    """Normalized output of any T1–T6 query preparation method."""

    method_id: str  # T1 | T2 | T3 | T4 | T5 | T6
    original_tr_query: str
    retrieval_query_en: str
    translation_latency_ms: float
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    unsupported_terms_count: int = 0
    preserved_numbers_units: list[str] = field(default_factory=list)
    preserved_acronyms: list[str] = field(default_factory=list)
    number_unit_preservation_rate: Optional[float] = None
    llm_input_tokens: Optional[int] = None
    llm_output_tokens: Optional[int] = None
    constraint_markers_total: int = 0
    constraint_markers_preserved: int = 0
    constraint_preservation_rate: Optional[float] = None
    detected_query_language: str = "tr"
    already_translated_to_en: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Domain-agnostic constraint/negation markers tracked across TR->EN query translation.
_TR_EN_CONSTRAINT_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("olmadan", "kullanmadan", "içermeyen", "bulundurmayan", "yokluğu", "haricinde", "siz", "sız", "suz", "süz"), ("without", "no ", "free", "less", "non-", "excluding", "absent")),
    (("altında", "altındaki", "az olan", "düşük"), ("below", "under", "less than", "lower than", "<")),
    (("üzerinde", "üzerindeki", "fazla olan", "yüksek"), ("above", "over", "greater than", "exceeding", ">")),
    (("içinde", "içerisinde", "kadar"), ("within", "in under", "at most", "up to")),
    (("arasında", "arasındaki"), ("between", "from ", "range")),
)


def _evaluate_constraint_preservation(src_tr: str, out_en: str) -> tuple[int, int, Optional[float]]:
    low_src = (src_tr or "").lower()
    low_out = (out_en or "").lower()
    total = 0
    hits = 0
    for tr_triggers, en_equivalents in _TR_EN_CONSTRAINT_GROUPS:
        # Check word-level triggers (avoid suffix false hits like "siz" inside unrelated words)
        matched = False
        for trig in tr_triggers:
            if len(trig) <= 3:
                continue
            if re.search(rf"(?<!\w){re.escape(trig)}(?!\w)", low_src):
                matched = True
                break
        if matched:
            total += 1
            if any(eq in low_out for eq in en_equivalents):
                hits += 1
    rate = round(hits / total, 4) if total > 0 else None
    return total, hits, rate


def prepare_unified_retrieval_query(
    invention_or_text: dict[str, Any] | str,
    *,
    query_language: str = "auto",
    tr_method: str = "T6",
    llm_provider: Optional[BaseLLMProvider] = None,
    timeout_sec: float = 60.0,
) -> TranslatedQueryResult:
    """
    Single shared query-preparation API used identically by BOTH UI (`rag_draft_view.py`)
    AND benchmarks (`run_pat0800_r02_experiments.py`).

    - Preserves ALL 5 invention fields INCLUDING `working_steps`.
    - Detects Turkish vs English using `detect_text_language()` (NOT diacritics-only!).
    - Applies `tr_method` (`T1`–`T6`, default `T6` hybrid with automatic `T3` fallback).
    - Sets `already_translated_to_en=True` so downstream `build_evidence_bundle` does NOT
      re-run Turkish glossary stripping over already-translated English queries.
    - Tracks both numeric/unit AND constraint/negation preservation honestly.
    """
    from src.drafting.language import detect_text_language

    if isinstance(invention_or_text, dict):
        comps = invention_or_text.get("components") or []
        parts = [
            str(invention_or_text.get("title") or "").strip(),
            str(invention_or_text.get("technical_problem") or "").strip(),
            str(invention_or_text.get("proposed_solution") or "").strip(),
            ", ".join(str(c).strip() for c in comps if str(c).strip()),
            str(invention_or_text.get("working_steps") or "").strip(),
        ]
        flat_text = "\n".join(p for p in parts if p)
    else:
        flat_text = str(invention_or_text or "").strip()

    detected = detect_text_language(flat_text)
    resolved_lang = detected if query_language == "auto" else (query_language if query_language in {"tr", "en"} else detected)

    if resolved_lang == "en":
        src_nums = _extract_numeric_tokens(flat_text)
        src_acros = extract_preserved_acronyms_and_units(flat_text)
        return TranslatedQueryResult(
            method_id="EN_PASSTHROUGH",
            original_tr_query=flat_text,
            retrieval_query_en=flat_text,
            translation_latency_ms=0.0,
            fallback_used=False,
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acros,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, flat_text),
            detected_query_language=detected,
            already_translated_to_en=True,
        )

    res = prepare_turkish_query_method(flat_text, tr_method, llm_provider=llm_provider, timeout_sec=timeout_sec)
    c_tot, c_hit, c_rate = _evaluate_constraint_preservation(flat_text, res.retrieval_query_en)
    res.constraint_markers_total = c_tot
    res.constraint_markers_preserved = c_hit
    res.constraint_preservation_rate = c_rate
    res.detected_query_language = detected
    res.already_translated_to_en = True
    if c_tot > 0 and c_hit < c_tot:
        res.warnings.append(f"CONSTRAINT_NEGATION_LOSS: preserved {c_hit}/{c_tot} markers.")
    if res.fallback_used:
        res.warnings.append(f"TRANSLATION_FALLBACK_TO_T3: {res.fallback_reason}")
    return res


# ----------------------------------------------------------------------
# PAT-0800-D01-R03 GATE-2: Structured TR->EN Translation + UC-xx Constraint Preservation
# ----------------------------------------------------------------------

_STRUCTURED_TR_EN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "title_en",
        "problem_en",
        "solution_en",
        "components_en",
        "steps_en",
        "constraints_en",
    ],
    "additionalProperties": False,
    "properties": {
        "title_en": {"type": "string", "minLength": 2},
        "problem_en": {"type": "string", "minLength": 4},
        "solution_en": {"type": "string", "minLength": 4},
        "components_en": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["feature_id", "english_name"],
                "additionalProperties": False,
                "properties": {
                    "feature_id": {"type": "string"},
                    "english_name": {"type": "string", "minLength": 2},
                },
            },
        },
        "steps_en": {"type": "string", "minLength": 4},
        "constraints_en": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["feature_id", "english_constraint"],
                "additionalProperties": False,
                "properties": {
                    "feature_id": {"type": "string"},
                    "english_constraint": {"type": "string", "minLength": 3},
                },
            },
        },
    },
}

_BILINGUAL_CONSTRAINT_REPAIRS: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (("olmadan", "kullanmadan", "içermeyen", "icermeyen", "saklamadan", "gerektirmeyen"), ("without", "no ", "free", "excluding", "does not"), "without"),
    (("altında", "altındaki", "altinda"), ("below", "under", "less than", "<"), "below"),
    (("üzerinde", "üzerindeki", "uzerinde"), ("above", "over", "greater than", "exceeding", ">"), "above"),
    (("içinde", "içerisinde", "icinde"), ("within", "at most", "up to"), "within"),
    (("arasında", "arasındaki", "arasinda"), ("between", "range"), "between"),
    (("en az",), ("at least", "minimum", "min"), "at least"),
    (("en fazla",), ("at most", "maximum", "max"), "at most"),
    (("algılandığında", "tespit edildiğinde", "aşıldığında", "durumunda"), ("when", "upon", "if", "whenever"), "when"),
)


@dataclass
class StructuredEnglishQuery:
    """Field-preserving English representation keeping immutable `UF-xx` and `UC-xx` IDs."""

    source_language: str
    method_used: str  # EN_DIRECT | LLM_STRUCTURED_TR_EN | GLOSSARY_FALLBACK_TR_EN
    title_en: str
    problem_en: str
    solution_en: str
    components_en: dict[str, str]  # UF-xx -> English component name
    steps_en: str
    constraints_en: dict[str, str]  # UC-xx -> English constraint clause
    preserved_acronyms_units: list[str]
    retrieval_query_en: str
    user_disclosed_terms: list[str]
    retrieval_expansion_terms: list[str]
    number_unit_preservation_rate: Optional[float]
    constraints_total: int
    constraints_preserved: int
    constraint_preservation_rate: Optional[float]
    constraint_repair_applied: bool = False
    constraint_verification_details: list[dict[str, Any]] = field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _verify_and_repair_uc_constraints(
    tr_constraints: list[Any],
    constraints_en: dict[str, str],
    full_en_blob: str,
) -> tuple[dict[str, str], int, int, Optional[float], bool, list[dict[str, Any]], list[str]]:
    """Verify every UC-xx negation/bound/conditional direction; apply deterministic repair if dropped."""
    repaired_map = dict(constraints_en)
    repair_applied = False
    details: list[dict[str, Any]] = []
    warnings: list[str] = []
    total = 0
    preserved = 0
    blob_low = (full_en_blob or "").lower()

    for uc in tr_constraints:
        fid = uc.feature_id
        orig_txt = uc.original_user_text
        orig_low = orig_txt.lower()
        target_en = str(repaired_map.get(fid) or "").strip()
        target_low = target_en.lower()
        nums = _extract_numeric_tokens(orig_txt)

        required_rules: list[tuple[tuple[str, ...], str]] = []
        for tr_trigs, en_eqs, repair_kw in _BILINGUAL_CONSTRAINT_REPAIRS:
            if any(re.search(rf"(?<!\w){re.escape(tg)}(?!\w)", orig_low) for tg in tr_trigs):
                required_rules.append((en_eqs, repair_kw))

        if not required_rules and not nums:
            continue

        total += 1
        missing_kws: list[str] = []
        for en_eqs, repair_kw in required_rules:
            if not any(eq in target_low for eq in en_eqs) and not any(eq in blob_low for eq in en_eqs):
                missing_kws.append(repair_kw)
        missing_nums = [
            n for n in nums
            if n.lower().replace(",", ".") not in target_low.replace(",", ".")
            and n.lower().replace(",", ".") not in blob_low.replace(",", ".")
        ]

        if missing_kws or missing_nums:
            # Deterministic bilingual repair preserves the direction & exact numeric binding explicitly
            patch_bits = list(missing_kws) + list(missing_nums)
            repaired_clause = (target_en + " " + " ".join(patch_bits)).strip() if target_en else (
                f"[{fid}] {' '.join(patch_bits)} ({prepare_retrieval_query(orig_txt, query_language='tr', output_language='en').retrieval_query})"
            )
            repaired_map[fid] = repaired_clause.strip()
            repair_applied = True
            # Verify post-repair presence
            rep_low = repaired_map[fid].lower()
            post_ok = all(kw in rep_low for kw in missing_kws) and all(
                mn.lower().replace(",", ".") in rep_low.replace(",", ".") for mn in missing_nums
            )
            if post_ok:
                preserved += 1
            warnings.append(f"CONSTRAINT_REPAIRED:{fid}:missing={patch_bits}")
            details.append({"feature_id": fid, "original": orig_txt, "translated": target_en, "repaired": repaired_map[fid], "preserved": post_ok, "repair_applied": True})
        else:
            preserved += 1
            details.append({"feature_id": fid, "original": orig_txt, "translated": target_en or "(in full text)", "preserved": True, "repair_applied": False})

    rate = round(preserved / total, 4) if total > 0 else None
    return repaired_map, total, preserved, rate, repair_applied, details, warnings


def translate_structured_invention_tr_to_en(
    invention: dict[str, Any],
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    query_language: str = "auto",
    timeout_sec: float = 90.0,
) -> StructuredEnglishQuery:
    """
    Build a field-preserving English representation with immutable `UF-xx` and `UC-xx` IDs.
    Uses `detect_text_language()` (NEVER `.isascii()`!) to separate TR vs EN disclosures.
    Verifies and deterministically repairs any dropped negation/bound/conditional constraints.
    """
    from src.drafting.fact_registry import build_user_disclosure_registry
    from src.drafting.language import detect_text_language

    reg = build_user_disclosure_registry(invention)
    flat_all = " ".join([
        reg.title, reg.technical_problem, reg.proposed_solution,
        " ".join(f.original_user_text for f in reg.component_features()),
        reg.working_steps,
    ])
    detected = detect_text_language(flat_all)
    resolved = detected if query_language == "auto" else (query_language if query_language in {"tr", "en"} else detected)
    src_nums = _extract_numeric_tokens(flat_all)
    src_acros = extract_preserved_acronyms_and_units(flat_all)
    comp_feats = reg.component_features()
    uc_feats = reg.constraint_features()
    user_terms = [f.original_user_text for f in comp_feats]

    if resolved == "en":
        comps_en = {f.feature_id: f.original_user_text for f in comp_feats}
        cons_en = {f.feature_id: f.original_user_text for f in uc_feats}
        flat_en = "\n".join(p for p in [reg.title, reg.technical_problem, reg.proposed_solution, ", ".join(comps_en.values()), reg.working_steps] if p)
        return StructuredEnglishQuery(
            source_language="en",
            method_used="EN_DIRECT",
            title_en=reg.title,
            problem_en=reg.technical_problem,
            solution_en=reg.proposed_solution,
            components_en=comps_en,
            steps_en=reg.working_steps,
            constraints_en=cons_en,
            preserved_acronyms_units=src_acros,
            retrieval_query_en=flat_en,
            user_disclosed_terms=user_terms,
            retrieval_expansion_terms=[],
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, flat_en),
            constraints_total=len(uc_feats),
            constraints_preserved=len(uc_feats),
            constraint_preservation_rate=1.0 if uc_feats else None,
        )

    # Turkish disclosure: attempt structured local LLM translation first; fallback to deterministic glossary
    # PAT-0800-D01-R08: inject matched domain-balanced glossary anchor hints so technical terms
    # (e.g., 'uyumlu'->'compliant', 'kavrayıcı'->'gripper', 'soğurma'->'absorbance', 'kayma'->'slip')
    # do NOT drift during TR->EN structured translation.
    from src.drafting.language import DRAFTING_EXTENDED_TR_GLOSSARY_V1
    flat_low_tr = flat_all.replace("İ", "i").replace("I", "ı").lower()
    glossary_anchors: dict[str, str] = {}
    for tr_k, en_v in sorted(DRAFTING_EXTENDED_TR_GLOSSARY_V1.items(), key=lambda kv: -len(kv[0])):
        if len(tr_k) < 4:
            continue
        if re.search(rf"(?<!\w){re.escape(tr_k)}(?!\w)", flat_low_tr):
            glossary_anchors[tr_k] = en_v
            if len(glossary_anchors) >= 18:
                break

    fallback_reason: Optional[str] = None
    used_llm = False
    title_en = ""
    prob_en = ""
    sol_en = ""
    comps_en_map: dict[str, str] = {}
    steps_en = ""
    cons_en_map: dict[str, str] = {}

    if llm_provider is not None and llm_provider.check_health().available:
        sys_p = (
            "You are a strictly faithful Turkish-to-English patent disclosure translator.\n"
            "Translate EVERY field accurately into concise technical English.\n"
            "CRITICAL RULES:\n"
            "- Prefer the exact English technical equivalents provided in `glossary_anchors` when matching Turkish terms appear.\n"
            "- DO NOT invent components or drop any technical constraint, negation (without/no), "
            "bound (below/above/within/between/at least/at most), or conditional trigger (when/if).\n"
            "- PRESERVE all numbers, units, and acronyms (e.g., TDR, BLE, BMS, LiFePO4, kPa, mW, nm, ms, °C).\n"
            "- Keep exact `feature_id` keys (UF-xx for components, UC-xx for constraints).\n"
            "- Output ONLY valid JSON matching the schema."
        )
        usr_payload = {
            "title": reg.title,
            "technical_problem": reg.technical_problem,
            "proposed_solution": reg.proposed_solution,
            "components": [{"feature_id": f.feature_id, "turkish": f.original_user_text} for f in comp_feats],
            "working_steps": reg.working_steps,
            "constraints": [{"feature_id": f.feature_id, "turkish": f.original_user_text} for f in uc_feats],
            "glossary_anchors": glossary_anchors,
        }
        resp = llm_provider.generate(LLMRequest(
            system_prompt=sys_p,
            user_prompt=json.dumps(usr_payload, ensure_ascii=False),
            output_language="en",
            mode="RAG",
            temperature=0.0,
            max_tokens=900,
            repeat_penalty=1.12,
            response_format="json",
            response_schema=_STRUCTURED_TR_EN_SCHEMA,
            schema_version="STRUCTURED_TR_EN_V1",
            seed=42,
            timeout_sec=timeout_sec,
        ))
        if resp.ok and resp.done_reason != "length":
            try:
                obj = json.loads(resp.raw_text.strip())
                title_en = str(obj.get("title_en") or "").strip()
                prob_en = str(obj.get("problem_en") or "").strip()
                sol_en = str(obj.get("solution_en") or "").strip()
                steps_en = str(obj.get("steps_en") or "").strip()
                for c_it in obj.get("components_en") or []:
                    if isinstance(c_it, dict) and c_it.get("feature_id") and c_it.get("english_name"):
                        comps_en_map[str(c_it["feature_id"])] = str(c_it["english_name"]).strip()
                for u_it in obj.get("constraints_en") or []:
                    if isinstance(u_it, dict) and u_it.get("feature_id") and u_it.get("english_constraint"):
                        cons_en_map[str(u_it["feature_id"])] = str(u_it["english_constraint"]).strip()
                if title_en and prob_en:
                    used_llm = True
                else:
                    fallback_reason = "EMPTY_REQUIRED_TRANSLATION_FIELD"
            except Exception as exc:
                fallback_reason = f"PARSE_ERROR:{type(exc).__name__}"
        else:
            fallback_reason = resp.error_code or resp.done_reason or "LLM_FAILED"
    else:
        fallback_reason = "LLM_UNAVAILABLE"

    if not used_llm:
        title_en = prepare_retrieval_query(reg.title, query_language="tr", output_language="en").retrieval_query
        prob_en = prepare_retrieval_query(reg.technical_problem, query_language="tr", output_language="en").retrieval_query
        sol_en = prepare_retrieval_query(reg.proposed_solution, query_language="tr", output_language="en").retrieval_query
        steps_en = prepare_retrieval_query(reg.working_steps, query_language="tr", output_language="en").retrieval_query
        for f in comp_feats:
            comps_en_map[f.feature_id] = prepare_retrieval_query(f.original_user_text, query_language="tr", output_language="en").retrieval_query
        for f in uc_feats:
            cons_en_map[f.feature_id] = prepare_retrieval_query(f.original_user_text, query_language="tr", output_language="en").retrieval_query
    else:
        # Fill any component ID omitted by LLM deterministically
        for f in comp_feats:
            if f.feature_id not in comps_en_map:
                comps_en_map[f.feature_id] = prepare_retrieval_query(f.original_user_text, query_language="tr", output_language="en").retrieval_query

    # Verify & repair constraints + ensure all acronyms/numbers are preserved
    pre_blob = " ".join([title_en, prob_en, sol_en, " ".join(comps_en_map.values()), steps_en, " ".join(cons_en_map.values())])
    cons_en_map, c_tot, c_pres, c_rate, c_repaired, c_details, c_warns = _verify_and_repair_uc_constraints(
        uc_feats, cons_en_map, pre_blob
    )

    expansion_terms: list[str] = []
    final_parts = [title_en, prob_en, sol_en, ", ".join(comps_en_map.values()), steps_en]
    low_so_far = " ".join(final_parts).lower()
    for cid, ctxt in cons_en_map.items():
        if ctxt and ctxt.lower() not in low_so_far:
            expansion_terms.append(ctxt)
            low_so_far += " " + ctxt.lower()
    for tok in src_acros + src_nums:
        if tok.lower() not in low_so_far:
            expansion_terms.append(tok)
            low_so_far += " " + tok.lower()

    retrieval_q = " ".join(p for p in (final_parts + expansion_terms) if p).strip()
    return StructuredEnglishQuery(
        source_language="tr",
        method_used="LLM_STRUCTURED_TR_EN" if used_llm else "GLOSSARY_FALLBACK_TR_EN",
        title_en=title_en,
        problem_en=prob_en,
        solution_en=sol_en,
        components_en=comps_en_map,
        steps_en=steps_en,
        constraints_en=cons_en_map,
        preserved_acronyms_units=src_acros,
        retrieval_query_en=retrieval_q,
        user_disclosed_terms=user_terms,
        retrieval_expansion_terms=expansion_terms,
        number_unit_preservation_rate=_calc_preservation_rate(src_nums, retrieval_q),
        constraints_total=c_tot,
        constraints_preserved=c_pres,
        constraint_preservation_rate=c_rate,
        constraint_repair_applied=c_repaired,
        constraint_verification_details=c_details,
        fallback_used=(not used_llm),
        fallback_reason=fallback_reason,
        warnings=c_warns,
    )


# ----------------------------------------------------------------------
# PAT-0800-D01-R09: Symmetric Structured EN->TR Disclosure Translation
# ----------------------------------------------------------------------

_STRUCTURED_EN_TR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "title_tr",
        "problem_tr",
        "solution_tr",
        "components_tr",
        "steps_tr",
        "constraints_tr",
    ],
    "additionalProperties": False,
    "properties": {
        "title_tr": {"type": "string", "minLength": 2},
        "problem_tr": {"type": "string", "minLength": 4},
        "solution_tr": {"type": "string", "minLength": 4},
        "components_tr": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["feature_id", "turkish_name"],
                "additionalProperties": False,
                "properties": {
                    "feature_id": {"type": "string"},
                    "turkish_name": {"type": "string", "minLength": 2},
                },
            },
        },
        "steps_tr": {"type": "string", "minLength": 4},
        "constraints_tr": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["feature_id", "turkish_constraint"],
                "additionalProperties": False,
                "properties": {
                    "feature_id": {"type": "string"},
                    "turkish_constraint": {"type": "string", "minLength": 3},
                },
            },
        },
    },
}

_EN_TO_TR_COMPOUND_GLOSSARY_V1: dict[str, str] = {
    "soil moisture sensor": "toprak nem sensörü",
    "soil moisture probe": "toprak nem probu",
    "barometric sensor": "barometrik sensör",
    "soil stake body": "toprak kazığı gövdesi",
    "soil stake": "toprak kazığı",
    "flow control center": "akış kontrol merkezi",
    "irrigation valve": "sulama vanası",
    "buried mains cables": "gömülü şebeke kabloları",
    "buried mains cable": "gömülü şebeke kablosu",
    "without buried mains cables": "gömülü şebeke kablosu olmadan",
    "pressurized mains pump": "basınçlı şebeke pompası",
    "inline ec probe": "hat içi iletkenlik probu",
    "mixing manifold": "karıştırma manifoldu",
    "shutoff valve": "kesme vanası",
    "fertigation controller": "gübreleme kontrolörü",
    "equalization bus": "dengeleme bara hattı",
    "cell current sensor": "hücre akım sensörü",
    "over-current fuse interrupt": "aşırı akım sigorta kesicisi",
    "bus controller": "bara kontrolörü",
    "thermal sense strip": "termal algılama şeridi",
    "dual-band optical emitter": "çift bant optik verici",
    "photodiode window": "fotodiyot penceresi",
    "wearable ring band": "giyilebilir yüzük gövdesi",
    "motion gate processor": "hareket kapısı işlemcisi",
    "miniature accelerometer": "minyatür ivmeölçer",
    "multi-spectral inspection camera": "çok spektrumlu muayene kamerası",
    "ring collimator": "halka kolimatör",
    "seam flaw analyzer": "dikiş kusur analizörü",
    "reject pusher": "ayırma iticisi",
    "optical bottle gate": "optik şişe kapısı",
    "epoch fencing verifier": "dönem çitleme doğrulayıcısı",
    "replicated cache router": "çoğaltılmış önbellek yönlendiricisi",
    "buffer utilization monitor": "tampon kullanım izleyicisi",
    "tail-latency throttler": "kuyruk gecikmesi sınırlayıcısı",
    "replica state table": "kopya durum tablosu",
    "compliant gripping jaws": "uyumlu kavrama çeneleri",
    "optical slip detector": "optik kayma dedektörü",
    "pneumatic pressure controller": "pnömatik basınç kontrolörü",
    "force cap valve": "kuvvet sınırlama valfi",
    "assembly arm flange": "montaj kolu flanşı",
    "absorbance detector cell": "soğurma dedektörü hücresi",
    "reference photodiode": "referans fotodiyot",
    "capillary micro-chip": "kapiler mikroçip",
    "micro-dose injector": "mikro doz enjektörü",
    "band-limited light emitter": "bant sınırlı ışık verici",
    "side-by-side": "yan yana",
    "lithium battery": "lityum batarya",
    "mains cables": "şebeke kabloları",
    "external cooling blower": "harici soğutma fanı",
    "external torque wrenches": "harici tork anahtarı",
    "fingertip adhesive tape": "parmak ucu yapışkan bandı",
    "manual batch sampling": "manuel parti örneklemesi",
    "manual pipette loading": "manuel pipet yüklemesi",
    "plaintext session keys": "düz metin oturum anahtarı",
    "stake": "kazığı",
    "sensor": "sensörü",
    "sensors": "sensörleri",
    "probe": "probu",
    "valve": "vanası",
    "body": "gövdesi",
    "manifold": "manifoldu",
    "controller": "kontrolörü",
    "battery": "batarya",
    "cable": "kablo",
    "cables": "kabloları",
    "buried": "gömülü",
    "mains": "şebeke",
    "soil": "toprak",
    "moisture": "nem",
    "barometric": "barometrik",
    "irrigation": "sulama",
    "flow": "akış",
    "control": "kontrol",
    "center": "merkezi",
    "below": "altında",
    "above": "üzerinde",
    "within": "içinde",
    "without": "olmadan",
    "between": "arasında",
}


def _build_reverse_en_to_tr_glossary() -> dict[str, str]:
    from src.drafting.language import DRAFTING_EXTENDED_TR_GLOSSARY_V1
    from src.retrieval.catalog_search import TURKISH_TECHNICAL_GLOSSARY

    rev: dict[str, str] = {}
    for src_d in (TURKISH_TECHNICAL_GLOSSARY, DRAFTING_EXTENDED_TR_GLOSSARY_V1):
        for tr_k, en_v in src_d.items():
            en_l = str(en_v or "").strip().lower()
            if en_l and en_l not in rev and len(en_l) >= 3:
                rev[en_l] = str(tr_k).strip()
    # Authoritative compound phrases take precedence
    rev.update(_EN_TO_TR_COMPOUND_GLOSSARY_V1)
    return rev


def _deterministic_en_to_tr_phrase(text: str, rev_glossary: dict[str, str]) -> str:
    txt = str(text or "").strip()
    if not txt:
        return ""
    low = txt.lower()
    if low in rev_glossary:
        return rev_glossary[low]
    # Handle "without <NP>" -> "<NP_tr> olmadan"
    m_wo = re.match(r"^\s*without\s+(.+)$", low)
    if m_wo:
        inner = m_wo.group(1).strip(" .,:;")
        inner_tr = _deterministic_en_to_tr_phrase(inner, rev_glossary)
        return f"{inner_tr} olmadan".strip()
    working = f" {low} "
    for en_k in sorted(rev_glossary.keys(), key=len, reverse=True):
        if len(en_k) < 4:
            continue
        pat = rf"(?<!\w){re.escape(en_k)}(?!\w)"
        if re.search(pat, working):
            working = re.sub(pat, rev_glossary[en_k], working)
    return re.sub(r"\s+", " ", working).strip()


def _is_clean_turkish_component_name(name: str) -> bool:
    from src.drafting.contamination_detector import _EN_COMP_NOUN_LEAKS_IN_TR, _TR_CORRUPTED_WORDS

    st = str(name or "").strip()
    if not st or len(st) < 2:
        return False
    words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", st)
    for w in words:
        wl = w.replace("İ", "i").replace("I", "ı").lower()
        if wl in _EN_COMP_NOUN_LEAKS_IN_TR or wl in _TR_CORRUPTED_WORDS:
            return False
    return True


@dataclass
class StructuredTurkishDisclosure:
    """Field-preserving Turkish representation of an English disclosure keeping immutable `UF-xx`/`UC-xx` IDs."""

    source_language: str
    method_used: str  # TR_DIRECT | LLM_STRUCTURED_EN_TR | GLOSSARY_FALLBACK_EN_TR
    title_tr: str
    problem_tr: str
    solution_tr: str
    components_tr: dict[str, str]
    steps_tr: str
    constraints_tr: dict[str, str]
    preserved_acronyms_units: list[str]
    number_unit_preservation_rate: Optional[float]
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    sanitized_component_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def translate_structured_invention_en_to_tr(
    invention: dict[str, Any],
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    timeout_sec: float = 90.0,
) -> StructuredTurkishDisclosure:
    """
    Build a field-preserving natural Turkish representation of an English disclosure
    with immutable `UF-xx` and `UC-xx` IDs, preserving acronyms/SI units/numbers verbatim
    and rejecting leaked English component nouns or broken Turkish morphology.
    """
    from src.drafting.fact_registry import build_user_disclosure_registry
    from src.drafting.language import detect_text_language

    reg = build_user_disclosure_registry(invention)
    comp_feats = reg.component_features()
    uc_feats = reg.constraint_features()
    flat_all = " ".join([
        reg.title, reg.technical_problem, reg.proposed_solution,
        " ".join(f.original_user_text for f in comp_feats),
        reg.working_steps,
    ])
    detected = detect_text_language(flat_all)
    src_nums = _extract_numeric_tokens(flat_all)
    src_acros = extract_preserved_acronyms_and_units(flat_all)

    if detected == "tr":
        return StructuredTurkishDisclosure(
            source_language="tr",
            method_used="TR_DIRECT",
            title_tr=reg.title,
            problem_tr=reg.technical_problem,
            solution_tr=reg.proposed_solution,
            components_tr={f.feature_id: f.original_user_text for f in comp_feats},
            steps_tr=reg.working_steps,
            constraints_tr={f.feature_id: f.original_user_text for f in uc_feats},
            preserved_acronyms_units=src_acros,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, flat_all),
        )

    rev_glossary = _build_reverse_en_to_tr_glossary()
    flat_low = flat_all.lower()
    glossary_anchors: dict[str, str] = {}
    for en_k, tr_v in sorted(rev_glossary.items(), key=lambda kv: -len(kv[0])):
        if len(en_k) < 4:
            continue
        if re.search(rf"(?<!\w){re.escape(en_k)}(?!\w)", flat_low):
            glossary_anchors[en_k] = tr_v
            if len(glossary_anchors) >= 24:
                break

    used_llm = False
    fallback_reason: Optional[str] = None
    title_tr = ""
    prob_tr = ""
    sol_tr = ""
    steps_tr = ""
    comps_tr_map: dict[str, str] = {}
    cons_tr_map: dict[str, str] = {}

    if llm_provider is not None and llm_provider.check_health().available:
        sys_p = (
            "You are a strictly faithful English-to-Turkish patent disclosure translator.\n"
            "Translate EVERY field into natural, grammatically correct technical Turkish.\n"
            "CRITICAL RULES:\n"
            "- Prefer the exact Turkish equivalents given in `glossary_anchors` whenever matching English terms appear.\n"
            "- NEVER leave English component nouns ('sensor', 'stake', 'probe', 'valve', 'cable', 'mains', 'manifold', 'gripper', 'body') untranslated.\n"
            "- NEVER emit broken Turkish words ('sensoresi', 'sensori', 'micizi', 'topuram', 'valvasi', 'kullanıcıın', 'armunun').\n"
            "- PRESERVE ALL numbers, SI units, and acronyms (e.g., kPa, mW, nm, ms, °C, EC, BMS, TDR) verbatim.\n"
            "- Preserve ALL negations ('without ...' -> '... olmadan'), bounds ('below' -> 'altında', 'above' -> 'üzerinde'), and spatial terms ('side-by-side' -> 'yan yana').\n"
            "- Keep exact `feature_id` keys (UF-xx, UC-xx). Output ONLY valid JSON matching the schema."
        )
        usr_payload = {
            "title": reg.title,
            "technical_problem": reg.technical_problem,
            "proposed_solution": reg.proposed_solution,
            "components": [{"feature_id": f.feature_id, "english": f.original_user_text} for f in comp_feats],
            "working_steps": reg.working_steps,
            "constraints": [{"feature_id": f.feature_id, "english": f.original_user_text} for f in uc_feats],
            "glossary_anchors": glossary_anchors,
        }
        resp = llm_provider.generate(LLMRequest(
            system_prompt=sys_p,
            user_prompt=json.dumps(usr_payload, ensure_ascii=False),
            output_language="tr",
            mode="RAG",
            temperature=0.0,
            max_tokens=900,
            repeat_penalty=1.12,
            response_format="json",
            response_schema=_STRUCTURED_EN_TR_SCHEMA,
            schema_version="STRUCTURED_EN_TR_V1",
            seed=42,
            timeout_sec=timeout_sec,
        ))
        if resp.ok and resp.done_reason != "length":
            try:
                obj = json.loads(resp.raw_text.strip())
                title_tr = str(obj.get("title_tr") or "").strip()
                prob_tr = str(obj.get("problem_tr") or "").strip()
                sol_tr = str(obj.get("solution_tr") or "").strip()
                steps_tr = str(obj.get("steps_tr") or "").strip()
                for c_it in obj.get("components_tr") or []:
                    if isinstance(c_it, dict) and c_it.get("feature_id") and c_it.get("turkish_name"):
                        comps_tr_map[str(c_it["feature_id"])] = str(c_it["turkish_name"]).strip()
                for u_it in obj.get("constraints_tr") or []:
                    if isinstance(u_it, dict) and u_it.get("feature_id") and u_it.get("turkish_constraint"):
                        cons_tr_map[str(u_it["feature_id"])] = str(u_it["turkish_constraint"]).strip()
                if title_tr and prob_tr:
                    used_llm = True
                else:
                    fallback_reason = "EMPTY_REQUIRED_TRANSLATION_FIELD"
            except Exception as exc:
                fallback_reason = f"PARSE_ERROR:{type(exc).__name__}"
        else:
            fallback_reason = resp.error_code or resp.done_reason or "LLM_FAILED"
    else:
        fallback_reason = "LLM_UNAVAILABLE"

    if not used_llm:
        title_tr = _deterministic_en_to_tr_phrase(reg.title, rev_glossary)
        prob_tr = _deterministic_en_to_tr_phrase(reg.technical_problem, rev_glossary)
        sol_tr = _deterministic_en_to_tr_phrase(reg.proposed_solution, rev_glossary)
        steps_tr = _deterministic_en_to_tr_phrase(reg.working_steps, rev_glossary)

    sanitized_ids: list[str] = []
    warnings: list[str] = []
    if not title_tr or not _is_clean_turkish_component_name(title_tr):
        title_tr = _deterministic_en_to_tr_phrase(reg.title, rev_glossary)
        warnings.append("SANITIZED_EN_TR_TITLE")
    for f in comp_feats:
        cand = comps_tr_map.get(f.feature_id, "")
        if not cand or not _is_clean_turkish_component_name(cand):
            comps_tr_map[f.feature_id] = _deterministic_en_to_tr_phrase(f.original_user_text, rev_glossary)
            sanitized_ids.append(f.feature_id)
            if cand:
                warnings.append(f"SANITIZED_EN_TR_COMPONENT:{f.feature_id}")

    for f in uc_feats:
        cand_c = cons_tr_map.get(f.feature_id, "")
        sc = f.structured_constraint if isinstance(f.structured_constraint, dict) else {}
        if not cand_c or not _is_clean_turkish_component_name(cand_c):
            cons_tr_map[f.feature_id] = _deterministic_en_to_tr_phrase(f.original_user_text, rev_glossary)
        elif sc.get("operator") == "NEGATION" and not any(k in cand_c.lower() for k in ("olmadan", "kullanmadan", "içermeyen", "gerektirmeden", "saklamadan")):
            cons_tr_map[f.feature_id] = _deterministic_en_to_tr_phrase(f.original_user_text, rev_glossary)

    final_blob = " ".join([title_tr, prob_tr, sol_tr, " ".join(comps_tr_map.values()), steps_tr, " ".join(cons_tr_map.values())])
    return StructuredTurkishDisclosure(
        source_language="en",
        method_used="LLM_STRUCTURED_EN_TR" if used_llm else "GLOSSARY_FALLBACK_EN_TR",
        title_tr=title_tr,
        problem_tr=prob_tr,
        solution_tr=sol_tr,
        components_tr=comps_tr_map,
        steps_tr=steps_tr,
        constraints_tr=cons_tr_map,
        preserved_acronyms_units=src_acros,
        number_unit_preservation_rate=_calc_preservation_rate(src_nums, final_blob),
        fallback_used=(not used_llm),
        fallback_reason=fallback_reason,
        sanitized_component_ids=sanitized_ids,
        warnings=warnings,
    )


def _extract_numeric_tokens(text: str) -> list[str]:
    found: list[str] = []
    for m in _NUMBER_UNIT_RE.finditer(text or ""):
        tok = re.sub(r"\s+", " ", m.group(0).strip())
        if re.search(r"\d", tok) and tok not in found:
            found.append(tok)
    return found


def _calc_preservation_rate(src_nums: list[str], out_text: str) -> Optional[float]:
    if not src_nums:
        return None
    low_out = (out_text or "").lower().replace(",", ".")
    hits = 0
    for n in src_nums:
        n_norm = n.lower().replace(",", ".")
        n_compact = re.sub(r"\s+", "", n_norm)
        if n_norm in low_out or n_compact in re.sub(r"\s+", "", low_out):
            hits += 1
    return round(hits / len(src_nums), 4)


def prepare_turkish_query_method(
    tr_text: str,
    method_id: str,
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    timeout_sec: float = 60.0,
) -> TranslatedQueryResult:
    """Execute one of T1–T6 deterministically with T3 fallback if LLM fails."""
    mid = method_id.upper()
    src_nums = _extract_numeric_tokens(tr_text)
    src_acronyms = extract_preserved_acronyms_and_units(tr_text)
    t0 = time.perf_counter()

    if mid == "T1":
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        return TranslatedQueryResult(
            method_id="T1",
            original_tr_query=tr_text,
            retrieval_query_en=(tr_text or "").strip(),
            translation_latency_ms=lat,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, tr_text),
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acronyms,
        )

    if mid == "T2":
        info = normalize_turkish_technical_query(tr_text)
        out_q = str(info["expanded_query"])
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        return TranslatedQueryResult(
            method_id="T2",
            original_tr_query=tr_text,
            retrieval_query_en=out_q,
            translation_latency_ms=lat,
            unsupported_terms_count=len(info.get("unsupported_terms") or []),
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acronyms,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, out_q),
        )

    # T3 serves both as standalone method and safe fallback for T4/T5/T6
    t3_prep = prepare_retrieval_query(tr_text, query_language="tr", output_language="en", use_extended_glossary=True)
    if mid == "T3":
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        return TranslatedQueryResult(
            method_id="T3",
            original_tr_query=tr_text,
            retrieval_query_en=t3_prep.retrieval_query,
            translation_latency_ms=lat,
            unsupported_terms_count=len(t3_prep.unsupported_terms),
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acronyms,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, t3_prep.retrieval_query),
        )

    if mid not in {"T4", "T5", "T6"}:
        raise ValueError(f"Unknown Turkish query translation method_id: {method_id!r}")

    if llm_provider is None or not llm_provider.check_health().available:
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        return TranslatedQueryResult(
            method_id=mid,
            original_tr_query=tr_text,
            retrieval_query_en=t3_prep.retrieval_query,
            translation_latency_ms=lat,
            fallback_used=True,
            fallback_reason="LLM_UNAVAILABLE_FALLBACK_TO_T3",
            unsupported_terms_count=len(t3_prep.unsupported_terms),
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acronyms,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, t3_prep.retrieval_query),
        )

    if mid == "T4":
        sys_p = (
            "You are a strictly faithful Turkish-to-English patent search query translator. "
            "Translate the Turkish technical text into concise English technical search wording ONLY. "
            "DO NOT add new components or invent ideas; DO NOT change technical meaning; "
            "PRESERVE all numbers, measurement units, acronyms, and negations/constraints exactly. "
            'Return ONLY valid JSON: {"english_query": "..."}'
        )
        usr_p = f"Turkish technical text:\n{tr_text}"
        req = LLMRequest(
            system_prompt=sys_p,
            user_prompt=usr_p,
            output_language="en",
            mode="RAG",
            temperature=0.0,
            max_tokens=450,
            repeat_penalty=1.15,
            response_format="json",
            response_schema=TRANSLATION_JSON_SCHEMA,
            schema_version="TR_EN_TRANSLATION_V2",
            seed=42,
            timeout_sec=timeout_sec,
        )
        resp = llm_provider.generate(req)
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        if not resp.ok or resp.done_reason == "length":
            return TranslatedQueryResult(
                method_id="T4", original_tr_query=tr_text, retrieval_query_en=t3_prep.retrieval_query,
                translation_latency_ms=lat, fallback_used=True,
                fallback_reason=resp.error_code or "TRUNCATED_FALLBACK_TO_T3",
                unsupported_terms_count=len(t3_prep.unsupported_terms),
                preserved_numbers_units=src_nums, preserved_acronyms=src_acronyms,
                number_unit_preservation_rate=_calc_preservation_rate(src_nums, t3_prep.retrieval_query),
            )
        try:
            obj = json.loads(resp.raw_text.strip())
            en_q = str(obj.get("english_query") or "").strip()
            if len(en_q) < 2:
                raise ValueError("Empty english_query")
        except Exception:
            return TranslatedQueryResult(
                method_id="T4", original_tr_query=tr_text, retrieval_query_en=t3_prep.retrieval_query,
                translation_latency_ms=lat, fallback_used=True, fallback_reason="PARSE_ERROR_FALLBACK_TO_T3",
                unsupported_terms_count=len(t3_prep.unsupported_terms),
                preserved_numbers_units=src_nums, preserved_acronyms=src_acronyms,
                number_unit_preservation_rate=_calc_preservation_rate(src_nums, t3_prep.retrieval_query),
            )
        return TranslatedQueryResult(
            method_id="T4",
            original_tr_query=tr_text,
            retrieval_query_en=en_q,
            translation_latency_ms=lat,
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acronyms,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, en_q),
            llm_input_tokens=resp.usage.input_tokens,
            llm_output_tokens=resp.usage.output_tokens,
        )

    if mid == "T5":
        sys_p = (
            "Extract 10-20 concise English patent-search technical keywords, acronyms, units, "
            "and constraints/negations present in the Turkish text. DO NOT invent any component, "
            "material, or idea absent from the input. DO NOT repeat keywords. Return valid JSON."
        )
        usr_p = f"Turkish technical text:\n{tr_text}"
        req = LLMRequest(
            system_prompt=sys_p,
            user_prompt=usr_p,
            output_language="en",
            mode="RAG",
            temperature=0.0,
            max_tokens=400,
            repeat_penalty=1.15,
            response_format="json",
            response_schema=EXTRACTION_JSON_SCHEMA,
            schema_version="TR_EN_EXTRACTION_V2",
            seed=42,
            timeout_sec=timeout_sec,
        )
        resp = llm_provider.generate(req)
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        if not resp.ok or resp.done_reason == "length":
            return TranslatedQueryResult(
                method_id="T5", original_tr_query=tr_text, retrieval_query_en=t3_prep.retrieval_query,
                translation_latency_ms=lat, fallback_used=True,
                fallback_reason=resp.error_code or "TRUNCATED_FALLBACK_TO_T3",
                unsupported_terms_count=len(t3_prep.unsupported_terms),
                preserved_numbers_units=src_nums, preserved_acronyms=src_acronyms,
                number_unit_preservation_rate=_calc_preservation_rate(src_nums, t3_prep.retrieval_query),
            )
        try:
            obj = json.loads(resp.raw_text.strip())
            terms = [str(t).strip() for t in (obj.get("technical_terms_en") or []) if str(t).strip()]
            cons = [str(t).strip() for t in (obj.get("constraints_or_negations_en") or []) if str(t).strip()]
            acros = [str(t).strip() for t in (obj.get("preserved_acronyms_units") or []) if str(t).strip()]
            en_q = " ".join(terms + cons + acros).strip()
            if len(en_q) < 2:
                raise ValueError("Empty extracted terms")
        except Exception:
            return TranslatedQueryResult(
                method_id="T5", original_tr_query=tr_text, retrieval_query_en=t3_prep.retrieval_query,
                translation_latency_ms=lat, fallback_used=True, fallback_reason="PARSE_ERROR_FALLBACK_TO_T3",
                unsupported_terms_count=len(t3_prep.unsupported_terms),
                preserved_numbers_units=src_nums, preserved_acronyms=src_acronyms,
                number_unit_preservation_rate=_calc_preservation_rate(src_nums, t3_prep.retrieval_query),
            )
        return TranslatedQueryResult(
            method_id="T5",
            original_tr_query=tr_text,
            retrieval_query_en=en_q,
            translation_latency_ms=lat,
            preserved_numbers_units=src_nums,
            preserved_acronyms=src_acronyms,
            number_unit_preservation_rate=_calc_preservation_rate(src_nums, en_q),
            llm_input_tokens=resp.usage.input_tokens,
            llm_output_tokens=resp.usage.output_tokens,
        )

    # T6: Hybrid — T4 faithful LLM translation + deterministic preservation of glossary hits, numbers, units & acronyms
    t4_res = prepare_turkish_query_method(tr_text, "T4", llm_provider=llm_provider, timeout_sec=timeout_sec)
    if t4_res.fallback_used:
        t4_res.method_id = "T6"
        return t4_res

    merged_parts = [t4_res.retrieval_query_en]
    low_existing = t4_res.retrieval_query_en.lower()
    # Add any exact glossary English mapping or acronym/number dropped by LLM
    for m in t3_prep.matched_mappings:
        en_eq = m["english"].strip()
        if en_eq and en_eq.lower() not in low_existing:
            merged_parts.append(en_eq)
            low_existing += " " + en_eq.lower()
    for tok in src_acronyms + src_nums:
        if tok.lower() not in low_existing:
            merged_parts.append(tok)
            low_existing += " " + tok.lower()
    final_q = " ".join(merged_parts).strip()
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    return TranslatedQueryResult(
        method_id="T6",
        original_tr_query=tr_text,
        retrieval_query_en=final_q,
        translation_latency_ms=lat,
        preserved_numbers_units=src_nums,
        preserved_acronyms=src_acronyms,
        number_unit_preservation_rate=_calc_preservation_rate(src_nums, final_q),
        llm_input_tokens=t4_res.llm_input_tokens,
        llm_output_tokens=t4_res.llm_output_tokens,
    )
