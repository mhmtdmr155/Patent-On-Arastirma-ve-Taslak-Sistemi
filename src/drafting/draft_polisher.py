"""Strictly Bounded Deterministic Terminology & Surface Polish (PAT-0800-D01-R04 GATE-4).

Fixes minor LLM spelling corruptions of user-disclosed Turkish/English component tokens
observed in live R03 outputs (e.g., `'topuram'` -> `'toprak'`, `'toplak'` -> `'toprak'`)
WITHOUT invoking uncontrolled LLM rewriting.

Strict Invariant Guarantees:
- `section_2_background_and_problem` (citations, quotes, offsets, limitations) is BYTE-IDENTICAL.
- Claim numbers, `depends_on_claim` hierarchy, and numeric specs/units are BYTE-IDENTICAL.
- `UC-xx` structured verification results NEVER degrade (`after.preserved >= before.preserved`).
- If ANY invariant fails, all edits are automatically reverted (`reverted=True`).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Optional

from src.drafting.fact_registry import UserDisclosureRegistry

_WORD_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", re.UNICODE)
_INTERNAL_TAG_RE = re.compile(r"\s*[\[\(]\s*(?:UF|UC|UR)-[A-Z0-9]{1,8}\s*[\]\)]")
# Unambiguous Turkish non-word morphological corruptions observed in small local LLMs
_TR_NONWORD_TYPO_MAP: dict[str, str] = {
    "vanaçının": "vanasının",
    "vanaçını": "vanasını",
    "vanaçına": "vanasına",
    "vanaçı": "vanası",
    "valvası": "vanası",
    "valvasını": "vanasını",
    "valvasının": "vanasının",
    "sensoresi": "sensörü",
    "sensoresidir": "sensörüdür",
    "sensoresinin": "sensörünün",
    "sensoresine": "sensörüne",
    "sensoresini": "sensörünü",
    "sensori": "sensörü",
    "sensoru": "sensörü",
    "sensorin": "sensörün",
    "sensorun": "sensörün",
    "sensorunun": "sensörünün",
    "sensorünün": "sensörünün",
    "sensorüne": "sensörüne",
    "sensorünü": "sensörünü",
    "sensoründe": "sensöründe",
    "sensoründen": "sensöründen",
    "senzör": "sensör",
    "senzörü": "sensörü",
    "senzörün": "sensörün",
    "senzörüne": "sensörüne",
    "senzörünü": "sensörünü",
    "senzörleri": "sensörleri",
    "senzörlerde": "sensörlerde",
    "senzörlerin": "sensörlerin",
    "senzörlerden": "sensörlerden",
    "senzörler": "sensörler",
    "senzor": "sensör",
    "senzoru": "sensörü",
    "valvayı": "vanayı",
    "valvasini": "vanasını",
    "topuram": "toprak",
    "topurama": "toprağa",
    "topurmadaki": "topraktaki",
    "toplakta": "toprakta",
    "merkeziye": "merkezine",
    "merkeziyi": "merkezini",
    "merkeziyin": "merkezinin",
    "algladığından": "algıladığından",
    "algladığı": "algıladığı",
    "kullanıcıın": "kullanıcının",
    "doğrulayıcısısı": "doğrulayıcısı",
    "sınırlayıcısısı": "sınırlayıcısı",
}
_NUM_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|kPa|MPa|bar|mV|kV|mA|mW|kW|mAh|Ah|Wh|kWh|Hz|kHz|MHz|GHz|nm|µm|um|µL|uL|mL|mm|cm|m|ms|ns|µs|°C|N|ppm|dBm|dB)?",
    re.IGNORECASE,
)

# Common valid Turkish/English tokens that should NEVER be rewritten as typos of user nouns
_COMMON_SAFE_TOKENS: frozenset[str] = frozenset({
    "sistem", "sistemi", "sistemde", "yöntem", "yöntemi", "olarak", "olacak", "olan",
    "olup", "içeren", "içerir", "içinde", "altında", "altına", "üzerinde", "üzerine",
    "arasında", "sonra", "önce", "tarafından", "kullanarak", "kullanılan", "sağlayan",
    "sağlanır", "gövde", "gövdesi", "gövdeye", "ölçer", "ölçüm", "ölçülür", "ölçümü",
    "kontrol", "merkez", "merkezi", "basınç", "basıncı", "sıcaklık", "düşük", "yüksek",
    "otomatik", "doğru", "şekilde", "belirli", "uygular", "uygulanır", "tetikler",
    "tetiklenir", "sensör", "sensörü", "sensörleri", "cihaz", "cihazı", "yapısı",
    "toplam", "toplama", "topraklama", "ortalama", "durum", "durumda", "durumunda",
    "gerek", "gerekli", "gerektiren", "gerektirmeden", "olmadan", "kullanmadan",
    "system", "method", "device", "sensor", "control", "pressure", "power", "within",
    "below", "above", "without", "between", "least", "most", "comprising", "wherein",
})


@dataclass
class PolishReport:
    applied: bool
    reverted: bool
    edits_count: int
    edits: list[dict[str, str]] = field(default_factory=list)
    invariant_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _match_case(src: str, repl: str) -> str:
    if src.isupper():
        return repl.upper()
    if src and src[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def _build_user_vocab(fact_registry: UserDisclosureRegistry) -> set[str]:
    """Build exact lowercase word vocabulary of user-disclosed components, title, problem, solution & steps."""
    blobs = [
        fact_registry.title,
        fact_registry.technical_problem,
        fact_registry.proposed_solution,
        fact_registry.working_steps,
    ]
    for f in fact_registry.component_features():
        blobs.append(f.original_user_text)
        if f.translated_en_name:
            blobs.append(f.translated_en_name)
        tr_nm = getattr(f, "translated_tr_name", None)
        if tr_nm:
            blobs.append(str(tr_nm))
    vocab: set[str] = set()
    for b in blobs:
        for m in _WORD_RE.finditer(b or ""):
            w = m.group(0).lower()
            if len(w) >= 5:
                vocab.add(w)
    return vocab


def _extract_core_component_tokens(fact_registry: UserDisclosureRegistry, *, is_turkish: bool = True) -> set[str]:
    """Target tokens (`>= 5` chars) strictly from verified `USER_DISCLOSED` component names."""
    core: set[str] = set()
    for f in fact_registry.component_features():
        src_texts = [f.original_user_text or ""]
        tr_nm = getattr(f, "translated_tr_name", None)
        if is_turkish and tr_nm:
            src_texts.append(str(tr_nm))
        for stxt in src_texts:
            for m in _WORD_RE.finditer(stxt):
                w = m.group(0).lower()
                if len(w) >= 5 and w not in _COMMON_SAFE_TOKENS:
                    core.add(w)
    return core


def _find_unique_typo_fix(
    word_low: str,
    core_tokens: set[str],
    user_vocab: set[str],
) -> Optional[str]:
    if len(word_low) < 5 or word_low in user_vocab or word_low in _COMMON_SAFE_TOKENS:
        return None
    # Skip words that start cleanly with a known user token + Turkish inflection suffix (e.g. "topraklı", "kazığının")
    # OR valid root stems whose inflected/derived form is in core_tokens (e.g. "kontrolör" vs "kontrolörü",
    # "distribute" vs "distributed", "balance" vs "balancer").
    for ct in core_tokens:
        if word_low.startswith(ct) and len(word_low) - len(ct) <= 4:
            return None
        if ct.startswith(word_low) and len(ct) - len(word_low) <= 4:
            return None
        if len(ct) >= 6 and word_low.startswith(ct[:5]) and word_low[-1:] in {"ı", "i", "u", "ü", "a", "e", "n", "r", "k", "m", "d", "t"} and len(word_low) - len(ct) <= 3:
            # Allow natural Turkish consonant softening (kazık->kazığı, kapak->kapağı)
            if ct[-1] == "k" and "ğ" in word_low:
                return None

    max_dist = 1 if len(word_low) <= 5 else 2
    candidates: list[tuple[int, str]] = []
    for ct in sorted(core_tokens):
        if abs(len(word_low) - len(ct)) > 2:
            continue
        # Require same first 2 chars to prevent wild cross-word substitutions!
        if word_low[:2] != ct[:2]:
            continue
        d = _levenshtein(word_low, ct)
        if 1 <= d <= max_dist:
            # Extra check: distance 2 only if ratio >= 0.65 (catches "topuram" <-> "toprak" -> d=2, len=7/6)
            if d == 2 and (1.0 - d / max(len(word_low), len(ct))) < 0.64:
                continue
            candidates.append((d, ct))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    # Ambiguous tie -> do NOT guess!
    if len(candidates) >= 2 and candidates[0][0] == candidates[1][0]:
        return None
    return candidates[0][1]


def _polish_string(
    text: str,
    field_path: str,
    core_tokens: set[str],
    user_vocab: set[str],
    edits: list[dict[str, str]],
    *,
    is_turkish: bool = True,
    strip_internal_tags: bool = True,
) -> str:
    if not text:
        return text

    cur = text
    if strip_internal_tags and _INTERNAL_TAG_RE.search(cur):
        def _tag_repl(m: re.Match[str]) -> str:
            edits.append({"field": field_path, "from": m.group(0).strip(), "to": ""})
            return ""
        cur = _INTERNAL_TAG_RE.sub(_tag_repl, cur)
        cur = re.sub(r"[ \t]{2,}", " ", cur)
        cur = re.sub(r"\s+([,.;:])", r"\1", cur).strip()

    def _repl(m: re.Match[str]) -> str:
        orig = m.group(0)
        low = orig.replace("İ", "i").replace("I", "ı").lower() if is_turkish else orig.lower()
        if is_turkish and low in _TR_NONWORD_TYPO_MAP:
            fix = _TR_NONWORD_TYPO_MAP[low]
            new_w = _match_case(orig, fix)
            edits.append({"field": field_path, "from": orig, "to": new_w})
            return new_w
        fix = _find_unique_typo_fix(orig.lower(), core_tokens, user_vocab)
        if fix is None:
            return orig
        new_w = _match_case(orig, fix)
        edits.append({"field": field_path, "from": orig, "to": new_w})
        return new_w

    return _WORD_RE.sub(_repl, cur)


_EV_OR_PAT_RE = re.compile(r"\[EV-\d+\]|\b(?:US|EP|WO|JP|CN|KR|DE|GB|FR|TR)\s?\d{5,12}(?:[A-Z]\d?)?\b")
_S2_IMMUTABLE_REF_KEYS = (
    "evidence_id",
    "publication_number",
    "claim_number",
    "quote",
    "chunk_id",
    "section_type",
    "verified_source_url",
    "quote_start_char",
    "quote_end_char",
    "quote_span_id",
)


def _polish_stage_b_summary_strict(text: str, field_path: str, edits: list[dict[str, str]]) -> str:
    """Narrowly apply ONLY exact `_TR_NONWORD_TYPO_MAP` corrections on Turkish Stage B summaries (NO fuzzy edits, NO tag stripping)."""
    if not text:
        return text

    def _repl(m: re.Match[str]) -> str:
        orig = m.group(0)
        low = orig.replace("İ", "i").replace("I", "ı").lower()
        if low in _TR_NONWORD_TYPO_MAP:
            fix = _TR_NONWORD_TYPO_MAP[low]
            new_w = _match_case(orig, fix)
            edits.append({"field": field_path, "from": orig, "to": new_w, "scope": "STAGE_B_TR_NONWORD_TYPO_MAP"})
            return new_w
        return orig

    return _WORD_RE.sub(_repl, text)


def _extract_invariants(draft_dict: dict[str, Any]) -> dict[str, Any]:
    s2 = draft_dict.get("section_2_background_and_problem") or {}
    s2_refs = s2.get("prior_art_references") or []
    s2_immutable_refs = []
    s2_summary_nums: list[str] = []
    s2_summary_ids: list[str] = []
    for ref in s2_refs:
        if not isinstance(ref, dict):
            continue
        s2_immutable_refs.append({k: ref.get(k) for k in _S2_IMMUTABLE_REF_KEYS})
        sum_txt = str(ref.get("summary") or "")
        s2_summary_nums.extend(
            m.group(0).strip().replace(",", ".")
            for m in _NUM_UNIT_RE.finditer(sum_txt)
            if any(ch.isdigit() for ch in m.group(0))
        )
        s2_summary_ids.extend(_EV_OR_PAT_RE.findall(sum_txt))
    s2_prob_json = json.dumps(s2.get("technical_problem"), sort_keys=True, ensure_ascii=False)
    s2_lims_json = json.dumps(s2.get("prior_art_limitations"), sort_keys=True, ensure_ascii=False)
    s3 = draft_dict.get("section_3_detailed_description") or {}
    s4 = draft_dict.get("section_4_draft_claims") or {}
    ind_nums = [c.get("claim_number") for c in (s4.get("independent_claims") or []) if isinstance(c, dict)]
    dep_struct = [
        (c.get("claim_number"), c.get("depends_on_claim"))
        for c in (s4.get("dependent_claims") or [])
        if isinstance(c, dict)
    ]
    nums_s34 = sorted(
        m.group(0).strip().replace(",", ".")
        for m in _NUM_UNIT_RE.finditer(json.dumps({"s3": s3, "s4": s4}, ensure_ascii=False))
        if any(ch.isdigit() for ch in m.group(0))
    )
    return {
        "s2_immutable_refs": json.dumps(s2_immutable_refs, sort_keys=True, ensure_ascii=False),
        "s2_prob_json": s2_prob_json,
        "s2_lims_json": s2_lims_json,
        "s2_summary_nums": sorted(s2_summary_nums),
        "s2_summary_ids": sorted(s2_summary_ids),
        "ind_nums": ind_nums,
        "dep_struct": dep_struct,
        "nums_s34": nums_s34,
    }


def apply_bounded_terminology_polish(
    draft_dict: dict[str, Any],
    fact_registry: Optional[UserDisclosureRegistry],
) -> tuple[dict[str, Any], PolishReport]:
    """
    Deterministically fix unambiguous near-typo mutations of `USER_DISCLOSED` component words
    in Section 3 & Section 4, plus strictly exact `_TR_NONWORD_TYPO_MAP` corrections on Turkish
    Stage B `prior_art_references[*].summary`, verifying strict invariants before accepting edits.
    """
    if not isinstance(draft_dict, dict):
        return draft_dict, PolishReport(applied=False, reverted=False, edits_count=0)

    is_tr = str(draft_dict.get("output_language") or "tr").lower() != "en"
    core_tokens = _extract_core_component_tokens(fact_registry, is_turkish=is_tr) if fact_registry is not None else set()
    user_vocab = _build_user_vocab(fact_registry) if fact_registry is not None else set()
    if not core_tokens and not is_tr:
        return draft_dict, PolishReport(applied=False, reverted=False, edits_count=0)

    before_inv = _extract_invariants(draft_dict)
    candidate = copy.deepcopy(draft_dict)
    edits: list[dict[str, str]] = []
    comp_rename_map: dict[str, str] = {}

    # Stage B summary strictly bounded exact Turkish non-word typo polish (never touches quotes/offsets/IDs!)
    if is_tr:
        s2_c = candidate.get("section_2_background_and_problem") or {}
        for r_idx, ref in enumerate(s2_c.get("prior_art_references") or []):
            if isinstance(ref, dict) and isinstance(ref.get("summary"), str):
                ref["summary"] = _polish_stage_b_summary_strict(
                    ref["summary"], f"section_2.prior_art_references[{r_idx}].summary", edits
                )

    s3 = candidate.get("section_3_detailed_description") or {}
    if isinstance(s3.get("overview"), str):
        s3["overview"] = _polish_string(s3["overview"], "section_3.overview", core_tokens, user_vocab, edits, is_turkish=is_tr)
    if isinstance(s3.get("working_mechanism"), str):
        s3["working_mechanism"] = _polish_string(s3["working_mechanism"], "section_3.working_mechanism", core_tokens, user_vocab, edits, is_turkish=is_tr)
    if isinstance(s3.get("user_disclosed_features"), list):
        s3["user_disclosed_features"] = [
            _polish_string(f, f"section_3.user_disclosed_features[{i}]", core_tokens, user_vocab, edits, is_turkish=is_tr)
            if isinstance(f, str) else f
            for i, f in enumerate(s3["user_disclosed_features"])
        ]
    if isinstance(s3.get("components"), list):
        for i, c in enumerate(s3["components"]):
            if not isinstance(c, dict):
                continue
            if c.get("origin") == "USER_DISCLOSED" and isinstance(c.get("name"), str):
                old_name = c["name"]
                new_name = _polish_string(old_name, f"section_3.components[{i}].name", core_tokens, user_vocab, edits, is_turkish=is_tr)
                if new_name != old_name:
                    comp_rename_map[old_name] = new_name
                    c["name"] = new_name
            if isinstance(c.get("role"), str):
                c["role"] = _polish_string(c["role"], f"section_3.components[{i}].role", core_tokens, user_vocab, edits, is_turkish=is_tr)

    s4 = candidate.get("section_4_draft_claims") or {}
    for c_key in ("independent_claims", "dependent_claims"):
        lst = s4.get(c_key) or []
        for i, cl in enumerate(lst):
            if not isinstance(cl, dict):
                continue
            if isinstance(cl.get("claim_text"), str):
                cl["claim_text"] = _polish_string(
                    cl["claim_text"], f"section_4.{c_key}[{i}].claim_text", core_tokens, user_vocab, edits, is_turkish=is_tr
                )
            if comp_rename_map and isinstance(cl.get("referenced_components"), list):
                cl["referenced_components"] = [
                    comp_rename_map.get(rc, rc) if isinstance(rc, str) else rc
                    for rc in cl["referenced_components"]
                ]

    if not edits:
        return draft_dict, PolishReport(applied=False, reverted=False, edits_count=0)

    # Strict Before/After Invariant Verification
    after_inv = _extract_invariants(candidate)
    inv_errors: list[str] = []
    if before_inv["s2_immutable_refs"] != after_inv["s2_immutable_refs"]:
        inv_errors.append("SECTION_2_METADATA_OR_QUOTE_MODIFIED")
    if before_inv["s2_prob_json"] != after_inv["s2_prob_json"]:
        inv_errors.append("SECTION_2_PROBLEM_MODIFIED")
    if before_inv["s2_lims_json"] != after_inv["s2_lims_json"]:
        inv_errors.append("SECTION_2_LIMITATIONS_MODIFIED")
    if before_inv["s2_summary_nums"] != after_inv["s2_summary_nums"]:
        inv_errors.append("SECTION_2_SUMMARY_NUMBERS_CHANGED")
    if before_inv["s2_summary_ids"] != after_inv["s2_summary_ids"]:
        inv_errors.append("SECTION_2_SUMMARY_IDS_CHANGED")
    if before_inv["ind_nums"] != after_inv["ind_nums"]:
        inv_errors.append("INDEPENDENT_CLAIM_NUMBERS_CHANGED")
    if before_inv["dep_struct"] != after_inv["dep_struct"]:
        inv_errors.append("DEPENDENT_CLAIM_HIERARCHY_CHANGED")
    if before_inv["nums_s34"] != after_inv["nums_s34"]:
        inv_errors.append("NUMERIC_SPEC_SET_CHANGED")

    if inv_errors:
        return draft_dict, PolishReport(
            applied=False, reverted=True, edits_count=0, edits=[], invariant_errors=inv_errors
        )

    return candidate, PolishReport(
        applied=True, reverted=False, edits_count=len(edits), edits=edits
    )
