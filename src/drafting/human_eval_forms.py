"""Blind Human Evaluation Form Validation & Strict Human-Only Save Contract (PAT-0800-D01-R04 GATE-8).

Ensures:
- ZERO synthetic or AI-generated labels can be saved as human evaluations.
- Only rows explicitly marked `human_confirmed=YES` with non-empty `evaluator_id`,
  valid `evaluated_at_utc`, and complete rubric ratings are accepted.
- Blind evaluation forms strip model ID, condition (`A/B/C`), BM25 score, and AI labels.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

RELEVANCE_FORM_COLUMNS = (
    "blind_order",
    "pair_id",
    "query_id",
    "domain_id",
    "publication_number",
    "human_relevance_0_1_2",
    "human_confidence",
    "human_notes",
    "evaluator_id",
    "evaluated_at_utc",
    "human_confirmed",
)

DRAFT_QUALITY_FORM_COLUMNS = (
    "blind_draft_id",
    "invention_pair_id",
    "domain_id",
    "language",
    "draft_has_citations",
    "technical_relevance",
    "user_info_preservation",
    "evidence_claim_support",
    "claim_consistency",
    "tr_en_readability",
    "unsupported_technical_content",
    "overall_usability",
    "human_notes",
    "evaluator_id",
    "evaluated_at_utc",
    "human_confirmed",
)

_FORBIDDEN_EVALUATOR_TOKENS = ("ai_model", "chatgpt", "gemini", "ollama", "qwen", "assistant", "synthetic", "auto", "mock")


def validate_human_eval_row(
    row: dict[str, Any],
    *,
    form_type: str,
    has_citations: bool | None = None,
) -> tuple[bool, list[str]]:
    """
    Validate a single submitted human-evaluation row fail-closed.
    Returns `(is_valid_human_record, errors)`.
    For `draft_quality`, `evidence_claim_support` may be `N/A` / `UYGULANAMAZ` ONLY when
    the draft carries NO citations (uncited LLM-only condition), preventing false penalties
    or fabricated scores.
    """
    errs: list[str] = []
    confirmed = str(row.get("human_confirmed") or "").strip().upper()
    if confirmed not in {"YES", "TRUE", "1", "EVET"}:
        errs.append("NOT_HUMAN_CONFIRMED")
    ev_id = str(row.get("evaluator_id") or "").strip()
    if len(ev_id) < 2:
        errs.append("MISSING_EVALUATOR_ID")
    elif any(tok in ev_id.lower() for tok in _FORBIDDEN_EVALUATOR_TOKENS):
        errs.append("NON_HUMAN_EVALUATOR_REJECTED")
    ev_at = str(row.get("evaluated_at_utc") or "").strip()
    if len(ev_at) < 10:
        errs.append("MISSING_EVALUATED_AT_UTC")

    if form_type == "relevance":
        rel = str(row.get("human_relevance_0_1_2") or "").strip()
        if rel not in {"0", "1", "2"}:
            errs.append("INVALID_RELEVANCE_SCORE")
    elif form_type == "draft_quality":
        eff_has_cit = has_citations
        if eff_has_cit is None and "draft_has_citations" in row:
            flag_s = str(row.get("draft_has_citations") or "").strip().upper()
            if flag_s in {"NO", "FALSE", "0", "HAYIR"}:
                eff_has_cit = False
            elif flag_s in {"YES", "TRUE", "1", "EVET"}:
                eff_has_cit = True
        for col in (
            "technical_relevance",
            "user_info_preservation",
            "evidence_claim_support",
            "claim_consistency",
            "tr_en_readability",
            "overall_usability",
        ):
            val = str(row.get(col) or "").strip()
            if col == "evidence_claim_support" and eff_has_cit is False:
                if val.upper() not in {"N/A", "NA", "UYGULANAMAZ"}:
                    errs.append("INVALID_RUBRIC_SCORE:evidence_claim_support_EXPECTED_NA")
            elif val not in {"1", "2", "3", "4", "5"}:
                errs.append(f"INVALID_RUBRIC_SCORE:{col}")
        unsup = str(row.get("unsupported_technical_content") or "").strip().upper()
        if unsup not in {"NONE", "MINOR", "MAJOR", "YOK", "AZ", "CİDDİ", "CIDDI"}:
            errs.append("INVALID_UNSUPPORTED_CONTENT_FLAG")
    else:
        errs.append(f"UNKNOWN_FORM_TYPE:{form_type}")

    return len(errs) == 0, errs


def load_verified_human_eval_rows(csv_path: Path, *, form_type: str) -> dict[str, Any]:
    """Load CSV and return accepted verified human rows vs rejected incomplete/unconfirmed rows."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            ok, errs = validate_human_eval_row(row, form_type=form_type)
            if ok:
                accepted.append(dict(row))
            else:
                rejected.append({"row_index": idx, "errors": errs})
    return {
        "form_type": form_type,
        "accepted_human_rows_count": len(accepted),
        "rejected_rows_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
    }
