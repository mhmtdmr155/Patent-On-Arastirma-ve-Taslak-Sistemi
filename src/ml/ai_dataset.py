"""
Isolated AI Experimental Dataset Loader (PAT-0710-AI-D01 / GATE-1).

Loads the 143 AI-labeled development candidate pairs (`AI_EXPERIMENTAL_ONLY`) completely
isolated from the production human-label queue (`general_multidomain_labeling_queue.csv`)
and human readiness gate (`src/ml/readiness.py`).

Fail-closed invariants:
- Never trusts the AI JSONL file's own scope claim; derives allowed dev pairs and locked
  final test pair/query IDs strictly from the hash-verified frozen experiment plan and manifest.
- Verifies SHA-256 digests of plan, manifest, queries, and AI JSONL against trusted constants.
- Rejects any non-AI_MODEL source, human_verified != False, abstain_flag == True, invalid label,
  duplicate/missing/extra pair_id, identity mismatch, or locked final test overlap.
- Strips all annotation-derived fields from modeling records and exposes only clean identity/grouping
  metadata plus explicit target columns (`y_graded`, `y_binary`). Sensitivity metadata
  (`confidence_level`, `review_status`, `source_verification_status`) is stored separately and
  must NEVER enter feature extraction.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from src.ml.readiness import (
    DEFAULT_EXPERIMENT_PLAN_PATH,
    DEFAULT_FROZEN_MANIFEST_PATH,
    DEFAULT_GENERAL_QUERIES_PATH,
    TRUSTED_DEV_QUERY_IDS,
    TRUSTED_FROZEN_EXPERIMENT_PLAN_SHA256,
    TRUSTED_FROZEN_MANIFEST_SHA256,
    TRUSTED_FROZEN_QUERIES_SHA256,
    TRUSTED_LOCKED_TEST_QUERY_IDS,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AI_EXPERIMENT_ID = "AI_EXPERIMENTAL_ONLY"

DEFAULT_AI_DEV_143_PATH = (
    ROOT_DIR / "data" / "staging" / "ai_annotation" / "PAT-0700-D04" / "PAT-0700-D04_dev_combined_143.jsonl"
)
TRUSTED_AI_DEV_143_SHA256 = "632dee841dc0b7831c3a7b705f4467bc3fc90843b801784177c2a9557dff1e6f"

# Annotation-derived fields that are STRICTLY FORBIDDEN from entering model features or passage selection.
FORBIDDEN_ANNOTATION_FEATURE_FIELDS: frozenset[str] = frozenset(
    {
        "evidence_chunk_id",
        "verbatim_quote",
        "supporting_evidence",
        "counter_evidence",
        "rationale",
        "decision_justification",
        "adjudication_notes",
        "confidence_level",
        "review_status",
        "pass_agreement",
        "reconciliation_status",
        "annotation_source",
        "human_verified",
        "final_ai_label",
        "label",
        "first_pass_label",
        "second_pass_label",
        "reviewer_id",
        "overlapping_features_with_query",
        "diverging_features_from_query",
        "technical_problem_comparison",
        "solution_mechanism_comparison",
        "component_comparison",
        "claim_scope_comparison",
        "section_review_log",
        "abstain_flag",
        "abstain_reason",
        "annotated_at",
        "remediated_at",
        "combined_origin_stage",
        "pilot_resolution_applied",
        "annotation_model",
        "reasoning_level",
    }
)


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


@dataclass(frozen=True)
class AIExperimentalDataset:
    """
    Immutable container for the isolated AI-labeled development dataset.

    `records` contain ONLY clean identity/grouping metadata and explicit targets (`y_graded`, `y_binary`).
    `sensitivity_metadata` maps `pair_id -> {confidence_level, review_status, source_verification_status}`
    for controlled Section 18 sensitivity filtering ONLY — never passed to feature extraction.
    `dev_queries` contains ONLY the 13 development queries (locked test queries are NEVER stored here).
    """

    experiment_id: str
    records: list[dict[str, Any]]
    sensitivity_metadata: dict[str, dict[str, str]]
    dev_queries: dict[str, dict[str, Any]]
    locked_test_query_ids: frozenset[str]
    locked_test_pair_ids: frozenset[str]
    hashes: dict[str, str]
    summary: dict[str, Any]


def load_ai_experimental_dev_dataset(
    ai_jsonl_path: Optional[Path] = None,
    experiment_plan_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    queries_path: Optional[Path] = None,
    expected_plan_sha256: Optional[str] = TRUSTED_FROZEN_EXPERIMENT_PLAN_SHA256,
    expected_manifest_sha256: Optional[str] = TRUSTED_FROZEN_MANIFEST_SHA256,
    expected_queries_sha256: Optional[str] = TRUSTED_FROZEN_QUERIES_SHA256,
    expected_ai_jsonl_sha256: Optional[str] = TRUSTED_AI_DEV_143_SHA256,
    verify_hashes: bool = True,
) -> AIExperimentalDataset:
    """
    Load and fail-closed validate the isolated AI_EXPERIMENTAL_ONLY development dataset.

    Raises ValueError on any integrity, hash, scope, leakage, provenance, or schema violation.
    """
    ai_path = Path(ai_jsonl_path) if ai_jsonl_path is not None else DEFAULT_AI_DEV_143_PATH
    plan_path = Path(experiment_plan_path) if experiment_plan_path is not None else DEFAULT_EXPERIMENT_PLAN_PATH
    man_path = Path(manifest_path) if manifest_path is not None else DEFAULT_FROZEN_MANIFEST_PATH
    q_path = Path(queries_path) if queries_path is not None else DEFAULT_GENERAL_QUERIES_PATH

    for label, p in (
        ("ai_jsonl", ai_path),
        ("experiment_plan", plan_path),
        ("manifest", man_path),
        ("queries", q_path),
    ):
        if not p.exists():
            raise ValueError(f"Missing required {label} file: {p}")

    actual_hashes = {
        "ai_jsonl_sha256": compute_file_sha256(ai_path),
        "experiment_plan_sha256": compute_file_sha256(plan_path),
        "manifest_sha256": compute_file_sha256(man_path),
        "queries_sha256": compute_file_sha256(q_path),
    }

    if verify_hashes:
        checks = (
            ("experiment_plan_sha256", expected_plan_sha256),
            ("manifest_sha256", expected_manifest_sha256),
            ("queries_sha256", expected_queries_sha256),
            ("ai_jsonl_sha256", expected_ai_jsonl_sha256),
        )
        for key, exp in checks:
            if exp and actual_hashes[key] != exp.lower():
                raise ValueError(
                    f"SHA-256 mismatch for {key}: expected={exp.lower()}, actual={actual_hashes[key]}"
                )

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_manifest_sha = str(plan.get("frozen_pool_manifest_sha256") or "").strip().lower()
    if plan_manifest_sha and plan_manifest_sha != actual_hashes["manifest_sha256"]:
        raise ValueError(
            f"Experiment plan manifest hash mismatch: plan={plan_manifest_sha}, actual={actual_hashes['manifest_sha256']}"
        )

    qp = plan.get("query_partition") or {}
    dev_q_ids = {str(q).strip() for q in qp.get("dev_and_cv_queries", []) if str(q).strip()}
    locked_q_ids = {str(q).strip() for q in qp.get("locked_final_test_queries", []) if str(q).strip()}
    if not dev_q_ids or not locked_q_ids:
        raise ValueError("Frozen experiment plan contains empty dev or locked query partitions.")
    if not dev_q_ids.isdisjoint(locked_q_ids):
        raise ValueError(f"Dev/locked query overlap in experiment plan: {sorted(dev_q_ids & locked_q_ids)}")

    # When validating against the default trusted production plan, enforce exact query ID sets
    if verify_hashes and expected_plan_sha256 == TRUSTED_FROZEN_EXPERIMENT_PLAN_SHA256:
        if dev_q_ids != TRUSTED_DEV_QUERY_IDS or locked_q_ids != TRUSTED_LOCKED_TEST_QUERY_IDS:
            raise ValueError("Experiment plan query partition diverged from trusted reference sets.")

    # Derive allowed dev pairs and locked test pair IDs ONLY from the frozen manifest
    expected_dev_map: dict[str, dict[str, str]] = {}
    locked_pair_ids: set[str] = set()
    manifest_order: list[str] = []

    with open(man_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = str(row.get("pair_id") or "").strip()
            qid = str(row.get("query_id") or "").strip()
            pub = str(row.get("publication_number") or "").strip().upper()
            dom = str(row.get("domain_id") or "").strip()
            eg_id = str(row.get("evaluation_group_id") or "").strip()
            fam_id = str(row.get("family_id") or "").strip()
            fam_stat = str(row.get("family_verification_status") or "").strip()
            if not pid or not qid or not pub:
                raise ValueError(f"Malformed frozen manifest row: {row}")
            if pid in expected_dev_map or pid in locked_pair_ids:
                raise ValueError(f"Duplicate pair_id in frozen manifest: {pid}")

            if qid in locked_q_ids:
                locked_pair_ids.add(pid)
            elif qid in dev_q_ids:
                expected_dev_map[pid] = {
                    "pair_id": pid,
                    "query_id": qid,
                    "publication_number": pub,
                    "domain_id": dom,
                    "evaluation_group_id": eg_id,
                    "family_id": fam_id,
                    "family_verification_status": fam_stat,
                }
                manifest_order.append(pid)
            else:
                raise ValueError(f"Manifest pair {pid} has unknown query_id outside plan partition: {qid}")

    if not expected_dev_map:
        raise ValueError("No development pairs found in frozen manifest.")

    # Load ONLY the development queries (NEVER expose locked final test query texts)
    dev_queries: dict[str, dict[str, Any]] = {}
    with open(q_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            qid = str(row.get("query_id") or "").strip()
            if qid in dev_q_ids:
                dev_queries[qid] = dict(row)

    missing_queries = sorted(dev_q_ids - set(dev_queries.keys()))
    if missing_queries:
        raise ValueError(f"Missing development query definitions in queries CSV: {missing_queries}")

    # Load and strictly validate AI JSONL records
    raw_lines = [ln for ln in ai_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"AI JSONL file is empty: {ai_path}")

    seen_pids: set[str] = set()
    ai_by_pid: dict[str, dict[str, Any]] = {}

    for line_no, raw_ln in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(raw_ln)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON at line {line_no} of {ai_path}: {exc}") from exc

        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no} of {ai_path} is not a JSON object.")

        pid = str(obj.get("pair_id") or "").strip()
        qid = str(obj.get("query_id") or "").strip()
        pub = str(obj.get("publication_number") or "").strip().upper()
        dom = str(obj.get("domain_id") or "").strip()

        if not pid:
            raise ValueError(f"Missing pair_id at line {line_no}.")
        if pid in seen_pids:
            raise ValueError(f"Duplicate pair_id in AI JSONL: {pid}")
        seen_pids.add(pid)

        # Locked final test isolation (fail-closed)
        if pid in locked_pair_ids or qid in locked_q_ids:
            raise ValueError(f"LOCKED FINAL TEST VIOLATION: {pid} (query={qid}) is forbidden in AI dev loader.")

        if pid not in expected_dev_map:
            raise ValueError(f"Out-of-scope pair_id not in frozen dev manifest: {pid}")

        m = expected_dev_map[pid]
        if qid != m["query_id"] or pub != m["publication_number"] or dom != m["domain_id"]:
            raise ValueError(
                f"Identity mismatch for {pid}: AI=({qid},{pub},{dom}) vs manifest=({m['query_id']},{m['publication_number']},{m['domain_id']})"
            )

        # Strict provenance & AI-only verification
        if obj.get("annotation_source") != "AI_MODEL":
            raise ValueError(f"Invalid annotation_source for {pid}: expected 'AI_MODEL', got {obj.get('annotation_source')!r}")
        if obj.get("human_verified") is not False:
            raise ValueError(f"Invalid human_verified for {pid}: expected False, got {obj.get('human_verified')!r}")
        if obj.get("abstain_flag") is True:
            raise ValueError(f"Abstained record encountered for {pid}; explicit abstention policy required before modeling.")

        final_lbl = str(obj.get("final_ai_label") if obj.get("final_ai_label") is not None else "").strip()
        raw_lbl = str(obj.get("label") if obj.get("label") is not None else "").strip()
        if final_lbl not in {"0", "1", "2"} or raw_lbl not in {"0", "1", "2"}:
            raise ValueError(f"Invalid label values for {pid}: final_ai_label={final_lbl!r}, label={raw_lbl!r}")
        if final_lbl != raw_lbl:
            raise ValueError(f"Inconsistent label fields for {pid}: final_ai_label={final_lbl!r} != label={raw_lbl!r}")

        ai_by_pid[pid] = obj

    missing_dev = sorted(set(expected_dev_map.keys()) - seen_pids)
    extra_dev = sorted(seen_pids - set(expected_dev_map.keys()))
    if missing_dev:
        raise ValueError(f"Missing dev pair_ids in AI JSONL ({len(missing_dev)}): {missing_dev[:5]}")
    if extra_dev:
        raise ValueError(f"Extra unexpected pair_ids in AI JSONL ({len(extra_dev)}): {extra_dev[:5]}")

    # Build clean modeling records in deterministic frozen manifest order
    records: list[dict[str, Any]] = []
    sensitivity_metadata: dict[str, dict[str, str]] = {}

    label_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    conf_counter: Counter[str] = Counter()
    review_counter: Counter[str] = Counter()

    for pid in manifest_order:
        m = expected_dev_map[pid]
        obj = ai_by_pid[pid]
        y_graded = int(str(obj["final_ai_label"]).strip())
        y_binary = 0 if y_graded == 0 else 1

        src_status = str(obj.get("source_verification_status") or "").strip()
        conf_level = str(obj.get("confidence_level") or "").strip()
        rev_status = str(obj.get("review_status") or "").strip()

        clean_rec = {
            "pair_id": m["pair_id"],
            "query_id": m["query_id"],
            "domain_id": m["domain_id"],
            "publication_number": m["publication_number"],
            "evaluation_group_id": m["evaluation_group_id"],
            "family_id": m["family_id"],
            "family_verification_status": m["family_verification_status"],
            "y_graded": y_graded,
            "y_binary": y_binary,
        }
        # Guarantee zero forbidden annotation metadata leaked into modeling record
        overlap = set(clean_rec.keys()) & FORBIDDEN_ANNOTATION_FEATURE_FIELDS
        if overlap:
            raise RuntimeError(f"Forbidden annotation fields leaked into clean record: {sorted(overlap)}")

        records.append(clean_rec)
        sensitivity_metadata[pid] = {
            "confidence_level": conf_level,
            "review_status": rev_status,
            "source_verification_status": src_status,
        }

        label_counter[str(y_graded)] += 1
        source_counter[src_status] += 1
        conf_counter[conf_level] += 1
        review_counter[rev_status] += 1

    summary = {
        "experiment_id": AI_EXPERIMENT_ID,
        "total_records": len(records),
        "unique_pair_ids": len({r["pair_id"] for r in records}),
        "unique_queries": len({r["query_id"] for r in records}),
        "unique_domains": len({r["domain_id"] for r in records}),
        "unique_publications": len({r["publication_number"] for r in records}),
        "unique_evaluation_groups": len({r["evaluation_group_id"] for r in records}),
        "locked_test_query_ids_count": len(locked_q_ids),
        "locked_test_pair_ids_count": len(locked_pair_ids),
        "locked_test_overlap_count": 0,
        "annotation_source": "AI_MODEL",
        "human_verified": False,
        "label_distribution": {k: label_counter.get(k, 0) for k in ("0", "1", "2")},
        "binary_label_distribution": {
            "0": label_counter.get("0", 0),
            "1": label_counter.get("1", 0) + label_counter.get("2", 0),
        },
        "source_verification_distribution": dict(sorted(source_counter.items())),
        "confidence_level_distribution": dict(sorted(conf_counter.items())),
        "review_status_distribution": dict(sorted(review_counter.items())),
        "high_review_required_count": review_counter.get("HIGH_REVIEW_REQUIRED", 0),
        "hupd_count": source_counter.get("CLAIMS_AND_DESCRIPTION_VERIFIED", 0),
        "html_snippet_count": source_counter.get("HTML_SNIPPET_VERIFIED_ONLY", 0),
        "abstain_count": 0,
        "missing_dev_pairs_count": 0,
        "extra_dev_pairs_count": 0,
        "duplicate_pair_ids_count": 0,
    }

    return AIExperimentalDataset(
        experiment_id=AI_EXPERIMENT_ID,
        records=records,
        sensitivity_metadata=sensitivity_metadata,
        dev_queries=dev_queries,
        locked_test_query_ids=frozenset(locked_q_ids),
        locked_test_pair_ids=frozenset(locked_pair_ids),
        hashes=actual_hashes,
        summary=summary,
    )
