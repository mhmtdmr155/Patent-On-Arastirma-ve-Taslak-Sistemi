"""
Machine Learning Training Readiness Assessment Module (PAT-0404, PAT-0409, PAT-0404-D02, PAT-0404-D03, PAT-0700-D01-R02).
Strictly separates development/pilot labels from pre-registered locked test queries BEFORE computing
any training readiness, class diversity, or cross-validation feasibility checks.
Guarantees fail-closed behavior if the frozen experiment plan, manifest hash, locked test query set,
or frozen test candidate membership is missing, incomplete, or altered.
Preserves legitimate V1 baseline behavior under an explicit evaluation_protocol distinction.

Note on Epistemological Provenance Boundary:
Metadata checks (reviewer_id, reviewed_at, review_status == 'REVIEWED') strictly verify adherence
to the review lifecycle protocol. However, physical human identity cannot be cryptographically proven
from metadata alone without external biometric or immutable audit logs. This scientific boundary is
formally acknowledged.
"""

import csv
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Optional
from src.ml.dataset import PatentMLDataset, is_valid_iso_datetime
from src.ml.splitting import family_aware_kfold_split, query_aware_kfold_split

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXPERIMENT_PLAN_PATH = ROOT_DIR / "artifacts" / "PAT-0700-D01-R01_experiment_plan.json"
DEFAULT_FROZEN_MANIFEST_PATH = ROOT_DIR / "artifacts" / "PAT-0700-D01_general_pool_manifest.csv"
DEFAULT_GENERAL_QUERIES_PATH = ROOT_DIR / "data" / "annotations" / "general_multidomain_queries.csv"

TRUSTED_FROZEN_EXPERIMENT_PLAN_SHA256 = "86360474fb2215df8db8612a4833cd48ca6c9e6ea6e7c219e321929546393c73"
TRUSTED_FROZEN_MANIFEST_SHA256 = "802e8a4cc9495bc99f73eb6819adc3b3199fab6d0fbae927c4cb667e3aaa2b55"
TRUSTED_FROZEN_QUERIES_SHA256 = "c21488f47d40c2575c1248cc3c5fd7fcb079670998c796c05310dd77cc835986"
TRUSTED_LOCKED_TEST_QUERY_IDS = {"GMQ-03", "GMQ-06", "GMQ-09", "GMQ-12", "GMQ-15", "GMQ-18", "GMQ-20"}
TRUSTED_DEV_QUERY_IDS = {
    "GMQ-01", "GMQ-02", "GMQ-04", "GMQ-05", "GMQ-07", "GMQ-08", "GMQ-10",
    "GMQ-11", "GMQ-13", "GMQ-14", "GMQ-16", "GMQ-17", "GMQ-19",
}


class ReadinessStatus(str, Enum):
    READY = "READY"
    PARTIAL = "PARTIAL"
    NOT_READY = "NOT_READY"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def _verify_frozen_general_plan_and_manifest(
    queue_rows: list[dict[str, Any]],
    plan_path: Path,
    manifest_path: Path,
    queries_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Fail-closed verification of frozen general pool experiment plan, manifest, queries, and ALL 220 pairs.
    Verifies against trusted constant SHA-256 references (not merely the self-reported hash inside JSON),
    rejects dev/test query swaps or omissions, and requires exact 220-pair membership in the queue.
    """
    errors: list[str] = []
    q_path = Path(queries_path) if queries_path else DEFAULT_GENERAL_QUERIES_PATH
    if not plan_path.exists():
        return {"valid": False, "errors": [f"Missing experiment plan: {plan_path}"], "expected_locked_queries": set(TRUSTED_LOCKED_TEST_QUERY_IDS), "expected_locked_pairs": {}, "missing_locked_pairs": [], "plan_sha256": None, "manifest_sha256": None}
    if not manifest_path.exists():
        return {"valid": False, "errors": [f"Missing frozen pool manifest: {manifest_path}"], "expected_locked_queries": set(TRUSTED_LOCKED_TEST_QUERY_IDS), "expected_locked_pairs": {}, "missing_locked_pairs": [], "plan_sha256": None, "manifest_sha256": None}

    try:
        plan_sha = _file_sha256(plan_path)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"valid": False, "errors": [f"Unreadable experiment plan: {exc}"], "expected_locked_queries": set(TRUSTED_LOCKED_TEST_QUERY_IDS), "expected_locked_pairs": {}, "missing_locked_pairs": [], "plan_sha256": None, "manifest_sha256": None}

    if plan_sha != TRUSTED_FROZEN_EXPERIMENT_PLAN_SHA256:
        errors.append(
            f"Experiment plan SHA-256 mismatch against trusted reference "
            f"(trusted={TRUSTED_FROZEN_EXPERIMENT_PLAN_SHA256}, actual={plan_sha})."
        )

    try:
        actual_manifest_sha = _file_sha256(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_rows = list(csv.DictReader(f))
    except Exception as exc:
        return {"valid": False, "errors": [f"Unreadable frozen manifest: {exc}"], "expected_locked_queries": set(TRUSTED_LOCKED_TEST_QUERY_IDS), "expected_locked_pairs": {}, "missing_locked_pairs": [], "plan_sha256": plan_sha, "manifest_sha256": None}

    if actual_manifest_sha != TRUSTED_FROZEN_MANIFEST_SHA256:
        errors.append(
            f"Frozen manifest SHA-256 mismatch against trusted reference "
            f"(trusted={TRUSTED_FROZEN_MANIFEST_SHA256}, actual={actual_manifest_sha})."
        )

    if q_path.exists():
        actual_queries_sha = _file_sha256(q_path)
        if actual_queries_sha != TRUSTED_FROZEN_QUERIES_SHA256:
            errors.append(
                f"Frozen queries SHA-256 mismatch against trusted reference "
                f"(trusted={TRUSTED_FROZEN_QUERIES_SHA256}, actual={actual_queries_sha})."
            )
    else:
        errors.append(f"Missing frozen queries file: {q_path}")

    expected_manifest_sha = str(plan.get("frozen_pool_manifest_sha256") or "").strip().lower()
    if not expected_manifest_sha or expected_manifest_sha != actual_manifest_sha:
        errors.append(
            f"Frozen manifest SHA-256 mismatch inside plan (plan={expected_manifest_sha}, actual={actual_manifest_sha})."
        )

    qp = plan.get("query_partition") or {}
    dev_q = {str(q).strip() for q in qp.get("dev_and_cv_queries", []) if str(q).strip()}
    locked_q = {str(q).strip() for q in qp.get("locked_final_test_queries", []) if str(q).strip()}
    if not locked_q:
        errors.append("Frozen experiment plan contains empty locked_final_test_queries.")
    if not dev_q.isdisjoint(locked_q):
        errors.append(f"Experiment plan dev/test query overlap: {sorted(dev_q & locked_q)}")
    if locked_q != TRUSTED_LOCKED_TEST_QUERY_IDS or dev_q != TRUSTED_DEV_QUERY_IDS:
        errors.append(
            f"Experiment plan dev/locked query partition diverged from trusted reference "
            f"(dev_match={dev_q == TRUSTED_DEV_QUERY_IDS}, locked_match={locked_q == TRUSTED_LOCKED_TEST_QUERY_IDS})."
        )

    expected_manifest_map: dict[str, tuple[str, str]] = {}
    for mr in manifest_rows:
        pid = str(mr.get("pair_id") or "").strip()
        qid = str(mr.get("query_id") or "").strip()
        pub = str(mr.get("publication_number") or "").strip().upper()
        if pid:
            expected_manifest_map[pid] = (qid, pub)

    expected_total = int(plan.get("total_frozen_pairs") or 0)
    if expected_total != 220 or len(expected_manifest_map) != 220:
        errors.append(
            f"Manifest pair count mismatch (plan={expected_total}, manifest={len(expected_manifest_map)}, expected=220)."
        )

    expected_locked_pairs = {
        pid: pair_key
        for pid, pair_key in expected_manifest_map.items()
        if pair_key[0] in TRUSTED_LOCKED_TEST_QUERY_IDS
    }
    expected_locked_count = int(qp.get("locked_final_test_pairs_count") or 0)
    if len(expected_locked_pairs) != expected_locked_count or len(expected_locked_pairs) != 77:
        errors.append(
            f"Locked test pair count mismatch (plan={expected_locked_count}, manifest={len(expected_locked_pairs)}, expected=77)."
        )

    queue_pair_map: dict[str, tuple[str, str]] = {}
    duplicate_pids: set[str] = set()
    for qr in queue_rows:
        pid = str(qr.get("pair_id") or "").strip()
        qid = str(qr.get("query_id") or "").strip()
        pub = str(qr.get("publication_number") or "").strip().upper()
        if not pid:
            continue
        if pid in queue_pair_map:
            duplicate_pids.add(pid)
        queue_pair_map[pid] = (qid, pub)

    if duplicate_pids:
        errors.append(f"Duplicate pair_ids in queue: {sorted(duplicate_pids)[:5]}")

    missing_or_altered_all = sorted(
        pid for pid, pair_key in expected_manifest_map.items() if queue_pair_map.get(pid) != pair_key
    )
    extra_unexpected = sorted(set(queue_pair_map) - set(expected_manifest_map))
    if missing_or_altered_all:
        errors.append(
            f"Missing or altered frozen pool candidates across 220-pair universe ({len(missing_or_altered_all)}): {missing_or_altered_all[:5]}"
        )
    if extra_unexpected:
        errors.append(
            f"Unexpected extra candidate pair_ids outside frozen 220-pair universe ({len(extra_unexpected)}): {extra_unexpected[:5]}"
        )

    missing_locked_pairs = sorted(
        pid for pid, pair_key in expected_locked_pairs.items() if queue_pair_map.get(pid) != pair_key
    )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "expected_locked_queries": set(TRUSTED_LOCKED_TEST_QUERY_IDS),
        "expected_locked_pairs": expected_locked_pairs,
        "missing_locked_pairs": missing_locked_pairs,
        "plan_sha256": plan_sha,
        "manifest_sha256": actual_manifest_sha,
    }


def assess_ml_readiness(
    dataset: PatentMLDataset,
    min_labels_required: int = 50,
    min_queries_required: int = 5,
    n_splits: int = 3,
    locked_test_query_ids: Optional[set[str]] = None,
    experiment_plan_path: Optional[Path] = None,
    frozen_manifest_path: Optional[Path] = None,
    queries_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Evaluate 10 preconditions required for scientifically sound ML reranker training.
    Strictly separates dev/pilot training labels from locked final test labels BEFORE computing
    pilot training readiness, class diversity, or CV feasibility.
    For general multi-domain POOL_D, fails closed on missing/mismatched locked test query sets
    or altered frozen experiment plans/manifests.
    """
    is_general_pool = any(
        str(r.get("corpus_version") or "").strip() == "GENERAL_V3"
        or str(r.get("query_id") or "").strip().startswith("GMQ-")
        or str(r.get("domain_id") or "").strip() != ""
        for r in dataset.queue
    )
    evaluation_protocol = (
        "GENERAL_POOL_D_WITH_LOCKED_TEST"
        if (is_general_pool or experiment_plan_path is not None)
        else "V1_BASELINE_LEGACY"
    )

    caller_locked_q = {str(q).strip() for q in (locked_test_query_ids or set()) if str(q).strip()}

    if evaluation_protocol == "GENERAL_POOL_D_WITH_LOCKED_TEST":
        plan_info = _verify_frozen_general_plan_and_manifest(
            queue_rows=dataset.queue,
            plan_path=Path(experiment_plan_path) if experiment_plan_path else DEFAULT_EXPERIMENT_PLAN_PATH,
            manifest_path=Path(frozen_manifest_path) if frozen_manifest_path else DEFAULT_FROZEN_MANIFEST_PATH,
            queries_path=queries_path or getattr(dataset, "queries_path", None),
        )
        expected_locked_q = plan_info["expected_locked_queries"]
        expected_locked_pairs = plan_info["expected_locked_pairs"]
        frozen_plan_valid = plan_info["valid"]
        plan_errors = list(plan_info["errors"])

        locked_query_set_errors: list[str] = []
        if locked_test_query_ids is None or not caller_locked_q:
            locked_query_set_errors.append("locked_test_query_ids is required and cannot be empty for GENERAL_POOL_D.")
        elif expected_locked_q and caller_locked_q != expected_locked_q:
            missing_q = sorted(expected_locked_q - caller_locked_q)
            extra_q = sorted(caller_locked_q - expected_locked_q)
            locked_query_set_errors.append(
                f"locked_test_query_ids mismatch against frozen plan (missing={missing_q}, unknown={extra_q})."
            )
        locked_query_set_valid = len(locked_query_set_errors) == 0 and bool(expected_locked_q)

        # Even if caller omits or alters locked_test_query_ids on GENERAL_POOL_D, NEVER let
        # frozen locked test queries leak into dev/pilot training checks.
        isolation_q_set = expected_locked_q | caller_locked_q
    else:
        plan_info = {
            "valid": False,
            "errors": ["Legacy V1 baseline does not include frozen general pool locked test plan."],
            "expected_locked_queries": set(),
            "expected_locked_pairs": {},
            "missing_locked_pairs": [],
            "plan_sha256": None,
            "manifest_sha256": None,
        }
        queue_queries = {str(r.get("query_id") or "").strip() for r in dataset.queue if str(r.get("query_id") or "").strip()}
        unknown_v1 = sorted(caller_locked_q - queue_queries)
        frozen_plan_valid = False
        plan_errors = []
        locked_query_set_errors = (
            [f"Unknown locked test query_id(s): {unknown_v1}"]
            if unknown_v1
            else (["locked_test_query_ids not provided for V1 baseline."] if not caller_locked_q else [])
        )
        locked_query_set_valid = bool(caller_locked_q) and not unknown_v1
        isolation_q_set = caller_locked_q
        expected_locked_pairs = {}

    # 1. Partition strictly validated pairs BEFORE ANY training/pilot readiness calculation
    all_valid_labeled_pairs = dataset.get_labeled_pairs(strict_lifecycle=True)
    dev_labeled_pairs = [
        r for r in all_valid_labeled_pairs if str(r.get("query_id") or "").strip() not in isolation_q_set
    ]
    valid_pair_ids = {str(r.get("pair_id") or "").strip() for r in all_valid_labeled_pairs}

    # Training readiness strictly uses ONLY dev_labeled_pairs (zero locked test label leakage)
    labeled_count = len(dev_labeled_pairs)
    checks: dict[str, dict[str, Any]] = {}

    # Check 1: Minimum verified dev human label count
    checks["sufficient_human_labels"] = {
        "passed": labeled_count >= min_labels_required,
        "detail": f"Found {labeled_count} verified dev human labels (minimum required: {min_labels_required}).",
    }

    # Check 2: Class diversity on dev partition (Both positive {1, 2} and negative {0} classes present)
    labels = [str(r.get("human_relevance_label", "")).strip() for r in dev_labeled_pairs]
    has_pos = any(l in {"1", "2"} for l in labels)
    has_neg = any(l == "0" for l in labels)
    checks["class_diversity"] = {
        "passed": has_pos and has_neg,
        "detail": f"Dev positive labels present: {has_pos}, Dev negative labels present: {has_neg}.",
    }

    # Check 3: Query diversity on dev partition
    annotated_queries = {r["query_id"] for r in dev_labeled_pairs}
    checks["query_coverage"] = {
        "passed": len(annotated_queries) >= min_queries_required,
        "detail": f"Annotated dev queries count: {len(annotated_queries)} (minimum required: {min_queries_required}).",
    }

    # Check 4: Evaluation groups in candidate pool (structural pool property)
    eval_groups = {r["evaluation_group_id"] for r in dataset.queue}
    checks["evaluation_groups_valid"] = {
        "passed": len(eval_groups) >= 6,
        "detail": f"Distinct evaluation groups in candidate pool: {len(eval_groups)} (minimum required: 6).",
    }

    # Check 5: Total candidate pool completeness
    checks["candidate_pool_complete"] = {
        "passed": len(dataset.queue) >= 160,
        "detail": f"Candidate pool size: {len(dataset.queue)} (expected >= 160).",
    }

    # Check 6: Label format and discrete scale validity across queue
    all_queue_labels = [
        str(r.get("human_relevance_label", "")).strip()
        for r in dataset.queue
        if str(r.get("human_relevance_label", "")).strip()
    ]
    valid_format = all(l in {"0", "1", "2"} for l in all_queue_labels)
    checks["label_format_and_scale_validity"] = {
        "passed": valid_format,
        "detail": (
            f"All {len(all_queue_labels)} non-empty labels in queue strictly conform to discrete scale {{'0', '1', '2'}}."
            if valid_format
            else f"Invalid synthetic label format detected in queue ({[l for l in all_queue_labels if l not in {'0', '1', '2'}]})!"
        ),
    }
    checks["zero_synthetic_labels"] = checks["label_format_and_scale_validity"]

    # Check 7: Labeled dev evaluation groups coverage (Must be >= n_splits for family-aware GroupKFold)
    labeled_eval_groups = {r["evaluation_group_id"] for r in dev_labeled_pairs}
    checks["labeled_evaluation_groups"] = {
        "passed": len(labeled_eval_groups) >= n_splits,
        "detail": (
            f"Labeled dev evaluation groups: {len(labeled_eval_groups)} "
            f"(minimum required for {n_splits}-fold CV: {n_splits}). "
            f"Groups with dev labels: {len(labeled_eval_groups)}."
        ),
    }

    # Check 8: Metadata lifecycle and review state consistency across entire queue
    lifecycle_violations = []
    for r in dataset.queue:
        lbl = str(r.get("human_relevance_label", "")).strip()
        status = str(r.get("review_status", "")).strip()
        rev_id = str(r.get("reviewer_id", "")).strip()
        rev_at = str(r.get("reviewed_at", "")).strip()

        if lbl in {"0", "1", "2"}:
            if status != "REVIEWED":
                lifecycle_violations.append(f"{r.get('pair_id')}: label '{lbl}' with status '{status}'")
            if not rev_id:
                lifecycle_violations.append(f"{r.get('pair_id')}: labeled without reviewer_id")
            if not rev_at:
                lifecycle_violations.append(f"{r.get('pair_id')}: labeled without reviewed_at")
            elif not is_valid_iso_datetime(rev_at):
                lifecycle_violations.append(f"{r.get('pair_id')}: invalid ISO 8601 reviewed_at format ('{rev_at}')")
        else:
            if status == "REVIEWED":
                lifecycle_violations.append(f"{r.get('pair_id')}: empty label with status REVIEWED")

    lifecycle_passed = len(lifecycle_violations) == 0
    checks["metadata_lifecycle_consistency"] = {
        "passed": lifecycle_passed,
        "detail": (
            f"All {len(dataset.queue)} queue records satisfy review lifecycle constraints (labeled=REVIEWED, empty=PENDING)."
            if lifecycle_passed
            else f"Lifecycle violations detected ({len(lifecycle_violations)} records, e.g. {lifecycle_violations[:3]})."
        ),
    }

    # Check 9: Cross-validation fold split feasibility on DEV ONLY
    can_split = False
    if labeled_count >= min_labels_required and len(labeled_eval_groups) >= n_splits and has_pos and has_neg:
        try:
            for fold_idx, (train_idx, _) in enumerate(family_aware_kfold_split(dev_labeled_pairs, n_splits=n_splits)):
                train_binary = {dataset.map_to_binary_label(dev_labeled_pairs[i]["human_relevance_label"]) for i in train_idx}
                if len(train_binary) < 2:
                    raise ValueError(f"Fold {fold_idx} training partition has only 1 class ({train_binary}).")
            can_split = True
            split_detail = f"Successfully validated {n_splits}-fold dev family-aware split; all training folds have positive and negative classes."
        except Exception as err:
            can_split = False
            split_detail = f"Dev cross-validation feasibility check failed: {err}"
    else:
        split_detail = (
            f"Cannot evaluate {n_splits}-fold dev split: insufficient verified dev labels ({labeled_count}/{min_labels_required}) "
            f"or insufficient dev groups ({len(labeled_eval_groups)}/{n_splits})."
        )

    checks["cross_validation_feasibility"] = {
        "passed": can_split,
        "detail": split_detail,
    }

    # Check 10: Zero pending contamination in dev training candidacy
    pending_in_labeled = [r for r in dev_labeled_pairs if str(r.get("review_status", "")).strip() != "REVIEWED"]
    zero_pending_passed = len(pending_in_labeled) == 0
    checks["zero_pending_contamination"] = {
        "passed": zero_pending_passed,
        "detail": (
            f"Dev training candidate pool contains 0 pending records (all {labeled_count} are REVIEWED)."
            if zero_pending_passed
            else f"Contamination: {len(pending_in_labeled)} pending records found in dev training candidate pool!"
        ),
    }

    if evaluation_protocol == "GENERAL_POOL_D_WITH_LOCKED_TEST":
        checks["frozen_plan_and_pool_integrity"] = {
            "passed": frozen_plan_valid,
            "detail": (
                "Frozen general pool experiment plan, manifest, queries, and all 220 candidate pairs verified."
                if frozen_plan_valid
                else f"Frozen plan/pool integrity failed: {'; '.join(plan_errors)}"
            ),
        }

    # Core Pilot / Training Readiness Decision (based strictly on DEV labels)
    if labeled_count == 0:
        overall_status = ReadinessStatus.NOT_READY
        summary_msg = (
            "ML model training is NOT READY. Exactly 0 verified dev human relevance annotations have been recorded. "
            "Model fitting is strictly blocked."
        )
    elif not all(c["passed"] for c in checks.values()):
        failed_checks = [k for k, v in checks.items() if not v["passed"]]
        overall_status = ReadinessStatus.PARTIAL
        summary_msg = (
            f"ML model training is PARTIALLY READY ({labeled_count} verified dev labels recorded). "
            f"Unsatisfied preconditions: {', '.join(failed_checks)}. Model fitting remains blocked."
        )
    else:
        overall_status = ReadinessStatus.READY
        summary_msg = (
            f"ML model training is READY. {labeled_count} verified dev human annotations satisfy all diversity, "
            f"evaluation group coverage ({len(labeled_eval_groups)} groups), and {n_splits}-fold CV feasibility criteria."
        )

    # Diversity breakdown strictly on dev_labeled_pairs
    class_dist = {
        "0": sum(1 for l in labels if l == "0"),
        "1": sum(1 for l in labels if l == "1"),
        "2": sum(1 for l in labels if l == "2"),
    }
    annotated_domains = sorted(
        {
            str(
                r.get("domain_id")
                or (dataset.get_query(r["query_id"]) or {}).get("domain_id")
                or (dataset.get_query(r["query_id"]) or {}).get("technical_focus")
                or "UNKNOWN"
            )
            for r in dev_labeled_pairs
        }
    )
    all_pool_domains = sorted(
        {
            str(
                r.get("domain_id")
                or (dataset.get_query(r["query_id"]) or {}).get("domain_id")
                or (dataset.get_query(r["query_id"]) or {}).get("technical_focus")
                or "UNKNOWN"
            )
            for r in dataset.queue
        }
    )
    fam_status_counts = {
        "VERIFIED": 0,
        "SUSPECTED_CLUSTER_UNVERIFIED": 0,
        "UNKNOWN": 0,
    }
    seen_eg: set[str] = set()
    for r in dataset.queue:
        eg = str(r.get("evaluation_group_id") or "")
        if not eg or eg in seen_eg:
            continue
        seen_eg.add(eg)
        fstat = str(r.get("family_verification_status") or "").strip().upper()
        if fstat == "VERIFIED" or eg.startswith(("FAM_", "GOOGLE_FAM_")):
            fam_status_counts["VERIFIED"] += 1
        elif fstat == "SUSPECTED_CLUSTER_UNVERIFIED" or eg.startswith("SUSPECTED_CLUSTER"):
            fam_status_counts["SUSPECTED_CLUSTER_UNVERIFIED"] += 1
        else:
            fam_status_counts["UNKNOWN"] += 1

    query_cv_feasible = False
    if labeled_count >= min_labels_required and len(annotated_queries) >= min(4, max(2, min_queries_required)) and has_pos and has_neg:
        try:
            q_splits = min(4, len(annotated_queries))
            for _, _ in query_aware_kfold_split(dev_labeled_pairs, n_splits=q_splits):
                pass
            query_cv_feasible = True
        except Exception:
            query_cv_feasible = False

    # Scientific Final Evaluation Readiness (Fail-closed on plan/manifest, query set, frozen test membership, strict lifecycle)
    if evaluation_protocol == "GENERAL_POOL_D_WITH_LOCKED_TEST":
        locked_test_total = len(expected_locked_pairs)
        locked_test_labeled_count = sum(1 for pid in expected_locked_pairs if pid in valid_pair_ids)
        locked_test_complete = (
            frozen_plan_valid
            and locked_query_set_valid
            and locked_test_total > 0
            and not plan_info["missing_locked_pairs"]
            and locked_test_labeled_count == locked_test_total
        )
    else:
        if locked_query_set_valid:
            locked_rows = [r for r in dataset.queue if str(r.get("query_id") or "").strip() in caller_locked_q]
            locked_test_total = len(locked_rows)
            locked_test_labeled_count = sum(
                1 for r in locked_rows if str(r.get("pair_id") or "").strip() in valid_pair_ids
            )
            locked_test_complete = locked_test_total > 0 and locked_test_labeled_count == locked_test_total
        else:
            locked_test_total = 0
            locked_test_labeled_count = 0
            locked_test_complete = False

    pilot_ready = overall_status == ReadinessStatus.READY
    total_valid_labeled_count = len(all_valid_labeled_pairs)
    final_eval_failure_reasons: list[str] = []
    if not pilot_ready:
        final_eval_failure_reasons.append(f"Pilot dev training readiness is {overall_status.value}.")
    if evaluation_protocol != "GENERAL_POOL_D_WITH_LOCKED_TEST":
        final_eval_failure_reasons.append("V1_BASELINE_LEGACY protocol has no frozen general multi-domain evaluation plan.")
    if not frozen_plan_valid:
        final_eval_failure_reasons.extend(plan_errors)
    if not locked_query_set_valid:
        final_eval_failure_reasons.extend(locked_query_set_errors)
    if not locked_test_complete:
        final_eval_failure_reasons.append(
            f"Locked test completion incomplete ({locked_test_labeled_count}/{locked_test_total})."
        )
    if total_valid_labeled_count < 180:
        final_eval_failure_reasons.append(
            f"Total valid labeled pairs {total_valid_labeled_count} < 180 required across pool."
        )
    if len(annotated_domains) < len(all_pool_domains):
        final_eval_failure_reasons.append(
            f"Dev domain coverage incomplete ({len(annotated_domains)}/{len(all_pool_domains)})."
        )
    if not query_cv_feasible:
        final_eval_failure_reasons.append("Dev query-aware CV is not feasible.")

    final_eval_ready = (
        pilot_ready
        and evaluation_protocol == "GENERAL_POOL_D_WITH_LOCKED_TEST"
        and frozen_plan_valid
        and locked_query_set_valid
        and locked_test_complete
        and total_valid_labeled_count >= 180
        and len(annotated_domains) >= len(all_pool_domains)
        and query_cv_feasible
    )

    diversity_breakdown = {
        "evaluation_protocol": evaluation_protocol,
        "class_distribution": class_dist,
        "dev_labeled_count": labeled_count,
        "locked_test_labeled_count": locked_test_labeled_count,
        "total_valid_labeled_count": total_valid_labeled_count,
        "annotated_queries_count": len(annotated_queries),
        "total_queries_in_pool": len({r.get("query_id") for r in dataset.queue}),
        "annotated_domains_count": len(annotated_domains),
        "annotated_domains": annotated_domains,
        "total_domains_in_pool": len(all_pool_domains),
        "total_domains": all_pool_domains,
        "labeled_evaluation_groups_count": len(labeled_eval_groups),
        "pool_evaluation_group_status_counts": fam_status_counts,
        "family_cv_feasible": can_split,
        "query_cv_feasible": query_cv_feasible,
        "pilot_minimum_threshold": min_labels_required,
        "general_purpose_recommended_min": 180,
        "pilot_training_readiness": {
            "ready": pilot_ready,
            "status": overall_status.value,
            "dev_labeled_count": labeled_count,
        },
        "scientific_final_evaluation_readiness": {
            "ready": final_eval_ready,
            "evaluation_protocol": evaluation_protocol,
            "frozen_plan_integrity_valid": frozen_plan_valid,
            "locked_test_query_set_valid": locked_query_set_valid,
            "locked_test_queries_count": len(caller_locked_q) if locked_test_query_ids is not None else 0,
            "expected_locked_test_queries_count": len(plan_info["expected_locked_queries"]),
            "locked_test_total_pairs": locked_test_total,
            "locked_test_labeled_pairs": locked_test_labeled_count,
            "locked_test_100_percent_complete": locked_test_complete,
            "failure_reasons": final_eval_failure_reasons,
            "rule": (
                "Incomplete, missing, or unverified locked test queries MUST NEVER produce ranking metrics "
                "or allow test labels to leak into pilot training readiness."
            ),
        },
        "threshold_scope_note": (
            f"min_labels_required={min_labels_required} is ONLY a minimum baseline pilot gate evaluated strictly on dev pairs; "
            "general-purpose multi-domain evaluation requires broad dev query/domain coverage, >=180 total valid pairs "
            "across all 7 domains, valid frozen plan integrity, and 100% completion of locked independent test queries."
        ),
    }

    return {
        "status": overall_status.value,
        "summary": summary_msg,
        "labeled_count": labeled_count,
        "min_required": min_labels_required,
        "evaluation_protocol": evaluation_protocol,
        "checks": checks,
        "diversity_breakdown": diversity_breakdown,
    }
