"""
Pre-Registered & Frozen Scientific Experiment Plan Generator (PAT-0700-D01-R01 Section 05).

Freezes independent final test queries vs development/pilot queries BEFORE any human labels exist.
Computes purely structural (unlabeled) split diagnostics across Protocols A, B, and C,
and records strict scientific evaluation rules (zero missing-label=0 assumption, no metrics on
incomplete test queries, no leakage into model/hyperparameter selection).
"""

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.family_audit import resolve_cautious_family_metadata, summarize_family_audit
from src.ml.splitting import (
    family_aware_kfold_split,
    joint_query_family_split,
    partition_dev_and_locked_test_queries,
    query_aware_kfold_split,
)

DEFAULT_MANIFEST_PATH = ROOT_DIR / "artifacts" / "PAT-0700-D01_general_pool_manifest.csv"
DEFAULT_QUERIES_PATH = ROOT_DIR / "data" / "annotations" / "general_multidomain_queries.csv"
DEFAULT_PLAN_PATH = ROOT_DIR / "artifacts" / "PAT-0700-D01-R01_experiment_plan.json"

# Locked BEFORE human labeling starts: 1 independent final test query per domain (7 domains = 7 queries / 77 pairs)
# Pilot calibration queries (GMQ-01, 04, 07, 10, 13, 16, 19) remain strictly inside DEV pool.
LOCKED_TEST_QUERY_IDS = [
    "GMQ-03",  # DOMAIN_01
    "GMQ-06",  # DOMAIN_02
    "GMQ-09",  # DOMAIN_03
    "GMQ-12",  # DOMAIN_04
    "GMQ-15",  # DOMAIN_05
    "GMQ-18",  # DOMAIN_06
    "GMQ-20",  # DOMAIN_07
]


def build_locked_experiment_plan(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    output_plan_path: Path = DEFAULT_PLAN_PATH,
    allow_overwrite_frozen: bool = False,
) -> dict:
    if (
        Path(output_plan_path).resolve() == DEFAULT_PLAN_PATH.resolve()
        and DEFAULT_PLAN_PATH.exists()
        and not allow_overwrite_frozen
    ):
        raise FileExistsError(
            f"Frozen locked experiment plan already exists at {output_plan_path}. "
            "Refusing accidental overwrite; pass an isolated temp path or allow_overwrite_frozen=True."
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(queries_path, "r", encoding="utf-8") as f:
        queries = list(csv.DictReader(f))

    # Re-verify cautious family audit across real 609 patents preserves exact groups
    comb_patents_path = ROOT_DIR / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl"
    pat_recs = [json.loads(l) for l in comb_patents_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    resolved_fams = resolve_cautious_family_metadata(pat_recs)
    fam_audit = summarize_family_audit(resolved_fams)

    # Confirm zero drift between manifest evaluation_group_id and updated family_audit
    drift_pairs = [
        r["pair_id"]
        for r in rows
        if r["evaluation_group_id"] != resolved_fams[r["publication_number"]]["evaluation_group_id"]
    ]

    locked_set = set(LOCKED_TEST_QUERY_IDS)
    dev_queries = [q["query_id"] for q in queries if q["query_id"] not in locked_set]
    pilot_pair_queries = sorted({r["query_id"] for r in rows if r.get("pilot_batch") == "PILOT_SESSION_01"})
    pilot_overlap_with_locked_test = sorted(set(pilot_pair_queries).intersection(locked_set))

    iso = partition_dev_and_locked_test_queries(rows, locked_set)
    dev_rows = [rows[i] for i in iso["dev_indices"]]

    # Structural split counts (unlabeled — NOT model performance)
    proto_a_folds = [
        {
            "fold": idx + 1,
            "train_pairs": len(tr),
            "val_pairs": len(te),
            "train_queries": len({dev_rows[i]["query_id"] for i in tr}),
            "val_queries": len({dev_rows[i]["query_id"] for i in te}),
        }
        for idx, (tr, te) in enumerate(query_aware_kfold_split(dev_rows, n_splits=4))
    ]
    proto_b_folds = [
        {
            "fold": idx + 1,
            "train_pairs": len(tr),
            "val_pairs": len(te),
            "train_groups": len({dev_rows[i]["evaluation_group_id"] for i in tr}),
            "val_groups": len({dev_rows[i]["evaluation_group_id"] for i in te}),
        }
        for idx, (tr, te) in enumerate(family_aware_kfold_split(dev_rows, n_splits=3))
    ]
    proto_c_full = joint_query_family_split(rows, test_query_ratio=0.25, seed=42)
    # Also test joint 2D strictly respecting LOCKED_TEST_QUERY_IDS vs DEV_QUERIES (disjoint queries + disjoint families)
    dev_groups = {rows[i]["evaluation_group_id"] for i in iso["dev_indices"]}
    test_groups = {rows[i]["evaluation_group_id"] for i in iso["locked_test_indices"]}
    shared_groups_dev_test = dev_groups & test_groups
    # Strict family-disjoint filter on locked test vs dev: drop cross-boundary pairs whose group appears in both
    strict_dev_2d = [i for i in iso["dev_indices"] if rows[i]["evaluation_group_id"] not in shared_groups_dev_test]
    strict_test_2d = [i for i in iso["locked_test_indices"] if rows[i]["evaluation_group_id"] not in shared_groups_dev_test]
    dropped_locked_2d = [
        rows[i]["pair_id"]
        for i in range(len(rows))
        if rows[i]["evaluation_group_id"] in shared_groups_dev_test
    ]

    plan = {
        "plan_version": "EXP_PLAN_PAT0700_D01_R01_V1",
        "task_code": "PAT-0700-D01-R01",
        "pre_registered_before_human_labels": True,
        "structural_diagnostics_only_not_model_performance": True,
        "frozen_pool_manifest_path": "artifacts/PAT-0700-D01_general_pool_manifest.csv",
        "frozen_pool_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "total_frozen_pairs": len(rows),
        "total_queries": len(queries),
        "family_audit_evaluation_group_drift_count": len(drift_pairs),
        "conflicting_verified_unknown_links_in_corpus": fam_audit["conflicting_family_links_count"],
        "query_partition": {
            "dev_and_cv_queries": dev_queries,
            "dev_pairs_count": len(iso["dev_indices"]),
            "pilot_session_01_queries": pilot_pair_queries,
            "pilot_overlap_with_locked_test_queries": pilot_overlap_with_locked_test,
            "locked_final_test_queries": LOCKED_TEST_QUERY_IDS,
            "locked_final_test_pairs_count": len(iso["locked_test_indices"]),
            "isolation_rule": (
                "LOCKED_FINAL_TEST_QUERIES (1 per domain across 7 domains = 77 pairs) MUST NEVER be used "
                "for pilot calibration, feature selection, hyperparameter tuning, or model selection."
            ),
        },
        "protocols": {
            "protocol_A_query_aware_cv_on_dev": {
                "n_splits": 4,
                "zero_query_leakage": True,
                "folds": proto_a_folds,
            },
            "protocol_B_family_aware_cv_on_dev": {
                "n_splits": 3,
                "zero_family_or_cluster_leakage": True,
                "folds": proto_b_folds,
            },
            "protocol_C_joint_2d_default_on_220": {
                "protocol": proto_c_full["protocol"],
                "bipartite_components_count": proto_c_full["bipartite_components_count"],
                "train_pairs_count": len(proto_c_full["train_indices"]),
                "test_pairs_count": len(proto_c_full["test_indices"]),
                "dropped_cross_boundary_count": len(proto_c_full["dropped_cross_boundary_indices"]),
                "dropped_cross_boundary_pair_ids": [
                    rows[i]["pair_id"] for i in proto_c_full["dropped_cross_boundary_indices"]
                ],
                "boundary_note": proto_c_full["boundary_note"],
            },
            "protocol_C_locked_test_2d_strict": {
                "train_dev_pairs_count": len(strict_dev_2d),
                "locked_test_pairs_count": len(strict_test_2d),
                "shared_evaluation_groups_across_dev_and_locked_test": sorted(shared_groups_dev_test),
                "dropped_cross_boundary_count": len(dropped_locked_2d),
                "dropped_cross_boundary_pair_ids": dropped_locked_2d,
            },
        },
        "scientific_evaluation_rules": [
            "Missing/unlabeled candidates MUST NEVER be treated as label 0 (negative).",
            "Incomplete locked test queries (< 100% of 11 candidates labeled) MUST NOT produce ranking metrics (NDCG/MAP/Recall@K).",
            "ZERO_BM25_CONTROL means outside positive BM25 passage hits (score <= 0.0 / non-candidate), NOT irrelevant human ground truth.",
            "Recall@K inside this 220-pair frozen candidate pool is relative pool recall ONLY, never universal patent corpus recall.",
        ],
    }

    output_plan_path.parent.mkdir(parents=True, exist_ok=True)
    output_plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


if __name__ == "__main__":
    p = build_locked_experiment_plan()
    print(json.dumps({
        "drift_count": p["family_audit_evaluation_group_drift_count"],
        "pilot_overlap_with_locked_test": p["query_partition"]["pilot_overlap_with_locked_test_queries"],
        "dev_pairs": p["query_partition"]["dev_pairs_count"],
        "locked_test_pairs": p["query_partition"]["locked_final_test_pairs_count"],
        "proto_c_default": {
            "comps": p["protocols"]["protocol_C_joint_2d_default_on_220"]["bipartite_components_count"],
            "train": p["protocols"]["protocol_C_joint_2d_default_on_220"]["train_pairs_count"],
            "test": p["protocols"]["protocol_C_joint_2d_default_on_220"]["test_pairs_count"],
            "dropped": p["protocols"]["protocol_C_joint_2d_default_on_220"]["dropped_cross_boundary_count"],
        },
        "proto_c_locked": p["protocols"]["protocol_C_locked_test_2d_strict"],
    }, indent=2))
