"""
CLI Runner for Gate B General V3 Patent Acquisition & Catalog Sync (PAT-0610-D01).

1. Harvests >= 500 unique full-text patents into data/staging/general_v3/.
2. Rebuilds/syncs data/catalog/patent_catalog.sqlite so V3 patents are linked cleanly.
3. Exports PAT-0610-D01 catalog manifest, benchmark report, and English+Turkish scenarios.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.general_v3_harvester import GeneralV3Harvester
from scripts.build_patent_catalog import build_catalog
from scripts.benchmark_catalog import benchmark_catalog
from scripts.run_scenario_queries import run_scenarios


def main() -> None:
    harvester = GeneralV3Harvester()
    v3_manifest = harvester.harvest()
    print("=== V3 HARVEST COMPLETE ===")
    print(f"New Unique Patents:   {v3_manifest['new_unique_patents_accepted']}")
    print(f"Domain Primary Counts:{v3_manifest['domain_counts_primary']}")
    print(f"Network Downloaded:   {v3_manifest['budget_report']['network_downloaded_mb']} MB")
    print(f"V3 Disk Footprint:    {v3_manifest['budget_report']['v3_total_disk_mb']} MB")

    # Sync/rebuild SQLite catalog cleanly so V3 overlaps & non-overlaps link accurately
    cat_summary = build_catalog(task_code="PAT-0610-D01", rebuild=True)
    print(f"Catalog Docs: {cat_summary['imported_documents_count']} | Full-Text: {cat_summary['has_full_text_count']}")

    # Run real catalog benchmark (preserving 100 ms SLA target)
    bench = benchmark_catalog(task_code="PAT-0610-D01")
    print(f"Benchmark p50={bench['global_latency_metrics_ms']['median_p50_ms']} ms | p95={bench['global_latency_metrics_ms']['p95_ms']} ms | meets_sla={bench['global_latency_metrics_ms']['meets_sla']}")

    # Run S1-S7 + TR1-TR3 scenarios on GENERAL_V3 combined corpus & catalog
    run_scenarios(corpus_version="GENERAL_V3", task_code="PAT-0610-D01")


if __name__ == "__main__":
    main()
