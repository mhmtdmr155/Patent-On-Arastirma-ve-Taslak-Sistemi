"""
Patent Metadata Catalog Performance Benchmark (PAT-0600-D01).

Measures:
- SQLite database storage metrics (bytes, MB, page size, total pages).
- Table and index row counts.
- Full-text search latencies (p50, p95, min, max, mean) across 10 query profiles.
- Throughput and scalability assessments for local zero-cost deployment.

Outputs:
- artifacts/PAT-0600-D01_catalog_performance_report.json
"""

import json
from pathlib import Path
import sqlite3
import statistics
import sys
import time
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.catalog_search import PatentCatalogSearcher, DEFAULT_DB_PATH

BENCHMARK_QUERIES = [
    {"name": "Single Keyword (battery)", "query": "battery", "domain": None},
    {"name": "Single Keyword (sensor)", "query": "sensor", "domain": None},
    {"name": "Two Keywords (soil moisture)", "query": "soil moisture", "domain": None},
    {"name": "Complex Multi-term (photoplethysmography heart rate)", "query": "photoplethysmography heart rate", "domain": "DOMAIN_03"},
    {"name": "Domain Filtered (DOMAIN_01)", "query": "irrigation water valve", "domain": "DOMAIN_01"},
    {"name": "Domain Filtered (DOMAIN_02)", "query": "lithium ion battery management", "domain": "DOMAIN_02"},
    {"name": "Domain Filtered (DOMAIN_04)", "query": "computer vision defect inspection", "domain": "DOMAIN_04"},
    {"name": "Cross-domain AI", "query": "artificial intelligence neural network learning", "domain": None},
    {"name": "Date Range Filtered", "query": "solar energy inverter", "domain": None, "start_date": "2015-01-01"},
    {"name": "High Selectivity Compound", "query": "wearable flexible substrate antenna sensor wireless", "domain": None},
]


def benchmark_catalog(
    db_path: Path = DEFAULT_DB_PATH,
    iterations: int = 10,
    task_code: str = "PAT-0610-D01",
    output_path: Optional[Path] = None,
) -> dict:
    print(f"=== EXECUTING CATALOG BENCHMARK ({task_code}) ===")
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    db_size = db_path.stat().st_size
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        page_size = cur.execute("PRAGMA page_size;").fetchone()[0]
        page_count = cur.execute("PRAGMA page_count;").fetchone()[0]
        freelist_count = cur.execute("PRAGMA freelist_count;").fetchone()[0]

        doc_count = cur.execute("SELECT count(*) FROM patent_documents;").fetchone()[0]
        class_count = cur.execute("SELECT count(*) FROM patent_classifications;").fetchone()[0]
        tag_count = cur.execute("SELECT count(*) FROM patent_domain_tags;").fetchone()[0]
        fts_count = cur.execute("SELECT count(*) FROM patent_fts;").fetchone()[0]
        ft_verified = cur.execute("SELECT count(*) FROM patent_documents WHERE has_full_text = 1;").fetchone()[0]
        claims_verified = cur.execute(
            "SELECT count(*) FROM patent_documents WHERE text_availability_status = 'CLAIMS_AND_DESCRIPTION_VERIFIED';"
        ).fetchone()[0]
    finally:
        conn.close()

    searcher = PatentCatalogSearcher(db_path=db_path)
    query_benchmarks = []
    all_latencies = []

    for bq in BENCHMARK_QUERIES:
        q_name = bq["name"]
        query = bq["query"]
        domain = bq.get("domain")
        s_date = bq.get("start_date")

        latencies_ms = []
        _, cov = searcher.search(query=query, domain_id=domain, start_date=s_date, limit=10)
        hits = cov.total_matching_patents

        for _ in range(iterations):
            t0 = time.perf_counter()
            searcher.search(query=query, domain_id=domain, start_date=s_date, limit=10)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        all_latencies.extend(latencies_ms)
        p50 = statistics.median(latencies_ms)
        mean_val = statistics.mean(latencies_ms)
        p95 = sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]
        min_val = min(latencies_ms)
        max_val = max(latencies_ms)

        q_res = {
            "query_name": q_name,
            "query": query,
            "domain_filter": domain,
            "date_filter": s_date,
            "total_hits": hits,
            "iterations": iterations,
            "latency_ms_min": round(min_val, 2),
            "latency_ms_mean": round(mean_val, 2),
            "latency_ms_median_p50": round(p50, 2),
            "latency_ms_p95": round(p95, 2),
            "latency_ms_max": round(max_val, 2),
        }
        query_benchmarks.append(q_res)
        print(f"[{q_name}] Hits: {hits:,} | p50: {p50:.2f} ms | p95: {p95:.2f} ms")

    global_p50 = statistics.median(all_latencies)
    global_p95 = sorted(all_latencies)[int(len(all_latencies) * 0.95)]
    global_mean = statistics.mean(all_latencies)

    report = {
        "task_code": task_code,
        "benchmark_profile": "SQLite FTS5 Local Search Performance",
        "database_file": str(db_path.relative_to(PROJECT_ROOT).as_posix()),
        "storage_metrics": {
            "total_size_bytes": db_size,
            "total_size_mb": round(db_size / (1024 * 1024), 2),
            "sqlite_page_size": page_size,
            "sqlite_page_count": page_count,
            "sqlite_freelist_count": freelist_count,
        },
        "table_row_counts": {
            "patent_documents": doc_count,
            "patent_classifications": class_count,
            "patent_domain_tags": tag_count,
            "patent_fts": fts_count,
            "full_text_verified_documents": ft_verified,
            "claims_and_description_verified_documents": claims_verified,
        },
        "global_latency_metrics_ms": {
            "total_benchmark_executions": len(all_latencies),
            "mean_latency_ms": round(global_mean, 2),
            "median_p50_ms": round(global_p50, 2),
            "p95_ms": round(global_p95, 2),
            "latency_sla_target_ms": 100.0,
            "meets_sla": bool(global_p95 < 100.0),
        },
        "query_benchmarks": query_benchmarks,
    }

    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_path or (artifacts_dir / f"{task_code}_catalog_performance_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved benchmark report to: {report_path}")

    return report


if __name__ == "__main__":
    benchmark_catalog()
