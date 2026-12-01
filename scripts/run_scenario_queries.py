"""
Catalog & Technical Evidence Scenario Queries Runner (PAT-0610-D01).

Runs 7 English scenario queries (S1-S7, preserving critical terms like 'submarine' in S4)
plus 3 Turkish technical queries (TR1-TR3) across:
- BROAD_DISCOVERY (SQLite FTS5 catalog OR & AND modes)
- TECHNICAL_EVIDENCE_SEARCH (Local verified full-text BM25 corpus)
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.bm25_engine import BM25SearchEngine, CORPUS_VERSIONS
from src.retrieval.catalog_search import (
    DEFAULT_DB_PATH,
    PatentCatalogSearcher,
    normalize_turkish_technical_query,
)

ENGLISH_SCENARIOS = [
    {"scenario_id": "S1", "name": "Software / AI Vulnerability Detection", "query": "AI-assisted source code vulnerability detection", "domain_id": None},
    {"scenario_id": "S2", "name": "Robotics & Force Feedback", "query": "Robotic manipulation using force feedback", "domain_id": None},
    {"scenario_id": "S3", "name": "Spectroscopic Materials Analysis", "query": "Laboratory spectroscopic materials analysis", "domain_id": None},
    {"scenario_id": "S4", "name": "Submarine Hydrogen Fuel Cell", "query": "Submarine hydrogen fuel cell controller", "domain_id": None},
    {"scenario_id": "S5", "name": "Textile Chemical Finishing", "query": "Textile chemical finishing process", "domain_id": None},
    {"scenario_id": "S6", "name": "Wearable Health Sensors", "query": "Wearable photoplethysmography sensor", "domain_id": "DOMAIN_03"},
    {"scenario_id": "S7", "name": "Smart Irrigation Moisture Control", "query": "Smart irrigation soil moisture control", "domain_id": "DOMAIN_01"},
]

TURKISH_SCENARIOS = [
    {"scenario_id": "TR1", "name": "TR Yazılım Güvenlik Açığı", "query": "yapay zekâ destekli kaynak kodu güvenlik açığı tespiti", "domain_id": None},
    {"scenario_id": "TR2", "name": "TR Robotik Kol Kuvvet Geri Bildirimi", "query": "kuvvet geri bildirimi kullanan robotik kol", "domain_id": None},
    {"scenario_id": "TR3", "name": "TR Akıllı Sulama Toprak Nemi", "query": "akıllı sulama ve toprak nemi sensör kontrolü", "domain_id": None},
]


def run_scenarios(
    db_path: Path = DEFAULT_DB_PATH,
    corpus_version: str = "MULTIDOMAIN_V2",
    task_code: str = "PAT-0610-D01",
    output_dir: Optional[Path] = None,
) -> dict:
    searcher = PatentCatalogSearcher(db_path=db_path)
    if corpus_version not in CORPUS_VERSIONS or not Path(CORPUS_VERSIONS[corpus_version]["chunks_path"]).exists():
        corpus_version = "BASELINE_V1"
    bm25_engine = BM25SearchEngine.from_corpus_version(corpus_version)

    all_results = []
    coverage_examples = []

    print(f"=== EXECUTING {task_code} SCENARIOS (Catalog + {corpus_version}) ===")

    for sc in ENGLISH_SCENARIOS + TURKISH_SCENARIOS:
        sc_id = sc["scenario_id"]
        query = sc["query"]
        domain = sc["domain_id"]
        norm_info = normalize_turkish_technical_query(query)

        # 1. Broad Discovery (OR)
        or_res, or_cov = searcher.search(query=query, domain_id=domain, match_mode="OR", limit=5)
        # 2. Strict Discovery (AND)
        and_res, and_cov = searcher.search(query=query, domain_id=domain, match_mode="AND", limit=5)
        # 3. Technical Evidence (Fulltext BM25)
        ft_res, ft_cov = bm25_engine.search_with_coverage(
            query=query,
            top_k_patents=5,
            enable_turkish_normalization=sc_id.startswith("TR"),
        )

        rec = {
            "scenario_id": sc_id,
            "scenario_name": sc["name"],
            "original_query": query,
            "query_normalization": norm_info if sc_id.startswith("TR") else None,
            "target_domain": domain,
            "broad_discovery_or": {
                "total_hits_found": or_cov.total_matching_patents,
                "returned_count": len(or_res),
                "top_results": [r.to_dict() for r in or_res],
                "coverage_report": or_cov.to_dict(),
            },
            "broad_discovery_and": {
                "total_hits_found": and_cov.total_matching_patents,
                "returned_count": len(and_res),
                "top_results": [r.to_dict() for r in and_res],
            },
            "technical_evidence_search": {
                "corpus_version": corpus_version,
                "total_hits_found": ft_cov.total_matching_patents,
                "returned_count": len(ft_res),
                "top_results": [
                    {
                        "publication_number": r.publication_number,
                        "title": r.title,
                        "bm25_score": r.bm25_score,
                        "text_availability_status": r.text_availability_status,
                        "has_claims": r.has_claims,
                        "claims_count": r.claims_count,
                        "chunk_id": r.chunk_id,
                        "best_section": r.best_section,
                        "best_passage_preview": r.best_passage[:280],
                        "source_name": r.source_name,
                    }
                    for r in ft_res
                ],
                "coverage_report": ft_cov.to_dict(),
            },
        }
        all_results.append(rec)
        if sc_id in {"S1", "S4", "S7", "TR1"}:
            coverage_examples.append({
                "scenario_id": sc_id,
                "broad_discovery_coverage": or_cov.to_dict(),
                "technical_evidence_coverage": ft_cov.to_dict(),
            })

        print(
            f"[{sc_id}] OR={or_cov.total_matching_patents:,} | AND={and_cov.total_matching_patents:,} | "
            f"FT({corpus_version})={ft_cov.total_matching_patents}"
        )

    out_dir = output_dir or (PROJECT_ROOT / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / f"{task_code}_scenario_queries_results.json"
    results_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    cov_path = out_dir / f"{task_code}_coverage_contract_examples.json"
    cov_path.write_text(json.dumps(coverage_examples, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved scenarios to: {results_path}")
    return {"scenarios_run": len(all_results), "results_path": str(results_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run English and Turkish scenario queries.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--corpus-version", type=str, default="MULTIDOMAIN_V2")
    parser.add_argument("--task-code", type=str, default="PAT-0610-D01")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    run_scenarios(
        db_path=args.db_path,
        corpus_version=args.corpus_version,
        task_code=args.task_code,
        output_dir=args.output_dir,
    )
