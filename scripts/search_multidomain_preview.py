"""Multi-Domain BM25 Preview Search CLI (PAT-0500-D01).

Enables cross-domain and domain-filtered patent search with BM25 Okapi over:
1. BASELINE_V1: 34 Smart Irrigation patents (1,504 chunks)
2. MULTIDOMAIN_V2_PREVIEW: 15 In-scope candidate patents across 3 new domains (510 chunks)
3. COMBINED_PREVIEW: 49 patents across 4 domains (2,014 chunks)

Displays Top-5 results with:
- BM25 score
- Matched best passage & section
- Official source URL & document kind
- Primary technical domain
- Evaluates against Q20 negative control & multi-domain draft queries
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.bm25_engine import BM25SearchEngine

BASELINE_PATENTS = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
BASELINE_CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

V2_PREVIEW_PATENTS = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl"
V2_PREVIEW_CHUNKS = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_chunks.jsonl"

COMBINED_PATENTS = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents_combined.jsonl"
COMBINED_CHUNKS = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_chunks_combined.jsonl"


def search_multidomain(
    query_text: str,
    corpus_version: str = "combined",
    domain_filter: Optional[str] = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Execute BM25 search over selected corpus version with optional domain filtering."""
    if corpus_version == "baseline":
        chunks_file = BASELINE_CHUNKS
        patents_file = BASELINE_PATENTS
    elif corpus_version == "v2_preview":
        chunks_file = V2_PREVIEW_CHUNKS
        patents_file = V2_PREVIEW_PATENTS
    else:  # combined
        chunks_file = COMBINED_CHUNKS
        patents_file = COMBINED_PATENTS

    if not chunks_file.exists() or not patents_file.exists():
        raise FileNotFoundError(f"Corpus files not found: {chunks_file} or {patents_file}")

    engine = BM25SearchEngine(chunks_path=chunks_file, patents_path=patents_file)
    # Fix BULGU G: If domain_filter is provided, evaluate across all patents to prevent premature truncation
    search_k = len(engine.patent_metadata_map) if domain_filter else max(top_k * 5, 50)
    raw_results = engine.search(query_text, top_k_patents=search_k)

    # Load patent domain mapping and document kind
    patent_metadata = {}
    with open(patents_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                patent_metadata[p["publication_number"]] = {
                    "domain": p.get("technical_domain", "UNKNOWN"),
                    "kind": p.get("document_kind", "UNVERIFIED"),
                }

    filtered_results = []
    for r in raw_results:
        pub = r.publication_number
        meta = patent_metadata.get(pub, {"domain": "UNKNOWN", "kind": "UNVERIFIED"})
        dom = meta["domain"]
        if domain_filter:
            if domain_filter.lower() not in dom.lower():
                continue
        res_dict = r.to_dict()
        res_dict["technical_domain"] = dom
        res_dict["document_kind"] = meta["kind"]
        filtered_results.append(res_dict)
        if len(filtered_results) >= top_k:
            break

    return filtered_results


def format_search_results(results: list[dict[str, Any]], query_text: str, corpus: str, domain: Optional[str]) -> str:
    """Format results into a human-readable and testable string."""
    out = []
    out.append(f"Query: '{query_text}' | Corpus: {corpus} | Domain Filter: {domain or 'ALL'}")
    out.append("-" * 75)
    if not results:
        out.append("No matching patents found.")
        return "\n".join(out)

    for i, res in enumerate(results, start=1):
        out.append(f"[{i}] {res['publication_number']} - Score: {res['score']:.4f}")
        out.append(f"    Title: {res['title']}")
        out.append(f"    Domain: {res['technical_domain']}")
        out.append(f"    Document Kind: {res['document_kind']}")
        out.append(f"    Source URL: {res['source_url']}")
        out.append(f"    Best Section: {res['best_section']} (Chunk: {res['chunk_id']})")
        snippet = res['best_passage'][:200] + ("..." if len(res['best_passage']) > 200 else "")
        out.append(f"    Snippet: {snippet}")
        out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Multi-Domain BM25 Preview Search CLI")
    parser.add_argument("query", nargs="?", default="battery state of charge estimation extended kalman filter", help="Search query")
    parser.add_argument("--corpus", choices=["baseline", "v2_preview", "combined"], default="combined", help="Corpus version")
    parser.add_argument("--domain", choices=["DOMAIN_01", "DOMAIN_02", "DOMAIN_03", "DOMAIN_04"], default=None, help="Filter by technical domain")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results")
    args = parser.parse_args()

    results = search_multidomain(
        query_text=args.query,
        corpus_version=args.corpus,
        domain_filter=args.domain,
        top_k=args.top_k,
    )
    print(format_search_results(results, args.query, args.corpus, args.domain))


if __name__ == "__main__":
    main()
