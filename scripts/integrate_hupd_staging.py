"""Integrate Harvested HUPD Full-Text Records into Multi-Domain Staging Corpus (PAT-0500-D02).

Reads raw JSONs from data/staging/multidomain_v2/hupd_raw, verifies integrity,
parses into MultidomainPatentRecord dicts, strictly validates with validate_multidomain_record,
and appends to data/staging/multidomain_v2/multidomain_patents.jsonl.
"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hupd_fulltext import HUPDFullTextHarvester
from src.data.multidomain import validate_multidomain_record

STAGING_PATENTS_PATH = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_patents.jsonl"


def main():
    print("=== INTEGRATING HUPD FULL-TEXT CANDIDATES INTO STAGING ===")
    
    # Read existing pilot records (30 records)
    existing_records = []
    if STAGING_PATENTS_PATH.exists():
        with open(STAGING_PATENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing_records.append(json.loads(line))
    
    print(f"Loaded {len(existing_records)} existing staging records.")
    existing_pubs = {r["publication_number"] for r in existing_records}
    
    # Run harvester or load parsed candidates (25 per domain)
    harvester = HUPDFullTextHarvester(max_download_bytes=140 * 1024 * 1024)
    hupd_records, summary = harvester.harvest(targets={"DOMAIN_02": 25, "DOMAIN_03": 25, "DOMAIN_04": 25})
    print(f"Harvested {len(hupd_records)} HUPD full-text records across 3 domains.")
    print(f"Harvest Summary: {summary}")
    
    added_count = 0
    new_records = list(existing_records)
    for rec in hupd_records:
        pub = rec["publication_number"]
        if pub in existing_pubs:
            continue
        
        # Strict validation
        is_valid, reasons = validate_multidomain_record(rec)
        if not is_valid:
            print(f"WARNING: Validation failed for {pub}: {reasons}")
            continue
        
        new_records.append(rec)
        existing_pubs.add(pub)
        added_count += 1
    
    print(f"Added {added_count} new validated HUPD records. Total staging records: {len(new_records)}")
    
    # Write back to STAGING_PATENTS_PATH
    with open(STAGING_PATENTS_PATH, "w", encoding="utf-8") as f:
        for r in new_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
    print(f"Successfully wrote {len(new_records)} records to {STAGING_PATENTS_PATH}")
    
    # Verification pass on all records
    print("\nVerifying all records in staging...")
    total_valid = 0
    in_scope_count = 0
    borderline_count = 0
    out_of_scope_count = 0
    by_domain = {}
    
    for r in new_records:
        ok, reasons = validate_multidomain_record(r)
        if ok:
            total_valid += 1
        st = r.get("domain_scope_status")
        if st == "IN_SCOPE":
            in_scope_count += 1
        elif st == "BORDERLINE":
            borderline_count += 1
        elif st == "OUT_OF_SCOPE":
            out_of_scope_count += 1
            
        dom = r.get("primary_domain", "UNKNOWN").split(":")[0]
        by_domain[dom] = by_domain.get(dom, 0) + (1 if st == "IN_SCOPE" else 0)
        
    print(f"Total Validated: {total_valid} / {len(new_records)}")
    print(f"Scope Distribution: IN_SCOPE={in_scope_count}, BORDERLINE={borderline_count}, OUT_OF_SCOPE={out_of_scope_count}")
    print(f"In-Scope by Domain: {by_domain}")


if __name__ == "__main__":
    main()
