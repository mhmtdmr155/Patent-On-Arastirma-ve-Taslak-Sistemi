"""Reparse all 30 pilot staging patents using the hardened multidomain parser.

Applies:
- FAM_GOOGLE_{source_family_id} evaluation grouping (BULGU D)
- Paragraph-aware structured claims extraction (BULGU A)
- Strict fail-closed validation (BULGU C)
- Real disk byte SHA-256 cross-checks
"""

import json
from pathlib import Path
import hashlib
from src.data.multidomain import parse_multidomain_html, validate_multidomain_record

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGING_DIR = PROJECT_ROOT / "data" / "staging" / "multidomain_v2"
RAW_DIR = STAGING_DIR / "raw"
PATENTS_JSONL = STAGING_DIR / "multidomain_patents.jsonl"

def reparse_staging():
    assert PATENTS_JSONL.exists(), "multidomain_patents.jsonl not found"
    
    # Read existing records to preserve manual domain scope status and keys
    existing_meta = {}
    with open(PATENTS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                existing_meta[d["publication_number"]] = {
                    "primary_domain": d.get("primary_domain"),
                    "domain_scope_status": d.get("domain_scope_status"),
                    "domain_scope_reason": d.get("domain_scope_reason"),
                    "source_url": d.get("source_url"),
                    "download_timestamp": d.get("download_timestamp"),
                }

    reparsed_records = []
    
    for pub, meta in existing_meta.items():
        raw_file = RAW_DIR / f"{pub}.html"
        assert raw_file.exists(), f"Raw HTML missing for {pub}: {raw_file}"
        
        raw_bytes = raw_file.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_html = raw_bytes.decode("utf-8", errors="replace")
        
        dom_key = meta["primary_domain"].split(":")[0].strip() if ":" in meta["primary_domain"] else "DOMAIN_02"
        dom_name = meta["primary_domain"].split(":", 1)[1].strip() if ":" in meta["primary_domain"] else meta["primary_domain"]
        
        rec = parse_multidomain_html(
            html_content=raw_html,
            publication_number=pub,
            domain_key=dom_key,
            domain_name=dom_name,
            source_url=meta["source_url"],
            raw_sha256=raw_sha,
            raw_file_path=str(raw_file),
            raw_size=len(raw_bytes),
            download_timestamp=meta["download_timestamp"],
        )
        
        # Restore verified domain scope status
        rec["domain_scope_status"] = meta["domain_scope_status"]
        if meta.get("domain_scope_reason"):
            rec["domain_scope_reason"] = meta["domain_scope_reason"]
            
        reparsed_records.append(rec)

    # Validate all records
    for r in reparsed_records:
        status, reasons = validate_multidomain_record(r)
        assert status == "ACCEPTED_CANDIDATE", f"Record {r['publication_number']} failed validation: {reasons}"
        assert r["evaluation_group_id"].startswith("FAM_GOOGLE_"), f"Record {r['publication_number']} missing FAM_GOOGLE_: {r['evaluation_group_id']}"

    # Write atomically
    tmp_path = PATENTS_JSONL.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for r in reparsed_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(PATENTS_JSONL)
    
    print(f"Successfully reparsed {len(reparsed_records)} staging records.")
    for r in reparsed_records[:5]:
        print(f"  {r['publication_number']}: eval_group={r['evaluation_group_id']}, claims={r['claims_count']}, status={r['staging_status']}")

if __name__ == "__main__":
    reparse_staging()
