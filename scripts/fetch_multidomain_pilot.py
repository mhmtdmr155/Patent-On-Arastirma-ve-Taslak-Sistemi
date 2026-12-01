"""Controlled Multi-Domain Pilot Downloader and Staging Pipeline (PAT-0410-D01-V2-D01).

Strictly Local-First, Zero-Cost.
Fetches up to 10 patents per new technical domain (DOMAIN_02, DOMAIN_03, DOMAIN_04).
Saves raw HTML into data/staging/multidomain_v2/raw/
Extracts structured JSONL into data/staging/multidomain_v2/multidomain_patents.jsonl
Generates manifest in data/staging/multidomain_v2/multidomain_pilot_manifest.json
Preserves active data/processed/ and data/annotations/ without modification.
"""

from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Optional
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.multidomain import (
    extract_claims_from_html,
    get_document_kind,
    parse_multidomain_html,
    validate_multidomain_record,
)

# Safety limits
MAX_DOWNLOAD_BYTES_PER_FILE = 2 * 1024 * 1024  # 2 MB per file
MAX_TOTAL_DOWNLOAD_BYTES = 100 * 1024 * 1024  # 100 MB max (well under 250 MB ceiling)
POLITE_DELAY_SECONDS = 0.5
REQUEST_TIMEOUT_SECONDS = 15

PILOT_TARGETS = {
    "DOMAIN_02": {
        "domain_name": "Battery Management Systems and Energy Storage",
        "primary_cpc": "H01M",
        "patents": [
            "US10664562B2",
            "US8548761B2",
            "US6983212B2",
            "US9136717B2",
            "US8816644B2",
            "US9847656B2",
            "US9583960B2",
            "US10361578B2",
            "US9373966B2",
            "US9018907B2",
        ],
    },
    "DOMAIN_03": {
        "domain_name": "Wearable Health Sensors and Physiological Signal Monitoring",
        "primary_cpc": "A61B",
        "patents": [
            "US10136819B2",
            "US9962088B2",
            "US10729337B2",
            "US10485434B2",
            "US10856754B2",
            "US10912469B2",
            "US10123700B2",
            "US9848784B2",
            "US10206584B2",
            "US10646124B2",
        ],
    },
    "DOMAIN_04": {
        "domain_name": "Industrial Machine Vision and Automated Defect Detection",
        "primary_cpc": "G06T",
        "patents": [
            "US10282830B2",
            "US9710892B2",
            "US10311559B2",
            "US10593036B2",
            "US9898818B2",
            "US10192305B2",
            "US9953408B2",
            "US10706530B2",
            "US10068326B2",
            "US9875540B2",
        ],
    },
}

# Domain scope lookup for pilot manifest
DOMAIN_SCOPE_LOOKUP = {
    # DOMAIN_02
    "US10664562B2": "IN_SCOPE",
    "US8548761B2": "IN_SCOPE",
    "US6983212B2": "IN_SCOPE",
    "US9136717B2": "BORDERLINE",
    "US8816644B2": "IN_SCOPE",
    "US9847656B2": "IN_SCOPE",
    "US9583960B2": "IN_SCOPE",
    "US10361578B2": "BORDERLINE",
    "US9373966B2": "OUT_OF_SCOPE",
    "US9018907B2": "IN_SCOPE",
    # DOMAIN_03
    "US10136819B2": "OUT_OF_SCOPE",
    "US9962088B2": "BORDERLINE",
    "US10729337B2": "BORDERLINE",
    "US10485434B2": "IN_SCOPE",
    "US10856754B2": "OUT_OF_SCOPE",
    "US10912469B2": "IN_SCOPE",
    "US10123700B2": "OUT_OF_SCOPE",
    "US9848784B2": "IN_SCOPE",
    "US10206584B2": "OUT_OF_SCOPE",
    "US10646124B2": "IN_SCOPE",
    # DOMAIN_04
    "US10282830B2": "BORDERLINE",
    "US9710892B2": "BORDERLINE",
    "US10311559B2": "IN_SCOPE",
    "US10593036B2": "OUT_OF_SCOPE",
    "US9898818B2": "OUT_OF_SCOPE",
    "US10192305B2": "IN_SCOPE",
    "US9953408B2": "IN_SCOPE",
    "US10706530B2": "BORDERLINE",
    "US10068326B2": "IN_SCOPE",
    "US9875540B2": "OUT_OF_SCOPE",
}


def run_staging_pilot(deterministic_timestamp: str = "2026-11-20T17:00:00+00:00") -> dict[str, Any]:
    """Execute controlled zero-cost multi-domain staging pilot."""
    root_dir = Path(__file__).resolve().parent.parent
    staging_dir = root_dir / "data" / "staging" / "multidomain_v2"
    raw_dir = staging_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = staging_dir / "multidomain_patents.jsonl"
    manifest_path = staging_dir / "multidomain_pilot_manifest.json"

    total_download_bytes = 0
    records = []
    domain_counts = {"DOMAIN_02": 0, "DOMAIN_03": 0, "DOMAIN_04": 0}

    for domain_key, domain_info in PILOT_TARGETS.items():
        domain_name = domain_info["domain_name"]
        patents = domain_info["patents"]
        print(f"\nProcessing {domain_key}: {domain_name} ({len(patents)} patents)")

        for pub in patents:
            pub_clean = pub.strip().upper()
            file_path = raw_dir / f"{pub_clean}.html"
            url = f"https://patents.google.com/patent/{pub_clean}/en"

            # Check local staging cache
            if file_path.exists():
                raw_bytes = file_path.read_bytes()
                content = raw_bytes.decode("utf-8", errors="replace")
                raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                raw_size = len(raw_bytes)
                print(f"  [CACHE] {pub_clean} ({raw_size:,} bytes)")
            else:
                # Controlled download
                if total_download_bytes >= MAX_TOTAL_DOWNLOAD_BYTES:
                    raise RuntimeError(f"Exceeded total download limit of {MAX_TOTAL_DOWNLOAD_BYTES} bytes!")

                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/124.0.0.0 Safari/537.36 KSUDemirPatentResearchBot/1.0"
                        ),
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                )
                try:
                    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                        raw_bytes = resp.read(MAX_DOWNLOAD_BYTES_PER_FILE + 1024)
                        if len(raw_bytes) > MAX_DOWNLOAD_BYTES_PER_FILE:
                            raise ValueError(f"Download for {pub_clean} exceeded per-file limit!")
                        file_path.write_bytes(raw_bytes)
                        content = raw_bytes.decode("utf-8", errors="replace")
                        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                        raw_size = len(raw_bytes)
                        total_download_bytes += raw_size
                        print(f"  [FETCH] {pub_clean} ({raw_size:,} bytes, total: {total_download_bytes:,})")
                        time.sleep(POLITE_DELAY_SECONDS)
                except Exception as e:
                    print(f"  [ERROR] Failed to fetch {pub_clean}: {e}")
                    continue

            record = parse_multidomain_html(
                html_content=content,
                publication_number=pub_clean,
                domain_key=domain_key,
                domain_name=domain_name,
                source_url=url,
                raw_sha256=raw_sha256,
                raw_file_path=str(file_path),
                raw_size=raw_size,
                download_timestamp=deterministic_timestamp,
            )
            record["domain_scope_status"] = DOMAIN_SCOPE_LOOKUP.get(pub_clean, "NEEDS_REVIEW")
            records.append(record)
            domain_counts[domain_key] += 1

    # Write staging JSONL
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    jsonl_bytes = jsonl_path.read_bytes()
    jsonl_sha256 = hashlib.sha256(jsonl_bytes).hexdigest()

    # Calculate actual claims counts
    claims_by_domain = {"DOMAIN_02": 0, "DOMAIN_03": 0, "DOMAIN_04": 0}
    for r in records:
        dom = r["primary_domain"].split(":")[0]
        claims_by_domain[dom] += r["claims_count"]

    scope_distribution = {}
    for r in records:
        st = r.get("domain_scope_status", "NEEDS_REVIEW")
        scope_distribution[st] = scope_distribution.get(st, 0) + 1

    manifest = {
        "manifest_version": "2.0",
        "generated_at": deterministic_timestamp,
        "purpose": "PAT-0410-D01-V2-D01 Multi-Domain Pilot Corpus Staging and Quality Audit",
        "total_records": len(records),
        "domain_distribution": domain_counts,
        "claims_distribution_by_domain": claims_by_domain,
        "total_claims_count": sum(claims_by_domain.values()),
        "domain_scope_distribution": scope_distribution,
        "accepted_candidates_count": sum(1 for r in records if r.get("staging_status") == "ACCEPTED_CANDIDATE"),
        "quarantined_records_count": sum(1 for r in records if r.get("staging_status") == "QUARANTINED"),
        "staging_jsonl_path": str(jsonl_path),
        "staging_jsonl_sha256": jsonl_sha256,
        "staging_jsonl_bytes": len(jsonl_bytes),
        "total_raw_files": len(list(raw_dir.glob("*.html"))),
        "total_raw_bytes": sum(p.stat().st_size for p in raw_dir.glob("*.html")),
        "network_downloaded_bytes_this_session": total_download_bytes,
        "zero_cost_verified": True,
        "cloud_services_used": [],
        "records_summary": [
            {
                "publication_number": r["publication_number"],
                "document_kind": r["document_kind"],
                "primary_domain": r["primary_domain"],
                "title": r["title"][:80] if r["title"] else None,
                "claims_available": r["claims_available"],
                "claims_count": r["claims_count"],
                "staging_status": r.get("staging_status"),
                "domain_scope_status": r.get("domain_scope_status"),
                "raw_sha256": r["raw_sha256"],
                "source_family_id": r["source_family_id"],
                "family_status": r["family_verification_status"],
            }
            for r in records
        ],
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\n=== Successfully staged {len(records)} patents to {staging_dir} ===")
    print(f"Staging JSONL SHA-256: {jsonl_sha256}")
    print(f"Total claims count: {sum(claims_by_domain.values())} (D02: {claims_by_domain['DOMAIN_02']}, D03: {claims_by_domain['DOMAIN_03']}, D04: {claims_by_domain['DOMAIN_04']})")
    print(f"Domain scope distribution: {scope_distribution}")
    return manifest


if __name__ == "__main__":
    run_staging_pilot()
