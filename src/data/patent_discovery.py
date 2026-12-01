"""Automated Patent Discovery Engine for Scaling Multi-Domain Search Pools.

Queries real open patent datasets (HUPD metadata feather, Google Patents XHR, USPTO)
applying CPC classification, domain scope screening, strict byte quota enforcement,
and honest document kind / family identity preservation (PAT-0500-D02).
"""

from dataclasses import asdict, dataclass
import hashlib
import html
import json
from pathlib import Path
import re
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BASELINE_PATENTS_PATH = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
STAGING_DIR = PROJECT_ROOT / "data" / "staging" / "multidomain_v2"
HUPD_CACHE_PATH = PROJECT_ROOT / "data" / "staging" / "hupd_cache" / "hupd_metadata_sample.feather"
CATALOG_PATH = STAGING_DIR / "discovered_candidates_catalog.json"

# Domain definitions and classification criteria
DOMAIN_SPECS = {
    "DOMAIN_02": {
        "domain_name": "Battery Management Systems and Energy Storage",
        "primary_cpcs": ["H01M", "H02J7", "B60L58", "G01R31"],
        "in_scope_keywords": [
            "battery management", "state of charge", "state of health",
            "cell balancing", "battery pack", "battery charging",
            "lithium", "electrochemical accumulator", "battery monitoring",
            "thermal runaway", "battery protection",
        ],
        "out_of_scope_keywords": [
            "wireless power", "solar panel", "wind turbine", "hot swap backplane",
        ],
    },
    "DOMAIN_03": {
        "domain_name": "Wearable Health Sensors and Physiological Signal Monitoring",
        "primary_cpcs": ["A61B5", "G16H40", "A61B5/024", "A61B5/145"],
        "in_scope_keywords": [
            "wearable", "physiological", "photoplethysmography", "pulse",
            "heart rate", "blood pressure", "vital sign", "wristband",
            "sensor patch", "electrocardiogram", "ecg", "cuffless",
            "biometric monitoring",
        ],
        "out_of_scope_keywords": [
            "intrauterine", "ophthalmic apparatus", "catheter", "surgical balloon",
            "endovascular", "laser source", "slit lamp",
        ],
    },
    "DOMAIN_04": {
        "domain_name": "Industrial Machine Vision and Automated Defect Detection",
        "primary_cpcs": ["G06T7", "G01N21", "B07C5", "G01B11"],
        "in_scope_keywords": [
            "defect detection", "surface defect", "optical inspection",
            "automated optical inspection", "aoi", "machine vision",
            "flaw detection", "wafer inspection", "crack detection",
            "manufacturing inspection", "visual inspection", "component monitoring",
            "surface inspection", "inspection apparatus", "inspection system",
            "pattern inspection", "defect", "flaw", "quality inspection",
            "weld inspection", "object inspection", "optical checking",
        ],
        "out_of_scope_keywords": [
            "sperm", "retinal disease", "anatomical atlas", "fertility",
            "mri scan", "ct scan", "patient-specific",
        ],
    },
}


def load_baseline_publication_numbers() -> set[str]:
    """Load publication numbers in baseline V1 corpus to avoid duplicates."""
    if not BASELINE_PATENTS_PATH.exists():
        return set()
    pubs = set()
    with open(BASELINE_PATENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    data = json.loads(line)
                    pubs.add(data.get("publication_number", "").upper().strip())
                except Exception:
                    pass
    return pubs


def classify_domain_scope(
    title: str,
    abstract: str,
    cpc_codes: list[str],
    domain_key: str,
) -> tuple[str, str]:
    """Classify candidate into IN_SCOPE_CANDIDATE, BORDERLINE, or OUT_OF_SCOPE."""
    spec = DOMAIN_SPECS.get(domain_key)
    if not spec:
        return "NEEDS_REVIEW", "Unknown domain key"

    text = f"{title} {abstract}".lower()

    # Check out-of-scope triggers first
    for oos in spec["out_of_scope_keywords"]:
        if oos in text:
            return "OUT_OF_SCOPE", f"Contains out-of-scope keyword '{oos}'"

    # Check CPC match
    cpc_matched = any(
        any(cpc.startswith(prefix) for prefix in spec["primary_cpcs"])
        for cpc in cpc_codes
    )

    # Check in-scope keyword matches
    matched_keywords = [kw for kw in spec["in_scope_keywords"] if kw in text]

    if cpc_matched and len(matched_keywords) >= 2:
        return "IN_SCOPE_CANDIDATE", f"CPC matched {cpc_codes[:2]} and keywords: {matched_keywords[:3]}"
    elif cpc_matched and len(matched_keywords) == 1:
        return "IN_SCOPE_CANDIDATE", f"CPC matched {cpc_codes[:2]} and keyword: {matched_keywords[0]}"
    elif len(matched_keywords) >= 2:
        return "BORDERLINE", f"Strong keywords ({matched_keywords[:2]}) but non-primary CPC"
    elif cpc_matched:
        return "BORDERLINE", f"CPC matched {cpc_codes[:2]} but low title/abstract keyword density"
    else:
        return "OUT_OF_SCOPE", "Neither primary CPC nor sufficient in-scope technical keywords found"


class PatentDiscoveryEngine:
    """Multi-source automated patent discovery engine with strict byte quotas."""

    def __init__(self, polite_delay: float = 0.5, max_new_downloads_bytes: int = 100 * 1024 * 1024):
        self.polite_delay = polite_delay
        self.max_downloads_bytes = max_new_downloads_bytes
        self.downloaded_bytes = 0
        self.baseline_pubs = load_baseline_publication_numbers()

    def discover_from_hupd(
        self,
        domain_key: str,
        target_count: int = 50,
    ) -> list[dict[str, Any]]:
        """Discover candidate patents from HUPD metadata feather cache.
        
        Fixes BULGU I & BULGU J:
        - Does NOT blindly append 'B2' (marks kind as DOCUMENT_KIND_UNVERIFIED if unconfirmed).
        - Does NOT equate application_number with source_family_id.
        """
        if not HUPD_CACHE_PATH.exists():
            print(f"[WARN] HUPD metadata cache not found at {HUPD_CACHE_PATH}")
            return []

        df = pd.read_feather(HUPD_CACHE_PATH)
        spec = DOMAIN_SPECS[domain_key]
        results = []

        # Filter granted patents
        granted = df[df["patent_number"].notna() & (df["patent_number"] != "")].copy()

        # Build CPC query
        cpc_cond = False
        for prefix in spec["primary_cpcs"]:
            cpc_cond = cpc_cond | granted["main_cpc_label"].str.startswith(prefix, na=False)

        matched = granted[cpc_cond].copy()

        for _, row in matched.iterrows():
            pat_num = str(row["patent_number"]).strip()
            # Do not invent kind code B2 without verification (BULGU I)
            pub_num = f"US{pat_num}"
            if pub_num in self.baseline_pubs or f"{pub_num}B2" in self.baseline_pubs:
                continue

            title = str(row.get("invention_title", "")).title().strip()
            cpc_label = str(row.get("main_cpc_label", ""))
            cpc_list = [cpc_label] if cpc_label else []
            all_cpcs = str(row.get("cpc_labels", "")).split(",")
            cpc_list.extend([c.strip() for c in all_cpcs if c.strip() and c.strip() != cpc_label])

            app_num = str(row.get("application_number", ""))
            filing_date = str(row.get("filing_date", ""))[:10]
            issue_date = str(row.get("patent_issue_date", ""))[:10]

            scope_st, scope_reason = classify_domain_scope(
                title=title,
                abstract="",
                cpc_codes=cpc_list,
                domain_key=domain_key,
            )

            # BULGU J: Application number is NOT family ID!
            results.append({
                "publication_number": pub_num,
                "application_number": app_num,
                "patent_number": pat_num,
                "document_kind": "DOCUMENT_KIND_UNVERIFIED",
                "title": title,
                "abstract": None,  # To be hydrated from full text
                "cpc_codes": cpc_list[:10],
                "ipc_codes": [str(row.get("main_ipcr_label", ""))[:4]] if row.get("main_ipcr_label") else [],
                "filing_date": filing_date if filing_date != "NaT" else None,
                "publication_date": issue_date if issue_date != "NaT" else None,
                "primary_domain": f"{domain_key}: {spec['domain_name']}",
                "discovery_source": "HUPD_METADATA_FEATHER",
                "domain_scope_status": scope_st,
                "domain_scope_reason": scope_reason,
                "source_family_id": None,  # Family ID unverified in metadata sample
                "family_verification_status": "UNVERIFIED",
                "evaluation_group_id": f"SINGLETON_{pub_num}",
            })

            if len([r for r in results if r["domain_scope_status"] == "IN_SCOPE_CANDIDATE"]) >= target_count:
                break

        return results

    def discover_from_google_patents_xhr(
        self,
        domain_key: str,
        search_query: str,
        num_results: int = 30,
    ) -> tuple[bool, list[dict[str, Any]], str]:
        """Discover candidate patents using Google Patents public XHR search with byte tracking (BULGU H)."""
        # Check download quota
        if self.downloaded_bytes >= self.max_downloads_bytes:
            return False, [], f"Download byte quota exceeded ({self.downloaded_bytes} >= {self.max_downloads_bytes})"

        spec = DOMAIN_SPECS[domain_key]
        params = {
            "q": search_query,
            "country": "US",
            "status": "GRANT",
            "type": "PATENT",
            "num": str(num_results),
        }
        query_str = "&".join(f"{k}={urllib.parse.quote(str(v))}" for k, v in params.items())
        url = f"https://patents.google.com/xhr/query?url={urllib.parse.quote(query_str)}"

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 KSUDemirBot/1.0"
                )
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_bytes = resp.read()
                # BULGU H: Real byte tracking
                self.downloaded_bytes += len(raw_bytes)
                if self.downloaded_bytes > self.max_downloads_bytes:
                    return False, [], "Quota exceeded during transfer"
                data = json.loads(raw_bytes.decode("utf-8"))

            results = []
            clusters = data.get("results", {}).get("cluster", [])
            for c in clusters:
                for res in c.get("result", []):
                    pat = res.get("patent", {})
                    pub_num = pat.get("publication_number")
                    if not pub_num or not pub_num.startswith("US") or pub_num.endswith("A1"):
                        continue
                    if pub_num in self.baseline_pubs:
                        continue
                    title = pat.get("title", "")
                    clean_title = " ".join(html.unescape(re.sub(r'<[^>]+>', ' ', title)).split())
                    snippet = pat.get("snippet", "")
                    clean_snippet = " ".join(html.unescape(re.sub(r'<[^>]+>', ' ', snippet)).split())

                    scope_st, scope_reason = classify_domain_scope(
                        title=clean_title,
                        abstract=clean_snippet,
                        cpc_codes=spec["primary_cpcs"],
                        domain_key=domain_key,
                    )

                    results.append({
                        "publication_number": pub_num,
                        "document_kind": "GRANT",
                        "title": clean_title,
                        "abstract_snippet": clean_snippet,
                        "primary_domain": f"{domain_key}: {spec['domain_name']}",
                        "discovery_source": "GOOGLE_PATENTS_XHR_SEARCH",
                        "domain_scope_status": scope_st,
                        "domain_scope_reason": scope_reason,
                        "source_url": f"https://patents.google.com/patent/{pub_num}/en",
                    })

            time.sleep(self.polite_delay)
            return True, results, "OK"
        except urllib.error.HTTPError as e:
            return False, [], f"HTTP Error {e.code}: {e.reason}"
        except Exception as e:
            return False, [], f"Network/Parse Error: {str(e)}"

    def export_discovered_catalog(self, output_path: Optional[Path | str] = None) -> dict[str, Any]:
        """Export full detailed catalog of discovered candidates across domains (BULGU K)."""
        target_path = Path(output_path or CATALOG_PATH)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        catalog: dict[str, list[dict[str, Any]]] = {}
        total_in_scope = 0

        # Discover for DOMAIN_02 (50), DOMAIN_03 (35), DOMAIN_04 (15)
        for dom, count in [("DOMAIN_02", 50), ("DOMAIN_03", 35), ("DOMAIN_04", 15)]:
            candidates = self.discover_from_hupd(dom, target_count=count)
            in_scope_list = [c for c in candidates if c["domain_scope_status"] == "IN_SCOPE_CANDIDATE"]
            catalog[dom] = in_scope_list
            total_in_scope += len(in_scope_list)

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump({
                "catalog_version": "1.0.0",
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
                "total_in_scope_candidates": total_in_scope,
                "counts_by_domain": {dom: len(items) for dom, items in catalog.items()},
                "domains": catalog,
            }, f, indent=2, ensure_ascii=False)

        print(f"Exported discovered catalog to {target_path} ({total_in_scope} in-scope candidates).")
        return {"total": total_in_scope, "path": str(target_path)}


if __name__ == "__main__":
    engine = PatentDiscoveryEngine()
    engine.export_discovered_catalog()
