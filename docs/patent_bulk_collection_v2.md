# Patent Bulk Collection and Automated Discovery Motor Architecture (V2)

**Task Code:** `PAT-0500-D01`  
**Author:** Mehmet Demir (KSÜ Bilgisayar Mühendisliği)  
**Verification Gate:** Independent Audit by ChatGPT  
**Date:** 2026-11-20  

---

## 1. Executive Summary & Strategy

The objective of `PAT-0500-D01` is to transition the patent retrieval system from a single-domain pilot into a multi-domain candidate pool across four distinct technological fields, while strictly preserving the integrity, baseline hashes, and ground truth isolation of the reference smart irrigation corpus (`BASELINE_V1`).

### The Four Target Domains:
- **DOMAIN_01 (Reference Baseline):** Smart Irrigation and Soil Moisture Monitoring (34 granted patents, 1,504 section-aware chunks).
- **DOMAIN_02 (New Domain):** Battery Management Systems and Energy Storage.
- **DOMAIN_03 (New Domain):** Wearable Health Sensors and Physiological Signal Monitoring.
- **DOMAIN_04 (New Domain):** Industrial Machine Vision and Automated Defect Detection.

---

## 2. Multi-Source Discovery Motor (`src/data/patent_discovery.py`)

To eliminate hardcoded pilot target lists, an automated discovery motor was developed adhering to local-first principles and zero-cost constraints.

### Discovery Source Hierarchy & Availability:
1. **HUPD (Harvard USPTO Patent Dataset) Cache:**
   - Source: Official `hupd_metadata_sample.feather` (6.66 MB, 26,808 patent applications, 19,460 granted patents).
   - Network / Storage Cost: $0.00 (< 7 MB download, strictly within the 250 MB quota).
   - Output: 100 `IN_SCOPE_CANDIDATE` patent metadata records discovered (50 DOMAIN_02, 35 DOMAIN_03, 15 DOMAIN_04).
2. **Google Patents Public HTML Mirror:**
   - Raw HTML pages downloaded for pilot candidate pool (30 documents, 15 IN_SCOPE, 7 BORDERLINE, 8 OUT_OF_SCOPE).
   - Rate-limiting status: Google Patents public endpoints currently enforce HTTP 503 rate-limiting on automated scrapers. Per protocol, no forceful scraping or bypass was attempted.
3. **USPTO Open Data Portal (ODP) / PatentsView:**
   - Legacy endpoint `api.patentsview.org` redirects to `data.uspto.gov` Single Page Application protected by AWS WAF Challenge. In adherence to strict security rules, WAF challenges are not bypassed.

---

## 3. Quota Compliance & Network Resource Accounting

| Resource Metric | Enforced Limit | Actual Usage | Status |
| :--- | :--- | :--- | :--- |
| **Network Download Volume** | < 250 MB | 6.66 MB (Feather) + 0 MB new HTML | **COMPLIANT** |
| **Disk Storage Footprint** | < 1,000 MB | ~18.5 MB total staging | **COMPLIANT** |
| **Billable Cloud Usage** | $0.00 | $0.00 (No BigQuery/GCS/AWS) | **COMPLIANT** |
| **Polite Request Delay** | 0.5 - 1.0 s | 0.5 s enforced in discovery engine | **COMPLIANT** |

---

## 4. Provenance and File Lineage

All multi-domain staging data is maintained under `data/staging/multidomain_v2/` with deterministic JSONL serialization and SHA-256 byte cross-checks against physical disk assets. The baseline corpus (`data/processed/patents.jsonl` and `data/processed/chunks.jsonl`) remains 100% immutable and quarantined from staging changes.
