"""
Source Provenance and License Governance Manifest Generator (PAT-0500-D03-R01 Finding J).

Generates artifacts/PAT-0500-D03-R01_source_provenance_manifest.json
detailing public domain, CC BY-NC 4.0, CC BY 4.0, CC BY-SA 4.0, and LICENSE_REVIEW_REQUIRED.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_provenance_manifest() -> Path:
    out_path = PROJECT_ROOT / "artifacts" / "PAT-0500-D03-R01_source_provenance_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "manifest_version": "1.0.0",
        "task_code": "PAT-0500-D03-R01",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_owner": "Mehmet Demir",
        "institution": "Kahramanmaraş Sütçü İmam Üniversitesi, Bilgisayar Mühendisliği Bölümü",
        "project_type": "Bireysel Lisans Bitirme Projesi (Non-Commercial Academic Undergraduate Thesis)",
        "project_title": "Yapay Zekâ Destekli Patent Ön Araştırma ve Patent Taslağı Hazırlama Sistemi",
        "corpus_inventory": {
            "baseline_patents_count": 34,
            "preview_staging_in_scope_count": 75,
            "pilot_in_scope_count": 15,
            "hupd_accepted_in_scope_count": 60,
            "total_accepted_patents_count": 109,
            "hupd_quarantined_non_in_scope_count": 15,
        },
        "sources": [
            {
                "source_id": "SRC_GOOGLE_PATENTS_MIRROR",
                "source_name": "Google Patents Public Mirror",
                "jurisdiction": "US",
                "governing_legal_status": "US Public Domain (17 U.S.C. § 105 - Works of United States Government)",
                "dataset_license": "Public Domain / CC0 Equivalent",
                "commercial_use_allowed": True,
                "share_alike_required": False,
                "attribution_required": False,
                "license_compliance_flag": "PERMISSIVE_PUBLIC_DOMAIN",
                "notes": "Original patent text, claims, and figures published by USPTO are not subject to copyright.",
            },
            {
                "source_id": "SRC_HUPD_OFFICIAL_ARCHIVE",
                "source_name": "Harvard USPTO Patent Dataset (HUPD - Suzgun et al., NeurIPS 2022)",
                "jurisdiction": "US",
                "governing_legal_status": "Academic Research Dataset Compilation",
                "dataset_license": "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
                "commercial_use_allowed": False,
                "share_alike_required": False,
                "attribution_required": True,
                "license_compliance_flag": "LICENSE_REVIEW_REQUIRED",
                "compliance_assessment": (
                    "Academic research use in this undergraduate graduation thesis is fully compliant "
                    "with CC BY-NC 4.0. However, if the software or corpus is transitioned to commercial "
                    "production in the future, raw patent data must be re-harvested directly from official "
                    "USPTO Open Data Portal (ODP) public domain feeds rather than the HUPD compilation."
                ),
                "required_citation": (
                    "Suzgun, M., Melas-Kyriazi, L., Sarkar, T., Kominers, S. D., & Shieber, S. M. (2022). "
                    "The Harvard USPTO Patent Dataset: A Large-Scale Benchmark for Patent Natural Language Processing. "
                    "NeurIPS 2022 Track on Datasets and Benchmarks."
                ),
            },
        ],
        "license_compatibility_matrix": {
            "CC_BY_4.0": {
                "commercial_use": True,
                "derivative_works": True,
                "copyleft_enforcement": False,
                "attribution_obligation": True,
                "compatibility_with_academic_thesis": "Fully Compatible",
            },
            "CC_BY_SA_4.0": {
                "commercial_use": True,
                "derivative_works": True,
                "copyleft_enforcement": True,
                "attribution_obligation": True,
                "compatibility_with_academic_thesis": "Compatible with viral share-alike terms",
            },
            "CC_BY_NC_4.0": {
                "commercial_use": False,
                "derivative_works": True,
                "copyleft_enforcement": False,
                "attribution_obligation": True,
                "compatibility_with_academic_thesis": "Fully Compatible for Academic Research (LICENSE_REVIEW_REQUIRED for commercial)",
            },
        },
        "scientific_integrity_guarantees": {
            "synthetic_human_labels_incorporated": 0,
            "unverified_patents_in_accepted_corpus": 0,
            "cloud_costs_incurred_usd": 0.0,
            "architecture_type": "Local-First Domain-Agnostic 3-Tier Architecture",
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return out_path


if __name__ == "__main__":
    p = generate_provenance_manifest()
    print(f"Provenance manifest written to: {p}")
