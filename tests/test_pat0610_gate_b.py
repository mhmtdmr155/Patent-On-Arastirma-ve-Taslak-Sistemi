"""
Gate B Regression Tests for PAT-0610-D01:
- Verifies >= 500 unique new full-text patents in data/staging/general_v3/
- Verifies strict network (<250 MB) and disk (<1 GB) budgets
- Verifies zero overlap against Baseline V1 (34) and Multidomain V2 (105)
- Verifies claims/description quality gates, raw SHA-256 integrity, and license/family honesty
- Verifies BM25 GENERAL_V3 retrieval (609 patents, 37,506 chunks) across S1-S7 & TR1-TR3
- Verifies SQLite catalog full integration (26,857 docs, 609 FT, 575 claims+desc verified)
"""

import hashlib
import json
import sqlite3
from pathlib import Path

from src.data.catalog_sources.hupd_adapter import (
    TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
    TEXT_STATUS_DESCRIPTION_AVAILABLE,
    TEXT_STATUS_METADATA_ONLY,
)
from src.data.general_v3_harvester import (
    V1_PATENTS_PATH,
    V2_STAGING_PATENTS_PATH,
    V3_CHUNKS_PATH,
    V3_COMBINED_CHUNKS_PATH,
    V3_COMBINED_PATENTS_PATH,
    V3_MANIFEST_PATH,
    V3_PATENTS_PATH,
    V3_SANITISED_IDS_PATH,
)
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.catalog_search import DEFAULT_DB_PATH, normalize_turkish_technical_query

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def test_gate_b_v3_manifest_and_budgets():
    assert V3_MANIFEST_PATH.exists()
    manifest = json.loads(V3_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["task_code"] == "PAT-0610-D01"
    assert manifest["new_unique_patents_accepted"] >= 500
    assert manifest["domain_counts_primary"]["DOMAIN_05"] >= 200
    assert manifest["domain_counts_primary"]["DOMAIN_06"] >= 150
    assert manifest["domain_counts_primary"]["DOMAIN_07"] >= 150
    assert manifest["license_status"] == "LICENSE_REVIEW_REQUIRED"

    budget = manifest["budget_report"]
    assert budget["within_network_budget"] is True
    assert budget["network_downloaded_mb"] < 250.0
    assert budget["within_disk_budget"] is True
    assert budget["v3_total_disk_mb"] < 1024.0

    fam = manifest["family_uncertainty_report"]
    assert fam["verified_families_in_v3"] == 0
    assert fam["needs_family_review_in_v3"] == manifest["new_unique_patents_accepted"]


def test_gate_b_v3_zero_duplication_and_quality_integrity():
    assert V3_PATENTS_PATH.exists()
    assert V3_CHUNKS_PATH.exists()
    assert V3_SANITISED_IDS_PATH.exists()

    v1_pubs = {r["publication_number"] for r in _load_jsonl(V1_PATENTS_PATH)}
    v2_pubs = {r["publication_number"] for r in _load_jsonl(V2_STAGING_PATENTS_PATH)}
    v1_apps = {str(r.get("application_number") or "") for r in _load_jsonl(V1_PATENTS_PATH) if r.get("application_number")}
    v2_apps = {str(r.get("application_number") or "") for r in _load_jsonl(V2_STAGING_PATENTS_PATH) if r.get("application_number")}

    v3_records = _load_jsonl(V3_PATENTS_PATH)
    assert len(v3_records) >= 500

    v3_pubs = [r["publication_number"] for r in v3_records]
    v3_apps = [str(r["application_number"]) for r in v3_records]
    assert len(set(v3_pubs)) == len(v3_records)
    assert len(set(v3_apps)) == len(v3_records)
    assert not (set(v3_pubs) & v1_pubs)
    assert not (set(v3_pubs) & v2_pubs)
    assert not (set(v3_apps) & v1_apps)
    assert not (set(v3_apps) & v2_apps)

    for rec in v3_records:
        assert rec["text_availability_status"] == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED
        assert rec["claims_available"] is True
        assert rec["claims_count"] >= 3
        assert len(rec["claims"]) >= 3
        assert rec["description_length_chars"] >= 1000
        assert rec["license_status"] == "LICENSE_REVIEW_REQUIRED"
        assert rec["family_verification_status"] == "NEEDS_FAMILY_REVIEW"

        raw_path = PROJECT_ROOT / rec["raw_file_path"]
        assert raw_path.exists(), f"Missing V3 raw json: {raw_path}"
        actual_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        assert actual_sha == rec["raw_sha256"]


def test_gate_b_general_v3_bm25_and_scenarios():
    assert V3_COMBINED_PATENTS_PATH.exists()
    assert V3_COMBINED_CHUNKS_PATH.exists()

    engine = BM25SearchEngine.from_corpus_version("GENERAL_V3")
    assert engine.corpus_version == "GENERAL_V3"
    assert len(engine.patent_metadata_map) >= 609
    assert len(engine.chunks) >= 37506

    queries = [
        ("S1", "AI-assisted source code vulnerability detection", False),
        ("S2", "Robotic manipulation using force feedback", False),
        ("S3", "Laboratory spectroscopic materials analysis", False),
        ("S4", "Submarine hydrogen fuel cell controller", False),
        ("S5", "Textile chemical finishing process", False),
        ("S6", "Wearable photoplethysmography sensor", False),
        ("S7", "Smart irrigation soil moisture control", False),
        ("TR1", "yapay zekâ destekli kaynak kodu güvenlik açığı tespiti", True),
        ("TR2", "kuvvet geri bildirimi kullanan robotik kol", True),
        ("TR3", "akıllı sulama ve toprak nemi sensör kontrolü", True),
    ]
    for q_id, query, is_tr in queries:
        results, cov = engine.search_with_coverage(
            query=query,
            top_k_patents=5,
            enable_turkish_normalization=is_tr,
        )
        assert len(results) > 0, f"{q_id} returned 0 full-text results in GENERAL_V3"
        assert cov.ml_reranker_status == "ML_NOT_TRAINED"
        assert cov.total_local_fulltext_corpus_size == len(engine.patent_metadata_map)
        if is_tr:
            norm = normalize_turkish_technical_query(query)
            assert norm["original_query"] == query
            assert norm["is_expanded"] is True
            assert len(norm["matched_mappings"]) >= 1


def test_gate_b_sqlite_catalog_full_integrity():
    assert DEFAULT_DB_PATH.exists()
    conn = sqlite3.connect(f"file:{DEFAULT_DB_PATH}?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        total_docs = conn.execute("SELECT COUNT(*) FROM patent_documents").fetchone()[0]
        total_ft = conn.execute("SELECT COUNT(*) FROM patent_documents WHERE has_full_text = 1").fetchone()[0]
        meta_only = conn.execute(
            "SELECT COUNT(*) FROM patent_documents WHERE text_availability_status = ?",
            (TEXT_STATUS_METADATA_ONLY,),
        ).fetchone()[0]
        desc_only = conn.execute(
            "SELECT COUNT(*) FROM patent_documents WHERE text_availability_status = ?",
            (TEXT_STATUS_DESCRIPTION_AVAILABLE,),
        ).fetchone()[0]
        claims_verified = conn.execute(
            "SELECT COUNT(*) FROM patent_documents WHERE text_availability_status = ?",
            (TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,),
        ).fetchone()[0]

        assert total_docs == 26857
        assert total_ft == 609
        assert meta_only == 26248
        assert desc_only == 34
        assert claims_verified == 575
        assert meta_only + desc_only + claims_verified == total_docs
    finally:
        conn.close()
