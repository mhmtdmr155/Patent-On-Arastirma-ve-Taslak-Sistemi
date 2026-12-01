"""
Patent Metadata Catalog and Domain-Agnostic Search Test Suite (PAT-0600-D01).

Tests T01 to T27:
- Database schema, table integrity, and record counts (>25,000).
- Uniqueness and validity of publication/application numbers and titles.
- CPC classifications and multi-label domain tagging.
- FTS5 full-text search, BM25 scoring, and query sanitization.
- Metadata-only vs local full-text identification (has_full_text).
- Scientific honesty contract: ML_NOT_TRAINED status and CoverageReport disclaimers.
- Scenarios S1-S7 execution and provider contract behaviors.
"""

from pathlib import Path
import sqlite3
import pytest

from src.data.domain_classifier import classify_document, DOMAIN_DEFINITIONS
from src.retrieval.catalog_search import (
    PatentCatalogSearcher,
    DEFAULT_DB_PATH,
    LEGAL_DISCLAIMER,
)
from src.data.providers.base import (
    HUPDLocalProvider,
    PatentsViewProvider,
    GooglePatentsPublicProvider,
    ProviderAccessStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = DEFAULT_DB_PATH


@pytest.fixture(scope="module")
def catalog_conn():
    """Provides connection to the built catalog database."""
    if not DB_PATH.exists():
        pytest.skip("Catalog database does not exist. Run scripts/build_patent_catalog.py first.")
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def searcher():
    if not DB_PATH.exists():
        pytest.skip("Catalog database does not exist. Run scripts/build_patent_catalog.py first.")
    return PatentCatalogSearcher(db_path=DB_PATH)


# --- T01 - T10: Catalog Database & Schema Integrity ---

def test_t01_database_exists_and_meets_25k_target(catalog_conn):
    count = catalog_conn.execute("SELECT count(*) FROM patent_documents;").fetchone()[0]
    assert count >= 25000, f"Expected at least 25,000 records, found {count}"


def test_t02_unique_publication_numbers_match_total(catalog_conn):
    total = catalog_conn.execute("SELECT count(*) FROM patent_documents;").fetchone()[0]
    unique_pubs = catalog_conn.execute("SELECT count(DISTINCT publication_number) FROM patent_documents;").fetchone()[0]
    assert total == unique_pubs, f"Duplicate publication numbers found: total {total} vs unique {unique_pubs}"


def test_t03_application_numbers_non_empty(catalog_conn):
    empty_apps = catalog_conn.execute(
        "SELECT count(*) FROM patent_documents WHERE application_number IS NULL OR trim(application_number) = '';"
    ).fetchone()[0]
    assert empty_apps == 0, f"Found {empty_apps} empty application numbers"


def test_t04_titles_non_empty(catalog_conn):
    empty_titles = catalog_conn.execute(
        "SELECT count(*) FROM patent_documents WHERE title IS NULL OR trim(title) = '';"
    ).fetchone()[0]
    assert empty_titles == 0, f"Found {empty_titles} empty titles"


def test_t05_classifications_present(catalog_conn):
    class_count = catalog_conn.execute("SELECT count(*) FROM patent_classifications;").fetchone()[0]
    assert class_count > 25000, f"Classification count too low: {class_count}"


def test_t06_domain_tags_assigned(catalog_conn):
    tag_count = catalog_conn.execute("SELECT count(*) FROM patent_domain_tags;").fetchone()[0]
    assert tag_count >= 25000, f"Domain tags count too low: {tag_count}"


def test_t07_fts_index_entry_count(catalog_conn):
    fts_count = catalog_conn.execute("SELECT count(*) FROM patent_fts;").fetchone()[0]
    doc_count = catalog_conn.execute("SELECT count(*) FROM patent_documents;").fetchone()[0]
    assert fts_count == doc_count, f"FTS index count {fts_count} does not match document count {doc_count}"


def test_t08_has_full_text_distinction(catalog_conn):
    ft_count = catalog_conn.execute("SELECT count(*) FROM patent_documents WHERE has_full_text = 1;").fetchone()[0]
    meta_count = catalog_conn.execute("SELECT count(*) FROM patent_documents WHERE has_full_text = 0;").fetchone()[0]
    total = ft_count + meta_count
    assert total >= 25000
    assert meta_count > 20000, "Expected majority of HUPD records to be metadata-only"


def test_t09_ingestion_run_recorded(catalog_conn):
    runs = catalog_conn.execute("SELECT * FROM patent_ingestion_runs;").fetchall()
    assert len(runs) >= 1
    assert runs[-1]["run_status"] == "COMPLETED_SUCCESS"


def test_t10_all_seven_domains_present(catalog_conn):
    domains = [row[0] for row in catalog_conn.execute("SELECT DISTINCT domain_id FROM patent_domain_tags;").fetchall()]
    for i in range(1, 8):
        dom_id = f"DOMAIN_{i:02d}"
        assert dom_id in domains, f"Missing domain in catalog: {dom_id}"


# --- T11 - T12: Domain Classifier Tests ---

def test_t11_domain_classifier_positive_rules():
    # Irrigation
    res1 = classify_document(title="Automated smart drip irrigation system", cpc_codes=["A01G25/16"])
    dom_ids1 = [r["domain_id"] for r in res1]
    assert "DOMAIN_01" in dom_ids1

    # Battery
    res2 = classify_document(title="Lithium-ion battery state of charge estimator", cpc_codes=["H01M10/44"])
    dom_ids2 = [r["domain_id"] for r in res2]
    assert "DOMAIN_02" in dom_ids2

    # Wearable
    res3 = classify_document(title="Wearable optical photoplethysmography sensor", cpc_codes=["A61B5/024"])
    dom_ids3 = [r["domain_id"] for r in res3]
    assert "DOMAIN_03" in dom_ids3

    # Computer Vision
    res4 = classify_document(title="Defect detection in manufacturing using convolutional neural network", cpc_codes=["G06T7/00"])
    dom_ids4 = [r["domain_id"] for r in res4]
    assert "DOMAIN_04" in dom_ids4


def test_t12_domain_classifier_fallback_to_other():
    res = classify_document(title="Novel acoustic guitar pickup and tuning peg mechanism", cpc_codes=["G10D3/14"])
    dom_ids = [r["domain_id"] for r in res]
    assert "OTHER_TECHNICAL_DOMAIN" in dom_ids


# --- T13 - T22: Search Engine, BM25 & Coverage Contract Tests ---

def test_t13_search_single_keyword(searcher):
    results, cov = searcher.search(query="battery", limit=5)
    assert len(results) > 0
    assert cov.total_hits_found > 0
    assert len(cov.scanned_sources) >= 1
    assert cov.total_catalog_size >= 25000


def test_t14_search_multi_word_query(searcher):
    results, cov = searcher.search(query="solar energy inverter converter", limit=5)
    assert len(results) > 0
    assert cov.total_hits_found > 0


def test_t15_search_domain_filter(searcher):
    results, cov = searcher.search(query="sensor", domain_id="DOMAIN_03", limit=10)
    assert len(results) > 0, "Expected non-empty results for sensor in DOMAIN_03"
    assert cov.target_domain == "DOMAIN_03"
    for r in results:
        assert "DOMAIN_03" in r.matched_domains


def test_t16_search_date_filter(searcher):
    results, cov = searcher.search(query="power", start_date="2015-01-01", end_date="2016-12-31", limit=5)
    assert len(results) > 0, "Expected non-empty results for power in 2015-2016"
    for r in results:
        if r.filing_date:
            assert r.filing_date >= "2015-01-01"


def test_t17_search_has_full_text_only(searcher):
    results, cov = searcher.search(query="irrigation OR battery OR sensor", has_full_text_only=True, limit=5)
    assert len(results) > 0, "Expected verified local full-text matches in catalog"
    for r in results:
        assert r.has_full_text is True


def test_t18_bm25_score_is_positive(searcher):
    results, _ = searcher.search(query="optical sensor", limit=5)
    assert len(results) > 0
    for r in results:
        assert r.bm25_score >= 0.0


def test_t19_ml_rerank_status_strictly_honest(searcher):
    results, cov = searcher.search(query="neural network", limit=5)
    assert cov.ml_reranker_status == "ML_NOT_TRAINED"
    assert cov.ml_reranker_applied is False
    for r in results:
        assert r.ml_rerank_status == "ML_NOT_TRAINED"


def test_t20_coverage_report_contract_fields(searcher):
    _, cov = searcher.search(query="drip irrigation", domain_id="DOMAIN_01", limit=5)
    cov_dict = cov.to_dict()
    assert "query" in cov_dict
    assert "target_domain" in cov_dict
    assert "total_hits_found" in cov_dict
    assert "domain_representation_level" in cov_dict
    assert "scanned_sources" in cov_dict
    assert "official_examination_disclaimer" in cov_dict


def test_t21_official_disclaimer_content(searcher):
    _, cov = searcher.search(query="test", limit=1)
    assert cov.official_examination_disclaimer == LEGAL_DISCLAIMER
    assert "resmi bir patent ofisi" in cov.official_examination_disclaimer


def test_t22_fts_sanitizer_prevents_syntax_errors(searcher):
    dangerous_queries = [
        'battery AND OR NOT ""',
        'health:sensor* -near/2 (optics)',
        '***///???!!!@@@',
        'SELECT * FROM patent_documents; -- DROP TABLE',
        'sensor-integrated (wearable)',
    ]
    for dq in dangerous_queries:
        results, cov = searcher.search(query=dq, limit=3)
        assert isinstance(results, list)
        assert isinstance(cov.total_hits_found, int)


# --- T23 - T25: Scenarios S1, S6, S7 Tests ---

def test_t23_scenario_s1_software_vulnerability(searcher):
    results, cov = searcher.search(query="AI assisted source code vulnerability detection security", limit=5)
    assert cov.total_hits_found > 0
    assert len(results) > 0


def test_t24_scenario_s6_wearable_health(searcher):
    results, cov = searcher.search(
        query="wearable photoplethysmography optical pulse heart rate",
        domain_id="DOMAIN_03",
        limit=5,
    )
    assert cov.total_hits_found > 0
    assert len(results) > 0
    for r in results:
        assert "DOMAIN_03" in r.matched_domains


def test_t25_scenario_s7_smart_irrigation(searcher):
    results, cov = searcher.search(
        query="smart irrigation soil moisture sensor valve control",
        domain_id="DOMAIN_01",
        limit=5,
    )
    assert cov.total_hits_found > 0
    assert len(results) > 0
    for r in results:
        assert "DOMAIN_01" in r.matched_domains


# --- T26 - T27: Providers & Performance SLA Tests ---

def test_t26_provider_contracts():
    hupd_provider = HUPDLocalProvider(db_path=DB_PATH)
    assert hupd_provider.check_access() == ProviderAccessStatus.AVAILABLE

    pv_provider = PatentsViewProvider()
    assert pv_provider.check_access() == ProviderAccessStatus.API_KEY_REQUIRED

    gp_provider = GooglePatentsPublicProvider()
    assert gp_provider.check_access() == ProviderAccessStatus.LOCAL_ONLY


def test_t27_catalog_search_latency_sla(searcher):
    import time
    t0 = time.perf_counter()
    searcher.search(query="lithium battery management", limit=10)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    # Must be under 350ms on local SQLite FTS5
    assert latency_ms < 350.0, f"Search latency {latency_ms:.2f}ms exceeds SLA"
