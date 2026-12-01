"""
Comprehensive Gate A Regression & Verification Suite (PAT-0610-D01).

Covers all mandatory Gate A regressions (Section 09):
- A1: Queue CLI & script test isolation; zero double-counting in strata; honest test_isolation_verified.
- A2: PROJECT_ROOT resolution from arbitrary cwd; 60 overlaps + 49 non-overlapping local preservation; idempotency.
- A3: Genuine full-text quality separation (METADATA_ONLY vs DESCRIPTION_AVAILABLE vs CLAIMS_AND_DESCRIPTION_VERIFIED)
      and real HUPDLocalProvider.fetch_fulltext() document retrieval.
- A4: Strict identity rejection (INVALID_ID), zero 'A1' kind code fabrication, dataset vs document provenance separation.
- A5: CPC array/numpy/string parsing and slash normalization without inventing slashes.
- A6/A7: Streamlit AppTest two-mode search, missing index explicit error, unified CoverageReport, Turkish glossary,
         critical term retention ('submarine' in S4).
- A8/A9: SQLite PRAGMA integrity_check/foreign_key_check, provider connection cleanup, .gitignore protection.
"""

import csv
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data.catalog_sources.hupd_adapter import (
    HUPDAdapter,
    PROJECT_ROOT as ADAPTER_ROOT,
    TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
    TEXT_STATUS_DESCRIPTION_AVAILABLE,
    TEXT_STATUS_HTML_SNIPPET_VERIFIED,
    TEXT_STATUS_METADATA_ONLY,
    validate_application_number,
    validate_publication_identity,
)
from src.data.domain_classifier import (
    classify_document,
    normalize_classification_for_comparison,
    parse_classification_codes,
)
from src.data.providers.base import HUPDLocalProvider
from src.retrieval.bm25_engine import BM25SearchEngine
from src.retrieval.catalog_search import (
    DEFAULT_DB_PATH,
    PatentCatalogSearcher,
    normalize_turkish_technical_query,
)
from src.retrieval.coverage import CoverageReport
from scripts.generate_multidomain_labeling_queue import generate_queue
import app as app_module

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_ROOT / "app.py")


# --- Gate A2: PROJECT_ROOT & Alternate Working Directory ---

def test_gate_a2_project_root_resolves_to_repo_not_src(monkeypatch, tmp_path):
    assert ADAPTER_ROOT == PROJECT_ROOT
    assert (ADAPTER_ROOT / "data" / "processed" / "patents.jsonl").exists()
    monkeypatch.chdir(tmp_path)
    provider = HUPDLocalProvider(db_path=DEFAULT_DB_PATH)
    ft_res = provider.fetch_fulltext("US20160113520A1")
    assert ft_res["status"] == "AVAILABLE"
    assert ft_res["rag_evidence_eligible"] is True
    assert len(ft_res["document"]["description"]) >= 50
    html_res = provider.fetch_fulltext("US11457576B2")
    assert html_res["status"] == "LIMITED_HTML_SNIPPET_VERIFIED"
    assert html_res["rag_evidence_eligible"] is False


# --- Gate A2 & A3: 60 Overlap + 49 Non-Overlap & Genuine Fulltext Quality ---

def test_gate_a2_a3_overlap_and_claims_status_in_real_catalog():
    if not DEFAULT_DB_PATH.exists():
        pytest.skip("Catalog database missing")
    conn = sqlite3.connect(f"file:{DEFAULT_DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        fk_viol = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert integrity == "ok"
        assert len(fk_viol) == 0

        total_docs = conn.execute("SELECT count(*) FROM patent_documents;").fetchone()[0]
        ft_docs = conn.execute("SELECT count(*) FROM patent_documents WHERE has_full_text = 1;").fetchone()[0]
        claims_docs = conn.execute(
            "SELECT count(*) FROM patent_documents WHERE text_availability_status = 'CLAIMS_AND_DESCRIPTION_VERIFIED';"
        ).fetchone()[0]
        desc_only_docs = conn.execute(
            "SELECT count(*) FROM patent_documents WHERE text_availability_status = 'DESCRIPTION_AVAILABLE';"
        ).fetchone()[0]
        meta_only_docs = conn.execute(
            "SELECT count(*) FROM patent_documents WHERE text_availability_status = 'METADATA_ONLY';"
        ).fetchone()[0]

        assert total_docs >= 26857
        assert ft_docs >= 109
        assert claims_docs >= 75
        assert desc_only_docs == 34
        assert meta_only_docs == total_docs - ft_docs
        assert meta_only_docs + desc_only_docs + claims_docs == total_docs

        # Baseline 34 patent must be DESCRIPTION_AVAILABLE with has_claims=0
        b_row = conn.execute(
            "SELECT * FROM patent_documents WHERE publication_number = 'US11457576B2';"
        ).fetchone()
        assert b_row is not None
        assert b_row["has_full_text"] == 1
        assert b_row["has_claims"] == 0
        assert b_row["text_availability_status"] == TEXT_STATUS_DESCRIPTION_AVAILABLE

        # Overlapping HUPD preview patent must have 2 sources (METADATA_CATALOG + LOCAL_FULLTEXT) & no duplicate doc
        h_row = conn.execute(
            "SELECT * FROM patent_documents WHERE publication_number = 'US20160113520A1';"
        ).fetchone()
        assert h_row is not None
        assert h_row["has_full_text"] == 1
        assert h_row["has_claims"] == 1
        assert h_row["text_availability_status"] == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED
        src_count = conn.execute(
            "SELECT count(*) FROM patent_sources WHERE publication_number = 'US20160113520A1';"
        ).fetchone()[0]
        assert src_count == 2
    finally:
        conn.close()


def test_gate_a3_provider_fetch_fulltext_real_and_missing(tmp_path):
    provider = HUPDLocalProvider(db_path=DEFAULT_DB_PATH)
    # 1. Baseline patent backed by HTML mirror (narrowed to HTML snippet-only under PAT-0620-D01 Gate 0)
    res_base = provider.fetch_fulltext("US11457576B2")
    assert res_base["status"] == "LIMITED_HTML_SNIPPET_VERIFIED"
    assert res_base["text_availability_status"] == TEXT_STATUS_HTML_SNIPPET_VERIFIED
    assert res_base["has_full_text"] is False
    assert res_base["has_claims"] is False
    assert res_base["claims_count"] == 0
    assert res_base["rag_evidence_eligible"] is False

    # 2. Preview HUPD patent (claims + description verified)
    res_prev = provider.fetch_fulltext("US20160113520A1")
    assert res_prev["status"] == "AVAILABLE"
    assert res_prev["text_availability_status"] == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED
    assert res_prev["has_claims"] is True
    assert res_prev["claims_count"] > 0
    assert res_prev["rag_evidence_eligible"] is True
    assert len(res_prev["document"]["claims"]) == res_prev["claims_count"]

    # 3. Missing record
    res_missing = provider.fetch_fulltext("US9999999999B2")
    assert res_missing["status"] == "DOCUMENT_NOT_FOUND"
    assert res_missing["document"] is None

    # 4. Missing file on disk fails explicitly
    p_bad = HUPDLocalProvider(db_path=DEFAULT_DB_PATH, project_root=tmp_path)
    res_file_missing = p_bad.fetch_fulltext("US11457576B2")
    assert res_file_missing["status"] == "FULLTEXT_FILE_MISSING"
    assert res_file_missing["document"] is None


def test_gate_a8_provider_fetch_metadata_closes_connection_on_error():
    provider = HUPDLocalProvider(db_path=DEFAULT_DB_PATH)

    class FailingConn:
        def __init__(self):
            self.closed = False
        def cursor(self):
            raise RuntimeError("Simulated DB error")
        def close(self):
            self.closed = True

    fc = FailingConn()
    with patch.object(provider.searcher, "_get_connection", return_value=fc):
        with pytest.raises(RuntimeError, match="Simulated DB error"):
            provider.fetch_metadata("US11457576B2")
    assert fc.closed is True, "SQLite connection was leaked on exception!"


# --- Gate A4: Identity Validation & No Kind Fabrication ---

def test_gate_a4_invalid_id_rejected_and_no_fake_a1(tmp_path):
    assert validate_publication_identity("INVALID_ID") == (False, "DOCUMENT_KIND_UNVERIFIED", "UNKNOWN")
    assert validate_publication_identity("")[0] is False
    assert validate_publication_identity("US9674592") == (True, "DOCUMENT_KIND_UNVERIFIED", "US")
    assert validate_publication_identity("US20160184354A1") == (True, "A1", "US")
    assert validate_application_number("14967396", "US20160184354A1") is True
    assert validate_application_number("US20160184354A1", "US20160184354A1") is False

    # End-to-end ingestion check with INVALID_ID and kindless pub
    feather_p = tmp_path / "test.feather"
    db_p = tmp_path / "test_cat.sqlite"
    df = pd.DataFrame([
        {
            "earliest_pgpub_number": "INVALID_ID",
            "publication_number": "INVALID_ID",
            "application_number": "14999999",
            "invention_title": "Bad Patent ID",
            "cpc_labels": ["G06F8/30"],
            "ipcr_labels": ["G06F8/00"],
        },
        {
            "earliest_pgpub_number": "US9674592",
            "publication_number": "US9674592",
            "application_number": "14999998",
            "invention_title": "Valid Number Without Kind Code",
            "cpc_labels": ["H02H718", "H01M1044"],
            "ipcr_labels": ["H02H700"],
        },
    ])
    df.to_feather(feather_p)

    adapter = HUPDAdapter(db_path=db_p, project_root=tmp_path, local_corpus_paths=[])
    res = adapter.ingest(feather_path=feather_p, sync_local_non_overlapping=False)
    assert res["rejected_count"] == 1
    assert res["imported_count"] == 1

    # Re-ingest same feather -> idempotent (0 duplicates added, 1 skipped)
    res2 = adapter.ingest(feather_path=feather_p, sync_local_non_overlapping=False)
    assert res2["imported_count"] == 0
    assert res2["duplicate_count"] == 1

    conn = sqlite3.connect(str(db_p))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM patent_documents WHERE publication_number = 'US9674592';").fetchone()
        assert row is not None
        assert row["document_kind"] == "DOCUMENT_KIND_UNVERIFIED"  # Never fabricated A1!
        assert row["document_uri_verification_status"] == "NO_INDIVIDUAL_DOCUMENT_URI_IN_FEATHER"
        assert row["identity_verification_status"] == "FORMAT_VALID_UNVERIFIED_EXTERNAL"
        assert row["family_verification_status"] == "UNKNOWN"
        tags = [r[0] for r in conn.execute("SELECT domain_id FROM patent_domain_tags WHERE publication_number = 'US9674592';").fetchall()]
        assert "DOMAIN_02" in tags  # H02H718 matched H02H7/18!
    finally:
        conn.close()


# --- Gate A5: CPC Array & Slash Normalization ---

def test_gate_a5_cpc_parsing_and_slash_normalization():
    # String, list, numpy ndarray, bracketed string
    assert parse_classification_codes("H01M10/44, B60L58/10") == ["H01M10/44", "B60L58/10"]
    assert parse_classification_codes(np.array(["A61B502", "G16H1060"])) == ["A61B502", "G16H1060"]
    assert parse_classification_codes("['G06F830' 'H04L6710']") == ["G06F830", "H04L6710"]

    # Slash normalization consistency
    assert normalize_classification_for_comparison("H02H 7/18") == "H02H718"
    tags_h02 = classify_document(title="Protection circuit", cpc_codes=["H02H718"])
    assert "DOMAIN_02" in [t["domain_id"] for t in tags_h02]

    tags_a61 = classify_document(title="Pulse monitor", cpc_codes=["A61B502"])
    assert "DOMAIN_03" in [t["domain_id"] for t in tags_a61]


# --- Gate A6 & A7: Search Differentiation, S4 Term Retention, Turkish & AppTest ---

def test_gate_a6_a7_search_modes_s4_and_turkish():
    searcher = PatentCatalogSearcher(db_path=DEFAULT_DB_PATH)
    # S4 AND vs OR: 'submarine' must NOT be dropped silently
    sanitized_and = searcher._sanitize_fts_query("Submarine hydrogen fuel cell controller", match_mode="AND")
    assert '"Submarine"' in sanitized_and
    assert " AND " in sanitized_and

    _, cov_and = searcher.search("Submarine hydrogen fuel cell controller", match_mode="AND", limit=5)
    _, cov_or = searcher.search("Submarine hydrogen fuel cell controller", match_mode="OR", limit=5)
    assert isinstance(cov_and, CoverageReport)
    assert cov_and.technical_match_type == "METADATA_TITLE_CPC_FTS5_STRICT_AND"
    assert cov_or.technical_match_type == "METADATA_TITLE_CPC_FTS5_BROAD_OR"
    assert cov_or.total_matching_patents >= cov_and.total_matching_patents

    # Negative query expects strictly empty result
    neg_res, neg_cov = searcher.search("zzz_nonexistent_token_xyzzy_999", limit=5)
    assert neg_res == []
    assert neg_cov.total_matching_patents == 0

    # Turkish technical normalization preserves original and logs unsupported terms
    tr = normalize_turkish_technical_query("yapay zekâ ile kuantum şifreleme")
    assert tr["original_query"] == "yapay zekâ ile kuantum şifreleme"
    assert "artificial intelligence" in tr["expanded_query"]
    assert "encryption" in tr["expanded_query"]


def test_gate_a6_streamlit_apptest_two_modes_and_missing_index_error(tmp_path, monkeypatch):
    at = AppTest.from_file(APP_PATH)
    at.run()

    at.text_input[0].input("Test Buluşu")
    at.text_area[0].input("Teknik problem")
    at.text_area[1].input("Önerilen çözüm")
    at.text_area[2].input("Sensör, Vana")
    at.text_area[3].input("Adım 1")
    at.button[0].click().run()

    # Switch to BROAD_DISCOVERY mode
    mode_radio = [r for r in at.radio if "Arama Modu" in r.label][0]
    mode_radio.set_value("BROAD_DISCOVERY").run()

    search_input = [ti for ti in at.text_input if "Arama Sorgusu" in ti.label][0]
    search_input.input("battery management")
    search_btn = [b for b in at.button if "Patent Ara" in b.label][0]
    search_btn.click().run()

    assert at.session_state["search_mode"] == "BROAD_DISCOVERY"
    assert len(at.session_state["search_results"]) > 0
    assert at.session_state["coverage_report"]["search_mode"] == "BROAD_DISCOVERY"
    assert at.session_state["coverage_report"]["ml_reranker_status"] == "ML_NOT_TRAINED"

    # Missing index must produce explicit error state (never silent fallback to 34 baseline!)
    monkeypatch.setattr(app_module, "DEFAULT_DB_PATH", tmp_path / "missing_catalog.sqlite")
    app_module.execute_search("battery", "BROAD_DISCOVERY", catalog_db_path=tmp_path / "missing_catalog.sqlite")
    assert app_module.st.session_state["search_error"] is not None
    assert app_module.st.session_state["search_results"] == []


# --- Gate A1 & A9: Queue Strata Sum & Gitignore Protection ---

def test_gate_a1_queue_strata_sum_and_honest_isolation(tmp_path):
    pat_file = tmp_path / "p.jsonl"
    chunk_file = tmp_path / "c.jsonl"
    q_file = tmp_path / "q.csv"
    out_file = tmp_path / "out_q.csv"
    ret_file = tmp_path / "ret_q.csv"
    rep_file = tmp_path / "rep.json"

    p1 = {"publication_number": "US1111111B2", "title": "Battery A", "technical_domain": "DOMAIN_02", "source_url": "https://example.com/1"}
    p2 = {"publication_number": "US2222222B2", "title": "Sensor B", "technical_domain": "DOMAIN_03", "source_url": "https://example.com/2"}
    pat_file.write_text(f"{json.dumps(p1)}\n{json.dumps(p2)}\n", encoding="utf-8")
    chunk_file.write_text(
        f"{json.dumps({'chunk_id': 'c1', 'publication_number': 'US1111111B2', 'text': 'lithium battery'})}\n"
        f"{json.dumps({'chunk_id': 'c2', 'publication_number': 'US2222222B2', 'text': 'wearable pulse'})}\n",
        encoding="utf-8",
    )
    q_file.write_text("query_id,query_text,domain\nQ1,lithium battery,DOMAIN_02\n", encoding="utf-8")

    rep = generate_queue(
        patents_path=pat_file,
        chunks_path=chunk_file,
        queries_path=q_file,
        output_path=out_file,
        retired_path=ret_file,
        report_path=rep_file,
        top_k=5,
    )
    assert rep["strata_total_count"] == rep["new_candidate_pairs_count"]
    assert "ZERO_SCORE" not in rep["strata_distribution"]
    assert rep["test_isolation_status"] == "ISOLATED_TEMP_TARGET"


def test_gate_a9_gitignore_protects_pool_200_and_sqlite():
    for sensitive in [
        "data/annotations/balanced_candidate_pool_200.csv",
        "data/annotations/labeling_queue.csv",
        "data/catalog/patent_catalog.sqlite",
    ]:
        res = subprocess.run(["git", "check-ignore", sensitive], capture_output=True, text=True, cwd=str(PROJECT_ROOT))
        assert res.returncode == 0, f"Sensitive file MUST be git-ignored: {sensitive}"
