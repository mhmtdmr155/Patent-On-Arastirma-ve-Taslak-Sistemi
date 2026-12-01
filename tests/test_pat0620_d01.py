"""
PAT-0620-D01 Comprehensive Regression & Integration Tests:
- Gate 0: Fail-closed BM25 verification manifest binding (record_hash + chunks_sha256 + summary),
          missing hash rejection, ChatGPT chunk-tampering reproduction, and HTML snippet narrowing.
- Section 04: Permitted External Provider (USPTO Open Data Portal) isolated fixture tests:
          API key check, consent gate, query privacy preview, timeout/offline/429/403/malformed JSON,
          fetch_fulltext UNSUPPORTED, and PatentsView deprecation contract.
- Section 05: Three-layer separation (A: Local Metadata, B: Local Passage, C: External Metadata),
          cross-source deduplication without score merging, CoverageReport updates, and zero-match disclaimer.
"""

import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
from streamlit.testing.v1 import AppTest

from app import execute_external_discovery, execute_search, initialize_session_state
from src.data.catalog_sources.hupd_adapter import (
    TEXT_STATUS_HTML_SNIPPET_VERIFIED,
    evaluate_local_record_quality,
    validate_raw_mirror,
)
from src.data.providers.base import (
    HUPDLocalProvider,
    PatentsViewProvider,
    ProviderAccessStatus,
)
from src.data.providers.uspto_odp import (
    USPTOOpenDataPortalProvider,
    preview_external_query,
)
from src.retrieval.bm25_engine import BM25SearchEngine, compute_chunks_sha256
from src.retrieval.coverage import (
    deduplicate_cross_source_results,
    generate_coverage_report,
)


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


# ==============================================================================
# GATE 0 TESTS: FAIL-CLOSED MANIFEST BINDING & HTML SNIPPET NARROWING
# ==============================================================================


def _build_isolated_bm25_corpus(
    tmp_path: Path,
    pub_num: str = "US12345678B2",
    app_num: str = "US16000001",
    tamper_chunk_after_manifest: bool = False,
    omit_record_hash: bool = False,
    omit_chunks_sha256: bool = False,
    tamper_summary_chunks_sha: bool = False,
) -> tuple[Path, Path, Path]:
    patents_path = tmp_path / "patents.jsonl"
    chunks_path = tmp_path / "chunks.jsonl"
    # Match summary naming convention tested by _companion_summary_path
    manifest_csv = tmp_path / "PAT-TEST_physical_audit_manifest.csv"
    summary_json = tmp_path / "PAT-TEST_physical_audit_summary.json"

    long_desc = (
        "Detailed technical disclosure describing an embedded microcontroller reading "
        "capacitive soil moisture sensors and actuating a low-power solenoid irrigation valve "
        "using adaptive hysteresis thresholds across agricultural zones. The sensing unit "
        "includes temperature compensation circuitry, solar trickle charging, and LoRaWAN "
        "packet scheduling so remote greenhouse and open-field irrigation manifolds adjust "
        "valve duty cycles dynamically based on dielectric permittivity measurements, soil "
        "salinity drift, and evapotranspiration models stored in non-volatile memory."
    )
    assert len(long_desc) >= 500

    record = {
        "publication_number": pub_num,
        "application_number": app_num,
        "title": "Autonomous Soil Irrigation Sensor Controller",
        "abstract": "Capacitive moisture sensing system with solenoid valve controller.",
        "description": long_desc,
        "claims": [
            {
                "claim_number": 1,
                "claim_text": "1. A soil irrigation controller comprising a capacitive moisture sensor and solenoid valve.",
            },
            {
                "claim_number": 2,
                "claim_text": "2. The controller of claim 1, further comprising adaptive hysteresis logic.",
            },
        ],
        "cpc_codes": ["A01G25/16"],
        "source_name": "HUPD Sample Verified",
        "source_url": f"https://patents.google.com/patent/{pub_num}/en",
        "raw_source_path": "data/hupd_raw/sample.json",
    }
    record_line = json.dumps(record)
    rec_sha = hashlib.sha256(record_line.encode("utf-8")).hexdigest()

    bg_records = [
        {
            "publication_number": "US9000001B2",
            "application_number": "US14000001",
            "title": "Quantum Cryogenic Resonator Assembly",
            "abstract": "Superconducting niobium microwave cavity for dilution refrigerators.",
            "description": "Cryogenic microwave cavity fabrication and thermal shielding " * 15,
            "claims": [{"claim_number": 1, "claim_text": "1. A superconducting niobium microwave resonator cavity."}],
        },
        {
            "publication_number": "US9000002B2",
            "application_number": "US14000002",
            "title": "Pharmaceutical Tablet Coating Drum",
            "abstract": "Perforated stainless coating pan for enteric polymer spray.",
            "description": "Rotary drum coating apparatus using atomized polymer nozzles " * 15,
            "claims": [{"claim_number": 1, "claim_text": "1. A perforated tablet coating drum with spray manifold."}],
        },
        {
            "publication_number": "US9000003B2",
            "application_number": "US14000003",
            "title": "Turbine Blade Cooling Channel",
            "abstract": "Internal serpentine cooling passage for nickel superalloy airfoil.",
            "description": "Gas turbine airfoil investment casting core and film cooling hole " * 15,
            "claims": [{"claim_number": 1, "claim_text": "1. A turbine blade having internal serpentine channels."}],
        },
    ]

    target_chunks = [
        {
            "chunk_id": f"{pub_num}_description_0",
            "publication_number": pub_num,
            "section": "description",
            "text": record["description"],
            "source_url": record["source_url"],
            "source_document_locator": "section=description",
            "internal_chunk_locator": f"section=description;chunk_index=0;chunk_id={pub_num}_description_0",
        },
        {
            "chunk_id": f"{pub_num}_claim_0",
            "publication_number": pub_num,
            "section": "claims",
            "text": record["claims"][0]["claim_text"],
            "source_url": record["source_url"],
            "source_document_locator": "section=claims",
            "internal_chunk_locator": f"section=claims;chunk_index=0;chunk_id={pub_num}_claim_0",
        },
    ]
    bg_chunks = [
        {
            "chunk_id": f"{bg['publication_number']}_description_0",
            "publication_number": bg["publication_number"],
            "section": "description",
            "text": bg["description"],
            "source_url": f"https://patents.google.com/patent/{bg['publication_number']}/en",
            "source_document_locator": "section=description",
            "internal_chunk_locator": f"section=description;chunk_index=0;chunk_id={bg['publication_number']}_description_0",
        }
        for bg in bg_records
    ]

    all_patent_lines = [record_line] + [json.dumps(bg) for bg in bg_records]
    all_chunks = target_chunks + bg_chunks

    patents_path.write_text("\n".join(all_patent_lines) + "\n", encoding="utf-8")
    chunks_path.write_text("\n".join(json.dumps(c) for c in all_chunks) + "\n", encoding="utf-8")

    chunks_sha = compute_chunks_sha256(target_chunks)
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "publication_number",
                "application_number",
                "final_validation_status",
                "raw_hash_verified",
                "chunks_validation_status",
                "text_availability_status",
                "quarantine_reasons",
                "record_hash",
                "chunks_sha256",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "publication_number": pub_num,
                "application_number": app_num,
                "final_validation_status": "PASSED",
                "raw_hash_verified": "true",
                "chunks_validation_status": "VERIFIED",
                "text_availability_status": "CLAIMS_AND_DESCRIPTION_VERIFIED",
                "quarantine_reasons": "",
                "record_hash": "" if omit_record_hash else rec_sha,
                "chunks_sha256": "" if omit_chunks_sha256 else chunks_sha,
            }
        )

    patents_file_sha = hashlib.sha256(patents_path.read_bytes()).hexdigest()
    chunks_file_sha = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
    manifest_file_sha = hashlib.sha256(manifest_csv.read_bytes()).hexdigest()

    summary_payload = {
        "task_code": "PAT-TEST",
        "manifest_csv_sha256": manifest_file_sha,
        "audited_files": {
            "v3_patents_sha256": patents_file_sha,
            "v3_chunks_sha256": ("0" * 64 if tamper_summary_chunks_sha else chunks_file_sha),
        },
    }
    summary_json.write_text(json.dumps(summary_payload), encoding="utf-8")

    if tamper_chunk_after_manifest:
        tampered_chunks = [dict(c) for c in all_chunks]
        tampered_chunks[0]["text"] = "TAMPERED DESCRIPTION TEXT SOLENOID IRRIGATION SENSOR"
        chunks_path.write_text("\n".join(json.dumps(c) for c in tampered_chunks) + "\n", encoding="utf-8")

    return chunks_path, patents_path, manifest_csv


def test_gate0_chatgpt_fixture_chunk_tampering_blocks_verified_and_rag(tmp_path: Path) -> None:
    """
    Reproduces the Gate 0 finding: valid patent record_hash + PASSED CSV, but modified chunk text.
    Engine MUST fail closed: UNVERIFIED_MANIFEST_MISMATCH, UNVERIFIED_LOCAL_TEXT, rag_evidence_eligible=False.
    """
    chunks_path, patents_path, manifest_csv = _build_isolated_bm25_corpus(
        tmp_path,
        tamper_chunk_after_manifest=True,
    )
    engine = BM25SearchEngine(
        chunks_path=chunks_path,
        patents_path=patents_path,
        corpus_version="TAMPER_TEST",
        verification_manifest_path=manifest_csv,
    )
    results, coverage = engine.search_with_coverage("solenoid irrigation sensor", top_k_patents=5)
    assert len(results) == 1
    r = results[0]
    assert r.source_verification_status == "UNVERIFIED_MANIFEST_MISMATCH"
    assert r.text_availability_status == "UNVERIFIED_LOCAL_TEXT"
    assert r.rag_evidence_eligible is False
    assert coverage.claims_and_description_verified_count == 0


def test_gate0_missing_record_hash_or_chunks_sha256_in_csv_rejected(tmp_path: Path) -> None:
    """Missing/empty record_hash or chunks_sha256 in CSV manifest MUST NEVER return VERIFIED."""
    d1 = tmp_path / "no_rec_hash"
    d1.mkdir()
    c1, p1, m1 = _build_isolated_bm25_corpus(d1, omit_record_hash=True)
    eng1 = BM25SearchEngine(chunks_path=c1, patents_path=p1, corpus_version="NO_REC_HASH", verification_manifest_path=m1)
    res1 = eng1.search("capacitive moisture sensor", top_k_patents=5)
    assert len(res1) == 1
    assert res1[0].source_verification_status == "UNVERIFIED_MANIFEST_MISMATCH"
    assert res1[0].rag_evidence_eligible is False

    d2 = tmp_path / "no_chunk_hash"
    d2.mkdir()
    c2, p2, m2 = _build_isolated_bm25_corpus(d2, omit_chunks_sha256=True)
    eng2 = BM25SearchEngine(chunks_path=c2, patents_path=p2, corpus_version="NO_CHUNK_HASH", verification_manifest_path=m2)
    res2 = eng2.search("capacitive moisture sensor", top_k_patents=5)
    assert len(res2) == 1
    assert res2[0].source_verification_status == "UNVERIFIED_MANIFEST_MISMATCH"
    assert res2[0].rag_evidence_eligible is False


def test_gate0_companion_summary_hash_mismatch_invalidates_verification(tmp_path: Path) -> None:
    """Companion _physical_audit_summary.json chunk file SHA mismatch invalidates verification."""
    c, p, m = _build_isolated_bm25_corpus(tmp_path, tamper_summary_chunks_sha=True)
    eng = BM25SearchEngine(chunks_path=c, patents_path=p, corpus_version="SUMMARY_MISMATCH", verification_manifest_path=m)
    res, cov = eng.search_with_coverage("capacitive moisture sensor", top_k_patents=5)
    assert len(res) == 1
    assert res[0].source_verification_status == "UNVERIFIED_MANIFEST_MISMATCH"
    assert res[0].text_availability_status == "UNVERIFIED_LOCAL_TEXT"
    assert res[0].rag_evidence_eligible is False
    assert cov.claims_and_description_verified_count == 0


def test_gate0_positive_verified_corpus_marks_rag_evidence_eligible(tmp_path: Path) -> None:
    """Untampered patent + chunk + manifest + summary binds cleanly and enables rag_evidence_eligible."""
    c, p, m = _build_isolated_bm25_corpus(tmp_path)
    eng = BM25SearchEngine(chunks_path=c, patents_path=p, corpus_version="VALID_ISOLATED", verification_manifest_path=m)
    res, cov = eng.search_with_coverage("capacitive moisture sensor", top_k_patents=5)
    assert len(res) == 1
    assert res[0].source_verification_status == "MANIFEST_AND_RAW_VERIFIED"
    assert res[0].text_availability_status == "CLAIMS_AND_DESCRIPTION_VERIFIED"
    assert res[0].rag_evidence_eligible is True
    assert cov.claims_and_description_verified_count == 1


def test_gate0_html_mirror_narrowed_to_limited_snippet_only(tmp_path: Path) -> None:
    """
    HTML mirror matching only title and leading abstract/description snippets MUST NOT
    be promoted to CLAIMS_AND_DESCRIPTION_VERIFIED or rag_evidence_eligible=True.
    """
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    html_file = raw_dir / "US9988776B2.html"

    pub = "US9988776B2"
    title = "Capacitive Irrigation Controller"
    abstract_text = "A soil moisture controller using capacitive probes for irrigation valve scheduling."
    desc_text = (
        "Background technical specification for capacitive soil moisture probes coupled to a wireless "
        "microcontroller regulating drip irrigation valves in agricultural fields with low standby power. "
        "The capacitive transducer measures relative dielectric permittivity changes across multiple depth "
        "horizons inside root zones, applies temperature drift compensation coefficients stored in EEPROM, "
        "and communicates packetized telemetry via a low-power ISM transceiver to an irrigation gateway "
        "configured to actuate latchable solenoid manifolds when volumetric water content falls below threshold."
    )
    assert len(desc_text) >= 500
    claims = [
        {"claim_number": 1, "claim_text": "1. A soil moisture controller having capacitive probes coupled to a wireless transceiver."},
        {"claim_number": 2, "claim_text": "2. The controller of claim 1 further comprising temperature drift compensation."},
    ]

    html_content = (
        f"<!doctype html><html><head><title>{pub} - {title}</title>"
        f"<meta name=\"DC.title\" content=\"{title}\"></head>"
        f"<body><section itemprop=\"abstract\">{abstract_text}</section>"
        f"<section itemprop=\"description\">{desc_text}</section>"
        f"</body></html>"
    )
    html_bytes = html_content.encode("utf-8")
    html_file.write_bytes(html_bytes)
    html_sha = hashlib.sha256(html_bytes).hexdigest()

    record = {
        "publication_number": pub,
        "application_number": "US15111222",
        "title": title,
        "abstract": abstract_text,
        "description": desc_text,
        "claims": claims,
        "raw_source_path": "data/raw/US9988776B2.html",
        "raw_sha256": html_sha,
    }

    ok, reason, rel_path, actual_sha = validate_raw_mirror(record, project_root=tmp_path)
    assert ok is True
    assert reason == "LOCAL_HTML_SNIPPET_VERIFIED_ONLY"
    assert actual_sha == html_sha

    status, has_ft, has_claims, claims_cnt = evaluate_local_record_quality(
        record, project_root=tmp_path, require_raw_verification=True
    )
    assert status == TEXT_STATUS_HTML_SNIPPET_VERIFIED
    assert (has_ft, has_claims, claims_cnt) == (0, 0, 0)

    # Also verify HUPDLocalProvider.fetch_fulltext rejects HTML snippet mirror from evidence operations
    jsonl_rel = "data/processed/html_test.jsonl"
    jsonl_path = tmp_path / jsonl_rel
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    jsonl_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()

    db_path = tmp_path / "catalog.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE patent_documents (
            publication_number TEXT PRIMARY KEY,
            application_number TEXT,
            title TEXT,
            has_full_text INTEGER,
            full_text_local_path TEXT,
            text_availability_status TEXT,
            source_name TEXT,
            document_source_uri TEXT,
            source_record_sha256 TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE patent_sources (
            publication_number TEXT,
            source_role TEXT,
            source_file_sha256 TEXT,
            source_record_sha256 TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO patent_documents VALUES (?, ?, ?, 1, ?, ?, 'LOCAL_HTML', NULL, ?)",
        (pub, "US15111222", title, jsonl_rel, "CLAIMS_AND_DESCRIPTION_VERIFIED", html_sha),
    )
    conn.execute(
        "INSERT INTO patent_sources VALUES (?, 'LOCAL_FULLTEXT', ?, ?)",
        (pub, jsonl_sha, html_sha),
    )
    conn.commit()
    conn.close()

    provider = HUPDLocalProvider(db_path=db_path, project_root=tmp_path)
    ft = provider.fetch_fulltext(pub)
    assert ft["status"] == "LIMITED_HTML_SNIPPET_VERIFIED"
    assert ft["text_availability_status"] == TEXT_STATUS_HTML_SNIPPET_VERIFIED
    assert ft["has_full_text"] is False
    assert ft["has_claims"] is False
    assert ft["rag_evidence_eligible"] is False


# ==============================================================================
# SECTION 04 TESTS: USPTO ODP EXTERNAL PROVIDER CONTRACTS & ISOLATED FAILURES
# ==============================================================================


class _MockHTTPResponse:
    def __init__(self, payload_bytes: bytes, status: int = 200):
        self._bytes = payload_bytes
        self.status = status

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def test_uspto_odp_missing_key_returns_api_key_required_zero_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USPTO_ODP_API_KEY", raising=False)
    monkeypatch.delenv("USPTO_API_KEY", raising=False)
    prov = USPTOOpenDataPortalProvider(api_key="")
    assert prov.check_access() == ProviderAccessStatus.API_KEY_REQUIRED

    with patch("src.data.providers.uspto_odp.urlopen", side_effect=AssertionError("Network must NOT be called")):
        res = prov.discover_with_status("soil moisture sensor", user_confirmed=True)

    assert res["status"] == "API_KEY_REQUIRED"
    assert res["results"] == []
    assert prov.requests_made == 0


def test_uspto_odp_consent_required_blocks_network_even_with_key() -> None:
    prov = USPTOOpenDataPortalProvider(api_key="test-key-123")
    assert prov.check_access(user_confirmed=False) == ProviderAccessStatus.CONSENT_REQUIRED

    with patch("src.data.providers.uspto_odp.urlopen", side_effect=AssertionError("Network must NOT be called")):
        res = prov.discover_with_status("battery thermal runaway", user_confirmed=False)

    assert res["status"] == "CONSENT_REQUIRED"
    assert res["results"] == []
    assert prov.requests_made == 0


def test_uspto_odp_query_preview_truncates_and_redacts_pii() -> None:
    long_secret_draft = (
        "Confidential contact mehmet@example.com — "
        + " ".join(["electrochemical impedance battery management system sensor"] * 12)
    )
    preview = preview_external_query(long_secret_draft, max_length=200)
    assert len(preview["sanitized_query"]) <= 200
    assert preview["truncated"] is True
    assert preview["redacted_email"] is True
    assert "mehmet@example.com" not in preview["sanitized_query"]


def test_uspto_odp_valid_mock_response_and_fetch_fulltext_unsupported() -> None:
    sample_payload = {
        "count": 2,
        "requestIdentifier": "req-odp-001",
        "patentFileWrapperDataBag": [
            {
                "applicationNumberText": "17123456",
                "applicationMetaData": {
                    "inventionTitle": "Wireless Soil Moisture Sensor Node",
                    "patentNumber": "US11445566B2",
                    "filingDate": "2021-03-10",
                    "firstApplicantName": "AgriTech Corp.",
                    "firstInventorName": "Jane Doe",
                    "groupArtUnitNumber": "2859",
                    "applicationTypeCode": "UTL",
                    "applicationStatusCode": 150,
                },
            },
            {
                # Broken record without inventionTitle should be ignored safely
                "applicationNumberText": "17999999",
                "applicationMetaData": {"patentNumber": "US11000000B1"},
            },
        ],
    }
    raw_bytes = json.dumps(sample_payload).encode("utf-8")

    prov = USPTOOpenDataPortalProvider(api_key="valid-test-key", min_interval_seconds=0.0)
    with patch("src.data.providers.uspto_odp.urlopen", return_value=_MockHTTPResponse(raw_bytes, 200)) as m_open:
        outcome = prov.discover_with_status("soil moisture sensor", limit=5, user_confirmed=True)
        assert m_open.call_count == 1
        req_sent = m_open.call_args.args[0]
        assert req_sent.get_header("X-api-key") == "valid-test-key"

    assert outcome["status"] == "OK"
    assert len(outcome["results"]) == 1
    item = outcome["results"][0]
    assert item.identifier == "US11445566B2"
    assert item.has_full_text is False
    assert item.has_claims is False
    assert item.text_availability_status == "EXTERNAL_METADATA_ONLY"
    assert item.metadata["rag_evidence_eligible"] is False
    assert item.metadata["provenance"]["request_identifier"] == "req-odp-001"

    ft = prov.fetch_fulltext("US11445566B2")
    assert ft["status"] == "UNSUPPORTED"
    assert ft["has_full_text"] is False
    assert ft["rag_evidence_eligible"] is False


def test_uspto_odp_timeout_and_offline_urleerror_handling() -> None:
    prov = USPTOOpenDataPortalProvider(api_key="k", timeout_seconds=1.0, max_retries=1, min_interval_seconds=0.0)

    with patch("src.data.providers.uspto_odp.urlopen", side_effect=TimeoutError("timed out")):
        t_res = prov.discover_with_status("solar cell", user_confirmed=True)
    assert t_res["status"] == "TIMEOUT"
    assert t_res["results"] == []

    with patch("src.data.providers.uspto_odp.urlopen", side_effect=URLError("DNS unreachable")):
        off_res = prov.discover_with_status("solar cell", user_confirmed=True)
    assert off_res["status"] == "OFFLINE"
    assert off_res["results"] == []


def test_uspto_odp_http_429_and_403_handling() -> None:
    prov = USPTOOpenDataPortalProvider(api_key="k", max_retries=1, min_interval_seconds=0.0)

    err_429 = HTTPError(
        url="https://api.uspto.gov/api/v1/patent/applications/search",
        code=429,
        msg="Too Many Requests",
        hdrs={"Retry-After": "0.1"},
        fp=BytesIO(b""),
    )
    with patch("src.data.providers.uspto_odp.urlopen", side_effect=err_429):
        res_429 = prov.discover_with_status("machine vision defect", user_confirmed=True)
    assert res_429["status"] == "RATE_LIMITED"
    assert res_429["results"] == []

    err_403 = HTTPError(
        url="https://api.uspto.gov/api/v1/patent/applications/search",
        code=403,
        msg="Forbidden",
        hdrs={},
        fp=BytesIO(b""),
    )
    prov2 = USPTOOpenDataPortalProvider(api_key="k", max_retries=0, min_interval_seconds=0.0)
    with patch("src.data.providers.uspto_odp.urlopen", side_effect=err_403):
        res_403 = prov2.discover_with_status("machine vision defect", user_confirmed=True)
    assert res_403["status"] == "ACCESS_BLOCKED"


def test_uspto_odp_malformed_json_resilient() -> None:
    prov = USPTOOpenDataPortalProvider(api_key="k", max_retries=0, min_interval_seconds=0.0)
    with patch("src.data.providers.uspto_odp.urlopen", return_value=_MockHTTPResponse(b"{broken-json", 200)):
        res = prov.discover_with_status("optical spectroscopy", user_confirmed=True)
    assert res["status"] == "MALFORMED_RESPONSE"
    assert res["results"] == []


def test_patentsview_legacy_provider_deprecation_contract() -> None:
    assert PatentsViewProvider().check_access() == ProviderAccessStatus.API_KEY_REQUIRED
    dep_prov = PatentsViewProvider(api_key="legacy-key")
    assert dep_prov.check_access() == ProviderAccessStatus.DEPRECATED
    ft = dep_prov.fetch_fulltext("US8104498B2")
    assert ft["status"] == "DEPRECATED"
    assert ft["rag_evidence_eligible"] is False


# ==============================================================================
# SECTION 05 TESTS: 3-LAYER SEPARATION, DEDUPLICATION & COVERAGE REPORT
# ==============================================================================


def test_deduplicate_cross_source_without_merging_scores() -> None:
    local_results = [
        {
            "publication_number": "US10716269B2",
            "application_number": "US16/111,222",
            "title": "Wireless Irrigation System",
            "bm25_score": 11.25,
            "source_name": "BASELINE_V1",
        }
    ]
    external_results = [
        {
            "identifier": "US10716269B2",
            "title": "Wireless Irrigation System",
            "provider_name": "USPTOOpenDataPortalProvider",
            "text_availability_status": "EXTERNAL_METADATA_ONLY",
            "metadata": {"publication_number": "US10716269B2", "application_number": "16111222"},
        },
        {
            "identifier": "US11888999B2",
            "title": "Novel Drip Irrigation Valve",
            "provider_name": "USPTOOpenDataPortalProvider",
            "text_availability_status": "EXTERNAL_METADATA_ONLY",
            "metadata": {"publication_number": "US11888999B2", "application_number": "17555666"},
        },
    ]

    dedup = deduplicate_cross_source_results(local_results, external_results)
    assert dedup["overlap_count"] == 1
    assert dedup["overlap_identifiers"] == ["US10716269B2"]
    assert len(dedup["unique_external_results"]) == 1
    assert dedup["unique_external_results"][0]["identifier"] == "US11888999B2"
    assert dedup["unique_external_results"][0]["score"] is None
    assert dedup["unique_external_results"][0]["score_merge_blocked"] is True
    assert dedup["unique_external_results"][0]["rag_evidence_eligible"] is False
    assert dedup["overlapping_external_results"][0]["also_in_local"] is True
    assert local_results[0]["bm25_score"] == 11.25


def test_app_three_layer_isolation_and_coverage_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Runs local BM25 search (Layer B) + consented mock external USPTO ODP discovery (Layer C)
    inside Streamlit session state and verifies separate result buckets + updated CoverageReport.
    """
    import streamlit as st

    monkeypatch.setattr(st, "session_state", {})
    initialize_session_state()

    # 1. Layer B offline local search on BASELINE_V1
    execute_search("soil moisture sensor", search_mode="TECHNICAL_EVIDENCE_SEARCH", corpus_version="BASELINE_V1")
    local_res = st.session_state["search_results"]
    assert len(local_res) > 0
    assert local_res[0]["source_layer"] == "B_LOCAL_PASSAGE"
    assert st.session_state["coverage_report"]["external_search_status"] == "EXTERNAL_SEARCH_NOT_ATTEMPTED"

    # Pick one returned pub number to test deduplication cleanly alongside a brand new external one
    local_pub = local_res[0]["publication_number"]
    mock_payload = json.dumps(
        {
            "count": 2,
            "requestIdentifier": "req-layer-c-01",
            "patentFileWrapperDataBag": [
                {
                    "applicationNumberText": "16999001",
                    "applicationMetaData": {
                        "inventionTitle": local_res[0]["title"],
                        "patentNumber": local_pub,
                        "filingDate": "2019-01-15",
                    },
                },
                {
                    "applicationNumberText": "17888002",
                    "applicationMetaData": {
                        "inventionTitle": "Smart Wireless Lysimeter Moisture Node",
                        "patentNumber": "US11998877B2",
                        "filingDate": "2022-06-20",
                    },
                },
            ],
        }
    ).encode("utf-8")

    ext_prov = USPTOOpenDataPortalProvider(api_key="test-key", min_interval_seconds=0.0)
    with patch("src.data.providers.uspto_odp.urlopen", return_value=_MockHTTPResponse(mock_payload, 200)):
        out = execute_external_discovery(
            "soil moisture sensor user@domain.com",
            user_confirmed=True,
            provider=ext_prov,
            limit=5,
        )

    assert out["status"] == "OK"
    assert len(st.session_state["search_results"]) == len(local_res)  # Local bucket untouched
    assert len(st.session_state["external_unique_results"]) == 1
    assert len(st.session_state["external_duplicate_results"]) == 1
    assert st.session_state["external_results"][0]["rag_evidence_eligible"] is False

    cov = st.session_state["coverage_report"]
    assert cov["external_search_status"] == "OK"
    assert cov["external_provider_name"] == "USPTOOpenDataPortalProvider"
    assert cov["external_results_count"] == 2
    assert cov["deduplicated_overlap_count"] == 1
    assert "user@domain.com" not in (cov["external_query_sent"] or "")
    unreached_names = {u["source_name"]: u["status"] for u in cov["unreached_external_sources"]}
    assert "USPTO Open Data Portal (ODP)" not in unreached_names
    assert unreached_names["PatentsView Legacy REST API"] == "DEPRECATED"


def test_app_default_external_disabled_and_offline_local_works() -> None:
    """App starts with external discovery disabled by default and local search runs offline cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=15.0)
    at.run()
    assert at.session_state["external_discovery_enabled"] is False
    assert at.session_state["external_search_status"] == "EXTERNAL_SEARCH_NOT_ATTEMPTED"

    at.text_input[0].input("Toprak Nem Sensörü")
    at.text_area[0].input("Sulama suyu israfı")
    at.text_area[1].input("Otomatik vana kontrolü")
    at.text_area[2].input("Kapasitif sensör, Mikrodenetleyici")
    at.text_area[3].input("Ölç, kıyasla, vanayı aç")
    at.button[0].click().run()

    corpus_select = [sb for sb in at.selectbox if "Korpus Sürümü" in sb.label][0]
    corpus_select.select("BASELINE_V1").run()
    search_input = [ti for ti in at.text_input if "Arama Sorgusu" in ti.label][0]
    search_input.input("soil moisture sensor")
    search_btn = [b for b in at.button if "Patent Ara" in b.label][0]
    search_btn.click().run(timeout=15.0)

    assert len(at.session_state["search_results"]) == 5
    assert at.session_state["external_results"] == []
    assert at.session_state["coverage_report"]["external_search_status"] == "EXTERNAL_SEARCH_NOT_ATTEMPTED"


def test_coverage_zero_match_prohibits_novelty_claim() -> None:
    cov = generate_coverage_report(
        query_text="unmatched quantum irrigation hyperdrive",
        total_matching=0,
        returned_count=0,
    )
    d = cov.to_dict()
    assert any("ZERO_MATCHES_NOT_NOVELTY" in lim for lim in d["scope_limitations"])
    assert "does NOT replace official patent office examination" in d["legal_disclaimer"]
    assert "yenilik" in d["legal_disclaimer"]
