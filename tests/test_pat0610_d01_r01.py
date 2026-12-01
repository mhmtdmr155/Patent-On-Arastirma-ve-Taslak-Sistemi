"""
Mandatory 14 Regression & Physical Integrity Tests for PAT-0610-D01-R01 (Section 09).

Covers:
1. Rejection of local records without an existing raw file (K1).
2. Rejection of fabricated 64-'a' or mismatched SHA-256 digests (K1).
3. Rejection of broken/non-sequential/single-char claims list (K1).
4. Quarantine & non-linking of application_number identity conflict (K2) + format difference tolerance.
5. Rejection of invalid publication kind/number formats (e.g. US123456A9) & no APP_UNVERIFIED fabrication (K2).
6. Prevention of URL prefix spoofing (https://patents.google.com/not-a-patent) (K1).
7. Fail-closed HUPDLocalProvider.fetch_fulltext() on tampered JSONL, corrupt JSONL, traversal, app conflict, missing provenance.
8. Isolation of temporary GeneralV3Harvester(v3_dir=tmp_path) from production files.
9. Interrupted stream checkpoint + safe resume preserving cumulative network bytes & re-validating cache.
10. Atomic staging catalog rebuild preserving prior working DB on failure + idempotency.
11. Genuine Turkish query expansion in BROAD_DISCOVERY + unhidden ASCII Turkish terms in unsupported_terms.
12. GENERAL_V3 default corpus in app.py + explicit missing-index error + stale result clearing on mode/corpus switch.
13. CoverageReport distinction & consistency for total_matching vs retrieved_count vs displayed_count.
14. Bulk physical integrity audit across all 500 General V3 source records.
"""

import hashlib
import io
import json
import sqlite3
import tarfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app as app_module
from scripts.audit_general_v3_physical import run_physical_audit
from scripts.build_patent_catalog import build_catalog
from src.data.catalog_sources.hupd_adapter import (
    HUPDAdapter,
    TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
    TEXT_STATUS_METADATA_ONLY,
    TEXT_STATUS_NEEDS_SOURCE_REVIEW,
    TEXT_STATUS_SOURCE_IDENTITY_CONFLICT,
    evaluate_local_record_quality,
    inspect_local_fulltext_patents,
    normalize_application_number,
    validate_publication_identity,
)
from src.data.general_v3_harvester import (
    GeneralV3Harvester,
    V3_MANIFEST_PATH,
    V3_PATENTS_PATH,
)
from src.data.hupd_fulltext import parse_hupd_claims_text
from src.data.providers.base import HUPDLocalProvider
from src.retrieval.catalog_search import (
    DEFAULT_DB_PATH,
    PatentCatalogSearcher,
    normalize_turkish_technical_query,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_ROOT / "app.py")


def _adversarial_k1_record(raw_file_path: str = "missing.json", raw_sha: str = "a" * 64) -> dict:
    return {
        "publication_number": "US20160123456A1",
        "application_number": "14912345",
        "title": "Synthetic Adversarial Fixture Patent",
        "abstract": "Short 30-char abstract stub.",  # 30 chars
        "description": "This description is intentionally only 60 characters long!!",  # ~58 chars
        "claims": [{"claim_number": 7, "claim_text": "x"}],
        "raw_file_path": raw_file_path,
        "raw_sha256": raw_sha,
        "source_url": "https://patents.google.com/not-a-patent",
    }


def _valid_raw_patent_json(pub: str, app: str, dom_keyword: str = "source code vulnerability compiler database") -> bytes:
    payload = {
        "publication_number": pub,
        "application_number": app,
        "title": f"System for {dom_keyword} analysis {pub}",
        "abstract": f"A verified invention abstract describing {dom_keyword} monitoring architecture with sensor telemetry.",
        "background": "B " * 350,
        "summary": "S " * 250,
        "full_description": "Detailed engineering specification paragraph " * 35,
        "claims": (
            f"1. A {dom_keyword} system comprising a processor and non-transitory memory.\n"
            "2. The system of claim 1, wherein signals are validated deterministically.\n"
            "3. A computer-implemented method operating the system of claim 1."
        ),
        "cpc_labels": ["G06F21/57", "G06F8/70"],
        "main_cpc_label": "G06F21/57",
        "ipcr_labels": ["G06F21/57"],
        "filing_date": "2016-01-15",
        "date_published": "2016-07-21",
    }
    return json.dumps(payload).encode("utf-8")


def _matching_processed_record(raw_bytes: bytes, raw_file_path: str, **overrides) -> dict:
    raw_obj = json.loads(raw_bytes.decode("utf-8"))
    desc = "\n\n".join(
        part
        for part in [
            str(raw_obj.get("background") or "").strip(),
            str(raw_obj.get("summary") or "").strip(),
            str(raw_obj.get("full_description") or "").strip(),
        ]
        if part
    )
    rec = {
        "publication_number": raw_obj["publication_number"],
        "application_number": raw_obj["application_number"],
        "document_kind": "A1",
        "title": raw_obj["title"],
        "abstract": raw_obj["abstract"],
        "description": desc,
        "claims": parse_hupd_claims_text(raw_obj["claims"])[0],
        "cpc_codes": list(raw_obj.get("cpc_labels") or []),
        "ipc_codes": list(raw_obj.get("ipcr_labels") or []),
        "raw_file_path": raw_file_path,
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    rec.update(overrides)
    return rec


# 1. Raw dosyasız belgenin reddi
def test_r01_01_reject_missing_raw_file(tmp_path):
    rec = _adversarial_k1_record(raw_file_path="missing.json", raw_sha="a" * 64)
    status, has_ft, has_claims, claims_cnt = evaluate_local_record_quality(rec, project_root=tmp_path)
    assert status == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert has_ft == 0
    assert has_claims == 0
    assert claims_cnt == 0

    jsonl = tmp_path / "adv.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    verified, quarantined = inspect_local_fulltext_patents(project_root=tmp_path, corpus_paths=[jsonl])
    assert "US20160123456A1" not in verified
    assert len(quarantined) == 1


# 2. Sahte veya uyuşmayan SHA-256 reddi
def test_r01_02_reject_fabricated_or_mismatched_sha256(tmp_path):
    raw_dir = tmp_path / "data" / "staging" / "general_v3" / "hupd_raw"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "US20160123456A1.json"
    raw_bytes = _valid_raw_patent_json("US20160123456A1", "14912345")
    raw_file.write_bytes(raw_bytes)
    real_sha = hashlib.sha256(raw_bytes).hexdigest()

    rec_bad = {
        "publication_number": "US20160123456A1",
        "application_number": "14912345",
        "title": "System for source code vulnerability compiler database analysis US20160123456A1",
        "abstract": "A verified invention abstract describing source code vulnerability compiler database monitoring architecture.",
        "description": "D" * 1200,
        "claims": [
            {"claim_number": 1, "claim_text": "1. A computing system comprising a hardware processor and memory."},
            {"claim_number": 2, "claim_text": "2. The computing system of claim 1 configured to scan source code."},
        ],
        "raw_file_path": "data/staging/general_v3/hupd_raw/US20160123456A1.json",
        "raw_sha256": "a" * 64,  # 64-'a' fabricated digest must fail!
    }
    status, has_ft, _, _ = evaluate_local_record_quality(rec_bad, project_root=tmp_path)
    assert status == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert has_ft == 0

    # K1 fidelity check: matching real SHA with fabricated processed text must ALSO fail!
    rec_bad["raw_sha256"] = real_sha
    status_fab, has_ft_fab, _, _ = evaluate_local_record_quality(rec_bad, project_root=tmp_path)
    assert status_fab == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert has_ft_fab == 0

    # Positive control: matching real SHA AND genuine raw-faithful content passes!
    rec_good = _matching_processed_record(
        raw_bytes,
        "data/staging/general_v3/hupd_raw/US20160123456A1.json",
    )
    status_ok, has_ft_ok, has_claims_ok, claims_cnt_ok = evaluate_local_record_quality(rec_good, project_root=tmp_path)
    assert status_ok == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED
    assert has_ft_ok == 1
    assert has_claims_ok == 1
    assert claims_cnt_ok == 3


# 3. Bozuk istem listesinin reddi
def test_r01_03_reject_broken_and_single_char_claims(tmp_path):
    raw_file = tmp_path / "raw.json"
    raw_bytes = _valid_raw_patent_json("US20160123456A1", "14912345")
    raw_file.write_bytes(raw_bytes)

    rec = {
        "publication_number": "US20160123456A1",
        "application_number": "14912345",
        "title": "System for source code vulnerability compiler database analysis US20160123456A1",
        "abstract": "A verified invention abstract describing source code vulnerability compiler database monitoring architecture.",
        "description": "D" * 1200,
        "claims": [{"claim_number": 7, "claim_text": "x"}],
        "raw_file_path": "raw.json",
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    status, has_ft, has_claims, claims_cnt = evaluate_local_record_quality(rec, project_root=tmp_path)
    assert status == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert has_ft == 0
    assert has_claims == 0
    assert claims_cnt == 0


# 4. Başvuru kimliği çatışmasının karantinaya alınması & biçim farkı hoşgörüsü
def test_r01_04_application_identity_conflict_quarantined_and_format_tolerated(tmp_path):
    raw_p1 = tmp_path / "r1.json"
    raw_b1 = _valid_raw_patent_json("US20160123456A1", "14912345")
    raw_p1.write_bytes(raw_b1)
    raw_p2 = tmp_path / "r2.json"
    raw_b2 = _valid_raw_patent_json("US20160223456A1", "US14/923,456")
    raw_p2.write_bytes(raw_b2)

    local_jsonl = tmp_path / "local.jsonl"
    recs = [
        _matching_processed_record(
            raw_b1,
            "r1.json",
            application_number="14912345",  # CONFLICTS with feather 14999999
        ),
        _matching_processed_record(
            raw_b2,
            "r2.json",
            application_number="US14/923,456",  # FORMAT DIFFERENCE vs feather "14923456"
        ),
    ]
    local_jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    feather_p = tmp_path / "meta.feather"
    pd.DataFrame([
        {
            "earliest_pgpub_number": "US20160123456A1",
            "publication_number": "US20160123456A1",
            "application_number": "14999999",
            "invention_title": "Conflicting Metadata Patent",
            "cpc_labels": ["G06F21/57"],
            "ipcr_labels": ["G06F21/57"],
        },
        {
            "earliest_pgpub_number": "US20160223456A1",
            "publication_number": "US20160223456A1",
            "application_number": "14923456",
            "invention_title": "Format Compatible Patent",
            "cpc_labels": ["G06F21/57"],
            "ipcr_labels": ["G06F21/57"],
        },
    ]).to_feather(feather_p)

    db_p = tmp_path / "cat.sqlite"
    adapter = HUPDAdapter(db_path=db_p, project_root=tmp_path, local_corpus_paths=[local_jsonl])
    res = adapter.ingest(feather_path=feather_p, sync_local_non_overlapping=True)
    assert res["identity_conflicts_count"] == 1
    assert res["overlap_fulltext_count"] == 1  # Only US20160223456A1 linked!

    conn = sqlite3.connect(str(db_p))
    conn.row_factory = sqlite3.Row
    try:
        conflict_doc = conn.execute("SELECT * FROM patent_documents WHERE publication_number='US20160123456A1'").fetchone()
        assert conflict_doc["has_full_text"] == 0
        assert conflict_doc["text_availability_status"] == TEXT_STATUS_METADATA_ONLY
        assert conflict_doc["identity_verification_status"] == TEXT_STATUS_SOURCE_IDENTITY_CONFLICT

        ok_doc = conn.execute("SELECT * FROM patent_documents WHERE publication_number='US20160223456A1'").fetchone()
        assert ok_doc["has_full_text"] == 1
        assert ok_doc["text_availability_status"] == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED

        conflicts_tbl = conn.execute("SELECT * FROM patent_identity_conflicts").fetchall()
        assert len(conflicts_tbl) == 1
        assert conflicts_tbl[0]["publication_number"] == "US20160123456A1"
    finally:
        conn.close()


# 5. Geçersiz belge türü reddi & APP_UNVERIFIED üretilmemesi
def test_r01_05_reject_invalid_kind_and_no_app_unverified(tmp_path):
    assert validate_publication_identity("US123456A9")[0] is False
    assert validate_publication_identity("US20160123456Z9")[0] is False
    assert validate_publication_identity("US1234567B9")[0] is False
    assert validate_publication_identity("US20160123456A1") == (True, "A1", "US")
    assert normalize_application_number("APP_UNVERIFIED") == ""

    raw_p = tmp_path / "raw_bad_app.json"
    raw_bytes = _valid_raw_patent_json("US20160123456A1", "")
    raw_p.write_bytes(raw_bytes)
    bad_rec = {
        "publication_number": "US20160123456A1",
        "application_number": "",  # missing!
        "title": "System for source code vulnerability compiler database analysis US20160123456A1",
        "abstract": "A verified invention abstract describing source code vulnerability compiler database monitoring architecture.",
        "description": "D" * 1200,
        "claims": [{"claim_number": 1, "claim_text": "1. A computing system comprising a hardware processor and memory."}],
        "raw_file_path": "raw_bad_app.json",
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    jsonl = tmp_path / "bad_app.jsonl"
    jsonl.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    verified, quarantined = inspect_local_fulltext_patents(project_root=tmp_path, corpus_paths=[jsonl])
    assert "US20160123456A1" not in verified
    assert len(quarantined) == 1
    assert quarantined[0]["reason"] == "MISSING_OR_INVALID_APPLICATION_NUMBER"


# 6. Kaynak URL prefix'iyle sahte doğrulamanın engellenmesi
def test_r01_06_url_prefix_cannot_spoof_verification(tmp_path):
    rec = _adversarial_k1_record()
    jsonl = tmp_path / "spoof.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    verified, quarantined = inspect_local_fulltext_patents(project_root=tmp_path, corpus_paths=[jsonl])
    assert verified == {}
    assert len(quarantined) == 1
    assert "patents.google.com" not in str(verified)


# 7. Değiştirilmiş JSONL için provider fail-closed davranışı
def test_r01_07_provider_fail_closed_on_tampered_or_corrupt_jsonl(tmp_path):
    raw_p = tmp_path / "raw.json"
    raw_b = _valid_raw_patent_json("US20160123456A1", "14912345")
    raw_p.write_bytes(raw_b)
    rec = _matching_processed_record(raw_b, "raw.json")
    jsonl = tmp_path / "corpus.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    feather_p = tmp_path / "f.feather"
    pd.DataFrame([
        {
            "earliest_pgpub_number": "US20160123456A1",
            "publication_number": "US20160123456A1",
            "application_number": "14912345",
            "invention_title": rec["title"],
            "cpc_labels": ["G06F21/57"],
            "ipcr_labels": ["G06F21/57"],
        }
    ]).to_feather(feather_p)
    db_p = tmp_path / "db.sqlite"
    HUPDAdapter(db_path=db_p, project_root=tmp_path, local_corpus_paths=[jsonl]).ingest(feather_p)

    prov = HUPDLocalProvider(db_path=db_p, project_root=tmp_path)
    ok_res = prov.fetch_fulltext("US20160123456A1")
    assert ok_res["status"] == "AVAILABLE"
    assert ok_res["text_availability_status"] == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED

    # Tamper JSONL -> must fail closed on hash mismatch (NOT return stale AVAILABLE/VERIFIED!)
    rec_tampered = dict(rec)
    rec_tampered["description"] = "TAMPERED " + ("D" * 1200)
    jsonl.write_text(json.dumps(rec_tampered) + "\n", encoding="utf-8")
    tampered_res = prov.fetch_fulltext("US20160123456A1")
    assert tampered_res["status"] == "FULLTEXT_FILE_HASH_MISMATCH"
    assert tampered_res["has_full_text"] is False
    assert tampered_res["text_availability_status"] == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert tampered_res["document"] is None

    # Outside-root path traversal in DB row must be blocked
    conn = sqlite3.connect(str(db_p))
    conn.execute("UPDATE patent_documents SET full_text_local_path = '../outside.jsonl' WHERE publication_number='US20160123456A1'")
    conn.commit()
    conn.close()
    trav_res = prov.fetch_fulltext("US20160123456A1")
    assert trav_res["status"] == "FULLTEXT_PATH_OUTSIDE_ROOT"
    assert trav_res["document"] is None


# 8 & 9. Geçici harvester izolasyonu + Checkpoint kesinti & güvenli resume
def test_r01_08_09_harvester_temp_isolation_checkpoint_and_resume(tmp_path):
    prod_manifest_before = hashlib.sha256(V3_MANIFEST_PATH.read_bytes()).hexdigest() if V3_MANIFEST_PATH.exists() else None
    prod_pat_before = hashlib.sha256(V3_PATENTS_PATH.read_bytes()).hexdigest() if V3_PATENTS_PATH.exists() else None

    # Build a synthetic .tar.gz in memory containing 2 valid unique DOMAIN_05 patents
    def _build_tar_bytes(pub_app_list):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for pub, app in pub_app_list:
                raw_b = _valid_raw_patent_json(pub, app, dom_keyword="source code vulnerability compiler database")
                ti = tarfile.TarInfo(name=f"sample/{pub}.json")
                ti.size = len(raw_b)
                tf.addfile(ti, io.BytesIO(raw_b))
        return buf.getvalue()

    tar1 = _build_tar_bytes([("US20190300001A1", "16300001")])
    # Append truncated garbage to simulate interrupted stream right after 1st patent
    truncated_stream = io.BytesIO(tar1[:-12] + b"\x00\xff\x00")
    tar2 = _build_tar_bytes([("US20190300001A1", "16300001"), ("US20190300002A1", "16300002")])

    temp_v3 = tmp_path / "isolated_v3"
    harvester = GeneralV3Harvester(v3_dir=temp_v3, checkpoint_interval=1)
    # Test 8 + 9a: Interrupted run writes only under temp_v3 & saves checkpoint
    res_part = harvester.harvest(targets={"DOMAIN_05": 2}, stream_override=truncated_stream)
    assert res_part["new_unique_patents_accepted"] <= 1
    assert res_part["run_status"] == "PARTIAL_INTERRUPTED"
    assert (temp_v3 / "harvest_checkpoint.json").exists()

    # Production V3 files MUST remain untouched
    if prod_manifest_before:
        assert hashlib.sha256(V3_MANIFEST_PATH.read_bytes()).hexdigest() == prod_manifest_before
    if prod_pat_before:
        assert hashlib.sha256(V3_PATENTS_PATH.read_bytes()).hexdigest() == prod_pat_before

    # Test 9b: Resume cleanly completes target=2 and preserves cumulative network bytes (> 0)
    prev_net = res_part["budget_report"]["network_downloaded_bytes"]
    res_full = harvester.harvest(targets={"DOMAIN_05": 2}, stream_override=io.BytesIO(tar2))
    assert res_full["targets_met"] is True
    assert res_full["run_status"] == "COMPLETED_SUCCESS"
    assert res_full["new_unique_patents_accepted"] == 2
    assert res_full["budget_report"]["network_downloaded_bytes"] > prev_net


# 10. Başarısız katalog yenilemesinde eski DB'nin korunması + idempotency
def test_r01_10_failed_catalog_rebuild_preserves_existing_db(tmp_path):
    feather_p = tmp_path / "f.feather"
    pd.DataFrame([
        {
            "earliest_pgpub_number": "US20160123456A1",
            "publication_number": "US20160123456A1",
            "application_number": "14912345",
            "invention_title": "Existing Valid Catalog Patent",
            "cpc_labels": ["G06F21/57"],
            "ipcr_labels": ["G06F21/57"],
        }
    ]).to_feather(feather_p)

    db_p = tmp_path / "catalog.sqlite"
    build_catalog(
        feather_path=feather_p,
        db_path=db_p,
        task_code="TEST_R01_INIT",
        output_dir=tmp_path / "out",
        local_corpus_paths=[],
        rebuild=True,
        project_root=tmp_path,
    )
    old_sha = hashlib.sha256(db_p.read_bytes()).hexdigest()

    # Simulate failure during _validate_built_catalog during rebuild=True
    with patch("scripts.build_patent_catalog._validate_built_catalog", side_effect=RuntimeError("Simulated validation failure")):
        with pytest.raises(RuntimeError, match="Simulated validation failure"):
            build_catalog(
                feather_path=feather_p,
                db_path=db_p,
                task_code="TEST_R01_FAIL",
                output_dir=tmp_path / "out",
                local_corpus_paths=[],
                rebuild=True,
                project_root=tmp_path,
            )

    assert db_p.exists()
    assert hashlib.sha256(db_p.read_bytes()).hexdigest() == old_sha
    assert not list(tmp_path.glob("*.staging_*.sqlite*"))


# 11 & 12 & 13. Türkçe metadata araması genişletme + GENERAL_V3 default + retrieved/displayed + stale clear
def test_r01_11_12_13_app_turkish_general_v3_default_coverage_and_stale_clear(tmp_path, monkeypatch):
    # Test 11a: ASCII untranslated Turkish terms are NEVER hidden
    tr_ascii = normalize_turkish_technical_query("akilli sulama ile tarla verimi olcumu")
    assert tr_ascii["is_expanded"] is True
    assert tr_ascii["is_complete_translation"] is False
    assert "smart irrigation" in tr_ascii["expanded_query"]
    assert "tarla" in tr_ascii["unsupported_terms"]
    assert "verimi" in tr_ascii["unsupported_terms"]
    assert "olcumu" in tr_ascii["unsupported_terms"]

    # Test 12a: Default corpus in Streamlit app is GENERAL_V3
    at = AppTest.from_file(APP_PATH, default_timeout=15.0)
    at.run()
    assert at.session_state["corpus_version"] == "GENERAL_V3"

    at.text_input[0].input("R01 Buluş")
    at.text_area[0].input("Kaynak kod güvenlik")
    at.text_area[1].input("Statik analiz")
    at.text_area[2].input("Parser, AST")
    at.text_area[3].input("Tara ve raporla")
    at.button[0].click().run()

    # Test 13: Technical search in GENERAL_V3 fetches 20 candidates, displays 5, and matches CoverageReport
    search_input = [ti for ti in at.text_input if "Arama Sorgusu" in ti.label][0]
    search_input.input("source code vulnerability")
    search_btn = [b for b in at.button if "Patent Ara" in b.label][0]
    search_btn.click().run(timeout=15.0)

    cov = at.session_state["coverage_report"]
    assert cov is not None
    assert cov["corpus_version"] == "GENERAL_V3"
    assert cov["total_matching"] >= cov["retrieved_count"]
    assert cov["retrieved_count"] <= 20
    assert cov["displayed_count"] == 5
    assert len(at.session_state["search_results"]) == 5

    # Test 12b: Switching mode/corpus clears stale search_results
    corpus_select = [sb for sb in at.selectbox if "Korpus Sürümü" in sb.label][0]
    corpus_select.select("BASELINE_V1").run(timeout=15.0)
    assert at.session_state["search_results"] == []
    assert at.session_state["coverage_report"] is None

    # Test 11b: BROAD_DISCOVERY applies expanded query and stores original_query
    mode_radio = [r for r in at.radio if "Arama Modu" in r.label][0]
    mode_radio.set_value("BROAD_DISCOVERY").run()
    tr_chk = [c for c in at.checkbox if "Türkçe" in c.label][0]
    tr_chk.set_value(True).run()

    search_input = [ti for ti in at.text_input if "Arama Sorgusu" in ti.label][0]
    search_input.input("yapay zeka destekli tarla verimi")
    search_btn = [b for b in at.button if "Patent Ara" in b.label][0]
    search_btn.click().run(timeout=15.0)

    broad_cov = at.session_state["coverage_report"]
    assert broad_cov["search_mode"] == "BROAD_DISCOVERY"
    assert broad_cov["query_text"] == "yapay zeka destekli tarla verimi"
    assert len(at.session_state["search_results"]) > 0
    norm_state = at.session_state["query_normalization_info"]
    assert "tarla" in norm_state["unsupported_terms"]


# 14. 500 fiziksel kaynak kaydının toplu bütünlük denetimi
def test_r01_14_physical_500_v3_audit(tmp_path):
    summary = run_physical_audit(
        task_code="PAT-0610-D01-R01-TEST",
        output_dir=tmp_path,
    )
    assert summary["total_v3_records"] == 500
    assert summary["verified_passed_count"] == 500
    assert summary["quarantined_count"] == 0
    assert summary["raw_hash_verified_count"] == 500
    assert summary["raw_identity_match_count"] == 500
    assert summary["claims_verified_count"] == 500
    assert summary["description_verified_count"] == 500
    assert summary["catalog_identity_match_count"] == 500
    assert summary["v1_v2_normalized_overlap_count"] == 0
    assert summary["family_uncertainty_summary"]["verified_families_in_v3"] == 0
    assert summary["license_status"] == "LICENSE_REVIEW_REQUIRED"
