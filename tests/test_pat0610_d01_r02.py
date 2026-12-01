"""
Mandatory Adversarial & Regression Tests for PAT-0610-D01-R02 (Acceptance Criteria A-H).

Covers:
A. Real raw SHA-256 + modified claims -> rejected (NEEDS_SOURCE_REVIEW).
B. Real raw SHA-256 + modified description/abstract/title -> rejected; genuine + whitespace/NFKC diff -> passes.
C. K2 hardening: missing raw publication/application IDs, non-dict JSON, HTML substring decoy without canonical tags,
   unsupported raw extension, and path-traversal/root-escape protection.
D. audit_general_v3_physical rejects fabricated title, abstract, and document_kind mismatch.
E. audit_general_v3_physical quarantines fabricated, modified, extra, or missing passage chunks.
F. audit_general_v3_physical rejects invalid source_url/locator and missing V1/V2 reference corpora.
G. K4 BM25 strict verification: no self-minting from raw text length, quarantine exclusion, manifest-change
   cache/index invalidation, and preservation of BASELINE_V1 / MULTIDOMAIN_V2 / GENERAL_V3.
H. Section 05 SQLite WAL concurrency safety: active lock aborts cleanly without unlinking live -wal/-shm
   and preserves prior DB; clean idle WAL rebuilds cleanly via backup() + checkpoint.
"""

import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_general_v3_physical import run_physical_audit
from scripts.build_patent_catalog import build_catalog
from src.data.catalog_sources.hupd_adapter import (
    TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
    TEXT_STATUS_NEEDS_SOURCE_REVIEW,
    build_raw_sha_lookup,
    evaluate_local_record_quality,
    validate_raw_mirror,
)
from src.data.chunker import chunk_patent_record
from src.data.hupd_fulltext import HUPD_SAMPLE_URL, parse_hupd_claims_text
from src.data.schema import PatentRecord
from src.retrieval.bm25_engine import BM25SearchEngine, compute_chunks_sha256, get_corpus_state_signature


def _raw_hupd_payload(pub: str = "US20160123456A1", app: str = "14912345", kw: str = "quantum photonic waveguide") -> dict:
    return {
        "publication_number": pub,
        "application_number": app,
        "title": f"Apparatus for {kw} modulation {pub}",
        "abstract": f"An optical apparatus utilizing a {kw} architecture for high-efficiency phase control.",
        "background": "Optical waveguides are widely used in integrated photonics. " * 25,
        "summary": "The present disclosure provides a low-loss waveguide modulator. " * 20,
        "full_description": "Detailed fabrication and silicon nitride coupling embodiment description. " * 35,
        "claims": (
            f"1. A {kw} device comprising a substrate and a coupled optical resonator.\n"
            "2. The device of claim 1, wherein the optical resonator comprises silicon nitride.\n"
            "3. A method of fabricating the device of claim 1."
        ),
        "cpc_labels": ["G02B6/12", "G02F1/01"],
        "main_cpc_label": "G02B6/12",
        "ipcr_labels": ["G02B6/12"],
        "filing_date": "2016-01-10",
        "date_published": "2016-07-14",
    }


def _matching_record_from_raw(raw_bytes: bytes, raw_rel: str, **overrides) -> dict:
    raw = json.loads(raw_bytes.decode("utf-8"))
    pub = raw["publication_number"]
    app = raw["application_number"]
    desc = "\n\n".join(
        part for part in [raw.get("background", "").strip(), raw.get("summary", "").strip(), raw.get("full_description", "").strip()] if part
    )
    claims_list, _, _ = parse_hupd_claims_text(raw["claims"])
    locator = f"sample/2016/{app}.json"
    rec = {
        "publication_number": pub,
        "application_number": app,
        "document_kind": "A1",
        "title": raw["title"],
        "abstract": raw["abstract"],
        "description": desc,
        "claims": claims_list,
        "claims_count": len(claims_list),
        "cpc_codes": list(raw.get("cpc_labels") or []),
        "ipc_codes": list(raw.get("ipcr_labels") or []),
        "inventors": ["Jane Doe"],
        "assignee": "Test Photonics Inc.",
        "filing_date": raw["filing_date"],
        "publication_date": raw["date_published"],
        "primary_domain": "DOMAIN_06_TECH",
        "domain_tags": ["DOMAIN_06_TECH"],
        "source_name": "HUPD Sample Dataset (sample-jan-2016)",
        "source_url": f"{HUPD_SAMPLE_URL}#{locator}",
        "source_document_locator": locator,
        "source_evidence": f"archive_member:{locator}",
        "source_version": "sample-jan-2016",
        "raw_file_path": raw_rel,
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    rec.update(overrides)
    return rec


def _make_chunks_for_record(rec: dict) -> list[dict]:
    prec = PatentRecord(
        publication_number=rec["publication_number"],
        application_number=rec["application_number"],
        title=rec["title"],
        abstract=rec["abstract"],
        description=rec["description"],
        technical_domain=rec.get("primary_domain") or "",
        cpc_codes=rec.get("cpc_codes") or [],
        ipc_codes=rec.get("ipc_codes") or [],
        inventors=rec.get("inventors") or [],
        assignee=rec.get("assignee"),
        filing_date=rec.get("filing_date") or "",
        publication_date=rec.get("publication_date") or "",
        source_name=rec.get("source_name") or "",
        source_url=rec["source_url"],
        claims=rec.get("claims") or [],
        domain_tags=rec.get("domain_tags") or [],
    )
    return [c.to_dict() for c in chunk_patent_record(prec)]


def _setup_mini_v3_env(tmp_path: Path, pub: str = "US20160123456A1", app: str = "14912345", kw: str = "quantum photonic waveguide"):
    raw_dir = tmp_path / "data" / "staging" / "general_v3" / "hupd_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_rel = f"data/staging/general_v3/hupd_raw/{pub}.json"
    raw_bytes = json.dumps(_raw_hupd_payload(pub, app, kw)).encode("utf-8")
    (tmp_path / raw_rel).write_bytes(raw_bytes)

    rec = _matching_record_from_raw(raw_bytes, raw_rel)
    chunks = _make_chunks_for_record(rec)

    v3_patents_p = tmp_path / "data" / "staging" / "general_v3" / "general_v3_patents.jsonl"
    v3_chunks_p = tmp_path / "data" / "staging" / "general_v3" / "general_v3_chunks.jsonl"
    v3_patents_p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    v3_chunks_p.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")

    # Isolated V1 & V2 reference files so audit never falls back silently
    ref_v1 = tmp_path / "ref_v1.jsonl"
    ref_v2 = tmp_path / "ref_v2.jsonl"
    ref_v1.write_text(json.dumps({"publication_number": "US9000001B2", "application_number": "13000001"}) + "\n", encoding="utf-8")
    ref_v2.write_text(json.dumps({"publication_number": "US20160000002A1", "application_number": "14000002"}) + "\n", encoding="utf-8")

    feather_p = tmp_path / "meta.feather"
    pd.DataFrame([
        {
            "earliest_pgpub_number": pub,
            "publication_number": pub,
            "application_number": app,
            "invention_title": rec["title"],
            "cpc_labels": rec["cpc_codes"],
            "ipcr_labels": rec["ipc_codes"],
        }
    ]).to_feather(feather_p)

    db_p = tmp_path / "data" / "catalog" / "patent_catalog.sqlite"
    build_catalog(
        feather_path=feather_p,
        db_path=db_p,
        task_code="R02_TEST_INIT",
        output_dir=tmp_path / "cat_out",
        local_corpus_paths=[v3_patents_p],
        rebuild=True,
        project_root=tmp_path,
    )
    return {
        "raw_bytes": raw_bytes,
        "raw_rel": raw_rel,
        "rec": rec,
        "chunks": chunks,
        "v3_patents_p": v3_patents_p,
        "v3_chunks_p": v3_chunks_p,
        "ref_v1": ref_v1,
        "ref_v2": ref_v2,
        "feather_p": feather_p,
        "db_p": db_p,
    }


# A. Real SHA-256 + modified processed claims MUST be rejected
def test_r02_a_real_sha_with_modified_or_corrupt_claims_rejected(tmp_path):
    raw_rel = "hupd_raw/US20160123456A1.json"
    (tmp_path / "hupd_raw").mkdir(parents=True)
    raw_bytes = json.dumps(_raw_hupd_payload()).encode("utf-8")
    (tmp_path / raw_rel).write_bytes(raw_bytes)

    # 1. Modified claim text with genuine raw SHA
    rec_mod = _matching_record_from_raw(raw_bytes, raw_rel)
    rec_mod["claims"][0]["claim_text"] = "1. Completely fabricated claim text not present in raw source."
    status, has_ft, has_claims, _ = evaluate_local_record_quality(rec_mod, project_root=tmp_path)
    assert status == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert has_ft == 0
    assert has_claims == 0

    ok_raw, reason, _, _ = validate_raw_mirror(rec_mod, project_root=tmp_path)
    assert ok_raw is False
    assert "RAW_CLAIM_TEXT_MISMATCH" in reason

    # 2. Truncated claims list (count mismatch) with genuine raw SHA
    rec_short = _matching_record_from_raw(raw_bytes, raw_rel)
    rec_short["claims"] = rec_short["claims"][:2]
    ok_short, reason_short, _, _ = validate_raw_mirror(rec_short, project_root=tmp_path)
    assert ok_short is False
    assert "RAW_CLAIMS_COUNT_MISMATCH" in reason_short

    # 3. Non-sequential raw claims starting at 2 must fail raw claims parse
    bad_payload = _raw_hupd_payload()
    bad_payload["claims"] = "2. Non-sequential claim starting at two."
    bad_bytes = json.dumps(bad_payload).encode("utf-8")
    (tmp_path / raw_rel).write_bytes(bad_bytes)
    rec_nonseq = _matching_record_from_raw(raw_bytes, raw_rel, raw_sha256=hashlib.sha256(bad_bytes).hexdigest())
    rec_nonseq["claims"] = [{"claim_number": 2, "claim_text": "2. Non-sequential claim starting at two."}]
    status_ns, has_ft_ns, _, _ = evaluate_local_record_quality(rec_nonseq, project_root=tmp_path)
    assert status_ns == TEXT_STATUS_NEEDS_SOURCE_REVIEW
    assert has_ft_ns == 0


# B. Real SHA-256 + modified description/abstract/title MUST be rejected; NFKC/whitespace diffs tolerated
def test_r02_b_real_sha_with_modified_desc_abstract_title_rejected_and_ws_tolerated(tmp_path):
    raw_rel = "hupd_raw/US20160123456A1.json"
    (tmp_path / "hupd_raw").mkdir(parents=True)
    payload = _raw_hupd_payload()
    payload["title"] = "Apparatus for   quantum\u00a0photonic  waveguide modulation US20160123456A1"
    raw_bytes = json.dumps(payload).encode("utf-8")
    (tmp_path / raw_rel).write_bytes(raw_bytes)

    # Genuine processed record with normalized spaces passes
    rec_ok = _matching_record_from_raw(raw_bytes, raw_rel)
    rec_ok["title"] = "Apparatus for quantum photonic waveguide modulation US20160123456A1"
    status_ok, has_ft_ok, has_claims_ok, claims_cnt_ok = evaluate_local_record_quality(rec_ok, project_root=tmp_path)
    assert status_ok == TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED
    assert has_ft_ok == 1
    assert has_claims_ok == 1
    assert claims_cnt_ok == 3

    # Modified description with genuine raw SHA fails
    rec_bad_desc = dict(rec_ok)
    rec_bad_desc["description"] = "FABRICATED DESCRIPTION " + rec_ok["description"]
    ok_d, reason_d, _, _ = validate_raw_mirror(rec_bad_desc, project_root=tmp_path)
    assert ok_d is False
    assert reason_d == "RAW_DESCRIPTION_MISMATCH"
    assert evaluate_local_record_quality(rec_bad_desc, project_root=tmp_path)[0] == TEXT_STATUS_NEEDS_SOURCE_REVIEW

    # Modified abstract with genuine raw SHA fails
    rec_bad_abs = dict(rec_ok)
    rec_bad_abs["abstract"] = "Fabricated abstract completely unrelated to raw HUPD JSON."
    ok_a, reason_a, _, _ = validate_raw_mirror(rec_bad_abs, project_root=tmp_path)
    assert ok_a is False
    assert reason_a == "RAW_ABSTRACT_MISMATCH"

    # Modified title with genuine raw SHA fails
    rec_bad_title = dict(rec_ok)
    rec_bad_title["title"] = "Totally Different Fabricated Invention Title"
    ok_t, reason_t, _, _ = validate_raw_mirror(rec_bad_title, project_root=tmp_path)
    assert ok_t is False
    assert reason_t == "RAW_TITLE_MISMATCH"


# C. K2 hardening: missing raw IDs, non-dict JSON, HTML substring decoy, unsupported ext, root escape
def test_r02_c_k2_hardening_missing_raw_ids_html_decoy_ext_and_root_escape(tmp_path):
    (tmp_path / "raw").mkdir(parents=True)

    # 1. Missing raw publication_number/application_number (ChatGPT K2 adversarial case)
    min_raw = tmp_path / "raw" / "min.json"
    min_bytes = json.dumps({"claims": "not empty"}).encode("utf-8")
    min_raw.write_bytes(min_bytes)
    rec_min = {
        "publication_number": "US20160123456A1",
        "application_number": "14912345",
        "title": "Some Title",
        "abstract": "Some Abstract.",
        "description": "D" * 1200,
        "claims": [{"claim_number": 1, "claim_text": "1. A test claim."}],
        "raw_file_path": "raw/min.json",
        "raw_sha256": hashlib.sha256(min_bytes).hexdigest(),
    }
    ok_m, reason_m, _, _ = validate_raw_mirror(rec_min, project_root=tmp_path)
    assert ok_m is False
    assert reason_m == "MISSING_RAW_PUBLICATION_NUMBER"
    assert evaluate_local_record_quality(rec_min, project_root=tmp_path)[0] == TEXT_STATUS_NEEDS_SOURCE_REVIEW

    # 2. Non-dict JSON root must fail closed
    list_raw = tmp_path / "raw" / "list.json"
    list_bytes = json.dumps(["not", "a", "dict"]).encode("utf-8")
    list_raw.write_bytes(list_bytes)
    rec_list = dict(rec_min, raw_file_path="raw/list.json", raw_sha256=hashlib.sha256(list_bytes).hexdigest())
    ok_l, reason_l, _, _ = validate_raw_mirror(rec_list, project_root=tmp_path)
    assert ok_l is False
    assert reason_l == "INVALID_RAW_JSON_ROOT_TYPE"

    # 3. HTML substring-only decoy (mentions pub & app in <p> without canonical patent tags) must fail!
    decoy_html = tmp_path / "raw" / "decoy.html"
    decoy_bytes = b"<html><body><p>US20160123456A1 and 14912345 decoy substring only</p></body></html>"
    decoy_html.write_bytes(decoy_bytes)
    rec_html = dict(
        rec_min,
        title="Legitimate Waveguide Patent",
        abstract="Waveguide abstract text present here.",
        description=("Waveguide description body text. " * 45),
        raw_file_path="raw/decoy.html",
        raw_sha256=hashlib.sha256(decoy_bytes).hexdigest(),
    )
    ok_hd, reason_hd, _, _ = validate_raw_mirror(rec_html, project_root=tmp_path)
    assert ok_hd is False
    assert reason_hd == "RAW_HTML_CANONICAL_PUB_MISMATCH:US20160123456A1"

    # 3b. Genuine canonical Google Patents-style HTML passes
    valid_html = tmp_path / "raw" / "US20160123456A1.html"
    valid_html_bytes = (
        "<html><head>"
        '<meta name="citation_patent_number" content="US20160123456A1">'
        '<meta name="DC.title" content="Legitimate Waveguide Patent">'
        "</head><body>"
        '<dd itemprop="publicationNumber">US20160123456A1</dd>'
        '<dd itemprop="applicationNumber">14912345</dd>'
        '<h1 itemprop="patentTitle">Legitimate Waveguide Patent</h1>'
        '<section itemprop="abstract">Waveguide abstract text present here.</section>'
        f'<section itemprop="description">{rec_html["description"]}</section>'
        '<section itemprop="claims">1. A test claim.</section>'
        "</body></html>"
    ).encode("utf-8")
    valid_html.write_bytes(valid_html_bytes)
    rec_html_ok = dict(rec_html, raw_file_path="raw/US20160123456A1.html", raw_sha256=hashlib.sha256(valid_html_bytes).hexdigest())
    ok_hv, reason_hv, _, _ = validate_raw_mirror(rec_html_ok, project_root=tmp_path)
    assert ok_hv is True, reason_hv

    # 4. Unsupported extension (.txt) rejected even with real SHA
    txt_raw = tmp_path / "raw" / "bad.txt"
    txt_bytes = json.dumps(_raw_hupd_payload()).encode("utf-8")
    txt_raw.write_bytes(txt_bytes)
    rec_txt = dict(rec_min, raw_file_path="raw/bad.txt", raw_sha256=hashlib.sha256(txt_bytes).hexdigest())
    ok_txt, reason_txt, _, _ = validate_raw_mirror(rec_txt, project_root=tmp_path)
    assert ok_txt is False
    assert reason_txt == "UNSUPPORTED_RAW_EXTENSION:.txt"

    # 5. build_raw_sha_lookup ignores unsupported extensions and validate_raw_mirror blocks root-escape
    (tmp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)
    outside = tmp_path.parent / "outside_escape_test.json"
    outside.write_text(json.dumps(_raw_hupd_payload("US20160999999A1", "14999999")), encoding="utf-8")
    (tmp_path / "data" / "raw" / "ignored.txt").write_bytes(txt_bytes)
    lookup = build_raw_sha_lookup(tmp_path)
    assert not any(p.suffix == ".txt" for p in lookup.values())

    rec_escape = dict(
        rec_min,
        publication_number="US20160999999A1",
        application_number="14999999",
        raw_file_path="../outside_escape_test.json",
        raw_sha256=hashlib.sha256(outside.read_bytes()).hexdigest(),
    )
    ok_esc, reason_esc, _, _ = validate_raw_mirror(rec_escape, project_root=tmp_path)
    assert ok_esc is False
    assert reason_esc == "RAW_PATH_OUTSIDE_PROJECT_ROOT"


# D, E, F. Physical audit rejects fabricated metadata/kind (D), chunks (E), locator & missing refs (F)
def test_r02_d_e_f_physical_audit_rejects_metadata_chunks_locator_and_missing_refs(tmp_path):
    env = _setup_mini_v3_env(tmp_path)

    # Positive control passes cleanly
    summary_ok = run_physical_audit(
        v3_patents_path=env["v3_patents_p"],
        v3_chunks_path=env["v3_chunks_p"],
        db_path=env["db_p"],
        output_dir=tmp_path / "audit_ok",
        task_code="R02_OK",
        project_root=tmp_path,
        reference_paths=[env["ref_v1"], env["ref_v2"]],
        require_reference_corpora=True,
    )
    assert summary_ok["total_v3_records"] == 1
    assert summary_ok["verified_passed_count"] == 1
    assert summary_ok["quarantined_count"] == 0
    assert summary_ok["chunks_verified_patents_count"] == 1

    # D1. Fabricated title + abstract -> quarantined with RAW_TITLE_MISMATCH!
    bad_title_rec = dict(env["rec"], title="Fabricated Title Not In Raw", abstract="Fabricated Abstract")
    env["v3_patents_p"].write_text(json.dumps(bad_title_rec) + "\n", encoding="utf-8")
    summary_d1 = run_physical_audit(
        v3_patents_path=env["v3_patents_p"],
        v3_chunks_path=env["v3_chunks_p"],
        db_path=env["db_p"],
        output_dir=tmp_path / "audit_d1",
        task_code="R02_D1",
        project_root=tmp_path,
        reference_paths=[env["ref_v1"], env["ref_v2"]],
        require_reference_corpora=True,
    )
    assert summary_d1["verified_passed_count"] == 0
    assert summary_d1["quarantined_count"] == 1
    assert "RAW_TITLE_MISMATCH" in str(summary_d1["quarantined_records"])

    # D2. Mismatched document_kind="B2" on A1 publication -> quarantined with DOCUMENT_KIND_MISMATCH!
    bad_kind_rec = dict(env["rec"], document_kind="B2")
    env["v3_patents_p"].write_text(json.dumps(bad_kind_rec) + "\n", encoding="utf-8")
    summary_d2 = run_physical_audit(
        v3_patents_path=env["v3_patents_p"],
        v3_chunks_path=env["v3_chunks_p"],
        db_path=env["db_p"],
        output_dir=tmp_path / "audit_d2",
        task_code="R02_D2",
        project_root=tmp_path,
        reference_paths=[env["ref_v1"], env["ref_v2"]],
        require_reference_corpora=True,
    )
    assert summary_d2["verified_passed_count"] == 0
    assert summary_d2["quarantined_count"] == 1
    assert "DOCUMENT_KIND_MISMATCH" in str(summary_d2["quarantined_records"])

    # Restore valid patents JSONL before E
    env["v3_patents_p"].write_text(json.dumps(env["rec"]) + "\n", encoding="utf-8")

    # E1. Fabricated/tampered chunk passage -> quarantined!
    bad_chunks = list(env["chunks"])
    bad_chunks[0] = dict(bad_chunks[0], text="FABRICATED EVIDENCE NEVER IN SOURCE")
    env["v3_chunks_p"].write_text("\n".join(json.dumps(c) for c in bad_chunks) + "\n", encoding="utf-8")
    summary_e = run_physical_audit(
        v3_patents_path=env["v3_patents_p"],
        v3_chunks_path=env["v3_chunks_p"],
        db_path=env["db_p"],
        output_dir=tmp_path / "audit_e",
        task_code="R02_E",
        project_root=tmp_path,
        reference_paths=[env["ref_v1"], env["ref_v2"]],
        require_reference_corpora=True,
    )
    assert summary_e["verified_passed_count"] == 0
    assert summary_e["quarantined_count"] == 1
    assert summary_e["chunks_verified_patents_count"] == 0
    assert "CHUNK_MISMATCH" in str(summary_e["quarantined_records"])

    # E2. Extra/fabricated chunk_id (publication_number + "_FAKE") -> quarantined!
    extra_chunks = list(env["chunks"]) + [
        dict(env["chunks"][0], chunk_id=env["rec"]["publication_number"] + "_FAKE", text="FABRICATED EXTRA CHUNK")
    ]
    env["v3_chunks_p"].write_text("\n".join(json.dumps(c) for c in extra_chunks) + "\n", encoding="utf-8")
    summary_e2 = run_physical_audit(
        v3_patents_path=env["v3_patents_p"],
        v3_chunks_path=env["v3_chunks_p"],
        db_path=env["db_p"],
        output_dir=tmp_path / "audit_e2",
        task_code="R02_E2",
        project_root=tmp_path,
        reference_paths=[env["ref_v1"], env["ref_v2"]],
        require_reference_corpora=True,
    )
    assert summary_e2["verified_passed_count"] == 0
    assert summary_e2["quarantined_count"] == 1
    assert "CHUNK_COUNT_MISMATCH" in str(summary_e2["quarantined_records"])

    # F1. Invalid source_url / locator rejected
    env["v3_chunks_p"].write_text("\n".join(json.dumps(c) for c in env["chunks"]) + "\n", encoding="utf-8")
    bad_loc_rec = dict(env["rec"], source_url="https://invalid.example#made-up-locator")
    env["v3_patents_p"].write_text(json.dumps(bad_loc_rec) + "\n", encoding="utf-8")
    summary_f = run_physical_audit(
        v3_patents_path=env["v3_patents_p"],
        v3_chunks_path=env["v3_chunks_p"],
        db_path=env["db_p"],
        output_dir=tmp_path / "audit_f",
        task_code="R02_F",
        project_root=tmp_path,
        reference_paths=[env["ref_v1"], env["ref_v2"]],
        require_reference_corpora=True,
    )
    assert summary_f["verified_passed_count"] == 0
    assert summary_f["quarantined_count"] == 1
    assert "INVALID_SOURCE_LOCATOR_OR_URL" in str(summary_f["quarantined_records"])

    # F2. Missing V1/V2 reference corpora must fail closed when require_reference_corpora=True
    with pytest.raises(FileNotFoundError, match="missing"):
        run_physical_audit(
            v3_patents_path=env["v3_patents_p"],
            v3_chunks_path=env["v3_chunks_p"],
            db_path=env["db_p"],
            output_dir=tmp_path / "audit_f2",
            task_code="R02_F2",
            project_root=tmp_path,
            reference_paths=[tmp_path / "nonexistent_ref.jsonl"],
            require_reference_corpora=True,
        )


# G. K4: BM25 never self-mints verification, excludes quarantined patents, invalidates on manifest update,
# and preserves BASELINE_V1 / MULTIDOMAIN_V2 / GENERAL_V3.
def test_r02_g_k4_bm25_verification_quarantine_exclusion_and_cache_invalidation(tmp_path):
    # 1. Unbacked JSONL without verification manifest -> NEVER self-mints CLAIMS_AND_DESCRIPTION_VERIFIED
    pat_ok = {
        "publication_number": "US20160199999A1",
        "application_number": "14999999",
        "title": "Photonic Waveguide Sensor Array",
        "abstract": "Waveguide sensor array abstract.",
        "description": "Photonic waveguide coupling optical resonator description. " * 25,
        "claims": [{"claim_number": 1, "claim_text": "1. A photonic waveguide optical sensor array."}],
        "source_name": "Test Unbacked Source",
        "source_url": f"{HUPD_SAMPLE_URL}#data/2016/14999999.json",
    }
    pat_q = {
        "publication_number": "US20160188888A1",
        "application_number": "14888888",
        "title": "Quarantined Waveguide Decoy",
        "abstract": "Quarantined photonic waveguide decoy.",
        "description": "Quarantined photonic waveguide optical resonator decoy description. " * 25,
        "claims": [{"claim_number": 1, "claim_text": "1. A quarantined photonic waveguide decoy."}],
        "source_name": "Test Quarantined Source",
        "source_url": f"{HUPD_SAMPLE_URL}#data/2016/14888888.json",
    }
    chunks_ok = _make_chunks_for_record(pat_ok)
    chunks_q = _make_chunks_for_record(pat_q)
    chunks_all = chunks_ok + chunks_q
    pat_p = tmp_path / "patents.jsonl"
    chk_p = tmp_path / "chunks.jsonl"
    pat_ok_line = json.dumps(pat_ok)
    pat_q_line = json.dumps(pat_q)
    pat_p.write_text("\n".join([pat_ok_line, pat_q_line]) + "\n", encoding="utf-8")
    chk_p.write_text("\n".join(json.dumps(c) for c in chunks_all) + "\n", encoding="utf-8")

    rec_hash_ok = hashlib.sha256(pat_ok_line.strip().encode("utf-8")).hexdigest().lower()
    rec_hash_q = hashlib.sha256(pat_q_line.strip().encode("utf-8")).hexdigest().lower()
    chk_hash_ok = compute_chunks_sha256(chunks_ok)
    chk_hash_q = compute_chunks_sha256(chunks_q)

    unbacked_engine = BM25SearchEngine(chunks_path=chk_p, patents_path=pat_p)
    unbacked_res, unbacked_cov = unbacked_engine.search_with_coverage("photonic waveguide resonator", top_k_patents=10)
    assert len(unbacked_res) == 2
    for r in unbacked_res:
        assert r.source_verification_status == "UNVERIFIED_UNBACKED_SOURCE"
        assert r.text_availability_status == "UNVERIFIED_LOCAL_TEXT"
        assert r.text_presence_status == "CLAIMS_AND_DESCRIPTION_PRESENT"
        assert r.rag_evidence_eligible is False
    assert unbacked_cov.claims_and_description_verified_count == 0
    assert unbacked_cov.description_only_count == 0

    # 2. Manifest-backed engine with real record_hash & chunks_sha256 excludes QUARANTINED and verifies PASSED
    manifest_p = tmp_path / "audit_manifest.csv"
    manifest_fields = [
        "publication_number",
        "raw_hash_verified",
        "chunks_validation_status",
        "record_hash",
        "chunks_sha256",
        "final_validation_status",
        "text_availability_status",
    ]
    with open(manifest_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=manifest_fields)
        w.writeheader()
        w.writerow({
            "publication_number": "US20160199999A1",
            "raw_hash_verified": "true",
            "chunks_validation_status": "VERIFIED",
            "record_hash": rec_hash_ok,
            "chunks_sha256": chk_hash_ok,
            "final_validation_status": "PASSED",
            "text_availability_status": "CLAIMS_AND_DESCRIPTION_VERIFIED",
        })
        w.writerow({
            "publication_number": "US20160188888A1",
            "raw_hash_verified": "false",
            "chunks_validation_status": "FAILED",
            "record_hash": rec_hash_q,
            "chunks_sha256": chk_hash_q,
            "final_validation_status": "QUARANTINED:RAW_HASH_MISMATCH",
            "text_availability_status": "NEEDS_SOURCE_REVIEW",
        })

    backed_engine = BM25SearchEngine(chunks_path=chk_p, patents_path=pat_p, verification_manifest_path=manifest_p)
    assert backed_engine.excluded_quarantined_chunks_count > 0
    res_b, cov_b = backed_engine.search_with_coverage("photonic waveguide resonator", top_k_patents=10)
    pubs_b = [r.publication_number for r in res_b]
    assert "US20160199999A1" in pubs_b
    assert "US20160188888A1" not in pubs_b
    assert res_b[0].source_verification_status == "MANIFEST_AND_RAW_VERIFIED"
    assert res_b[0].text_availability_status == "CLAIMS_AND_DESCRIPTION_VERIFIED"
    assert res_b[0].rag_evidence_eligible is True
    assert cov_b.total_local_fulltext_corpus_size == 1
    assert cov_b.claims_and_description_verified_count == 1

    # 3. Updating verification manifest auto-invalidates and excludes newly quarantined publication
    with open(manifest_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=manifest_fields)
        w.writeheader()
        w.writerow({
            "publication_number": "US20160199999A1",
            "raw_hash_verified": "false",
            "chunks_validation_status": "FAILED",
            "record_hash": rec_hash_ok,
            "chunks_sha256": chk_hash_ok,
            "final_validation_status": "QUARANTINED:TEST_REVOKED",
            "text_availability_status": "NEEDS_SOURCE_REVIEW",
        })
        w.writerow({
            "publication_number": "US20160188888A1",
            "raw_hash_verified": "true",
            "chunks_validation_status": "VERIFIED",
            "record_hash": rec_hash_q,
            "chunks_sha256": chk_hash_q,
            "final_validation_status": "PASSED",
            "text_availability_status": "CLAIMS_AND_DESCRIPTION_VERIFIED",
        })

    res_reloaded = backed_engine.search("photonic waveguide resonator", top_k_patents=10)
    pubs_reloaded = [r.publication_number for r in res_reloaded]
    assert pubs_reloaded == ["US20160188888A1"]
    assert res_reloaded[0].rag_evidence_eligible is True

    # 4. Real production corpus versions (BASELINE_V1, MULTIDOMAIN_V2, GENERAL_V3) preserve verified statuses
    sig_v3 = get_corpus_state_signature("GENERAL_V3")
    assert len(sig_v3) == 6

    v1_eng = BM25SearchEngine.from_corpus_version("BASELINE_V1")
    v1_res, v1_cov = v1_eng.search_with_coverage("soil moisture irrigation sensor", top_k_patents=5)
    assert len(v1_res) > 0
    assert v1_res[0].source_verification_status == "LOCAL_HTML_SNIPPET_VERIFIED_ONLY"
    assert v1_res[0].text_availability_status == "HTML_SNIPPET_VERIFIED_ONLY"
    assert v1_res[0].rag_evidence_eligible is False
    assert v1_cov.html_snippet_only_count == 34
    assert v1_cov.rag_evidence_eligible_count == 0
    assert v1_cov.claims_and_description_verified_count == 0

    v2_eng = BM25SearchEngine.from_corpus_version("MULTIDOMAIN_V2")
    v2_res, v2_cov = v2_eng.search_with_coverage("soil moisture irrigation sensor", top_k_patents=5)
    assert len(v2_res) > 0
    assert v2_cov.total_local_fulltext_corpus_size == 109
    assert v2_cov.claims_and_description_verified_count == 60
    assert v2_cov.html_snippet_only_count == 49
    assert v2_cov.rag_evidence_eligible_count == 60

    v3_eng = BM25SearchEngine.from_corpus_version("GENERAL_V3")
    v3_res, v3_cov = v3_eng.search_with_coverage("source code vulnerability compiler", top_k_patents=5)
    assert len(v3_res) > 0
    assert v3_res[0].source_verification_status == "MANIFEST_AND_RAW_VERIFIED"
    assert v3_res[0].text_availability_status == "CLAIMS_AND_DESCRIPTION_VERIFIED"
    assert v3_res[0].rag_evidence_eligible is True
    assert v3_cov.claims_and_description_verified_count == 560
    assert v3_cov.html_snippet_only_count == 49
    assert v3_cov.description_only_count == 0
    assert v3_cov.rag_evidence_eligible_count == 560


# H. Section 05 SQLite WAL concurrency safety & clean backup rebuild
def test_r02_h_sqlite_wal_concurrency_aborts_safely_and_clean_wal_rebuilds(tmp_path):
    feather_p = tmp_path / "f.feather"
    pd.DataFrame([
        {
            "earliest_pgpub_number": "US20160123456A1",
            "publication_number": "US20160123456A1",
            "application_number": "14912345",
            "invention_title": "Original Intact Patent Record",
            "cpc_labels": ["G06F21/57"],
            "ipcr_labels": ["G06F21/57"],
        }
    ]).to_feather(feather_p)

    db_p = tmp_path / "cat.sqlite"
    build_catalog(
        feather_path=feather_p,
        db_path=db_p,
        task_code="WAL_INIT",
        output_dir=tmp_path / "out",
        local_corpus_paths=[],
        rebuild=True,
        project_root=tmp_path,
    )

    # Activate WAL mode and hold an active uncommitted EXCLUSIVE/write lock while -wal/-shm exist
    holder = sqlite3.connect(str(db_p), isolation_level=None)
    holder.execute("PRAGMA journal_mode=WAL")
    holder.execute("BEGIN IMMEDIATE")
    holder.execute(
        "UPDATE patent_documents SET title = 'IN_FLIGHT_WAL_TITLE' WHERE publication_number = 'US20160123456A1'"
    )
    wal_p = Path(f"{db_p}-wal")
    shm_p = Path(f"{db_p}-shm")
    assert wal_p.exists() or shm_p.exists()

    # Rebuild attempt while locked MUST abort cleanly and MUST NOT unlink live -wal/-shm
    with pytest.raises(RuntimeError, match="locked|busy|exclusive|WAL"):
        build_catalog(
            feather_path=feather_p,
            db_path=db_p,
            task_code="WAL_LOCKED",
            output_dir=tmp_path / "out",
            local_corpus_paths=[],
            rebuild=True,
            project_root=tmp_path,
            lock_timeout_seconds=0.1,
        )

    assert wal_p.exists() or shm_p.exists()
    holder.execute("ROLLBACK")
    holder.close()

    # Prior committed DB intact!
    verify_conn = sqlite3.connect(str(db_p))
    assert verify_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    row = verify_conn.execute("SELECT title FROM patent_documents WHERE publication_number='US20160123456A1'").fetchone()
    assert row[0] == "Original Intact Patent Record"
    verify_conn.close()

    # Now update feather & perform clean idle WAL rebuild -> succeeds safely with backup() + checkpoint
    pd.DataFrame([
        {
            "earliest_pgpub_number": "US20160123456A1",
            "publication_number": "US20160123456A1",
            "application_number": "14912345",
            "invention_title": "Cleanly Rebuilt WAL Patent Record",
            "cpc_labels": ["G06F21/57"],
            "ipcr_labels": ["G06F21/57"],
        }
    ]).to_feather(feather_p)

    build_catalog(
        feather_path=feather_p,
        db_path=db_p,
        task_code="WAL_CLEAN_REBUILD",
        output_dir=tmp_path / "out",
        local_corpus_paths=[],
        rebuild=True,
        project_root=tmp_path,
    )
    post_conn = sqlite3.connect(str(db_p))
    assert post_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    row2 = post_conn.execute("SELECT title FROM patent_documents WHERE publication_number='US20160123456A1'").fetchone()
    assert row2[0] == "Cleanly Rebuilt WAL Patent Record"
    post_conn.close()
