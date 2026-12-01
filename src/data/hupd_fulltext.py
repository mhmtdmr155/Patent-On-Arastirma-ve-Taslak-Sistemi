"""HUPD Full-Text Streaming Acquisition and Parsing Engine (PAT-0500-D02).

Streams official HUPD sample archive (sample-jan-2016.tar.gz) from Hugging Face
with strict byte-level network quota enforcement (< 150 MB downloaded, strictly < 250 MB limit, $0 cost).
Extracts, classifies, parses, and validates full-text patent applications across
Domain 02 (Battery), Domain 03 (Wearable Health), and Domain 04 (Machine Vision)
without writing the full 388 MB archive to disk.
"""

import gzip
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import tarfile
import time
from typing import Any, Optional
import urllib.request

from src.data.multidomain import validate_multidomain_record
from src.data.patent_discovery import DOMAIN_SPECS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STAGING_DIR = PROJECT_ROOT / "data" / "staging" / "multidomain_v2"
HUPD_RAW_DIR = STAGING_DIR / "hupd_raw"

HUPD_SAMPLE_URL = (
    "https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/sample-jan-2016.tar.gz"
)

# Enhanced domain matching criteria optimized for HUPD representation
STREAM_DOMAIN_RULES = {
    "DOMAIN_02": {
        "cpc_prefixes": ("H01M", "H02J7", "B60L58", "G01R3136", "H02J"),
        "in_scope_keywords": [
            "battery", "charge", "cell", "lithium", "accumulator",
            "state of charge", "state of health", "battery pack",
            "cell balancing", "thermal runaway", "battery management",
        ],
        "out_of_scope_keywords": ["solar panel", "wind turbine", "hot swap backplane", "fuel cell stack"],
    },
    "DOMAIN_03": {
        "cpc_prefixes": ("A61B5", "G16H40", "A61B502", "A61B5145"),
        "in_scope_keywords": [
            "wearable", "physiological", "pulse", "heart rate", "vital sign",
            "blood pressure", "sensor", "wristband", "sensor patch",
            "electrocardiogram", "ecg", "cuffless", "biometric monitoring",
            "photoplethysmography", "ppg",
        ],
        "out_of_scope_keywords": ["surgical implant", "dental", "prosthetic limb", "hearing aid", "bone plate"],
    },
    "DOMAIN_04": {
        "cpc_prefixes": ("G06T7", "G01N21", "B07C5", "G01B11"),
        "in_scope_keywords": [
            "inspect", "defect", "flaw", "vision", "surface", "crack",
            "optical", "quality control", "machine vision", "wafer",
            "automated optical", "inspection system", "pattern inspection",
        ],
        "out_of_scope_keywords": ["sperm", "retinal", "anatomical", "fertility", "mri scan", "ct scan", "video game"],
    },
}


class ByteTrackingStream(io.RawIOBase):
    """Raw I/O stream tracking every byte read from remote connection with strict quota enforcement."""

    def __init__(self, raw_stream: Any, max_bytes: int = 150 * 1024 * 1024):
        self.raw = raw_stream
        self.bytes_read = 0
        self.max_bytes = max_bytes

    def readinto(self, b: bytearray | memoryview) -> int:
        remaining = self.max_bytes - self.bytes_read
        if remaining <= 0:
            return 0
        view = memoryview(b)
        if len(view) > remaining:
            view = view[:remaining]
        n = self.raw.readinto(view)
        if n:
            self.bytes_read += n
        return n or 0

    def readable(self) -> bool:
        return True


def parse_hupd_claims_text(claims_str: str) -> tuple[list[dict[str, Any]], bool, str]:
    """Parse HUPD claims string into structured sequential claims.
    
    Verifies claim 1 start and strict sequential progression.
    Protects against internal decimal false positives (e.g. '2. 5 volt cells' is not claim 2).
    Preserves line/paragraph boundaries and detects independent claims cleanly.
    """
    if not claims_str or not isinstance(claims_str, str):
        return [], False, "EMPTY_CLAIMS"

    # 1. If multiline with line-initial numbers, check clean multiline match
    lines = [l.strip() for l in claims_str.splitlines() if l.strip()]
    if len(lines) >= 2 and re.match(r"^1\.\s+", lines[0]):
        multiline_matches = list(re.finditer(r"(?:^|(?<=[\r\n]))\s*(\d+)\.\s+", claims_str))
        nums = [int(m.group(1)) for m in multiline_matches]
        if nums == list(range(1, len(nums) + 1)):
            matches = multiline_matches
        else:
            matches = None
    else:
        matches = None

    # 2. Sequential parser robust against inline decimals and single-line text
    if matches is None:
        m1 = re.search(r'(?:^|(?<=[\r\n])|(?<=\s))1\.\s+(?=[A-Za-z\'"\(\[\<]|\d+[A-Za-z])', claims_str)
        if not m1:
            return [], False, "FIRST_CLAIM_NOT_1"

        matches = [m1]
        cur_pos = m1.end()
        expected_num = 2
        any_claim_pat = re.compile(
            r'(?:(?<=[\r\n])|(?<=\s)|(?<=[,;:!?.\'"\)\]\>]))(\d+)\.\s+(?=[A-Za-z\'"\(\[\<]|\d+[A-Za-z])'
        )

        while True:
            # Match next expected claim number preceded by boundary, followed by claim word (never digit alone)
            pattern = re.compile(
                r'(?:(?<=[\r\n])|(?<=\s)|(?<=[,;:!?.\'"\)\]\>]))' + str(expected_num) + r'\.\s+(?=[A-Za-z\'"\(\[\<]|\d+[A-Za-z])'
            )
            m = pattern.search(claims_str, cur_pos)
            if m:
                matches.append(m)
                cur_pos = m.end()
                expected_num += 1
            else:
                # Check if there is any remaining claim number that skipped
                rem_m = any_claim_pat.search(claims_str, cur_pos)
                if rem_m:
                    found_num = int(rem_m.group(1))
                    if found_num != expected_num:
                        return [], False, f"NON_SEQUENTIAL_CLAIM: expected {expected_num}, found {found_num}"
                break

    if not matches:
        return [], False, "NO_CLAIM_NUMBERS_FOUND"

    claims: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        c_num = i + 1
        start_idx = m.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(claims_str)
        text = claims_str[start_idx:end_idx].strip()
        if not text:
            return [], False, f"EMPTY_CLAIM_TEXT_AT_{c_num}"

        is_indep = (c_num == 1) or not bool(
            re.search(r"\b(?:claim|claims)\s+\d+", text, re.IGNORECASE)
        )
        claims.append({
            "claim_number": c_num,
            "claim_text": text,
            "is_independent": is_indep,
        })

    return claims, True, "OK"


class HUPDFullTextHarvester:
    """Streams HUPD archive and extracts full-text records with zero cost."""

    def __init__(
        self,
        max_download_bytes: int = 150 * 1024 * 1024,
        raw_output_dir: Optional[Path] = None,
    ):
        self.max_download_bytes = max_download_bytes
        self.raw_output_dir = raw_output_dir or HUPD_RAW_DIR
        self.raw_output_dir.mkdir(parents=True, exist_ok=True)
        self.total_downloaded_bytes = 0

    def harvest(
        self,
        targets: Optional[dict[str, int]] = None,
        timeout: int = 60,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Stream sample tar.gz, extract target full-text candidates per domain, and save raw JSONs."""
        target_counts = targets or {
            "DOMAIN_02": 25,
            "DOMAIN_03": 25,
            "DOMAIN_04": 25,
        }

        domain_results: dict[str, list[dict[str, Any]]] = {
            dom: [] for dom in target_counts
        }

        req = urllib.request.Request(
            HUPD_SAMPLE_URL,
            headers={
                "User-Agent": "KSUBitirme-Audit-Harvester/2.0 (Academic Research; Zero-Cost Local-First)",
            },
        )

        resp = urllib.request.urlopen(req, timeout=timeout)
        stream = ByteTrackingStream(resp, max_bytes=self.max_download_bytes)

        processed_tar_members = 0
        accepted_records: list[dict[str, Any]] = []

        try:
            with tarfile.open(mode="r|gz", fileobj=stream) as tar:
                for member in tar:
                    # Security: check against path traversal
                    if ".." in member.name or member.name.startswith("/"):
                        continue
                    if not member.name.endswith(".json"):
                        continue

                    processed_tar_members += 1
                    try:
                        extracted_file = tar.extractfile(member)
                        if not extracted_file:
                            continue
                        raw_bytes = extracted_file.read()
                    except (tarfile.ReadError, EOFError, gzip.BadGzipFile):
                        # Quota reached or stream ended
                        break

                    try:
                        raw_data = json.loads(raw_bytes.decode("utf-8"))
                    except Exception:
                        continue

                    # Check domain suitability
                    matched_domain = self._classify_hupd_candidate(raw_data, target_counts, domain_results)
                    if not matched_domain:
                        continue

                    # Parse candidate into full record
                    record_dict, ok, reason = self._process_candidate_record(
                        raw_data, raw_bytes, matched_domain, member.name
                    )
                    if not ok or not record_dict:
                        continue

                    # Validate strictly fail-closed
                    valid_ok, valid_reasons = validate_multidomain_record(record_dict)
                    if not valid_ok:
                        continue

                    domain_results[matched_domain].append(record_dict)
                    accepted_records.append(record_dict)

                    # Check if all domain targets met
                    if all(len(domain_results[d]) >= target_counts[d] for d in target_counts):
                        break

        except (tarfile.ReadError, EOFError, gzip.BadGzipFile):
            pass
        finally:
            resp.close()
            self.total_downloaded_bytes = stream.bytes_read

        summary = {
            "total_downloaded_bytes": self.total_downloaded_bytes,
            "total_downloaded_mb": round(self.total_downloaded_bytes / (1024 * 1024), 2),
            "processed_tar_members": processed_tar_members,
            "accepted_candidates_count": len(accepted_records),
            "counts_by_domain": {d: len(recs) for d, recs in domain_results.items()},
            "targets": target_counts,
        }
        return accepted_records, summary

    def _classify_hupd_candidate(
        self,
        raw_data: dict[str, Any],
        targets: dict[str, int],
        domain_results: dict[str, list[dict[str, Any]]],
    ) -> Optional[str]:
        """Classify HUPD candidate against target domains based on CPC and keywords."""
        title = (raw_data.get("title") or "").lower()
        abstract = (raw_data.get("abstract") or "").lower()
        if not title or not abstract or len(abstract) < 50:
            return None

        cpcs = list(raw_data.get("cpc_labels") or [])
        main_cpc = raw_data.get("main_cpc_label")
        if main_cpc:
            cpcs.append(main_cpc)

        for dom_id, target_n in targets.items():
            if len(domain_results[dom_id]) >= target_n:
                continue

            rules = STREAM_DOMAIN_RULES.get(dom_id)
            if not rules:
                continue

            cpc_prefixes = rules["cpc_prefixes"]
            in_scope_kw = rules["in_scope_keywords"]
            out_scope_kw = rules["out_of_scope_keywords"]

            # Check CPC prefix match
            cpc_match = any(
                any(c.replace("/", "").startswith(p.replace("/", "")) for p in cpc_prefixes)
                for c in cpcs
            )
            if not cpc_match:
                continue

            # Check keywords
            text = f"{title} {abstract}"
            in_scope_hits = [k for k in in_scope_kw if k.lower() in text]
            out_scope_hits = [k for k in out_scope_kw if k.lower() in title]

            # In scope criteria: CPC match AND at least 1 keyword AND no disqualifying title keywords
            if in_scope_hits and not out_scope_hits:
                return dom_id

        return None

    def _process_candidate_record(
        self,
        raw_data: dict[str, Any],
        raw_bytes: bytes,
        domain_id: str,
        tar_member_name: str,
    ) -> tuple[Optional[dict[str, Any]], bool, str]:
        """Parse raw HUPD JSON data into strict MultidomainPatentRecord dict."""
        raw_pub = raw_data.get("publication_number") or ""
        clean_pub = raw_pub.split("-")[0].strip()
        if not clean_pub:
            app_num = str(raw_data.get("application_number") or "").strip()
            clean_pub = f"US_APP_{app_num}"

        # Clean document kind (BULGU I)
        doc_kind = "A1" if clean_pub.endswith("A1") else "DOCUMENT_KIND_UNVERIFIED"

        # Claims parsing
        raw_claims = raw_data.get("claims") or ""
        claims, claims_ok, claims_reason = parse_hupd_claims_text(raw_claims)
        if not claims_ok or len(claims) < 3:
            return None, False, f"CLAIMS_INVALID: {claims_reason}"

        # Description assembly
        bg = (raw_data.get("background") or "").strip()
        summary = (raw_data.get("summary") or "").strip()
        full_desc = (raw_data.get("full_description") or "").strip()

        desc_parts = [p for p in [bg, summary, full_desc] if p]
        description_text = "\n\n".join(desc_parts)
        if len(description_text) < 1000:
            return None, False, "DESCRIPTION_TOO_SHORT"

        # Write raw JSON to disk with physical SHA-256 (BULGU C)
        raw_filename = f"{clean_pub}.json"
        raw_file_path = self.raw_output_dir / raw_filename
        with open(raw_file_path, "wb") as f:
            f.write(raw_bytes)

        actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        actual_size = len(raw_bytes)

        # CPC and IPC
        cpcs = list(raw_data.get("cpc_labels") or [])
        main_cpc = raw_data.get("main_cpc_label")
        if main_cpc and main_cpc not in cpcs:
            cpcs.insert(0, main_cpc)

        ipcs = list(raw_data.get("ipcr_labels") or [])
        main_ipc = raw_data.get("main_ipcr_label")
        if main_ipc and main_ipc not in ipcs:
            ipcs.insert(0, main_ipc)

        # Inventors
        inventors = [
            f"{inv.get('first_name', '')} {inv.get('last_name', '')}".strip()
            for inv in (raw_data.get("inventor_list") or [])
            if isinstance(inv, dict)
        ]

        domain_full_name = DOMAIN_SPECS[domain_id]["domain_name"]
        primary_domain_str = f"{domain_id}: {domain_full_name}"

        # Relative raw file path for portability across environments
        rel_raw_path = f"data/staging/multidomain_v2/hupd_raw/{raw_filename}"

        record = {
            "publication_number": clean_pub,
            "application_number": str(raw_data.get("application_number") or ""),
            "document_kind": doc_kind,
            "title": (raw_data.get("title") or "").strip(),
            "abstract": (raw_data.get("abstract") or "").strip(),
            "claims_available": True,
            "claims_count": len(claims),
            "claims_sample": [c["claim_text"] for c in claims[:3]],
            "claims": claims,
            "claims_full_text": raw_claims.strip(),
            "description_available": True,
            "description_length_chars": len(description_text),
            "description_text": description_text,
            "cpc_codes": cpcs,
            "ipc_codes": ipcs,
            "inventors": inventors,
            "assignee": None,
            "filing_date": str(raw_data.get("filing_date") or ""),
            "publication_date": str(raw_data.get("date_published") or ""),
            "primary_domain": primary_domain_str,
            "secondary_domains": [],
            "source_name": "HUPD: Harvard USPTO Patent Dataset (sample-jan-2016)",
            "source_url": f"{HUPD_SAMPLE_URL}#{tar_member_name}",
            "source_version": "sample-jan-2016",
            "download_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "raw_sha256": actual_sha256,
            "raw_file_path": rel_raw_path,
            "raw_file_size": actual_size,
            "source_family_id": None,  # BULGU J: HUPD does not provide verified family ID
            "evaluation_group_id": f"SINGLETON_HUPD_{clean_pub}",  # BULGU J & D
            "family_verification_status": "SINGLETON_UNVERIFIED_FAMILY",
            "source_evidence": f"HUPD official sample tar.gz member {tar_member_name}",
            "missing_fields": [],
            "staging_status": "ACCEPTED_CANDIDATE",
            "quality_rejection_reasons": [],
            "domain_scope_status": "IN_SCOPE",
        }

        return record, True, "OK"
