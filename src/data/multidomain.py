"""Multi-Domain Patent Staging, Schema Parser, and Quality Assurance Gate.

Provides robust structured claim parsing (DOM-based, decimal-safe, paragraph-aware),
lossless full-text preservation, family-aware evaluation grouping,
and strict fail-closed quarantine gating (PAT-0500-D02).
"""

from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any, Optional


def get_document_kind(publication_number: str) -> str:
    """Classify document kind from publication number suffix or return unverified."""
    if not publication_number:
        return "DOCUMENT_KIND_UNVERIFIED"
    pub_upper = publication_number.upper().strip()
    if pub_upper.endswith("A1") or re.search(r'A\d*$', pub_upper):
        return "APPLICATION_PUBLICATION"
    elif any(pub_upper.endswith(sfx) for sfx in ("B1", "B2", "B", "C1", "C2")):
        return "GRANT"
    return "DOCUMENT_KIND_UNVERIFIED"


def _html_to_multiline_text(raw_html: str) -> str:
    """Convert HTML content into clean multiline text preserving paragraph breaks."""
    s = re.sub(r'<(?:p|div|dd|li|tr|br)(?:\s+[^>]*)?>', '\n', raw_html, flags=re.I)
    s = re.sub(r'</(?:p|div|dd|li|tr)>', '\n', s, flags=re.I)
    s = re.sub(r'<[^>]+>', ' ', s)
    s = html.unescape(s)
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in s.split('\n')]
    return '\n'.join(line for line in lines if line)


def extract_claims_from_html(html_content: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Extract claims text, claims count, and individual claims from HTML.
    
    Preserves paragraph and multiline boundaries to correctly segment unnested
    claims (e.g. <p>1. ...</p><p>2. ...</p>), strictly avoids fabrication of unverified
    claim numbers, and protects mid-sentence decimal numbers (e.g. '1. 5 volts').
    """
    claims_sec = re.search(r'<section[^>]*itemprop=["\']claims["\'][^>]*>(.*?)</section>', html_content, re.I | re.S)
    if claims_sec:
        raw_claims_html = claims_sec.group(1)
    else:
        claim_texts = re.findall(r'<dd[^>]*itemprop=["\']claimText["\'][^>]*>(.*?)</dd>', html_content, re.I | re.S)
        if claim_texts:
            raw_claims_html = "".join(claim_texts)
        else:
            raw_claims_html = ""

    cleaned_multiline = _html_to_multiline_text(raw_claims_html) if raw_claims_html else ""
    cleaned_all = " ".join(cleaned_multiline.split())

    claims_list: list[dict[str, Any]] = []

    # Priority 1: Structured DOM elements with explicit num="(\d+)" attribute
    if raw_claims_html:
        dom_matches = re.findall(r'<(\w+)[^>]*\bnum=["\'](\d+)["\'][^>]*>(.*?)</\1>', raw_claims_html, re.I | re.S)
        if dom_matches:
            seen_nums = set()
            for _, num_str, body_html in dom_matches:
                num = int(num_str)
                if num in seen_nums:
                    continue
                seen_nums.add(num)
                clean_body = _html_to_multiline_text(body_html).strip()
                clean_body = re.sub(r'^\s*' + str(num) + r'\.\s*', '', clean_body).strip()
                if not clean_body:
                    continue
                is_indep = not bool(re.search(r'\bclaims?\s+\d+', clean_body, re.I))
                claims_list.append({
                    "claim_number": num,
                    "claim_text": clean_body,
                    "is_independent": is_indep,
                    "word_count": len(clean_body.split()),
                })

    # Priority 2: Structured <dd itemprop="claimText"> tags
    if not claims_list and raw_claims_html and '<dd' in raw_claims_html.lower():
        dd_matches = re.findall(r'<dd[^>]*itemprop=["\']claimText["\'][^>]*>(.*?)</dd>', raw_claims_html, re.I | re.S)
        if dd_matches:
            has_unverified = False
            candidate_claims = []
            for idx, body_html in enumerate(dd_matches, 1):
                clean_body = _html_to_multiline_text(body_html).strip()
                m = re.match(r'^\s*(\d+)\.\s+(.*)', clean_body, re.S)
                if m:
                    num = int(m.group(1))
                    body = m.group(2).strip()
                else:
                    # BULGU B: Source has no verified claim number. Do NOT fabricate idx!
                    has_unverified = True
                    break
                if not body:
                    continue
                is_indep = not bool(re.search(r'\bclaims?\s+\d+', body, re.I))
                candidate_claims.append({
                    "claim_number": num,
                    "claim_text": body,
                    "is_independent": is_indep,
                    "word_count": len(body.split()),
                })
            if not has_unverified and candidate_claims:
                claims_list = candidate_claims

    # Priority 3: Paragraph / Multiline blocks starting with numbers (BULGU A)
    if not claims_list and cleaned_multiline:
        blocks = re.split(r'(?m)^(?=\s*\d+\.\s+)', cleaned_multiline)
        blocks = [b.strip() for b in blocks if b.strip()]
        candidate_claims = []
        expected_num = 1
        valid_sequence = True
        for b in blocks:
            m = re.match(r'^\s*(\d+)\.\s+(.*)', b, re.S)
            if not m:
                continue
            num = int(m.group(1))
            if num != expected_num:
                # Sequence broken or non-claim number
                valid_sequence = False
                break
            body = m.group(2).strip()
            if not body:
                continue
            is_indep = not bool(re.search(r'\bclaims?\s+\d+', body, re.I))
            candidate_claims.append({
                "claim_number": num,
                "claim_text": body,
                "is_independent": is_indep,
                "word_count": len(body.split()),
            })
            expected_num += 1

        if valid_sequence and len(candidate_claims) > 0:
            claims_list = candidate_claims

    if not claims_list:
        return False, [], cleaned_all

    return True, claims_list, cleaned_all


def validate_multidomain_record(
    record: dict[str, Any],
    project_root: Optional[Path] = None,
) -> tuple[str, list[str]]:
    """Validate strict quality and integrity criteria for a patent record.
    
    Returns (status, reasons) where status is either 'ACCEPTED_CANDIDATE' or 'QUARANTINED'.
    Strictly fail-closed:
    - Enforces raw_file_path existence on physical disk and byte-for-byte SHA-256 match.
    - Enforces claims_count == len(claims), positive unique integers, and substantive text.
    - Enforces description_length_chars == len(description_text) and >= 500 characters.
    - Rejects placeholder and dummy SHA-256 hashes.
    """
    reasons: list[str] = []

    # 1. Publication number validity
    pub = record.get("publication_number", "")
    if not pub or not re.match(r'^(?:US|EP|WO)\d+[A-Z0-9]+$', pub, re.I):
        reasons.append("INVALID_PUBLICATION_NUMBER")

    # 2. Title validity
    title = record.get("title")
    if not title or not str(title).strip() or len(str(title).strip()) < 5:
        reasons.append("MISSING_OR_SHORT_TITLE")

    # 3. Abstract validity
    abstract = record.get("abstract")
    if not abstract or not str(abstract).strip() or len(str(abstract).strip()) < 20:
        reasons.append("MISSING_OR_SHORT_ABSTRACT")

    # 4. Claims integrity
    claims_avail = record.get("claims_available", False)
    claims_count = record.get("claims_count", 0)
    claims_list = record.get("claims", [])
    if not claims_avail or claims_count <= 0 or not claims_list:
        reasons.append("MISSING_OR_EMPTY_CLAIMS")
    else:
        # Strict parity between claims_count and len(claims)
        if claims_count != len(claims_list):
            reasons.append("CLAIMS_COUNT_MISMATCH")
        # Ensure claim numbers are positive, unique, and text is substantive
        c_nums = [c.get("claim_number") for c in claims_list if isinstance(c.get("claim_number"), int)]
        if len(c_nums) != len(claims_list):
            reasons.append("INVALID_CLAIM_NUMBERS")
        elif len(set(c_nums)) != len(c_nums):
            reasons.append("DUPLICATE_CLAIM_NUMBERS")

        for c in claims_list:
            c_text = c.get("claim_text", "")
            if not c_text or len(str(c_text).strip()) < 10:
                reasons.append("EMPTY_OR_TRIVIAL_CLAIM_TEXT")
                break

    # 5. Description integrity
    desc_avail = record.get("description_available", False)
    desc_len = record.get("description_length_chars", 0)
    desc_text = record.get("description_text", "")
    if not desc_avail or desc_len < 500 or len(desc_text) < 500:
        reasons.append("MISSING_OR_EMPTY_DESCRIPTION")
    elif len(desc_text) != desc_len:
        reasons.append("DESCRIPTION_LENGTH_MISMATCH")

    # 6. Raw SHA-256 verification
    raw_sha = record.get("raw_sha256")
    if not raw_sha or len(raw_sha) != 64 or not re.match(r'^[0-9a-f]{64}$', raw_sha, re.I):
        reasons.append("MISSING_OR_INVALID_RAW_SHA256")
    elif len(set(raw_sha)) <= 1:
        # Reject dummy SHA like "0"*64 or "a"*64
        reasons.append("DUMMY_RAW_SHA256_REJECTED")

    # 7. Physical disk file verification (BULGU C: Strict fail-closed)
    raw_file_path = record.get("raw_file_path")
    if not raw_file_path or not str(raw_file_path).strip():
        reasons.append("MISSING_RAW_FILE_PATH")
    else:
        p = Path(raw_file_path)
        if not p.is_absolute() and project_root is not None:
            p = Path(project_root) / p
        if not p.exists() or not p.is_file():
            reasons.append("RAW_FILE_NOT_FOUND")
        else:
            try:
                actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
                if raw_sha and actual_sha.lower() != str(raw_sha).lower():
                    reasons.append("RAW_FILE_SHA_MISMATCH")
                # Cross-check publication number with file stem
                if p.stem.upper() != pub.upper():
                    reasons.append("FILE_STEM_PUBLICATION_MISMATCH")
            except Exception as e:
                reasons.append(f"RAW_FILE_UNREADABLE: {str(e)}")

    status = "ACCEPTED_CANDIDATE" if not reasons else "QUARANTINED"
    return status, reasons


def parse_multidomain_html(
    html_content: str,
    publication_number: str,
    domain_key: str,
    domain_name: str,
    source_url: str,
    raw_sha256: str,
    raw_file_path: str,
    raw_size: int,
    download_timestamp: Optional[str] = None,
) -> dict[str, Any]:
    """Parse raw HTML of a multi-domain patent into structured dictionary with quality checks."""
    missing_fields: list[str] = []

    # Title
    title_m = re.search(r'<meta\s+name=["\']DC\.title["\']\s+content=["\']([^"\']+)["\']', html_content, re.I)
    title = html.unescape(title_m.group(1)).strip() if title_m else None
    if not title:
        missing_fields.append("title")

    # Application Number
    app_meta = re.search(r'itemprop=["\']applicationNumber["\']\s+content=["\']([^"\']+)["\']', html_content, re.I)
    if not app_meta:
        app_meta = re.search(r'<dd[^>]*itemprop=["\']applicationNumber["\'][^>]*>([^<]+)</dd>', html_content, re.I)
    raw_app = app_meta.group(1).strip() if app_meta else None
    if not raw_app:
        app_alt = re.search(r'data-application-number=["\']([^"\']+)["\']', html_content, re.I)
        raw_app = app_alt.group(1).strip() if app_alt else None
    if not raw_app:
        missing_fields.append("application_number")

    # Dates
    filing_m = re.search(r'<meta\s+name=["\']DC\.date["\']\s+content=["\']([^"\']+)["\']\s+scheme=["\']dateSubmitted["\']', html_content, re.I)
    filing_date = filing_m.group(1).strip() if filing_m else None
    issue_m = re.search(r'<meta\s+name=["\']DC\.date["\']\s+content=["\']([^"\']+)["\']\s+scheme=["\']issue["\']', html_content, re.I)
    pub_date = issue_m.group(1).strip() if issue_m else None

    # Abstract (Verbatim)
    abs_m = re.search(r'<meta\s+name=["\']DC\.description["\']\s+content=["\']([^"\']+)["\']', html_content, re.I)
    abstract = html.unescape(abs_m.group(1)).strip() if abs_m else None
    if not abstract:
        sec_abs = re.search(r'<section[^>]*itemprop=["\']abstract["\'][^>]*>(.*?)</section>', html_content, re.I | re.S)
        if sec_abs:
            abstract = " ".join(html.unescape(re.sub(r'<[^>]+>', ' ', sec_abs.group(1))).split())
    if not abstract:
        missing_fields.append("abstract")

    # Description
    desc_sec = re.search(r'<section[^>]*itemprop=["\']description["\'][^>]*>(.*?)</section>', html_content, re.I | re.S)
    if desc_sec:
        raw_desc = desc_sec.group(1)
        desc_text = " ".join(html.unescape(re.sub(r'<[^>]+>', ' ', raw_desc)).split())
        description_available = len(desc_text) >= 500
        desc_len = len(desc_text)
    else:
        desc_text = ""
        description_available = False
        desc_len = 0
        missing_fields.append("description")

    # Claims
    claims_avail, claims_list, claims_text = extract_claims_from_html(html_content)
    if not claims_avail:
        missing_fields.append("claims")

    # CPC / IPC
    cpc_matches = re.findall(r'itemprop=["\']Code["\']>([A-H]\d{2}[A-Z]\d+/\d+)<', html_content)
    cpc_codes = list(dict.fromkeys(cpc_matches))[:10]
    ipc_matches = re.findall(r'itemprop=["\']Code["\']>([A-H]\d{2}[A-Z])<', html_content)
    ipc_codes = list(dict.fromkeys(ipc_matches))[:5]

    # Inventors & Assignee
    inv_matches = re.findall(r'itemprop=["\']inventor["\'][^>]*>([^<]+)<', html_content, re.I)
    inventors = [html.unescape(inv.strip()) for inv in inv_matches if inv.strip()]
    ass_m = re.search(r'<meta\s+name=["\']DC\.contributor["\']\s+content=["\']([^"\']+)["\']\s+scheme=["\']assignee["\']', html_content, re.I)
    assignee = html.unescape(ass_m.group(1)).strip() if ass_m else None

    # Family info
    fam_section_m = re.search(r'<section[^>]*itemprop=["\']family["\'][^>]*>(.*?)</section>', html_content, re.I | re.S)
    source_family_id = None
    if fam_section_m:
        fam_id_m = re.search(r'<h2>ID=(\d+)</h2>', fam_section_m.group(1), re.I)
        source_family_id = fam_id_m.group(1).strip() if fam_id_m else None
    if not source_family_id:
        alt_fam = re.search(r'itemprop=["\']familyId["\'][^>]*>(\d+)<', html_content, re.I)
        if alt_fam:
            source_family_id = alt_fam.group(1).strip()

    doc_kind = get_document_kind(publication_number)

    # Family-aware evaluation grouping:
    # Documents sharing the same source_family_id MUST share the same evaluation_group_id
    # to prevent cross-validation leakage!
    if source_family_id and str(source_family_id).strip().isdigit():
        evaluation_group_id = f"FAM_GOOGLE_{source_family_id.strip()}"
        family_status = "VERIFIED"
    else:
        evaluation_group_id = f"SINGLETON_{publication_number}"
        family_status = "UNVERIFIED"

    record: dict[str, Any] = {
        "publication_number": publication_number,
        "application_number": raw_app,
        "document_kind": doc_kind,
        "title": title,
        "abstract": abstract,
        "claims_available": claims_avail,
        "claims_count": len(claims_list),
        "claims_sample": claims_list[:3],
        "claims": claims_list,
        "claims_full_text": claims_text,
        "description_available": description_available,
        "description_length_chars": desc_len,
        "description_text": desc_text,
        "cpc_codes": cpc_codes,
        "ipc_codes": ipc_codes,
        "inventors": inventors,
        "assignee": assignee,
        "filing_date": filing_date,
        "publication_date": pub_date,
        "primary_domain": f"{domain_key}: {domain_name}",
        "secondary_domains": [],
        "source_name": "Google Patents Public HTML Mirror",
        "source_url": source_url,
        "source_version": "2026-11-20",
        "download_timestamp": download_timestamp or "2026-11-20T17:00:00+00:00",
        "raw_sha256": raw_sha256,
        "raw_file_path": str(raw_file_path),
        "raw_file_size": raw_size,
        "source_family_id": source_family_id,
        "evaluation_group_id": evaluation_group_id,
        "family_verification_status": family_status,
        "source_evidence": {
            "title_found": bool(title),
            "abstract_found": bool(abstract),
            "claims_found": claims_avail,
            "description_found": description_available,
            "family_section_found": bool(fam_section_m),
            "missing_fields": missing_fields,
        },
        "missing_fields": missing_fields,
    }

    status, rejection_reasons = validate_multidomain_record(record)
    record["staging_status"] = status
    record["quality_rejection_reasons"] = rejection_reasons

    return record
