"""
HUPD & Local Corpus Metadata Catalog Source Adapter (PAT-0600-D01 / PAT-0610-D01).

Fixes Gates A2, A3, A4, A5:
- A2: Resolves PROJECT_ROOT accurately to repository root regardless of working directory.
      Links overlapping HUPD/local full-text patents AND ingests non-overlapping local patents
      without record duplication.
- A3: Explicitly separates text availability / quality states:
      METADATA_ONLY, DESCRIPTION_AVAILABLE, CLAIMS_AND_DESCRIPTION_VERIFIED,
      FULLTEXT_UNAVAILABLE, NEEDS_SOURCE_REVIEW.
- A4: Jurisdiction-aware publication & application identity validation; rejects invalid IDs
      like 'INVALID_ID'; never fabricates 'A1' kind codes; records dataset vs document provenance
      and explicit verification statuses.
- A5: Parses CPC/IPC codes across str/list/ndarray/arrow types, stores CPC & IPC separately,
      preserves original raw codes alongside normalized comparison codes.
"""

from datetime import datetime, timezone
import hashlib
import html as html_lib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional
import unicodedata
import pandas as pd

from src.data.domain_classifier import (
    classify_document,
    normalize_classification_for_comparison,
    parse_classification_codes,
)
from src.data.hupd_fulltext import parse_hupd_claims_text

# 4 parent hops: hupd_adapter.py -> catalog_sources -> data -> src -> PROJECT_ROOT
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

TEXT_STATUS_METADATA_ONLY = "METADATA_ONLY"
TEXT_STATUS_DESCRIPTION_AVAILABLE = "DESCRIPTION_AVAILABLE"
TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED = "CLAIMS_AND_DESCRIPTION_VERIFIED"
TEXT_STATUS_FULLTEXT_UNAVAILABLE = "FULLTEXT_UNAVAILABLE"
TEXT_STATUS_NEEDS_SOURCE_REVIEW = "NEEDS_SOURCE_REVIEW"
TEXT_STATUS_HTML_SNIPPET_VERIFIED = "HTML_SNIPPET_VERIFIED_ONLY"

VALID_TEXT_STATUSES = {
    TEXT_STATUS_METADATA_ONLY,
    TEXT_STATUS_DESCRIPTION_AVAILABLE,
    TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
    TEXT_STATUS_FULLTEXT_UNAVAILABLE,
    TEXT_STATUS_NEEDS_SOURCE_REVIEW,
    TEXT_STATUS_HTML_SNIPPET_VERIFIED,
}

TEXT_STATUS_SOURCE_IDENTITY_CONFLICT = "SOURCE_IDENTITY_CONFLICT"

# Hardened jurisdiction-aware publication patterns (blocks bogus US123456A9, Z9, etc.)
US_PREGRANT_PATTERN = re.compile(r"^US((?:19|20)\d{9})(A[129])?$")
US_GRANT_PATTERN = re.compile(r"^US(\d{7,8})(B[12]|C[1-9]|A)?$")
US_SPECIAL_PATTERN = re.compile(r"^US(RE\d{5}(E\d?)?|D\d{6,7}(S\d?)?|PP\d{5}(P\d?)?)$")
INTL_PUB_PATTERN = re.compile(r"^(EP|WO|JP|CN|DE|KR|GB|FR|TR)(\d{5,13})(A[1-9]|B[1-9]|U[1-9]?|Y[1-9]?)?$")
APP_NUM_PATTERN = re.compile(r"^[A-Z0-9/\-,\.\s]{5,25}$")
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def normalize_application_number(app_num: Any) -> str:
    """
    Normalizes an application number solely for conflict comparison (e.g. 'US14/912,345' -> '14912345').
    Preserves leading zeros and foreign/PCT prefixes. Never fabricates missing IDs.
    """
    if not app_num or not isinstance(app_num, str):
        return ""
    clean = app_num.strip().upper()
    if clean in {"NAN", "NONE", "NULL", "INVALID_ID", "APP_UNVERIFIED"}:
        return ""
    # Strip US prefix only when followed by formatted US series/serial characters (e.g. US14/912,345)
    if clean.startswith("US") and not clean.startswith("US20") and "/" in clean:
        clean = clean[2:]
    elif clean.startswith("US") and len(clean) == 10 and clean[2:].isdigit():
        clean = clean[2:]
    return re.sub(r"[/,\-\.\s]", "", clean)


def validate_publication_identity(pub_num: str) -> tuple[bool, str, str]:
    """
    Validates publication_number using strict jurisdiction-aware format rules.
    Returns (is_valid, document_kind, jurisdiction).
    Never fabricates 'A1' when kind code is missing -> returns 'DOCUMENT_KIND_UNVERIFIED'.
    Format validation is NOT official office verification.
    """
    if not pub_num or not isinstance(pub_num, str):
        return False, "DOCUMENT_KIND_UNVERIFIED", "UNKNOWN"

    clean = pub_num.strip().upper()
    if not clean or clean in {"NAN", "NONE", "NULL", "INVALID_ID"}:
        return False, "DOCUMENT_KIND_UNVERIFIED", "UNKNOWN"

    m_pre = US_PREGRANT_PATTERN.match(clean)
    if m_pre:
        kind = m_pre.group(2) if m_pre.group(2) else "DOCUMENT_KIND_UNVERIFIED"
        return True, kind, "US"

    m_grant = US_GRANT_PATTERN.match(clean)
    if m_grant:
        kind = m_grant.group(2) if m_grant.group(2) else "DOCUMENT_KIND_UNVERIFIED"
        return True, kind, "US"

    m_spec = US_SPECIAL_PATTERN.match(clean)
    if m_spec:
        kind = m_spec.group(2) or m_spec.group(4) or m_spec.group(6) or "DOCUMENT_KIND_UNVERIFIED"
        return True, kind, "US"

    m_intl = INTL_PUB_PATTERN.match(clean)
    if m_intl:
        jurisdiction = m_intl.group(1)
        kind = m_intl.group(3) if m_intl.group(3) else "DOCUMENT_KIND_UNVERIFIED"
        return True, kind, jurisdiction

    return False, "DOCUMENT_KIND_UNVERIFIED", "UNKNOWN"


def validate_application_number(app_num: Any, pub_num: str = "") -> bool:
    """Validates application_number format and ensures it does not equal publication_number or placeholder."""
    if not app_num or not isinstance(app_num, str):
        return False
    clean = app_num.strip().upper()
    if not clean or clean in {"NAN", "NONE", "NULL", "INVALID_ID", "APP_UNVERIFIED"}:
        return False
    if pub_num and clean == pub_num.strip().upper():
        return False
    if not APP_NUM_PATTERN.match(clean):
        return False
    norm = normalize_application_number(clean)
    if not norm or sum(1 for c in norm if c.isdigit()) < 5:
        return False
    return True


def get_db_connection(db_path: Path) -> sqlite3.Connection:
    """Creates a configured SQLite connection with foreign keys and WAL journal mode."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_catalog_schema(conn: sqlite3.Connection) -> None:
    """Initializes normalized catalog tables, multi-source provenance table, and FTS5 search index."""
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patent_documents (
        publication_number TEXT PRIMARY KEY,
        application_number TEXT NOT NULL,
        document_kind TEXT NOT NULL,
        document_type TEXT,
        title TEXT NOT NULL,
        abstract TEXT,
        filing_date TEXT,
        publication_date TEXT,
        patent_issue_date TEXT,
        grant_patent_number TEXT,
        jurisdiction TEXT DEFAULT 'US',
        source_name TEXT NOT NULL,
        source_uri TEXT NOT NULL,
        dataset_source_uri TEXT NOT NULL,
        document_source_uri TEXT,
        document_uri_verification_status TEXT NOT NULL,
        source_record_id TEXT NOT NULL,
        source_record_locator TEXT NOT NULL,
        source_sha256 TEXT NOT NULL,
        source_file_sha256 TEXT NOT NULL,
        source_record_sha256 TEXT,
        dataset_version TEXT NOT NULL,
        identity_verification_status TEXT NOT NULL,
        family_id TEXT,
        family_verification_status TEXT NOT NULL,
        has_full_text INTEGER DEFAULT 0,
        has_claims INTEGER DEFAULT 0,
        claims_count INTEGER DEFAULT 0,
        full_text_local_path TEXT,
        full_text_record_id TEXT,
        text_availability_status TEXT NOT NULL,
        fetch_status TEXT NOT NULL,
        imported_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patent_sources (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        publication_number TEXT NOT NULL,
        source_role TEXT NOT NULL,
        source_name TEXT NOT NULL,
        dataset_version TEXT NOT NULL,
        dataset_source_uri TEXT NOT NULL,
        document_source_uri TEXT,
        document_uri_verification_status TEXT NOT NULL,
        source_record_id TEXT NOT NULL,
        source_record_locator TEXT NOT NULL,
        source_file_sha256 TEXT NOT NULL,
        source_record_sha256 TEXT,
        local_path TEXT,
        text_availability_status TEXT NOT NULL,
        added_at TEXT NOT NULL,
        UNIQUE(publication_number, source_role, source_record_locator),
        FOREIGN KEY (publication_number) REFERENCES patent_documents (publication_number) ON DELETE CASCADE
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patent_classifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        publication_number TEXT NOT NULL,
        classification_type TEXT NOT NULL,
        classification_code TEXT NOT NULL,
        normalized_code TEXT NOT NULL,
        is_primary INTEGER DEFAULT 0,
        UNIQUE(publication_number, classification_type, classification_code),
        FOREIGN KEY (publication_number) REFERENCES patent_documents (publication_number) ON DELETE CASCADE
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patent_domain_tags (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        publication_number TEXT NOT NULL,
        domain_id TEXT NOT NULL,
        domain_name TEXT NOT NULL,
        tag_confidence REAL NOT NULL,
        assigned_by TEXT NOT NULL,
        evidence_sources TEXT,
        UNIQUE(publication_number, domain_id),
        FOREIGN KEY (publication_number) REFERENCES patent_documents (publication_number) ON DELETE CASCADE
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patent_ingestion_runs (
        run_id TEXT PRIMARY KEY,
        source_file TEXT NOT NULL,
        source_records_count INTEGER NOT NULL,
        imported_count INTEGER NOT NULL,
        rejected_count INTEGER NOT NULL,
        duplicate_count INTEGER NOT NULL,
        started_at TEXT NOT NULL,
        completed_at TEXT NOT NULL,
        run_status TEXT NOT NULL,
        provenance_notes TEXT
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patent_identity_conflicts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        publication_number TEXT NOT NULL,
        metadata_application_number TEXT,
        local_application_number TEXT,
        metadata_document_kind TEXT,
        local_document_kind TEXT,
        conflict_reason TEXT NOT NULL,
        metadata_locator TEXT,
        local_locator TEXT,
        recorded_at TEXT NOT NULL
    );
    """)

    # Indexes for fast relational lookup
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_app_num ON patent_documents(application_number);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_has_ft ON patent_documents(has_full_text);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_text_status ON patent_documents(text_availability_status);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_class_code ON patent_classifications(classification_code);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_class_norm ON patent_classifications(normalized_code);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_domain_tag ON patent_domain_tags(domain_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_sources_pub ON patent_sources(publication_number);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_conflicts_pub ON patent_identity_conflicts(publication_number);")

    # SQLite FTS5 Full-Text Search Virtual Table
    cur.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS patent_fts USING fts5(
        publication_number UNINDEXED,
        title,
        abstract,
        cpc_codes
    );
    """)

    conn.commit()


def validate_claims_list(claims_list: Any) -> tuple[bool, int, str]:
    """
    Validates claims sequence and non-trivial content.
    Requires sequential integer numbering 1..N, >= 1 active non-canceled claim,
    and rejects single-character/stub claim texts (e.g. 'x').
    """
    if not isinstance(claims_list, list) or len(claims_list) == 0:
        return False, 0, "EMPTY_OR_INVALID_CLAIMS_TYPE"

    seen_nums: list[int] = []
    active_claims = 0
    for c in claims_list:
        if not isinstance(c, dict):
            return False, 0, "NON_DICT_CLAIM_ENTRY"
        raw_num = c.get("claim_number")
        try:
            num = int(raw_num)
        except (TypeError, ValueError):
            return False, 0, f"INVALID_CLAIM_NUMBER:{raw_num}"
        text = str(c.get("claim_text", "") or "").strip()
        if not text:
            return False, 0, f"EMPTY_CLAIM_TEXT:{num}"
        if text.lower() != "(canceled)":
            words = re.findall(r"[A-Za-z0-9]{2,}", text)
            if len(text) < 15 or len(words) < 3:
                return False, 0, f"STUB_OR_INVALID_CLAIM_TEXT:{num}"
            active_claims += 1
        seen_nums.append(num)

    expected_nums = list(range(1, len(seen_nums) + 1))
    if seen_nums != expected_nums:
        return False, 0, f"NON_SEQUENTIAL_CLAIMS:{seen_nums[:5]}"
    if active_claims < 1:
        return False, 0, "NO_ACTIVE_CLAIMS"
    return True, len(seen_nums), "OK"


ALLOWED_RAW_EXTENSIONS = {".json", ".html", ".htm"}


def _normalize_fidelity_text(value: Any) -> str:
    """Normalizes legitimate Unicode/HTML-entity/whitespace differences without masking content changes."""
    if value is None or not isinstance(value, str):
        return ""
    unescaped = html_lib.unescape(value)
    nfkc = unicodedata.normalize("NFKC", unescaped)
    return re.sub(r"\s+", " ", nfkc).strip()


def _kinds_compatible(rec_kind: str, parsed_kind: str) -> bool:
    """Checks document_kind against ST.16 kind code; tolerates descriptive type words ('GRANT', 'APPLICATION') compatibly."""
    rk = str(rec_kind or "DOCUMENT_KIND_UNVERIFIED").strip().upper()
    pk = str(parsed_kind or "DOCUMENT_KIND_UNVERIFIED").strip().upper()
    if rk == "DOCUMENT_KIND_UNVERIFIED" or pk == "DOCUMENT_KIND_UNVERIFIED":
        return True
    if rk == pk:
        return True
    if rk == "GRANT":
        return pk.startswith(("B", "C", "E", "P", "S", "A"))
    if rk == "APPLICATION":
        return pk.startswith("A")
    return False


def build_raw_sha_lookup(project_root: Optional[Path] = None) -> dict[str, Path]:
    """Builds a SHA-256 -> Path lookup of raw HTML/JSON files strictly inside project_root/data."""
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    lookup: dict[str, Path] = {}
    search_dirs = [
        root / "data" / "raw",
        root / "data" / "staging" / "multidomain_v2",
        root / "data" / "staging" / "general_v3" / "hupd_raw",
    ]
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for p in sdir.rglob("*"):
            if p.is_file() and p.suffix.lower() in ALLOWED_RAW_EXTENSIONS:
                try:
                    resolved = p.resolve()
                    resolved.relative_to(root)
                except ValueError:
                    continue
                sha = hashlib.sha256(resolved.read_bytes()).hexdigest().lower()
                lookup.setdefault(sha, resolved)
    return lookup


def validate_raw_mirror(
    record: dict[str, Any],
    project_root: Optional[Path] = None,
    raw_sha_lookup: Optional[dict[str, Path]] = None,
) -> tuple[bool, str, Optional[str], Optional[str]]:
    """
    Strictly verifies raw source presence, byte SHA-256, root confinement, mandatory
    source identity (no skipping when missing), and full content fidelity (title, abstract,
    description, sequential parsed claims) for HUPD JSON and canonical HTML mirrors.
    """
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    pub = str(record.get("publication_number") or "").strip().upper()
    is_valid_pub, parsed_kind, _ = validate_publication_identity(pub)
    if not is_valid_pub:
        return False, "INVALID_PROCESSED_PUBLICATION_NUMBER", None, None

    rec_kind = str(record.get("document_kind") or parsed_kind).strip().upper()
    if not _kinds_compatible(rec_kind, parsed_kind):
        return False, f"PROCESSED_DOCUMENT_KIND_MISMATCH:{rec_kind}!={parsed_kind}", None, None

    app = str(record.get("application_number") or "").strip()
    if not validate_application_number(app, pub):
        return False, "INVALID_PROCESSED_APPLICATION_NUMBER", None, None
    norm_app = normalize_application_number(app)

    expected_sha = str(record.get("raw_source_sha256") or record.get("raw_sha256") or "").strip().lower()
    if not SHA256_HEX_PATTERN.match(expected_sha):
        return False, "INVALID_OR_MISSING_RAW_SHA256", None, None

    explicit_raw = record.get("raw_file_path") or record.get("raw_html_path") or record.get("raw_source_path")
    resolved_path: Optional[Path] = None

    if explicit_raw:
        candidate = Path(str(explicit_raw))
        if not candidate.is_absolute():
            candidate = root / candidate
        try:
            candidate_res = candidate.resolve()
            candidate_res.relative_to(root)
        except ValueError:
            return False, "RAW_PATH_OUTSIDE_PROJECT_ROOT", None, None
        if candidate_res.suffix.lower() not in ALLOWED_RAW_EXTENSIONS:
            return False, f"UNSUPPORTED_RAW_EXTENSION:{candidate_res.suffix.lower()}", None, None
        if not candidate_res.exists() or not candidate_res.is_file():
            return False, "RAW_FILE_MISSING", None, None
        resolved_path = candidate_res
    else:
        lookup = raw_sha_lookup if raw_sha_lookup is not None else build_raw_sha_lookup(root)
        candidate_res = lookup.get(expected_sha)
        if not candidate_res or not candidate_res.exists() or not candidate_res.is_file():
            return False, "RAW_FILE_MISSING", None, None
        try:
            candidate_res = candidate_res.resolve()
            candidate_res.relative_to(root)
        except ValueError:
            return False, "RAW_LOOKUP_OUTSIDE_PROJECT_ROOT", None, None
        if candidate_res.suffix.lower() not in ALLOWED_RAW_EXTENSIONS:
            return False, f"UNSUPPORTED_RAW_EXTENSION:{candidate_res.suffix.lower()}", None, None
        resolved_path = candidate_res

    actual_sha = hashlib.sha256(resolved_path.read_bytes()).hexdigest().lower()
    if actual_sha != expected_sha:
        return False, "RAW_SHA256_MISMATCH", None, actual_sha

    suffix = resolved_path.suffix.lower()
    if suffix == ".json":
        try:
            raw_json = json.loads(resolved_path.read_text(encoding="utf-8"))
        except Exception:
            return False, "CORRUPT_RAW_JSON", None, actual_sha
        if not isinstance(raw_json, dict):
            return False, "INVALID_RAW_JSON_ROOT_TYPE", None, actual_sha

        # Mandatory K2: raw publication & application numbers MUST exist and match processed record
        raw_pub_field = raw_json.get("publication_number")
        if not isinstance(raw_pub_field, str) or not raw_pub_field.strip():
            return False, "MISSING_RAW_PUBLICATION_NUMBER", None, actual_sha
        raw_pub = raw_pub_field.split("-")[0].strip().upper()
        raw_pub_ok, raw_kind, _ = validate_publication_identity(raw_pub)
        if not raw_pub_ok or raw_pub != pub:
            return False, f"RAW_PUB_MISMATCH:{raw_pub}!={pub}", None, actual_sha
        if not _kinds_compatible(rec_kind, raw_kind):
            return False, f"RAW_KIND_MISMATCH:{raw_kind}!={rec_kind}", None, actual_sha

        raw_app_field = raw_json.get("application_number")
        if not isinstance(raw_app_field, str) or not validate_application_number(raw_app_field, raw_pub):
            return False, "MISSING_OR_INVALID_RAW_APPLICATION_NUMBER", None, actual_sha
        raw_app_norm = normalize_application_number(raw_app_field)
        if raw_app_norm != norm_app:
            return False, f"RAW_APP_MISMATCH:{raw_app_norm}!={norm_app}", None, actual_sha

        # Mandatory K1: Title fidelity
        raw_title_val = raw_json.get("title")
        if not isinstance(raw_title_val, str) or not _normalize_fidelity_text(raw_title_val):
            return False, "MISSING_OR_INVALID_RAW_TITLE", None, actual_sha
        if _normalize_fidelity_text(raw_title_val).lower() != _normalize_fidelity_text(record.get("title")).lower():
            return False, "RAW_TITLE_MISMATCH", None, actual_sha

        # Mandatory K1: Abstract fidelity
        raw_abs_val = raw_json.get("abstract")
        if not isinstance(raw_abs_val, str) or not _normalize_fidelity_text(raw_abs_val):
            return False, "MISSING_OR_INVALID_RAW_ABSTRACT", None, actual_sha
        if _normalize_fidelity_text(raw_abs_val) != _normalize_fidelity_text(record.get("abstract")):
            return False, "RAW_ABSTRACT_MISMATCH", None, actual_sha

        # Mandatory K1: Description fidelity (background + summary + full_description, or raw description fallback)
        desc_parts = [
            raw_json.get(k).strip()
            for k in ("background", "summary", "full_description")
            if isinstance(raw_json.get(k), str) and raw_json.get(k).strip()
        ]
        if desc_parts:
            expected_raw_desc = "\n\n".join(desc_parts)
        elif isinstance(raw_json.get("description"), str) and raw_json.get("description").strip():
            expected_raw_desc = raw_json["description"].strip()
        else:
            return False, "MISSING_OR_INVALID_RAW_DESCRIPTION", None, actual_sha

        proc_desc = record.get("description") or record.get("description_text") or ""
        if _normalize_fidelity_text(expected_raw_desc) != _normalize_fidelity_text(proc_desc):
            return False, "RAW_DESCRIPTION_MISMATCH", None, actual_sha

        # Mandatory K1: Claims parse & content fidelity
        proc_claims = record.get("claims")
        raw_claims_val = raw_json.get("claims")
        if isinstance(proc_claims, list) and len(proc_claims) > 0:
            if not isinstance(raw_claims_val, str) or not raw_claims_val.strip():
                return False, "RAW_CLAIMS_EMPTY_OR_INVALID", None, actual_sha
            parsed_claims, claims_ok, claims_reason = parse_hupd_claims_text(raw_claims_val)
            if not claims_ok:
                return False, f"RAW_CLAIMS_PARSE_FAILED:{claims_reason}", None, actual_sha
            if len(parsed_claims) != len(proc_claims):
                return False, f"RAW_CLAIMS_COUNT_MISMATCH:{len(parsed_claims)}!={len(proc_claims)}", None, actual_sha
            for rc, pc in zip(parsed_claims, proc_claims):
                if int(rc.get("claim_number", -1)) != int(pc.get("claim_number", -2)):
                    return False, "RAW_CLAIM_NUMBER_MISMATCH", None, actual_sha
                if _normalize_fidelity_text(rc.get("claim_text")) != _normalize_fidelity_text(pc.get("claim_text")):
                    return False, f"RAW_CLAIM_TEXT_MISMATCH:{rc.get('claim_number')}", None, actual_sha
        elif isinstance(raw_claims_val, str) and raw_claims_val.strip():
            parsed_claims, claims_ok, _ = parse_hupd_claims_text(raw_claims_val)
            if claims_ok and len(parsed_claims) > 0:
                return False, "PROCESSED_MISSING_RAW_CLAIMS", None, actual_sha

    elif suffix in {".html", ".htm"}:
        # Canonical Google Patents HTML validation (not merely substring match anywhere in body)
        html_raw = resolved_path.read_text(encoding="utf-8", errors="ignore")
        pub_re = re.compile(
            rf'(?:itemprop=["\']publicationNumber["\'][^>]*>\s*{re.escape(pub)}\s*<'
            rf'|name=["\']citation_patent_number["\'][^>]*content=["\']{re.escape(pub)}["\']'
            rf'|rel=["\']canonical["\'][^>]*href=["\'][^"\']*/patent/{re.escape(pub)}[^"\']*["\']'
            rf'|<title>\s*{re.escape(pub)}\b)',
            re.IGNORECASE,
        )
        if not pub_re.search(html_raw):
            return False, f"RAW_HTML_CANONICAL_PUB_MISMATCH:{pub}", None, actual_sha

        html_plain = _normalize_fidelity_text(re.sub(r"<[^>]+>", " ", html_raw))
        rec_title_norm = _normalize_fidelity_text(record.get("title")).lower()
        if not rec_title_norm or rec_title_norm not in html_plain.lower():
            return False, "RAW_HTML_TITLE_MISMATCH", None, actual_sha

        abs_snip = _normalize_fidelity_text(record.get("abstract"))[:100]
        if not abs_snip or abs_snip not in html_plain:
            return False, "RAW_HTML_ABSTRACT_MISMATCH", None, actual_sha

        desc_snip = _normalize_fidelity_text(record.get("description") or record.get("description_text"))[:120]
        if not desc_snip or desc_snip not in html_plain:
            return False, "RAW_HTML_DESCRIPTION_MISMATCH", None, actual_sha
    else:
        return False, f"UNSUPPORTED_RAW_EXTENSION:{suffix}", None, actual_sha

    try:
        rel_raw = resolved_path.resolve().relative_to(root).as_posix()
    except ValueError:
        rel_raw = str(resolved_path)

    # HTML mirrors only verify canonical pub tags + title + leading abstract[:100] & description[:120] snippets;
    # they do NOT prove full description or sequential claims fidelity and must carry a narrower status.
    if suffix in {".html", ".htm"}:
        return True, "LOCAL_HTML_SNIPPET_VERIFIED_ONLY", rel_raw, actual_sha

    return True, "LOCAL_RAW_MIRROR_VERIFIED", rel_raw, actual_sha


def evaluate_local_record_quality(
    record: dict[str, Any],
    project_root: Optional[Path] = None,
    raw_sha_lookup: Optional[dict[str, Path]] = None,
    require_raw_verification: bool = True,
) -> tuple[str, int, int, int]:
    """
    Fail-closed quality assessment of a local patent JSONL record.
    Enforces:
    - Valid publication_number, document_kind consistency, and application_number
    - Non-trivial description (>= 500 chars) and abstract (>= 50 chars)
    - Sequential, non-trivial claims if claims list is present (never degrades bad claims to verified)
    - Real raw mirror existence, SHA-256 verification, and full content fidelity on disk
    Returns (text_availability_status, has_full_text, has_claims, claims_count).
    """
    if not isinstance(record, dict):
        return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0

    pub = str(record.get("publication_number") or "").strip().upper()
    is_valid_pub, parsed_kind, _ = validate_publication_identity(pub)
    if not is_valid_pub:
        return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0

    rec_kind = str(record.get("document_kind") or parsed_kind).strip().upper()
    if not _kinds_compatible(rec_kind, parsed_kind):
        return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0

    app = str(record.get("application_number") or "").strip()
    if not validate_application_number(app, pub):
        return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0

    desc = (record.get("description") or record.get("description_text") or "").strip()
    abs_text = (record.get("abstract") or "").strip()
    title_text = (record.get("title") or "").strip()

    if len(title_text) < 5 or len(desc) < 500 or len(abs_text) < 50:
        return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0

    claims_list = record.get("claims")
    claims_present = isinstance(claims_list, list) and len(claims_list) > 0
    if claims_present:
        claims_ok, claims_count, _ = validate_claims_list(claims_list)
        if not claims_ok:
            return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0
    else:
        claims_count = 0

    if require_raw_verification:
        raw_ok, raw_reason, _, _ = validate_raw_mirror(
            record,
            project_root=project_root,
            raw_sha_lookup=raw_sha_lookup,
        )
        if not raw_ok:
            return TEXT_STATUS_NEEDS_SOURCE_REVIEW, 0, 0, 0
        if raw_reason == "LOCAL_HTML_SNIPPET_VERIFIED_ONLY":
            return TEXT_STATUS_HTML_SNIPPET_VERIFIED, 0, 0, 0

    if claims_count > 0:
        return TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED, 1, 1, claims_count
    return TEXT_STATUS_DESCRIPTION_AVAILABLE, 1, 0, 0


def inspect_local_fulltext_patents(
    project_root: Optional[Path] = None,
    corpus_paths: Optional[list[Path]] = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """
    Scans local baseline, preview, and V3 corpora with fail-closed identity, claims,
    and physical raw SHA-256 verification.
    Returns (verified_fulltext_pubs, quarantined_records).
    """
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    if corpus_paths is not None:
        candidate_files = [Path(p) for p in corpus_paths]
    else:
        candidate_files = [
            root / "data" / "processed" / "patents.jsonl",
            root / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl",
            root / "data" / "staging" / "general_v3" / "general_v3_patents.jsonl",
        ]

    raw_sha_lookup = build_raw_sha_lookup(root)
    fulltext_pubs: dict[str, dict[str, Any]] = {}
    quarantined_records: list[dict[str, Any]] = []

    for c_path in candidate_files:
        if not c_path.exists():
            continue
        file_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()
        try:
            rel_path = c_path.resolve().relative_to(root).as_posix()
        except ValueError:
            rel_path = str(c_path)

        with open(c_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError as exc:
                    quarantined_records.append({
                        "publication_number": "UNKNOWN",
                        "local_path": rel_path,
                        "line_number": line_num,
                        "reason": f"CORRUPT_JSONL:{exc}",
                    })
                    continue

                pub = str(d.get("publication_number", "")).strip().upper()
                is_valid_pub, parsed_kind, _ = validate_publication_identity(pub)
                if not is_valid_pub:
                    quarantined_records.append({
                        "publication_number": pub or "MISSING",
                        "local_path": rel_path,
                        "line_number": line_num,
                        "reason": "INVALID_PUBLICATION_NUMBER",
                    })
                    continue

                app_num = str(d.get("application_number") or "").strip()
                if not validate_application_number(app_num, pub):
                    quarantined_records.append({
                        "publication_number": pub,
                        "local_path": rel_path,
                        "line_number": line_num,
                        "reason": "MISSING_OR_INVALID_APPLICATION_NUMBER",
                    })
                    continue

                raw_ok, raw_reason, resolved_raw_rel, actual_raw_sha = validate_raw_mirror(
                    d,
                    project_root=root,
                    raw_sha_lookup=raw_sha_lookup,
                )
                text_status, has_ft, has_claims, claims_count = evaluate_local_record_quality(
                    d,
                    project_root=root,
                    raw_sha_lookup=raw_sha_lookup,
                    require_raw_verification=True,
                )

                if not raw_ok or has_ft != 1:
                    quarantined_records.append({
                        "publication_number": pub,
                        "application_number": app_num,
                        "local_path": rel_path,
                        "line_number": line_num,
                        "reason": raw_reason if not raw_ok else text_status,
                    })
                    continue

                source_name = d.get("source_name") or "Local Corpus"
                dataset_version = d.get("source_version") or (
                    "baseline-v1" if "processed" in rel_path else "staging-local"
                )
                doc_uri = d.get("source_url") or ""
                # NEVER validate mirrors by URL prefix; distinguish full JSON verification vs limited HTML snippet verification
                doc_uri_status = raw_reason if raw_ok else ("EXTERNAL_URL_UNVERIFIED" if doc_uri else "NO_DOCUMENT_URI")

                fam_status = d.get("family_verification_status") or "UNKNOWN"
                fam_id = d.get("source_family_id")

                entry = {
                    "publication_number": pub,
                    "application_number": app_num,
                    "normalized_application_number": normalize_application_number(app_num),
                    "document_kind": d.get("document_kind") or parsed_kind,
                    "record": d,
                    "local_path": rel_path,
                    "line_number": line_num,
                    "file_sha256": file_sha,
                    "record_sha256": actual_raw_sha,
                    "resolved_raw_path": resolved_raw_rel,
                    "raw_verification_status": raw_reason,
                    "text_availability_status": text_status,
                    "has_full_text": has_ft,
                    "has_claims": has_claims,
                    "claims_count": claims_count,
                    "source_name": source_name,
                    "dataset_version": dataset_version,
                    "document_source_uri": doc_uri or None,
                    "document_uri_verification_status": doc_uri_status,
                    "family_id": fam_id,
                    "family_verification_status": fam_status,
                }

                # Prefer CLAIMS_AND_DESCRIPTION_VERIFIED over DESCRIPTION_AVAILABLE if duplicated
                existing = fulltext_pubs.get(pub)
                if existing is None or (has_claims > existing["has_claims"]):
                    fulltext_pubs[pub] = entry

    return fulltext_pubs, quarantined_records


def get_local_fulltext_patents(
    project_root: Optional[Path] = None,
    corpus_paths: Optional[list[Path]] = None,
) -> dict[str, dict[str, Any]]:
    """
    Returns verified local full-text records keyed by publication_number.
    Fail-closed: records missing valid identity, claims, or physical raw SHA-256 are excluded.
    """
    fulltext_pubs, _ = inspect_local_fulltext_patents(
        project_root=project_root,
        corpus_paths=corpus_paths,
    )
    return fulltext_pubs


def check_identity_compatibility(
    meta_app_num: str,
    meta_kind: str,
    local_entry: dict[str, Any],
) -> tuple[bool, str]:
    """
    Compares normalized application numbers and verified document kinds between
    a catalog metadata row and a local full-text candidate.
    Format differences ('US14/912,345' vs '14912345') match cleanly; real mismatches fail closed.
    """
    norm_meta_app = normalize_application_number(meta_app_num)
    norm_local_app = local_entry.get("normalized_application_number") or normalize_application_number(
        local_entry.get("application_number", "")
    )
    if not norm_meta_app or not norm_local_app:
        return False, "MISSING_APPLICATION_NUMBER_IN_IDENTITY_CHECK"
    if norm_meta_app != norm_local_app:
        return False, f"APPLICATION_NUMBER_CONFLICT:{norm_meta_app}!={norm_local_app}"

    local_kind = str(local_entry.get("document_kind") or "DOCUMENT_KIND_UNVERIFIED").upper()
    m_kind = str(meta_kind or "DOCUMENT_KIND_UNVERIFIED").upper()
    if (
        m_kind != "DOCUMENT_KIND_UNVERIFIED"
        and local_kind != "DOCUMENT_KIND_UNVERIFIED"
        and m_kind != local_kind
    ):
        return False, f"DOCUMENT_KIND_CONFLICT:{m_kind}!={local_kind}"

    return True, "IDENTITY_COMPATIBLE"


class HUPDAdapter:
    """Adapter to ingest HUPD metadata feather and synchronize local full-text corpora."""

    def __init__(
        self,
        db_path: Path,
        project_root: Optional[Path] = None,
        local_corpus_paths: Optional[list[Path]] = None,
    ):
        self.db_path = Path(db_path)
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.fulltext_index, self.quarantined_local_records = inspect_local_fulltext_patents(
            project_root=self.project_root,
            corpus_paths=local_corpus_paths,
        )

    def ingest(
        self,
        feather_path: Path,
        batch_size: int = 2000,
        sync_local_non_overlapping: bool = True,
    ) -> dict[str, Any]:
        start_time = datetime.now(timezone.utc)
        run_id = f"RUN_HUPD_{start_time.strftime('%Y%m%d_%H%M%S_%f')}"

        if not feather_path.exists():
            raise FileNotFoundError(f"Source feather file not found: {feather_path}")

        file_bytes = feather_path.read_bytes()
        source_sha = hashlib.sha256(file_bytes).hexdigest()
        df = pd.read_feather(feather_path)
        total_source_records = len(df)

        conn = get_db_connection(self.db_path)
        init_catalog_schema(conn)

        imported_count = 0
        duplicate_count = 0
        rejected_count = 0
        rejected_reasons: dict[str, int] = {}
        domain_tag_counts: dict[str, int] = {}
        overlap_fulltext_count = 0
        overlap_claims_count = 0
        identity_conflicts: list[dict[str, Any]] = []

        existing_pubs = set(
            row[0] for row in conn.execute("SELECT publication_number FROM patent_documents;").fetchall()
        )

        doc_batch = []
        source_batch = []
        class_batch = []
        domain_batch = []
        fts_batch = []
        conflict_batch = []

        now_iso = datetime.now(timezone.utc).isoformat()
        hupd_dataset_uri = "https://huggingface.co/datasets/HUPD/hupd"
        hupd_source_name = "HUPD: Harvard USPTO Patent Dataset (sample-jan-2016)"

        for idx, row in df.iterrows():
            earliest_pub = str(row.get("earliest_pgpub_number", "") or "").strip()
            raw_pub = str(row.get("publication_number", "") or "").strip()

            if earliest_pub and earliest_pub.lower() not in {"nan", "none"}:
                pub_num = earliest_pub.upper()
            elif raw_pub and raw_pub.lower() not in {"nan", "none"}:
                pub_num = raw_pub.split("-")[0].strip().upper()
            else:
                rejected_count += 1
                rejected_reasons["MISSING_PUBLICATION_NUMBER"] = rejected_reasons.get("MISSING_PUBLICATION_NUMBER", 0) + 1
                continue

            is_valid_pub, kind_code, jurisdiction = validate_publication_identity(pub_num)
            if not is_valid_pub:
                rejected_count += 1
                rejected_reasons["INVALID_PUBLICATION_NUMBER"] = rejected_reasons.get("INVALID_PUBLICATION_NUMBER", 0) + 1
                continue

            app_num = str(row.get("application_number", "") or "").strip()
            if not validate_application_number(app_num, pub_num):
                rejected_count += 1
                rejected_reasons["INVALID_APPLICATION_NUMBER"] = rejected_reasons.get("INVALID_APPLICATION_NUMBER", 0) + 1
                continue

            title = str(row.get("invention_title", "") or "").strip()
            if not title or title.lower() in {"nan", "none"}:
                rejected_count += 1
                rejected_reasons["MISSING_TITLE"] = rejected_reasons.get("MISSING_TITLE", 0) + 1
                continue

            if pub_num in existing_pubs:
                duplicate_count += 1
                continue

            doc_type = str(row.get("application_invention_type", "Utility") or "Utility").strip()

            filing_date_val = row.get("filing_date")
            filing_date_str = str(filing_date_val)[:10] if pd.notnull(filing_date_val) else ""

            pub_date_val = row.get("date_application_published") or row.get("earliest_pgpub_date")
            pub_date_str = str(pub_date_val)[:10] if pd.notnull(pub_date_val) else ""

            issue_date_val = row.get("patent_issue_date")
            issue_date_str = str(issue_date_val)[:10] if pd.notnull(issue_date_val) else None

            patent_num_val = row.get("patent_number")
            patent_num_str = (
                str(patent_num_val).strip()
                if pd.notnull(patent_num_val) and str(patent_num_val).lower() not in {"nan", "none", ""}
                else None
            )

            locator = f"feather_row:{idx}"
            # Check overlap with local full-text index (Gate A2 + A3 + R01 K2 identity check)
            ft_entry = self.fulltext_index.get(pub_num)
            ft_linked = False
            if ft_entry:
                compat, conflict_reason = check_identity_compatibility(app_num, kind_code, ft_entry)
                if compat:
                    ft_linked = True
                    has_full_text = ft_entry["has_full_text"]
                    has_claims = ft_entry["has_claims"]
                    claims_count = ft_entry["claims_count"]
                    full_text_path = ft_entry["local_path"]
                    full_text_rec_id = f"{ft_entry['local_path']}#line:{ft_entry['line_number']}"
                    text_status = ft_entry["text_availability_status"]
                    fetch_status_val = text_status
                    abstract_text = (ft_entry["record"].get("abstract") or "").strip()
                    doc_uri = ft_entry["document_source_uri"]
                    doc_uri_status = ft_entry["document_uri_verification_status"]
                    id_verif_status = "LOCAL_RAW_MIRROR_VERIFIED" if ft_entry["record_sha256"] else "FORMAT_VALID_UNVERIFIED_EXTERNAL"
                    fam_id = ft_entry["family_id"]
                    fam_status = ft_entry["family_verification_status"]
                    rec_sha = ft_entry["record_sha256"]
                    if has_full_text:
                        overlap_fulltext_count += 1
                    if has_claims:
                        overlap_claims_count += 1
                else:
                    # K2: Do NOT link conflicting full-text record; quarantine & record conflict!
                    has_full_text = 0
                    has_claims = 0
                    claims_count = 0
                    full_text_path = None
                    full_text_rec_id = None
                    text_status = TEXT_STATUS_METADATA_ONLY
                    fetch_status_val = TEXT_STATUS_SOURCE_IDENTITY_CONFLICT
                    abstract_text = ""
                    doc_uri = None
                    doc_uri_status = "NO_INDIVIDUAL_DOCUMENT_URI_IN_FEATHER"
                    id_verif_status = TEXT_STATUS_SOURCE_IDENTITY_CONFLICT
                    fam_id = None
                    fam_status = "UNKNOWN"
                    rec_sha = None
                    local_rec_loc = f"{ft_entry['local_path']}#line:{ft_entry['line_number']}"
                    conflict_batch.append((
                        pub_num,
                        app_num,
                        ft_entry.get("application_number", ""),
                        kind_code,
                        ft_entry.get("document_kind", ""),
                        conflict_reason,
                        locator,
                        local_rec_loc,
                        now_iso,
                    ))
                    identity_conflicts.append({
                        "publication_number": pub_num,
                        "metadata_application_number": app_num,
                        "local_application_number": ft_entry.get("application_number", ""),
                        "conflict_reason": conflict_reason,
                        "metadata_locator": locator,
                        "local_locator": local_rec_loc,
                    })
            else:
                has_full_text = 0
                has_claims = 0
                claims_count = 0
                full_text_path = None
                full_text_rec_id = None
                text_status = TEXT_STATUS_METADATA_ONLY
                fetch_status_val = TEXT_STATUS_METADATA_ONLY
                abstract_text = ""
                doc_uri = None
                doc_uri_status = "NO_INDIVIDUAL_DOCUMENT_URI_IN_FEATHER"
                id_verif_status = "FORMAT_VALID_UNVERIFIED_EXTERNAL"
                fam_id = None
                fam_status = "UNKNOWN"
                rec_sha = None

            # Parse CPC & IPC codes safely across heterogeneous column types (Gate A5)
            cpcs = parse_classification_codes(row.get("cpc_labels"))
            main_cpcs = parse_classification_codes(row.get("main_cpc_label"))
            for mc in reversed(main_cpcs):
                if mc in cpcs:
                    cpcs.remove(mc)
                cpcs.insert(0, mc)

            ipcs = parse_classification_codes(row.get("ipcr_labels"))
            main_ipcs = parse_classification_codes(row.get("main_ipcr_label"))
            for mi in reversed(main_ipcs):
                if mi in ipcs:
                    ipcs.remove(mi)
                ipcs.insert(0, mi)

            doc_batch.append((
                pub_num,
                app_num,
                kind_code,
                doc_type,
                title,
                abstract_text,
                filing_date_str,
                pub_date_str,
                issue_date_str,
                patent_num_str,
                jurisdiction,
                hupd_source_name,
                hupd_dataset_uri,
                hupd_dataset_uri,
                doc_uri,
                doc_uri_status,
                app_num,
                locator,
                source_sha,
                source_sha,
                rec_sha,
                "sample-jan-2016",
                id_verif_status,
                fam_id,
                fam_status,
                has_full_text,
                has_claims,
                claims_count,
                full_text_path,
                full_text_rec_id,
                text_status,
                fetch_status_val,
                now_iso,
                now_iso,
            ))

            # Record primary metadata source provenance
            source_batch.append((
                pub_num,
                "METADATA_CATALOG",
                hupd_source_name,
                "sample-jan-2016",
                hupd_dataset_uri,
                None,
                "NO_INDIVIDUAL_DOCUMENT_URI_IN_FEATHER",
                app_num,
                locator,
                source_sha,
                None,
                None,
                TEXT_STATUS_METADATA_ONLY,
                now_iso,
            ))

            # If compatible overlapping local fulltext exists, record second source without duplicating document
            if ft_linked and ft_entry:
                source_batch.append((
                    pub_num,
                    "LOCAL_FULLTEXT",
                    ft_entry["source_name"],
                    ft_entry["dataset_version"],
                    hupd_dataset_uri,
                    ft_entry["document_source_uri"],
                    ft_entry["document_uri_verification_status"],
                    pub_num,
                    f"{ft_entry['local_path']}#line:{ft_entry['line_number']}",
                    ft_entry["file_sha256"],
                    ft_entry["record_sha256"],
                    ft_entry["local_path"],
                    ft_entry["text_availability_status"],
                    now_iso,
                ))

            for i, cpc in enumerate(cpcs):
                class_batch.append((pub_num, "CPC", cpc, normalize_classification_for_comparison(cpc), 1 if i == 0 else 0))

            for i, ipc in enumerate(ipcs):
                class_batch.append((pub_num, "IPC", ipc, normalize_classification_for_comparison(ipc), 1 if i == 0 else 0))

            # Multi-Label Domain Tagging (CPC + IPC + Title + Abstract if available)
            tags = classify_document(title=title, cpc_codes=cpcs, ipc_codes=ipcs, abstract=abstract_text)
            for t in tags:
                d_id = t["domain_id"]
                domain_tag_counts[d_id] = domain_tag_counts.get(d_id, 0) + 1
                domain_batch.append((
                    pub_num,
                    d_id,
                    t["domain_name"],
                    t["tag_confidence"],
                    t["assigned_by"],
                    t.get("evidence_sources", ""),
                ))

            fts_batch.append((pub_num, title, abstract_text, " ".join(cpcs)))

            existing_pubs.add(pub_num)
            imported_count += 1

            if len(doc_batch) >= batch_size:
                self._flush_batch(conn, doc_batch, source_batch, class_batch, domain_batch, fts_batch, conflict_batch)
                doc_batch.clear()
                source_batch.clear()
                class_batch.clear()
                domain_batch.clear()
                fts_batch.clear()
                conflict_batch.clear()

        if doc_batch or conflict_batch:
            self._flush_batch(conn, doc_batch, source_batch, class_batch, domain_batch, fts_batch, conflict_batch)

        local_sync_stats = {"linked_existing": 0, "inserted_new": 0, "rejected": 0, "identity_conflicts": []}
        if sync_local_non_overlapping:
            already_conflicted = {c["publication_number"] for c in identity_conflicts}
            local_sync_stats = self._sync_local_patents_on_conn(
                conn, now_iso, skip_conflict_pubs=already_conflicted
            )
            identity_conflicts.extend(local_sync_stats.get("identity_conflicts", []))

        completed_time = datetime.now(timezone.utc)
        elapsed_sec = (completed_time - start_time).total_seconds()

        conn.execute(
            """
            INSERT OR REPLACE INTO patent_ingestion_runs (
                run_id, source_file, source_records_count, imported_count,
                rejected_count, duplicate_count, started_at, completed_at,
                run_status, provenance_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                run_id,
                feather_path.name,
                total_source_records,
                imported_count,
                rejected_count,
                duplicate_count,
                start_time.isoformat(),
                completed_time.isoformat(),
                "COMPLETED_SUCCESS",
                (
                    f"HUPD imported={imported_count}, overlap_ft={overlap_fulltext_count} "
                    f"(claims={overlap_claims_count}), local_new={local_sync_stats['inserted_new']}, "
                    f"conflicts={len(identity_conflicts)}, quarantined={len(self.quarantined_local_records)} in {elapsed_sec:.2f}s."
                ),
            ),
        )
        conn.commit()
        conn.close()

        return {
            "run_id": run_id,
            "source_file": feather_path.name,
            "source_records_count": total_source_records,
            "imported_count": imported_count,
            "rejected_count": rejected_count,
            "rejected_reasons": rejected_reasons,
            "duplicate_count": duplicate_count,
            "overlap_fulltext_count": overlap_fulltext_count,
            "overlap_claims_count": overlap_claims_count,
            "local_non_overlapping_inserted": local_sync_stats["inserted_new"],
            "local_existing_updated": local_sync_stats["linked_existing"],
            "identity_conflicts_count": len(identity_conflicts),
            "identity_conflicts": identity_conflicts,
            "quarantined_local_records_count": len(self.quarantined_local_records),
            "quarantined_local_records": self.quarantined_local_records,
            "domain_distribution": domain_tag_counts,
            "elapsed_seconds": round(elapsed_sec, 2),
        }

    def sync_local_fulltext_patents(self) -> dict[str, Any]:
        """
        Synchronizes all local full-text patents into an existing SQLite catalog:
        - Checks normalized application number & document kind before linking full text.
        - Records SOURCE_IDENTITY_CONFLICT instead of wrongly linking conflicting documents.
        - Inserts non-overlapping local patents into catalog only when strictly valid.
        """
        conn = get_db_connection(self.db_path)
        init_catalog_schema(conn)
        now_iso = datetime.now(timezone.utc).isoformat()
        stats = self._sync_local_patents_on_conn(conn, now_iso)
        conn.commit()
        conn.close()
        return stats

    def _sync_local_patents_on_conn(
        self,
        conn: sqlite3.Connection,
        now_iso: str,
        skip_conflict_pubs: Optional[set[str]] = None,
    ) -> dict[str, Any]:
        cur = conn.cursor()
        skip_conflicts = skip_conflict_pubs or set()
        existing_meta_map: dict[str, tuple[str, str, str]] = {
            row[0]: (str(row[1] or ""), str(row[2] or "DOCUMENT_KIND_UNVERIFIED"), str(row[3] or ""))
            for row in cur.execute(
                "SELECT publication_number, application_number, document_kind, source_record_locator FROM patent_documents;"
            ).fetchall()
        }
        existing_conflict_pubs = set(
            row[0] for row in cur.execute("SELECT DISTINCT publication_number FROM patent_identity_conflicts;").fetchall()
        )
        fts_pubs = set(
            row[0] for row in cur.execute("SELECT publication_number FROM patent_fts;").fetchall()
        )

        linked_existing = 0
        inserted_new = 0
        rejected = 0
        identity_conflicts: list[dict[str, Any]] = []

        doc_batch = []
        source_batch = []
        class_batch = []
        domain_batch = []
        fts_batch = []
        conflict_batch = []

        for pub_num, entry in self.fulltext_index.items():
            rec = entry["record"]
            is_valid_pub, parsed_kind, jurisdiction = validate_publication_identity(pub_num)
            if not is_valid_pub:
                rejected += 1
                continue

            kind_code = str(rec.get("document_kind") or parsed_kind).strip().upper()
            app_num = str(rec.get("application_number") or "").strip()
            if not validate_application_number(app_num, pub_num):
                # Never fabricate 'APP_UNVERIFIED' and treat as verified
                rejected += 1
                continue

            title = str(rec.get("title") or "").strip()
            abstract_text = str(rec.get("abstract") or "").strip()
            cpcs = parse_classification_codes(rec.get("cpc_codes"))
            ipcs = parse_classification_codes(rec.get("ipc_codes"))

            locator = f"{entry['local_path']}#line:{entry['line_number']}"
            dataset_uri = (
                "https://huggingface.co/datasets/HUPD/hupd"
                if "HUPD" in entry["source_name"]
                else f"local://{entry['local_path']}"
            )

            if pub_num in existing_meta_map:
                existing_app, existing_kind, existing_loc = existing_meta_map[pub_num]
                compat, conflict_reason = check_identity_compatibility(existing_app, existing_kind, entry)
                if not compat:
                    if pub_num in skip_conflicts or pub_num in existing_conflict_pubs:
                        continue
                    cur.execute(
                        """
                        UPDATE patent_documents
                        SET identity_verification_status = ?,
                            fetch_status = ?,
                            updated_at = ?
                        WHERE publication_number = ?;
                        """,
                        (
                            TEXT_STATUS_SOURCE_IDENTITY_CONFLICT,
                            TEXT_STATUS_SOURCE_IDENTITY_CONFLICT,
                            now_iso,
                            pub_num,
                        ),
                    )
                    conflict_batch.append((
                        pub_num,
                        existing_app,
                        app_num,
                        existing_kind,
                        kind_code,
                        conflict_reason,
                        existing_loc,
                        locator,
                        now_iso,
                    ))
                    identity_conflicts.append({
                        "publication_number": pub_num,
                        "metadata_application_number": existing_app,
                        "local_application_number": app_num,
                        "conflict_reason": conflict_reason,
                        "metadata_locator": existing_loc,
                        "local_locator": locator,
                    })
                    continue

                # Update existing catalog row if not yet linked or upgrade quality
                cur.execute(
                    """
                    UPDATE patent_documents
                    SET has_full_text = ?,
                        has_claims = ?,
                        claims_count = ?,
                        full_text_local_path = ?,
                        full_text_record_id = ?,
                        text_availability_status = ?,
                        fetch_status = ?,
                        identity_verification_status = ?,
                        document_source_uri = COALESCE(document_source_uri, ?),
                        source_record_sha256 = COALESCE(source_record_sha256, ?),
                        updated_at = ?
                    WHERE publication_number = ?;
                    """,
                    (
                        entry["has_full_text"],
                        entry["has_claims"],
                        entry["claims_count"],
                        entry["local_path"],
                        locator,
                        entry["text_availability_status"],
                        entry["text_availability_status"],
                        "LOCAL_RAW_MIRROR_VERIFIED" if entry["record_sha256"] else "FORMAT_VALID_UNVERIFIED_EXTERNAL",
                        entry["document_source_uri"],
                        entry["record_sha256"],
                        now_iso,
                        pub_num,
                    ),
                )
                source_batch.append((
                    pub_num,
                    "LOCAL_FULLTEXT",
                    entry["source_name"],
                    entry["dataset_version"],
                    dataset_uri,
                    entry["document_source_uri"],
                    entry["document_uri_verification_status"],
                    pub_num,
                    locator,
                    entry["file_sha256"],
                    entry["record_sha256"],
                    entry["local_path"],
                    entry["text_availability_status"],
                    now_iso,
                ))
                linked_existing += 1
            else:
                filing_date = str(rec.get("filing_date") or "")[:10]
                pub_date = str(rec.get("publication_date") or "")[:10]
                id_verif = "LOCAL_RAW_MIRROR_VERIFIED" if entry["record_sha256"] else "FORMAT_VALID_UNVERIFIED_EXTERNAL"

                doc_batch.append((
                    pub_num,
                    app_num,
                    kind_code,
                    "Utility",
                    title,
                    abstract_text,
                    filing_date,
                    pub_date,
                    None,
                    pub_num if kind_code.startswith("B") else None,
                    jurisdiction,
                    entry["source_name"],
                    entry["document_source_uri"] or dataset_uri,
                    dataset_uri,
                    entry["document_source_uri"],
                    entry["document_uri_verification_status"],
                    pub_num,
                    locator,
                    entry["file_sha256"],
                    entry["file_sha256"],
                    entry["record_sha256"],
                    entry["dataset_version"],
                    id_verif,
                    entry["family_id"],
                    entry["family_verification_status"],
                    entry["has_full_text"],
                    entry["has_claims"],
                    entry["claims_count"],
                    entry["local_path"],
                    locator,
                    entry["text_availability_status"],
                    entry["text_availability_status"],
                    now_iso,
                    now_iso,
                ))
                source_batch.append((
                    pub_num,
                    "LOCAL_FULLTEXT",
                    entry["source_name"],
                    entry["dataset_version"],
                    dataset_uri,
                    entry["document_source_uri"],
                    entry["document_uri_verification_status"],
                    pub_num,
                    locator,
                    entry["file_sha256"],
                    entry["record_sha256"],
                    entry["local_path"],
                    entry["text_availability_status"],
                    now_iso,
                ))
                for i, cpc in enumerate(cpcs):
                    class_batch.append((pub_num, "CPC", cpc, normalize_classification_for_comparison(cpc), 1 if i == 0 else 0))
                for i, ipc in enumerate(ipcs):
                    class_batch.append((pub_num, "IPC", ipc, normalize_classification_for_comparison(ipc), 1 if i == 0 else 0))

                tags = classify_document(title=title, cpc_codes=cpcs, ipc_codes=ipcs, abstract=abstract_text)
                for t in tags:
                    domain_batch.append((
                        pub_num,
                        t["domain_id"],
                        t["domain_name"],
                        t["tag_confidence"],
                        t["assigned_by"],
                        t.get("evidence_sources", ""),
                    ))

                if pub_num not in fts_pubs:
                    fts_batch.append((pub_num, title, abstract_text, " ".join(cpcs)))
                    fts_pubs.add(pub_num)

                existing_meta_map[pub_num] = (app_num, kind_code, locator)
                inserted_new += 1

        self._flush_batch(conn, doc_batch, source_batch, class_batch, domain_batch, fts_batch, conflict_batch)
        return {
            "linked_existing": linked_existing,
            "inserted_new": inserted_new,
            "rejected": rejected,
            "identity_conflicts_count": len(identity_conflicts),
            "identity_conflicts": identity_conflicts,
        }

    def _flush_batch(
        self,
        conn: sqlite3.Connection,
        doc_batch: list[tuple],
        source_batch: list[tuple],
        class_batch: list[tuple],
        domain_batch: list[tuple],
        fts_batch: list[tuple],
        conflict_batch: Optional[list[tuple]] = None,
    ) -> None:
        cur = conn.cursor()
        if doc_batch:
            cur.executemany(
                """
                INSERT OR IGNORE INTO patent_documents (
                    publication_number, application_number, document_kind, document_type,
                    title, abstract, filing_date, publication_date, patent_issue_date,
                    grant_patent_number, jurisdiction, source_name, source_uri,
                    dataset_source_uri, document_source_uri, document_uri_verification_status,
                    source_record_id, source_record_locator, source_sha256, source_file_sha256,
                    source_record_sha256, dataset_version, identity_verification_status,
                    family_id, family_verification_status, has_full_text, has_claims,
                    claims_count, full_text_local_path, full_text_record_id,
                    text_availability_status, fetch_status, imported_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                doc_batch,
            )

        if source_batch:
            cur.executemany(
                """
                INSERT OR IGNORE INTO patent_sources (
                    publication_number, source_role, source_name, dataset_version,
                    dataset_source_uri, document_source_uri, document_uri_verification_status,
                    source_record_id, source_record_locator, source_file_sha256,
                    source_record_sha256, local_path, text_availability_status, added_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                source_batch,
            )

        if class_batch:
            cur.executemany(
                """
                INSERT OR IGNORE INTO patent_classifications (
                    publication_number, classification_type, classification_code,
                    normalized_code, is_primary
                ) VALUES (?, ?, ?, ?, ?);
                """,
                class_batch,
            )

        if domain_batch:
            cur.executemany(
                """
                INSERT OR IGNORE INTO patent_domain_tags (
                    publication_number, domain_id, domain_name, tag_confidence,
                    assigned_by, evidence_sources
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                domain_batch,
            )

        if fts_batch:
            cur.executemany(
                """
                INSERT INTO patent_fts (publication_number, title, abstract, cpc_codes)
                VALUES (?, ?, ?, ?);
                """,
                fts_batch,
            )

        if conflict_batch:
            cur.executemany(
                """
                INSERT INTO patent_identity_conflicts (
                    publication_number, metadata_application_number, local_application_number,
                    metadata_document_kind, local_document_kind, conflict_reason,
                    metadata_locator, local_locator, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                conflict_batch,
            )
        conn.commit()
