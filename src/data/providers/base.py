"""
Patent Discovery and Retrieval Provider Contracts (PAT-0600-D01 / PAT-0610-D01 Gates A3, A8).

Defines standard interfaces for patent data providers:
- Guarantees SQLite connections are closed cleanly even on error (try/finally).
- HUPDLocalProvider.fetch_fulltext() resolves and reads the real patent full-text JSONL record,
  returning genuine title, abstract, description, claims, claims availability, and provenance
  (or explicit FULLTEXT_UNAVAILABLE / FILE_MISSING status).
- Local vs External provider segregation adhering to local-first zero-cost rules.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class ProviderAccessStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    API_KEY_REQUIRED = "API_KEY_REQUIRED"
    ACCESS_BLOCKED = "ACCESS_BLOCKED"
    LICENSE_REVIEW_REQUIRED = "LICENSE_REVIEW_REQUIRED"
    CONSENT_REQUIRED = "CONSENT_REQUIRED"
    UNSUPPORTED = "UNSUPPORTED"
    RATE_LIMITED = "RATE_LIMITED"
    OFFLINE = "OFFLINE"
    LOCAL_ONLY = "LOCAL_ONLY"
    DEPRECATED = "DEPRECATED"


@dataclass
class DiscoveryResult:
    """Standardized result schema across heterogeneous patent providers."""
    identifier: str
    title: str
    snippet: Optional[str]
    jurisdiction: str
    provider_name: str
    source_uri: Optional[str] = None
    has_full_text: bool = False
    has_claims: bool = False
    text_availability_status: str = "METADATA_ONLY"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BasePatentProvider(ABC):
    """Abstract base class for all patent metadata and full-text providers."""

    name: str = "BasePatentProvider"
    provider_type: str = "ABSTRACT"
    version: str = "1.0.0"

    @abstractmethod
    def check_access(self) -> ProviderAccessStatus:
        """Verifies network/disk accessibility, credentials, and API rate limits."""
        pass

    @abstractmethod
    def discover(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[DiscoveryResult]:
        """Discovers candidate patents matching the query and filters."""
        pass

    @abstractmethod
    def fetch_metadata(self, identifier: str) -> Optional[dict[str, Any]]:
        """Retrieves structured bibliographic metadata for a patent document."""
        pass

    @abstractmethod
    def fetch_fulltext(self, identifier: str) -> Optional[dict[str, Any]]:
        """Retrieves full description, claims, and source provenance if available."""
        pass

    @abstractmethod
    def report_status(self) -> dict[str, Any]:
        """Reports diagnostic status, operational mode, and quota usage."""
        pass


class HUPDLocalProvider(BasePatentProvider):
    """Local SQLite FTS5 + Verified JSONL Full-Text Provider."""

    name: str = "HUPDLocalProvider"
    provider_type: str = "LOCAL_DATABASE"
    version: str = "2.0.0"

    def __init__(self, db_path: Optional[Path] = None, project_root: Optional[Path] = None):
        from src.retrieval.catalog_search import PatentCatalogSearcher, DEFAULT_DB_PATH
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.searcher = PatentCatalogSearcher(db_path=self.db_path)

    def check_access(self) -> ProviderAccessStatus:
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            return ProviderAccessStatus.AVAILABLE
        return ProviderAccessStatus.OFFLINE

    def discover(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[DiscoveryResult]:
        domain_id = filters.get("domain_id") if filters else None
        match_mode = filters.get("match_mode", "OR") if filters else "OR"
        results, _ = self.searcher.search(
            query=query,
            domain_id=domain_id,
            match_mode=match_mode,
            limit=limit,
            offset=offset,
        )

        discovery_items = []
        for r in results:
            discovery_items.append(
                DiscoveryResult(
                    identifier=r.publication_number,
                    title=r.title,
                    snippet=f"Filing: {r.filing_date} | CPC: {', '.join(r.cpc_codes[:3])}",
                    jurisdiction="US",
                    provider_name=self.name,
                    source_uri=r.document_source_uri,
                    has_full_text=r.has_full_text,
                    has_claims=r.has_claims,
                    text_availability_status=r.text_availability_status,
                    metadata=r.to_dict(),
                )
            )
        return discovery_items

    def fetch_metadata(self, identifier: str) -> Optional[dict[str, Any]]:
        conn = self.searcher._get_connection(read_only=True)
        try:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT * FROM patent_documents WHERE publication_number = ?;",
                (identifier.strip().upper(),),
            ).fetchone()
            if not row:
                return None
            meta = dict(row)
            sources = [
                dict(s) for s in cur.execute(
                    "SELECT * FROM patent_sources WHERE publication_number = ?;",
                    (meta["publication_number"],),
                ).fetchall()
            ]
            meta["sources"] = sources
            return meta
        finally:
            conn.close()

    def fetch_fulltext(self, identifier: str) -> dict[str, Any]:
        """
        Retrieves the real patent full-text document (title, abstract, description, claims)
        from local JSONL storage with fail-closed integrity verification:
        - Rejects path traversal outside project_root.
        - Verifies JSONL file SHA-256 against catalog provenance (patent_sources).
        - Fails closed on corrupt JSONL, missing source provenance, or application ID conflicts.
        - Verifies record quality & raw mirror SHA-256 instead of returning stale VERIFIED status.
        """
        from src.data.catalog_sources.hupd_adapter import (
            SHA256_HEX_PATTERN,
            TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED,
            TEXT_STATUS_DESCRIPTION_AVAILABLE,
            TEXT_STATUS_HTML_SNIPPET_VERIFIED,
            TEXT_STATUS_NEEDS_SOURCE_REVIEW,
            TEXT_STATUS_SOURCE_IDENTITY_CONFLICT,
            evaluate_local_record_quality,
            normalize_application_number,
        )

        pub = identifier.strip().upper()
        meta = self.fetch_metadata(pub)
        if not meta:
            return {
                "publication_number": pub,
                "status": "DOCUMENT_NOT_FOUND",
                "text_availability_status": "FULLTEXT_UNAVAILABLE",
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "document": None,
            }

        local_rel = meta.get("full_text_local_path")
        if not meta.get("has_full_text") or not local_rel:
            return {
                "publication_number": pub,
                "status": "FULLTEXT_UNAVAILABLE",
                "text_availability_status": meta.get("text_availability_status", "METADATA_ONLY"),
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "document": None,
                "metadata": meta,
            }

        root_resolved = self.project_root.resolve()
        raw_path = Path(local_rel)
        target_path = raw_path if raw_path.is_absolute() else (root_resolved / raw_path)
        try:
            resolved_target = target_path.resolve()
            resolved_target.relative_to(root_resolved)
        except ValueError:
            return {
                "publication_number": pub,
                "status": "FULLTEXT_PATH_OUTSIDE_ROOT",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"Path traversal blocked outside project_root: {local_rel}",
                "document": None,
            }

        if not resolved_target.exists() or not resolved_target.is_file():
            return {
                "publication_number": pub,
                "status": "FULLTEXT_FILE_MISSING",
                "text_availability_status": "FULLTEXT_UNAVAILABLE",
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"Referenced local fulltext file does not exist: {resolved_target}",
                "document": None,
            }

        # Extract expected JSONL file SHA-256 and raw mirror SHA-256 from LOCAL_FULLTEXT source evidence
        ft_sources = [s for s in meta.get("sources", []) if s.get("source_role") == "LOCAL_FULLTEXT"]
        if not ft_sources:
            return {
                "publication_number": pub,
                "status": "MISSING_SOURCE_PROVENANCE",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": "No LOCAL_FULLTEXT provenance row found in patent_sources.",
                "document": None,
            }

        expected_file_sha = str(ft_sources[0].get("source_file_sha256") or "").strip().lower()
        expected_rec_sha = str(
            ft_sources[0].get("source_record_sha256") or meta.get("source_record_sha256") or ""
        ).strip().lower()

        if not SHA256_HEX_PATTERN.match(expected_file_sha):
            return {
                "publication_number": pub,
                "status": "MISSING_EXPECTED_FILE_HASH",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": "Expected JSONL source_file_sha256 missing or invalid.",
                "document": None,
            }

        actual_file_sha = hashlib.sha256(resolved_target.read_bytes()).hexdigest().lower()
        if actual_file_sha != expected_file_sha:
            return {
                "publication_number": pub,
                "status": "FULLTEXT_FILE_HASH_MISMATCH",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"JSONL SHA-256 mismatch: expected={expected_file_sha}, actual={actual_file_sha}",
                "document": None,
            }

        matched_doc: Optional[dict[str, Any]] = None
        try:
            with open(resolved_target, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if str(rec.get("publication_number", "")).strip().upper() == pub:
                        matched_doc = rec
                        break
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return {
                "publication_number": pub,
                "status": "CORRUPT_FULLTEXT_JSONL",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"Corrupt JSONL detected: {exc}",
                "document": None,
            }

        if not matched_doc:
            return {
                "publication_number": pub,
                "status": "FULLTEXT_RECORD_NOT_IN_FILE",
                "text_availability_status": "FULLTEXT_UNAVAILABLE",
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"Publication {pub} not found inside {resolved_target}",
                "document": None,
            }

        # Verify normalized application number matches catalog metadata
        meta_norm_app = normalize_application_number(str(meta.get("application_number") or ""))
        doc_norm_app = normalize_application_number(str(matched_doc.get("application_number") or ""))
        if not meta_norm_app or not doc_norm_app or meta_norm_app != doc_norm_app:
            return {
                "publication_number": pub,
                "status": TEXT_STATUS_SOURCE_IDENTITY_CONFLICT,
                "text_availability_status": TEXT_STATUS_SOURCE_IDENTITY_CONFLICT,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"Application number conflict: meta={meta_norm_app}, doc={doc_norm_app}",
                "document": None,
            }

        # Verify raw mirror hash + record substance/claims quality
        doc_raw_sha = str(matched_doc.get("raw_source_sha256") or matched_doc.get("raw_sha256") or "").strip().lower()
        if not expected_rec_sha or doc_raw_sha != expected_rec_sha:
            return {
                "publication_number": pub,
                "status": "RAW_RECORD_HASH_MISMATCH",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": "Record raw SHA-256 missing or mismatched against catalog provenance.",
                "document": None,
            }

        computed_status, has_ft_int, has_claims_int, claims_cnt = evaluate_local_record_quality(
            matched_doc,
            project_root=self.project_root,
            require_raw_verification=True,
        )
        if computed_status == TEXT_STATUS_HTML_SNIPPET_VERIFIED:
            return {
                "publication_number": pub,
                "status": "LIMITED_HTML_SNIPPET_VERIFIED",
                "text_availability_status": TEXT_STATUS_HTML_SNIPPET_VERIFIED,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "verification_scope": "HTML_SNIPPET_ONLY",
                "error": "HTML mirror verified only via title and leading snippets; excluded from evidence-grade operations.",
                "document": None,
            }
        if has_ft_int != 1:
            return {
                "publication_number": pub,
                "status": "FULLTEXT_QUALITY_VERIFICATION_FAILED",
                "text_availability_status": TEXT_STATUS_NEEDS_SOURCE_REVIEW,
                "has_full_text": False,
                "has_claims": False,
                "claims_count": 0,
                "rag_evidence_eligible": False,
                "error": f"Record failed live full-text/raw verification ({computed_status}).",
                "document": None,
            }

        description_text = (matched_doc.get("description") or matched_doc.get("description_text") or "").strip()
        claims_list = matched_doc.get("claims") or []
        rag_ok = computed_status in {TEXT_STATUS_CLAIMS_AND_DESCRIPTION_VERIFIED, TEXT_STATUS_DESCRIPTION_AVAILABLE}

        return {
            "publication_number": pub,
            "status": "AVAILABLE",
            "text_availability_status": computed_status,
            "has_full_text": True,
            "has_claims": bool(has_claims_int),
            "claims_count": claims_cnt,
            "rag_evidence_eligible": rag_ok,
            "local_path": local_rel,
            "source_file_sha256": actual_file_sha,
            "document": {
                "publication_number": pub,
                "application_number": matched_doc.get("application_number") or meta.get("application_number"),
                "title": matched_doc.get("title") or meta.get("title"),
                "abstract": matched_doc.get("abstract") or "",
                "background": matched_doc.get("background") or "",
                "description": description_text,
                "claims": claims_list if has_claims_int else [],
                "cpc_codes": matched_doc.get("cpc_codes") or [],
                "ipc_codes": matched_doc.get("ipc_codes") or [],
                "source_name": matched_doc.get("source_name") or meta.get("source_name"),
                "source_url": matched_doc.get("source_url") or meta.get("document_source_uri"),
                "raw_sha256": doc_raw_sha,
            },
        }

    def report_status(self) -> dict[str, Any]:
        access = self.check_access()
        stats = self.searcher.get_catalog_stats() if access == ProviderAccessStatus.AVAILABLE else {}
        return {
            "provider_name": self.name,
            "provider_type": self.provider_type,
            "access_status": access.value,
            "database_path": str(self.db_path),
            "total_records": stats.get("total_documents", 0),
            "fulltext_records": stats.get("has_full_text_count", 0),
            "claims_verified_records": stats.get("claims_and_description_verified_count", 0),
            "zero_cost_compliant": True,
        }


class PatentsViewProvider(BasePatentProvider):
    """
    Legacy PatentsView API (search.patentsview.org/api/v1) contract stub.
    Official notice: Legacy PatentsView endpoints were retired/consolidated into the
    USPTO Open Data Portal (ODP) ecosystem on March 20, 2026 (https://data.uspto.gov).
    Use USPTOOpenDataPortalProvider for active external metadata discovery.
    """

    name: str = "PatentsViewProvider"
    provider_type: str = "EXTERNAL_REST_API_DEPRECATED"
    version: str = "1.0.0"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

    def check_access(self) -> ProviderAccessStatus:
        if not self.api_key:
            return ProviderAccessStatus.API_KEY_REQUIRED
        return ProviderAccessStatus.DEPRECATED

    def discover(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[DiscoveryResult]:
        return []

    def fetch_metadata(self, identifier: str) -> Optional[dict[str, Any]]:
        return None

    def fetch_fulltext(self, identifier: str) -> dict[str, Any]:
        return {
            "publication_number": identifier.strip().upper(),
            "status": ProviderAccessStatus.DEPRECATED.value,
            "text_availability_status": "FULLTEXT_UNAVAILABLE",
            "has_full_text": False,
            "has_claims": False,
            "rag_evidence_eligible": False,
            "reason": "Legacy PatentsView API retired/migrated to USPTO Open Data Portal (api.uspto.gov).",
        }

    def report_status(self) -> dict[str, Any]:
        return {
            "provider_name": self.name,
            "provider_type": self.provider_type,
            "access_status": self.check_access().value,
            "deprecated_legacy_endpoint": True,
            "migrated_to": "USPTOOpenDataPortalProvider (https://api.uspto.gov)",
            "requires_network": True,
            "zero_cost_compliant": True,
            "note": "Legacy search.patentsview.org/api/v1 retired in 2026; superseded by USPTO ODP.",
        }


class GooglePatentsPublicProvider(BasePatentProvider):
    """
    Contract implementation for future Google Patents public data integration.
    Strictly blocked to prevent paid BigQuery/cloud costs.
    """

    name: str = "GooglePatentsPublicProvider"
    provider_type: str = "EXTERNAL_CLOUD"
    version: str = "1.0.0"

    def check_access(self) -> ProviderAccessStatus:
        return ProviderAccessStatus.LOCAL_ONLY

    def discover(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[DiscoveryResult]:
        return []

    def fetch_metadata(self, identifier: str) -> Optional[dict[str, Any]]:
        return None

    def fetch_fulltext(self, identifier: str) -> Optional[dict[str, Any]]:
        return None

    def report_status(self) -> dict[str, Any]:
        return {
            "provider_name": self.name,
            "provider_type": self.provider_type,
            "access_status": self.check_access().value,
            "requires_cloud": True,
            "zero_cost_compliant": True,
            "note": "BigQuery and paid cloud services blocked per Kalıcı Kural 11.",
        }
