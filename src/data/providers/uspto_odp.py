"""
USPTO Open Data Portal (ODP) Permitted External Patent Metadata Provider (PAT-0620-D01).

Official Documentation & Endpoint Basis:
- Portal / Docs: https://data.uspto.gov/apis
- Search Endpoint: https://api.uspto.gov/api/v1/patent/applications/search
- Authentication: Mandatory X-API-KEY header generated from a verified USPTO.gov account.
- License: U.S. Government Work (public domain in US under 17 U.S.C. 105; third-party NPL/figures excluded).
- Quotas (official): 5M metadata calls/week, 1 active sequential request per API key at a time.

Strict Safety & Privacy Contracts:
- Zero network calls without BOTH explicit user confirmation (user_confirmed=True) AND valid API key.
- Query preview/sanitization before outbound requests: confidential invention descriptions / personal data stripped/capped.
- Explicit UNSUPPORTED status for fetch_fulltext() (bibliographic metadata discovery only).
- Sequential locking, bounded timeout, bounded retries, HTTP 429 Retry-After backoff, and malformed JSON resilience.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.data.providers.base import (
    BasePatentProvider,
    DiscoveryResult,
    ProviderAccessStatus,
)

USPTO_ODP_SEARCH_URL = "https://api.uspto.gov/api/v1/patent/applications/search"
USPTO_ODP_DOCS_URL = "https://data.uspto.gov/apis"
GOOGLE_PATENTS_DOC_URI = "https://patents.google.com/patent/{pub}/en"


def preview_external_query(
    query: str,
    max_length: int = 200,
    target_endpoint: str = USPTO_ODP_SEARCH_URL,
) -> dict[str, Any]:
    """
    Sanitizes and truncates an outbound search query so emails, phone numbers, URLs, local
    paths, secrets, and ID-like tokens are stripped before external preview/confirmation.
    Explicitly warns that truncation is NOT a privacy guarantee.
    """
    raw = (query or "").strip()
    collapsed = re.sub(r"\s+", " ", raw)

    email_pattern = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
    url_or_path_pattern = re.compile(r"(?:https?://\S+|[A-Za-z]:\\[^\s]+|/(?:Users|home|tmp|var|etc)/[^\s]+)")
    secret_pattern = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|[A-Za-z0-9]{32,})\b")
    phone_pattern = re.compile(
        r"(?:\+\d{1,3}[\s\-.]?)?(?:\(\d{2,4}\)[\s\-.]?|\b0\d{3}[\s\-.]?|\b\d{3}[\s\-.])\d{3}[\s\-.]?\d{2,4}(?:[\s\-.]?\d{2})?\b"
    )
    id_pattern = re.compile(r"\b(?:\d{3}-\d{2}-\d{4}|\d{10,11})\b")

    email_found = bool(email_pattern.search(collapsed))
    redacted = email_pattern.sub("[REDACTED_EMAIL]", collapsed)

    path_found = bool(url_or_path_pattern.search(redacted))
    redacted = url_or_path_pattern.sub("[REDACTED_PATH_OR_URL]", redacted)

    secret_found = bool(secret_pattern.search(redacted))
    redacted = secret_pattern.sub("[REDACTED_SECRET]", redacted)

    phone_found = bool(phone_pattern.search(redacted))
    redacted = phone_pattern.sub("[REDACTED_PHONE]", redacted)

    id_found = bool(id_pattern.search(redacted))
    redacted = id_pattern.sub("[REDACTED_ID]", redacted)

    redacted = re.sub(r"[^\w\s\-/.,:\[\]]", " ", redacted)
    redacted = re.sub(r"\s+", " ", redacted).strip()

    truncated = len(redacted) > max_length
    sanitized = redacted[:max_length].rsplit(" ", 1)[0].strip() if truncated else redacted
    if truncated and not sanitized:
        sanitized = redacted[:max_length].strip()

    any_redacted = any((email_found, phone_found, path_found, secret_found, id_found))
    confidential_warning = bool(truncated or ("\n" in raw) or (len(re.findall(r"[.!?]+", raw)) >= 2) or any_redacted)
    binding_sha = hashlib.sha256(f"{target_endpoint}|{sanitized}".encode("utf-8")).hexdigest().lower()

    return {
        "original_length": len(raw),
        "sanitized_query": sanitized,
        "truncated": truncated,
        "redacted_email": email_found,
        "redacted_phone": phone_found,
        "redacted_paths_or_urls": path_found,
        "redacted_secrets": secret_found,
        "redacted_ids": id_found,
        "any_redaction_applied": any_redacted,
        "confidential_disclosure_warning": confidential_warning,
        "consent_binding_sha256": binding_sha,
        "target_endpoint": target_endpoint,
        "privacy_notice": (
            "Yalnızca kısaltılmış teknik anahtar kelimeler harici USPTO ODP arama servisine iletilir. "
            "Kırpma ve otomatik maskeleme tek başına gizlilik garantisi DEĞİLDİR; gizli veya "
            "kamuya açıklanmamış buluş metinlerini ve kişisel bilgileri harici API'ye göndermeyin."
        ),
    }


def _read_key_from_dotenv(dotenv_path: Path) -> str:
    if not dotenv_path.exists():
        return ""
    try:
        for line in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            st = line.strip()
            if not st or st.startswith("#") or "=" not in st:
                continue
            k, v = st.split("=", 1)
            if k.strip() in {"USPTO_ODP_API_KEY", "USPTO_API_KEY"}:
                return v.strip().strip('"').strip("'")
    except Exception:
        return ""
    return ""


class USPTOOpenDataPortalProvider(BasePatentProvider):
    """
    Permitted REST/JSON bibliographic metadata discovery client for USPTO Open Data Portal (ODP).
    """

    name: str = "USPTOOpenDataPortalProvider"
    provider_type: str = "EXTERNAL_REST_API"
    version: str = "1.1.0"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        min_interval_seconds: float = 0.5,
        max_limit: int = 25,
        search_url: str = USPTO_ODP_SEARCH_URL,
        license_accepted: bool = True,
        transport: Optional[Callable[[Request, float], Any]] = None,
        dotenv_path: Optional[Path] = None,
    ):
        env_key = os.environ.get("USPTO_ODP_API_KEY") or os.environ.get("USPTO_API_KEY") or ""
        if not env_key and dotenv_path is not None:
            env_key = _read_key_from_dotenv(Path(dotenv_path))
        self._api_key = (api_key if api_key is not None else env_key).strip()
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.max_retries = max(0, min(int(max_retries), 3))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.max_limit = max(1, min(int(max_limit), 25))
        self.search_url = search_url
        self.license_accepted = bool(license_accepted)
        self._transport = transport

        # Sequential execution lock per USPTO ODP rule: max 1 active concurrent request per API key
        self._request_lock = threading.Lock()
        self._last_request_monotonic: float = 0.0
        self._rate_limited_until: float = 0.0
        self.last_call_status: str = "NOT_ATTEMPTED"
        self.last_error: Optional[str] = None
        self.requests_made: int = 0

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def check_access(self, user_confirmed: Optional[bool] = None) -> ProviderAccessStatus:
        if not self.license_accepted:
            return ProviderAccessStatus.LICENSE_REVIEW_REQUIRED
        if not self._api_key:
            return ProviderAccessStatus.API_KEY_REQUIRED
        if time.monotonic() < self._rate_limited_until:
            return ProviderAccessStatus.RATE_LIMITED
        if user_confirmed is False:
            return ProviderAccessStatus.CONSENT_REQUIRED
        return ProviderAccessStatus.AVAILABLE

    def _sleep_respecting_rate_limit(self) -> None:
        if self.min_interval_seconds <= 0.0 or self._last_request_monotonic <= 0.0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _http_get_json(self, url: str) -> tuple[Optional[dict[str, Any]], str, Optional[str]]:
        """
        Executes a sequential, timeout-bounded HTTPS GET request against USPTO ODP with limited retries.
        Returns (parsed_json_or_none, status_code_str, error_detail).
        """
        with self._request_lock:
            attempts = self.max_retries + 1
            for attempt in range(attempts):
                self._sleep_respecting_rate_limit()
                req = Request(
                    url,
                    headers={
                        "X-API-KEY": self._api_key,
                        "Accept": "application/json",
                        "User-Agent": "KSU-Patent-Research-System/1.0 (LocalAcademic)",
                    },
                    method="GET",
                )
                self._last_request_monotonic = time.monotonic()
                self.requests_made += 1
                try:
                    open_fn = self._transport if self._transport is not None else (lambda r, t: urlopen(r, timeout=t))
                    with open_fn(req, self.timeout_seconds) as resp:
                        raw_bytes = resp.read()
                        status_code = getattr(resp, "status", 200)
                        if status_code != 200:
                            return None, f"HTTP_{status_code}", f"Unexpected HTTP status {status_code}"
                        try:
                            payload = json.loads(raw_bytes.decode("utf-8"))
                        except Exception as exc:
                            return None, "MALFORMED_RESPONSE", f"Invalid JSON response: {exc}"
                        if not isinstance(payload, dict):
                            return None, "MALFORMED_RESPONSE", "Expected JSON object payload from USPTO ODP."
                        if not isinstance(payload.get("patentFileWrapperDataBag"), list):
                            return None, "MALFORMED_RESPONSE", "Missing or non-list 'patentFileWrapperDataBag' in USPTO ODP payload."
                        if "count" in payload and payload.get("count") is not None:
                            cnt_val = payload.get("count")
                            if isinstance(cnt_val, bool):
                                return None, "MALFORMED_RESPONSE", f"Invalid boolean count field: {cnt_val!r}"
                            try:
                                int(cnt_val)
                            except (ValueError, TypeError):
                                return None, "MALFORMED_RESPONSE", f"Non-integer count field in USPTO ODP payload: {cnt_val!r}"
                        return payload, "OK", None
                except HTTPError as exc:
                    code = exc.code
                    if code in (401, 403):
                        return None, ProviderAccessStatus.ACCESS_BLOCKED.value, f"HTTP {code}: Authorization/Access denied"
                    if code == 429:
                        retry_after_raw = exc.headers.get("Retry-After", "2") if exc.headers else "2"
                        try:
                            wait_sec = max(0.1, min(float(retry_after_raw), 5.0))
                        except ValueError:
                            wait_sec = 2.0
                        if attempt < attempts - 1:
                            time.sleep(wait_sec)
                            continue
                        self._rate_limited_until = time.monotonic() + wait_sec
                        return None, ProviderAccessStatus.RATE_LIMITED.value, f"HTTP 429 Too Many Requests (Retry-After={retry_after_raw})"
                    if code >= 500 and attempt < attempts - 1:
                        time.sleep(min(0.5 * (attempt + 1), 2.0))
                        continue
                    return None, f"HTTP_ERROR_{code}", f"HTTP {code}: {exc.reason}"
                except (TimeoutError, socket.timeout) as exc:
                    if attempt < attempts - 1:
                        time.sleep(0.25)
                        continue
                    return None, "TIMEOUT", f"Request timed out after {self.timeout_seconds}s: {exc}"
                except URLError as exc:
                    if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                        if attempt < attempts - 1:
                            time.sleep(0.25)
                            continue
                        return None, "TIMEOUT", f"Network timeout: {exc.reason}"
                    return None, ProviderAccessStatus.OFFLINE.value, f"Network connection error: {exc.reason}"
                except Exception as exc:
                    return None, "EXTERNAL_ERROR", f"Unexpected external provider failure: {exc}"
            return None, "EXTERNAL_ERROR", "Exhausted retry budget"

    @staticmethod
    def _parse_search_bag(payload: dict[str, Any], request_url: str) -> list[DiscoveryResult]:
        bag = payload.get("patentFileWrapperDataBag")
        if not isinstance(bag, list):
            return []

        req_id = payload.get("requestIdentifier")
        retrieved_at = datetime.now(timezone.utc).isoformat()
        results: list[DiscoveryResult] = []
        seen_ids: set[str] = set()

        for item in bag:
            if not isinstance(item, dict):
                continue
            app_num = str(item.get("applicationNumberText") or "").strip()
            meta = item.get("applicationMetaData")
            if not isinstance(meta, dict):
                meta = {}
            title = str(meta.get("inventionTitle") or "").strip()
            pub_num = str(meta.get("patentNumber") or meta.get("earliestPublicationNumber") or "").strip().upper()

            # Require both an identifier and non-empty title (skip broken/malformed records)
            identifier = pub_num if pub_num else (f"US-APP-{app_num}" if app_num else "")
            if not identifier or not title:
                continue
            dedup_key = f"{identifier}:{app_num}"
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)

            filing_date = str(meta.get("filingDate") or "")
            grant_date = str(meta.get("grantDate") or "")
            applicant = str(meta.get("firstApplicantName") or "")
            inventor = str(meta.get("firstInventorName") or "")
            art_unit = str(meta.get("groupArtUnitNumber") or "")
            app_type = str(meta.get("applicationTypeCode") or "")
            status_code = meta.get("applicationStatusCode")

            snippet_parts = []
            if app_num:
                snippet_parts.append(f"App: {app_num}")
            if filing_date:
                snippet_parts.append(f"Filing: {filing_date}")
            if applicant:
                snippet_parts.append(f"Applicant: {applicant}")
            if art_unit:
                snippet_parts.append(f"Art Unit: {art_unit}")

            source_uri = (
                GOOGLE_PATENTS_DOC_URI.format(pub=pub_num)
                if pub_num
                else f"https://data.uspto.gov/patent-file-wrapper/application/{app_num}"
            )

            results.append(
                DiscoveryResult(
                    identifier=identifier,
                    title=title,
                    snippet=" | ".join(snippet_parts) if snippet_parts else None,
                    jurisdiction="US",
                    provider_name=USPTOOpenDataPortalProvider.name,
                    source_uri=source_uri,
                    has_full_text=False,
                    has_claims=False,
                    text_availability_status="EXTERNAL_METADATA_ONLY",
                    metadata={
                        "publication_number": pub_num or None,
                        "application_number": app_num or None,
                        "filing_date": filing_date or None,
                        "grant_date": grant_date or None,
                        "applicant": applicant or None,
                        "inventor": inventor or None,
                        "group_art_unit": art_unit or None,
                        "application_type": app_type or None,
                        "application_status_code": status_code,
                        "source_layer": "EXTERNAL_DISCOVERY",
                        "rag_evidence_eligible": False,
                        "provenance": {
                            "provider": USPTOOpenDataPortalProvider.name,
                            "api_endpoint": USPTO_ODP_SEARCH_URL,
                            "request_url": request_url,
                            "request_identifier": req_id,
                            "retrieved_at_utc": retrieved_at,
                            "license": "U.S. Government Work (17 U.S.C. 105)",
                        },
                    },
                )
            )
        return results

    def discover_with_status(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
        user_confirmed: bool = False,
        expected_sanitized_query: Optional[str] = None,
        expected_target_endpoint: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Executes consented external bibliographic discovery and returns explicit diagnostics + results.
        Never performs outbound HTTP requests without BOTH user_confirmed=True, matching preview
        binding (when supplied), and an API key.
        """
        preview = preview_external_query(query, target_endpoint=self.search_url)
        clean_q = preview["sanitized_query"]

        if not user_confirmed:
            self.last_call_status = ProviderAccessStatus.CONSENT_REQUIRED.value
            self.last_error = "Explicit user approval required before sending query externally."
            return {
                "status": self.last_call_status,
                "access_status": ProviderAccessStatus.CONSENT_REQUIRED.value,
                "results": [],
                "query_preview": preview,
                "error": self.last_error,
            }

        if expected_sanitized_query is not None and expected_sanitized_query != clean_q:
            self.last_call_status = "CONSENT_MISMATCH"
            self.last_error = "Approved preview query does not match current outbound sanitized query."
            return {
                "status": self.last_call_status,
                "access_status": ProviderAccessStatus.CONSENT_REQUIRED.value,
                "results": [],
                "query_preview": preview,
                "error": self.last_error,
            }
        if expected_target_endpoint is not None and expected_target_endpoint != self.search_url:
            self.last_call_status = "CONSENT_MISMATCH"
            self.last_error = "Approved target endpoint does not match provider search URL."
            return {
                "status": self.last_call_status,
                "access_status": ProviderAccessStatus.CONSENT_REQUIRED.value,
                "results": [],
                "query_preview": preview,
                "error": self.last_error,
            }

        access = self.check_access(user_confirmed=True)
        if access != ProviderAccessStatus.AVAILABLE:
            self.last_call_status = access.value
            self.last_error = f"External provider unavailable: {access.value}"
            return {
                "status": access.value,
                "access_status": access.value,
                "results": [],
                "query_preview": preview,
                "error": self.last_error,
            }

        if not clean_q:
            self.last_call_status = "EMPTY_QUERY"
            self.last_error = "Query became empty after sanitization."
            return {
                "status": "EMPTY_QUERY",
                "access_status": ProviderAccessStatus.AVAILABLE.value,
                "results": [],
                "query_preview": preview,
                "error": self.last_error,
            }

        safe_limit = min(max(1, int(limit)), self.max_limit)
        safe_offset = max(0, int(offset))
        params = {
            "q": clean_q,
            "offset": safe_offset,
            "limit": safe_limit,
        }
        url = f"{self.search_url}?{urlencode(params)}"
        payload, call_status, err = self._http_get_json(url)
        self.last_call_status = call_status
        self.last_error = err

        if payload is None:
            return {
                "status": call_status,
                "access_status": call_status,
                "results": [],
                "query_preview": preview,
                "request_url": url,
                "error": err,
            }

        parsed = self._parse_search_bag(payload, request_url=url)
        raw_count = payload.get("count")
        total_cnt = int(raw_count) if raw_count is not None else len(parsed)
        return {
            "status": "OK",
            "access_status": ProviderAccessStatus.AVAILABLE.value,
            "results": parsed,
            "total_count": total_cnt,
            "request_identifier": payload.get("requestIdentifier"),
            "query_preview": preview,
            "request_url": url,
            "error": None,
        }

    def discover(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
        user_confirmed: bool = False,
    ) -> list[DiscoveryResult]:
        """BasePatentProvider contract entry point."""
        outcome = self.discover_with_status(
            query=query,
            filters=filters,
            limit=limit,
            offset=offset,
            user_confirmed=user_confirmed,
        )
        return outcome["results"]

    def fetch_metadata(self, identifier: str, user_confirmed: bool = False) -> Optional[dict[str, Any]]:
        """Retrieves bibliographic metadata for a single application or patent number (requires user consent + key)."""
        clean_id = (identifier or "").strip()
        if not clean_id or not user_confirmed or self.check_access(user_confirmed=True) != ProviderAccessStatus.AVAILABLE:
            return None
        params = {"q": clean_id, "limit": 1}
        url = f"{self.search_url}?{urlencode(params)}"
        payload, status, err = self._http_get_json(url)
        self.last_call_status = status
        self.last_error = err
        if payload is None:
            return None
        parsed = self._parse_search_bag(payload, request_url=url)
        if not parsed:
            return None
        return parsed[0].to_dict()

    def fetch_fulltext(self, identifier: str) -> dict[str, Any]:
        """Explicitly reports UNSUPPORTED: USPTO ODP search provider delivers bibliographic metadata only."""
        return {
            "publication_number": (identifier or "").strip().upper(),
            "provider_name": self.name,
            "status": ProviderAccessStatus.UNSUPPORTED.value,
            "text_availability_status": "FULLTEXT_UNAVAILABLE",
            "has_full_text": False,
            "has_claims": False,
            "claims_count": 0,
            "rag_evidence_eligible": False,
            "reason": (
                "USPTO ODP search integration provides bibliographic metadata only; "
                "File Wrapper XML/PDF full-text retrieval is UNSUPPORTED in PAT-0620-D01."
            ),
        }

    def report_status(self) -> dict[str, Any]:
        access = self.check_access()
        return {
            "provider_name": self.name,
            "provider_type": self.provider_type,
            "version": self.version,
            "official_docs_url": USPTO_ODP_DOCS_URL,
            "search_endpoint": self.search_url,
            "http_methods_supported": ["GET", "POST"],
            "pagination_params": ["offset", "limit"],
            "auth_header": "X-API-KEY",
            "docs_verified_date": "2026-12-27",
            "access_status": access.value,
            "api_key_configured": self.has_api_key,
            "requires_network": True,
            "requires_user_consent": True,
            "supports_metadata_discovery": True,
            "supports_fulltext": False,
            "fulltext_status": ProviderAccessStatus.UNSUPPORTED.value,
            "rate_limit_policy": "5,000,000 metadata calls/week; max 1 active concurrent request per API key",
            "license_terms": "U.S. Government Work (17 U.S.C. 105); third-party attachments require review",
            "last_call_status": self.last_call_status,
            "last_error": self.last_error,
            "requests_made": self.requests_made,
            "zero_cost_compliant": True,
        }
