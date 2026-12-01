"""
Unified Coverage Report and Domain-Agnostic Patent Discovery Data Contract
(PAT-0500-D03 / PAT-0600-D01 / PAT-0610-D01 Gate A7).

Consolidates previous dual CoverageReport classes into a single backward-compatible
scientific transparency contract:
- Explicitly separates catalog size, local full-text corpus size, and claims+description verified count.
- Explicitly separates total matching candidates vs returned count vs full-text count in results.
- Discloses genuinely scanned sources, date ranges, jurisdictions, and external access status.
- Enforces honest ML_NOT_TRAINED and EXTERNAL_SEARCH_NOT_ATTEMPTED states.
- Prohibits false novelty or official examination claims.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

UNIFIED_LEGAL_DISCLAIMER = (
    "IMPORTANT LEGAL & SCIENTIFIC DISCLAIMER / RESMİ İNCELEME UYARISI: "
    "This preliminary search is strictly limited to scanned local catalog/corpus records and "
    "does NOT replace official patent office examination (TÜRKPATENT, USPTO, EPO). "
    "This system does not offer legal patentability, worldwide novelty, or non-infringement opinions. "
    "Bu ön araştırma resmi bir patent ofisi incelemesi yerine geçmez; "
    "yenilik, patentlenebilirlik veya ihlal garantisi vermez."
)


class SourceAccessStatus(str, Enum):
    """Defined status codes for patent sources and documents across 3 architectural layers."""
    AVAILABLE_LOCAL = "AVAILABLE_LOCAL"
    METADATA_ONLY = "METADATA_ONLY"
    DESCRIPTION_AVAILABLE = "DESCRIPTION_AVAILABLE"
    CLAIMS_AND_DESCRIPTION_VERIFIED = "CLAIMS_AND_DESCRIPTION_VERIFIED"
    FULLTEXT_AVAILABLE = "FULLTEXT_AVAILABLE"
    FULLTEXT_UNAVAILABLE = "FULLTEXT_UNAVAILABLE"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    ACCESS_RESTRICTED = "ACCESS_RESTRICTED"
    RATE_LIMITED = "RATE_LIMITED"
    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    NEEDS_SOURCE_REVIEW = "NEEDS_SOURCE_REVIEW"


STARTING_DOMAINS = {
    "DOMAIN_01": {
        "code": "DOMAIN_01",
        "name": "Smart Irrigation and Soil Moisture Monitoring",
        "tags": ["AGRICULTURE", "SENSORS", "IRRIGATION", "ENVIRONMENT"],
    },
    "DOMAIN_02": {
        "code": "DOMAIN_02",
        "name": "Battery Management Systems and Energy Storage",
        "tags": ["BATTERY", "ENERGY_STORAGE", "ELECTRONICS", "EV"],
    },
    "DOMAIN_03": {
        "code": "DOMAIN_03",
        "name": "Wearable Health Sensors and Physiological Signal Monitoring",
        "tags": ["HEALTHCARE", "WEARABLE", "SENSORS", "BIOMEDICAL"],
    },
    "DOMAIN_04": {
        "code": "DOMAIN_04",
        "name": "Industrial Machine Vision and Automated Defect Detection",
        "tags": ["MACHINE_VISION", "MANUFACTURING", "OPTICS", "QUALITY_CONTROL"],
    },
    "DOMAIN_05": {
        "code": "DOMAIN_05",
        "name": "Software and Computer Systems",
        "tags": ["SOFTWARE", "COMPUTER_SCIENCE", "ALGORITHMS", "DISTRIBUTED_SYSTEMS"],
    },
    "DOMAIN_06": {
        "code": "DOMAIN_06",
        "name": "Technology, Electronics, IoT and Robotics",
        "tags": ["ELECTRONICS", "IOT", "ROBOTICS", "HARDWARE"],
    },
    "DOMAIN_07": {
        "code": "DOMAIN_07",
        "name": "Scientific Research Technologies",
        "tags": ["SCIENTIFIC_RESEARCH", "LABORATORY", "MEASUREMENT", "PHYSICS"],
    },
    "OTHER_TECHNICAL_DOMAIN": {
        "code": "OTHER_TECHNICAL_DOMAIN",
        "name": "General Technical Domain (Open Search)",
        "tags": ["GENERAL_TECHNICAL", "CROSS_DISCIPLINARY"],
    },
}


@dataclass
class CoverageReport:
    """
    Unified, transparent audit report returned alongside every patent search.
    Strictly distinguishes catalog scale, verified full-text scale, and match confidence.
    """
    query_text: str
    investigated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    corpus_version: str = "unified_catalog_v1"
    search_mode: str = "BROAD_DISCOVERY"
    technical_match_type: str = "METADATA_TITLE_CPC_FTS5"
    target_domain: Optional[str] = None

    # Scale metrics (never presented as proof of completeness or relevance)
    total_catalog_size: int = 0
    total_local_fulltext_corpus_size: int = 0
    claims_and_description_verified_count: int = 0
    description_only_count: int = 0
    html_snippet_only_count: int = 0
    rag_evidence_eligible_count: int = 0
    legacy_catalog_claims_verified_count: Optional[int] = None
    local_metadata_count: int = 0
    local_fulltext_count: int = 0

    # Query match metrics (separating matching vs retrieved vs UI-displayed counts)
    total_matching_patents: int = 0
    returned_patents_count: int = 0
    retrieved_count: int = 0
    displayed_count: int = 0
    fulltext_in_returned_count: int = 0
    claims_verified_in_returned_count: int = 0
    full_text_ratio_percent: float = 0.0
    domain_representation_level: str = "UNKNOWN"

    # Provenance & External boundaries
    investigated_sources: list[dict[str, str]] = field(default_factory=list)
    scanned_sources: list[str] = field(default_factory=list)
    unreached_external_sources: list[dict[str, str]] = field(default_factory=list)
    external_search_status: str = "EXTERNAL_SEARCH_NOT_ATTEMPTED"
    external_provider_name: Optional[str] = None
    external_results_count: int = 0
    external_query_sent: Optional[str] = None
    deduplicated_overlap_count: int = 0
    investigated_date_range: dict[str, str] = field(default_factory=dict)
    investigated_jurisdictions: list[str] = field(default_factory=lambda: ["US"])
    retrieval_strategy: str = ""
    patent_family_clusters_found: int = 0

    # Honest ML status
    ml_reranker_applied: bool = False
    ml_reranker_status: str = "ML_NOT_TRAINED"
    ml_reranker_note: str = "Human relevance labeling incomplete; ML reranking blocked (ML_NOT_TRAINED)."

    # Limitations & Legal disclaimer
    scope_limitations: list[str] = field(default_factory=list)
    legal_disclaimer: str = UNIFIED_LEGAL_DISCLAIMER

    def __post_init__(self) -> None:
        if self.retrieved_count == 0 and self.returned_patents_count > 0:
            self.retrieved_count = self.returned_patents_count
        if self.returned_patents_count == 0 and self.retrieved_count > 0:
            self.returned_patents_count = self.retrieved_count
        if self.displayed_count == 0 and self.retrieved_count > 0:
            self.displayed_count = self.retrieved_count

    # Backward-compatibility aliases (kept synchronized in __post_init__ & properties)
    @property
    def query(self) -> str:
        return self.query_text

    @property
    def total_hits_found(self) -> int:
        return self.total_matching_patents

    @property
    def total_matching(self) -> int:
        return self.total_matching_patents

    @property
    def returned_count(self) -> int:
        return self.returned_patents_count

    @property
    def full_text_available_count(self) -> int:
        return self.fulltext_in_returned_count

    @property
    def official_examination_disclaimer(self) -> str:
        return self.legal_disclaimer

    @property
    def timestamp_utc(self) -> str:
        return self.investigated_at

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Include backward-compatible keys in serialized JSON
        d["query"] = self.query_text
        d["total_hits_found"] = self.total_matching_patents
        d["total_matching"] = self.total_matching_patents
        d["returned_count"] = self.returned_patents_count
        d["retrieved_count"] = self.retrieved_count
        d["displayed_count"] = self.displayed_count
        d["full_text_available_count"] = self.fulltext_in_returned_count
        d["official_examination_disclaimer"] = self.legal_disclaimer
        d["timestamp_utc"] = self.investigated_at
        return d


_TELEMETRY_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def get_corpus_coverage_telemetry(corpus_file: Optional[Path] = None) -> dict[str, Any]:
    """Dynamically read patent counts, claims counts, date ranges, and jurisdictions from corpus file."""
    c_file = corpus_file
    if c_file is None:
        v3_file = PROJECT_ROOT / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl"
        v2_file = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents_combined.jsonl"
        v1_file = PROJECT_ROOT / "data" / "processed" / "patents.jsonl"
        c_file = v3_file if v3_file.exists() else (v2_file if v2_file.exists() else v1_file)

    if c_file.exists():
        st = c_file.stat()
        sig = (str(c_file), st.st_mtime_ns, st.st_size)
        if sig in _TELEMETRY_CACHE:
            return _TELEMETRY_CACHE[sig]
    else:
        sig = None

    count = 0
    claims_verified = 0
    desc_only = 0
    dates = []
    jurisdictions = set()
    if c_file.exists():
        with open(c_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
                    d = json.loads(line)
                    if d.get("claims") and len(d.get("claims", [])) > 0:
                        claims_verified += 1
                    elif (d.get("description") or d.get("description_text") or "").strip():
                        desc_only += 1
                    pdate = d.get("publication_date")
                    if pdate:
                        dates.append(str(pdate)[:10])
                    pub = d.get("publication_number", "")
                    if pub.startswith("US"):
                        jurisdictions.add("US")
                    elif len(pub) >= 2 and pub[:2].isalpha():
                        jurisdictions.add(pub[:2])

    dates.sort()
    earliest = dates[0] if dates else "unknown"
    latest = dates[-1] if dates else "unknown"
    result = {
        "patent_count": count,
        "claims_verified_count": claims_verified,
        "description_only_count": desc_only,
        "date_range": {"earliest": earliest, "latest": latest},
        "jurisdictions": sorted(list(jurisdictions)) if jurisdictions else ["US"],
        "source_path": str(c_file),
    }
    if sig is not None:
        _TELEMETRY_CACHE[sig] = result
    return result


def _build_unreached_external_sources(
    external_provider_name: Optional[str] = None,
    external_search_status: str = "EXTERNAL_SEARCH_NOT_ATTEMPTED",
    external_error_note: Optional[str] = None,
) -> list[dict[str, str]]:
    """Builds transparent status entries for external sources (scanned, blocked, deprecated, or unattempted)."""
    entries: list[dict[str, str]] = []
    if external_provider_name == "USPTOOpenDataPortalProvider" and external_search_status == "OK":
        pass  # Scanned successfully as metadata-only Layer C source; do not mark unreached
    elif external_provider_name == "USPTOOpenDataPortalProvider" and external_search_status != "EXTERNAL_SEARCH_NOT_ATTEMPTED":
        entries.append(
            {
                "source_name": "USPTO Open Data Portal (ODP)",
                "status": external_search_status,
                "reason": external_error_note or f"Attempted external ODP query ended with status={external_search_status}",
            }
        )
    else:
        entries.append(
            {
                "source_name": "USPTO Open Data Portal (ODP)",
                "status": "EXTERNAL_SEARCH_NOT_ATTEMPTED",
                "reason": "Permitted API provider configured; disabled by default unless user enables & supplies X-API-KEY",
            }
        )

    entries.extend(
        [
            {
                "source_name": "EPO Open Patent Services (OPS)",
                "status": "EXTERNAL_SEARCH_NOT_ATTEMPTED",
                "reason": "Requires OAuth2 consumer key/secret registration and strict fair-use rate limits",
            },
            {
                "source_name": "PatentsView Legacy REST API",
                "status": "DEPRECATED",
                "reason": "Legacy search.patentsview.org/api/v1 retired on March 20, 2026; superseded by USPTO ODP",
            },
            {
                "source_name": "Google Patents Public Data (Cloud)",
                "status": "LOCAL_ONLY",
                "reason": "BigQuery / paid cloud services blocked under zero-cost local-first policy",
            },
        ]
    )
    return entries


def deduplicate_cross_source_results(
    local_results: list[dict[str, Any]],
    external_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Links and deduplicates external discovery items against local search results by
    normalized publication_number or application_number WITHOUT merging heterogeneous
    relevance scores or promoting external metadata to full-text RAG evidence.
    """
    local_by_pub: dict[str, list[dict[str, Any]]] = {}
    local_by_app: dict[str, list[dict[str, Any]]] = {}

    for lr in local_results:
        pub = str(lr.get("publication_number") or lr.get("identifier") or "").strip().upper()
        if pub:
            local_by_pub.setdefault(pub, []).append(lr)
        app = str(lr.get("application_number") or "").strip().replace("/", "").replace(",", "").upper()
        if app and app != "N/A":
            local_by_app.setdefault(app, []).append(lr)

    unique_external: list[dict[str, Any]] = []
    overlapping_external: list[dict[str, Any]] = []
    overlap_identifiers: list[str] = []

    for ext in external_results:
        item = dict(ext)
        meta = dict(item.get("metadata") or {})
        pub = str(meta.get("publication_number") or item.get("identifier") or "").strip().upper()
        app_raw = str(meta.get("application_number") or "").strip()
        app_norm = app_raw.replace("/", "").replace(",", "").upper()

        matches = []
        if pub and pub in local_by_pub:
            matches = local_by_pub[pub]
        elif app_norm and app_norm in local_by_app:
            matches = local_by_app[app_norm]

        item["score"] = None
        item["score_merge_blocked"] = True
        item["rag_evidence_eligible"] = False
        item["source_layer"] = "C_EXTERNAL_DISCOVERY"

        if matches:
            matched_sources = sorted(
                {str(m.get("source_name") or m.get("provenance") or "LOCAL") for m in matches}
            )
            item["also_in_local"] = True
            item["matched_local_sources"] = matched_sources
            item["cross_source_status"] = "DUPLICATE_IN_LOCAL_KEPT_SEPARATE"
            overlapping_external.append(item)
            overlap_identifiers.append(str(item.get("identifier") or pub or app_raw))
        else:
            item["also_in_local"] = False
            item["matched_local_sources"] = []
            item["cross_source_status"] = "EXTERNAL_ONLY_METADATA"
            unique_external.append(item)

    return {
        "unique_external_results": unique_external,
        "overlapping_external_results": overlapping_external,
        "overlap_count": len(overlapping_external),
        "overlap_identifiers": overlap_identifiers,
        "total_external_returned": len(external_results),
    }


def apply_external_discovery_to_coverage(
    coverage_dict: dict[str, Any],
    external_provider_name: str,
    external_search_status: str,
    external_results_count: int = 0,
    external_query_sent: Optional[str] = None,
    deduplicated_overlap_count: int = 0,
    external_error_note: Optional[str] = None,
) -> dict[str, Any]:
    """Updates a serialized CoverageReport dictionary with Layer C external discovery telemetry."""
    updated = dict(coverage_dict)
    updated["external_provider_name"] = external_provider_name
    updated["external_search_status"] = external_search_status
    updated["external_results_count"] = int(external_results_count)
    updated["external_query_sent"] = external_query_sent
    updated["deduplicated_overlap_count"] = int(deduplicated_overlap_count)

    sources = [
        s for s in updated.get("investigated_sources", [])
        if external_provider_name not in str(s.get("source_name", ""))
    ]
    scanned = [
        s for s in updated.get("scanned_sources", [])
        if external_provider_name not in str(s) and "USPTO ODP" not in str(s)
    ]

    if external_search_status == "OK":
        sources.append(
            {
                "source_name": f"USPTO Open Data Portal ({external_provider_name})",
                "status": SourceAccessStatus.METADATA_ONLY.value,
            }
        )
        scanned.append(f"USPTO ODP Metadata API (returned={external_results_count}, overlap={deduplicated_overlap_count})")

    updated["investigated_sources"] = sources
    updated["scanned_sources"] = scanned
    updated["unreached_external_sources"] = _build_unreached_external_sources(
        external_provider_name=external_provider_name,
        external_search_status=external_search_status,
        external_error_note=external_error_note,
    )

    limitations = [
        lim for lim in updated.get("scope_limitations", [])
        if "External search was NOT attempted" not in lim and "External discovery (" not in lim
    ]
    if external_search_status == "OK":
        limitations.append(
            f"External discovery ({external_provider_name}) returned {external_results_count} bibliographic metadata records only "
            f"(not verified full text; excluded from RAG evidence; scores never merged with local BM25; overlap={deduplicated_overlap_count})."
        )
    else:
        limitations.append(
            f"External discovery ({external_provider_name}) was NOT completed: status={external_search_status}"
            + (f" ({external_error_note})" if external_error_note else ".")
        )
    updated["scope_limitations"] = limitations
    return updated


def generate_coverage_report(
    query_text: str,
    total_matching: int,
    returned_count: int,
    corpus_version: str = "multidomain_v2_combined_preview",
    local_meta_count: Optional[int] = None,
    local_full_count: Optional[int] = None,
    claims_verified_count: Optional[int] = None,
    description_only_count: Optional[int] = None,
    html_snippet_only_count: int = 0,
    rag_evidence_eligible_count: Optional[int] = None,
    legacy_catalog_claims_verified_count: Optional[int] = None,
    fulltext_in_returned: int = 0,
    claims_in_returned: int = 0,
    family_clusters: int = 0,
    active_jurisdictions: Optional[list[str]] = None,
    search_mode: str = "TECHNICAL_EVIDENCE_SEARCH",
    technical_match_type: str = "FULLTEXT_PASSAGE_BM25",
    target_domain: Optional[str] = None,
    domain_rep_level: str = "MEDIUM",
    retrieval_strategy: str = "BM25Okapi Section-Aware Passage Max-Pooling",
    scanned_sources: Optional[list[str]] = None,
    date_range: Optional[dict[str, str]] = None,
    is_example: bool = False,
    displayed_count: Optional[int] = None,
    external_provider_name: Optional[str] = None,
    external_search_status: str = "EXTERNAL_SEARCH_NOT_ATTEMPTED",
    external_results_count: int = 0,
    external_query_sent: Optional[str] = None,
    deduplicated_overlap_count: int = 0,
    external_error_note: Optional[str] = None,
) -> CoverageReport:
    """Build a unified, transparent CoverageReport for any search execution."""
    needs_telemetry = any(
        x is None
        for x in (
            local_meta_count,
            local_full_count,
            claims_verified_count,
            description_only_count,
            date_range,
            active_jurisdictions,
        )
    )
    telemetry = get_corpus_coverage_telemetry() if needs_telemetry else {}
    actual_meta = local_meta_count if local_meta_count is not None else telemetry["patent_count"]
    actual_full = local_full_count if local_full_count is not None else telemetry["patent_count"]
    actual_claims = claims_verified_count if claims_verified_count is not None else telemetry["claims_verified_count"]
    actual_desc_only = description_only_count if description_only_count is not None else telemetry["description_only_count"]
    actual_rag_eligible = (
        rag_evidence_eligible_count
        if rag_evidence_eligible_count is not None
        else (actual_claims + actual_desc_only)
    )
    d_range = date_range or telemetry["date_range"]
    jurisdictions = active_jurisdictions or telemetry["jurisdictions"]

    sources = [
        {"source_name": "Local Verified Patent Fulltext Corpus", "status": SourceAccessStatus.AVAILABLE_LOCAL.value},
    ]
    if actual_meta > actual_full:
        sources.append({"source_name": "HUPD Sample Metadata Catalog (SQLite FTS5)", "status": SourceAccessStatus.METADATA_ONLY.value})
    if external_provider_name and external_search_status == "OK":
        sources.append(
            {
                "source_name": f"USPTO Open Data Portal ({external_provider_name})",
                "status": SourceAccessStatus.METADATA_ONLY.value,
            }
        )

    unreached = _build_unreached_external_sources(
        external_provider_name=external_provider_name,
        external_search_status=external_search_status,
        external_error_note=external_error_note,
    )

    ft_ratio = round((fulltext_in_returned / returned_count * 100.0), 2) if returned_count > 0 else 0.0
    src_labels = list(scanned_sources) if scanned_sources else [s["source_name"] for s in sources]
    if external_provider_name and external_search_status == "OK" and scanned_sources is not None:
        src_labels.append(
            f"USPTO ODP Metadata API (returned={external_results_count}, overlap={deduplicated_overlap_count})"
        )

    limitations = [
        (
            f"Search restricted to scanned sources (local_catalog={actual_meta}, local_fulltext={actual_full}, "
            f"claims_verified={actual_claims}, html_snippet_only={html_snippet_only_count}, "
            f"rag_evidence_eligible={actual_rag_eligible})."
        ),
    ]
    if html_snippet_only_count > 0:
        limitations.append(
            f"{html_snippet_only_count} local HTML mirror records are downgraded to HTML_SNIPPET_VERIFIED_ONLY "
            "and excluded from rag_evidence_eligible (rag_evidence_eligible=False)."
        )
    if legacy_catalog_claims_verified_count is not None and legacy_catalog_claims_verified_count != actual_claims:
        limitations.append(
            f"Legacy static SQLite catalog schema status count ({legacy_catalog_claims_verified_count}) differs from "
            f"runtime source-narrowed verification count ({actual_claims})."
        )
    if external_search_status == "EXTERNAL_SEARCH_NOT_ATTEMPTED":
        limitations.append("External search was NOT attempted (EXTERNAL_SEARCH_NOT_ATTEMPTED).")
    elif external_search_status == "OK":
        limitations.append(
            f"External discovery ({external_provider_name}) returned {external_results_count} bibliographic metadata records only "
            f"(not verified full text; excluded from RAG evidence; scores never merged with local BM25; overlap={deduplicated_overlap_count})."
        )
    else:
        limitations.append(
            f"External discovery ({external_provider_name or 'USPTO ODP'}) status={external_search_status}"
            + (f" ({external_error_note})." if external_error_note else ".")
        )
    if total_matching == 0 and external_results_count == 0:
        limitations.append(
            "ZERO_MATCHES_NOT_NOVELTY: Absence of matches in scanned records does NOT establish novelty, patentability, or clearance."
        )
    limitations.extend(
        [
            "ML reranking was NOT applied (ML_NOT_TRAINED).",
            "Total catalog size does not guarantee domain completeness or technical relevance.",
        ]
    )
    if is_example:
        limitations.append("EXAMPLE_ONLY: This payload is an illustrative contract example, NOT_REAL_SEARCH_RESULT.")

    return CoverageReport(
        query_text=query_text,
        investigated_at=datetime.now(timezone.utc).isoformat(),
        corpus_version=corpus_version,
        search_mode=search_mode,
        technical_match_type=technical_match_type,
        target_domain=target_domain,
        total_catalog_size=actual_meta,
        total_local_fulltext_corpus_size=actual_full,
        claims_and_description_verified_count=actual_claims,
        description_only_count=actual_desc_only,
        html_snippet_only_count=int(html_snippet_only_count),
        rag_evidence_eligible_count=int(actual_rag_eligible),
        legacy_catalog_claims_verified_count=legacy_catalog_claims_verified_count,
        local_metadata_count=actual_meta,
        local_fulltext_count=actual_full,
        total_matching_patents=total_matching,
        returned_patents_count=returned_count,
        retrieved_count=returned_count,
        displayed_count=displayed_count if displayed_count is not None else returned_count,
        fulltext_in_returned_count=fulltext_in_returned,
        claims_verified_in_returned_count=claims_in_returned,
        full_text_ratio_percent=ft_ratio,
        domain_representation_level=domain_rep_level,
        investigated_sources=sources,
        scanned_sources=src_labels,
        unreached_external_sources=unreached,
        external_search_status=external_search_status,
        external_provider_name=external_provider_name,
        external_results_count=external_results_count,
        external_query_sent=external_query_sent,
        deduplicated_overlap_count=deduplicated_overlap_count,
        investigated_date_range=d_range,
        investigated_jurisdictions=jurisdictions,
        retrieval_strategy=retrieval_strategy,
        patent_family_clusters_found=family_clusters,
        ml_reranker_applied=False,
        ml_reranker_status="ML_NOT_TRAINED",
        ml_reranker_note="Human relevance labeling incomplete; ML reranking blocked (ML_NOT_TRAINED).",
        scope_limitations=limitations,
        legal_disclaimer=UNIFIED_LEGAL_DISCLAIMER,
    )
