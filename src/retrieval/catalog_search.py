"""
Patent Metadata Catalog Full-Text Search Engine & Turkish Query Normalizer
(PAT-0600-D01 / PAT-0610-D01 Gates A6, A7 & Section 16).

Provides SQLite FTS5 BM25 discovery over the local patent catalog:
- Supports BROAD_DISCOVERY (OR) and strict multi-term (AND) FTS5 matching without silently
  dropping critical terms like 'submarine'.
- Exposes real full-text availability, claims verification status, and dataset vs document provenance.
- Includes transparent local Turkish-to-English technical glossary expansion without falsely claiming
  to be a full translation engine.
- Returns the single unified CoverageReport contract from src/retrieval/coverage.py.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional

from src.retrieval.coverage import (
    CoverageReport,
    UNIFIED_LEGAL_DISCLAIMER,
    generate_coverage_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "catalog" / "patent_catalog.sqlite"
LEGAL_DISCLAIMER = UNIFIED_LEGAL_DISCLAIMER

# Transparent local Turkish-to-English technical phrase/term glossary (NOT a full translator)
TURKISH_TECHNICAL_GLOSSARY: dict[str, str] = {
    "yapay zekâ": "artificial intelligence",
    "yapay zeka": "artificial intelligence",
    "güvenlik açığı": "vulnerability",
    "guvenlik acigi": "vulnerability",
    "kaynak kodu": "source code",
    "robotik kol": "robotic arm",
    "kuvvet geri bildirimi": "force feedback",
    "dokunsal": "tactile",
    "pil yönetimi": "battery management",
    "pil yonetimi": "battery management",
    "batarya yönetimi": "battery management",
    "batarya yonetimi": "battery management",
    "lityum iyon": "lithium ion",
    "toprak nemi": "soil moisture",
    "akıllı sulama": "smart irrigation",
    "akilli sulama": "smart irrigation",
    "kusur tespiti": "defect detection",
    "yüzey kusuru": "surface defect",
    "görüntü işleme": "image processing",
    "goruntu isleme": "image processing",
    "giyilebilir": "wearable",
    "kalp atışı": "heart rate",
    "nabız": "pulse",
    "fizyolojik": "physiological",
    "yakıt hücresi": "fuel cell",
    "yakit hucresi": "fuel cell",
    "hidrojen": "hydrogen",
    "denizaltı": "submarine",
    "denizalti": "submarine",
    "spektroskopi": "spectroscopic",
    "malzeme analizi": "materials analysis",
    "tekstil": "textile",
    "kimyasal": "chemical",
    "sensör": "sensor",
    "sensor": "sensor",
    "vana": "valve",
    "şifreleme": "encryption",
    "dağıtık sistem": "distributed system",
    "makine öğrenmesi": "machine learning",
    "sinir ağı": "neural network",
    "otonom": "autonomous",
    "nesnelerin interneti": "iot",
    "lazer": "laser",
    "optik": "optical",
}

TURKISH_STOPWORDS = {"ve", "ile", "için", "icin", "tabanlı", "tabanli", "üzerinden", "uzerinden", "bir", "olan", "sistem", "sistemi", "yöntem", "yontem", "kontrolü", "kontrolu"}


def _is_likely_untranslated_turkish_token(tok: str) -> bool:
    """
    Detects Turkish words written with Turkish diacritics OR ASCII-transliterated Turkish words
    so unmapped ASCII Turkish words are not silently disguised as English in unsupported_terms.
    """
    turkish_chars = set("çğıöşüÇĞİÖŞÜ")
    if any(ch in turkish_chars for ch in tok):
        return True
    ascii_tr_vocab = {
        "kuantum", "sifreleme", "olcum", "olcumu", "olcer", "verim", "verimi", "tarla",
        "destekli", "tespiti", "tespit", "kullanan", "algilama", "uzaktan", "kablosuz",
        "bulus", "yuzey", "basinc", "sicaklik", "gerilim", "akim", "sarj", "arac", "tarim",
        "sulama", "toprak", "bitki", "izleme", "koruma", "guvenlik", "erisim", "saglik",
        "nabiz", "tasarruf", "tasarrufu", "otomatik", "denetim", "yonetim", "yonetimi",
        "yontem", "yontemi", "analiz", "analizi", "uretim", "cihaz", "cihazi", "baglanti",
    }
    if tok in ascii_tr_vocab:
        return True
    if re.search(r"(lar|ler|lik|luk|siz|suz|dir|tir|makt|yor|mis|mus|ecek|acak|asi|esi|ici|ucu|lari|leri|inde|inda|ina|ine|dan|den|tan|ten)$", tok):
        # Exclude common English suffixes ending in -si/-ti/etc. already skipped by regex
        if len(tok) >= 5 and tok not in {"sensor", "battery", "controller", "moisture", "monitor", "printer", "pointer", "server", "router"}:
            return True
    return False


def normalize_turkish_technical_query(query: str) -> dict[str, Any]:
    """
    Applies deterministic local dictionary expansion for Turkish technical queries.
    Preserves the original query unchanged and explicitly reports mapped and unmapped terms,
    including ASCII-spelled Turkish terms outside the limited glossary.
    Never claims to be a complete general-purpose translator.
    """
    original = (query or "").strip()
    lower_q = original.lower()
    matched_mappings: list[dict[str, str]] = []
    mapped_english_tokens: set[str] = set()
    working = lower_q

    # Replace multi-word phrases first (longest match first)
    for tr_phrase in sorted(TURKISH_TECHNICAL_GLOSSARY.keys(), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(tr_phrase)}(?!\w)", working):
            en_equiv = TURKISH_TECHNICAL_GLOSSARY[tr_phrase]
            matched_mappings.append({"turkish": tr_phrase, "english": en_equiv})
            for et in re.findall(r"[^\W_]+", en_equiv.lower(), re.UNICODE):
                mapped_english_tokens.add(et)
            working = re.sub(rf"(?<!\w){re.escape(tr_phrase)}(?!\w)", f" {en_equiv} ", working)

    # Detect Turkish context (either diacritics, Turkish stopword, glossary hit, or ASCII Turkish token)
    raw_tokens = re.findall(r"[^\W_]+", working, re.UNICODE)
    turkish_context = bool(matched_mappings) or any(
        tok in TURKISH_STOPWORDS or _is_likely_untranslated_turkish_token(tok)
        for tok in raw_tokens
    )

    unsupported_terms: list[str] = []
    final_tokens: list[str] = []

    for tok in raw_tokens:
        if tok in TURKISH_STOPWORDS:
            continue
        if tok in mapped_english_tokens:
            if tok not in final_tokens:
                final_tokens.append(tok)
            continue
        if _is_likely_untranslated_turkish_token(tok):
            if tok not in unsupported_terms:
                unsupported_terms.append(tok)
        else:
            if tok not in final_tokens:
                final_tokens.append(tok)
            if turkish_context and len(tok) >= 4 and not tok.isascii():
                if tok not in unsupported_terms:
                    unsupported_terms.append(tok)

    expanded_query = " ".join(final_tokens) if final_tokens else original
    return {
        "original_query": original,
        "expanded_query": expanded_query,
        "is_expanded": len(matched_mappings) > 0,
        "is_complete_translation": False,
        "matched_mappings": matched_mappings,
        "unsupported_terms": unsupported_terms,
        "translation_notice": (
            "Sınırlı yerel teknik terim sözlüğü kullanıldı (eksiksiz çeviri değildir); "
            "desteklenmeyen Türkçe/ASCII terimler gizlenmeden unsupported_terms içinde raporlanır."
        ),
    }


@dataclass
class CatalogSearchResult:
    """Individual search result from the patent metadata catalog."""
    publication_number: str
    application_number: str
    title: str
    cpc_codes: list[str]
    ipc_codes: list[str]
    filing_date: str
    publication_date: str
    document_kind: str
    has_full_text: bool
    has_claims: bool
    claims_count: int
    full_text_local_path: Optional[str]
    text_availability_status: str
    fetch_status: str
    matched_domains: list[str]
    bm25_score: float
    ml_rerank_status: str = "ML_NOT_TRAINED"
    source_name: str = ""
    dataset_source_uri: str = ""
    document_source_uri: Optional[str] = None
    document_uri_verification_status: str = "UNVERIFIED"
    identity_verification_status: str = "FORMAT_VALID_UNVERIFIED_EXTERNAL"
    family_verification_status: str = "UNKNOWN"
    provenance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PatentCatalogSearcher:
    """Search engine querying SQLite FTS5 patent catalog with domain, quality, and metadata filters."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._stats_cache_sig: Optional[tuple[int, int]] = None
        self._stats_cache: Optional[dict[str, Any]] = None

    def _get_connection(self, read_only: bool = True) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Patent catalog database not found at {self.db_path}. Build it first.")
        if read_only:
            conn = sqlite3.connect(f"file:{self.db_path.resolve().as_posix()}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _sanitize_fts_query(query: str, match_mode: str = "OR") -> str:
        """
        Sanitizes user query for safe SQLite FTS5 search without dropping critical technical terms.
        Supports:
        - 'OR': broad candidate discovery across tokens
        - 'AND': strict multi-term conjunctive match requiring all tokens
        """
        cleaned = re.sub(r"[^\w\s]", " ", query or "")
        tokens = [t.strip() for t in cleaned.split() if t.strip()]
        if not tokens:
            return '""'
        joiner = " AND " if str(match_mode).upper() == "AND" else " OR "
        return joiner.join(f'"{token}"' for token in tokens)

    def get_catalog_stats(self) -> dict[str, Any]:
        """Returns accurate catalog statistics distinguishing catalog size, fulltext, and claims."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Patent catalog database not found at {self.db_path}. Build it first.")
        st = self.db_path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        if self._stats_cache is not None and self._stats_cache_sig == sig:
            return self._stats_cache

        conn = self._get_connection(read_only=True)
        try:
            cur = conn.cursor()
            doc_agg = cur.execute(
                """
                SELECT
                    count(*) AS total_docs,
                    sum(CASE WHEN has_full_text = 1 THEN 1 ELSE 0 END) AS ft_docs,
                    sum(CASE WHEN has_full_text = 0 THEN 1 ELSE 0 END) AS meta_docs,
                    sum(CASE WHEN text_availability_status = 'CLAIMS_AND_DESCRIPTION_VERIFIED' THEN 1 ELSE 0 END) AS claims_verified,
                    sum(CASE WHEN text_availability_status = 'DESCRIPTION_AVAILABLE' THEN 1 ELSE 0 END) AS desc_only,
                    sum(CASE WHEN has_full_text = 1 AND lower(coalesce(source_name, '')) LIKE '%html%' THEN 1 ELSE 0 END) AS html_mirrors,
                    sum(CASE WHEN text_availability_status = 'CLAIMS_AND_DESCRIPTION_VERIFIED' AND lower(coalesce(source_name, '')) NOT LIKE '%html%' THEN 1 ELSE 0 END) AS eff_claims_verified,
                    sum(CASE WHEN text_availability_status = 'DESCRIPTION_AVAILABLE' AND lower(coalesce(source_name, '')) NOT LIKE '%html%' THEN 1 ELSE 0 END) AS eff_desc_only,
                    min(NULLIF(publication_date, '')) AS earliest_date,
                    max(NULLIF(publication_date, '')) AS latest_date
                FROM patent_documents;
                """
            ).fetchone()
            total_docs = int(doc_agg["total_docs"] or 0)
            ft_docs = int(doc_agg["ft_docs"] or 0)
            meta_docs = int(doc_agg["meta_docs"] or 0)
            claims_verified = int(doc_agg["claims_verified"] or 0)
            desc_only = int(doc_agg["desc_only"] or 0)
            html_mirrors = int(doc_agg["html_mirrors"] or 0)
            eff_claims_verified = int(doc_agg["eff_claims_verified"] or 0)
            eff_desc_only = int(doc_agg["eff_desc_only"] or 0)
            earliest_date = doc_agg["earliest_date"] or "unknown"
            latest_date = doc_agg["latest_date"] or "unknown"

            fts_count = cur.execute("SELECT count(*) FROM patent_fts;").fetchone()[0]
            jurisdictions = [
                r[0] for r in cur.execute("SELECT DISTINCT jurisdiction FROM patent_documents ORDER BY jurisdiction;").fetchall() if r[0]
            ]

            domain_counts = {}
            for row in cur.execute(
                "SELECT domain_id, count(*) FROM patent_domain_tags GROUP BY domain_id ORDER BY count(*) DESC;"
            ).fetchall():
                domain_counts[row[0]] = row[1]

            stats = {
                "total_documents": total_docs,
                "has_full_text_count": ft_docs,
                "claims_and_description_verified_count": claims_verified,
                "description_only_count": desc_only,
                "effective_claims_and_description_verified_count": eff_claims_verified,
                "effective_description_only_count": eff_desc_only,
                "effective_html_snippet_only_count": html_mirrors,
                "effective_rag_evidence_eligible_count": eff_claims_verified + eff_desc_only,
                "metadata_only_count": meta_docs,
                "fts_index_entries_count": fts_count,
                "domain_distribution": domain_counts,
                "date_range": {"earliest": earliest_date, "latest": latest_date},
                "jurisdictions": jurisdictions or ["US"],
            }
            self._stats_cache = stats
            self._stats_cache_sig = sig
            return stats
        finally:
            conn.close()

    def determine_domain_representation(self, domain_id: Optional[str]) -> str:
        """Evaluates representation level for a specific domain in the catalog."""
        if not domain_id:
            return "HIGH"

        stats = self.get_catalog_stats()
        count = stats["domain_distribution"].get(domain_id, 0)

        if count >= 500:
            return "HIGH"
        elif count >= 100:
            return "MEDIUM"
        elif count > 0:
            return "LOW"
        return "NONE"

    def search(
        self,
        query: str,
        domain_id: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        has_full_text_only: bool = False,
        has_claims_only: bool = False,
        match_mode: str = "OR",
        limit: int = 10,
        offset: int = 0,
        enable_turkish_normalization: bool = True,
        original_query: Optional[str] = None,
        displayed_count: Optional[int] = None,
    ) -> tuple[list[CatalogSearchResult], CoverageReport]:
        """
        Executes FTS5 BM25 search against patent_fts with filters and unified CoverageReport.
        Preserves original_query in CoverageReport while applying expanded_query to FTS5.
        """
        reported_query = (original_query or query).strip()
        if enable_turkish_normalization:
            norm_info = normalize_turkish_technical_query(query)
            effective_query = norm_info["expanded_query"] if norm_info["is_expanded"] else query
        else:
            effective_query = query
        fts_query = self._sanitize_fts_query(effective_query, match_mode=match_mode)

        stats = self.get_catalog_stats()
        conn = self._get_connection(read_only=True)
        try:
            cur = conn.cursor()

            where_clauses = ["patent_fts MATCH ?"]
            params: list[Any] = [fts_query]

            if domain_id:
                where_clauses.append("""
                    d.publication_number IN (
                        SELECT publication_number FROM patent_domain_tags WHERE domain_id = ?
                    )
                """)
                params.append(domain_id)

            if start_date:
                where_clauses.append("d.filing_date >= ?")
                params.append(start_date)

            if end_date:
                where_clauses.append("d.filing_date <= ?")
                params.append(end_date)

            if has_full_text_only:
                where_clauses.append("d.has_full_text = 1")

            if has_claims_only:
                where_clauses.append("d.has_claims = 1")

            where_sql = " AND ".join(where_clauses)

            count_sql = f"""
                SELECT count(*)
                FROM patent_fts f
                JOIN patent_documents d ON f.publication_number = d.publication_number
                WHERE {where_sql};
            """
            total_hits = cur.execute(count_sql, params).fetchone()[0]

            search_sql = f"""
                SELECT
                    d.*,
                    f.rank AS raw_rank
                FROM patent_fts f
                JOIN patent_documents d ON f.publication_number = d.publication_number
                WHERE {where_sql}
                ORDER BY f.rank ASC, d.publication_number ASC
                LIMIT ? OFFSET ?;
            """
            rows = cur.execute(search_sql, list(params) + [limit, offset]).fetchall()

            results: list[CatalogSearchResult] = []
            ft_in_returned = 0
            claims_in_returned = 0

            for r in rows:
                pub_num = r["publication_number"]
                class_rows = cur.execute(
                    "SELECT classification_type, classification_code FROM patent_classifications WHERE publication_number = ?;",
                    (pub_num,),
                ).fetchall()
                cpcs = [cr["classification_code"] for cr in class_rows if cr["classification_type"] == "CPC"]
                ipcs = [cr["classification_code"] for cr in class_rows if cr["classification_type"] == "IPC"]

                domain_rows = cur.execute(
                    "SELECT domain_id FROM patent_domain_tags WHERE publication_number = ?;",
                    (pub_num,),
                ).fetchall()
                domains = [dr[0] for dr in domain_rows]

                is_ft = bool(r["has_full_text"])
                is_claims = bool(r["has_claims"])
                if is_ft:
                    ft_in_returned += 1
                if is_claims:
                    claims_in_returned += 1

                raw_rank = float(r["raw_rank"])
                # FTS5 bm25() returns negative scores where more negative = higher relevance
                bm25_pos = round(-raw_rank, 4) if raw_rank < 0 else round(raw_rank, 4)

                res = CatalogSearchResult(
                    publication_number=pub_num,
                    application_number=r["application_number"],
                    title=r["title"],
                    cpc_codes=cpcs,
                    ipc_codes=ipcs,
                    filing_date=r["filing_date"] or "",
                    publication_date=r["publication_date"] or "",
                    document_kind=r["document_kind"] or "DOCUMENT_KIND_UNVERIFIED",
                    has_full_text=is_ft,
                    has_claims=is_claims,
                    claims_count=int(r["claims_count"] or 0),
                    full_text_local_path=r["full_text_local_path"],
                    text_availability_status=r["text_availability_status"],
                    fetch_status=r["fetch_status"],
                    matched_domains=domains,
                    bm25_score=bm25_pos,
                    ml_rerank_status="ML_NOT_TRAINED",
                    source_name=r["source_name"],
                    dataset_source_uri=r["dataset_source_uri"],
                    document_source_uri=r["document_source_uri"],
                    document_uri_verification_status=r["document_uri_verification_status"],
                    identity_verification_status=r["identity_verification_status"],
                    family_verification_status=r["family_verification_status"],
                    provenance=f"{r['source_name']} ({r['dataset_version']})",
                )
                results.append(res)
        finally:
            conn.close()

        rep_level = self.determine_domain_representation(domain_id)
        match_type = (
            "METADATA_TITLE_CPC_FTS5_STRICT_AND"
            if str(match_mode).upper() == "AND"
            else "METADATA_TITLE_CPC_FTS5_BROAD_OR"
        )

        coverage = generate_coverage_report(
            query_text=reported_query,
            total_matching=total_hits,
            returned_count=len(results),
            displayed_count=displayed_count if displayed_count is not None else len(results),
            corpus_version="sqlite_fts5_catalog_v2",
            local_meta_count=stats["total_documents"],
            local_full_count=stats["has_full_text_count"],
            claims_verified_count=stats["effective_claims_and_description_verified_count"],
            description_only_count=stats["effective_description_only_count"],
            html_snippet_only_count=stats["effective_html_snippet_only_count"],
            rag_evidence_eligible_count=stats["effective_rag_evidence_eligible_count"],
            legacy_catalog_claims_verified_count=stats["claims_and_description_verified_count"],
            fulltext_in_returned=ft_in_returned,
            claims_in_returned=claims_in_returned,
            active_jurisdictions=stats["jurisdictions"],
            search_mode="BROAD_DISCOVERY",
            technical_match_type=match_type,
            target_domain=domain_id,
            domain_rep_level=rep_level,
            retrieval_strategy=f"SQLite FTS5 BM25 ({match_mode.upper()} candidate discovery)",
            scanned_sources=[
                f"SQLite Catalog (total={stats['total_documents']}, local_fulltext={stats['has_full_text_count']})"
            ],
            date_range=stats["date_range"],
        )

        return results, coverage
