"""BM25 Passage Indexing and Patent Retrieval Engine (PAT-0302 to PAT-0305 / PAT-0610-D01).

Utilizes rank-bm25 (BM25Okapi) to index section-aware passage chunks, aggregates passage scores
to patent level via max-pooling, and delivers source-attributed results across versioned corpora
(BASELINE_V1, MULTIDOMAIN_V2, GENERAL_V3) with unified CoverageReport support.
"""

from dataclasses import asdict, dataclass, field
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from src.retrieval.coverage import CoverageReport, generate_coverage_report
from src.retrieval.catalog_search import normalize_turkish_technical_query
from src.retrieval.tokenizer import tokenize

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def compute_chunks_sha256(chunks: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 digest of a publication's chunks in order."""
    payload = "\n".join(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in chunks)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().lower()


def _is_html_mirror_record(record: dict[str, Any]) -> bool:
    """
    Identifies records sourced from Google Patents Public HTML Mirrors (.html/.htm)
    so old manifest SHA-256 hashes never silently promote HTML snippets to full claims/RAG eligibility.
    """
    if not isinstance(record, dict) or not record:
        return False
    source_name = str(record.get("source_name") or "").strip().lower()
    source_type = str(record.get("source_type") or "").strip().lower()
    text_status = str(record.get("text_availability_status") or "").strip().upper()
    raw_path = str(
        record.get("raw_file_path") or record.get("raw_html_path") or record.get("raw_source_path") or ""
    ).strip().lower()
    if raw_path.endswith((".html", ".htm")):
        return True
    if "html" in source_name or "html" in source_type:
        return True
    if text_status == "HTML_SNIPPET_VERIFIED_ONLY":
        return True
    return False

CORPUS_VERSIONS: dict[str, dict[str, Any]] = {
    "BASELINE_V1": {
        "version_id": "BASELINE_V1",
        "label": "BASELINE_V1 (34 Patent — Sabit Regresyon Korpusu)",
        "patents_path": PROJECT_ROOT / "data" / "processed" / "patents.jsonl",
        "chunks_path": PROJECT_ROOT / "data" / "processed" / "chunks.jsonl",
        "verification_manifest_path": PROJECT_ROOT / "data_manifest.json",
        "description": "Smart Irrigation reference baseline (34 patents, 1,504 chunks, description+abstract).",
    },
    "MULTIDOMAIN_V2": {
        "version_id": "MULTIDOMAIN_V2",
        "label": "MULTIDOMAIN_V2 (109 Patent — Çok Alanlı Önizleme)",
        "patents_path": PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents_combined.jsonl",
        "chunks_path": PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_chunks_combined.jsonl",
        "verification_manifest_path": PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_v2_manifest.json",
        "description": "Combined 4-domain preview corpus (34 baseline + 75 multidomain with claims).",
    },
    "GENERAL_V3": {
        "version_id": "GENERAL_V3",
        "label": "GENERAL_V3 (Birleşik Genişletilmiş Tam Metin Korpusu)",
        "patents_path": PROJECT_ROOT / "data" / "staging" / "general_v3" / "general_v3_combined_patents.jsonl",
        "chunks_path": PROJECT_ROOT / "data" / "staging" / "general_v3" / "general_v3_combined_chunks.jsonl",
        "verification_manifest_path": PROJECT_ROOT / "artifacts" / "PAT-0620-D01_general_v3_physical_audit_manifest.csv",
        "description": "Unified general-purpose multi-domain full-text corpus (V1 + V2 + V3).",
    },
}


def _companion_summary_path(manifest_path: Optional[Path]) -> Optional[Path]:
    if not manifest_path or manifest_path.suffix.lower() != ".csv":
        return None
    if manifest_path.name.endswith("_physical_audit_manifest.csv"):
        return manifest_path.with_name(
            manifest_path.name.replace("_physical_audit_manifest.csv", "_physical_audit_summary.json")
        )
    return manifest_path.with_suffix(".summary.json")


def get_corpus_state_signature(corpus_version: str) -> tuple:
    """Returns filesystem (path, mtime_ns, size) signature for corpus + verification manifests & companion summaries."""
    cfg = CORPUS_VERSIONS.get(corpus_version)
    if not cfg:
        return (corpus_version,)
    v_path = Path(cfg["verification_manifest_path"]) if cfg.get("verification_manifest_path") else None
    watch_paths: list[Optional[Path]] = [
        Path(cfg["patents_path"]) if cfg.get("patents_path") else None,
        Path(cfg["chunks_path"]) if cfg.get("chunks_path") else None,
        v_path,
        _companion_summary_path(v_path),
    ]
    if corpus_version == "GENERAL_V3":
        watch_paths.extend([
            PROJECT_ROOT / "data_manifest.json",
            PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_v2_manifest.json",
        ])
    sig_parts = []
    for p in watch_paths:
        if p and p.exists():
            st = p.stat()
            sig_parts.append((str(p), st.st_mtime_ns, st.st_size))
        else:
            sig_parts.append((str(p), 0, 0))
    return tuple(sig_parts)


@dataclass
class SearchResult:
    """Attributed patent search result with passage provenance (PAT-0305 / PAT-0610-D01-R02)."""
    publication_number: str
    application_number: Optional[str]
    title: str
    bm25_score: float
    ranking_method: str = "BM25"
    best_passage: str = ""
    best_section: str = ""
    chunk_id: str = ""
    internal_chunk_locator: str = ""
    source_document_locator: Optional[str] = None
    source_url: str = ""
    cpc_codes: list[str] = field(default_factory=list)
    top_passages: list[dict[str, Any]] = field(default_factory=list)
    inventors: list[str] = field(default_factory=list)
    assignee: Optional[str] = None
    total_matching_patents: int = 0
    # Gate A3 / A6 / R02 additions: explicit separation between text presence and source verification
    source_name: str = ""
    source_verification_status: str = "UNVERIFIED_UNBACKED_SOURCE"
    text_presence_status: str = "PASSAGE_TEXT_ONLY"
    text_availability_status: str = "UNVERIFIED_LOCAL_TEXT"
    rag_evidence_eligible: bool = False
    has_full_text: bool = True
    has_claims: bool = False
    claims_count: int = 0
    technical_domain: str = ""
    ml_rerank_status: str = "ML_NOT_TRAINED"

    @property
    def score(self) -> float:
        """Alias for bm25_score."""
        return self.bm25_score

    def to_dict(self) -> dict[str, Any]:
        """Convert dataclass to dictionary."""
        d = asdict(self)
        d["score"] = self.bm25_score
        return d


class BM25SearchEngine:
    """In-memory BM25Okapi search engine operating on manifest-verified, non-quarantined passage chunks."""

    def __init__(
        self,
        chunks_path: Optional[Path] = None,
        patents_path: Optional[Path] = None,
        corpus_version: str = "BASELINE_V1",
        verification_manifest_path: Optional[Path] = None,
    ):
        root_dir = Path(__file__).resolve().parent.parent.parent
        self.corpus_version = corpus_version
        if chunks_path is None and patents_path is None and corpus_version in CORPUS_VERSIONS:
            cfg = CORPUS_VERSIONS[corpus_version]
            self.chunks_path = Path(cfg["chunks_path"])
            self.patents_path = Path(cfg["patents_path"])
            self.verification_manifest_path: Optional[Path] = (
                Path(verification_manifest_path)
                if verification_manifest_path is not None
                else Path(cfg["verification_manifest_path"])
            )
        else:
            self.chunks_path = Path(chunks_path) if chunks_path else (root_dir / "data" / "processed" / "chunks.jsonl")
            self.patents_path = Path(patents_path) if patents_path else (root_dir / "data" / "processed" / "patents.jsonl")
            self.verification_manifest_path = Path(verification_manifest_path) if verification_manifest_path else None

        self.chunks: list[dict[str, Any]] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.patent_metadata_map: dict[str, dict[str, Any]] = {}
        self.quarantined_pubs: set[str] = set()
        self.excluded_quarantined_chunks_count: int = 0
        self.verified_pub_status: dict[str, tuple[str, str]] = {}
        self.verification_failures: list[str] = []
        self._state_sig: Optional[tuple] = None
        self.is_indexed = False

        self._load_and_index()

    @classmethod
    def from_corpus_version(cls, corpus_version: str) -> "BM25SearchEngine":
        """Explicitly loads a versioned corpus; raises FileNotFoundError instead of silently falling back."""
        if corpus_version not in CORPUS_VERSIONS:
            raise ValueError(f"Unknown corpus_version '{corpus_version}'. Expected one of {list(CORPUS_VERSIONS.keys())}")
        cfg = CORPUS_VERSIONS[corpus_version]
        c_path = Path(cfg["chunks_path"])
        p_path = Path(cfg["patents_path"])
        v_path = Path(cfg["verification_manifest_path"]) if cfg.get("verification_manifest_path") else None
        if not c_path.exists() or not p_path.exists():
            raise FileNotFoundError(
                f"Configured corpus version '{corpus_version}' files missing: chunks={c_path}, patents={p_path}"
            )
        return cls(
            chunks_path=c_path,
            patents_path=p_path,
            corpus_version=corpus_version,
            verification_manifest_path=v_path,
        )

    def _compute_state_signature(self) -> tuple:
        watch: list[Optional[Path]] = [
            self.patents_path,
            self.chunks_path,
            self.verification_manifest_path,
            _companion_summary_path(self.verification_manifest_path),
        ]
        if self.corpus_version == "GENERAL_V3":
            watch.extend([
                PROJECT_ROOT / "data_manifest.json",
                PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_v2_manifest.json",
            ])
        parts = []
        for p in watch:
            if p and p.exists():
                st = p.stat()
                parts.append((str(p), st.st_mtime_ns, st.st_size))
            else:
                parts.append((str(p), 0, 0))
        return tuple(parts)

    @staticmethod
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest().lower()

    def _load_verification_registry(
        self,
        raw_patent_hashes: dict[str, str],
        actual_chunk_hashes: dict[str, str],
        patents_file_sha: str,
        chunks_file_sha: str,
        parsed_chunks_ref: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[dict[str, tuple[str, str]], set[str], list[str]]:
        """
        Loads source verification & quarantine state strictly from verified manifests.
        Fail-closed:
        - Requires real SHA-256 record_hash AND chunks_sha256 on CSV manifests (never allows missing hashes).
        - Requires file-level SHA-256 binding to both patent and chunk files when companion summary or JSON manifest exists.
        - Never self-mints VERIFIED from text length or chunk existence alone.
        """
        verified: dict[str, tuple[str, str]] = {}
        quarantined: set[str] = set()
        failures: list[str] = []

        # Check record-level explicit quarantine markers first (keep HTML snippet records searchable, never drop them)
        for pub, p_data in self.patent_metadata_map.items():
            t_stat = str(p_data.get("text_availability_status") or "").upper()
            v_stat = str(p_data.get("validation_status") or p_data.get("final_validation_status") or "").upper()
            if (
                bool(p_data.get("quarantined"))
                or t_stat in {"NEEDS_SOURCE_REVIEW", "SOURCE_IDENTITY_CONFLICT"}
                or "QUARANTINED" in t_stat
                or "QUARANTINED" in v_stat
            ):
                quarantined.add(pub)

        # Helper to attest a JSONL file (patents + chunks) against a SHA-256 JSON manifest
        def _register_verified_jsonl_pubs(
            jsonl_path: Path,
            expected_patents_sha: str,
            chunks_jsonl_path: Optional[Path],
            expected_chunks_sha: str,
            allow_v2_domain_tag_on_v1: bool = False,
        ) -> None:
            if (
                not jsonl_path.exists()
                or not SHA256_HEX_RE.match(expected_patents_sha.lower())
                or self._file_sha256(jsonl_path) != expected_patents_sha.lower()
            ):
                failures.append(f"PATENTS_FILE_SHA256_MISMATCH:{jsonl_path.name}")
                return
            if (
                chunks_jsonl_path is None
                or not chunks_jsonl_path.exists()
                or not SHA256_HEX_RE.match(expected_chunks_sha.lower())
                or self._file_sha256(chunks_jsonl_path) != expected_chunks_sha.lower()
            ):
                failures.append(f"CHUNKS_FILE_SHA256_MISMATCH:{chunks_jsonl_path.name if chunks_jsonl_path else 'NONE'}")
                return

            chunks_by_pub_local: dict[str, list[dict[str, Any]]] = {}
            for line in chunks_jsonl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ch = json.loads(line)
                cpub = str(ch.get("publication_number") or "").strip().upper()
                if cpub:
                    chunks_by_pub_local.setdefault(cpub, []).append(ch)

            chunks_by_pub_active_no_domain: dict[str, list[dict[str, Any]]] = {}
            if allow_v2_domain_tag_on_v1 and parsed_chunks_ref:
                for ch in parsed_chunks_ref:
                    cpub = str(ch.get("publication_number") or "").strip().upper()
                    if cpub:
                        chunks_by_pub_active_no_domain.setdefault(cpub, []).append(
                            {k: v for k, v in ch.items() if k != "domain"}
                        )

            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                p = str(rec.get("publication_number") or "").strip().upper()
                if not p or p in quarantined:
                    continue
                rec_sha_expected = hashlib.sha256(line.strip().encode("utf-8")).hexdigest().lower()
                if raw_patent_hashes.get(p) != rec_sha_expected:
                    failures.append(f"{p}:RAW_RECORD_SHA_MISMATCH")
                    continue
                exp_pub_chunks_sha = compute_chunks_sha256(chunks_by_pub_local.get(p, []))
                chunk_match = bool(actual_chunk_hashes.get(p) and actual_chunk_hashes.get(p) == exp_pub_chunks_sha)
                if not chunk_match and allow_v2_domain_tag_on_v1 and p in chunks_by_pub_active_no_domain:
                    stripped_actual_sha = compute_chunks_sha256(chunks_by_pub_active_no_domain[p])
                    stripped_exp_sha = compute_chunks_sha256(
                        [{k: v for k, v in c.items() if k != "domain"} for c in chunks_by_pub_local.get(p, [])]
                    )
                    chunk_match = stripped_actual_sha == stripped_exp_sha
                if not chunk_match:
                    failures.append(f"{p}:CHUNKS_SHA_MISMATCH")
                    continue

                # Gate 0 / PAT-0700-D01 Section 01: HTML mirrors MUST remain snippet-limited across ALL corpus versions
                if _is_html_mirror_record(rec):
                    verified[p] = ("LOCAL_HTML_SNIPPET_VERIFIED_ONLY", "HTML_SNIPPET_VERIFIED_ONLY")
                    continue

                claims = rec.get("claims") or []
                desc = (rec.get("description") or rec.get("description_text") or "").strip()
                has_valid_claims = (
                    isinstance(claims, list)
                    and len(claims) > 0
                    and all(isinstance(c, dict) and str(c.get("claim_text") or "").strip() for c in claims)
                )
                if has_valid_claims and len(desc) >= 500:
                    verified[p] = ("MANIFEST_SHA256_VERIFIED", "CLAIMS_AND_DESCRIPTION_VERIFIED")
                elif len(desc) >= 500:
                    verified[p] = ("MANIFEST_SHA256_VERIFIED", "DESCRIPTION_AVAILABLE")

        v_path = self.verification_manifest_path
        if v_path and v_path.exists():
            if v_path.suffix.lower() == ".csv":
                summary_p = _companion_summary_path(v_path)
                is_combined_verified = False
                file_level_ok = True

                if summary_p and summary_p.exists():
                    try:
                        sum_data = json.loads(summary_p.read_text(encoding="utf-8"))
                    except Exception:
                        sum_data = {}
                        file_level_ok = False
                        failures.append("CORRUPT_COMPANION_SUMMARY_JSON")

                    exp_csv_sha = str(sum_data.get("manifest_csv_sha256") or "").strip().lower()
                    if not SHA256_HEX_RE.match(exp_csv_sha) or exp_csv_sha != self._file_sha256(v_path):
                        file_level_ok = False
                        failures.append("MANIFEST_CSV_SHA256_MISMATCH")

                    audited = sum_data.get("audited_files") or {}
                    exp_comb_p = str(audited.get("combined_patents_sha256") or "").strip().lower()
                    exp_comb_c = str(audited.get("combined_chunks_sha256") or "").strip().lower()
                    exp_v3_p = str(audited.get("v3_patents_sha256") or "").strip().lower()
                    exp_v3_c = str(audited.get("v3_chunks_sha256") or "").strip().lower()

                    if (
                        audited.get("combined_relation_verified") is True
                        and SHA256_HEX_RE.match(exp_comb_p)
                        and SHA256_HEX_RE.match(exp_comb_c)
                        and patents_file_sha == exp_comb_p
                        and chunks_file_sha == exp_comb_c
                    ):
                        is_combined_verified = True
                    elif (
                        SHA256_HEX_RE.match(exp_v3_p)
                        and SHA256_HEX_RE.match(exp_v3_c)
                        and patents_file_sha == exp_v3_p
                        and chunks_file_sha == exp_v3_c
                    ):
                        is_combined_verified = False
                    else:
                        file_level_ok = False
                        failures.append("AUDITED_CORPUS_FILE_SHA256_MISMATCH")
                elif self.corpus_version == "GENERAL_V3" and self.patents_path.name == "general_v3_combined_patents.jsonl":
                    file_level_ok = False
                    failures.append("MISSING_COMPANION_AUDIT_SUMMARY_FOR_COMBINED_V3")

                if file_level_ok:
                    with open(v_path, "r", encoding="utf-8", newline="") as f:
                        for row in csv.DictReader(f):
                            pub = str(row.get("publication_number") or "").strip().upper()
                            f_stat = str(row.get("final_validation_status") or "").strip().upper()
                            raw_ok = str(row.get("raw_hash_verified") or "").strip().lower() == "true"
                            chk_ok = str(row.get("chunks_validation_status") or "").strip().upper() == "VERIFIED"
                            rec_hash_expected = str(row.get("record_hash") or "").strip().lower()
                            rec_hash_actual = raw_patent_hashes.get(pub, "")
                            chk_hash_expected = str(row.get("chunks_sha256") or "").strip().lower()
                            chk_hash_actual = actual_chunk_hashes.get(pub, "")
                            row_text_stat = str(row.get("text_availability_status") or "").strip()

                            # Optional file-level hashes directly embedded in CSV columns
                            row_pf_sha = str(row.get("patents_file_sha256") or "").strip().lower()
                            row_cf_sha = str(row.get("chunks_file_sha256") or "").strip().lower()
                            if row_pf_sha and row_pf_sha != patents_file_sha:
                                failures.append(f"{pub}:PATENTS_FILE_SHA256_MISMATCH")
                                continue
                            if row_cf_sha and row_cf_sha != chunks_file_sha:
                                failures.append(f"{pub}:CHUNKS_FILE_SHA256_MISMATCH")
                                continue

                            if not pub:
                                continue
                            if f_stat.startswith("QUARANTINED") or f_stat != "PASSED":
                                quarantined.add(pub)
                                continue
                            if row_text_stat not in {"CLAIMS_AND_DESCRIPTION_VERIFIED", "DESCRIPTION_AVAILABLE"}:
                                failures.append(f"{pub}:INVALID_TEXT_STATUS:{row_text_stat}")
                                continue
                            if (
                                raw_ok
                                and chk_ok
                                and SHA256_HEX_RE.match(rec_hash_expected)
                                and SHA256_HEX_RE.match(rec_hash_actual)
                                and rec_hash_expected == rec_hash_actual
                                and SHA256_HEX_RE.match(chk_hash_expected)
                                and SHA256_HEX_RE.match(chk_hash_actual)
                                and chk_hash_expected == chk_hash_actual
                            ):
                                if _is_html_mirror_record(self.patent_metadata_map.get(pub, {})):
                                    verified[pub] = ("LOCAL_HTML_SNIPPET_VERIFIED_ONLY", "HTML_SNIPPET_VERIFIED_ONLY")
                                else:
                                    verified[pub] = ("MANIFEST_AND_RAW_VERIFIED", row_text_stat)
                            else:
                                failures.append(f"{pub}:HASH_OR_FLAG_VERIFICATION_FAILED")

                # Attest V1 + V2 portion inside combined GENERAL_V3 ONLY when combined relation + V1/V2 manifests verify
                if file_level_ok and is_combined_verified:
                    v1_man_p = PROJECT_ROOT / "data_manifest.json"
                    if v1_man_p.exists():
                        v1_m = json.loads(v1_man_p.read_text(encoding="utf-8"))
                        v1_p_sha = v1_m.get("files", {}).get("patents_jsonl", {}).get("sha256", "")
                        v1_c_sha = v1_m.get("files", {}).get("chunks_jsonl", {}).get("sha256", "")
                        _register_verified_jsonl_pubs(
                            PROJECT_ROOT / "data" / "processed" / "patents.jsonl",
                            v1_p_sha,
                            PROJECT_ROOT / "data" / "processed" / "chunks.jsonl",
                            v1_c_sha,
                        )
                    v2_man_p = PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "multidomain_v2_manifest.json"
                    if v2_man_p.exists():
                        v2_m = json.loads(v2_man_p.read_text(encoding="utf-8"))
                        v2_stg = v2_m.get("corpus_versions", {}).get("multidomain_v2_staging", {})
                        _register_verified_jsonl_pubs(
                            PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl",
                            v2_stg.get("preview_patents_sha256", ""),
                            PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_chunks.jsonl",
                            v2_stg.get("preview_chunks_sha256", ""),
                        )
            elif v_path.suffix.lower() == ".json":
                m_data = json.loads(v_path.read_text(encoding="utf-8"))
                # Physical audit summary JSON support
                if "quarantined_records" in m_data:
                    for qr in m_data.get("quarantined_records", []):
                        qp = str(qr.get("publication_number") or "").strip().upper()
                        if qp:
                            quarantined.add(qp)
                # Baseline V1 data_manifest.json
                if "files" in m_data and "patents_jsonl" in m_data["files"]:
                    exp_p_sha = str(m_data["files"]["patents_jsonl"].get("sha256", "")).lower()
                    exp_c_sha = str(m_data["files"].get("chunks_jsonl", {}).get("sha256", "")).lower()
                    if (
                        SHA256_HEX_RE.match(exp_p_sha)
                        and SHA256_HEX_RE.match(exp_c_sha)
                        and patents_file_sha == exp_p_sha
                        and chunks_file_sha == exp_c_sha
                    ):
                        _register_verified_jsonl_pubs(self.patents_path, exp_p_sha, self.chunks_path, exp_c_sha)
                    else:
                        failures.append("BASELINE_V1_MANIFEST_SHA256_MISMATCH")
                # Multidomain V2 manifest
                if "corpus_versions" in m_data and "multidomain_v2_combined_preview" in m_data["corpus_versions"]:
                    comb = m_data["corpus_versions"]["multidomain_v2_combined_preview"]
                    exp_p_sha = str(comb.get("combined_patents_sha256", "")).lower()
                    exp_c_sha = str(comb.get("combined_chunks_sha256", "")).lower()
                    if (
                        SHA256_HEX_RE.match(exp_p_sha)
                        and SHA256_HEX_RE.match(exp_c_sha)
                        and patents_file_sha == exp_p_sha
                        and chunks_file_sha == exp_c_sha
                    ):
                        v1_sha = m_data["corpus_versions"].get("baseline_v1", {}).get("patents_sha256", "")
                        v1_c_sha = m_data["corpus_versions"].get("baseline_v1", {}).get("chunks_sha256", "")
                        v2_sha = m_data["corpus_versions"].get("multidomain_v2_staging", {}).get("preview_patents_sha256", "")
                        v2_c_sha = m_data["corpus_versions"].get("multidomain_v2_staging", {}).get("preview_chunks_sha256", "")
                        _register_verified_jsonl_pubs(
                            PROJECT_ROOT / "data" / "processed" / "patents.jsonl",
                            v1_sha,
                            PROJECT_ROOT / "data" / "processed" / "chunks.jsonl",
                            v1_c_sha,
                            allow_v2_domain_tag_on_v1=True,
                        )
                        _register_verified_jsonl_pubs(
                            PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_patents.jsonl",
                            v2_sha,
                            PROJECT_ROOT / "data" / "staging" / "multidomain_v2" / "preview_chunks.jsonl",
                            v2_c_sha,
                        )
                    else:
                        failures.append("MULTIDOMAIN_V2_MANIFEST_SHA256_MISMATCH")

        return verified, quarantined, failures

    def _load_and_index(self) -> None:
        """Load chunks and patents from disk, verify manifests & hashes, filter quarantined documents, and build BM25Okapi index."""
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"Chunks corpus not found at {self.chunks_path}. Run pipeline first.")

        self.patent_metadata_map = {}
        raw_patent_hashes: dict[str, str] = {}
        patents_file_sha = ""
        if self.patents_path.exists():
            patents_file_sha = self._file_sha256(self.patents_path)
            for line in self.patents_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                p_data = json.loads(line)
                pub = str(p_data.get("publication_number") or "").strip().upper()
                if pub:
                    self.patent_metadata_map[pub] = p_data
                    raw_patent_hashes[pub] = hashlib.sha256(line.strip().encode("utf-8")).hexdigest().lower()

        chunks_file_sha = self._file_sha256(self.chunks_path)
        parsed_chunks: list[dict[str, Any]] = []
        chunks_by_pub: dict[str, list[dict[str, Any]]] = {}
        chunk_ids_seen = set()
        for line_num, line in enumerate(self.chunks_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            chunk = json.loads(line)

            cid = chunk.get("chunk_id")
            if not cid or cid in chunk_ids_seen:
                raise ValueError(f"Invalid or duplicate chunk_id at line {line_num}: {cid}")
            chunk_ids_seen.add(cid)

            text = chunk.get("text", "").strip()
            if not text:
                raise ValueError(f"Empty text in chunk {cid} at line {line_num}")

            pub = str(chunk.get("publication_number") or "").strip().upper()
            parsed_chunks.append(chunk)
            chunks_by_pub.setdefault(pub, []).append(chunk)

        actual_chunk_hashes = {pub: compute_chunks_sha256(chs) for pub, chs in chunks_by_pub.items()}

        self.verified_pub_status, self.quarantined_pubs, self.verification_failures = self._load_verification_registry(
            raw_patent_hashes=raw_patent_hashes,
            actual_chunk_hashes=actual_chunk_hashes,
            patents_file_sha=patents_file_sha,
            chunks_file_sha=chunks_file_sha,
            parsed_chunks_ref=parsed_chunks,
        )

        self.chunks = []
        self.tokenized_corpus = []
        self.excluded_quarantined_chunks_count = 0

        for chunk in parsed_chunks:
            pub = str(chunk.get("publication_number") or "").strip().upper()
            if pub in self.quarantined_pubs:
                self.excluded_quarantined_chunks_count += 1
                continue

            tokens = tokenize(chunk.get("text", "").strip(), remove_stopwords=True)
            self.chunks.append(chunk)
            self.tokenized_corpus.append(tokens)

        if not self.chunks:
            raise ValueError(f"No valid non-quarantined chunks loaded from {self.chunks_path}")

        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self._state_sig = self._compute_state_signature()
        self.is_indexed = True

    def search(
        self,
        query: str,
        top_k_patents: int = 20,
        max_passages_per_patent: int = 3,
        enable_turkish_normalization: bool = False,
    ) -> list[SearchResult]:
        """
        Execute BM25 search across non-quarantined passage chunks, aggregate scores to patent level
        using max-pooling, and return distinct results with explicit separation between
        text presence and manifest verification status.
        """
        if self._state_sig != self._compute_state_signature():
            self._load_and_index()

        if not self.is_indexed or not self.bm25:
            raise RuntimeError("BM25 index is not initialized.")

        effective_query = query
        if enable_turkish_normalization:
            norm_info = normalize_turkish_technical_query(query)
            if norm_info["is_expanded"]:
                effective_query = norm_info["expanded_query"]

        query_tokens = tokenize(effective_query, remove_stopwords=True)
        if not query_tokens:
            return []

        passage_scores = self.bm25.get_scores(query_tokens)

        patent_matches: dict[str, list[tuple[float, dict[str, Any]]]] = {}

        for score, chunk in zip(passage_scores, self.chunks):
            if not math.isfinite(score) or score <= 0.0:
                continue

            pub = str(chunk["publication_number"]).strip().upper()
            if pub in self.quarantined_pubs:
                continue
            if pub not in patent_matches:
                patent_matches[pub] = []
            patent_matches[pub].append((float(score), chunk))

        if not patent_matches:
            return []

        patent_aggregated: list[tuple[float, str, list[tuple[float, dict[str, Any]]]]] = []

        for pub, matches in patent_matches.items():
            matches.sort(key=lambda x: x[0], reverse=True)
            max_score = matches[0][0]
            patent_aggregated.append((max_score, pub, matches))

        patent_aggregated.sort(key=lambda x: (-x[0], x[1]))
        selected_patents = patent_aggregated[:top_k_patents]

        results: list[SearchResult] = []
        for max_score, pub, matches in selected_patents:
            p_meta = self.patent_metadata_map.get(pub, {})
            best_chunk = matches[0][1]

            claims_list = p_meta.get("claims") or []
            has_claims = bool(isinstance(claims_list, list) and len(claims_list) > 0)
            claims_count = len(claims_list) if has_claims else 0
            desc = (p_meta.get("description") or p_meta.get("description_text") or "").strip()
            has_desc_record = len(desc) >= 500
            has_any_text = len(desc) >= 50 or bool(best_chunk.get("text"))

            # Factual text presence (purely describes text existence, NOT source verification!)
            if has_desc_record and has_claims:
                text_presence = "CLAIMS_AND_DESCRIPTION_PRESENT"
            elif has_desc_record:
                text_presence = "DESCRIPTION_PRESENT"
            else:
                text_presence = "PASSAGE_TEXT_ONLY"

            # Source verification status MUST come from verified manifest registry, NEVER self-minted!
            verified_entry = self.verified_pub_status.get(pub)
            if verified_entry is not None and pub not in self.quarantined_pubs:
                src_verif, attested_status = verified_entry
                if _is_html_mirror_record(p_meta):
                    src_verif = "LOCAL_HTML_SNIPPET_VERIFIED_ONLY"
                    text_status = "HTML_SNIPPET_VERIFIED_ONLY"
                    rag_eligible = False
                else:
                    text_status = attested_status
                    rag_eligible = attested_status in {"CLAIMS_AND_DESCRIPTION_VERIFIED", "DESCRIPTION_AVAILABLE"}
            else:
                src_verif = (
                    "UNVERIFIED_MANIFEST_MISMATCH"
                    if (self.verification_manifest_path is not None or self.verification_failures)
                    else "UNVERIFIED_UNBACKED_SOURCE"
                )
                text_status = "UNVERIFIED_LOCAL_TEXT" if has_desc_record else "PASSAGE_ONLY_UNVERIFIED"
                rag_eligible = False

            domain_label = p_meta.get("primary_domain") or p_meta.get("technical_domain") or "Unknown"

            top_passages_list = [
                {
                    "chunk_id": m[1]["chunk_id"],
                    "section": m[1]["section"],
                    "score": round(m[0], 4),
                    "text": m[1]["text"],
                    "internal_chunk_locator": m[1].get("internal_chunk_locator", m[1].get("source_locator", "")),
                    "source_document_locator": m[1].get("source_document_locator"),
                }
                for m in matches[:max_passages_per_patent]
            ]

            res = SearchResult(
                publication_number=pub,
                application_number=p_meta.get("application_number"),
                title=p_meta.get("title", best_chunk.get("text", "")[:60]),
                bm25_score=round(max_score, 4),
                ranking_method="BM25",
                best_passage=best_chunk["text"],
                best_section=best_chunk["section"],
                chunk_id=best_chunk["chunk_id"],
                internal_chunk_locator=best_chunk.get("internal_chunk_locator", best_chunk.get("source_locator", "")),
                source_document_locator=best_chunk.get("source_document_locator"),
                source_url=best_chunk.get("source_url", p_meta.get("source_url", f"https://patents.google.com/patent/{pub}/en")),
                cpc_codes=p_meta.get("cpc_codes", []),
                top_passages=top_passages_list,
                inventors=p_meta.get("inventors", []),
                assignee=p_meta.get("assignee"),
                total_matching_patents=len(patent_aggregated),
                source_name=p_meta.get("source_name", "Local Patent Corpus"),
                source_verification_status=src_verif,
                text_presence_status=text_presence,
                text_availability_status=text_status,
                rag_evidence_eligible=rag_eligible,
                has_full_text=has_any_text,
                has_claims=has_claims,
                claims_count=claims_count,
                technical_domain=domain_label,
                ml_rerank_status="ML_NOT_TRAINED",
            )
            results.append(res)

        return results

    def search_with_coverage(
        self,
        query: str,
        top_k_patents: int = 20,
        max_passages_per_patent: int = 3,
        enable_turkish_normalization: bool = False,
        displayed_count: Optional[int] = None,
    ) -> tuple[list[SearchResult], CoverageReport]:
        """Executes passage BM25 search and returns a unified CoverageReport."""
        results = self.search(
            query=query,
            top_k_patents=top_k_patents,
            max_passages_per_patent=max_passages_per_patent,
            enable_turkish_normalization=enable_turkish_normalization,
        )

        non_quarantined_pubs = (
            {p for p in self.patent_metadata_map if p not in self.quarantined_pubs}
            or {str(c["publication_number"]).strip().upper() for c in self.chunks}
        )
        total_local = len(non_quarantined_pubs)
        claims_verified_total = sum(
            1
            for p in non_quarantined_pubs
            if self.verified_pub_status.get(p, ("", ""))[1] == "CLAIMS_AND_DESCRIPTION_VERIFIED"
        )
        desc_only_total = sum(
            1
            for p in non_quarantined_pubs
            if self.verified_pub_status.get(p, ("", ""))[1] == "DESCRIPTION_AVAILABLE"
        )
        html_snippet_only_total = sum(
            1
            for p in non_quarantined_pubs
            if self.verified_pub_status.get(p, ("", ""))[1] == "HTML_SNIPPET_VERIFIED_ONLY"
        )
        rag_eligible_total = claims_verified_total + desc_only_total

        total_matching = results[0].total_matching_patents if results else 0
        retrieved_cnt = len(results)
        shown_cnt = min(displayed_count, retrieved_cnt) if displayed_count is not None else retrieved_cnt
        ft_returned = sum(1 for r in results if r.has_full_text)
        claims_returned = sum(1 for r in results if r.has_claims)

        dates = sorted(
            str(p.get("publication_date", ""))[:10]
            for p in self.patent_metadata_map.values()
            if p.get("publication_date")
        )
        date_range = {"earliest": dates[0], "latest": dates[-1]} if dates else {"earliest": "unknown", "latest": "unknown"}

        coverage = generate_coverage_report(
            query_text=query,
            total_matching=total_matching,
            returned_count=retrieved_cnt,
            displayed_count=shown_cnt,
            corpus_version=self.corpus_version,
            local_meta_count=total_local,
            local_full_count=total_local,
            claims_verified_count=claims_verified_total,
            description_only_count=desc_only_total,
            html_snippet_only_count=html_snippet_only_total,
            rag_evidence_eligible_count=rag_eligible_total,
            fulltext_in_returned=ft_returned,
            claims_in_returned=claims_returned,
            search_mode="TECHNICAL_EVIDENCE_SEARCH",
            technical_match_type="FULLTEXT_PASSAGE_BM25",
            domain_rep_level="HIGH" if total_local >= 100 else "MEDIUM",
            retrieval_strategy=f"BM25Okapi Section-Aware Passage Max-Pooling ({self.corpus_version})",
            scanned_sources=[
                f"{self.corpus_version} (local_patents={total_local}, claims_verified={claims_verified_total}, "
                f"html_snippet_only={html_snippet_only_total}, rag_eligible={rag_eligible_total})"
            ],
            date_range=date_range,
        )
        return results, coverage
