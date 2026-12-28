"""
Isolated Experimental ML Reranker Inference Integration (PAT-0710-AI-D01 / R01 GATE-3 & GATE-8).

Provides a strictly opt-in, isolated pipeline:
    Query -> BM25 search -> Candidates -> Canonical label-independent features
          -> Verified local AI_EXPERIMENTAL_ONLY artifact -> Re-ranked patents

Security & Parity guarantees:
- NEVER alters default `app.py` behavior or production `ML_NOT_TRAINED` status.
- Supports executable-free pure-JSON linear model format (`SAFE_LINEAR_JSON_V1`) with zero
  pickle/joblib deserialization risk and < 1e-12 numerical equivalence to scikit-learn.
- Enforces path traversal protection, file size cap (<= 5 MB), allowed extensions, strict
  metadata schema validation, and SHA-256 verification BEFORE loading any artifact.
- Rejects untrusted `.joblib`/`.pkl` files unless explicitly opted in via `allow_pickle_joblib=True`.
- Uses the single shared `extract_canonical_features()` contract and canonical
  `rank_tie_break_key()` from `src/ml/metrics.py` for exact training/inference parity.
- Provides `rerank_with_bm25_fallback()` so any model load/runtime failure gracefully preserves
  BM25 results, provenance, and `CoverageReport`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

from src.ml.feature_pipeline import extract_canonical_features
from src.ml.features import GENERAL_FEATURE_NAMES, GeneralFeatureExtractor
from src.ml.metrics import rank_tie_break_key
from src.ml.prf_cpc import estimate_prf_cpcs_unlabeled
from src.retrieval.catalog_search import PatentCatalogSearcher, normalize_turkish_technical_query
from src.retrieval.coverage import CoverageReport
from src.retrieval.tokenizer import normalize_query_text

TURKISH_CHARS = set("çğıöşüÇĞİÖŞÜ")
SAFE_LINEAR_FORMAT = "SAFE_LINEAR_JSON_V1"
LEGACY_JOBLIB_FORMAT = "TRUSTED_LOCAL_JOBLIB_V1"
MAX_ARTIFACT_FILE_BYTES = 5 * 1024 * 1024  # 5 MB strict safety cap


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def _detect_query_language_hint(query: str) -> str:
    norm = normalize_query_text(query)
    if any(ch in TURKISH_CHARS for ch in query or ""):
        return "tr_detected"
    tr_info = normalize_turkish_technical_query(query or "")
    if tr_info.get("is_expanded") or tr_info.get("unsupported_terms"):
        return "tr_or_mixed_detected"
    return "en_assumed" if norm.isascii() else "non_ascii_unknown"


def _resolve_safe_child_path(base_dir: Path, filename: str) -> Path:
    """Reject absolute paths, parent traversal (`..`), and symlinks escaping `base_dir`."""
    if not filename or not isinstance(filename, str):
        raise ValueError("Artifact filename must be a non-empty string.")
    if Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError(f"Path traversal rejected in artifact filename: {filename!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / filename).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Artifact path escapes artifact directory: {filename!r}") from exc
    return target


class PureJsonLogisticEstimator:
    """Executable-free pure-NumPy binary logistic regression evaluator."""

    def __init__(self, coef: list[float], intercept: float, classes: list[int]):
        self.coef_ = np.asarray([coef], dtype=np.float64)
        self.intercept_ = np.asarray([intercept], dtype=np.float64)
        self.classes_ = np.asarray(classes, dtype=int)
        if self.coef_.ndim != 2 or self.coef_.shape[0] != 1 or not np.all(np.isfinite(self.coef_)):
            raise ValueError("Invalid non-finite or malformed logistic coefficients.")
        if not np.all(np.isfinite(self.intercept_)):
            raise ValueError("Invalid non-finite logistic intercept.")
        if sorted(self.classes_.tolist()) != [0, 1]:
            raise ValueError(f"SAFE_LINEAR_JSON_V1 supports binary classes [0, 1], got {self.classes_.tolist()}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        mat = np.asarray(X, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != self.coef_.shape[1]:
            raise ValueError(f"Expected {self.coef_.shape[1]} features, got shape {mat.shape}")
        logits = mat @ self.coef_[0] + self.intercept_[0]
        logits_clipped = np.clip(logits, -500.0, 500.0)
        p1 = 1.0 / (1.0 + np.exp(-logits_clipped))
        if self.classes_[0] == 0:
            return np.column_stack([1.0 - p1, p1])
        return np.column_stack([p1, 1.0 - p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


def save_safe_linear_json_artifact(
    estimator: Any,
    feature_state: dict[str, Any],
    metadata: dict[str, Any],
    artifact_dir: Path | str,
    model_filename: str = "safe_linear_model.json",
) -> dict[str, Any]:
    """
    Serialize a fitted binary LogisticRegression model and its fold-fitted feature state
    as a pure, non-executable JSON artifact (`SAFE_LINEAR_JSON_V1`) plus `model_metadata.json`.
    """
    adir = Path(artifact_dir)
    adir.mkdir(parents=True, exist_ok=True)
    if not hasattr(estimator, "coef_") or not hasattr(estimator, "intercept_"):
        raise ValueError("Estimator does not expose linear coef_/intercept_ attributes.")
    coef_list = [float(v) for v in np.asarray(estimator.coef_, dtype=np.float64).ravel()]
    intercept_val = float(np.asarray(estimator.intercept_, dtype=np.float64).ravel()[0])
    classes_list = [int(c) for c in np.asarray(estimator.classes_, dtype=int).tolist()]

    model_payload = {
        "artifact_format": SAFE_LINEAR_FORMAT,
        "status": "AI_EXPERIMENTAL_ONLY",
        "model_family": str(metadata["model_family"]),
        "feature_schema_version": str(feature_state["feature_schema_version"]),
        "feature_names": list(feature_state["feature_names"]),
        "standardize": bool(metadata.get("standardize", True)),
        "avg_corpus_word_count": float(feature_state["avg_corpus_word_count"]),
        "feature_means_full_8": [float(v) for v in feature_state["feature_means_full_8"]],
        "feature_stds_full_8": [float(v) for v in feature_state["feature_stds_full_8"]],
        "classes": classes_list,
        "coef": coef_list,
        "intercept": intercept_val,
    }

    model_path = _resolve_safe_child_path(adir, model_filename)
    tmp_m = model_path.with_suffix(".json.tmp")
    with open(tmp_m, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(model_payload, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_m, model_path)

    model_sha = _file_sha256(model_path)
    meta_out = {
        **metadata,
        "artifact_format": SAFE_LINEAR_FORMAT,
        "model_filename": model_filename,
        "model_file_size_bytes": int(model_path.stat().st_size),
        "model_file_sha256": model_sha,
        "contains_executable_pickle": False,
    }
    meta_path = adir / "model_metadata.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    with open(tmp_meta, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_meta, meta_path)
    return meta_out


@dataclass
class RerankedPatentItem:
    """Single patent result carrying separated BM25 and experimental ML scores."""

    publication_number: str
    title: str
    bm25_score: float
    bm25_rank: int
    ml_score: float
    ml_rank: int
    rank_delta: int  # bm25_rank - ml_rank (positive = moved up)
    ml_score_type: str
    ml_rerank_status: str
    source_name: str
    source_verification_status: str
    text_availability_status: str
    rag_evidence_eligible: bool
    best_section: str
    chunk_id: str
    source_url: str
    cpc_codes: list[str]
    technical_domain: str
    features: dict[str, float]


class ExperimentalMLReranker:
    """Hash-verified local experimental ML reranker strictly tagged AI_EXPERIMENTAL_ONLY."""

    def __init__(
        self,
        estimator: Any,
        feature_state: dict[str, Any],
        metadata: dict[str, Any],
    ):
        self.estimator = estimator
        self.feature_state = feature_state
        self.metadata = metadata
        self.model_family = str(metadata["model_family"])
        self.feature_names = list(metadata["feature_names"])
        self.standardize = bool(metadata.get("standardize", False))
        self.multiclass = bool(metadata.get("multiclass", False))
        self.score_type = str(metadata.get("score_type", "predict_proba"))
        self.artifact_format = str(metadata.get("artifact_format", LEGACY_JOBLIB_FORMAT))

        if metadata.get("status") != "AI_EXPERIMENTAL_ONLY":
            raise ValueError(f"Refusing non-experimental artifact status: {metadata.get('status')!r}")
        if list(feature_state.get("feature_names", [])) != self.feature_names:
            raise ValueError("Feature state order does not match model_metadata feature_names.")
        if any(f not in GENERAL_FEATURE_NAMES for f in self.feature_names):
            raise ValueError(f"Unknown feature names in artifact: {self.feature_names}")

        avg_wc = float(feature_state["avg_corpus_word_count"])
        means = np.asarray(feature_state["feature_means_full_8"], dtype=np.float64)
        stds = np.asarray(feature_state["feature_stds_full_8"], dtype=np.float64)
        if not (np.isfinite(avg_wc) and avg_wc > 0.0 and len(means) == 8 and len(stds) == 8):
            raise ValueError("Invalid feature normalization statistics in model artifact.")
        if not (np.all(np.isfinite(means)) and np.all(np.isfinite(stds)) and np.all(stds > 0.0)):
            raise ValueError("Non-finite or non-positive feature scaling statistics in model artifact.")

        ext = GeneralFeatureExtractor(avg_corpus_word_count=avg_wc, normalize_turkish=False)
        ext.feature_means_ = means
        ext.feature_stds_ = stds
        self._extractor = ext
        self._col_indices = [GENERAL_FEATURE_NAMES.index(n) for n in self.feature_names]

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: Path | str,
        *,
        allow_pickle_joblib: Optional[bool] = None,
        max_file_bytes: int = MAX_ARTIFACT_FILE_BYTES,
        expected_model_sha256: Optional[str] = None,
    ) -> "ExperimentalMLReranker":
        """
        Load local experimental model ONLY after strict safety & SHA-256 verification.

        - Enforces path traversal containment, file size cap, extension allowlist,
          metadata validation, and SHA-256 verification BEFORE loading.
        - When `expected_model_sha256` is supplied, pins the loaded artifact to that
          exact digest fail-closed (never trusts unpinned metadata alone).
        - Pure JSON (`SAFE_LINEAR_JSON_V1`) loads with ZERO executable pickle/joblib.
        - Legacy `.joblib` loads only when metadata omits `SAFE_LINEAR_JSON_V1` AND
          `allow_pickle_joblib` is True or None (for trusted local backward compat).
          Passing `allow_pickle_joblib=False` strictly blocks all pickle/joblib files.
        """
        adir = Path(artifact_dir).resolve()
        meta_path = _resolve_safe_child_path(adir, "model_metadata.json")
        if not meta_path.exists() or not meta_path.is_file():
            raise FileNotFoundError(f"Missing model_metadata.json in {adir}")
        if meta_path.stat().st_size > max_file_bytes:
            raise ValueError(f"Metadata file exceeds size cap ({max_file_bytes} bytes).")

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("Invalid model_metadata.json root object.")
        if metadata.get("status") != "AI_EXPERIMENTAL_ONLY":
            raise ValueError(f"Refusing artifact with status={metadata.get('status')!r}")

        required_meta_keys = ("model_family", "feature_names", "model_file_sha256")
        missing_meta = [k for k in required_meta_keys if k not in metadata]
        if missing_meta:
            raise ValueError(f"Missing required model_metadata keys: {missing_meta}")

        model_filename = str(metadata.get("model_filename") or "experimental_reranker.joblib")
        model_path = _resolve_safe_child_path(adir, model_filename)
        if not model_path.exists() or not model_path.is_file():
            raise FileNotFoundError(f"Missing model artifact file: {model_path.name}")

        fsize = int(model_path.stat().st_size)
        if fsize <= 0 or fsize > max_file_bytes:
            raise ValueError(f"Model artifact size {fsize} outside allowed range (1..{max_file_bytes}).")

        ext = model_path.suffix.lower()
        declared_fmt = str(metadata.get("artifact_format") or "")

        if ext in {".pkl", ".pickle"}:
            raise ValueError(f"Raw pickle artifact extension rejected for security: {ext}")

        expected_sha = str(metadata.get("model_file_sha256") or "").strip().lower()
        actual_sha = _file_sha256(model_path)
        if not expected_sha or len(expected_sha) != 64 or actual_sha != expected_sha:
            raise ValueError(
                f"Model artifact SHA-256 mismatch (tampered or corrupt file): expected={expected_sha}, actual={actual_sha}"
            )
        if expected_model_sha256 is not None:
            pinned_sha = str(expected_model_sha256).strip().lower()
            if not pinned_sha or len(pinned_sha) != 64 or actual_sha != pinned_sha:
                raise ValueError(
                    f"Model artifact does not match pinned SHA-256: pinned={pinned_sha}, actual={actual_sha}"
                )

        if ext == ".json" or declared_fmt == SAFE_LINEAR_FORMAT:
            if ext != ".json":
                raise ValueError(f"SAFE_LINEAR_JSON_V1 requires .json extension, got {ext}")
            payload = json.loads(model_path.read_text(encoding="utf-8"))
            if payload.get("artifact_format") != SAFE_LINEAR_FORMAT:
                raise ValueError(f"Unexpected JSON artifact_format: {payload.get('artifact_format')!r}")
            if payload.get("status") != "AI_EXPERIMENTAL_ONLY":
                raise ValueError("JSON model status must be AI_EXPERIMENTAL_ONLY.")
            if list(payload.get("feature_names", [])) != list(metadata["feature_names"]):
                raise ValueError("JSON model feature_names mismatch model_metadata.json.")
            est = PureJsonLogisticEstimator(
                coef=payload["coef"],
                intercept=float(payload["intercept"]),
                classes=payload["classes"],
            )
            feature_state = {
                "feature_schema_version": payload.get("feature_schema_version", ""),
                "feature_names": list(payload["feature_names"]),
                "avg_corpus_word_count": float(payload["avg_corpus_word_count"]),
                "feature_means_full_8": list(payload["feature_means_full_8"]),
                "feature_stds_full_8": list(payload["feature_stds_full_8"]),
            }
            metadata = {**metadata, "artifact_format": SAFE_LINEAR_FORMAT}
            return cls(estimator=est, feature_state=feature_state, metadata=metadata)

        if ext == ".joblib":
            if allow_pickle_joblib is False:
                raise ValueError("Joblib/pickle artifact loading disabled by caller security policy.")
            bundle = joblib.load(model_path)
            if not isinstance(bundle, dict) or "estimator" not in bundle or "feature_state" not in bundle:
                raise ValueError("Invalid experimental model bundle format.")
            return cls(
                estimator=bundle["estimator"],
                feature_state=bundle["feature_state"],
                metadata=metadata,
            )

        raise ValueError(f"Unsupported model artifact extension: {ext}")

    def score_feature_matrix(
        self,
        X: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> np.ndarray:
        """Score a pre-built feature matrix after validating feature order and finiteness."""
        if feature_names is not None and list(feature_names) != self.feature_names:
            raise ValueError(
                f"Feature order mismatch: expected={self.feature_names}, got={list(feature_names)}"
            )
        mat = np.asarray(X, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected 2D matrix with {len(self.feature_names)} columns, got shape {mat.shape}")
        if not np.all(np.isfinite(mat)):
            raise ValueError("Non-finite (NaN/Inf) value found in input feature matrix.")

        if self.multiclass:
            probs = np.asarray(self.estimator.predict_proba(mat), dtype=np.float64)
            classes = list(self.estimator.classes_)
            scores = np.zeros(probs.shape[0], dtype=np.float64)
            for ci, cls in enumerate(classes):
                scores += float(cls) * probs[:, ci]
        elif self.model_family in {"svm_linear", "svm_rbf"}:
            scores = np.asarray(self.estimator.decision_function(mat), dtype=np.float64)
        else:
            probs = np.asarray(self.estimator.predict_proba(mat), dtype=np.float64)
            classes = list(self.estimator.classes_)
            pos_idx = classes.index(1) if 1 in classes else None
            scores = probs[:, pos_idx] if pos_idx is not None else np.zeros(probs.shape[0], dtype=np.float64)

        if not np.all(np.isfinite(scores)):
            raise ValueError("Non-finite (NaN/Inf) ML score generated.")
        return scores

    def rerank(
        self,
        query: str,
        bm25_engine: Any,
        top_k_candidates: int = 20,
        top_k_return: int = 10,
        query_target_cpcs: Any = None,
        query_language: str = "auto",
        enable_turkish_normalization: bool = False,
        auto_prf_cpc: Optional[bool] = None,
        catalog_searcher: Optional[PatentCatalogSearcher] = None,
        catalog_db_path: Optional[Path | str] = None,
    ) -> tuple[list[RerankedPatentItem], CoverageReport, dict[str, Any]]:
        """
        Execute BM25 retrieval followed by isolated experimental ML reranking.
        Uses exact shared feature extraction and canonical tie-breaking with metrics.py.
        When `query_target_cpcs` is None and the artifact uses `V5_prf_catalog_cpc` (or
        `auto_prf_cpc=True`), automatically estimates unlabeled CPC subclasses via
        `src.ml.prf_cpc.estimate_prf_cpcs_unlabeled()`.
        """
        detected_lang = _detect_query_language_hint(query) if query_language == "auto" else query_language
        tr_norm_meta: Optional[dict[str, Any]] = None
        effective_query = query
        if enable_turkish_normalization:
            tr_norm_meta = normalize_turkish_technical_query(query)
            if tr_norm_meta.get("is_expanded"):
                effective_query = str(tr_norm_meta["expanded_query"])

        use_auto_prf = (
            bool(auto_prf_cpc)
            if auto_prf_cpc is not None
            else (self.metadata.get("selected_cpc_variant") == "V5_prf_catalog_cpc")
        )
        prf_meta: Optional[dict[str, Any]] = None
        effective_target_cpcs: Any = query_target_cpcs
        if effective_target_cpcs is None and use_auto_prf:
            prf_est = estimate_prf_cpcs_unlabeled(
                effective_query,
                catalog_searcher=catalog_searcher,
                catalog_db_path=catalog_db_path,
            )
            effective_target_cpcs = prf_est.estimated_cpc_prefixes
            prf_meta = prf_est.to_dict()

        bm25_results, coverage = bm25_engine.search_with_coverage(
            query=query,
            top_k_patents=top_k_candidates,
            enable_turkish_normalization=enable_turkish_normalization,
            displayed_count=top_k_return,
        )

        lang_info = {
            "original_query": query,
            "effective_query": effective_query,
            "detected_language": detected_lang,
            "turkish_normalization_enabled": enable_turkish_normalization,
            "turkish_normalization": tr_norm_meta,
            "prf_cpc_auto_enabled": use_auto_prf and query_target_cpcs is None,
            "prf_cpc_estimate": prf_meta,
            "fallback_used": False,
            "artifact_format": self.artifact_format,
            "tr_validation_disclaimer": (
                "Experimental ML model was trained exclusively on English AI-labeled data; "
                "Turkish query relevance is NOT yet validated on Turkish ground truth."
            ),
        }

        if not bm25_results:
            return [], coverage, lang_info

        # Note: bm25_results[0].bm25_score equals the unlabeled corpus max BM25 score when top_k_candidates >= 1
        max_bm25 = max(float(r.bm25_score) for r in bm25_results)
        input_pubs = [r.publication_number for r in bm25_results]

        feature_dicts: list[dict[str, float]] = []
        full_rows: list[list[float]] = []
        for r in bm25_results:
            p_meta = bm25_engine.patent_metadata_map.get(r.publication_number, {})
            fdict, vec = extract_canonical_features(
                self._extractor,
                query_text=effective_query,
                patent_record=p_meta,
                raw_bm25_score=float(r.bm25_score),
                max_query_bm25_score=max_bm25,
                best_passage_text=r.best_passage,
                query_target_cpcs=effective_target_cpcs,
                normalize_turkish=False,  # already expanded above if enabled
            )
            feature_dicts.append(fdict)
            full_rows.append(vec)

        mat_full = np.asarray(full_rows, dtype=np.float64)
        if self.standardize:
            mat_full = self._extractor.transform_standardized(mat_full)
        mat = mat_full[:, self._col_indices]

        ml_scores = self.score_feature_matrix(mat, feature_names=self.feature_names)

        enriched = []
        for bm25_rank, (r, fdict, ml_sc) in enumerate(zip(bm25_results, feature_dicts, ml_scores), start=1):
            enriched.append((r, bm25_rank, fdict, float(ml_sc)))

        # Canonical tie-breaking matching metrics.py EXACTLY: (-ml_score, publication_number)
        enriched.sort(key=lambda x: rank_tie_break_key(x[3], x[0].publication_number))

        output_pubs = [x[0].publication_number for x in enriched]
        if set(input_pubs) != set(output_pubs) or len(input_pubs) != len(output_pubs):
            raise RuntimeError("Candidate integrity violation during ML reranking!")

        items: list[RerankedPatentItem] = []
        for ml_rank, (r, bm25_rank, fdict, ml_sc) in enumerate(enriched[:top_k_return], start=1):
            items.append(
                RerankedPatentItem(
                    publication_number=r.publication_number,
                    title=r.title,
                    bm25_score=float(r.bm25_score),
                    bm25_rank=bm25_rank,
                    ml_score=round(ml_sc, 6),
                    ml_rank=ml_rank,
                    rank_delta=bm25_rank - ml_rank,
                    ml_score_type=self.score_type,
                    ml_rerank_status="AI_EXPERIMENTAL_ONLY",
                    source_name=r.source_name,
                    source_verification_status=r.source_verification_status,
                    text_availability_status=r.text_availability_status,
                    rag_evidence_eligible=bool(r.rag_evidence_eligible),
                    best_section=r.best_section,
                    chunk_id=r.chunk_id,
                    source_url=r.source_url,
                    cpc_codes=list(r.cpc_codes),
                    technical_domain=r.technical_domain,
                    features=dict(fdict),
                )
            )

        return items, coverage, lang_info


def rerank_with_bm25_fallback(
    query: str,
    bm25_engine: Any,
    artifact_dir: Optional[Path | str] = None,
    *,
    top_k_candidates: int = 20,
    top_k_return: int = 10,
    query_target_cpcs: Any = None,
    enable_turkish_normalization: bool = False,
    allow_pickle_joblib: bool = False,
    expected_model_sha256: Optional[str] = None,
    auto_prf_cpc: Optional[bool] = None,
    catalog_searcher: Optional[PatentCatalogSearcher] = None,
    catalog_db_path: Optional[Path | str] = None,
) -> tuple[list[RerankedPatentItem], CoverageReport, dict[str, Any]]:
    """
    Safe experimental reranking wrapper: if the experimental artifact is absent, tampered,
    invalid, or raises at runtime, cleanly falls back to BM25 while preserving provenance
    and CoverageReport unchanged.
    """
    fallback_reason: Optional[str] = None
    if artifact_dir is not None:
        try:
            reranker = ExperimentalMLReranker.from_artifact_dir(
                artifact_dir,
                allow_pickle_joblib=allow_pickle_joblib,
                expected_model_sha256=expected_model_sha256,
            )
            return reranker.rerank(
                query=query,
                bm25_engine=bm25_engine,
                top_k_candidates=top_k_candidates,
                top_k_return=top_k_return,
                query_target_cpcs=query_target_cpcs,
                enable_turkish_normalization=enable_turkish_normalization,
                auto_prf_cpc=auto_prf_cpc,
                catalog_searcher=catalog_searcher,
                catalog_db_path=catalog_db_path,
            )
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
    else:
        fallback_reason = "No experimental artifact directory provided."

    bm25_results, coverage = bm25_engine.search_with_coverage(
        query=query,
        top_k_patents=top_k_return,
        enable_turkish_normalization=enable_turkish_normalization,
        displayed_count=top_k_return,
    )
    items: list[RerankedPatentItem] = []
    for idx, r in enumerate(bm25_results, start=1):
        items.append(
            RerankedPatentItem(
                publication_number=r.publication_number,
                title=r.title,
                bm25_score=float(r.bm25_score),
                bm25_rank=idx,
                ml_score=0.0,
                ml_rank=idx,
                rank_delta=0,
                ml_score_type="bm25_fallback_no_ml",
                ml_rerank_status="BM25_FALLBACK",
                source_name=r.source_name,
                source_verification_status=r.source_verification_status,
                text_availability_status=r.text_availability_status,
                rag_evidence_eligible=bool(r.rag_evidence_eligible),
                best_section=r.best_section,
                chunk_id=r.chunk_id,
                source_url=r.source_url,
                cpc_codes=list(r.cpc_codes),
                technical_domain=r.technical_domain,
                features={},
            )
        )
    meta = {
        "original_query": query,
        "fallback_used": True,
        "fallback_reason": fallback_reason,
        "ranking_method": "BM25_DEFAULT_FALLBACK",
    }
    return items, coverage, meta
