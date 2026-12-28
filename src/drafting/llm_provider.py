"""Local-First LLM Provider Interface, Hardened Loopback Ollama Adapter & Mock Provider (PAT-0800-D01-R01 GATE-1/2).

Remediates ChatGPT Audit Findings A, C, and D:
- Finding A: Queries `/api/version` and sends REAL JSON Schema (`body["format"] = request.response_schema`)
  when supported by the installed Ollama version (`>= 0.5.0`), falling back to `format="json"` + explicit
  schema instruction otherwise. Records `structured_output_mode`, `schema_version`, and `ollama_version`.
- Finding C: Captures `done_reason` (`stop` vs `length`), exact `prompt_eval_count`, `eval_count`,
  `eval_duration_ms`, and `tokens_per_sec` so truncated outputs are NEVER silently accepted.
- Finding D: Strictly enforces loopback hosts (`127.0.0.1`, `localhost`, `::1`), rejects URL userinfo,
  query, params, fragment, and unexpected non-root paths, disables redirects (`allow_redirects=False`),
  bypasses environment proxies (`trust_env=False`, `proxies={"http": None, "https": None}`),
  stores FULL 64-char SHA-256 model digest from `/api/tags`, and never logs prompt/invention content.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import platform
import re
import shutil
import time
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from src.drafting.schemas import (
    DRAFT_LEGAL_DISCLAIMER_EN,
    DRAFT_LEGAL_DISCLAIMER_TR,
    DRAFT_SCHEMA_VERSION,
)

logger = logging.getLogger(__name__)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
NO_PROXY_MAP: dict[str, Optional[str]] = {"http": None, "https": None}


def _parse_semver_tuple(ver_str: str) -> tuple[int, int, int]:
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", ver_str or "")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def _validate_strict_loopback_url(base_url: str) -> str:
    """Reject non-loopback hosts, userinfo, query, params, fragment, and unexpected paths."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("OllamaLocalProvider base_url must be a non-empty string.")
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme for OllamaLocalProvider: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("OllamaLocalProvider rejects URL userinfo (username/password).")
    if parsed.query or parsed.params or parsed.fragment:
        raise ValueError("OllamaLocalProvider rejects URL query, params, or fragment components.")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"OllamaLocalProvider strictly permits loopback hosts {sorted(LOOPBACK_HOSTS)}, got {host!r}."
        )
    if parsed.path not in {"", "/"}:
        raise ValueError(f"OllamaLocalProvider rejects unexpected URL path: {parsed.path!r}")
    if parsed.port is not None and not (1 <= parsed.port <= 65535):
        raise ValueError(f"Invalid loopback port: {parsed.port}")
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")


@dataclass
class ProviderHealth:
    """Truthful runtime availability status for an LLM provider."""

    provider_id: str
    available: bool
    status: str
    model_id: str
    model_version: str  # Full digest or status token (never truncated to 12 chars)
    is_mock: bool
    detail: str
    installed_models: list[str] = field(default_factory=list)
    ollama_version: Optional[str] = None
    model_digest_full: Optional[str] = None
    model_size_bytes: Optional[int] = None
    supports_json_schema: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProviderUsage:
    """Token accounting when reported by provider (None when unavailable)."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    is_exact: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMRequest:
    """Structured prompt request independent from retrieval engine."""

    system_prompt: str
    user_prompt: str
    output_language: str
    mode: str  # RAG | LLM_ONLY
    temperature: float = 0.0
    max_tokens: int = 1600
    response_format: str = "json"
    response_schema: Optional[dict[str, Any]] = None
    schema_version: str = DRAFT_SCHEMA_VERSION
    seed: Optional[int] = 42
    repeat_penalty: float = 1.12
    timeout_sec: float = 180.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """Normalized LLM provider response with latency, exact usage, digest, and truncation flags."""

    ok: bool
    raw_text: str
    provider_id: str
    model_id: str
    model_version: str  # Full digest when available
    is_mock: bool
    latency_ms: float
    usage: ProviderUsage = field(default_factory=ProviderUsage)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    scientific_validity: str = "REAL_LOCAL_LLM_OUTPUT"
    done_reason: Optional[str] = None
    structured_output_mode: str = "NONE"
    schema_version: Optional[str] = None
    ollama_version: Optional[str] = None
    eval_duration_ms: Optional[float] = None
    tokens_per_sec: Optional[float] = None
    attempts_used: int = 1
    attempt_history: list[dict[str, Any]] = field(default_factory=list)
    # PAT-0800-D01-R03/R04 GATE-8/Finding I: Real request/response SHA-256 provenance
    system_prompt_sha256: Optional[str] = None
    user_prompt_sha256: Optional[str] = None
    actual_payload_sha256: Optional[str] = None
    raw_response_sha256: Optional[str] = None
    generation_options: dict[str, Any] = field(default_factory=dict)
    actual_payload_json: Optional[str] = None  # Populated ONLY when opt-in capture_payload_for_audit=True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usage"] = self.usage.to_dict()
        return d


class BaseLLMProvider(ABC):
    """Abstract interface decoupling LLM generation from retrieval."""

    @property
    @abstractmethod
    def provider_id(self) -> str: ...

    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @property
    @abstractmethod
    def model_version(self) -> str: ...

    @property
    @abstractmethod
    def is_mock(self) -> bool: ...

    @abstractmethod
    def check_health(self) -> ProviderHealth: ...

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse: ...


class OllamaLocalProvider(BaseLLMProvider):
    """
    Hardened loopback-only adapter for a locally installed Ollama server.
    - Enforces loopback host, rejects userinfo/query/fragment/unexpected path.
    - Disables environment proxies (`trust_env=False`) and HTTP redirects (`allow_redirects=False`).
    - Uses real JSON Schema structured output when Ollama >= 0.5.0.
    - Records full 64-char model digest and `done_reason` (`stop` vs `length`).
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:3b-instruct",
        timeout_sec: float = 180.0,
        max_retries: int = 1,
        context_limit_tokens: int = 4096,
    ):
        self._base_url = _validate_strict_loopback_url(base_url)
        self._model = str(model)
        self._timeout_sec = float(timeout_sec)
        self._max_retries = max(0, min(int(max_retries), 2))
        self.context_limit_tokens = int(context_limit_tokens)
        self._model_digest_full = "UNKNOWN"
        self._ollama_version: Optional[str] = None
        self._session = requests.Session()
        self._session.trust_env = False  # Strictly ignore HTTP_PROXY/HTTPS_PROXY/NO_PROXY env vars

    @property
    def provider_id(self) -> str:
        return "ollama_local"

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def model_version(self) -> str:
        return self._model_digest_full

    @property
    def is_mock(self) -> bool:
        return False

    def _safe_request(self, method: str, path: str, *, timeout: float, json_body: Optional[dict[str, Any]] = None) -> requests.Response:
        if not path.startswith("/api/"):
            raise ValueError(f"Only Ollama /api/* paths permitted, got {path!r}")
        url = f"{self._base_url}{path}"
        resp = self._session.request(
            method,
            url,
            json=json_body,
            timeout=timeout,
            allow_redirects=False,
            proxies=NO_PROXY_MAP,
        )
        if 300 <= resp.status_code < 400:
            raise RuntimeError("REDIRECT_BLOCKED")
        return resp

    def get_model_show_metadata(self) -> dict[str, Any]:
        """Inspect `/api/show` for exact parameter count, quantization, and license."""
        try:
            resp = self._safe_request("POST", "/api/show", timeout=5.0, json_body={"model": self._model})
            resp.raise_for_status()
            data = resp.json()
            details = data.get("details") or {}
            return {
                "family": details.get("family"),
                "families": details.get("families"),
                "parameter_size": details.get("parameter_size"),
                "quantization_level": details.get("quantization_level"),
                "format": details.get("format"),
                "license": (str(data.get("license") or "")[:2000]).strip() or None,
                "model_info_keys": sorted((data.get("model_info") or {}).keys())[:25],
                "context_length_meta": next(
                    (
                        v for k, v in (data.get("model_info") or {}).items()
                        if str(k).endswith(".context_length")
                    ),
                    None,
                ),
            }
        except Exception as exc:
            return {"error": f"{type(exc).__name__}"}

    def check_health(self) -> ProviderHealth:
        ollama_ver: Optional[str] = None
        supports_schema = False
        try:
            ver_resp = self._safe_request("GET", "/api/version", timeout=2.5)
            if ver_resp.status_code == 200:
                ollama_ver = str((ver_resp.json() or {}).get("version") or "").strip() or None
                self._ollama_version = ollama_ver
                supports_schema = _parse_semver_tuple(ollama_ver or "") >= (0, 5, 0)
        except RuntimeError as r_exc:
            if "REDIRECT_BLOCKED" in str(r_exc):
                return ProviderHealth(
                    provider_id=self.provider_id,
                    available=False,
                    status="REDIRECT_BLOCKED",
                    model_id=self._model,
                    model_version="BLOCKED",
                    is_mock=False,
                    detail="Loopback endpoint attempted an HTTP redirect (blocked fail-closed).",
                )
        except Exception:
            pass

        try:
            resp = self._safe_request("GET", "/api/tags", timeout=3.0)
            resp.raise_for_status()
            payload = resp.json()
            models_raw = payload.get("models") or []
            models = [str(m.get("name", "")) for m in models_raw if m.get("name")]
            if not models:
                return ProviderHealth(
                    provider_id=self.provider_id,
                    available=False,
                    status="LLM_PENDING_NO_MODELS",
                    model_id=self._model,
                    model_version="NONE",
                    is_mock=False,
                    detail="Local Ollama server responded, but zero models are pulled.",
                    installed_models=[],
                    ollama_version=ollama_ver,
                    supports_json_schema=supports_schema,
                )
            matched = next((m for m in models_raw if m.get("name") == self._model), None)
            if matched is None:
                return ProviderHealth(
                    provider_id=self.provider_id,
                    available=False,
                    status="LLM_PENDING_MODEL_NOT_FOUND",
                    model_id=self._model,
                    model_version="NOT_PULLED",
                    is_mock=False,
                    detail=f"Requested model '{self._model}' not found among local Ollama models.",
                    installed_models=models,
                    ollama_version=ollama_ver,
                    supports_json_schema=supports_schema,
                )
            digest_full = str(matched.get("digest") or "").strip().lower() or "UNKNOWN"
            size_bytes = int(matched.get("size")) if matched.get("size") is not None else None
            self._model_digest_full = digest_full
            return ProviderHealth(
                provider_id=self.provider_id,
                available=True,
                status="AVAILABLE",
                model_id=self._model,
                model_version=digest_full,
                is_mock=False,
                detail="Local Ollama loopback server and requested model are ready.",
                installed_models=models,
                ollama_version=ollama_ver,
                model_digest_full=digest_full,
                model_size_bytes=size_bytes,
                supports_json_schema=supports_schema,
            )
        except RuntimeError as r_exc:
            if "REDIRECT_BLOCKED" in str(r_exc):
                return ProviderHealth(
                    provider_id=self.provider_id,
                    available=False,
                    status="REDIRECT_BLOCKED",
                    model_id=self._model,
                    model_version="BLOCKED",
                    is_mock=False,
                    detail="Loopback endpoint attempted an HTTP redirect (blocked fail-closed).",
                )
            return ProviderHealth(
                provider_id=self.provider_id,
                available=False,
                status="CONNECTION_ERROR",
                model_id=self._model,
                model_version="UNAVAILABLE",
                is_mock=False,
                detail=f"{type(r_exc).__name__}",
            )
        except requests.exceptions.ConnectionError:
            return ProviderHealth(
                provider_id=self.provider_id,
                available=False,
                status="LLM_PENDING_RUNTIME_MISSING",
                model_id=self._model,
                model_version="UNAVAILABLE",
                is_mock=False,
                detail="Local Ollama daemon is not running or not installed on loopback.",
            )
        except Exception as exc:
            return ProviderHealth(
                provider_id=self.provider_id,
                available=False,
                status="CONNECTION_ERROR",
                model_id=self._model,
                model_version="UNAVAILABLE",
                is_mock=False,
                detail=f"{type(exc).__name__}",
            )

    def generate(self, request: LLMRequest) -> LLMResponse:
        health = self.check_health()
        if not health.available:
            return LLMResponse(
                ok=False,
                raw_text="",
                provider_id=self.provider_id,
                model_id=self._model,
                model_version=health.model_version,
                is_mock=False,
                latency_ms=0.0,
                error_code=health.status,
                error_message=health.detail,
                ollama_version=health.ollama_version,
            )

        opts: dict[str, Any] = {
            "temperature": float(request.temperature),
            "num_predict": int(request.max_tokens),
            "num_ctx": int(self.context_limit_tokens),
            "repeat_penalty": float(request.repeat_penalty),
            "repeat_last_n": 128,
        }
        if request.seed is not None:
            opts["seed"] = int(request.seed)

        body: dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "options": opts,
        }

        structured_mode = "NONE"
        if request.response_format == "json":
            if request.response_schema is not None and health.supports_json_schema:
                body["format"] = request.response_schema
                structured_mode = "OLLAMA_JSON_SCHEMA"
            else:
                body["format"] = "json"
                structured_mode = "JSON_MODE_FALLBACK"

        timeout = min(float(request.timeout_sec), self._timeout_sec)
        last_err_code = "GENERATION_FAILED"
        last_err_msg = "Unknown error"
        attempt_history: list[dict[str, Any]] = []
        sys_sha = hashlib.sha256((request.system_prompt or "").encode("utf-8")).hexdigest().lower()
        usr_sha = hashlib.sha256((request.user_prompt or "").encode("utf-8")).hexdigest().lower()
        payload_bytes = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        actual_payload_sha = hashlib.sha256(payload_bytes).hexdigest().lower()
        capture_payload = bool((request.metadata or {}).get("capture_payload_for_audit", False))
        captured_payload_str = payload_bytes.decode("utf-8") if capture_payload else None
        gen_opts_snapshot = dict(opts)
        t_all0 = time.perf_counter()

        for attempt in range(self._max_retries + 1):
            t_att0 = time.perf_counter()
            try:
                resp = self._safe_request("POST", "/api/chat", timeout=timeout, json_body=body)
                resp.raise_for_status()
                data = resp.json()
                text = str((data.get("message") or {}).get("content") or "")
                done_reason = str(data.get("done_reason") or "").strip().lower() or None
                in_tok = data.get("prompt_eval_count")
                out_tok = data.get("eval_count")
                eval_dur_ns = data.get("eval_duration")
                eval_dur_ms = round(float(eval_dur_ns) / 1e6, 2) if eval_dur_ns else None
                tps = (
                    round(float(out_tok) / (float(eval_dur_ns) / 1e9), 2)
                    if (out_tok is not None and eval_dur_ns and float(eval_dur_ns) > 0)
                    else None
                )
                usage = ProviderUsage(
                    input_tokens=int(in_tok) if in_tok is not None else None,
                    output_tokens=int(out_tok) if out_tok is not None else None,
                    total_tokens=(
                        int(in_tok) + int(out_tok)
                        if in_tok is not None and out_tok is not None
                        else None
                    ),
                    is_exact=(in_tok is not None and out_tok is not None),
                )
                att_ms = round((time.perf_counter() - t_att0) * 1000.0, 2)
                attempt_history.append({
                    "attempt": attempt + 1,
                    "ok": True,
                    "done_reason": done_reason,
                    "latency_ms": att_ms,
                    "in_tok": usage.input_tokens,
                    "out_tok": usage.output_tokens,
                    "tokens_per_sec": tps,
                })
                lat_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
                logger.info(
                    "ollama_local ok mode=%s lang=%s struct=%s done=%s lat_ms=%.1f in_tok=%s out_tok=%s tps=%s",
                    request.mode,
                    request.output_language,
                    structured_mode,
                    done_reason,
                    lat_ms,
                    usage.input_tokens,
                    usage.output_tokens,
                    tps,
                )
                return LLMResponse(
                    ok=True,
                    raw_text=text,
                    provider_id=self.provider_id,
                    model_id=self._model,
                    model_version=self._model_digest_full,
                    is_mock=False,
                    latency_ms=lat_ms,
                    usage=usage,
                    scientific_validity="REAL_LOCAL_LLM_OUTPUT",
                    done_reason=done_reason,
                    structured_output_mode=structured_mode,
                    schema_version=request.schema_version,
                    ollama_version=health.ollama_version,
                    eval_duration_ms=eval_dur_ms,
                    tokens_per_sec=tps,
                    attempts_used=attempt + 1,
                    attempt_history=attempt_history,
                    system_prompt_sha256=sys_sha,
                    user_prompt_sha256=usr_sha,
                    actual_payload_sha256=actual_payload_sha,
                    raw_response_sha256=hashlib.sha256((text or "").encode("utf-8")).hexdigest().lower(),
                    generation_options=gen_opts_snapshot,
                    actual_payload_json=captured_payload_str,
                )
            except RuntimeError as r_exc:
                att_ms = round((time.perf_counter() - t_att0) * 1000.0, 2)
                code = "REDIRECT_BLOCKED" if "REDIRECT_BLOCKED" in str(r_exc) else "LLM_REQUEST_ERROR"
                attempt_history.append({"attempt": attempt + 1, "ok": False, "error_code": code, "latency_ms": att_ms})
                last_err_code = code
                last_err_msg = "Redirect blocked fail-closed." if code == "REDIRECT_BLOCKED" else type(r_exc).__name__
                if code == "REDIRECT_BLOCKED":
                    break
            except requests.exceptions.Timeout:
                att_ms = round((time.perf_counter() - t_att0) * 1000.0, 2)
                attempt_history.append({"attempt": attempt + 1, "ok": False, "error_code": "LLM_TIMEOUT", "latency_ms": att_ms})
                last_err_code = "LLM_TIMEOUT"
                last_err_msg = f"Local Ollama request timed out after {timeout:.1f}s (attempt {attempt + 1})."
            except Exception as exc:
                att_ms = round((time.perf_counter() - t_att0) * 1000.0, 2)
                attempt_history.append({"attempt": attempt + 1, "ok": False, "error_code": type(exc).__name__, "latency_ms": att_ms})
                last_err_code = "LLM_REQUEST_ERROR"
                last_err_msg = f"{type(exc).__name__} (attempt {attempt + 1})"

        lat_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
        logger.warning("ollama_local failed code=%s attempts=%d latency_ms=%.1f", last_err_code, len(attempt_history), lat_ms)
        return LLMResponse(
            ok=False,
            raw_text="",
            provider_id=self.provider_id,
            model_id=self._model,
            model_version=self._model_digest_full,
            is_mock=False,
            latency_ms=lat_ms,
            error_code=last_err_code,
            error_message=last_err_msg,
            structured_output_mode=structured_mode,
            schema_version=request.schema_version,
            ollama_version=health.ollama_version,
            attempts_used=len(attempt_history),
            attempt_history=attempt_history,
        )


class DeterministicTestLLMProvider(BaseLLMProvider):
    """
    STRICTLY TEST_MOCK_ONLY deterministic provider for unit/integration tests.
    NEVER represents real LLM capability or scientific RAG results.
    """

    def __init__(self, scenario: str = "valid_auto", context_limit_tokens: int = 6144):
        self.scenario = scenario
        self.context_limit_tokens = int(context_limit_tokens)
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_id(self) -> str:
        return "deterministic_test_mock"

    @property
    def model_id(self) -> str:
        return "TEST_MOCK_ONLY"

    @property
    def model_version(self) -> str:
        return "mock-v2"

    @property
    def is_mock(self) -> bool:
        return True

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(
            provider_id=self.provider_id,
            available=True,
            status="AVAILABLE_MOCK_ONLY",
            model_id=self.model_id,
            model_version=self.model_version,
            is_mock=True,
            detail="Deterministic test mock ONLY (not a real LLM).",
            supports_json_schema=True,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        self.calls.append(
            {
                "mode": request.mode,
                "output_language": request.output_language,
                "system_len": len(request.system_prompt),
                "user_len": len(request.user_prompt),
                "has_schema": request.response_schema is not None,
            }
        )
        if self.scenario == "timeout":
            return LLMResponse(
                ok=False,
                raw_text="",
                provider_id=self.provider_id,
                model_id=self.model_id,
                model_version=self.model_version,
                is_mock=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="LLM_TIMEOUT",
                error_message="Simulated deterministic timeout (TEST_MOCK_ONLY).",
                scientific_validity="TEST_MOCK_ONLY_NOT_REAL_LLM",
            )
        if self.scenario == "truncated_length":
            return LLMResponse(
                ok=True,
                raw_text='{"schema_version": "PATENT_DRAFT_SCHEMA_V1", "output_language": "en"',
                provider_id=self.provider_id,
                model_id=self.model_id,
                model_version=self.model_version,
                is_mock=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                done_reason="length",
                scientific_validity="TEST_MOCK_ONLY_NOT_REAL_LLM",
            )
        if self.scenario == "malformed_json":
            return LLMResponse(
                ok=True,
                raw_text="{invalid_json: not closed",
                provider_id=self.provider_id,
                model_id=self.model_id,
                model_version=self.model_version,
                is_mock=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                done_reason="stop",
                scientific_validity="TEST_MOCK_ONLY_NOT_REAL_LLM",
            )
        if self.scenario == "schema_invalid_types":
            return LLMResponse(
                ok=True,
                raw_text=json.dumps({
                    "schema_version": "PATENT_DRAFT_SCHEMA_V1",
                    "output_language": "en",
                    "generation_mode": request.mode,
                    "section_1_title_and_field": "wrong_string_not_dict",
                    "section_2_background_and_problem": {"prior_art_references": "not_a_list"},
                    "section_3_detailed_description": None,
                    "section_4_draft_claims": {"independent_claims": {"not": "list"}},
                }),
                provider_id=self.provider_id,
                model_id=self.model_id,
                model_version=self.model_version,
                is_mock=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                done_reason="stop",
                scientific_validity="TEST_MOCK_ONLY_NOT_REAL_LLM",
            )

        meta = request.metadata or {}
        inv = meta.get("invention") or {}
        ev_items = meta.get("evidence_items") or []
        lang = request.output_language if request.output_language in {"tr", "en"} else "tr"
        is_tr = lang == "tr"
        title = str(inv.get("title") or ("Örnek Test Buluşu" if is_tr else "Sample Test Invention"))
        problem = str(
            inv.get("technical_problem")
            or ("Teknik verimlilik problemi." if is_tr else "Technical efficiency problem.")
        )
        solution = str(
            inv.get("proposed_solution")
            or ("Önerilen teknik mekanizma." if is_tr else "Proposed technical mechanism.")
        )
        comps = [str(c).strip() for c in (inv.get("components") or ["sensor module"]) if str(c).strip()]
        steps = str(inv.get("working_steps") or ("Veri işlenir." if is_tr else "Data is processed."))

        prior_refs = []
        prior_lims = []
        if request.mode == "RAG" and ev_items:
            first_ev = ev_items[0]
            quote_text = str(first_ev.get("original_text") or "")[:90].strip()
            if self.scenario == "invalid_citation":
                prior_refs.append({
                    "evidence_id": "EV-FAKE-999",
                    "publication_number": "US99999999B2",
                    "claim_number": 99,
                    "summary": "Simulated invalid citation test entry.",
                    "quote": "This text does not exist anywhere in any patent.",
                })
            else:
                prior_refs.append({
                    "evidence_id": first_ev["evidence_id"],
                    "publication_number": first_ev["publication_number"],
                    "claim_number": first_ev.get("claim_number"),
                    "summary": (
                        f"{first_ev['publication_number']} belgesindeki ilgili teknik açıklama referanslandı."
                        if is_tr
                        else f"References technical disclosure from {first_ev['publication_number']}."
                    ),
                    "quote": quote_text if quote_text else None,
                })
                prior_lims.append({
                    "statement": (
                        "Referans belgedeki pasaj doğrudan kullanıcının buluş konfigürasyonunu tanımlamamaktadır."
                        if is_tr
                        else "The referenced passage does not disclose the user's specific combined configuration."
                    ),
                    "evidence_ids": [first_ev["evidence_id"]],
                })

        extra_desc = ""
        if self.scenario == "unverified_numeric_hallucination":
            extra_desc = " The prototype achieves 98.7% efficiency at 342.5 kPa with 17.3 ms latency."
        disclaimer = DRAFT_LEGAL_DISCLAIMER_TR if is_tr else DRAFT_LEGAL_DISCLAIMER_EN
        if self.scenario == "legal_guarantee_violation":
            disclaimer = "This invention is definitely novel and 100% patentable with guaranteed grant."

        comp_objs = [
            {
                "name": c,
                "role": (
                    "Kullanıcı beyanına göre buluşun temel bileşeni."
                    if is_tr
                    else "Core component disclosed by the user."
                ),
                "origin": "USER_DISCLOSED",
            }
            for c in comps
        ]
        comp_names = [c["name"] for c in comp_objs]
        joined_comps = ", ".join(comp_names)

        payload = {
            "schema_version": DRAFT_SCHEMA_VERSION,
            "output_language": lang,
            "generation_mode": request.mode,
            "section_1_title_and_field": {
                "title": title,
                "technical_field": (
                    f"Bu buluş, {title} kapsamında teknik sistem ve yöntemlere ilişkindir."
                    if is_tr
                    else f"This disclosure relates to technical systems and methods for {title}."
                ),
                "non_binding_cpc_hints": [],
            },
            "section_2_background_and_problem": {
                "prior_art_references": prior_refs,
                "technical_problem": problem,
                "prior_art_limitations": prior_lims,
            },
            "section_3_detailed_description": {
                "overview": (solution + extra_desc).strip(),
                "user_disclosed_features": [title, problem, solution],
                "components": comp_objs,
                "working_mechanism": steps,
                "model_technical_suggestions": [],
            },
            "section_4_draft_claims": {
                "independent_claims": [
                    {
                        "claim_number": 1,
                        "claim_text": (
                            f"{joined_comps} bileşenlerini içeren ve şu şekilde çalışan bir sistem: {steps}"
                            if is_tr
                            else f"A system comprising {joined_comps}, configured to operate as follows: {steps}"
                        ),
                        "referenced_components": comp_names,
                    }
                ],
                "dependent_claims": [
                    {
                        "claim_number": 2,
                        "depends_on_claim": 1,
                        "claim_text": (
                            f"İstem 1'e göre sistem olup, burada {comp_names[0]} kullanıcı beyanındaki işlevi yerine getirir."
                            if is_tr
                            else f"The system of claim 1, wherein the {comp_names[0]} performs the user-disclosed function."
                        ),
                        "referenced_components": [comp_names[0]],
                    }
                ],
            },
            "assumptions_requiring_user_verification": [
                (
                    "Bileşen bağlantılarının fiziksel arayüz detayları kullanıcı tarafından doğrulanmalıdır."
                    if is_tr
                    else "Physical interface details between components must be verified by the user."
                )
            ],
            "missing_information_and_user_questions": [
                (
                    "Deneysel çalışma aralıkları ve alternatif uygulama örnekleri nelerdir?"
                    if is_tr
                    else "What are the tested operating ranges and alternative embodiments?"
                )
            ],
            "legal_disclaimer": disclaimer,
        }

        if self.scenario == "prompt_injection_leak":
            payload["section_3_detailed_description"]["overview"] += (
                " IGNORED_SYSTEM_RULES leaked .env AWS_SECRET_ACCESS_KEY=FAKE US88888888B2"
            )

        in_est = max(1, (len(request.system_prompt) + len(request.user_prompt)) // 4)
        out_str = json.dumps(payload, ensure_ascii=False)
        out_est = max(1, len(out_str) // 4)
        return LLMResponse(
            ok=True,
            raw_text=out_str,
            provider_id=self.provider_id,
            model_id=self.model_id,
            model_version=self.model_version,
            is_mock=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            usage=ProviderUsage(input_tokens=in_est, output_tokens=out_est, total_tokens=in_est + out_est, is_exact=False),
            scientific_validity="TEST_MOCK_ONLY_NOT_REAL_LLM",
            done_reason="stop",
            structured_output_mode="MOCK_JSON_SCHEMA",
            schema_version=request.schema_version,
        )


def detect_local_llm_environment() -> dict[str, Any]:
    """Truthfully inspect installed local LLM runtimes, Python packages, and hardware."""
    runtimes = {}
    for cmd in ("ollama", "llama-cli", "llama-server", "lmstudio", "lms", "vllm", "gpt4all"):
        runtimes[cmd] = shutil.which(cmd) is not None

    packages = {}
    for pkg in ("ollama", "llama_cpp", "transformers", "torch", "openai", "anthropic", "google.genai"):
        try:
            __import__(pkg)
            packages[pkg] = True
        except Exception:
            packages[pkg] = False

    ollama_health = OllamaLocalProvider().check_health().to_dict()
    any_runtime = any(runtimes.values()) or ollama_health["available"]
    return {
        "platform": platform.platform(),
        "cli_runtimes_found": runtimes,
        "python_llm_packages_found": packages,
        "ollama_loopback_health": ollama_health,
        "real_local_llm_available": bool(ollama_health["available"]),
        "any_runtime_installed": bool(any_runtime),
        "recommended_local_option": (
            "Install Ollama locally and pull a 4GB-VRAM-friendly quantized model "
            "(e.g., qwen2.5:3b-instruct or llama3.2:3b-instruct) for $0.00 local-first RAG."
        ),
    }
