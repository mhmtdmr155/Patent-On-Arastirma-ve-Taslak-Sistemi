"""Fail-Closed Experiment Checkpoint Manager & Truly Blind Reviewer Packet (PAT-0800-D01-R02 GATE-9).

Fixes ChatGPT R01 Audit Findings:
A. Checkpoint resume NEVER trusts `(scenario_id, condition)` alone — requires EXACT match
   across all 10 fingerprint fields (dataset, config, code, model digest, prompt template,
   payload, schema version, evidence bundle fingerprint, condition, retrieval query).
   Detects corrupt/truncated JSONL (backs up to `.bak`) and rejects duplicate keys.
B. Blind reviewer packet strips `Mode: RAG/LLM_ONLY`, `Verification Summary`, model IDs,
   and condition labels, presents matched scenario blocks with original user disclosure,
   includes failed/blocked runs transparently, and stores the answer key separately!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any, Optional

from src.ml.experiment_runner import atomic_write_csv, atomic_write_json

FINGERPRINT_FIELDS = (
    "dataset_sha256",
    "config_sha256",
    "code_sha256",
    "model_digest",
    "prompt_template_sha256",
    "payload_sha256",
    "schema_version",
    "evidence_bundle_fingerprint",
    "condition",
    "retrieval_query_sha256",
)


class DuplicateCheckpointKeyError(RuntimeError):
    """Raised when a checkpoint JSONL contains duplicate `(scenario_id, condition)` entries."""


class CorruptCheckpointError(RuntimeError):
    """Raised when a checkpoint JSONL contains a truncated or malformed line."""


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest().lower()


def compute_code_fingerprint(file_paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(file_paths, key=lambda x: str(x)):
        h.update(p.name.encode("utf-8"))
        h.update(b"\x00")
        if p.exists():
            h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest().lower()


def compute_evidence_fingerprint(evidence_items: list[dict[str, Any]]) -> str:
    if not evidence_items:
        return sha256_text("NO_EVIDENCE")
    sig = [
        {
            "id": e.get("evidence_id"),
            "pub": e.get("publication_number"),
            "cid": e.get("chunk_id"),
            "h": e.get("source_hash"),
        }
        for e in evidence_items
    ]
    return sha256_text(json.dumps(sig, sort_keys=True, ensure_ascii=False))


@dataclass
class RunFingerprint:
    dataset_sha256: str
    config_sha256: str
    code_sha256: str
    model_digest: str
    prompt_template_sha256: str
    payload_sha256: str
    schema_version: str
    evidence_bundle_fingerprint: str
    condition: str
    retrieval_query_sha256: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    def digest(self) -> str:
        return sha256_text(json.dumps(self.to_dict(), sort_keys=True))


class ExperimentCheckpointManager:
    """Fail-closed append-safe JSONL checkpoint manager."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = Path(checkpoint_path)
        self.records: dict[tuple[str, str], dict[str, Any]] = {}

    def load_strict(self, *, backup_on_corrupt: bool = False) -> dict[tuple[str, str], dict[str, Any]]:
        self.records = {}
        if not self.checkpoint_path.exists():
            return self.records

        raw = self.checkpoint_path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        seen: dict[tuple[str, str], dict[str, Any]] = {}
        for ln_no, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("Checkpoint line is not a JSON object.")
            except Exception as exc:
                if backup_on_corrupt:
                    bak = self.checkpoint_path.with_suffix(self.checkpoint_path.suffix + ".corrupt.bak")
                    shutil.copy2(self.checkpoint_path, bak)
                raise CorruptCheckpointError(
                    f"Corrupt/truncated JSONL at {self.checkpoint_path.name}:{ln_no}: {type(exc).__name__}"
                ) from exc

            sid = obj.get("scenario_id")
            cond = obj.get("condition")
            fp = obj.get("fingerprint")
            if not sid or not cond or not isinstance(fp, dict):
                raise CorruptCheckpointError(
                    f"Missing scenario_id/condition/fingerprint at {self.checkpoint_path.name}:{ln_no}."
                )
            missing_fp = [k for k in FINGERPRINT_FIELDS if k not in fp or not isinstance(fp.get(k), str)]
            if missing_fp:
                raise CorruptCheckpointError(
                    f"Missing fingerprint fields {missing_fp} at {self.checkpoint_path.name}:{ln_no}."
                )
            key = (str(sid), str(cond))
            if key in seen:
                raise DuplicateCheckpointKeyError(
                    f"Duplicate checkpoint key {key} at {self.checkpoint_path.name}:{ln_no}."
                )
            seen[key] = obj

        self.records = seen
        return self.records

    def get_if_matching(
        self,
        scenario_id: str,
        condition: str,
        expected_fp: RunFingerprint,
    ) -> Optional[dict[str, Any]]:
        """Return cached record ONLY if ALL 10 fingerprint fields match identically."""
        rec = self.records.get((scenario_id, condition))
        if rec is None:
            return None
        stored_fp = rec.get("fingerprint") or {}
        exp = expected_fp.to_dict()
        for k in FINGERPRINT_FIELDS:
            if stored_fp.get(k) != exp.get(k):
                return None
        return rec

    def append_record(
        self,
        scenario_id: str,
        condition: str,
        fp: RunFingerprint,
        payload: dict[str, Any],
    ) -> None:
        key = (scenario_id, condition)
        if key in self.records:
            raise DuplicateCheckpointKeyError(f"Refusing duplicate checkpoint append for {key}.")
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "scenario_id": scenario_id,
            "condition": condition,
            "fingerprint": fp.to_dict(),
            "fingerprint_digest": fp.digest(),
            **payload,
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with open(self.checkpoint_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self.records[key] = entry


_STRIP_PATTERNS = (
    re.compile(r"\*\*(?:Mod|Mode):\*\*[^\n]*", re.IGNORECASE),
    re.compile(r"`(?:LLM_ONLY|RAG|BM25_RAG|C_BM25_EXP_ML_RAG|A_LLM_ONLY|B_BM25_RAG)`", re.IGNORECASE),
    re.compile(r"##\s+(?:Doğrulama Özeti|Verification Summary)[\s\S]*?(?=\n---|\n##\s|\Z)", re.IGNORECASE),
    re.compile(r">\s*\*\*(?:TEST_MOCK_ONLY|SCHEMA_INVALID):\*\*[^\n]*", re.IGNORECASE),
    re.compile(r"\b(?:qwen2\.5:3b-instruct|ollama_local|PATENT_DRAFT_SCHEMA_V1)\b", re.IGNORECASE),
    re.compile(r"`?(?:DRAFT_VERIFIED_MECHANICAL|DRAFT_WITH_ISSUES|DRAFT_BLOCKED_UNSUPPORTED_TECHNICAL_CONTENT|VERIFIED_MECHANICAL_REQUIRES_HUMAN_REVIEW|INVALID_CITATION)`?", re.IGNORECASE),
)


def strip_identifying_and_score_metadata(markdown_text: str) -> str:
    """Remove mode tags, model IDs, and mechanical verification scores from a draft for blind review."""
    cleaned = markdown_text or ""
    for pat in _STRIP_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def build_blind_comparative_review_packet(
    runs: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    out_dir: Path,
    *,
    seed: int = 42,
    max_scenarios: int = 7,
) -> dict[str, Any]:
    """
    Build a truly anonymized matched-block blind reviewer packet.
    - Strips Mode, Model IDs, and mechanical verification scores.
    - Displays original user invention disclosure before the matched candidate drafts.
    - NEVER hides failed/blocked runs (shown explicitly as failed/blocked slots).
    - Writes answer key into a SEPARATE `sealed_answer_key/` directory.
    """
    out_dir = Path(out_dir)
    sealed_dir = out_dir / "sealed_answer_key"
    out_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    sc_map = {s["scenario_id"]: s for s in scenarios}
    by_sid: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_sid.setdefault(r["scenario_id"], []).append(r)

    chosen_sids = [s["scenario_id"] for s in scenarios if s["scenario_id"] in by_sid][:max_scenarios]
    rng = random.Random(seed)

    packet_lines = [
        "# Truly Blind Comparative Patent Draft Review Packet (PAT-0800-D01-R02)",
        "",
        "Status: `HUMAN_EXPERT_REVIEW_PENDING`",
        "",
        "> **Methodological Limitation Notice:** System condition identities, model identifiers,",
        "> and automated verification scores have been stripped. However, because grounded drafts",
        "> may naturally contain prior-art citations while ungrounded drafts do not, complete visual",
        "> indistinguishability between retrieval-grounded and ungrounded outputs cannot be guaranteed.",
        "",
        "Score every candidate (including failed/blocked attempts) in `blind_review_rubric_template.csv`.",
        "",
    ]

    rubric_rows: list[dict[str, Any]] = []
    sealed_key: list[dict[str, Any]] = []
    labels = ["Option A", "Option B", "Option C", "Option D", "Option E"]

    for b_idx, sid in enumerate(chosen_sids, start=1):
        sc = sc_map.get(sid, {})
        block_runs = list(by_sid[sid])
        rng.shuffle(block_runs)
        packet_lines.append(f"---\n\n## Scenario Block {b_idx}: `{sid}` ({str(sc.get('language','')).upper()})\n")
        packet_lines.append("### Original User Invention Disclosure")
        packet_lines.append(f"- **Title:** {sc.get('title', '')}")
        packet_lines.append(f"- **Technical Problem:** {sc.get('technical_problem', '')}")
        packet_lines.append(f"- **Proposed Solution:** {sc.get('proposed_solution', '')}")
        packet_lines.append(f"- **Components:** {', '.join(sc.get('components') or [])}")
        packet_lines.append(f"- **Working Steps:** {sc.get('working_steps', '')}\n")

        for opt_idx, r in enumerate(block_runs):
            opt_lbl = labels[opt_idx] if opt_idx < len(labels) else f"Option {opt_idx + 1}"
            blind_id = f"B{b_idx:02d}-{opt_lbl.replace(' ', '_')}"
            sealed_key.append({
                "blind_id": blind_id,
                "scenario_id": sid,
                "option_label": opt_lbl,
                "true_condition": r.get("condition"),
                "true_draft_status": r.get("draft_status"),
            })
            rubric_rows.append({
                "blind_id": blind_id,
                "scenario_id": sid,
                "option_label": opt_lbl,
                "language": sc.get("language", ""),
                "attempt_produced_draft": "YES" if r.get("draft_markdown") else "NO_FAILED_OR_BLOCKED",
                "technical_accuracy_1_5": "",
                "user_disclosure_faithfulness_1_5": "",
                "prior_art_support_1_5": "",
                "claim_quality_and_scope_1_5": "",
                "no_irrelevant_features_1_5": "",
                "language_readability_1_5": "",
                "reviewer_type": "HUMAN_REQUIRED",
                "notes": "",
            })
            packet_lines.append(f"### {opt_lbl} (`{blind_id}`)\n")
            if r.get("draft_markdown"):
                packet_lines.append(strip_identifying_and_score_metadata(r["draft_markdown"]))
            else:
                packet_lines.append("*[ATTEMPT DID NOT PRODUCE A USABLE DRAFT — INCLUDED TRANSPARENTLY FOR EVALUATION]*")
            packet_lines.append("")

    (out_dir / "blind_drafts_packet.md").write_text("\n".join(packet_lines), encoding="utf-8")
    atomic_write_csv(out_dir / "blind_review_rubric_template.csv", rubric_rows)
    atomic_write_json(sealed_dir / "blind_key_sealed.json", sealed_key)
    return {
        "scenario_blocks": len(chosen_sids),
        "total_blind_entries": len(rubric_rows),
        "failed_or_empty_included": sum(1 for r in rubric_rows if r["attempt_produced_draft"] != "YES"),
        "packet_path": str(out_dir / "blind_drafts_packet.md"),
        "sealed_key_path": str(sealed_dir / "blind_key_sealed.json"),
    }
