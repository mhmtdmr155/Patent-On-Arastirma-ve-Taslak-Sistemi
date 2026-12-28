"""
Evidence-Grounded Patent Drafting & RAG Package (PAT-0800-D01).

Provides:
- Domain-agnostic TR/EN language preparation (`language.py`)
- Strict evidence, context-budget, draft, and verification schemas (`schemas.py`)
- Manifest-gated RAG evidence retrieval & context budgeting (`evidence_builder.py`)
- Local-first LLM provider abstraction with strict loopback safety (`llm_provider.py`)
- Mechanical citation, quote, claim, numeric & prompt-injection verifier (`verifier.py`)
- End-to-end RAG / LLM-Only drafting pipeline (`pipeline.py`)
- Pre-registered 14-scenario TR/EN comparative benchmark protocol (`benchmark.py`)
"""

from src.drafting.schemas import (
    PATENT_DRAFT_JSON_SCHEMA,
    ContextBudgetConfig,
    ContextBudgetReport,
    EvidenceBundle,
    EvidenceItem,
    PatentDraft,
    VerificationIssue,
    VerificationReport,
)

__all__ = [
    "PATENT_DRAFT_JSON_SCHEMA",
    "ContextBudgetConfig",
    "ContextBudgetReport",
    "EvidenceBundle",
    "EvidenceItem",
    "PatentDraft",
    "VerificationIssue",
    "VerificationReport",
]
