"""Fail-Closed Secret & Credential Scanner for Public Repo Safety Gates (PAT-0800-D01-R09).

Guarantees:
- Exits with non-zero code (1) whenever ANY finding is detected or candidate discovery fails.
- Exits with code 0 ONLY when >= 1 files are scanned with 0 findings.
- NEVER prints secret values or prefixes — prints only relative file path, line number, and rule name.
- Scans all tracked + untracked non-ignored files by default, or explicit `--paths ...` for isolated tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent

SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_ghp_token", re.compile(r"ghp_[a-zA-Z0-9]{20,}")),
    ("github_gho_token", re.compile(r"gho_[a-zA-Z0-9]{20,}")),
    ("github_pat_token", re.compile(r"github_pat_[a-zA-Z0-9]{20,}")),
    ("private_key_block", re.compile(r"BEGIN (?:RSA|OPENSSH|DSA|EC|PGP) PRIVATE KEY")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z-_]{35}")),
    ("openai_sk_key", re.compile(r"sk-[a-zA-Z0-9]{20,}")),
)


def _discover_repo_files(root_dir: Path) -> list[Path]:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(root_dir), text=True, encoding="utf-8")
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=str(root_dir), text=True, encoding="utf-8"
    )
    rels = sorted({ln.strip() for ln in (tracked + "\n" + untracked).splitlines() if ln.strip()})
    return [root_dir / rel for rel in rels]


def scan_files(file_paths: list[Path], root_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for full_p in file_paths:
        if not full_p.is_file():
            continue
        try:
            rel_p = full_p.resolve().relative_to(root_dir.resolve()).as_posix()
        except ValueError:
            rel_p = str(full_p.name)
        try:
            text = full_p.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:
            findings.append({"file": rel_p, "line": 0, "rule": f"READ_ERROR:{type(exc).__name__}"})
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pat in SECRET_RULES:
                if pat.search(line):
                    # NEVER log matched value or prefix!
                    findings.append({"file": rel_p, "line": line_no, "rule": rule_name})
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="*", help="Optional explicit file paths to scan instead of git repo listing.")
    args = ap.parse_args(argv)

    if args.paths:
        targets = [Path(p) for p in args.paths]
        base_dir = Path.cwd()
    else:
        try:
            targets = _discover_repo_files(ROOT_DIR)
        except Exception as exc:
            print(f"FAILED: Candidate file discovery error: {type(exc).__name__}")
            return 1
        base_dir = ROOT_DIR

    existing_files = [p for p in targets if p.is_file()]
    if not existing_files:
        print("FAILED: Zero candidate files discovered for secret scan.")
        return 1

    print(f"Scanning {len(existing_files)} files for sensitive tokens, credentials, and secrets...")
    findings = scan_files(existing_files, base_dir)
    if findings:
        print(f"FAILED: {len(findings)} potential secret finding(s) detected (values redacted):")
        for f in findings:
            print(f"  - {f['file']}:{f['line']} [{f['rule']}]")
        return 1

    print("PASS: 0 sensitive credentials or tokens found in candidate files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
