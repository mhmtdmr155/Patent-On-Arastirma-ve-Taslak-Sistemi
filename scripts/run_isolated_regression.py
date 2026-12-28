"""
Isolated Subprocess Regression Runner (PAT-0700-D05-R01).

Runs core and staging pytest groups in separate clean Python subprocesses to prevent
`sys.modules` collisions between identically named staging helper modules
(e.g., PAT-0700-D03-R01 vs PAT-0700-D04) without modifying any archived staging files.

Fail-closed contract:
- Each group receives PASS only when exit_code == 0, failed == 0, errors == 0, and passed > 0.
- Overall status is PASS only when at least one group ran and every executed group is PASS.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TEST_GROUPS: dict[str, list[str]] = {
    "core_tests": ["tests/"],
    "staging_d03_integrity": [
        "data/staging/ai_annotation/PAT-0700-D03/test_pat0700_d03_integrity.py"
    ],
    "staging_d03_r01_remediation": [
        "data/staging/ai_annotation/PAT-0700-D03-R01/test_pat0700_d03_r01_remediation.py"
    ],
    "staging_d04_gate0": [
        "data/staging/ai_annotation/PAT-0700-D04/test_pat0700_d04_gate0.py"
    ],
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_COUNT_RE = re.compile(r"\b(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)\b")
_DURATION_RE = re.compile(r"\bin\s+([0-9]+(?:\.[0-9]+)?)s\b")
_ABS_WIN_USER_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.IGNORECASE)
_ABS_POSIX_USER_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+")


def sanitize_output(text: str, project_root: Path | None = None, python_exec: str | None = None) -> str:
    """Replace absolute local project/user paths with portable placeholders."""
    cleaned = _ANSI_RE.sub("", text or "")
    if project_root is not None:
        root_str = str(project_root.resolve())
        cleaned = cleaned.replace(root_str, "<PROJECT_ROOT>")
        cleaned = cleaned.replace(root_str.replace("\\", "/"), "<PROJECT_ROOT>")
    if python_exec:
        cleaned = cleaned.replace(python_exec, "<PYTHON>")
        cleaned = cleaned.replace(python_exec.replace("\\", "/"), "<PYTHON>")
    cleaned = _ABS_WIN_USER_RE.sub("<USER_HOME>", cleaned)
    cleaned = _ABS_POSIX_USER_RE.sub("<USER_HOME>", cleaned)
    return cleaned


def parse_pytest_summary(output: str) -> dict[str, Any]:
    """Parse counts and summary line from pytest stdout/stderr."""
    cleaned = _ANSI_RE.sub("", output or "")
    counts = {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
        "deselected": 0,
        "warnings": 0,
    }
    summary_line = ""
    reported_duration_sec: float | None = None

    for raw_line in reversed(cleaned.splitlines()):
        line = raw_line.strip().strip("=").strip()
        if not line:
            continue
        if (" in " in line and _COUNT_RE.search(line)) or line.startswith("no tests ran"):
            summary_line = line
            for num_str, label in _COUNT_RE.findall(line):
                key = "errors" if label.startswith("error") else ("warnings" if label.startswith("warning") else label)
                counts[key] = int(num_str)
            dur_match = _DURATION_RE.search(line)
            if dur_match:
                reported_duration_sec = float(dur_match.group(1))
            break

    return {
        **counts,
        "summary_line": summary_line,
        "reported_duration_sec": reported_duration_sec,
    }


def _evaluate_group_status(exit_code: int, summary: Mapping[str, Any]) -> str:
    if (
        exit_code == 0
        and summary.get("failed", 0) == 0
        and summary.get("errors", 0) == 0
        and summary.get("passed", 0) > 0
    ):
        return "PASS"
    return "FAIL"


def run_test_group(
    group_name: str,
    targets: Sequence[str],
    *,
    cwd: Path | None = None,
    python_executable: str | None = None,
    timeout_sec: int = 900,
) -> dict[str, Any]:
    """Execute a single test group in its own clean Python subprocess."""
    run_cwd = (cwd or PROJECT_ROOT).resolve()
    py_exec = python_executable or sys.executable
    target_list = list(targets)
    missing_targets = [t for t in target_list if not (run_cwd / t).exists()]
    if missing_targets:
        return {
            "group": group_name,
            "targets": target_list,
            "command": f"<PYTHON> -m pytest -v {' '.join(target_list)}",
            "exit_code": 2,
            "duration_sec": 0.0,
            "passed": 0,
            "failed": 0,
            "errors": len(missing_targets),
            "skipped": 0,
            "xfailed": 0,
            "xpassed": 0,
            "deselected": 0,
            "warnings": 0,
            "summary_line": f"Missing test targets: {', '.join(missing_targets)}",
            "reported_duration_sec": 0.0,
            "group_status": "FAIL",
            "stdout_tail": [],
            "stderr_tail": [],
        }

    cmd = [py_exec, "-m", "pytest", "-v", *target_list]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(run_cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        duration = round(time.perf_counter() - t0, 3)
        exit_code = int(proc.returncode)
        stdout_clean = sanitize_output(proc.stdout, project_root=run_cwd, python_exec=py_exec)
        stderr_clean = sanitize_output(proc.stderr, project_root=run_cwd, python_exec=py_exec)
    except subprocess.TimeoutExpired as exc:
        duration = round(time.perf_counter() - t0, 3)
        exit_code = 124
        stdout_raw = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr_raw = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stdout_clean = sanitize_output(stdout_raw, project_root=run_cwd, python_exec=py_exec)
        stderr_clean = sanitize_output(
            f"{stderr_raw}\nTIMEOUT after {timeout_sec}s", project_root=run_cwd, python_exec=py_exec
        )

    summary = parse_pytest_summary(stdout_clean + "\n" + stderr_clean)
    status = _evaluate_group_status(exit_code, summary)
    if exit_code == 124:
        status = "FAIL"
        summary["errors"] = max(summary["errors"], 1)
        summary["summary_line"] = summary["summary_line"] or f"TIMEOUT after {timeout_sec}s"

    stdout_lines = [line for line in stdout_clean.splitlines() if line.strip()]
    stderr_lines = [line for line in stderr_clean.splitlines() if line.strip()]

    return {
        "group": group_name,
        "targets": target_list,
        "command": f"<PYTHON> -m pytest -v {' '.join(target_list)}",
        "exit_code": exit_code,
        "duration_sec": duration,
        **summary,
        "group_status": status,
        "stdout_tail": stdout_lines[-20:],
        "stderr_tail": stderr_lines[-10:],
    }


def aggregate_group_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fail-closed aggregation across executed isolated test groups."""
    total_passed = sum(int(r.get("passed", 0)) for r in results)
    total_failed = sum(int(r.get("failed", 0)) for r in results)
    total_errors = sum(int(r.get("errors", 0)) for r in results)
    total_skipped = sum(int(r.get("skipped", 0)) for r in results)
    total_xfailed = sum(int(r.get("xfailed", 0)) for r in results)
    total_xpassed = sum(int(r.get("xpassed", 0)) for r in results)
    total_duration = round(sum(float(r.get("duration_sec", 0.0)) for r in results), 3)

    failed_groups = [
        str(r.get("group", "unknown"))
        for r in results
        if r.get("group_status") != "PASS"
        or int(r.get("exit_code", 1)) != 0
        or int(r.get("failed", 0)) != 0
        or int(r.get("errors", 0)) != 0
    ]
    overall_status = "PASS" if (len(results) > 0 and not failed_groups) else "FAIL"

    return {
        "overall_status": overall_status,
        "groups_executed": len(results),
        "groups_passed": len(results) - len(failed_groups),
        "failed_groups": failed_groups,
        "total_passed": total_passed,
        "total_failed": total_failed,
        "total_errors": total_errors,
        "total_skipped": total_skipped,
        "total_xfailed": total_xfailed,
        "total_xpassed": total_xpassed,
        "total_duration_sec": total_duration,
    }


def run_isolated_groups(
    groups: Mapping[str, Sequence[str]],
    *,
    cwd: Path | None = None,
    python_executable: str | None = None,
    timeout_sec: int = 900,
) -> dict[str, Any]:
    """Run all provided test groups sequentially in isolated subprocesses and aggregate."""
    results: list[dict[str, Any]] = []
    for name, targets in groups.items():
        results.append(
            run_test_group(
                name,
                targets,
                cwd=cwd,
                python_executable=python_executable,
                timeout_sec=timeout_sec,
            )
        )
    summary = aggregate_group_results(results)
    return {
        "runner": "scripts/run_isolated_regression.py",
        "isolation_mode": "SUBPROCESS_PER_GROUP",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **summary,
        "groups": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run core and staging pytest groups in isolated Python subprocesses."
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=list(DEFAULT_TEST_GROUPS.keys()),
        default=list(DEFAULT_TEST_GROUPS.keys()),
        help="Subset of test groups to execute.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON report.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=900,
        help="Per-group subprocess timeout in seconds.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List selected test groups without running pytest.",
    )
    args = parser.parse_args(argv)

    selected = {name: DEFAULT_TEST_GROUPS[name] for name in args.groups}
    if args.dry_run:
        payload = {
            "runner": "scripts/run_isolated_regression.py",
            "isolation_mode": "SUBPROCESS_PER_GROUP",
            "dry_run": True,
            "groups": selected,
        }
        print(json.dumps(payload, indent=2))
        return 0

    report = run_isolated_groups(selected, cwd=PROJECT_ROOT, timeout_sec=args.timeout_sec)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for g in report["groups"]:
        print(
            f"[{g['group_status']}] {g['group']}: "
            f"exit={g['exit_code']} passed={g['passed']} failed={g['failed']} "
            f"errors={g['errors']} skipped={g['skipped']} duration={g['duration_sec']}s"
        )
    print(
        f"OVERALL={report['overall_status']} "
        f"groups={report['groups_passed']}/{report['groups_executed']} "
        f"total_passed={report['total_passed']} total_failed={report['total_failed']} "
        f"total_errors={report['total_errors']} total_duration={report['total_duration_sec']}s"
    )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
