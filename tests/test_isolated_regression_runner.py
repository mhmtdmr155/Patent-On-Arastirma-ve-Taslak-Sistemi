"""Isolated unit tests for scripts/run_isolated_regression.py (PAT-0700-D05-R01)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_isolated_regression import (
    aggregate_group_results,
    parse_pytest_summary,
    run_isolated_groups,
    sanitize_output,
)


def test_parse_pytest_summary_variants() -> None:
    s1 = parse_pytest_summary("===== 12 passed in 8.42s =====")
    assert s1["passed"] == 12
    assert s1["failed"] == 0
    assert s1["errors"] == 0
    assert s1["reported_duration_sec"] == 8.42

    s2 = parse_pytest_summary("===== 46 passed, 1 failed, 2 warnings in 29.39s =====")
    assert s2["passed"] == 46
    assert s2["failed"] == 1
    assert s2["warnings"] == 2
    assert s2["reported_duration_sec"] == 29.39

    s3 = parse_pytest_summary("===== 1 passed, 2 skipped, 1 error in 1.25s =====")
    assert s3["passed"] == 1
    assert s3["skipped"] == 2
    assert s3["errors"] == 1
    assert s3["reported_duration_sec"] == 1.25

    s4 = parse_pytest_summary("===== 1 failed, 1 xfailed, 1 xpassed in 0.50s =====")
    assert s4["failed"] == 1
    assert s4["xfailed"] == 1
    assert s4["xpassed"] == 1
    assert s4["reported_duration_sec"] == 0.50


def test_aggregate_group_results_fail_closed() -> None:
    # Empty execution must FAIL
    empty = aggregate_group_results([])
    assert empty["overall_status"] == "FAIL"

    # All PASS -> PASS
    ok = aggregate_group_results(
        [
            {"group": "g1", "group_status": "PASS", "exit_code": 0, "passed": 5, "failed": 0, "errors": 0, "duration_sec": 1.1},
            {"group": "g2", "group_status": "PASS", "exit_code": 0, "passed": 3, "failed": 0, "errors": 0, "duration_sec": 0.9},
        ]
    )
    assert ok["overall_status"] == "PASS"
    assert ok["groups_passed"] == 2
    assert ok["total_passed"] == 8
    assert ok["failed_groups"] == []

    # Single nonzero exit_code -> FAIL
    fail_exit = aggregate_group_results(
        [
            {"group": "g1", "group_status": "PASS", "exit_code": 0, "passed": 5, "failed": 0, "errors": 0, "duration_sec": 1.0},
            {"group": "g2", "group_status": "PASS", "exit_code": 1, "passed": 3, "failed": 0, "errors": 0, "duration_sec": 0.5},
        ]
    )
    assert fail_exit["overall_status"] == "FAIL"
    assert fail_exit["failed_groups"] == ["g2"]

    # Single failed test or error -> FAIL
    fail_count = aggregate_group_results(
        [
            {"group": "g1", "group_status": "FAIL", "exit_code": 1, "passed": 4, "failed": 1, "errors": 0, "duration_sec": 1.0},
            {"group": "g2", "group_status": "PASS", "exit_code": 0, "passed": 3, "failed": 0, "errors": 0, "duration_sec": 0.5},
        ]
    )
    assert fail_count["overall_status"] == "FAIL"
    assert fail_count["total_failed"] == 1
    assert fail_count["failed_groups"] == ["g1"]


def test_sanitize_output_removes_local_paths(tmp_path: Path) -> None:
    sample = f"rootdir: {tmp_path}\nC:\\Users\\alice\\project\\foo.py\n/home/bob/work/bar.py\n"
    cleaned = sanitize_output(sample, project_root=tmp_path)
    assert str(tmp_path) not in cleaned
    assert "alice" not in cleaned
    assert "bob" not in cleaned
    assert "<PROJECT_ROOT>" in cleaned
    assert "<USER_HOME>" in cleaned


def test_subprocess_isolation_prevents_sys_modules_collision(tmp_path: Path) -> None:
    """Two dirs define conflicting `shared_mod.py`; isolated subprocesses both pass."""
    pkg_a = tmp_path / "pkg_a"
    pkg_b = tmp_path / "pkg_b"
    pkg_a.mkdir()
    pkg_b.mkdir()

    (pkg_a / "shared_mod.py").write_text('VERSION = "A"\n', encoding="utf-8")
    (pkg_b / "shared_mod.py").write_text('VERSION = "B"\n', encoding="utf-8")

    (pkg_a / "test_a.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "import shared_mod\n"
        "def test_version_a():\n"
        "    assert shared_mod.VERSION == 'A'\n",
        encoding="utf-8",
    )
    (pkg_b / "test_b.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "import shared_mod\n"
        "def test_version_b():\n"
        "    assert shared_mod.VERSION == 'B'\n",
        encoding="utf-8",
    )

    report = run_isolated_groups(
        {
            "group_a": ["pkg_a/test_a.py"],
            "group_b": ["pkg_b/test_b.py"],
        },
        cwd=tmp_path,
        timeout_sec=60,
    )
    assert report["overall_status"] == "PASS"
    assert report["groups_executed"] == 2
    assert report["groups_passed"] == 2
    assert report["total_passed"] == 2
    assert report["total_failed"] == 0
    assert report["total_errors"] == 0
