"""Tests for the run helper: log capture, manifest, results files, RUN_LOG.md rows."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path

import pytest

from rollout_engine.runlog import Run, start_run, step_folder

HEADER = (
    "# Run log\n\n## Runs\n\n| Date | Step | What ran | Log | Result |\n|---|---|---|---|---|\n"
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "RUN_LOG.md").write_text(HEADER, encoding="utf-8")
    return tmp_path


def last_row(repo: Path) -> str:
    return (repo / "RUN_LOG.md").read_text(encoding="utf-8").rstrip("\n").splitlines()[-1]


def test_successful_run_records_everything(repo: Path) -> None:
    with start_run(0, "demo", config={"batch": 8}, seeds={"torch": 7}, root=repo) as run:
        print("hello from print")
        print("hello from stderr", file=sys.stderr)
        os.write(1, b"hello from file descriptor 1\n")  # like output from C code
        logging.getLogger("rollout_engine.test").info("hello from logging")
        run.save_json("numbers", {"x": 1.5})
        run.save_csv("table", [{"a": 1, "b": 2}, {"a": 3, "c": 4}])
        run.summary = "demo worked"

    # log file: timestamped name in logs/step0, contains every kind of output
    assert run.log_path.parent == repo / "logs" / "step0"
    assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_demo\.log", run.log_path.name)
    log = run.log_path.read_text(encoding="utf-8")
    for text in (
        "hello from print",
        "hello from stderr",
        "hello from file descriptor 1",
        "hello from logging",
        "[run] ok after",
    ):
        assert text in log

    # results and manifest
    assert run.results_dir == repo / "results" / "step0" / run.run_id
    assert json.loads((run.results_dir / "numbers.json").read_text()) == {"x": 1.5}
    assert (run.results_dir / "table.csv").read_text().splitlines()[0] == "a,b,c"
    manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "ok"
    assert manifest["config"] == {"batch": 8}
    assert manifest["seeds"] == {"torch": 7}
    assert manifest["summary"] == "demo worked"
    assert manifest["duration_s"] >= 0
    assert manifest["packages"]["key"]["torch"] is not None
    for key in ("git", "gpu", "python", "platform", "command", "started_at", "finished_at"):
        assert key in manifest
    assert f"results/step0/{run.run_id}/numbers.json" in manifest["outputs"]

    # RUN_LOG.md row
    row = last_row(repo)
    assert row.startswith("| ") and "| step0 |" in row
    assert f"[log](logs/step0/{run.run_id}.log)" in row
    assert row.endswith("| demo worked |")


def test_failed_run_is_kept_and_reraised(repo: Path) -> None:
    runs: list[Run] = []
    with pytest.raises(ValueError, match="boom"), start_run("step3", "broken", root=repo) as r:
        runs.append(r)
        print("before the failure")
        raise ValueError("boom")
    run = runs[0]
    log = run.log_path.read_text(encoding="utf-8")
    assert "before the failure" in log
    assert "Traceback" in log and "ValueError: boom" in log
    manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["error"] == "ValueError: boom"
    assert last_row(repo).endswith("| failed: ValueError: boom |")


def test_console_streams_are_restored(repo: Path) -> None:
    before = (sys.stdout, sys.stderr)
    with start_run(0, "restore", root=repo):
        assert sys.stdout is not before[0]
    assert (sys.stdout, sys.stderr) == before
    print("still works after the run")


def test_two_runs_in_the_same_second_do_not_collide(repo: Path) -> None:
    with start_run(0, "same", root=repo) as first:
        pass
    with start_run(0, "same", root=repo) as second:
        pass
    assert first.log_path != second.log_path
    assert first.log_path.exists() and second.log_path.exists()
    rows = (repo / "RUN_LOG.md").read_text(encoding="utf-8").splitlines()
    assert sum("| step0 |" in r for r in rows) == 2


def test_summary_is_made_safe_for_markdown(repo: Path) -> None:
    with start_run(0, "pipes", root=repo) as run:
        run.summary = "a | b\nnext line"
    assert last_row(repo).endswith("| a \\| b next line |")


def test_step_folder_names() -> None:
    assert step_folder(4) == "step4"
    assert step_folder("4") == "step4"
    assert step_folder("step8") == "step8"
    with pytest.raises(ValueError):
        step_folder("../escape")


def test_bad_run_name_is_rejected(repo: Path) -> None:
    with pytest.raises(ValueError), start_run(0, "../../etc", root=repo):
        pass
