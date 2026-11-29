"""Run helper: one context manager that records everything about a run.

Usage::

    with start_run(step=4, name="baseline", config=cfg, seeds={"torch": 0}) as run:
        print("anything printed here also goes to the log file")
        run.save_json("metrics", {"steps_per_s": 123.4})
        run.summary = "baseline: 123.4 steps/s at batch 8"

For every run this writes:

* ``logs/stepN/<timestamp>_<name>.log``  - full console output (stdout + stderr),
  captured at the operating-system level, so output from C/C++ libraries
  (CUDA, TensorRT, NCCL) and child processes is included too.
* ``results/stepN/<timestamp>_<name>/`` - the run's result files, plus
  ``manifest.json`` (time, git commit, config, seeds, package versions, GPU,
  duration, status, list of output files).
* one row appended to ``RUN_LOG.md``.

Failed runs are recorded the same way (status ``failed``, error message in the
manifest and in RUN_LOG.md, traceback in the log) and the exception is re-raised.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import os
import platform
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import IO, Any, Protocol

KEY_PACKAGES = ("rollout-engine", "torch", "triton", "numpy", "matplotlib", "pyyaml")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class _Figure(Protocol):
    def savefig(self, fname: Any, **kwargs: Any) -> Any: ...


# --------------------------------------------------------------------------- paths


def find_repo_root(start: Path | None = None) -> Path:
    """Return the repository root (the folder holding pyproject.toml and RUN_LOG.md).

    The environment variable ROLLOUT_ENGINE_ROOT overrides the search.
    """
    env = os.environ.get("ROLLOUT_ENGINE_ROOT")
    if env:
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").is_file() and (folder / "RUN_LOG.md").is_file():
            return folder
    raise FileNotFoundError(
        "Could not find the rollout-engine repo root (pyproject.toml + RUN_LOG.md). "
        "Run from inside the repo or set ROLLOUT_ENGINE_ROOT."
    )


def step_folder(step: int | str) -> str:
    """Turn 4 or "4" or "step4" into "step4"; other names (e.g. "hardware") pass through."""
    text = str(step)
    if text.isdigit():
        return f"step{int(text)}"
    if not _NAME_RE.match(text):
        raise ValueError(f"Invalid step name: {step!r}")
    return text


# --------------------------------------------------------------------------- the Run object


@dataclass
class Run:
    """Handle for an active run: where things go, and helpers to save results."""

    run_id: str
    step: str
    name: str
    root: Path
    log_path: Path
    results_dir: Path
    config: dict[str, Any]
    seeds: dict[str, int]
    started_at: dt.datetime
    summary: str = ""
    outputs: list[str] = field(default_factory=list)

    @property
    def manifest_path(self) -> Path:
        return self.results_dir / "manifest.json"

    def rel(self, path: Path) -> str:
        """Path relative to the repo root, with forward slashes (for logs and markdown)."""
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def _target(self, name: str, suffix: str, directory: Path | None) -> Path:
        folder = directory if directory is not None else self.results_dir
        folder.mkdir(parents=True, exist_ok=True)
        filename = name if name.endswith(suffix) else f"{name}{suffix}"
        path = folder / filename
        self.outputs.append(self.rel(path))
        return path

    def save_json(self, name: str, data: Any, directory: Path | None = None) -> Path:
        path = self._target(name, ".json", directory)
        _write_json(path, data)
        return path

    def save_csv(
        self, name: str, rows: Sequence[Mapping[str, Any]], directory: Path | None = None
    ) -> Path:
        path = self._target(name, ".csv", directory)
        columns: list[str] = []
        for row in rows:  # union of keys, in first-seen order
            columns.extend(k for k in row if k not in columns)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def save_text(self, name: str, text: str, directory: Path | None = None) -> Path:
        path = self._target(name, ".txt", directory)
        path.write_text(text, encoding="utf-8")
        return path

    def save_figure(self, name: str, fig: _Figure, directory: Path | None = None) -> Path:
        path = self._target(name, ".png", directory)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        return path


# --------------------------------------------------------------------------- output capture


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


class _OutputCapture:
    """Copy everything written to file descriptors 1 (stdout) and 2 (stderr) into a log file.

    Each descriptor is pointed at a pipe; a background thread reads the pipe and
    writes every chunk both to the log file and to the original console.
    """

    def __init__(self, log_path: Path) -> None:
        self._log = log_path.open("ab", buffering=0)
        self._lock = threading.Lock()
        self._pumps: list[tuple[int, int, int, threading.Thread]] = []
        self._saved_streams: tuple[IO[str], IO[str]] | None = None

    def start(self) -> None:
        _flush_python_streams()
        for fd in (1, 2):
            saved_fd = os.dup(fd)
            read_fd, write_fd = os.pipe()
            os.dup2(write_fd, fd)
            os.close(write_fd)
            thread = threading.Thread(
                target=self._pump, args=(read_fd, saved_fd), name=f"log-pump-{fd}", daemon=True
            )
            thread.start()
            self._pumps.append((fd, saved_fd, read_fd, thread))
        # Point Python's own streams at the redirected descriptors, so print() is captured
        # even when something (e.g. pytest) has swapped sys.stdout for another object.
        self._saved_streams = (sys.stdout, sys.stderr)
        sys.stdout = open(1, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)  # noqa: SIM115
        sys.stderr = open(2, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)  # noqa: SIM115

    def _pump(self, read_fd: int, saved_fd: int) -> None:
        while chunk := os.read(read_fd, 65536):
            with self._lock:
                self._log.write(chunk)
            with suppress(OSError):  # console gone? the log file still gets everything
                _write_all(saved_fd, chunk)

    def stop(self) -> None:
        _flush_python_streams()
        if self._saved_streams is not None:
            sys.stdout.close()
            sys.stderr.close()
            sys.stdout, sys.stderr = self._saved_streams
        for fd, saved_fd, _, _ in self._pumps:
            os.dup2(saved_fd, fd)  # closes the pipe's last write end -> pump sees end-of-file
        for _, saved_fd, read_fd, thread in self._pumps:
            thread.join(timeout=10)
            os.close(read_fd)
            os.close(saved_fd)
        self._log.close()


def _flush_python_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        with suppress(AttributeError, ValueError, OSError):
            stream.flush()


# --------------------------------------------------------------------------- manifest pieces


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, default=str, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _git_info(root: Path) -> dict[str, Any]:
    """Commit, branch and whether code is uncommitted (logs/results/RUN_LOG.md are ignored)."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=15, check=False
        )

    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"commit": None, "error": head.stderr.strip()}
        branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        status = git(
            "status",
            "--porcelain",
            "--",
            ".",
            ":(exclude)logs",
            ":(exclude)results",
            ":(exclude)RUN_LOG.md",
        )
        changed = [line[3:] for line in status.stdout.splitlines() if line.strip()]
        return {
            "commit": head.stdout.strip(),
            "branch": branch,
            "dirty": bool(changed),
            "uncommitted_files": changed[:50],
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "error": f"{type(exc).__name__}: {exc}"}


def _package_versions() -> dict[str, Any]:
    key: dict[str, str | None] = {}
    for name in KEY_PACKAGES:
        try:
            key[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            key[name] = None
    everything = sorted(
        {f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()},
        key=str.lower,
    )
    return {"key": key, "all": everything}


def _gpu_info() -> dict[str, Any]:
    try:
        from rollout_engine.hardware import gpu_identity  # local import: keeps this module light

        return gpu_identity()
    except Exception as exc:  # never let GPU probing break the run record
        return {"error": f"{type(exc).__name__}: {exc}"}


def _command_line() -> str:
    argv = list(sys.argv)
    if argv:
        argv[0] = Path(argv[0]).name
    return shlex.join(argv)


# --------------------------------------------------------------------------- RUN_LOG.md

_RUN_LOG_HEADER = (
    "# Run log\n\n## Runs\n\n| Date | Step | What ran | Log | Result |\n|---|---|---|---|---|\n"
)


def _md_cell(text: str, limit: int = 300) -> str:
    one_line = " ".join(text.split())
    if len(one_line) > limit:
        one_line = one_line[: limit - 3] + "..."
    return one_line.replace("|", "\\|")


def append_run_log_row(root: Path, date: str, step: str, what: str, log: str, result: str) -> None:
    """Append one row to the Runs table (the last table in RUN_LOG.md)."""
    path = root / "RUN_LOG.md"
    if not path.exists():
        path.write_text(_RUN_LOG_HEADER, encoding="utf-8")
    existing = path.read_text(encoding="utf-8")
    prefix = "" if existing.endswith("\n") else "\n"
    row = "| " + " | ".join(_md_cell(c) for c in (date, step, what)) + f" | [log]({log}) | "
    row += _md_cell(result) + " |\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(prefix + row)


LARGE_FILES_HEADING = "## Large files kept out of git"


def human_size(n_bytes: int) -> str:
    if n_bytes >= 2**30:
        return f"{n_bytes / 2**30:.2f} GiB"
    return f"{n_bytes / 2**20:.1f} MiB"


def display_path(path: Path) -> str:
    """Show paths under the home folder as ~/... (shorter, and no user name)."""
    try:
        return "~/" + path.resolve().relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def record_large_file(root: Path, local_path: str, size_bytes: int, what: str, date: str) -> bool:
    """Add a row to the 'Large files kept out of git' table in RUN_LOG.md.

    Skips the row if the same path with the same size is already listed.
    Returns True if a row was added.
    """
    path = root / "RUN_LOG.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        heading = next(i for i, line in enumerate(lines) if line.strip() == LARGE_FILES_HEADING)
    except StopIteration:
        raise ValueError(f"RUN_LOG.md has no '{LARGE_FILES_HEADING}' section") from None
    first = heading + 1
    while first < len(lines) and not lines[first].startswith("|"):
        first += 1
    if first == len(lines):
        raise ValueError("RUN_LOG.md: no table under the large-files heading")
    end = first
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    location = _md_cell(f"`{local_path}`")
    size = human_size(size_bytes)
    if any(f"| {location} | {size} |" in line for line in lines[first:end]):
        return False
    lines.insert(end, f"| {_md_cell(date)} | {location} | {size} | {_md_cell(what)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


# --------------------------------------------------------------------------- the context manager


def _unique_run_id(stamp: str, name: str, log_dir: Path, results_parent: Path) -> str:
    run_id = f"{stamp}_{name}"
    n = 1
    while (log_dir / f"{run_id}.log").exists() or (results_parent / run_id).exists():
        n += 1
        run_id = f"{stamp}_{name}_{n}"
    return run_id


@contextmanager
def start_run(
    step: int | str,
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    seeds: Mapping[str, int] | None = None,
    root: Path | None = None,
) -> Iterator[Run]:
    """Record a run: log file, manifest, results folder and a RUN_LOG.md row."""
    if not _NAME_RE.match(name):
        raise ValueError(f"Invalid run name {name!r}: use letters, digits, '_', '-', '.'")
    root = (root or find_repo_root()).resolve()
    step_name = step_folder(step)
    started = dt.datetime.now().astimezone()
    stamp = started.strftime("%Y-%m-%d_%H-%M-%S")

    log_dir = root / "logs" / step_name
    results_parent = root / "results" / step_name
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = _unique_run_id(stamp, name, log_dir, results_parent)
    results_dir = results_parent / run_id
    results_dir.mkdir(parents=True)

    run = Run(
        run_id=run_id,
        step=step_name,
        name=name,
        root=root,
        log_path=log_dir / f"{run_id}.log",
        results_dir=results_dir,
        config=dict(config or {}),
        seeds=dict(seeds or {}),
        started_at=started,
    )

    capture = _OutputCapture(run.log_path)
    capture.start()
    root_logger = logging.getLogger()
    old_level = root_logger.level
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root_logger.addHandler(handler)
    if old_level == logging.NOTSET or old_level > logging.INFO:
        root_logger.setLevel(logging.INFO)

    t0 = time.perf_counter()
    status = "running"
    error: str | None = None
    manifest: dict[str, Any] = {}
    try:
        print(f"[run] {run_id}  step={step_name}  started={started.isoformat(timespec='seconds')}")
        print(f"[run] log:     {run.rel(run.log_path)}")
        print(f"[run] results: {run.rel(results_dir)}/")
        manifest = {
            "run_id": run_id,
            "step": step_name,
            "name": name,
            "status": status,
            "started_at": started.isoformat(timespec="seconds"),
            "command": _command_line(),
            "config": run.config,
            "seeds": run.seeds,
            "git": _git_info(root),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": _package_versions(),
            "gpu": _gpu_info(),
            "log": run.rel(run.log_path),
        }
        _write_json(run.manifest_path, manifest)  # written early, so even a hard crash leaves one
        git = manifest["git"]
        if git.get("commit") is None:
            print(f"[run] WARNING: git commit unknown ({git.get('error', 'no details')})")
        elif git.get("dirty"):
            print("[run] WARNING: uncommitted code changes; commit before runs you will report.")
        yield run
        status = "ok"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()  # goes into the log file
        with suppress(AttributeError):  # tells the CLI not to print the traceback twice
            exc._rollout_engine_logged = True  # type: ignore[attr-defined]
        raise
    finally:
        duration = time.perf_counter() - t0
        print(f"[run] {status} after {duration:.2f} s")
        root_logger.removeHandler(handler)
        root_logger.setLevel(old_level)
        capture.stop()

        finished = dt.datetime.now().astimezone()
        manifest.update(
            status=status,
            finished_at=finished.isoformat(timespec="seconds"),
            duration_s=round(duration, 3),
            summary=run.summary,
            error=error,
            outputs=run.outputs,
        )
        _write_json(run.manifest_path, manifest)

        result = run.summary or "ok"
        if status != "ok":
            result = f"{status}: {error}"
        append_run_log_row(
            root,
            date=started.strftime("%Y-%m-%d %H:%M:%S"),
            step=step_name,
            what=f"{name} (`{_command_line()}`)",
            log=run.rel(run.log_path),
            result=result,
        )
