"""Hardware report: what GPU, driver, CUDA and software stack a run used."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

# Static facts about each GPU (do not change while a job runs).
STATIC_FIELDS = (
    "index",
    "name",
    "uuid",
    "memory.total",
    "driver_version",
    "power.limit",
    "clocks.max.sm",
    "clocks.max.mem",
    "pcie.link.gen.max",
    "pcie.link.width.max",
)
# Live state (changes with load and temperature; laptops throttle).
STATE_FIELDS = (
    "index",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "enforced.power.limit",
    "power.max_limit",
    "pstate",
    "utilization.gpu",
    "memory.used",
)
_MISSING = {"", "[N/A]", "N/A", "[Not Supported]", "Not Supported"}


def slugify(text: str) -> str:
    """'NVIDIA GeForce RTX 3060 Laptop GPU' -> 'nvidia-geforce-rtx-3060-laptop-gpu'."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _run_nvidia_smi(fields: Sequence[str]) -> list[dict[str, str | None]] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    rows: list[dict[str, str | None]] = []
    for line in proc.stdout.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        rows.append(
            {f: (None if v in _MISSING else v) for f, v in zip(fields, values, strict=False)}
        )
    return rows


def query_nvidia_smi(fields: Sequence[str]) -> list[dict[str, str | None]]:
    """Query nvidia-smi; if one field is unsupported, fall back to asking field by field."""
    rows = _run_nvidia_smi(fields)
    if rows is not None:
        return rows
    if _run_nvidia_smi(["index"]) is None:
        return []  # no nvidia-smi or no GPU
    merged: dict[int, dict[str, str | None]] = {}
    for f in fields:
        result = _run_nvidia_smi(["index", f]) or []
        for i, row in enumerate(result):
            merged.setdefault(i, {})[f] = row.get(f)
    return [merged[i] for i in sorted(merged)]


def gpu_identity() -> dict[str, Any]:
    """Short GPU description used in every run manifest."""
    info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return info
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    uuid = getattr(props, "uuid", None)
    info.update(
        torch_device_index=index,
        name=props.name,
        uuid=f"GPU-{uuid}" if uuid is not None else None,
        total_memory_gib=round(props.total_memory / 2**30, 3),
        compute_capability=f"{props.major}.{props.minor}",
        multiprocessors=props.multi_processor_count,
        cuda_runtime=torch.version.cuda,
    )
    for row in query_nvidia_smi(("uuid", "driver_version")):
        if info["uuid"] is None or row.get("uuid") == info["uuid"]:
            info["driver_version"] = row.get("driver_version")
            info["uuid"] = info["uuid"] or row.get("uuid")
            break
    return info


def gpu_state() -> list[dict[str, str | None]]:
    """Live clocks, temperature and power for every GPU (call before and after benchmarks)."""
    return query_nvidia_smi(STATE_FIELDS)


def _cpu_model() -> str | None:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _ram_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 2)  # value is in KiB
    return None


def collect_hardware_report() -> dict[str, Any]:
    """Full hardware + software report for results/hardware and the Step 0 record."""
    import importlib.metadata as md

    def version(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return {
        "gpu": gpu_identity(),
        "nvidia_smi": query_nvidia_smi(STATIC_FIELDS),
        "gpu_state": gpu_state(),
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda_build": torch.version.cuda,
            "cudnn": cudnn,
            "triton": version("triton"),
            "numpy": version("numpy"),
        },
        "host": {
            "platform": platform.platform(),
            "is_wsl": "microsoft" in platform.release().lower(),
            "cpu_model": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "ram_gib": _ram_gib(),
        },
    }


def format_report(report: dict[str, Any]) -> str:
    """Human-readable summary of collect_hardware_report()."""
    gpu = report["gpu"]
    sw = report["software"]
    host = report["host"]
    lines = ["Hardware report", "==============="]
    if gpu.get("cuda_available"):
        lines += [
            f"GPU:                {gpu['name']}",
            f"UUID:               {gpu['uuid']}",
            f"VRAM:               {gpu['total_memory_gib']:.2f} GiB",
            f"Compute capability: {gpu['compute_capability']}  ({gpu['multiprocessors']} SMs)",
            f"Driver:             {gpu.get('driver_version')}",
        ]
        for row in report["nvidia_smi"]:
            lines.append(
                f"Power limit:        {row.get('power.limit')} W   "
                f"max SM clock: {row.get('clocks.max.sm')} MHz   "
                f"max mem clock: {row.get('clocks.max.mem')} MHz"
            )
    else:
        lines.append("GPU:                none visible to PyTorch (CUDA not available)")
    lines += [
        f"CUDA (torch build): {sw['torch_cuda_build']}   cuDNN: {sw['cudnn']}",
        f"PyTorch:            {sw['torch']}   Triton: {sw['triton']}   NumPy: {sw['numpy']}",
        f"Python:             {sw['python']}",
        f"Host:               {host['platform']}  (WSL: {host['is_wsl']})",
        f"CPU:                {host['cpu_model']}  ({host['logical_cpus']} logical cores)",
        f"RAM visible:        {host['ram_gib']} GiB",
    ]
    return "\n".join(lines)


def power_cap_warning(state: list[dict[str, str | None]] | None = None) -> str | None:
    """A warning if a GPU runs below its maximum power limit (e.g. a laptop on battery).

    Results measured under a lowered cap are not comparable with results at the full cap,
    so benchmarks print this and store the state in their result files.
    """
    for row in state if state is not None else gpu_state():
        try:
            enforced = float(row.get("enforced.power.limit") or "")
            maximum = float(row.get("power.max_limit") or "")
        except ValueError:
            continue
        if enforced < 0.95 * maximum:
            return (
                f"WARNING: GPU {row.get('index')} power limit is {enforced:.0f} W of "
                f"{maximum:.0f} W max (laptop power management, e.g. Dynamic Boost off). "
                "Speed numbers will be lower than at full power."
            )
    return None
