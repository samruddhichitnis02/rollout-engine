"""Measure what this GPU can actually do: matmul TFLOPS and memory bandwidth.

These "achievable peaks" calibrate the roofline (Step 6) and the performance
model (Step 7). Spec-sheet numbers are not used here; everything is measured.

Definitions (also written into the results JSON):
* matmul: C = A @ B with square N x N matrices; FLOPs = 2 * N^3.
* peak for a precision = the best *median* TFLOPS across the tested sizes.
* device copy bandwidth counts read + write: bytes = 2 * buffer size.
* host<->device bandwidth (pinned memory) counts the bytes transferred once.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from rollout_engine.bench.timing import Timing, time_fn

# mode -> (tensor dtype, fp32 matmul precision setting or None if not applicable)
MATMUL_MODES: dict[str, tuple[torch.dtype, str | None]] = {
    "fp32": (torch.float32, "ieee"),  # true FP32 math (TF32 off)
    "tf32": (torch.float32, "tf32"),  # FP32 tensors, TF32 tensor-core math
    "fp16": (torch.float16, None),
    "bf16": (torch.bfloat16, None),
}
COPY_KINDS = ("d2d", "h2d", "d2h")
PEAK_KEYS = {"d2d": "d2d_copy_gbps", "h2d": "h2d_pinned_gbps", "d2h": "d2h_pinned_gbps"}
DEFINITIONS = {
    "matmul_flops": "2 * N^3 for an N x N by N x N matmul",
    "matmul_peak": "best median TFLOPS over the tested sizes",
    "d2d_copy_bytes": "2 * buffer size (one read + one write)",
    "pinned_transfer_bytes": "buffer size (transferred once over PCIe)",
    "median_best_worst": "median, fastest and slowest of the timed trials",
}


@dataclass(frozen=True)
class CalibrationConfig:
    matmul_sizes: tuple[int, ...] = (1024, 2048, 4096, 8192)
    matmul_modes: tuple[str, ...] = ("fp32", "tf32", "fp16", "bf16")
    copy_sizes_mib: tuple[int, ...] = (64, 256, 1024)
    transfer_size_mib: int = 256
    error_check_size: int = 1024
    warmup: int = 10
    trials: int = 20
    min_trial_s: float = 0.05
    seed: int = 0

    @classmethod
    def quick(cls) -> CalibrationConfig:
        """Tiny sizes for smoke tests. Numbers from this are NOT valid peaks."""
        return cls(
            matmul_sizes=(256, 512),
            copy_sizes_mib=(16,),
            transfer_size_mib=16,
            error_check_size=256,
            warmup=2,
            trials=3,
            min_trial_s=0.01,
        )


@contextmanager
def fp32_matmul_precision(precision: str | None) -> Iterator[None]:
    """Temporarily set how CUDA runs FP32 matmuls ('ieee' = true FP32, 'tf32' = tensor cores)."""
    if precision is None:
        yield
        return
    settings = torch.backends.cuda.matmul
    old = settings.fp32_precision
    settings.fp32_precision = precision
    try:
        yield
    finally:
        settings.fp32_precision = old


def matmul_flops(n: int) -> int:
    return 2 * n**3


def _bytes_free(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return int(free)


def _release(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _row(
    kind: str, mode: str, size: float, size_unit: str, unit: str, work: float, t: Timing
) -> dict[str, Any]:
    """One result row; `work` is FLOPs (for TFLOPS) or bytes (for GB/s)."""
    return {
        "kind": kind,
        "mode": mode,
        "size": size,
        "size_unit": size_unit,
        "unit": unit,
        "value_median": work / t.median_s / 1e12 if unit == "TFLOPS" else work / t.median_s / 1e9,
        "value_best": work / t.min_s / 1e12 if unit == "TFLOPS" else work / t.min_s / 1e9,
        "value_worst": work / t.max_s / 1e12 if unit == "TFLOPS" else work / t.max_s / 1e9,
        "median_s": t.median_s,
        "min_s": t.min_s,
        "max_s": t.max_s,
        "trials": t.trials,
        "iters_per_trial": t.iters_per_trial,
        "status": "ok",
    }


def _skipped(
    kind: str, mode: str, size: float, size_unit: str, unit: str, why: str
) -> dict[str, Any]:
    return {
        "kind": kind,
        "mode": mode,
        "size": size,
        "size_unit": size_unit,
        "unit": unit,
        "status": f"skipped: {why}",
    }


def benchmark_matmul(
    mode: str, n: int, device: torch.device, config: CalibrationConfig
) -> dict[str, Any]:
    dtype, precision = MATMUL_MODES[mode]
    element = torch.tensor([], dtype=dtype).element_size()
    need = 3 * n * n * element
    free = _bytes_free(device)
    if free is not None and need > 0.9 * free:
        return _skipped("matmul", mode, n, "N", "TFLOPS", f"needs {need / 2**30:.2f} GiB")

    def measure() -> Timing:  # tensors are freed when this returns
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        out = torch.empty(n, n, device=device, dtype=dtype)
        with fp32_matmul_precision(precision):
            return time_fn(
                lambda: torch.matmul(a, b, out=out),
                device,
                warmup=config.warmup,
                trials=config.trials,
                min_trial_s=config.min_trial_s,
            )

    timing = measure()
    _release(device)
    return _row("matmul", mode, n, "N", "TFLOPS", matmul_flops(n), timing)


def benchmark_copy(
    kind: str, size_mib: int, device: torch.device, config: CalibrationConfig
) -> dict[str, Any]:
    """d2d: copy inside device memory. h2d / d2h: pinned host memory <-> GPU."""
    if kind not in COPY_KINDS:
        raise ValueError(f"unknown copy kind {kind!r}")
    nbytes = size_mib * 2**20
    if kind != "d2d" and device.type != "cuda":
        return _skipped(f"copy_{kind}", kind, size_mib, "MiB", "GB/s", "needs a CUDA device")
    free = _bytes_free(device)
    if free is not None and 2 * nbytes > 0.9 * free:
        return _skipped(f"copy_{kind}", kind, size_mib, "MiB", "GB/s", "not enough GPU memory")

    def buffer(on_device: bool) -> torch.Tensor:
        if on_device:
            return torch.ones(nbytes, dtype=torch.uint8, device=device)
        return torch.ones(nbytes, dtype=torch.uint8).pin_memory()

    def measure() -> Timing:  # buffers are freed when this returns
        src = buffer(on_device=kind != "h2d")
        dst = buffer(on_device=kind != "d2h")
        return time_fn(
            lambda: dst.copy_(src, non_blocking=True),
            device,
            warmup=config.warmup,
            trials=config.trials,
            min_trial_s=config.min_trial_s,
        )

    timing = measure()
    _release(device)
    moved = 2 * nbytes if kind == "d2d" else nbytes
    return _row(f"copy_{kind}", kind, size_mib, "MiB", "GB/s", moved, timing)


def matmul_relative_error(mode: str, device: torch.device, n: int = 1024, seed: int = 0) -> float:
    """||C_mode - C_fp64|| / ||C_fp64||. Proves each mode really used the precision it claims."""
    dtype, precision = MATMUL_MODES[mode]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a64 = torch.randn(n, n, generator=gen, dtype=torch.float64).to(device)
    b64 = torch.randn(n, n, generator=gen, dtype=torch.float64).to(device)
    reference = a64 @ b64
    with fp32_matmul_precision(precision):
        c = a64.to(dtype) @ b64.to(dtype)
    error = (c.to(torch.float64) - reference).norm() / reference.norm()
    return float(error)


def summarize_peaks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the best median value per matmul mode and per copy kind."""
    peaks: dict[str, Any] = {"matmul_tflops": {}}
    for row in rows:
        if row["status"] != "ok":
            continue
        if row["kind"] == "matmul":
            bucket = peaks["matmul_tflops"]
            key = row["mode"]
        else:
            bucket = peaks
            key = PEAK_KEYS[row["mode"]]
        current = bucket.get(key)
        if current is None or row["value_median"] > current["value"]:
            bucket[key] = {
                "value": round(row["value_median"], 3),
                "range": [round(row["value_worst"], 3), round(row["value_best"], 3)],
                "at_size": f"{row['size']:g} {row['size_unit']}",
            }
    return peaks


def format_row(row: dict[str, Any]) -> str:
    label = f"{row['kind']:<9} {row['mode']:<5} {row['size']:>6g} {row['size_unit']:<3}"
    if row["status"] != "ok":
        return f"{label}  {row['status']}"
    return (
        f"{label}  {row['value_median']:9.2f} {row['unit']:<6} "
        f"(range {row['value_worst']:.2f}-{row['value_best']:.2f}, "
        f"{row['trials']} trials x {row['iters_per_trial']} iters)"
    )


def run_calibration(config: CalibrationConfig, device: torch.device) -> dict[str, Any]:
    """Run every benchmark; print each row as it finishes; return rows, peaks and checks."""
    rows: list[dict[str, Any]] = []

    def record(row: dict[str, Any]) -> None:
        rows.append(row)
        print(format_row(row), flush=True)

    print("\n-- matmul throughput --")
    for mode in config.matmul_modes:
        for n in config.matmul_sizes:
            record(benchmark_matmul(mode, n, device, config))

    print("\n-- memory bandwidth --")
    for size_mib in config.copy_sizes_mib:
        record(benchmark_copy("d2d", size_mib, device, config))
    if device.type == "cuda":
        for kind in ("h2d", "d2h"):
            record(benchmark_copy(kind, config.transfer_size_mib, device, config))

    print(f"\n-- precision check (relative error vs float64, N = {config.error_check_size}) --")
    errors: dict[str, float] = {}
    for mode in config.matmul_modes:
        errors[mode] = matmul_relative_error(mode, device, config.error_check_size, config.seed)
        print(f"{mode:<5} {errors[mode]:.2e}")

    matmul_settings = torch.backends.cuda.matmul
    return {
        "rows": rows,
        "peaks": summarize_peaks(rows),
        "relative_error_vs_fp64": errors,
        "settings": {
            "fp16_reduced_precision_reduction": (
                matmul_settings.allow_fp16_reduced_precision_reduction
            ),
            "bf16_reduced_precision_reduction": (
                matmul_settings.allow_bf16_reduced_precision_reduction
            ),
        },
        "definitions": DEFINITIONS,
    }
