"""Careful timing of GPU (and CPU) work: warmup, CUDA events, many trials, median + range."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Timing:
    """Seconds per call: median over trials, plus the fastest and slowest trial."""

    median_s: float
    min_s: float
    max_s: float
    trials: int
    iters_per_trial: int


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_iters(fn: Callable[[], object], device: torch.device, iters: int) -> float:
    """Total seconds for `iters` back-to-back calls of fn."""
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end)) / 1000.0  # elapsed_time is in milliseconds
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return time.perf_counter() - t0


def time_fn(
    fn: Callable[[], object],
    device: torch.device,
    *,
    warmup: int = 10,
    trials: int = 20,
    min_trial_s: float = 0.05,
    max_iters: int = 10_000,
) -> Timing:
    """Time fn() per call.

    1. Run `warmup` calls (lets clocks ramp up and libraries pick kernels).
    2. Choose iterations per trial so one trial lasts about `min_trial_s`
       (short trials are dominated by timer noise).
    3. Run `trials` trials and report the median and range of the per-call time.
    """
    if trials < 1:
        raise ValueError("trials must be >= 1")
    for _ in range(warmup):
        fn()
    synchronize(device)
    one = _time_iters(fn, device, 1)
    iters = min(max_iters, max(1, math.ceil(min_trial_s / max(one, 1e-9))))
    per_call = [_time_iters(fn, device, iters) / iters for _ in range(trials)]
    return Timing(
        median_s=statistics.median(per_call),
        min_s=min(per_call),
        max_s=max(per_call),
        trials=trials,
        iters_per_trial=iters,
    )
