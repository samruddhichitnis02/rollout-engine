"""Sample GPU utilization in a background thread while a benchmark runs (NVML).

What "utilization" means (NVIDIA's definition): the percent of time, over the
driver's sample window, during which at least one kernel was running on the GPU.
It is NOT how much of the GPU's compute was used: a tiny kernel running all the
time still shows 100 %. Steps 5-6 measure real efficiency (FLOPs, bandwidth).
"""

from __future__ import annotations

import statistics
import threading
import time
from types import TracebackType
from typing import Any

import torch

try:
    import pynvml
except ImportError:  # pragma: no cover - nvidia-ml-py is a pinned dependency
    pynvml = None


class UtilizationSampler:
    """`with UtilizationSampler(period_s=0.1) as s: ...` then read `s.summary()`."""

    def __init__(self, period_s: float = 0.1) -> None:
        self.period_s = period_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: Any = None
        self.error: str | None = None

    def __enter__(self) -> UtilizationSampler:
        if pynvml is None or not torch.cuda.is_available():
            self.error = "NVML or CUDA not available"
            return self
        try:
            pynvml.nvmlInit()
            uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            self._handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        except Exception as exc:  # NVML can be missing in some containers
            self.error = f"{type(exc).__name__}: {exc}"
            return self
        self._thread = threading.Thread(target=self._run, name="gpu-util-sampler", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(int(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu))
            self._stop.wait(self.period_s)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            time.sleep(0)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"gpu_util_mean_pct": None, "gpu_util_samples": 0, "error": self.error}
        return {
            "gpu_util_mean_pct": round(statistics.fmean(self.samples), 1),
            "gpu_util_min_pct": min(self.samples),
            "gpu_util_samples": len(self.samples),
            "sample_period_s": self.period_s,
        }
