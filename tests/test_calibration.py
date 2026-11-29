"""Tests for timing, calibration benchmarks, hardware report and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rollout_engine.bench.peaks import (
    CalibrationConfig,
    benchmark_copy,
    benchmark_matmul,
    matmul_flops,
    matmul_relative_error,
    summarize_peaks,
)
from rollout_engine.bench.plots import spread_out
from rollout_engine.bench.timing import time_fn
from rollout_engine.cli import main
from rollout_engine.hardware import collect_hardware_report, format_report, slugify

CPU = torch.device("cpu")
TINY = CalibrationConfig(warmup=1, trials=3, min_trial_s=0.001)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_matmul_flops() -> None:
    assert matmul_flops(1) == 2
    assert matmul_flops(1024) == 2 * 1024**3


def test_time_fn_reports_a_sane_range() -> None:
    t = time_fn(lambda: sum(range(1000)), CPU, warmup=1, trials=5, min_trial_s=0.001)
    assert 0 < t.min_s <= t.median_s <= t.max_s
    assert t.trials == 5 and t.iters_per_trial >= 1


def test_benchmark_matmul_cpu() -> None:
    row = benchmark_matmul("fp32", 64, CPU, TINY)
    assert row["status"] == "ok" and row["unit"] == "TFLOPS"
    assert 0 < row["value_worst"] <= row["value_median"] <= row["value_best"]


def test_benchmark_copy_cpu_and_gpu_only_kinds() -> None:
    row = benchmark_copy("d2d", 1, CPU, TINY)
    assert row["status"] == "ok" and row["value_median"] > 0
    assert benchmark_copy("h2d", 1, CPU, TINY)["status"].startswith("skipped")


def test_summarize_peaks_picks_best_median() -> None:
    def mm(size: int, median: float) -> dict[str, object]:
        return {
            "kind": "matmul",
            "mode": "fp16",
            "size": size,
            "size_unit": "N",
            "status": "ok",
            "value_median": median,
            "value_worst": median - 1,
            "value_best": median + 1,
        }

    peaks = summarize_peaks([mm(1024, 10.0), mm(4096, 20.0), mm(8192, 15.0)])
    assert peaks["matmul_tflops"]["fp16"]["value"] == 20.0
    assert peaks["matmul_tflops"]["fp16"]["at_size"] == "4096 N"


def test_chart_labels_are_spread_apart() -> None:
    assert spread_out([5.0, 5.1, 9.0], min_gap=1.0) == [5.0, 6.0, 9.0]
    assert spread_out([1.0, 1.0, 1.0], min_gap=0.5) == [1.0, 1.5, 2.0]


def test_fp32_cpu_matmul_is_accurate() -> None:
    assert matmul_relative_error("fp32", CPU, n=128) < 1e-5


def test_hardware_report_and_slug() -> None:
    report = collect_hardware_report()
    assert {"gpu", "software", "host", "nvidia_smi"} <= report.keys()
    assert "Hardware report" in format_report(report)
    assert slugify("NVIDIA GeForce RTX 3060 Laptop GPU") == "nvidia-geforce-rtx-3060-laptop-gpu"


def test_cli_hardware_command_writes_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "RUN_LOG.md").write_text("# Run log\n", encoding="utf-8")
    monkeypatch.setenv("ROLLOUT_ENGINE_ROOT", str(tmp_path))
    assert main(["hardware"]) == 0
    reports = list((tmp_path / "results" / "step0").glob("*_hardware/hardware_report.json"))
    assert len(reports) == 1
    assert "software" in json.loads(reports[0].read_text(encoding="utf-8"))
    assert "| step0 |" in (tmp_path / "RUN_LOG.md").read_text(encoding="utf-8")


@needs_gpu
def test_gpu_precision_modes_are_really_different() -> None:
    """TF32 must be measurably less exact than true FP32, or the mode switch is broken."""
    gpu = torch.device("cuda")
    fp32 = matmul_relative_error("fp32", gpu, n=512)
    tf32 = matmul_relative_error("tf32", gpu, n=512)
    bf16 = matmul_relative_error("bf16", gpu, n=512)
    assert fp32 < 1e-5
    assert tf32 > 10 * fp32
    assert bf16 > tf32  # bf16 keeps fewer mantissa bits than tf32


@needs_gpu
def test_gpu_quick_calibration_runs() -> None:
    gpu = torch.device("cuda")
    quick = CalibrationConfig.quick()
    assert benchmark_matmul("fp16", 256, gpu, quick)["status"] == "ok"
    assert benchmark_copy("h2d", 4, gpu, quick)["status"] == "ok"
