"""Tests for the Step 4 benchmark harness (CPU, tiny model; GPU parts skip without a GPU)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from helpers import RUN_LOG
from rollout_engine.bench.gpu_monitor import UtilizationSampler
from rollout_engine.bench.rollout_bench import (
    append_ladder_row,
    measure_rollout_loop,
    parse_bench_config,
    rollout_fn,
)
from rollout_engine.cli import main
from rollout_engine.models import build_model, save_checkpoint
from rollout_engine.models.vit import WeatherViT

CPU = torch.device("cpu")


def bench_raw(tmp: Path, checkpoint: Path) -> dict[str, Any]:
    return {
        "name": "tiny_bench",
        "label": "Baseline: test",
        "change": "none",
        "why": "test",
        "accuracy": "is the reference",
        "checkpoint": str(checkpoint),
        "data_config": str(tmp / "data.yaml"),
        "precision": "fp32",
        "deterministic": False,
        "steps": 3,
        "batch_size": 4,
        "warmup": 1,
        "repeats": 3,
        "scored": {
            "starts": 6,
            "starts_per_batch": 4,
            "members": 2,
            "perturbation_scale": 0.05,
            "repeats": 2,
        },
        "util_period_s": 0.05,
    }


def test_rollout_fn_feeds_the_model_its_own_output() -> None:
    calls: list[torch.Tensor] = []

    class AddOne(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            calls.append(x)
            return x + 1

    out = rollout_fn(AddOne(), torch.zeros(2, 1), steps=5, precision="fp32", device=CPU)()  # type: ignore[arg-type]
    assert torch.equal(out, torch.full((2, 1), 5.0))
    assert [float(c[0, 0]) for c in calls] == [0, 1, 2, 3, 4]


def test_throughput_numbers_are_consistent() -> None:
    model = WeatherViT(channels=5, n_static=2, grid=[4, 8], patch=2, dim=16, depth=1, heads=2)
    series = torch.randn(10, 5, 4, 8)
    cfg = parse_bench_config(bench_raw(Path("."), Path("x.pt")))
    out = measure_rollout_loop(model, series, batch=4, cfg=cfg, device=CPU)
    assert out["model_steps_per_s_min"] <= out["model_steps_per_s"] <= out["model_steps_per_s_max"]
    assert out["rollouts_per_s"] == pytest.approx(out["model_steps_per_s"] / cfg.steps)
    assert out["repeats"] == 3


def test_ladder_rows_are_numbered_from_zero(tmp_path: Path) -> None:
    append_ladder_row(tmp_path, {"label": "baseline", "model_steps_per_s": 1.0})
    _, number = append_ladder_row(tmp_path, {"label": "bf16", "model_steps_per_s": 2.0})
    rows = list(csv.DictReader((tmp_path / "results" / "perf" / "ladder.csv").open()))
    assert number == 1
    assert [(r["row"], r["label"]) for r in rows] == [("0", "baseline"), ("1", "bf16")]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_utilization_is_sampled_while_the_gpu_works() -> None:
    x = torch.randn(4096, 4096, device="cuda")
    with UtilizationSampler(period_s=0.05) as sampler:
        end = time.perf_counter() + 1.0
        while time.perf_counter() < end:
            x = x @ x
            x = x / x.norm()
        torch.cuda.synchronize()
    summary = sampler.summary()
    assert summary["gpu_util_samples"] >= 5
    assert summary["gpu_util_mean_pct"] > 50


def test_cli_bench_writes_results_and_a_ladder_row(
    prepared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp: Path = prepared["tmp"]
    (tmp / "RUN_LOG.md").write_text(RUN_LOG, encoding="utf-8")
    (tmp / "data.yaml").write_text(yaml.safe_dump(prepared["raw"]), encoding="utf-8")
    model = build_model(
        "vit", channels=5, n_static=2, grid=[3, 4], patch=1, dim=16, depth=1, heads=2
    )
    save_checkpoint(tmp / "tiny.pt", model, {"channels": ["z500", "t850", "t2m", "u10", "v10"]})
    (tmp / "bench.yaml").write_text(yaml.safe_dump(bench_raw(tmp, tmp / "tiny.pt")), "utf-8")
    monkeypatch.setenv("ROLLOUT_ENGINE_ROOT", str(tmp))
    assert main(["bench", "--config", str(tmp / "bench.yaml"), "--device", "cpu", "--ladder"]) == 0
    run_dir = next((tmp / "results" / "step4").glob("*_bench_tiny_bench"))
    result = json.loads((run_dir / "bench.json").read_text())
    assert result["result_type"] == "CPU test"
    assert result["scored_job"]["rollouts"] == 6 * 2
    rows = list(csv.DictReader((tmp / "results" / "perf" / "ladder.csv").open()))
    assert rows[0]["row"] == "0" and rows[0]["label"] == "Baseline: test"
    assert rows[0]["log"].startswith("logs/step4/")
