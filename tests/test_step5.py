"""Tests for Step 5 tools: batch sweep (CPU, tiny model) and the accuracy gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from rollout_engine.bench.sweep import (
    SweepSettings,
    batch_sizes,
    choose_batch,
    parse_sweep,
    run_sweep,
)
from rollout_engine.engine.gate import GateLimits, evaluate_gate, gate_text, load_gate_limits
from rollout_engine.models.vit import WeatherViT
from test_bench import bench_raw

CPU = torch.device("cpu")
LIMITS = GateLimits(max_rel_rmse=0.005, max_abs_acc=0.005)


def sweep_raw(max_batch: int = 8) -> dict[str, Any]:
    raw = bench_raw(Path("."), Path("x.pt"))
    raw["sweep"] = {"min_batch": 1, "max_batch": max_batch, "knee_fraction": 0.95}
    return raw


def test_batch_sizes_double_up_to_the_maximum() -> None:
    assert batch_sizes(SweepSettings(1, 100, 0.9, 0.95)) == [1, 2, 4, 8, 16, 32, 64]
    assert batch_sizes(SweepSettings(4, 4, 0.9, 0.95)) == [4]


def test_choose_batch_takes_the_smallest_batch_near_the_best() -> None:
    points = [
        {"batch": 1, "status": "ok", "model_steps_per_s": 10.0},
        {"batch": 2, "status": "ok", "model_steps_per_s": 50.0},
        {"batch": 4, "status": "ok", "model_steps_per_s": 96.0},
        {"batch": 8, "status": "ok", "model_steps_per_s": 100.0},
        {"batch": 16, "status": "out of memory"},
    ]
    choice = choose_batch(points, 0.95)
    assert choice["best_batch"] == 8
    assert choice["chosen_batch"] == 4  # 96 >= 0.95 * 100
    assert choice["best_is_largest_tested"]
    assert choose_batch(points, 1.0)["chosen_batch"] == 8


def test_choose_batch_needs_one_good_point() -> None:
    with pytest.raises(ValueError):
        choose_batch([{"batch": 1, "status": "out of memory"}], 0.95)


def test_sweep_config_rejects_bad_settings() -> None:
    raw = sweep_raw()
    raw["sweep"]["knee_fraction"] = 1.5
    with pytest.raises(ValueError):
        parse_sweep(raw)


def test_sweep_runs_every_batch_on_cpu() -> None:
    model = WeatherViT(channels=5, n_static=2, grid=[4, 8], patch=2, dim=16, depth=1, heads=2)
    cfg, settings = parse_sweep(sweep_raw(max_batch=4))
    points = run_sweep(model, torch.randn(6, 5, 4, 8), cfg, settings, CPU)
    assert [p["batch"] for p in points] == [1, 2, 4]
    assert all(p["status"] == "ok" and p["model_steps_per_s"] > 0 for p in points)


# --------------------------------------------------------------------------- gate


def scores(seed: int = 0, n_starts: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for forecast in ("model", "persistence"):
        for start in range(n_starts):
            for lead in (1, 2):
                for channel in ("z500", "t850"):
                    rows.append(
                        {
                            "forecast": forecast,
                            "init_time": np.datetime64("2020-01-01") + np.timedelta64(start, "D"),
                            "lead_step": lead,
                            "lead_hours": 6 * lead,
                            "channel": channel,
                            "mse": float(rng.uniform(1, 2)) * lead,
                            "acc": float(rng.uniform(0.8, 0.99)),
                            "ens_var": 0.1,
                            "members": 5,
                        }
                    )
    return pd.DataFrame(rows)


def test_identical_scores_pass_bitwise() -> None:
    result, diff = evaluate_gate(scores(), scores(), LIMITS)
    assert result["passed"] and result["rows"]["bitwise_identical"]
    assert result["headline"]["max_rel_rmse_diff"] == 0.0
    assert len(diff) == 2 * 2 * 2  # forecasts x leads x channels
    assert gate_text(result).startswith("PASS: bitwise identical")


def test_tiny_change_passes_but_is_not_bitwise() -> None:
    cand = scores()
    cand["mse"] *= 1.001  # RMSE changes by ~0.05 %
    result, _ = evaluate_gate(scores(), cand, LIMITS)
    assert result["passed"] and not result["rows"]["bitwise_identical"]
    assert result["headline"]["max_rel_rmse_diff"] == pytest.approx(np.sqrt(1.001) - 1)


def test_large_rmse_or_acc_change_fails() -> None:
    worse = scores()
    worse.loc[(worse["forecast"] == "model") & (worse["channel"] == "t850"), "mse"] *= 1.05
    result, _ = evaluate_gate(scores(), worse, LIMITS)
    assert not result["passed"]
    assert result["headline"]["worst_rmse_at"]["channel"] == "t850"
    acc = scores()
    acc.loc[acc["forecast"] == "model", "acc"] -= 0.01
    assert not evaluate_gate(scores(), acc, LIMITS)[0]["passed"]


def test_different_forecasts_fail() -> None:
    result, _ = evaluate_gate(scores(n_starts=6), scores(n_starts=5), LIMITS)
    assert not result["passed"]
    assert gate_text(result).startswith("FAIL")


def test_gate_limits_file(tmp_path: Path) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text("max_rel_rmse: 0.01\nmax_abs_acc: 0.002\n", encoding="utf-8")
    assert load_gate_limits(path) == GateLimits(0.01, 0.002)
    repo_limits = load_gate_limits(Path(__file__).parents[1] / "configs" / "gate.yaml")
    assert repo_limits == LIMITS


def test_power_cap_warning_flags_a_lowered_limit() -> None:
    from rollout_engine.hardware import power_cap_warning

    low: list[dict[str, str | None]] = [
        {"index": "0", "enforced.power.limit": "80.00", "power.max_limit": "115.00"}
    ]
    full: list[dict[str, str | None]] = [
        {"index": "0", "enforced.power.limit": "115.00", "power.max_limit": "115.00"}
    ]
    unknown: list[dict[str, str | None]] = [
        {"index": "0", "enforced.power.limit": None, "power.max_limit": None}
    ]
    assert "80 W of 115 W" in (power_cap_warning(low) or "")
    assert power_cap_warning(full) is None
    assert power_cap_warning(unknown) is None


def test_cli_sweep_chooses_on_the_whole_job(
    prepared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import yaml

    from helpers import RUN_LOG
    from rollout_engine.cli import main
    from rollout_engine.models import build_model, save_checkpoint

    tmp: Path = prepared["tmp"]
    (tmp / "RUN_LOG.md").write_text(RUN_LOG, encoding="utf-8")
    (tmp / "data.yaml").write_text(yaml.safe_dump(prepared["raw"]), encoding="utf-8")
    model = build_model(
        "vit", channels=5, n_static=2, grid=[3, 4], patch=1, dim=16, depth=1, heads=2
    )
    save_checkpoint(tmp / "tiny.pt", model, {"channels": ["z500", "t850", "t2m", "u10", "v10"]})
    raw = bench_raw(tmp, tmp / "tiny.pt")
    raw["sweep"] = {"max_batch": 8, "job_max_starts_per_batch": 4}
    (tmp / "sweep.yaml").write_text(yaml.safe_dump(raw), "utf-8")
    monkeypatch.setenv("ROLLOUT_ENGINE_ROOT", str(tmp))
    assert main(["sweep", "--config", str(tmp / "sweep.yaml"), "--device", "cpu"]) == 0
    run_dir = next((tmp / "results" / "step5").glob("*_sweep_tiny_bench"))
    result = json.loads((run_dir / "sweep.json").read_text())
    assert [p["batch"] for p in result["points"]] == [1, 2, 4, 8]
    # members = 2: batches 2, 4, 8 (starts_per_batch 1, 2, 4)
    assert [p["batch"] for p in result["job_points"]] == [2, 4, 8]
    assert result["chosen_on"] == "whole job"
    assert result["choice"]["chosen_starts_per_batch"] in (1, 2, 4)
    assert (run_dir / "batch_sweep.png").exists()
