"""Tests for training and baseline evaluation, on the tiny fake cache (CPU, seconds)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from helpers import RUN_LOG
from rollout_engine.cli import main
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.models import build_model, load_checkpoint
from rollout_engine.scoring import latitude_weights
from rollout_engine.training import EvalSettings, evaluate_against_baselines, learning_rate


def test_learning_rate_warms_up_then_decays_to_zero() -> None:
    lrs = [learning_rate(s, total=100, warmup=10, peak=1.0) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:], strict=False))
    assert learning_rate(100, total=100, warmup=10, peak=1.0) == pytest.approx(0.0)


def test_evaluator_scores_a_persistence_model_exactly_like_the_persistence_baseline(
    prepared: dict[str, Any],
) -> None:
    cache = Era5Cache.open(prepared["cfg"].cache_dir)
    val, times = cache.load_split("val")
    std = torch.tensor(cache.stats["std"])
    mean = torch.tensor(cache.stats["mean"])
    clim = torch.from_numpy(cache.climatology().values)
    clim_norm = (clim - mean.view(1, 1, -1, 1, 1)) / std.view(1, 1, -1, 1, 1)
    rows = evaluate_against_baselines(
        build_model("persistence"),
        val,
        times,
        clim_norm,
        std,
        latitude_weights(cache.latitude),
        EvalSettings((1, 3), 40, 16),
        6,
        cache.channels,
        torch.device("cpu"),
    )
    assert len(rows) == 3 * 2 * 5  # forecasts x leads x channels
    model = {(r["lead_steps"], r["channel"]): r for r in rows if r["forecast"] == "model"}
    pers = {(r["lead_steps"], r["channel"]): r for r in rows if r["forecast"] == "persistence"}
    for key, row in model.items():
        assert row["rmse"] == pytest.approx(pers[key]["rmse"])
        assert row["acc"] == pytest.approx(pers[key]["acc"])
    assert all(r["acc"] is None for r in rows if r["forecast"] == "climatology")


def test_cli_train_end_to_end(prepared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    tmp: Path = prepared["tmp"]
    (tmp / "RUN_LOG.md").write_text(RUN_LOG, encoding="utf-8")
    (tmp / "data.yaml").write_text(yaml.safe_dump(prepared["raw"]), encoding="utf-8")
    train_cfg = {
        "name": "tiny",
        "data_config": str(tmp / "data.yaml"),
        "model": {"name": "vit", "patch": 1, "dim": 16, "depth": 1, "heads": 2, "mlp_ratio": 2.0},
        "train": {
            "epochs": 2,
            "batch_size": 64,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "warmup_steps": 2,
            "grad_clip": 1.0,
            "precision": "fp32",
            "seed": 0,
            "log_every": 5,
            "max_steps": None,
        },
        "eval": {"lead_steps": [1, 2], "init_stride": 50, "batch_size": 16},
        "checkpoint_dir": str(tmp / "checkpoints"),
    }
    (tmp / "train.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    monkeypatch.setenv("ROLLOUT_ENGINE_ROOT", str(tmp))
    assert (
        main(["train", "--config", str(tmp / "train.yaml"), "--device", "cpu", "--max-steps", "12"])
        == 0
    )

    run_dir = next((tmp / "results" / "step2").glob("*_train_tiny_probe"))
    history = list(csv.DictReader((run_dir / "history.csv").open()))
    assert [int(r["epoch"]) for r in history] == [1]  # 12 steps < one epoch of 45 steps
    scores = list(csv.DictReader((run_dir / "val_scores.csv").open()))
    assert len(scores) == 3 * 2 * 5
    assert all(np.isfinite(float(r["rmse"])) for r in scores)
    summary = json.loads((run_dir / "training_summary.json").read_text())
    assert summary["steps"] == 12
    model, extra = load_checkpoint(tmp / summary["best"])
    assert extra["channels"] == ["z500", "t850", "t2m", "u10", "v10"]
    assert model(torch.zeros(1, 5, 3, 4)).shape == (1, 5, 3, 4)
    for chart in ("training_curve.png", "val_rmse_vs_lead.png"):
        assert (run_dir / chart).exists()
    run_log = (tmp / "RUN_LOG.md").read_text(encoding="utf-8")
    assert "| step2 |" in run_log and "Step 2 checkpoints" in run_log
