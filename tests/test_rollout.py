"""Tests for the rollout engine: start selection, ensembles, streaming scores, determinism."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from helpers import RUN_LOG
from rollout_engine.cli import main
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.config import parse_rollout_config
from rollout_engine.engine.precision import precision_mode
from rollout_engine.engine.rollout import (
    RolloutEngine,
    load_rollout_data,
    member_noise,
    select_starts,
)
from rollout_engine.engine.shards import compare_scores, read_scores, summarize, write_shard
from rollout_engine.models import build_model, save_checkpoint
from rollout_engine.models.vit import WeatherViT

CHANNELS = ["z500", "t850", "t2m", "u10", "v10"]
CONV = torch.backends.cudnn.conv  # type: ignore[attr-defined]  # missing from torch stubs


def rollout_raw(tmp: Path, checkpoint: Path, **changes: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "name": "fake_ref",
        "checkpoint": str(checkpoint),
        "data_config": str(tmp / "data.yaml"),
        "starts": {
            "split": "test",
            "first": "2004-01-01T00",
            "last": "2004-01-20T00",
            "stride_hours": 24,
        },
        "steps": 4,
        "ensemble": {"size": 3, "perturbation_scale": 0.05, "seed": 1},
        "starts_per_batch": 4,
        "precision": "fp32",
        "deterministic": False,
        "baselines": True,
    }
    return raw | changes


def run_engine(prepared: dict[str, Any], model: Any, **changes: Any) -> pd.DataFrame:
    cfg = parse_rollout_config(rollout_raw(prepared["tmp"], Path("unused.pt"), **changes))
    data = load_rollout_data(Era5Cache.open(prepared["cfg"].cache_dir), cfg.split)
    starts = select_starts(
        data.times,
        cfg.first_start,
        cfg.last_start,
        cfg.start_stride_hours,
        cfg.steps,
        data.step_hours,
    )
    engine = RolloutEngine(model, data, cfg, torch.device("cpu"))
    folder = prepared["tmp"] / f"shards_{len(list(prepared['tmp'].glob('shards_*')))}"
    for i, batch in enumerate(engine.batches(starts)):
        write_shard(folder, i, engine.run_batch(batch))
    return read_scores(folder)


def test_select_starts_keeps_only_fully_verifiable_forecasts() -> None:
    times = np.arange(
        np.datetime64("2020-01-01T00"), np.datetime64("2021-01-01T00"), np.timedelta64(6, "h")
    ).astype("datetime64[ns]")
    starts = select_starts(times, "2020-01-01T00", None, 24, 40, 6)
    assert times[starts[0]] == np.datetime64("2020-01-01T00", "ns")
    assert np.all(np.diff(starts) == 4)
    assert starts[-1] + 40 <= len(times) - 1  # truth exists for the last step
    assert times[starts[-1]] == np.datetime64("2020-12-21T00", "ns")  # 356 daily starts
    assert len(starts) == 356
    with pytest.raises(ValueError, match="not a time"):
        select_starts(times, "2020-01-01T03", None, 24, 40, 6)


def test_member_noise_depends_only_on_seed_and_start() -> None:
    a = member_noise(0, 17, 3, (2, 4))
    torch.testing.assert_close(a, member_noise(0, 17, 3, (2, 4)))
    assert not torch.equal(a, member_noise(0, 18, 3, (2, 4)))
    assert not torch.equal(a, member_noise(1, 17, 3, (2, 4)))


def test_single_member_persistence_model_matches_the_persistence_baseline(
    prepared: dict[str, Any],
) -> None:
    scores = run_engine(prepared, build_model("persistence"), ensemble={"size": 1})
    model = scores[scores["forecast"] == "model"].reset_index(drop=True)
    pers = scores[scores["forecast"] == "persistence"].reset_index(drop=True)
    np.testing.assert_allclose(model["mse"], pers["mse"])
    np.testing.assert_allclose(model["acc"], pers["acc"])
    assert model["ens_var"].isna().all()
    summary = summarize(scores)
    assert set(summary["forecast"]) == {"model", "persistence", "climatology"}
    assert summary["n_starts"].unique().tolist() == [20]  # Jan 1..20, daily


def test_scores_do_not_depend_on_batch_size(prepared: dict[str, Any]) -> None:
    model = build_model("persistence")
    small = run_engine(prepared, model, starts_per_batch=2)
    large = run_engine(prepared, model, starts_per_batch=7)
    result = compare_scores(small, large)
    assert result["same_rows"] and result["bitwise_identical"]
    ensemble = small[small["forecast"] == "model"]
    assert (ensemble["ens_var"] > 0).all() and (ensemble["members"] == 3).all()


def test_precision_mode_forces_ieee_fp32_and_restores_settings() -> None:
    before = (torch.backends.cuda.matmul.fp32_precision, CONV.fp32_precision)
    with precision_mode("fp32", torch.device("cpu")):
        assert CONV.fp32_precision == "ieee"
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    after = (torch.backends.cuda.matmul.fp32_precision, CONV.fp32_precision)
    assert before == after
    with pytest.raises(ValueError):
        parse_rollout_config(rollout_raw(Path("."), Path("x.pt"), precision="int3"))
    bad_ensemble = rollout_raw(Path("."), Path("x.pt"), ensemble={"size": 4})
    with pytest.raises(ValueError, match="perturbation"):
        parse_rollout_config(bad_ensemble)
    assert replace(parse_rollout_config(rollout_raw(Path("."), Path("x.pt"))), steps=2).steps == 2


def test_cli_rollout_twice_is_identical_and_saved_as_reference(
    prepared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp: Path = prepared["tmp"]
    (tmp / "RUN_LOG.md").write_text(RUN_LOG, encoding="utf-8")
    (tmp / "data.yaml").write_text(yaml.safe_dump(prepared["raw"]), encoding="utf-8")
    torch.manual_seed(0)
    vit = WeatherViT(channels=5, n_static=2, grid=[3, 4], patch=1, dim=16, depth=1, heads=2)
    with torch.no_grad():
        vit.head.weight.normal_(std=0.1)  # a non-trivial model
    save_checkpoint(tmp / "tiny.pt", vit, {"channels": CHANNELS})
    (tmp / "ro.yaml").write_text(yaml.safe_dump(rollout_raw(tmp, tmp / "tiny.pt")), "utf-8")
    monkeypatch.setenv("ROLLOUT_ENGINE_ROOT", str(tmp))

    args = ["rollout", "--config", str(tmp / "ro.yaml"), "--device", "cpu"]
    assert main([*args, "--save-reference"]) == 0
    assert main(args) == 0
    runs = sorted((tmp / "results" / "step3").glob("*_rollout_fake_ref*"))
    assert len(runs) == 2
    assert main(["compare", str(runs[0]), str(runs[1])]) == 0
    comparison = next((tmp / "results" / "step3").glob("*_compare/comparison.json"))
    assert json.loads(comparison.read_text())["bitwise_identical"] is True
    ref = tmp / "results" / "reference" / "fake_ref"
    assert (ref / "summary.csv").exists() and (ref / "reference.json").exists()
    assert (runs[0] / "scores_vs_lead.png").exists()
    assert len(list((runs[0] / "shards").glob("shard_*.parquet"))) == 5  # 20 starts / 4
