"""Tests for the data pipeline, using a tiny fake dataset laid out exactly like WeatherBench 2.

WB2 stores fields as (time, [level], longitude, latitude); the cache must hold
(time, channel, latitude, longitude). Nothing here touches the network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from rollout_engine.cli import main
from rollout_engine.data.config import ChannelSpec, parse_data_config
from rollout_engine.data.dataset import Climatology, Era5Cache, NextStepDataset
from rollout_engine.data.prepare import (
    RunningMoments,
    check_times,
    compute_stats,
    prepare,
    select,
    year_paths,
)
from rollout_engine.runlog import record_large_file

YEARS = (2001, 2002, 2003, 2004)  # 2004 is a leap year
LAT = np.array([-60.0, 0.0, 60.0])
LON = np.array([0.0, 90.0, 180.0, 270.0])
CHANNELS = [
    {"short": "z500", "variable": "geopotential", "level": 500},
    {"short": "t850", "variable": "temperature", "level": 850},
    {"short": "t2m", "variable": "2m_temperature"},
    {"short": "u10", "variable": "10m_u_component_of_wind"},
    {"short": "v10", "variable": "10m_v_component_of_wind"},
]
RUN_LOG = """# Run log

## Mistakes found and fixed

| Date | Step | What was wrong | How it was found | Fix |
|---|---|---|---|---|

## Large files kept out of git

| Date | Local path | Size | What it is |
|---|---|---|---|

## Runs

| Date | Step | What ran | Log | Result |
|---|---|---|---|---|
"""


def fake_source() -> xr.Dataset:
    times = np.arange(
        np.datetime64(f"{YEARS[0]}-01-01T00"),
        np.datetime64(f"{YEARS[-1] + 1}-01-01T00"),
        np.timedelta64(6, "h"),
    ).astype("datetime64[ns]")
    rng = np.random.default_rng(0)
    n = len(times)

    def field(*shape: int, base: float, spread: float = 1.0) -> np.ndarray:
        return (base + spread * rng.standard_normal(shape)).astype(np.float32)

    ds = xr.Dataset(
        {
            "geopotential": (  # realistic size: ~5e4 m^2 s^-2 with a spread of thousands
                ("time", "level", "longitude", "latitude"),
                field(n, 2, 4, 3, base=5e4, spread=3e3),
            ),
            "temperature": (
                ("time", "level", "longitude", "latitude"),
                field(n, 2, 4, 3, base=270),
            ),
            "2m_temperature": (("time", "longitude", "latitude"), field(n, 4, 3, base=280)),
            "10m_u_component_of_wind": (("time", "longitude", "latitude"), field(n, 4, 3, base=0)),
            "10m_v_component_of_wind": (("time", "longitude", "latitude"), field(n, 4, 3, base=0)),
            "land_sea_mask": (("longitude", "latitude"), rng.random((4, 3)).astype(np.float32)),
            "geopotential_at_surface": (("longitude", "latitude"), field(4, 3, base=100)),
        },
        coords={"time": times, "level": [500, 850], "longitude": LON, "latitude": LAT},
    )
    ds["2m_temperature"].attrs["units"] = "K"
    return ds


def fake_climatology() -> xr.Dataset:
    """Value = 100 * dayofyear + hour, so lookups are easy to check."""
    hours = np.array([0, 6, 12, 18])
    days = np.arange(1, 367)
    base = (100.0 * days[None, :] + hours[:, None]).astype(np.float32)  # (hour, dayofyear)
    flat = np.broadcast_to(base[:, :, None, None], (4, 366, 4, 3)).copy()
    levels = np.broadcast_to(base[:, :, None, None, None], (4, 366, 2, 4, 3)).copy()
    dims2 = ("hour", "dayofyear", "longitude", "latitude")
    dims3 = ("hour", "dayofyear", "level", "longitude", "latitude")
    return xr.Dataset(
        {
            "geopotential": (dims3, levels),
            "temperature": (dims3, levels),
            "2m_temperature": (dims2, flat),
            "10m_u_component_of_wind": (dims2, flat),
            "10m_v_component_of_wind": (dims2, flat),
        },
        coords={
            "hour": hours,
            "dayofyear": days,
            "level": [500, 850],
            "longitude": LON,
            "latitude": LAT,
        },
    )


def raw_config(tmp_path: Path) -> dict[str, Any]:
    return {
        "name": "fake",
        "source": str(tmp_path / "source.zarr"),
        "climatology": str(tmp_path / "clim.zarr"),
        "cache_dir": str(tmp_path / "cache"),
        "time_step_hours": 6,
        "channels": CHANNELS,
        "static": [
            {"short": "lsm", "variable": "land_sea_mask"},
            {"short": "orography", "variable": "geopotential_at_surface"},
        ],
        "splits": {"train": [2001, 2002], "val": [2003, 2003], "test": [2004, 2004]},
    }


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.delenv("ROLLOUT_ENGINE_DATA_DIR", raising=False)
    source, clim = fake_source(), fake_climatology()
    source.to_zarr(tmp_path / "source.zarr", zarr_format=2)
    clim.to_zarr(tmp_path / "clim.zarr", zarr_format=2)
    raw = raw_config(tmp_path)
    return {"tmp": tmp_path, "source": source, "raw": raw, "cfg": parse_data_config(raw)}


@pytest.fixture
def prepared(workspace: dict[str, Any]) -> dict[str, Any]:
    workspace["summary"] = prepare(workspace["cfg"], log=lambda _: None)
    return workspace


def test_cache_matches_source_with_axes_reordered(prepared: dict[str, Any]) -> None:
    cfg, src = prepared["cfg"], prepared["source"]
    data = np.load(year_paths(cfg.cache_dir, 2001)[0])
    assert data.shape == (1460, 5, 3, 4)  # (time, channel, lat, lon)
    assert np.load(year_paths(cfg.cache_dir, 2004)[0]).shape == (1464, 5, 3, 4)  # leap year
    t, i, j = 10, 2, 1  # time index, latitude index, longitude index
    z500 = src["geopotential"].sel(level=500).isel(time=t, latitude=i, longitude=j)
    t2m = src["2m_temperature"].isel(time=t, latitude=i, longitude=j)
    assert data[t, 0, i, j] == pytest.approx(float(z500))
    assert data[t, 2, i, j] == pytest.approx(float(t2m))
    static = np.load(cfg.cache_dir / "static.npy")
    assert static.shape == (2, 3, 4)
    assert static[0, i, j] == pytest.approx(
        float(src["land_sea_mask"].isel(latitude=i, longitude=j))
    )


def test_climatology_is_cached_and_looked_up_by_day_and_hour(prepared: dict[str, Any]) -> None:
    cache = Era5Cache.open(prepared["cfg"].cache_dir)
    clim = cache.climatology()
    assert clim.values.shape == (366, 4, 5, 3, 4)
    times = np.array(["2004-12-31T18", "2003-03-01T06", "2004-03-01T00"], dtype="datetime64[ns]")
    looked_up = clim.at(times)[:, 2, 0, 0]
    # Dec 31 of a leap year is day 366; Mar 1 is day 60 (normal year) / 61 (leap year).
    assert looked_up.tolist() == [100 * 366 + 18, 100 * 60 + 6, 100 * 61 + 0]


def test_rerun_skips_finished_years(prepared: dict[str, Any]) -> None:
    again = prepare(prepared["cfg"], log=lambda _: None)
    assert again["years_downloaded"] == 0
    assert again["years_cached_before"] == len(YEARS)
    assert prepared["summary"]["years_downloaded"] == len(YEARS)


def test_stats_use_train_years_only_and_match_numpy(prepared: dict[str, Any]) -> None:
    cfg = prepared["cfg"]
    train = np.concatenate([np.load(year_paths(cfg.cache_dir, y)[0]) for y in (2001, 2002)])
    train = train.astype(np.float64)
    stats = json.loads((cfg.cache_dir / "stats.json").read_text())
    assert stats["computed_from_years"] == [2001, 2002]
    np.testing.assert_allclose(stats["mean"], train.mean(axis=(0, 2, 3)), rtol=1e-9)
    np.testing.assert_allclose(stats["std"], train.std(axis=(0, 2, 3)), rtol=1e-9)
    diffs = np.diff(train, axis=0)  # includes the step from 2001 into 2002
    np.testing.assert_allclose(stats["diff_std"], diffs.std(axis=(0, 2, 3)), rtol=1e-9)
    assert compute_stats(cfg, [2001, 2002]) == {k: v for k, v in stats.items()}


def test_running_moments_stay_exact_for_large_values() -> None:
    """Regression test: the shortcut E[x^2] - E[x]^2 failed here (mean 1e8, spread 1)."""
    rng = np.random.default_rng(1)
    chunks = [1e8 + rng.standard_normal((50, 2, 3, 4)) for _ in range(5)]
    moments = RunningMoments(2)
    for chunk in chunks:
        moments.add(chunk)
    everything = np.concatenate(chunks)
    np.testing.assert_allclose(moments.mean, everything.mean(axis=(0, 2, 3)), rtol=1e-12)
    np.testing.assert_allclose(moments.std, everything.std(axis=(0, 2, 3)), rtol=1e-9)


def test_loader_returns_normalized_continuous_tensors(prepared: dict[str, Any]) -> None:
    cache = Era5Cache.open(prepared["cfg"].cache_dir)
    train, times = cache.load_split("train", normalized=True)
    assert train.shape == (2920, 5, 3, 4) and train.dtype == torch.float32
    assert str(times[0]).startswith("2001-01-01T00") and str(times[-1]).startswith("2002-12-31T18")
    assert train.mean(dim=(0, 2, 3)).abs().max() < 1e-4
    assert (train.std(dim=(0, 2, 3)) - 1).abs().max() < 1e-3
    raw, _ = cache.load_split("train", normalized=False)
    torch.testing.assert_close(cache.normalizer().denormalize(train), raw, rtol=1e-5, atol=1e-2)
    pairs = NextStepDataset(train)
    assert len(pairs) == 2919
    x, y = pairs[5]
    assert torch.equal(x, train[5]) and torch.equal(y, train[6])


def test_bad_inputs_are_rejected(workspace: dict[str, Any]) -> None:
    times = np.arange(
        np.datetime64("2001-01-01T00"), np.datetime64("2002-01-01T00"), np.timedelta64(6, "h")
    )
    check_times(times, 2001, 6)  # complete year passes
    with pytest.raises(ValueError, match="expected 1460"):
        check_times(np.delete(times, 100), 2001, 6)
    with pytest.raises(ValueError, match="pressure levels"):
        select(workspace["source"], ChannelSpec("z", "geopotential"))
    overlapping = workspace["raw"] | {
        "splits": {"train": [2001, 2003], "val": [2003, 2003], "test": [2004, 2004]}
    }
    with pytest.raises(ValueError, match="overlap"):
        parse_data_config(overlapping)
    with pytest.raises(ValueError):
        Climatology(np.zeros((366, 4, 1, 1, 1)), 6).at(
            np.array(["2001-01-01T03"], "datetime64[ns]")
        )


def test_large_file_row_goes_into_the_right_table(tmp_path: Path) -> None:
    (tmp_path / "RUN_LOG.md").write_text(RUN_LOG, encoding="utf-8")
    assert record_large_file(tmp_path, "~/data/x", 3 * 2**30, "cache", "2026-11-29")
    assert not record_large_file(tmp_path, "~/data/x", 3 * 2**30, "cache", "2026-11-30")
    lines = (tmp_path / "RUN_LOG.md").read_text(encoding="utf-8").splitlines()
    row = lines.index("| 2026-11-29 | `~/data/x` | 3.00 GiB | cache |")
    assert row < lines.index("## Runs")
    assert lines[row - 1].startswith("|---")


def test_cli_prepare_then_check_end_to_end(
    workspace: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = workspace["tmp"]
    (tmp / "RUN_LOG.md").write_text(RUN_LOG, encoding="utf-8")
    (tmp / "data.yaml").write_text(yaml.safe_dump(workspace["raw"]), encoding="utf-8")
    monkeypatch.setenv("ROLLOUT_ENGINE_ROOT", str(tmp))
    assert main(["data", "prepare", "--config", str(tmp / "data.yaml")]) == 0
    assert main(["data", "check", "--config", str(tmp / "data.yaml")]) == 0
    results = tmp / "results" / "step1"
    assert len(list(results.glob("*_data_prepare/cache_stats.json"))) == 1
    checks = list(results.glob("*_data_check/data_check.json"))
    assert len(checks) == 1
    report = json.loads(checks[0].read_text())
    assert report["splits"]["test"]["shape"] == [1464, 5, 3, 4]
    assert len(list(results.glob("*_data_check/first_test_step.png"))) == 1
    run_log = (tmp / "RUN_LOG.md").read_text(encoding="utf-8")
    assert "ERA5 fake cache" in run_log
    assert run_log.count("| step1 |") == 2
