"""Download ERA5 from WeatherBench 2 and build the local cache.

Cache layout (all float32, array axes are always [time, channel, latitude, longitude]):

    <cache_dir>/
      years/<year>.npy          (steps_in_year, C, 32, 64)   one file per year
      years/<year>_times.npy    (steps_in_year,) datetime64[ns]
      static.npy                (S, 32, 64)                  land-sea mask, orography
      climatology.npy           (366, 24 / step, C, 32, 64)  day-of-year x hour-of-day
      stats.json                normalization stats from TRAIN years only
      meta.json                 channels, units, grid, splits, sources, file sizes

Years are downloaded one at a time and written atomically, so an interrupted
download resumes where it stopped (finished years are skipped).
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from rollout_engine.data.config import SPLITS, ChannelSpec, DataConfig

LAT, LON = "latitude", "longitude"


# --------------------------------------------------------------------------- opening sources


def open_zarr(path: str) -> xr.Dataset:
    """Open a Zarr store lazily; gs:// paths use anonymous access (public bucket)."""
    options = {"token": "anon"} if path.startswith("gs://") else None
    ds: xr.Dataset = xr.open_zarr(path, storage_options=options, chunks=None)
    return ds


def select(ds: xr.Dataset, spec: ChannelSpec) -> xr.DataArray:
    """The variable for one channel, at its pressure level if it has one."""
    array = ds[spec.variable]
    if spec.level is not None:
        return array.sel(level=spec.level)
    if "level" in array.dims:
        raise ValueError(f"{spec.variable} has pressure levels; set 'level' for {spec.short}")
    return array


def _to_lat_lon_last(array: xr.DataArray, leading: tuple[str, ...]) -> np.ndarray:
    return np.asarray(array.transpose(*leading, LAT, LON).values, dtype=np.float32)


# --------------------------------------------------------------------------- per-year data


def steps_in_year(year: int, step_hours: int) -> int:
    days = 366 if calendar.isleap(year) else 365
    return days * 24 // step_hours


def check_times(times: np.ndarray, year: int, step_hours: int) -> None:
    """The year must be complete: starts Jan 1 00:00, fixed step, no gaps."""
    expected = steps_in_year(year, step_hours)
    if len(times) != expected:
        raise ValueError(f"{year}: expected {expected} time steps, found {len(times)}")
    if times[0] != np.datetime64(f"{year}-01-01T00:00"):
        raise ValueError(f"{year}: first time is {times[0]}, expected {year}-01-01T00:00")
    steps = np.diff(times).astype("timedelta64[h]").astype(int)
    if not np.all(steps == step_hours):
        bad = int(np.argmax(steps != step_hours))
        raise ValueError(f"{year}: gap or irregular step after {times[bad]}")


def extract_year(ds: xr.Dataset, cfg: DataConfig, year: int) -> tuple[np.ndarray, np.ndarray]:
    """All channels for one year -> (steps, C, lat, lon) float32, plus the time stamps."""
    sub = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31T23:59"))
    times = np.asarray(sub["time"].values).astype("datetime64[ns]")
    check_times(times, year, cfg.time_step_hours)
    fields = [_to_lat_lon_last(select(sub, c), ("time",)) for c in cfg.channels]
    return np.stack(fields, axis=1), times


def year_paths(cache_dir: Path, year: int) -> tuple[Path, Path]:
    folder = cache_dir / "years"
    return folder / f"{year}.npy", folder / f"{year}_times.npy"


def save_atomic(path: Path, array: np.ndarray) -> None:
    """Write to a temp file, then rename: a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def is_year_cached(cfg: DataConfig, year: int, n_lat: int, n_lon: int) -> bool:
    data_path, times_path = year_paths(cfg.cache_dir, year)
    if not (data_path.exists() and times_path.exists()):
        return False
    expected = (steps_in_year(year, cfg.time_step_hours), len(cfg.channels), n_lat, n_lon)
    return bool(np.load(data_path, mmap_mode="r").shape == expected)


def download_years(
    ds: xr.Dataset, cfg: DataConfig, years: Iterable[int], log: Callable[[str], None] = print
) -> list[dict[str, Any]]:
    n_lat, n_lon = ds.sizes[LAT], ds.sizes[LON]
    report = []
    for year in years:
        data_path, times_path = year_paths(cfg.cache_dir, year)
        if is_year_cached(cfg, year, n_lat, n_lon):
            log(f"{year}: already cached, skipped")
            report.append({"year": year, "status": "cached", "bytes": data_path.stat().st_size})
            continue
        t0 = time.perf_counter()
        data, times = extract_year(ds, cfg, year)
        if not np.isfinite(data).all():
            raise ValueError(f"{year}: data contains NaN or infinite values")
        save_atomic(times_path, times)
        save_atomic(data_path, data)
        seconds = time.perf_counter() - t0
        size = data_path.stat().st_size
        log(f"{year}: downloaded {data.shape[0]} steps in {seconds:.1f} s ({size / 2**20:.1f} MiB)")
        report.append(
            {"year": year, "status": "downloaded", "seconds": round(seconds, 2), "bytes": size}
        )
    return report


# --------------------------------------------------------------------------- static + climatology


def write_static(ds: xr.Dataset, cfg: DataConfig) -> Path:
    fields = [_to_lat_lon_last(select(ds, s), ()) for s in cfg.static]
    path = cfg.cache_dir / "static.npy"
    save_atomic(path, np.stack(fields) if fields else np.zeros((0, ds.sizes[LAT], ds.sizes[LON])))
    return path


def write_climatology(clim: xr.Dataset, ds: xr.Dataset, cfg: DataConfig) -> Path:
    """(366 days, hours per day, C, lat, lon), on exactly the same grid as the data."""
    for axis in (LAT, LON):
        if not np.allclose(clim[axis].values, ds[axis].values):
            raise ValueError(f"climatology {axis} grid differs from the data grid")
    hours = [int(h) for h in clim["hour"].values]
    if hours != list(range(0, 24, cfg.time_step_hours)):
        raise ValueError(f"climatology hours {hours} do not match the {cfg.time_step_hours} h step")
    days = [int(d) for d in clim["dayofyear"].values]
    if days != list(range(1, 367)):
        raise ValueError("climatology must cover day-of-year 1..366")
    fields = [_to_lat_lon_last(select(clim, c), ("dayofyear", "hour")) for c in cfg.channels]
    path = cfg.cache_dir / "climatology.npy"
    save_atomic(path, np.stack(fields, axis=2))
    return path


# --------------------------------------------------------------------------- normalization stats


class RunningMoments:
    """Per-channel mean and standard deviation, fed one chunk at a time.

    Each chunk's mean and sum of squared deviations are computed exactly, then
    merged (Chan et al.'s parallel formula). This avoids the "mean of squares
    minus square of mean" shortcut, which loses precision when values are large
    compared to their spread (e.g. geopotential).
    """

    AXES = (0, 2, 3)  # everything except the channel axis of (T, C, H, W)

    def __init__(self, n_channels: int) -> None:
        self.count = 0
        self.mean = np.zeros(n_channels)
        self.m2 = np.zeros(n_channels)  # sum of squared deviations from the mean

    def add(self, x: np.ndarray) -> None:
        n = x.shape[0] * x.shape[2] * x.shape[3]
        chunk_mean = x.mean(axis=self.AXES)
        chunk_m2 = ((x - chunk_mean[None, :, None, None]) ** 2).sum(axis=self.AXES)
        total = self.count + n
        delta = chunk_mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + chunk_m2 + delta**2 * (self.count * n / total)
        self.count = total

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.m2 / self.count)


def compute_stats(cfg: DataConfig, years: list[int]) -> dict[str, Any]:
    """Per-channel mean/std of the state and of the 6-hour change, from `years` only.

    Works one year at a time in float64 (memory stays small). The change
    (x[t+1] - x[t]) includes the step that crosses from one year into the next.
    """
    n_channels = len(cfg.channels)
    state = RunningMoments(n_channels)
    change = RunningMoments(n_channels)
    minimum = np.full(n_channels, np.inf)
    maximum = np.full(n_channels, -np.inf)
    previous: np.ndarray | None = None
    for year in years:
        data = np.load(year_paths(cfg.cache_dir, year)[0]).astype(np.float64)
        state.add(data)
        minimum = np.minimum(minimum, data.min(axis=RunningMoments.AXES))
        maximum = np.maximum(maximum, data.max(axis=RunningMoments.AXES))
        joined = data if previous is None else np.concatenate([previous[None], data])
        change.add(np.diff(joined, axis=0))
        previous = data[-1]
    return {
        "computed_from_years": [years[0], years[-1]],
        "channels": cfg.channel_names,
        "mean": state.mean.tolist(),
        "std": state.std.tolist(),
        "diff_mean": change.mean.tolist(),
        "diff_std": change.std.tolist(),
        "min": minimum.tolist(),
        "max": maximum.tolist(),
        "note": "diff = x[t + 1 step] - x[t]; useful if a model predicts the change.",
    }


# --------------------------------------------------------------------------- the whole job


def directory_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def prepare(
    cfg: DataConfig,
    open_fn: Callable[[str], xr.Dataset] = open_zarr,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Download every year, then write static fields, climatology, stats and meta.json."""
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    log(f"source: {cfg.source}")
    log(f"cache:  {cfg.cache_dir}")
    ds = open_fn(cfg.source)

    t0 = time.perf_counter()
    years = download_years(ds, cfg, cfg.years, log)
    download_s = time.perf_counter() - t0

    static_path = write_static(ds, cfg)
    log(f"static fields -> {static_path.name}")
    clim_path = write_climatology(open_fn(cfg.climatology), ds, cfg)
    log(f"climatology   -> {clim_path.name}")
    stats = compute_stats(cfg, cfg.split_years("train"))
    _write_json(cfg.cache_dir / "stats.json", stats)
    log(f"stats (train years {stats['computed_from_years']}) -> stats.json")

    steps = {s: sum(steps_in_year(y, cfg.time_step_hours) for y in cfg.split_years(s))
             for s in SPLITS}
    meta = {
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "channels": [
            {**vars(c), "units": ds[c.variable].attrs.get("units")} for c in cfg.channels
        ],
        "static": [{**vars(s), "units": ds[s.variable].attrs.get("units")} for s in cfg.static],
        "latitude": [float(v) for v in ds[LAT].values],
        "longitude": [float(v) for v in ds[LON].values],
        "latitude_order": "south_to_north" if ds[LAT].values[0] < ds[LAT].values[-1] else
                          "north_to_south",
        "array_axes": "[time, channel, latitude, longitude]",
        "steps_per_split": steps,
        "years": years,
    }
    _write_json(cfg.cache_dir / "meta.json", meta)
    size = directory_size(cfg.cache_dir)
    log(f"cache size: {size / 2**20:.1f} MiB")
    return {
        "cache_dir": str(cfg.cache_dir),
        "cache_bytes": size,
        "years_downloaded": sum(1 for y in years if y["status"] == "downloaded"),
        "years_cached_before": sum(1 for y in years if y["status"] == "cached"),
        "download_seconds": round(download_s, 1),
        "steps_per_split": steps,
        "stats": stats,
    }
