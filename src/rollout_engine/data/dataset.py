"""Load the local ERA5 cache as normalized PyTorch tensors.

Typical use::

    cache = Era5Cache.open(cfg.cache_dir)
    train, times = cache.load_split("train", normalized=True)   # (T, C, H, W) tensor
    pairs = NextStepDataset(train)                               # (x[t], x[t+1]) pairs
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from rollout_engine.data.config import DataConfig, parse_data_config
from rollout_engine.data.prepare import steps_in_year, year_paths


class Normalizer:
    """x_norm = (x - mean) / std, per channel. Works on any (..., C, H, W) tensor."""

    def __init__(self, mean: list[float], std: list[float]) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x.device) + self.mean.to(x.device)

    def normalize_(self, x: torch.Tensor) -> torch.Tensor:
        """In place (saves a copy of a large array)."""
        return x.sub_(self.mean.to(x.device)).div_(self.std.to(x.device))


def day_of_year_and_slot(times: np.ndarray, step_hours: int) -> tuple[np.ndarray, np.ndarray]:
    """Day of year (1..366, same convention as pandas / WeatherBench 2) and hour slot index."""
    days = times.astype("datetime64[D]")
    day_of_year = (days - times.astype("datetime64[Y]")).astype(int) + 1
    hour = (times - days).astype("timedelta64[h]").astype(int)
    if np.any(hour % step_hours):
        raise ValueError("times must fall on the time-step grid")
    return day_of_year, hour // step_hours


@dataclass
class Climatology:
    """Typical weather for each day-of-year and hour; needed for anomaly scores (ACC)."""

    values: np.ndarray  # (366, slots_per_day, C, H, W)
    step_hours: int

    def at(self, times: np.ndarray) -> np.ndarray:
        """Climatology for each time stamp -> (N, C, H, W)."""
        day_of_year, slot = day_of_year_and_slot(times, self.step_hours)
        return np.asarray(self.values[day_of_year - 1, slot])


@dataclass
class Era5Cache:
    root: Path
    config: DataConfig
    meta: dict[str, Any]
    stats: dict[str, Any]

    @classmethod
    def open(cls, root: Path) -> Era5Cache:
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))
        config = parse_data_config(meta["config"] | {"cache_dir": str(root)})
        return cls(root=root, config=config, meta=meta, stats=stats)

    @property
    def channels(self) -> list[str]:
        return self.config.channel_names

    @property
    def latitude(self) -> np.ndarray:
        return np.asarray(self.meta["latitude"])

    @property
    def longitude(self) -> np.ndarray:
        return np.asarray(self.meta["longitude"])

    def normalizer(self) -> Normalizer:
        return Normalizer(self.stats["mean"], self.stats["std"])

    def climatology(self) -> Climatology:
        values = np.load(self.root / "climatology.npy", mmap_mode="r")
        return Climatology(np.asarray(values), self.config.time_step_hours)

    def static(self) -> np.ndarray:
        return np.asarray(np.load(self.root / "static.npy"))

    def load_split(
        self, split: str, normalized: bool = True
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Whole split in memory as one (T, C, H, W) float32 tensor, plus time stamps.

        Years in a split are consecutive, so the result is one unbroken 6-hourly series.
        """
        years = self.config.split_years(split)
        step = self.config.time_step_hours
        total = sum(steps_in_year(y, step) for y in years)
        first = np.load(year_paths(self.root, years[0])[0], mmap_mode="r")
        out = np.empty((total, *first.shape[1:]), dtype=np.float32)
        times = np.empty(total, dtype="datetime64[ns]")
        offset = 0
        for year in years:
            data_path, times_path = year_paths(self.root, year)
            data = np.load(data_path, mmap_mode="r")
            out[offset : offset + data.shape[0]] = data
            times[offset : offset + data.shape[0]] = np.load(times_path)
            offset += data.shape[0]
        gaps = np.diff(times).astype("timedelta64[h]").astype(int)
        if not np.all(gaps == step):
            raise ValueError(f"split {split!r} is not a continuous {step}-hour series")
        tensor = torch.from_numpy(out)
        if normalized:
            self.normalizer().normalize_(tensor)
        return tensor, times


class NextStepDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Training pairs: input = state at t, target = state at t + `lead` steps."""

    def __init__(self, series: torch.Tensor, lead: int = 1) -> None:
        if lead < 1:
            raise ValueError("lead must be >= 1")
        if series.shape[0] <= lead:
            raise ValueError("series is too short for this lead")
        self.series = series
        self.lead = lead

    def __len__(self) -> int:
        return self.series.shape[0] - self.lead

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.series[index], self.series[index + self.lead]
