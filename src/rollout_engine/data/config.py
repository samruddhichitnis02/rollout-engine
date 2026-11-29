"""Data config: which dataset, which channels, which years go to train / val / test."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ChannelSpec:
    """One field of the dataset, optionally at one pressure level (hPa)."""

    short: str
    variable: str
    level: int | None = None


@dataclass(frozen=True)
class DataConfig:
    name: str
    source: str
    climatology: str
    cache_dir: Path
    time_step_hours: int
    channels: tuple[ChannelSpec, ...]
    static: tuple[ChannelSpec, ...]
    splits: dict[str, tuple[int, int]]

    def split_years(self, split: str) -> list[int]:
        first, last = self.splits[split]
        return list(range(first, last + 1))

    @property
    def years(self) -> list[int]:
        return sorted(y for s in SPLITS for y in self.split_years(s))

    @property
    def channel_names(self) -> list[str]:
        return [c.short for c in self.channels]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "climatology": self.climatology,
            "cache_dir": str(self.cache_dir),
            "time_step_hours": self.time_step_hours,
            "channels": [vars(c) for c in self.channels],
            "static": [vars(c) for c in self.static],
            "splits": {k: list(v) for k, v in self.splits.items()},
        }


def _specs(items: list[dict[str, Any]]) -> tuple[ChannelSpec, ...]:
    return tuple(
        ChannelSpec(short=str(i["short"]), variable=str(i["variable"]), level=i.get("level"))
        for i in items
    )


def parse_data_config(raw: dict[str, Any]) -> DataConfig:
    splits: dict[str, tuple[int, int]] = {}
    for name in SPLITS:
        if name not in raw["splits"]:
            raise ValueError(f"config is missing split {name!r}")
        first, last = (int(y) for y in raw["splits"][name])
        if first > last:
            raise ValueError(f"split {name!r}: first year {first} is after last year {last}")
        splits[name] = (first, last)
    years = [y for lo, hi in splits.values() for y in range(lo, hi + 1)]
    if len(years) != len(set(years)):
        raise ValueError("train / val / test years overlap")

    cache_dir = os.environ.get("ROLLOUT_ENGINE_DATA_DIR") or str(raw["cache_dir"])
    cfg = DataConfig(
        name=str(raw["name"]),
        source=str(raw["source"]),
        climatology=str(raw["climatology"]),
        cache_dir=Path(cache_dir).expanduser(),
        time_step_hours=int(raw["time_step_hours"]),
        channels=_specs(raw["channels"]),
        static=_specs(raw.get("static", [])),
        splits=splits,
    )
    if 24 % cfg.time_step_hours != 0:
        raise ValueError("time_step_hours must divide 24")
    if len(set(cfg.channel_names)) != len(cfg.channel_names):
        raise ValueError("channel short names must be unique")
    return cfg


def load_data_config(path: Path) -> DataConfig:
    with path.open(encoding="utf-8") as f:
        return parse_data_config(yaml.safe_load(f))
