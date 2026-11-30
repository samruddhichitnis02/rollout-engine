"""Rollout config (YAML): model, start times, steps, ensemble, batch size, precision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from rollout_engine.engine.numerics import PRESETS, Numerics, parse_numerics


@dataclass(frozen=True)
class RolloutConfig:
    name: str
    checkpoint: Path
    checkpoint_sha256: str | None  # if set, the run refuses a different checkpoint file
    data_config: Path
    split: str
    first_start: str | None  # e.g. "2020-01-01T00"; None = first time in the split
    last_start: str | None  # None = latest start that still has truth for every step
    start_stride_hours: int
    steps: int
    ensemble_size: int
    perturbation_scale: float  # std of Gaussian noise added to each member, normalized units
    seed: int
    starts_per_batch: int  # rollouts per batch = starts_per_batch * ensemble_size
    precision: str  # name of the numerics setting (see engine/numerics.py)
    deterministic: bool
    baselines: bool  # also score persistence and climatology
    log_step: int = 3  # logs/stepN/ folder for runs of this config (Step 5 rungs use 5)
    numerics: Numerics = PRESETS["fp32"]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["checkpoint"] = str(self.checkpoint)
        out["data_config"] = str(self.data_config)
        out["numerics"] = self.numerics.to_dict()
        return out


def parse_rollout_config(raw: dict[str, Any]) -> RolloutConfig:
    starts = raw["starts"]
    ensemble = raw.get("ensemble", {})
    numerics = parse_numerics(raw["precision"])
    cfg = RolloutConfig(
        name=str(raw["name"]),
        checkpoint=Path(raw["checkpoint"]),
        checkpoint_sha256=raw.get("checkpoint_sha256"),
        data_config=Path(raw["data_config"]),
        split=str(starts["split"]),
        first_start=starts.get("first"),
        last_start=starts.get("last"),
        start_stride_hours=int(starts["stride_hours"]),
        steps=int(raw["steps"]),
        ensemble_size=int(ensemble.get("size", 1)),
        perturbation_scale=float(ensemble.get("perturbation_scale", 0.0)),
        seed=int(ensemble.get("seed", 0)),
        starts_per_batch=int(raw["starts_per_batch"]),
        precision=numerics.name,
        deterministic=bool(raw.get("deterministic", False)),
        baselines=bool(raw.get("baselines", True)),
        log_step=int(raw.get("step", 3)),
        numerics=numerics,
    )
    if cfg.steps < 1 or cfg.ensemble_size < 1 or cfg.starts_per_batch < 1:
        raise ValueError("steps, ensemble size and starts_per_batch must be >= 1")
    if cfg.ensemble_size > 1 and cfg.perturbation_scale <= 0:
        raise ValueError("an ensemble needs perturbation_scale > 0")
    return cfg


def load_rollout_config(path: Path) -> RolloutConfig:
    with path.open(encoding="utf-8") as f:
        return parse_rollout_config(yaml.safe_load(f))
