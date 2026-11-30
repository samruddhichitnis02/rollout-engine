"""Batched autoregressive rollouts, scored step by step (full forecasts are never stored).

For each batch of start times:
  1. take the true state at each start time (normalized),
  2. make `ensemble_size` copies; with >1 member, add small Gaussian noise to each copy,
  3. repeat `steps` times: state = model(state)   <- only the model's own output is fed back,
  4. after every step, score the ensemble mean against the truth at that time
     (and optionally the persistence and climatology baselines), then drop the forecast.

Noise for a start time comes from its own random stream (seed, start index), so the
numbers do not depend on batch size or on how start times are split across workers.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rollout_engine.data.dataset import Era5Cache, day_of_year_and_slot
from rollout_engine.engine.config import RolloutConfig
from rollout_engine.engine.numerics import Stepper
from rollout_engine.models import StepModel
from rollout_engine.scoring import latitude_weights, weighted_acc, weighted_mse


@dataclass
class RolloutData:
    series: torch.Tensor  # (T, C, H, W) normalized, on CPU
    times: np.ndarray  # (T,) datetime64[ns]
    climatology: torch.Tensor  # (366, slots, C, H, W) normalized
    w_lat: torch.Tensor  # (H,)
    std: torch.Tensor  # (C,) physical std, to convert normalized errors back to units
    channels: list[str]
    step_hours: int


def load_rollout_data(cache: Era5Cache, split: str) -> RolloutData:
    series, times = cache.load_split(split, normalized=True)
    mean = torch.tensor(cache.stats["mean"]).view(1, 1, -1, 1, 1)
    std = torch.tensor(cache.stats["std"])
    clim = (torch.from_numpy(cache.climatology().values) - mean) / std.view(1, 1, -1, 1, 1)
    return RolloutData(
        series,
        times,
        clim.float(),
        latitude_weights(cache.latitude),
        std,
        cache.channels,
        cache.config.time_step_hours,
    )


def select_starts(
    times: np.ndarray,
    first: str | None,
    last: str | None,
    stride_hours: int,
    steps: int,
    step_hours: int,
) -> np.ndarray:
    """Indices of start times: every `stride_hours` from `first`, keeping only starts
    whose whole forecast (start + steps) has truth inside the data."""
    if stride_hours % step_hours:
        raise ValueError("start stride must be a multiple of the time step")
    begin = 0 if first is None else int(np.searchsorted(times, np.datetime64(first, "ns")))
    if begin >= len(times) or (first is not None and times[begin] != np.datetime64(first, "ns")):
        raise ValueError(f"first start {first} is not a time in the data")
    starts = np.arange(begin, len(times) - steps, stride_hours // step_hours)
    if last is not None:
        starts = starts[times[starts] <= np.datetime64(last, "ns")]
    if len(starts) == 0:
        raise ValueError("no start times left; check first/last/steps")
    return starts


def member_noise(seed: int, start_index: int, members: int, shape: tuple[int, ...]) -> torch.Tensor:
    """Gaussian noise for all members of one start time, from that start's own stream."""
    generator = torch.Generator().manual_seed(seed * 1_000_003 + int(start_index))
    return torch.randn((members, *shape), generator=generator)


class RolloutEngine:
    def __init__(
        self, model: StepModel, data: RolloutData, cfg: RolloutConfig, device: torch.device
    ) -> None:
        self.model = model.to(device).eval()
        self.stepper = Stepper(self.model, cfg.numerics, device)
        self.data = data
        self.cfg = cfg
        self.device = device
        self.w_lat = data.w_lat.to(device)
        self.var_scale = (data.std**2).to(device)  # normalized MSE * std^2 = physical MSE

    def batches(self, starts: np.ndarray) -> Iterator[np.ndarray]:
        for i in range(0, len(starts), self.cfg.starts_per_batch):
            yield starts[i : i + self.cfg.starts_per_batch]

    def _clim(self, index: np.ndarray) -> torch.Tensor:
        day, slot = day_of_year_and_slot(self.data.times[index], self.data.step_hours)
        clim = self.data.climatology[torch.from_numpy(day - 1), torch.from_numpy(slot)]
        return clim.to(self.device)

    @torch.no_grad()
    def run_batch(self, starts: np.ndarray) -> dict[str, Any]:
        """Roll out one batch of start times; return score rows as columns (for Parquet)."""
        cfg, data = self.cfg, self.data
        n_starts, members = len(starts), cfg.ensemble_size
        x0 = data.series[torch.from_numpy(starts)]  # (B, C, H, W)
        shape = tuple(x0.shape[1:])
        if members > 1:
            noise = torch.stack([member_noise(cfg.seed, s, members, shape) for s in starts])
            ensemble = x0[:, None] + cfg.perturbation_scale * noise
        else:
            ensemble = x0[:, None]
        state = self.stepper.prepare(ensemble.reshape(n_starts * members, *shape).to(self.device))
        x0_dev = x0.to(self.device)

        columns: dict[str, list[Any]] = {
            k: []
            for k in (
                "forecast",
                "init_time",
                "lead_step",
                "lead_hours",
                "channel",
                "mse",
                "acc",
                "ens_var",
                "members",
            )
        }

        def add(
            name: str,
            lead: int,
            mse: torch.Tensor,
            acc: torch.Tensor | None,
            var: torch.Tensor | None,
            n_members: int,
        ) -> None:
            mse_np = (mse * self.var_scale).double().cpu().numpy()  # physical units
            acc_np = acc.double().cpu().numpy() if acc is not None else None
            var_np = (var * self.var_scale).double().cpu().numpy() if var is not None else None
            for b, start in enumerate(starts):
                for c, channel in enumerate(data.channels):
                    columns["forecast"].append(name)
                    columns["init_time"].append(data.times[start])
                    columns["lead_step"].append(lead)
                    columns["lead_hours"].append(lead * data.step_hours)
                    columns["channel"].append(channel)
                    columns["mse"].append(mse_np[b, c])
                    columns["acc"].append(acc_np[b, c] if acc_np is not None else np.nan)
                    columns["ens_var"].append(var_np[b, c] if var_np is not None else np.nan)
                    columns["members"].append(n_members)

        for lead in range(1, cfg.steps + 1):
            state = self.stepper.step(state)  # stays in its stored format (see numerics.py)
            truth = data.series[torch.from_numpy(starts + lead)].to(self.device)
            clim = self._clim(starts + lead)
            ens = state.float().view(n_starts, members, *shape)
            ens_mean = ens.mean(dim=1)
            var = None
            if members > 1:
                var = (ens.var(dim=1, correction=1) * self.w_lat.view(1, 1, -1, 1)).mean(
                    dim=(-2, -1)
                )
            add(
                "model",
                lead,
                weighted_mse(ens_mean, truth, self.w_lat),
                weighted_acc(ens_mean, truth, clim, self.w_lat),
                var,
                members,
            )
            if cfg.baselines:
                add(
                    "persistence",
                    lead,
                    weighted_mse(x0_dev, truth, self.w_lat),
                    weighted_acc(x0_dev, truth, clim, self.w_lat),
                    None,
                    1,
                )
                add("climatology", lead, weighted_mse(clim, truth, self.w_lat), None, None, 1)
        return columns
