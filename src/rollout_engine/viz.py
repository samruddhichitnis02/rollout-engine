"""Animated GIF of one rollout: truth vs forecast vs error, frame by frame over the lead time.

Frames are drawn with matplotlib and assembled with Pillow (no ffmpeg needed).
Every number printed on a frame (lead time, RMSE) is computed from the same tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from rollout_engine.engine.numerics import Stepper, parse_numerics
from rollout_engine.engine.rollout import RolloutData
from rollout_engine.models import StepModel
from rollout_engine.scoring import weighted_mse

TEXT, TEXT_MUTED = "#1f1f1f", "#6b6b6b"


@dataclass
class RolloutFrames:
    times: np.ndarray  # (steps + 1,) valid times
    truth: np.ndarray  # (steps + 1, K, H, W) physical units
    forecast: np.ndarray  # (steps + 1, K, H, W); frame 0 = the initial state
    rmse: np.ndarray  # (steps + 1, K) latitude-weighted RMSE, physical units
    channels: list[str]


@torch.no_grad()
def rollout_frames(
    model: StepModel,
    data: RolloutData,
    start: int,
    steps: int,
    channels: list[str],
    mean: torch.Tensor,
    precision: str,
    device: torch.device,
) -> RolloutFrames:
    """One deterministic rollout from `start`; keep the chosen channels at every step."""
    picks = [data.channels.index(c) for c in channels]
    std = data.std.view(-1, 1, 1)
    w_lat = data.w_lat.to(device)
    model = model.to(device).eval()
    stepper = Stepper(model, parse_numerics(precision), device)
    state = stepper.prepare(data.series[start : start + 1].to(device))
    forecasts, truths, errors = [], [], []
    for lead in range(steps + 1):
        if lead > 0:
            state = stepper.step(state)
        truth = data.series[start + lead : start + lead + 1].to(device)
        mse = weighted_mse(state.float(), truth, w_lat)[0].cpu() * data.std**2
        errors.append(mse.sqrt()[picks].numpy())
        forecasts.append((state[0].float().cpu() * std + mean.view(-1, 1, 1))[picks].numpy())
        truths.append((truth[0].cpu() * std + mean.view(-1, 1, 1))[picks].numpy())
    return RolloutFrames(
        data.times[start : start + steps + 1],
        np.stack(truths),
        np.stack(forecasts),
        np.stack(errors),
        channels,
    )


def _frame(
    frames: RolloutFrames,
    i: int,
    units: dict[str, str | None],
    step_hours: int,
    latitude: np.ndarray,
    longitude: np.ndarray,
    title: str,
) -> Image.Image:
    n = len(frames.channels)
    fig = Figure(figsize=(11.5, 2.9 * n + 0.6), dpi=80)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(n, 3, squeeze=False)
    extent = (float(longitude[0]), float(longitude[-1]), float(latitude[0]), float(latitude[-1]))
    origin = "lower" if latitude[0] < latitude[-1] else "upper"
    for k, channel in enumerate(frames.channels):
        low = float(min(frames.truth[:, k].min(), frames.forecast[:, k].min()))
        high = float(max(frames.truth[:, k].max(), frames.forecast[:, k].max()))
        err_lim = float(np.abs(frames.forecast[:, k] - frames.truth[:, k]).max()) or 1.0
        panels = (
            ("ERA5 truth", frames.truth[i, k], "viridis", low, high),
            ("model forecast", frames.forecast[i, k], "viridis", low, high),
            (
                "forecast - truth",
                frames.forecast[i, k] - frames.truth[i, k],
                "RdBu_r",
                -err_lim,
                err_lim,
            ),
        )
        for ax, (name, field, cmap, vmin, vmax) in zip(axes[k], panels, strict=True):
            image = ax.imshow(
                field, origin=origin, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto"
            )
            cbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
            cbar.ax.tick_params(labelsize=7, colors=TEXT_MUTED)
            ax.set_title(f"{channel}: {name}", fontsize=9, color=TEXT, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[k][2].set_xlabel(
            f"RMSE {frames.rmse[i, k]:.2f} {units.get(channel) or ''}", fontsize=9, color=TEXT
        )
    hours = i * step_hours
    when = np.datetime_as_string(frames.times[i], unit="h")
    fig.suptitle(
        f"{title}   lead +{hours} h ({hours / 24:.2f} days), valid {when} UTC",
        fontsize=10,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return Image.fromarray(rgba[..., :3].copy())


def save_gif(
    frames: RolloutFrames,
    path: Path,
    units: dict[str, str | None],
    step_hours: int,
    latitude: np.ndarray,
    longitude: np.ndarray,
    title: str,
    frame_ms: int = 250,
    hold_last_ms: int = 1500,
) -> Path:
    images = [
        _frame(frames, i, units, step_hours, latitude, longitude, title)
        for i in range(len(frames.times))
    ]
    durations = [frame_ms] * (len(images) - 1) + [hold_last_ms]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True
    )
    return path
