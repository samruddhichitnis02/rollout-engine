"""`rollout-engine gif`: animated truth / forecast / error for one rollout (logged as Step 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.commands import enable_determinism
from rollout_engine.engine.config import load_rollout_config
from rollout_engine.engine.rollout import load_rollout_data
from rollout_engine.models import load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.training import sha256
from rollout_engine.viz import rollout_frames, save_gif


def cmd_gif(config_path: Path, start: str, channels: list[str], device_name: str) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    cfg = load_rollout_config(path)
    if cfg.deterministic:
        enable_determinism()
    settings = {
        "rollout_config": str(path),
        "start": start,
        "channels": channels,
        "steps": cfg.steps,
        "precision": cfg.precision,
    }
    with start_run(3, "rollout_gif", config=settings) as run:
        device = torch.device(device_name)
        checkpoint = cfg.checkpoint if cfg.checkpoint.is_absolute() else root / cfg.checkpoint
        digest = sha256(checkpoint)
        if cfg.checkpoint_sha256 and digest != cfg.checkpoint_sha256:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, _ = load_checkpoint(checkpoint)
        _, data_cfg = resolve_config(cfg.data_config)
        cache = Era5Cache.open(data_cfg.cache_dir)
        data = load_rollout_data(cache, cfg.split)
        matches = np.nonzero(data.times == np.datetime64(start, "ns"))[0]
        if len(matches) == 0 or matches[0] + cfg.steps >= len(data.times):
            raise ValueError(f"start {start} is not a valid start time in split {cfg.split}")
        mean = torch.tensor(cache.stats["mean"])
        frames = rollout_frames(
            model, data, int(matches[0]), cfg.steps, channels, mean, cfg.precision, device
        )
        units = {c["short"]: c.get("units") for c in cache.meta["channels"]}
        title = f"10-day forecast from {start.replace('T', ' ')} UTC ({cfg.precision.upper()})"
        gif = save_gif(
            frames,
            run.results_dir / "rollout.gif",
            units,
            data.step_hours,
            cache.latitude,
            cache.longitude,
            title,
        )
        run.outputs.append(run.rel(gif))
        rows = [
            {"lead_hours": i * data.step_hours, "valid_time": str(frames.times[i])}
            | {f"rmse_{c}": float(frames.rmse[i, k]) for k, c in enumerate(channels)}
            for i in range(len(frames.times))
        ]
        run.save_csv("frame_rmse", rows)
        last = rows[-1]
        run.summary = (
            f"GIF of one {cfg.precision} rollout from {start} ({len(rows)} frames, "
            f"{gif.stat().st_size / 2**20:.1f} MiB); RMSE at +{last['lead_hours']} h: "
            + ", ".join(f"{c} {last[f'rmse_{c}']:.2f}" for c in channels)
        )
        print(run.summary)
    return 0
