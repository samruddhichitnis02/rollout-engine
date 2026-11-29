"""`rollout-engine data prepare` and `rollout-engine data check`."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rollout_engine.data.config import SPLITS, DataConfig, load_data_config
from rollout_engine.data.dataset import Era5Cache, NextStepDataset
from rollout_engine.data.plots import plot_fields
from rollout_engine.data.prepare import directory_size, prepare
from rollout_engine.runlog import (
    display_path,
    find_repo_root,
    human_size,
    record_large_file,
    start_run,
)

DEFAULT_DATA_CONFIG = Path("configs/data/era5_64x32.yaml")


def resolve_config(path: Path) -> tuple[Path, DataConfig]:
    """Accept a path relative to the current folder or to the repo root."""
    candidates = [path, find_repo_root() / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate, load_data_config(candidate)
    raise FileNotFoundError(f"data config not found: {path}")


def cmd_data_prepare(config_path: Path) -> int:
    path, cfg = resolve_config(config_path)
    with start_run(1, "data_prepare", config=cfg.to_dict() | {"config_file": str(path)}) as run:
        summary = prepare(cfg)
        # Small copies of the cache's metadata go into git; the big arrays do not.
        for name in ("meta", "stats"):
            data = json.loads((cfg.cache_dir / f"{name}.json").read_text(encoding="utf-8"))
            run.save_json(f"cache_{name}", data)
        run.save_json("prepare_summary", summary)

        where = display_path(cfg.cache_dir)
        first, last = cfg.years[0], cfg.years[-1]
        added = record_large_file(
            run.root,
            where,
            summary["cache_bytes"],
            f"ERA5 {cfg.name} cache: {first}-{last} 6-hourly, {len(cfg.channels)} channels, "
            "static fields, climatology, stats (rebuild: rollout-engine data prepare)",
            date=dt.date.today().isoformat(),
        )
        if added:
            print("Listed the cache in RUN_LOG.md under 'Large files kept out of git'.")
        steps = summary["steps_per_split"]
        run.summary = (
            f"Cached ERA5 {cfg.name} {first}-{last} ({len(cfg.years)} years; "
            f"{summary['years_downloaded']} downloaded, {summary['years_cached_before']} already "
            f"cached) at {where}: {human_size(summary['cache_bytes'])}; steps train "
            f"{steps['train']}, val {steps['val']}, test {steps['test']}"
        )
        print("\n" + run.summary)
    return 0


def _channel_stats(x: torch.Tensor) -> dict[str, list[float]]:
    """Mean/std per channel, one channel at a time (the train split is ~2.3 GB in RAM)."""
    means, stds = [], []
    for c in range(x.shape[1]):
        channel = x[:, c].double()
        means.append(round(float(channel.mean()), 4))
        stds.append(round(float(channel.std(correction=0)), 4))
        del channel
    return {"mean": means, "std": stds}


def cmd_data_check(config_path: Path) -> int:
    path, cfg = resolve_config(config_path)
    with start_run(1, "data_check", config=cfg.to_dict() | {"config_file": str(path)}) as run:
        cache = Era5Cache.open(cfg.cache_dir)
        report: dict[str, Any] = {"channels": cache.channels, "splits": {}}
        print(f"channels: {cache.channels}")
        for split in SPLITS:
            series, times = cache.load_split(split, normalized=True)
            finite = bool(series.isfinite().all())
            stats = _channel_stats(series)
            pairs = NextStepDataset(series)
            x, y = pairs[0]
            info = {
                "years": list(cfg.splits[split]),
                "shape": list(series.shape),
                "dtype": str(series.dtype),
                "first_time": str(times[0]),
                "last_time": str(times[-1]),
                "all_finite": finite,
                "normalized_mean": stats["mean"],
                "normalized_std": stats["std"],
                "pairs": len(pairs),
                "pair_shapes": [list(x.shape), list(y.shape)],
            }
            report["splits"][split] = info
            print(f"\n[{split}] years {info['years']}  shape {info['shape']}  {info['dtype']}")
            print(f"  time {info['first_time']} -> {info['last_time']}, finite: {finite}")
            print(f"  normalized mean per channel: {info['normalized_mean']}")
            print(f"  normalized std  per channel: {info['normalized_std']}")
            print(
                f"  next-step pairs: {len(pairs)}, input {list(x.shape)} -> target {list(y.shape)}"
            )
            if not finite:
                raise ValueError(f"split {split!r} contains NaN or infinite values")
            del series, pairs, x, y

        climatology = cache.climatology()
        static = cache.static()
        size = directory_size(cfg.cache_dir)
        report |= {
            "climatology_shape": list(climatology.values.shape),
            "static_shape": list(static.shape),
            "cache_dir": display_path(cfg.cache_dir),
            "cache_bytes": size,
            "cache_size": human_size(size),
        }
        print(f"\nclimatology {report['climatology_shape']}, static {report['static_shape']}")
        print(f"cache size: {report['cache_size']} at {report['cache_dir']}")
        run.save_json("data_check", report)

        # Picture of the first test time step, in physical units.
        test_raw, test_times = cache.load_split("test", normalized=False)
        units = [c.get("units") for c in cache.meta["channels"]]
        when = np.datetime_as_string(test_times[0], unit="h")
        fig = plot_fields(
            test_raw[0].numpy(),
            cache.channels,
            units,
            cache.latitude,
            cache.longitude,
            f"ERA5 {cfg.name} at {when} (first test step)",
        )
        run.save_figure("first_test_step", fig)

        train = report["splits"]["train"]
        worst_mean = max(abs(v) for v in train["normalized_mean"])
        worst_std = max(abs(v - 1) for v in train["normalized_std"])
        run.summary = (
            f"Loader OK: train {train['shape']}, val {report['splits']['val']['shape']}, "
            f"test {report['splits']['test']['shape']} float32; normalized train mean within "
            f"{worst_mean:.4f} of 0 and std within {worst_std:.4f} of 1; "
            f"cache {report['cache_size']}"
        )
        print("\n" + run.summary)
    return 0
