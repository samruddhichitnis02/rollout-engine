"""`rollout-engine rollout` (run + score a rollout config) and `rollout-engine compare`."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import torch

from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.config import load_rollout_config
from rollout_engine.engine.plots import plot_rollout_scores
from rollout_engine.engine.rollout import RolloutEngine, load_rollout_data, select_starts
from rollout_engine.engine.shards import (
    compare_scores,
    read_scores,
    records,
    summarize,
    write_shard,
)
from rollout_engine.models import load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.training import sha256

REFERENCE_DIR = Path("results") / "reference"


def _in_repo(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def enable_determinism() -> None:
    """Ask PyTorch/cuBLAS for deterministic kernels (must run before CUDA starts)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def _rmse(summary: Any, forecast: str, channel: str, lead: int) -> float:
    row = summary[
        (summary["forecast"] == forecast)
        & (summary["channel"] == channel)
        & (summary["lead_step"] == lead)
    ]
    return float(row["rmse"].iloc[0]) if len(row) else float("nan")


def cmd_rollout(config_path: Path, device_name: str, save_reference: bool) -> int:
    root = find_repo_root()
    path = _in_repo(root, config_path) if not config_path.is_file() else config_path
    cfg = load_rollout_config(path)
    if cfg.deterministic:
        enable_determinism()
    with start_run(
        cfg.log_step,
        f"rollout_{cfg.name}",
        config=cfg.to_dict() | {"config_file": str(path)},
        seeds={"perturbation": cfg.seed},
    ) as run:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        checkpoint = _in_repo(root, cfg.checkpoint)
        digest = sha256(checkpoint)
        if cfg.checkpoint_sha256 and digest != cfg.checkpoint_sha256:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, extra = load_checkpoint(checkpoint)
        _, data_cfg = resolve_config(cfg.data_config)
        cache = Era5Cache.open(data_cfg.cache_dir)
        if extra["channels"] != cache.channels:
            raise ValueError(f"model channels {extra['channels']} != data {cache.channels}")
        data = load_rollout_data(cache, cfg.split)
        starts = select_starts(
            data.times,
            cfg.first_start,
            cfg.last_start,
            cfg.start_stride_hours,
            cfg.steps,
            data.step_hours,
        )
        engine = RolloutEngine(model, data, cfg, device)
        n_rollouts = len(starts) * cfg.ensemble_size
        print(
            f"model {checkpoint.name} (sha256 {digest[:16]}...), precision {cfg.precision}, "
            f"deterministic {cfg.deterministic}"
        )
        print(
            f"{len(starts)} starts ({data.times[starts[0]]} .. {data.times[starts[-1]]}) x "
            f"{cfg.ensemble_size} members = {n_rollouts} rollouts x {cfg.steps} steps"
        )

        shards = run.results_dir / "shards"
        t0 = time.perf_counter()
        for i, batch in enumerate(engine.batches(starts)):
            shard = write_shard(shards, i, engine.run_batch(batch))
            run.outputs.append(run.rel(shard))
            done = min((i + 1) * cfg.starts_per_batch, len(starts))
            print(
                f"batch {i}: starts {done}/{len(starts)}  ({time.perf_counter() - t0:.1f} s)",
                flush=True,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0

        summary = summarize(read_scores(shards))
        run.save_csv("summary", records(summary))
        units = {c["short"]: c.get("units") for c in cache.meta["channels"]}
        run.save_figure(
            "scores_vs_lead",
            plot_rollout_scores(
                summary,
                units,
                f"{cfg.name} on {cfg.split} ({len(starts)} starts, "
                f"{cfg.ensemble_size} member(s), {cfg.precision})",
            ),
        )
        info = {
            "config": cfg.name,
            "checkpoint": str(cfg.checkpoint),
            "checkpoint_sha256": digest,
            "starts": len(starts),
            "members": cfg.ensemble_size,
            "steps": cfg.steps,
            "rollouts": n_rollouts,
            "model_steps": n_rollouts * cfg.steps,
            "seconds": round(seconds, 2),
            "precision": cfg.precision,
            "deterministic": cfg.deterministic,
            "shards": run.rel(shards),
            "note": "wall time of the whole scored job; proper speed benchmarks are Step 4",
        }
        run.save_json("rollout_info", info)
        if save_reference:
            ref_dir = run.root / REFERENCE_DIR / cfg.name
            run.save_csv("summary", records(summary), directory=ref_dir)
            run.save_json(
                "reference",
                info | {"run_id": run.run_id, "log": run.rel(run.log_path)},
                directory=ref_dir,
            )
            print(f"saved as the reference: {run.rel(ref_dir)}")

        z = [_rmse(summary, "model", "z500", lead) for lead in (4, 20, 40)]
        run.summary = (
            f"{cfg.name}: {len(starts)} starts x {cfg.ensemble_size} members x {cfg.steps} steps "
            f"({cfg.precision}) in {seconds:.1f} s; model z500 RMSE day 1/5/10 = "
            f"{z[0]:.0f} / {z[1]:.0f} / {z[2]:.0f} m2/s2"
            + ("; saved as reference" if save_reference else "")
        )
        print("\n" + run.summary)
    return 0


def cmd_compare(run_a: Path, run_b: Path) -> int:
    """Compare the score shards of two rollout runs (e.g. a rerun vs the reference)."""
    root = find_repo_root()
    a_dir, b_dir = _in_repo(root, run_a), _in_repo(root, run_b)
    with start_run(3, "compare", config={"a": str(run_a), "b": str(run_b)}) as run:
        result = compare_scores(read_scores(a_dir / "shards"), read_scores(b_dir / "shards"))
        print(result)
        run.save_json("comparison", result | {"a": str(run_a), "b": str(run_b)})
        if not result["same_rows"]:
            run.summary = "different rows: the two runs did not score the same forecasts"
        else:
            run.summary = (
                f"{a_dir.name} vs {b_dir.name}: {result['rows']} rows, bitwise identical "
                f"{result['bitwise_identical']}, max relative MSE diff "
                f"{result['max_relative_mse_diff']:.3g}, max ACC diff "
                f"{result['max_abs_acc_diff']:.3g}"
            )
        print(run.summary)
    return 0
