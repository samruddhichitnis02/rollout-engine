"""Step 5 commands: `rollout-engine sweep` (batch-size sweep) and `rollout-engine gate`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from rollout_engine.bench.sweep import (
    choose_batch,
    load_sweep_config,
    plot_sweep,
    run_job_sweep,
    run_sweep,
)
from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.commands import REFERENCE_DIR, enable_determinism
from rollout_engine.engine.gate import evaluate_gate, gate_text, load_gate_limits
from rollout_engine.engine.rollout import load_rollout_data
from rollout_engine.engine.shards import read_scores, records
from rollout_engine.hardware import gpu_identity, gpu_state, power_cap_warning
from rollout_engine.models import load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.training import sha256

POINT_COLUMNS = (
    "batch",
    "starts_per_batch",
    "status",
    "model_steps_per_s",
    "model_steps_per_s_min",
    "model_steps_per_s_max",
    "rollouts_per_s",
    "ms_per_step",
    "seconds_median",
    "peak_mem_gib",
    "gpu_util_mean_pct",
)


def _in_repo(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def _table(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: p.get(k) for k in POINT_COLUMNS} for p in points]


def cmd_sweep(config_path: Path, device_name: str) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    cfg, settings = load_sweep_config(path)
    if cfg.deterministic:
        enable_determinism()
    config = cfg.to_dict() | {"sweep": settings.__dict__, "config_file": str(path)}
    with start_run(5, f"sweep_{cfg.name}", config=config) as run:
        device = torch.device(device_name)
        checkpoint = _in_repo(root, cfg.checkpoint)
        digest = sha256(checkpoint)
        if cfg.checkpoint_sha256 and digest != cfg.checkpoint_sha256:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, _ = load_checkpoint(checkpoint)
        model.to(device).eval()
        _, data_cfg = resolve_config(cfg.data_config)
        data = load_rollout_data(Era5Cache.open(data_cfg.cache_dir), "test")
        gpu_name = gpu_identity().get("name") if device.type == "cuda" else device.type
        print(
            f"batch sweep on {gpu_name}: precision {cfg.precision}, {cfg.steps} steps per "
            f"rollout, {cfg.warmup} warmup + {cfg.repeats} timed repeats per batch size"
        )
        state_before = gpu_state()
        power_warning = power_cap_warning(state_before)
        if power_warning:
            print(power_warning)

        print("\n[1/2] model only (data already on the GPU):")
        points = run_sweep(model, data.series, cfg, settings, device)
        model_choice = choose_batch(points, settings.knee_fraction)
        job_points: list[dict[str, Any]] = []
        if settings.job_max_starts_per_batch:
            print(
                f"\n[2/2] whole job ({cfg.scored_starts} starts x {cfg.scored_members} members, "
                "copy + rollout + scoring):"
            )
            largest = max(p["batch"] for p in points if p["status"] == "ok")
            job_points = run_job_sweep(model, data, cfg, settings, largest, device)
        choice = choose_batch(job_points, settings.knee_fraction) if job_points else model_choice
        chosen_on = "whole job" if job_points else "model only"

        result_type = "Measured" if device.type == "cuda" else "CPU test"
        run.save_json(
            "sweep",
            {
                "result_type": result_type,
                "gpu": gpu_name,
                "checkpoint_sha256": digest,
                "chosen_on": chosen_on,
                "choice": choice,
                "model_only_choice": model_choice,
                "gpu_state_before": state_before,
                "gpu_state_after": gpu_state(),
                "power_cap_warning": power_warning,
                "points": points,
                "job_points": job_points,
            },
        )
        run.save_csv("sweep_points", _table(points))
        if job_points:
            run.save_csv("job_sweep_points", _table(job_points))
        run.save_figure(
            "batch_sweep",
            plot_sweep(
                points,
                job_points,
                choice,
                f"{result_type}: batch sweep, {cfg.precision}, {gpu_name}",
            ),
        )
        run.summary = (
            f"batch sweep ({cfg.precision}) on {gpu_name}: model only best "
            f"{model_choice['best_model_steps_per_s']:.0f} steps/s at batch "
            f"{model_choice['best_batch']} (knee batch {model_choice['chosen_batch']}); "
            f"chosen on {chosen_on}: batch {choice['chosen_batch']} "
            f"({choice['chosen_model_steps_per_s']:.0f} steps/s, >= "
            f"{100 * settings.knee_fraction:.0f} % of best {choice['best_model_steps_per_s']:.0f})"
        )
        print("\n" + run.summary)
    return 0


def _reference_run(root: Path, name: str) -> Path:
    with (root / REFERENCE_DIR / name / "reference.json").open(encoding="utf-8") as f:
        info = json.load(f)
    return root / Path(info["shards"]).parent


def cmd_gate(candidate: Path, reference: Path | None, gate_config: Path) -> int:
    root = find_repo_root()
    cand_dir = _in_repo(root, candidate)
    ref_dir = (
        _in_repo(root, reference) if reference else _reference_run(root, "reference_fp32_ens5")
    )
    limits = load_gate_limits(_in_repo(root, gate_config))
    settings = {
        "candidate": str(candidate),
        "reference": str(ref_dir.relative_to(root)),
        "limits": limits.to_dict(),
    }
    with start_run(5, "gate", config=settings) as run:
        result, diff = evaluate_gate(
            read_scores(ref_dir / "shards"), read_scores(cand_dir / "shards"), limits
        )
        result["text"] = gate_text(result)
        result |= {"candidate": run.rel(cand_dir), "reference": run.rel(ref_dir)}
        run.save_json("gate", result)
        if not diff.empty:
            run.save_csv("headline_diff", records(diff))
        print(json.dumps(result, indent=2, default=str))
        run.summary = f"{cand_dir.name} vs reference: {result['text']}"
        print("\n" + run.summary)
    return 0 if result["passed"] else 3
