"""`rollout-engine bench`: Step 4 performance measurement (+ one row in the ladder table)."""

from __future__ import annotations

from pathlib import Path

import torch

from rollout_engine.bench.rollout_bench import (
    append_ladder_row,
    load_bench_config,
    measure_rollout_loop,
    measure_scored,
)
from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.commands import enable_determinism
from rollout_engine.engine.rollout import load_rollout_data
from rollout_engine.hardware import gpu_identity, gpu_state, power_cap_warning
from rollout_engine.models import load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.training import sha256


def _range(low: float, high: float, digits: int = 1) -> str:
    return f"{low:.{digits}f}-{high:.{digits}f}"


def cmd_bench(config_path: Path, device_name: str, add_to_ladder: bool) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    cfg = load_bench_config(path)
    if cfg.deterministic:
        enable_determinism()
    with start_run(
        cfg.log_step, f"bench_{cfg.name}", config=cfg.to_dict() | {"config_file": str(path)}
    ) as run:
        device = torch.device(device_name)
        if device.type != "cuda" or not torch.cuda.is_available():
            print("NOTE: not running on a CUDA GPU; numbers are not GPU measurements.")
        checkpoint = cfg.checkpoint if cfg.checkpoint.is_absolute() else root / cfg.checkpoint
        digest = sha256(checkpoint)
        if cfg.checkpoint_sha256 and digest != cfg.checkpoint_sha256:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, _ = load_checkpoint(checkpoint)
        model.to(device).eval()
        _, data_cfg = resolve_config(cfg.data_config)
        data = load_rollout_data(Era5Cache.open(data_cfg.cache_dir), "test")
        gpu = gpu_identity()
        gpu_name = gpu.get("name") if device.type == "cuda" else f"{device.type} (not a GPU)"
        print(
            f"{cfg.label} on {gpu_name}; precision {cfg.precision}, "
            f"deterministic {cfg.deterministic}, {cfg.steps} steps per rollout"
        )
        state_before = gpu_state()
        power_warning = power_cap_warning(state_before)
        if power_warning:
            print(power_warning)

        print(f"\n[1/3] throughput: batch {cfg.batch_size}, {cfg.repeats} timed repeats ...")
        throughput = measure_rollout_loop(model, data.series, cfg.batch_size, cfg, device)
        print(
            f"      {throughput['model_steps_per_s']:.0f} model steps/s "
            f"(range {throughput['model_steps_per_s_min']:.0f}-"
            f"{throughput['model_steps_per_s_max']:.0f}), "
            f"{throughput['rollouts_per_s']:.2f} rollouts/s, "
            f"peak mem {throughput.get('peak_mem_gib', float('nan')):.2f} GiB, "
            f"GPU util {throughput.get('gpu_util_mean_pct')} %"
        )

        print("[2/3] latency: batch 1 ...")
        latency = measure_rollout_loop(model, data.series, 1, cfg, device)
        lat_ms = [1000 * latency[f"rollout_batch_s_{k}"] for k in ("median", "min", "max")]
        print(
            f"      one {cfg.steps}-step rollout: {lat_ms[0]:.1f} ms "
            f"(range {_range(lat_ms[1], lat_ms[2])} ms), {latency['ms_per_step']:.2f} ms per "
            f"step, GPU util {latency.get('gpu_util_mean_pct')} %"
        )

        print(f"[3/3] scored job: {cfg.scored_starts} starts x {cfg.scored_members} members ...")
        scored = measure_scored(model, data, cfg, device)
        print(
            f"      {scored['rollouts_per_s']:.2f} rollouts/s end to end "
            f"({scored['model_steps_per_s']:.0f} model steps/s)"
        )
        state_after = gpu_state()

        result = {
            "label": cfg.label,
            "result_type": "Measured" if device.type == "cuda" else "CPU test",
            "gpu": gpu_name,
            "gpu_uuid": gpu.get("uuid"),
            "checkpoint_sha256": digest,
            "throughput": throughput,
            "latency_batch1": latency,
            "scored_job": scored,
            "gpu_state_before": state_before,
            "gpu_state_after": state_after,
            "power_cap_warning": power_warning,
        }
        run.save_json("bench", result)
        print(f"\nGPU state before: {state_before}\nGPU state after:  {state_after}")

        if add_to_ladder:
            row = {
                "label": cfg.label,
                "change": cfg.change,
                "result_type": result["result_type"],
                "gpu": gpu_name,
                "precision": cfg.precision,
                "batch": cfg.batch_size,
                "model_steps_per_s": round(throughput["model_steps_per_s"], 1),
                "model_steps_per_s_range": _range(
                    throughput["model_steps_per_s_min"], throughput["model_steps_per_s_max"]
                ),
                "rollouts_per_s": round(throughput["rollouts_per_s"], 3),
                "latency_b1_ms": round(1000 * latency["rollout_batch_s_median"], 1),
                "latency_b1_ms_range": _range(
                    1000 * latency["rollout_batch_s_min"], 1000 * latency["rollout_batch_s_max"]
                ),
                "scored_rollouts_per_s": round(scored["rollouts_per_s"], 3),
                "peak_mem_gib": round(throughput.get("peak_mem_gib", float("nan")), 3),
                "gpu_util_pct": throughput.get("gpu_util_mean_pct"),
                "power_limit_w": (
                    state_before[0].get("enforced.power.limit") if state_before else None
                ),
                "accuracy_vs_reference": cfg.accuracy_text(run.root),
                "why": cfg.why,
                "run_id": run.run_id,
                "log": run.rel(run.log_path),
            }
            ladder, number = append_ladder_row(run.root, row)
            run.outputs.append(run.rel(ladder))
            print(f"added row {number} to {run.rel(ladder)}")

        run.summary = (
            f"{cfg.label} on {gpu_name}: {throughput['model_steps_per_s']:.0f} model steps/s at "
            f"batch {cfg.batch_size} ({throughput['rollouts_per_s']:.2f} rollouts/s), batch-1 "
            f"rollout {1000 * latency['rollout_batch_s_median']:.0f} ms, scored job "
            f"{scored['rollouts_per_s']:.2f} rollouts/s, peak mem "
            f"{throughput.get('peak_mem_gib', float('nan')):.2f} GiB, GPU util "
            f"{throughput.get('gpu_util_mean_pct')} %"
        )
        print("\n" + run.summary)
    return 0
