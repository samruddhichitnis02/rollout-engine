"""Step 5, rung 1: batch-size sweep.

Two sweeps over batch sizes 1, 2, 4, ... until memory runs out or the limit is reached:

1. model only - the rollout loop with data already on the GPU (the model's own speed).
2. whole job  - the real scored job (gather + copy + rollout + scoring per batch), with
                batches of whole ensembles: starts_per_batch = 1, 2, 4, ... x members.

The batch is chosen on the WHOLE JOB: per-batch work outside the model (copies, scoring,
Python) makes small batches slower end to end even when the model alone is not.
The chosen batch is not hard-coded: it is the smallest batch reaching `knee_fraction`
(e.g. 95 %) of the best measured speed, so a bigger GPU gets a bigger batch by the same rule.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import yaml
from matplotlib.figure import Figure

from rollout_engine.bench.plots import BAR_COLOR, TEXT, TEXT_MUTED, _style
from rollout_engine.bench.rollout_bench import (
    BenchConfig,
    measure_rollout_loop,
    measure_scored,
    parse_bench_config,
)
from rollout_engine.engine.rollout import RolloutData
from rollout_engine.models import StepModel

JOB_COLOR = "#f47230"  # second series of the validated palette (orange)


@dataclass(frozen=True)
class SweepSettings:
    min_batch: int
    max_batch: int
    memory_limit_fraction: float  # stop before the next batch would pass this share of memory
    knee_fraction: float  # chosen batch = smallest batch reaching this share of the best
    job_max_starts_per_batch: int = 0  # whole-job sweep: starts per batch 1, 2, 4, ... (0 = off)


def parse_sweep(raw: dict[str, Any]) -> tuple[BenchConfig, SweepSettings]:
    sweep = raw["sweep"]
    settings = SweepSettings(
        min_batch=int(sweep.get("min_batch", 1)),
        max_batch=int(sweep["max_batch"]),
        memory_limit_fraction=float(sweep.get("memory_limit_fraction", 0.9)),
        knee_fraction=float(sweep.get("knee_fraction", 0.95)),
        job_max_starts_per_batch=int(sweep.get("job_max_starts_per_batch", 0)),
    )
    if not 1 <= settings.min_batch <= settings.max_batch:
        raise ValueError("need 1 <= min_batch <= max_batch")
    if not 0 < settings.knee_fraction <= 1 or not 0 < settings.memory_limit_fraction <= 1:
        raise ValueError("knee_fraction and memory_limit_fraction must be in (0, 1]")
    if settings.job_max_starts_per_batch < 0:
        raise ValueError("job_max_starts_per_batch must be >= 0")
    bench = parse_bench_config(raw | {"batch_size": settings.min_batch})
    return bench, settings


def load_sweep_config(path: Path) -> tuple[BenchConfig, SweepSettings]:
    with path.open(encoding="utf-8") as f:
        return parse_sweep(yaml.safe_load(f))


def doubling(low: int, high: int) -> list[int]:
    """low, 2*low, 4*low, ... up to high."""
    out, b = [], low
    while b <= high:
        out.append(b)
        b *= 2
    return out


def batch_sizes(settings: SweepSettings) -> list[int]:
    """min_batch, 2*min_batch, 4*min_batch, ... up to max_batch."""
    return doubling(settings.min_batch, settings.max_batch)


def choose_batch(points: list[dict[str, Any]], knee_fraction: float) -> dict[str, Any]:
    """Smallest measured batch whose model_steps_per_s is >= knee_fraction x the best one."""
    ok = [p for p in points if p["status"] == "ok"]
    if not ok:
        raise ValueError("no batch size ran successfully")
    best = max(ok, key=lambda p: p["model_steps_per_s"])
    target = knee_fraction * best["model_steps_per_s"]
    chosen = min((p for p in ok if p["model_steps_per_s"] >= target), key=lambda p: p["batch"])
    out = {
        "chosen_batch": chosen["batch"],
        "chosen_model_steps_per_s": chosen["model_steps_per_s"],
        "best_batch": best["batch"],
        "best_model_steps_per_s": best["model_steps_per_s"],
        "knee_fraction": knee_fraction,
        "best_is_largest_tested": best["batch"] == max(p["batch"] for p in ok),
    }
    if "starts_per_batch" in chosen:
        out["chosen_starts_per_batch"] = chosen["starts_per_batch"]
    return out


def run_sweep(
    model: StepModel,
    series: torch.Tensor,
    cfg: BenchConfig,
    settings: SweepSettings,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Model-only sweep: the rollout loop at batch 1, 2, 4, ... (data already on the GPU)."""
    total = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    limit = settings.memory_limit_fraction * total
    points: list[dict[str, Any]] = []
    for batch in batch_sizes(settings):
        if points and total and points[-1]["status"] == "ok":
            # Activations grow ~linearly with batch: predict the next peak from the last one.
            last = points[-1]
            predicted = last["peak_reserved_gib"] * 2**30 * batch / last["batch"]
            if predicted > limit:
                points.append(
                    {
                        "batch": batch,
                        "status": "skipped: predicted memory over limit",
                        "predicted_gib": predicted / 2**30,
                    }
                )
                print(f"  batch {batch:>5}: skipped (predicted {predicted / 2**30:.2f} GiB)")
                break
        try:
            out = measure_rollout_loop(model, series, batch, replace(cfg, batch_size=batch), device)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            points.append({"batch": batch, "status": "out of memory"})
            print(f"  batch {batch:>5}: out of memory")
            break
        out["status"] = "ok"
        out["memory_total_gib"] = total / 2**30 if total else None
        points.append(out)
        print(
            f"  batch {batch:>5}: {out['model_steps_per_s']:8.0f} steps/s "
            f"({out['model_steps_per_s_min']:.0f}-{out['model_steps_per_s_max']:.0f}), "
            f"{out['ms_per_step']:7.2f} ms per batch step, "
            f"peak {out.get('peak_mem_gib', float('nan')):.2f} GiB, "
            f"util {out.get('gpu_util_mean_pct')} %",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return points


def run_job_sweep(
    model: StepModel,
    data: RolloutData,
    cfg: BenchConfig,
    settings: SweepSettings,
    max_batch: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Whole-job sweep: the real scored job at starts_per_batch = 1, 2, 4, ...

    batch = starts_per_batch x members; stops at `max_batch` (largest batch that fit in
    the model-only sweep) or when one batch would hold every start.
    """
    points: list[dict[str, Any]] = []
    for spb in doubling(1, settings.job_max_starts_per_batch):
        batch = spb * cfg.scored_members
        if batch > max_batch or spb > cfg.scored_starts:
            break
        try:
            out = measure_scored(model, data, replace(cfg, scored_starts_per_batch=spb), device)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            points.append({"batch": batch, "starts_per_batch": spb, "status": "out of memory"})
            print(f"  batch {batch:>5}: out of memory")
            break
        out |= {"batch": batch, "starts_per_batch": spb, "status": "ok"}
        points.append(out)
        print(
            f"  batch {batch:>5} ({spb:>3} starts x {cfg.scored_members}): "
            f"{out['model_steps_per_s']:8.0f} steps/s end to end "
            f"({out['seconds_min']:.2f}-{out['seconds_max']:.2f} s per job)",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return points


def plot_sweep(
    points: list[dict[str, Any]],
    job_points: list[dict[str, Any]],
    choice: dict[str, Any],
    title: str,
) -> Figure:
    """Left: steps/s vs batch, model only and whole job. Right: peak memory vs batch."""
    ok = [p for p in points if p["status"] == "ok"]
    job = [p for p in job_points if p["status"] == "ok"]
    fig = Figure(figsize=(11, 4.2))
    ax_t, ax_m = fig.subplots(1, 2)

    xs = [p["batch"] for p in ok]
    ys = [p["model_steps_per_s"] for p in ok]
    lo = [p["model_steps_per_s"] - p["model_steps_per_s_min"] for p in ok]
    hi = [p["model_steps_per_s_max"] - p["model_steps_per_s"] for p in ok]
    ax_t.errorbar(xs, ys, yerr=[lo, hi], color=BAR_COLOR, marker="o", ms=4, lw=1.8, capsize=2)
    ax_t.annotate(
        "model only",
        xy=(xs[-1], ys[-1]),
        xytext=(4, 8),
        textcoords="offset points",
        fontsize=9,
        color=BAR_COLOR,
    )
    if job:
        jx = [p["batch"] for p in job]
        jy = [p["model_steps_per_s"] for p in job]
        ax_t.plot(jx, jy, color=JOB_COLOR, marker="s", ms=4, lw=1.8)
        ax_t.annotate(
            "whole job",
            xy=(jx[-1], jy[-1]),
            xytext=(4, -14),
            textcoords="offset points",
            fontsize=9,
            color=JOB_COLOR,
        )
    ax_t.axhline(
        choice["best_model_steps_per_s"] * choice["knee_fraction"],
        color=TEXT_MUTED,
        lw=0.8,
        ls="--",
    )
    ax_t.annotate(
        f"chosen: batch {choice['chosen_batch']}\n{choice['chosen_model_steps_per_s']:.0f} steps/s",
        xy=(choice["chosen_batch"], choice["chosen_model_steps_per_s"]),
        xytext=(0.04, 0.2),
        textcoords="axes fraction",
        fontsize=9,
        color=TEXT,
        va="top",
        arrowprops={"arrowstyle": "->", "color": TEXT_MUTED, "lw": 0.8},
    )
    ax_t.set_title("Model steps per second (higher is better)", fontsize=10, color=TEXT, loc="left")

    mem = [p.get("peak_mem_gib", 0.0) for p in ok]
    ax_m.plot(xs, mem, color=BAR_COLOR, marker="o", ms=4, lw=1.8)
    total = ok[-1].get("memory_total_gib")
    if total:
        ax_m.axhline(total, color=TEXT_MUTED, lw=0.8, ls="--")
        ax_m.annotate(
            f"GPU memory {total:.1f} GiB",
            xy=(xs[0], total),
            xytext=(0, -12),
            textcoords="offset points",
            fontsize=8,
            color=TEXT_MUTED,
        )
    ax_m.set_title("Peak GPU memory, model only, GiB", fontsize=10, color=TEXT, loc="left")

    ticks = xs  # powers of two; whole-job points (multiples of the ensemble size) sit between
    for ax in (ax_t, ax_m):
        _style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(x) for x in ticks], fontsize=8)
        ax.set_xlabel("batch size (rollouts side by side)", fontsize=9, color=TEXT_MUTED)
        ax.set_ylim(bottom=0)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig
