"""Step 5 precision study: how far does each number format drift from FP32, step by step?

For a set of start dates, run the FP32 reference and each candidate format side by side
from the same start maps. At every step (6 h ... 10 days) measure:

* drift      - latitude-weighted RMSE between the candidate forecast and the FP32 forecast
               (physical units). Pure rounding error, and how it grows over the steps.
* rmse       - the candidate's error against the real weather (ERA5), and the same for
               FP32, so the drift can be compared with the forecast error itself.

Single forecasts (no ensemble noise), so the only difference between runs is the numbers.
Wall times are printed for information only; speed is measured by `rollout-engine bench`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from matplotlib.figure import Figure

from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.commands import enable_determinism
from rollout_engine.engine.numerics import PRESETS, Numerics, Stepper, parse_numerics
from rollout_engine.engine.rollout import RolloutData, load_rollout_data, select_starts
from rollout_engine.models import StepModel, load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.scoring import weighted_mse
from rollout_engine.training import sha256

TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


@dataclass(frozen=True)
class StudyConfig:
    name: str
    checkpoint: Path
    checkpoint_sha256: str | None
    data_config: Path
    split: str
    first_start: str | None
    stride_hours: int
    steps: int
    batch: int
    modes: tuple[Numerics, ...]
    groups: dict[str, list[str]]  # chart groups: title -> mode names

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha256,
            "data_config": str(self.data_config),
            "split": self.split,
            "first_start": self.first_start,
            "stride_hours": self.stride_hours,
            "steps": self.steps,
            "batch": self.batch,
            "modes": [m.to_dict() for m in self.modes],
            "groups": self.groups,
        }


def parse_study(raw: dict[str, Any]) -> StudyConfig:
    modes = tuple(parse_numerics(m) for m in raw["modes"])
    names = [m.name for m in modes]
    if len(set(names)) != len(names):
        raise ValueError("mode names must be unique")
    groups = {str(k): list(v) for k, v in raw.get("groups", {}).items()}
    for members in groups.values():
        missing = set(members) - set(names)
        if missing:
            raise ValueError(f"chart group lists unknown modes {sorted(missing)}")
    starts = raw["starts"]
    return StudyConfig(
        name=str(raw["name"]),
        checkpoint=Path(raw["checkpoint"]),
        checkpoint_sha256=raw.get("checkpoint_sha256"),
        data_config=Path(raw["data_config"]),
        split=str(starts["split"]),
        first_start=starts.get("first"),
        stride_hours=int(starts["stride_hours"]),
        steps=int(raw["steps"]),
        batch=int(raw["batch"]),
        modes=modes,
        groups=groups,
    )


# --------------------------------------------------------------------------- measuring


def _trajectory(stepper: Stepper, x0: torch.Tensor, steps: int) -> list[torch.Tensor]:
    state = stepper.prepare(x0)
    out = []
    for _ in range(steps):
        state = stepper.step(state)
        out.append(state.float())
    return out


def run_study(
    model: StepModel, data: RolloutData, starts: np.ndarray, cfg: StudyConfig, device: torch.device
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Rows (mode, lead, channel, drift/rmse) averaged over all starts, and wall seconds."""
    w_lat = data.w_lat.to(device)
    var_scale = (data.std**2).to(device)
    n_ch, steps = len(data.channels), cfg.steps
    ref_stepper = Stepper(model, PRESETS["fp32"], device)
    steppers = {m.name: Stepper(model, m, device) for m in cfg.modes}
    # Sums over start dates of squared errors, per (lead, channel).
    drift = {m: torch.zeros(steps, n_ch, dtype=torch.float64) for m in steppers}
    skill = {m: torch.zeros(steps, n_ch, dtype=torch.float64) for m in steppers}
    ref_skill = torch.zeros(steps, n_ch, dtype=torch.float64)
    seconds = dict.fromkeys(steppers, 0.0)
    for i in range(0, len(starts), cfg.batch):
        batch = starts[i : i + cfg.batch]
        x0 = data.series[torch.from_numpy(batch)].to(device)
        truths = [data.series[torch.from_numpy(batch + k)].to(device) for k in range(1, steps + 1)]
        ref = _trajectory(ref_stepper, x0, steps)
        for k in range(steps):
            ref_skill[k] += (weighted_mse(ref[k], truths[k], w_lat) * var_scale).sum(0).cpu()
        for name, stepper in steppers.items():
            t0 = time.perf_counter()
            cand = _trajectory(stepper, x0, steps)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds[name] += time.perf_counter() - t0
            for k in range(steps):
                d = weighted_mse(cand[k], ref[k], w_lat) * var_scale
                s = weighted_mse(cand[k], truths[k], w_lat) * var_scale
                drift[name][k] += d.sum(0).cpu()
                skill[name][k] += s.sum(0).cpu()
        print(f"  starts {min(i + cfg.batch, len(starts))}/{len(starts)}", flush=True)

    n = len(starts)
    labels = {m.name: m.label for m in cfg.modes}
    rows = []
    for name in steppers:
        for k in range(steps):
            for c, channel in enumerate(data.channels):
                rmse_ref = float(np.sqrt(ref_skill[k, c] / n))
                rmse = float(np.sqrt(skill[name][k, c] / n))
                drift_val = float(np.sqrt(drift[name][k, c] / n))
                rows.append(
                    {
                        "mode": name,
                        "label": labels[name],
                        "lead_hours": (k + 1) * data.step_hours,
                        "channel": channel,
                        "drift_rmse": drift_val,
                        "rmse": rmse,
                        "rmse_fp32": rmse_ref,
                        "drift_vs_error_pct": 100 * drift_val / rmse_ref,
                        "rmse_change_pct": 100 * (rmse - rmse_ref) / rmse_ref,
                    }
                )
    return rows, seconds


def summarize_modes(
    rows: list[dict[str, Any]], cfg: StudyConfig, seconds: dict[str, float]
) -> list[dict[str, Any]]:
    """One line per mode: drift at day 1 / 5 / 10 (z500 and t2m), worst skill change."""
    out = []
    for m in cfg.modes:
        mine = [r for r in rows if r["mode"] == m.name]

        def at(channel: str, hours: int, key: str, mine: list[dict[str, Any]] = mine) -> float:
            return float(
                next(r[key] for r in mine if r["channel"] == channel and r["lead_hours"] == hours)
            )

        last = max(r["lead_hours"] for r in mine)
        out.append(
            {
                "mode": m.name,
                "label": m.label,
                "simulated": m.simulated,
                "z500_drift_day1": at("z500", 24, "drift_rmse"),
                "z500_drift_day5": at("z500", 120, "drift_rmse"),
                "z500_drift_day10": at("z500", last, "drift_rmse"),
                "z500_drift_vs_error_pct_day10": at("z500", last, "drift_vs_error_pct"),
                "t2m_drift_day10": at("t2m", last, "drift_rmse"),
                "worst_rmse_change_pct": max(abs(r["rmse_change_pct"]) for r in mine),
                "seconds": round(seconds[m.name], 2),
            }
        )
    return out


# --------------------------------------------------------------------------- charts


PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#9b59b6", "#e84393", "#6b6b6b", "#2d3436"]


def drift_chart(
    rows: list[dict[str, Any]], modes: list[Numerics], channel: str, title: str, units: str
) -> Figure:
    """Drift from FP32 vs forecast length (log scale), one line per mode."""
    fig = Figure(figsize=(8.5, 4.6))
    ax = fig.subplots()
    ref_err = None
    for i, m in enumerate(modes):
        mine = sorted(
            (r for r in rows if r["mode"] == m.name and r["channel"] == channel),
            key=lambda r: r["lead_hours"],
        )
        if not mine or max(r["drift_rmse"] for r in mine) == 0:
            continue
        days = [r["lead_hours"] / 24 for r in mine]
        vals = [max(r["drift_rmse"], 1e-9) for r in mine]
        color = PALETTE[i % len(PALETTE)]
        ax.plot(days, vals, color=color, lw=2)
        ax.annotate(
            m.label,
            xy=(days[-1], vals[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=color,
        )
        ref_err = [r["rmse_fp32"] for r in mine], days
    if ref_err is not None:
        errs, days = ref_err
        ax.plot(days, errs, color=TEXT_MUTED, lw=1.2, ls="--")
        ax.annotate(
            "forecast error itself (32-bit vs real weather)",
            xy=(days[len(days) // 3], errs[len(errs) // 3]),
            xytext=(0, 6),
            textcoords="offset points",
            fontsize=8,
            color=TEXT_MUTED,
        )
    ax.set_yscale("log")
    ax.set_xlabel("forecast length, days", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel(f"difference from 32-bit forecast, {units}", fontsize=9, color=TEXT_MUTED)
    ax.grid(True, color=GRID, linewidth=0.8, which="major")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.set_xlim(0, max(r["lead_hours"] for r in rows) / 24 * 1.45)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    return fig


def bar_chart(summary: list[dict[str, Any]], modes: list[str], title: str) -> Figure:
    """Drift after 10 days for z500, one bar per mode (lower is better)."""
    rows = [s for s in summary if s["mode"] in modes]
    rows.sort(key=lambda s: modes.index(s["mode"]))
    fig = Figure(figsize=(8.5, 0.45 * len(rows) + 1.2))
    ax = fig.subplots()
    vals = [s["z500_drift_day10"] for s in rows]
    bars = ax.barh(range(len(rows)), vals, color="#257de0", height=0.6)
    ax.bar_label(
        bars,
        labels=[
            f"{v:.1f}  ({s['z500_drift_vs_error_pct_day10']:.1f} % of the forecast error)"
            for v, s in zip(vals, rows, strict=True)
        ],
        padding=4,
        fontsize=8,
    )
    ax.set_yticks(range(len(rows)), [s["label"] for s in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.8 if max(vals) > 0 else 1)
    ax.set_xlabel(
        "z500 difference from 32-bit after 10 days, m²/s² (lower is better)",
        fontsize=9,
        color=TEXT_MUTED,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- command


def cmd_precision(config_path: Path, device_name: str) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    with path.open(encoding="utf-8") as f:
        cfg = parse_study(yaml.safe_load(f))
    enable_determinism()
    with start_run(5, cfg.name, config=cfg.to_dict() | {"config_file": str(path)}) as run:
        device = torch.device(device_name)
        checkpoint = cfg.checkpoint if cfg.checkpoint.is_absolute() else root / cfg.checkpoint
        digest = sha256(checkpoint)
        if cfg.checkpoint_sha256 and digest != cfg.checkpoint_sha256:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, _ = load_checkpoint(checkpoint)
        model.to(device).eval()
        _, data_cfg = resolve_config(cfg.data_config)
        cache = Era5Cache.open(data_cfg.cache_dir)
        data = load_rollout_data(cache, cfg.split)
        starts = select_starts(
            data.times, cfg.first_start, None, cfg.stride_hours, cfg.steps, data.step_hours
        )
        print(
            f"precision study: {len(starts)} start dates x {cfg.steps} steps, "
            f"{len(cfg.modes)} formats, each compared with FP32"
        )
        rows, seconds = run_study(model, data, starts, cfg, device)
        summary = summarize_modes(rows, cfg, seconds)
        run.save_csv("drift", rows)
        run.save_csv("summary", summary)
        run.save_json("study", {"starts": len(starts), "summary": summary})
        for s in summary:
            print(
                f"  {s['mode']:<26} z500 drift day1 {s['z500_drift_day1']:9.3f}  "
                f"day10 {s['z500_drift_day10']:8.2f} ({s['z500_drift_vs_error_pct_day10']:5.1f} % "
                f"of error)  worst skill change {s['worst_rmse_change_pct']:6.2f} %  "
                f"{s['seconds']:.1f} s"
            )
        by_name = {m.name: m for m in cfg.modes}
        for title, members in cfg.groups.items():
            slug = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")
            modes = [by_name[n] for n in members]
            run.save_figure(
                f"drift_{slug}", drift_chart(rows, modes, "z500", title, "m²/s² (z500)")
            )
            run.save_figure(f"bars_{slug}", bar_chart(summary, members, title))
        run.summary = (
            f"precision study: {len(starts)} starts, {len(cfg.modes)} formats: "
            + ", ".join(f"{s['mode']} {s['z500_drift_day10']:.1f}" for s in summary)
            + " (z500 drift from FP32 after 10 days, m2/s2)"
        )
    return 0
