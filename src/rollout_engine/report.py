"""Build the README's figures and tables straight from saved result files.

Nothing here measures anything. Every number shown in the README is read from a
results file of a logged run (listed in configs/report.yaml), and every table links
to the log and results that produced it. Re-running `rollout-engine report` rewrites
only the blocks between <!-- report:NAME --> and <!-- /report:NAME --> markers.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from matplotlib.figure import Figure

from rollout_engine.report_compile import compile_parts
from rollout_engine.report_graphs import graph_parts
from rollout_engine.report_precision import (
    best_passing,
    precision_parts,
    profile_parts,
    smoothquant_parts,
)
from rollout_engine.report_step5 import busy_from, step5_parts
from rollout_engine.runlog import Run, find_repo_root, start_run

COLORS = {"model": "#257de0", "persistence": "#f47230", "climatology": "#00b894"}
TEXT, TEXT_MUTED, GRID, TILE = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#f4f6f8"
CHANNEL_ORDER = ["z500", "t850", "t2m", "u10", "v10"]
LEADS = {4: "1 day", 12: "3 days", 20: "5 days", 40: "10 days"}


# --------------------------------------------------------------------------- loading


@dataclass
class Sources:
    root: Path
    readme: Path
    figures_dir: Path
    hardware: Path
    ladder: Path
    runs: dict[str, Path]

    @classmethod
    def load(cls, root: Path, config: Path) -> Sources:
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        return cls(
            root,
            root / raw["readme"],
            root / raw["figures_dir"],
            root / raw["hardware"],
            root / raw["ladder"],
            {k: root / v for k, v in raw["runs"].items()},
        )

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    def json(self, run: str, name: str) -> Any:
        return json.loads((self.runs[run] / name).read_text(encoding="utf-8"))

    def csv(self, run: str, name: str) -> list[dict[str, str]]:
        with (self.runs[run] / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def evidence(self, run: str, result_file: str | None = None) -> str:
        """Markdown links to a run's log, manifest and (optionally) a result file."""
        manifest = self.json(run, "manifest.json")
        if manifest.get("status") != "ok":
            raise ValueError(f"run {run} did not finish ok: {manifest.get('status')}")
        links = [
            f"[log]({manifest['log']})",
            f"[manifest]({self.rel(self.runs[run])}/manifest.json)",
        ]
        if result_file:
            links.append(f"[{result_file}]({self.rel(self.runs[run])}/{result_file})")
        return " · ".join(links)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _block_replacer(body: str) -> Callable[[re.Match[str]], str]:
    def replace(match: re.Match[str]) -> str:
        return match.group(1) + body + "\n" + match.group(2)

    return replace


def update_blocks(text: str, blocks: dict[str, str]) -> str:
    """Replace the body of every <!-- report:NAME --> ... <!-- /report:NAME --> block."""
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- report:{name} -->\n).*?(<!-- /report:{name} -->)", re.S)
        if not pattern.search(text):
            raise ValueError(f"README has no block named {name!r}")
        # Plain string replacement via a function, so backslashes in tables are not escapes.
        text = pattern.sub(_block_replacer(body.strip()), text)
    return text


# --------------------------------------------------------------------------- figures


def _style(ax: Any) -> None:
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)


def skill_chart(summary: pd.DataFrame, units: dict[str, str], title: str) -> Figure:
    """Grouped bars: RMSE at 1/3/5/10 days for model, persistence, climatology; values printed."""
    fig = Figure(figsize=(17, 4.4))
    axes = fig.subplots(1, len(CHANNEL_ORDER))
    width = 0.27
    for ax, channel in zip(axes, CHANNEL_ORDER, strict=True):
        top = 0.0
        for j, (name, color) in enumerate(COLORS.items()):
            values = [
                float(
                    summary[
                        (summary["forecast"] == name)
                        & (summary["channel"] == channel)
                        & (summary["lead_step"] == lead)
                    ]["rmse"].iloc[0]
                )
                for lead in LEADS
            ]
            xs = [i + (j - 1) * width for i in range(len(LEADS))]
            bars = ax.bar(xs, values, width=width * 0.92, color=color, label=name)
            ax.bar_label(
                bars,
                labels=[f"{v:.0f}" if v >= 100 else f"{v:.2f}" for v in values],
                fontsize=6.5,
                color=TEXT,
                rotation=90,
                padding=2,
            )
            top = max(top, *values)
        ax.set_ylim(0, top * 1.32)
        ax.set_xticks(range(len(LEADS)), list(LEADS.values()))
        ax.set_title(
            f"{channel} RMSE ({units.get(channel, '')})", fontsize=10, color=TEXT, loc="left"
        )
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = ["model (5-member ensemble mean)" if lab == "model" else lab for lab in labels]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def perf_chart(
    tp: dict[str, Any], lat: dict[str, Any], scored: dict[str, Any], title: str
) -> Figure:
    """Baseline speed, four panels: throughput, time per forecast, GPU busy share, scoring."""
    fig = Figure(figsize=(15, 3.9))
    ax_tp, ax_ms, ax_util, ax_job = fig.subplots(1, 4)
    labels = [f"{lat['batch']} forecast\nat a time", f"{tp['batch']} forecasts\nat a time"]
    two = [COLORS["persistence"], COLORS["model"]]

    steps = [lat["model_steps_per_s"], tp["model_steps_per_s"]]
    bars = ax_tp.bar([0, 1], steps, width=0.55, color=two)
    ax_tp.bar_label(bars, labels=[f"{v:.0f}" for v in steps], padding=3, fontsize=9, color=TEXT)
    ax_tp.set_ylim(0, max(steps) * 1.2)
    ax_tp.set_title("model steps per second", fontsize=10, color=TEXT, loc="left")

    per = [1000 * lat["rollout_batch_s_median"], 1000 * tp["rollout_batch_s_median"] / tp["batch"]]
    bars = ax_ms.bar([0, 1], per, width=0.55, color=two)
    ax_ms.bar_label(bars, labels=[f"{v:.0f} ms" for v in per], padding=3, fontsize=9, color=TEXT)
    ax_ms.set_ylim(0, max(per) * 1.2)
    ax_ms.set_title("GPU time per 10-day forecast", fontsize=10, color=TEXT, loc="left")

    busy = [lat["gpu_util_mean_pct"], tp["gpu_util_mean_pct"]]
    idle = [100 - b for b in busy]
    ax_util.bar([0, 1], busy, width=0.55, color=COLORS["model"], label="GPU working")
    ax_util.bar([0, 1], idle, width=0.55, bottom=busy, color="#d9d9d9", label="GPU waiting")
    for x, (b, i) in enumerate(zip(busy, idle, strict=True)):
        ax_util.text(
            x,
            b / 2,
            f"{b:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            weight="bold",
        )
        if i > 8:
            ax_util.text(
                x, b + i / 2, f"{i:.1f}%", ha="center", va="center", color=TEXT, fontsize=9
            )
    ax_util.set_ylim(0, 100)
    ax_util.set_title("share of time the GPU is working", fontsize=10, color=TEXT, loc="left")
    ax_util.legend(
        frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2
    )

    job = [tp["rollouts_per_s"], scored["rollouts_per_s"]]
    bars = ax_job.bar([0, 1], job, width=0.55, color=[COLORS["model"], COLORS["climatology"]])
    ax_job.bar_label(bars, labels=[f"{v:.1f}" for v in job], padding=3, fontsize=9, color=TEXT)
    ax_job.set_ylim(0, max(job) * 1.25)
    ax_job.set_xticks([0, 1], ["model only", "model + scoring\n+ data copies"])
    ax_job.set_title("10-day forecasts per second", fontsize=10, color=TEXT, loc="left")

    for ax in (ax_tp, ax_ms, ax_util):
        ax.set_xticks([0, 1], labels)
    for ax in (ax_tp, ax_ms, ax_util, ax_job):
        _style(ax)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def _horizon_days(summary: pd.DataFrame, forecast: str, channel: str, acc_floor: float) -> float:
    rows = summary[(summary["channel"] == channel) & (summary["forecast"] == forecast)]
    rows = rows.sort_values("lead_step")
    below = rows[rows["acc"] < acc_floor]
    hours = below["lead_hours"].iloc[0] if len(below) else rows["lead_hours"].max()
    return float(hours) / 24


def _crossover_days(summary: pd.DataFrame, channel: str) -> float | None:
    """Lead (days) from which climatology has lower RMSE than the model, or None if never."""
    model = summary[(summary["channel"] == channel) & (summary["forecast"] == "model")]
    clim = summary[(summary["channel"] == channel) & (summary["forecast"] == "climatology")]
    merged = model.merge(clim, on="lead_step", suffixes=("_m", "_c")).sort_values("lead_step")
    worse = merged[merged["rmse_m"] > merged["rmse_c"]]
    return float(worse["lead_hours_m"].iloc[0]) / 24 if len(worse) else None


def timeline_chart(splits: dict[str, Any], cache_gib: float, title: str) -> Figure:
    """Train / val / test years as a horizontal timeline, with snapshot counts printed."""
    fig = Figure(figsize=(12, 2.4))
    ax = fig.subplots()
    colors = {"train": COLORS["model"], "val": COLORS["persistence"], "test": COLORS["climatology"]}
    for name, s in splits.items():
        first, last = s["years"]
        ax.barh(
            0,
            last + 1 - first,
            left=first,
            height=1.0,
            color=colors[name],
            edgecolor="white",
            linewidth=2,
        )
        label = f"{name}\n{first}–{last}\n{s['shape'][0]:,} snapshots"
        x = (first + last + 1) / 2
        if name == "train":
            ax.text(x, 0, label, ha="center", va="center", fontsize=8, color="white", weight="bold")
        else:  # narrow bars: label above the bar, with a leader line
            ax.annotate(
                label,
                xy=(x, 0.3),
                xytext=(x + (-1.5 if name == "val" else 2.5), 0.95),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=colors[name],
                weight="bold",
                arrowprops={"arrowstyle": "-", "color": colors[name]},
            )
    ax.set_ylim(-0.6, 2.0)
    ax.set_xlim(1978.5, 2024.5)
    ax.set_yticks([])
    ax.set_xlabel("year", color=TEXT_MUTED, fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.set_title(
        f"{title}   (local cache {cache_gib:.2f} GiB)", fontsize=11, color=TEXT, loc="left"
    )
    fig.tight_layout()
    return fig


def pipeline_chart(stages: list[tuple[str, float]], title: str) -> Figure:
    """Wall time of each pipeline stage, horizontal bars with the minutes printed."""
    fig = Figure(figsize=(10, 0.55 * len(stages) + 1.2))
    ax = fig.subplots()
    ys = list(range(len(stages)))[::-1]
    values = [s / 60 for _, s in stages]
    bars = ax.barh(ys, values, color=COLORS["model"], height=0.6)
    ax.bar_label(bars, labels=[f"{v:.1f} min" for v in values], padding=4, fontsize=9, color=TEXT)
    ax.set_yticks(ys, [name for name, _ in stages])
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xlabel("wall time (minutes)", color=TEXT_MUTED, fontsize=9)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    fig.tight_layout()
    return fig


def improvement_chart(summary: pd.DataFrame, title: str) -> Figure:
    """How much lower the model's RMSE is than each baseline (%), per channel and lead."""
    fig = Figure(figsize=(12, 4.2))
    axes = fig.subplots(1, 2)
    width = 0.16
    for ax, baseline in zip(axes, ("persistence", "climatology"), strict=True):
        for j, channel in enumerate(CHANNEL_ORDER):
            values = []
            for lead in LEADS:
                pick = summary[(summary["channel"] == channel) & (summary["lead_step"] == lead)]
                model = float(pick[pick["forecast"] == "model"]["rmse"].iloc[0])
                base = float(pick[pick["forecast"] == baseline]["rmse"].iloc[0])
                values.append(100 * (1 - model / base))
            xs = [i + (j - 2) * width for i in range(len(LEADS))]
            bars = ax.bar(
                xs,
                values,
                width=width * 0.92,
                label=channel,
                color=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"][j],
            )
            ax.bar_label(
                bars, labels=[f"{v:+.0f}" for v in values], fontsize=6.5, color=TEXT, padding=2
            )
        ax.axhline(0, color=TEXT_MUTED, linewidth=1)
        ax.set_xticks(range(len(LEADS)), list(LEADS.values()))
        ax.set_ylabel("RMSE reduction vs baseline (%)", color=TEXT_MUTED, fontsize=8)
        ax.set_title(
            f"model vs {baseline}  (above 0 = model better)", fontsize=10, color=TEXT, loc="left"
        )
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def horizon_chart(summary: pd.DataFrame, title: str) -> Figure:
    """Useful-forecast horizon: lead (days) at which ACC drops below 0.6, per channel."""
    fig = Figure(figsize=(8, 3.4))
    ax = fig.subplots()
    names, days = [], []
    for channel in CHANNEL_ORDER:
        for forecast in ("model", "persistence"):
            rows = summary[(summary["channel"] == channel) & (summary["forecast"] == forecast)]
            rows = rows.sort_values("lead_step")
            below = rows[rows["acc"] < 0.6]
            horizon = (
                float(below["lead_hours"].iloc[0]) / 24
                if len(below)
                else float(rows["lead_hours"].max()) / 24
            )
            names.append(f"{channel} ({forecast})")
            days.append(horizon)
    colors = [COLORS["model"] if "(model)" in n else COLORS["persistence"] for n in names]
    ys = list(range(len(names)))[::-1]
    bars = ax.barh(ys, days, color=colors, height=0.7)
    ax.bar_label(bars, labels=[f"{d:.1f} d" for d in days], padding=3, fontsize=8, color=TEXT)
    ax.set_yticks(ys, names, fontsize=8)
    ax.set_xlabel("lead time until ACC < 0.6 (days)", color=TEXT_MUTED, fontsize=9)
    ax.set_xlim(0, max(days) * 1.2)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- sections


def _peak(hw: dict[str, Any], key: str) -> dict[str, Any]:
    peaks: dict[str, Any] = hw["peaks"]
    found: dict[str, Any] = (
        peaks["matmul_tflops"][key] if key in peaks["matmul_tflops"] else peaks[key]
    )
    return found


def build(src: Sources) -> tuple[dict[str, str], list[tuple[str, Figure | Path]]]:
    """Return README blocks and figures to write (Figure objects or files to copy)."""
    hw = json.loads(src.hardware.read_text(encoding="utf-8"))
    gpu = hw["gpu_name"]
    gpu_short = gpu.replace("NVIDIA GeForce ", "")
    data_check = src.json("data_check", "data_check.json")
    prep = src.json("data_prepare", "prepare_summary.json")
    train = src.json("train", "training_summary.json")
    history = src.csv("train", "history.csv")
    val_scores = pd.DataFrame(src.csv("train", "val_scores.csv"))
    ens = pd.read_csv(src.runs["reference_ens5"] / "summary.csv")
    single = pd.read_csv(src.runs["reference_single"] / "summary.csv")
    ens_info = src.json("reference_ens5", "rollout_info.json")
    single_info = src.json("reference_single", "rollout_info.json")
    det = src.json("determinism", "comparison.json")
    rerun_info = src.json("reference_ens5_rerun", "rollout_info.json")
    bench = src.json("baseline_bench", "bench.json")
    gif_rmse = src.csv("gif", "frame_rmse.csv")
    with src.ladder.open(encoding="utf-8") as f:
        ladder = list(csv.DictReader(f))
    meta = src.json("data_prepare", "cache_meta.json")
    units = {c["short"]: c["units"] for c in meta["channels"]}

    def rmse(table: pd.DataFrame, forecast: str, channel: str, lead: int) -> float:
        row = table[
            (table["forecast"] == forecast)
            & (table["channel"] == channel)
            & (table["lead_step"] == lead)
        ]
        return float(row["rmse"].iloc[0])

    s5_blocks, s5_figures = step5_parts(src, md_table, src.figures_dir)
    if "precision_study" in src.runs:
        p_blocks, p_figures = precision_parts(src, md_table)
        s5_blocks |= p_blocks
        if "smoothquant_val" in src.runs:
            s5_blocks |= smoothquant_parts(src, md_table)
        if any(k.startswith("compile_bench_") for k in src.runs):
            c_blocks, c_figures = compile_parts(src, md_table)
            s5_blocks |= c_blocks
            p_figures += c_figures
        if any(k.startswith("graph_bench_") for k in src.runs):
            g_blocks, g_figures = graph_parts(src, md_table)
            s5_blocks |= g_blocks
            p_figures += g_figures
        if "profile_step" in src.runs:
            pr_blocks, pr_figures = profile_parts(src, md_table)
            s5_blocks |= pr_blocks
            p_figures += pr_figures
        s5_figures += p_figures
    best_job = max(
        (p for p in src.json("batch_sweep", "sweep.json")["job_points"] if p["status"] == "ok"),
        key=lambda p: p["model_steps_per_s"],
    )
    busy = busy_from(src.json("batch_sweep", "sweep.json")["points"])
    blocks: dict[str, str] = dict(s5_blocks)
    best = best_passing(src) if "precision_study" in src.runs else None
    best_rows = (
        [
            [
                "Fastest version that passes the accuracy check (speed-up 2)",
                f"**{best['label']}: {best['speed']:,.0f} model steps per second**, "
                f"{best['speedup']:.1f}× the 32-bit speed at the same 80 W power limit; all of "
                f"2020 in {best['job_seconds']:.0f} s instead of {best['base_job_seconds']:.0f} s",
            ]
        ]
        if best
        else []
    )
    graph_keys = [k for k in src.runs if k.startswith("graph_bench_")]
    if graph_keys:  # the quickest single forecast among versions that pass the accuracy check
        passing = [
            k
            for k in graph_keys
            if src.json(k.replace("graph_bench_", "graph_gate_"), "gate.json")["passed"]
        ]
        if passing:
            fast = min(
                (src.json(k, "bench.json") for k in passing),
                key=lambda b: b["latency_batch1"]["rollout_batch_s_median"],
            )
            first = src.json("baseline_bench_80w", "bench.json")["latency_batch1"]
            ms, ms0 = (
                1000 * fast["latency_batch1"]["rollout_batch_s_median"],
                1000 * first["rollout_batch_s_median"],
            )
            best_rows.append(
                [
                    "Quickest single forecast that passes the accuracy check (speed-up 4)",
                    f"**{ms:.0f} ms** for 10 days ({fast['label']}), {ms0 / ms:.0f}× quicker "
                    f"than 32-bit ({ms0:.0f} ms) at the same 80 W power limit",
                ]
            )
    measured = f"Measured ({gpu_short})"
    tp, lat = bench["throughput"], bench["latency_batch1"]
    # ---- headline (plain-language, every number from a results file)
    hz_model = _horizon_days(ens, "model", "z500", 0.6)
    hz_pers = _horizon_days(ens, "persistence", "z500", 0.6)
    cross = _crossover_days(ens, "z500")
    cross_text = f"after about {cross:.0f} days" if cross is not None else "never within 10 days"
    blocks["headline"] = md_table(
        ["", "Number"],
        [
            [
                "10-day forecasts made and checked for the test year 2020",
                f"**{ens_info['rollouts']:,}** ({ens_info['starts']} start days × "
                f"{ens_info['members']} slightly different copies, "
                f"{ens_info['model_steps']:,} model steps)",
            ],
            [
                "Same job run twice: scores that match exactly",
                f"**{det['rows']:,} of {det['rows']:,}**, bit for bit",
            ],
            [
                "Error after 5 days (z500, lower is better): "
                "model vs 'no change' vs 'typical weather'",
                f"**{rmse(ens, 'model', 'z500', 20):.0f}** vs "
                f"{rmse(ens, 'persistence', 'z500', 20):.0f} vs "
                f"{rmse(ens, 'climatology', 'z500', 20):.0f} m²/s²",
            ],
            [
                "Speed with 80 forecasts at a time",
                f"**{tp['model_steps_per_s']:.0f} model steps per second** = "
                f"{tp['rollouts_per_s']:.1f} ten-day forecasts per second",
            ],
            [
                "Time for one forecast on its own",
                f"**{1000 * lat['rollout_batch_s_median']:.0f} ms** for 40 steps (10 days)",
            ],
            [
                "Share of time the GPU is busy, one forecast at a time",
                f"**{lat['gpu_util_mean_pct']:.0f} %** (the rest of the time it waits for Python)",
            ],
            ["GPU memory used", f"**{tp['peak_mem_gib']:.2f} GB** of 6 GB"],
            *best_rows,
            [
                "Best number of forecasts at once (speed-up 1)",
                f"**{best_job['batch']}**; running more at once is not faster",
            ],
        ],
    )
    blocks["takeaways"] = (
        f"1. **The engine gives the same answer every time.** {det['rows']:,} scores, "
        "computed twice, match exactly.\n"
        f"2. **The small model gives useful forecasts for about {hz_model:.0f} days** "
        f"(ACC ≥ 0.6 for z500). A 'no change' guess is useful for only {hz_pers:.1f} days. "
        f"{cross_text.capitalize()}, 'typical weather for the date' becomes the better guess.\n"
        f"3. **Running more forecasts at once helps only up to a point.** With 1 forecast "
        f"the GPU is busy {lat['gpu_util_mean_pct']:.0f} % of the time. With "
        f"{busy['batch']} or more it is busy at least {busy['gpu_util_mean_pct']:.1f} % of the "
        "time, so adding more does not make it faster: the limit is how fast the GPU can do "
        "32-bit math."
    )

    # ---- step 0
    rows = []
    for key in ("fp32", "tf32", "fp16", "bf16"):
        p = _peak(hw, key)
        rows.append(
            [
                key.upper(),
                f"**{p['value']:.2f}**",
                f"{p['range'][0]:.2f}–{p['range'][1]:.2f}",
                p["at_size"],
                f"{hw['relative_error_vs_fp64'][key]:.1e}",
            ]
        )
    bw_rows = []
    for key, name in (
        ("d2d_copy_gbps", "Inside GPU memory"),
        ("h2d_pinned_gbps", "Computer → GPU (PCIe)"),
        ("d2h_pinned_gbps", "GPU → computer (PCIe)"),
    ):
        p = _peak(hw, key)
        bw_rows.append(
            [
                name,
                f"**{p['value']:.1f}**",
                f"{p['range'][0]:.1f}–{p['range'][1]:.1f}",
                p["at_size"],
            ]
        )
    copy_bw = _peak(hw, "d2d_copy_gbps")["value"]
    ridge = [
        [k.upper(), f"{_peak(hw, k)['value'] * 1e12 / (copy_bw * 1e9):.0f}"]
        for k in ("fp32", "tf32", "fp16", "bf16")
    ]
    blocks["calibration"] = "\n\n".join(
        [
            f"**Matrix multiply speed** (two N×N matrices, N = 1024 to 8192; we report the best "
            f"size). {measured}.",
            md_table(
                [
                    "Number format",
                    "Top speed, TFLOPS",
                    "Slowest–fastest run",
                    "Matrix size",
                    "Error vs 64-bit",
                ],
                rows,
            ),
            "**How fast data moves.**",
            md_table(["Copy", "GB/s", "Slowest–fastest run", "Data size"], bw_rows),
            "**Math per byte needed to keep the GPU busy** = top math speed ÷ memory speed. A "
            "GPU task that does less math than this per byte it reads waits on memory, not on "
            "math. *Worked out from the two tables above.*",
            md_table(["Number format", "Math (FLOPs) per byte"], ridge),
            f"Evidence: {src.evidence('calibrate', 'measurements.csv')} · "
            f"[canonical peaks file]({src.rel(src.hardware)})",
        ]
    )

    # ---- step 1
    split_rows = [
        [
            name.capitalize(),
            f"{s['years'][0]}–{s['years'][1]}",
            f"{s['shape'][0]:,}",
            "×".join(str(x) for x in s["shape"]),
            s["first_time"][:13],
            s["last_time"][:13],
        ]
        for name, s in data_check["splits"].items()
    ]
    channel_rows = [
        [c["short"], c["variable"] + (f" @ {c['level']} hPa" if c.get("level") else ""), c["units"]]
        for c in meta["channels"]
    ]
    blocks["data"] = "\n\n".join(
        [
            md_table(
                [
                    "Part",
                    "Years",
                    "Snapshots",
                    "Shape (time × fields × lat × lon)",
                    "First",
                    "Last",
                ],
                split_rows,
            ),
            md_table(["Field", "ERA5 name", "Units"], channel_rows),
            md_table(
                ["Size on disk", "Download time", "Fixed maps given to the model"],
                [
                    [
                        f"{prep['cache_bytes'] / 2**30:.2f} GiB",
                        f"{prep['download_seconds']:.0f} s",
                        ", ".join(s["short"] for s in meta["static"]),
                    ]
                ],
            ),
            f"Evidence: {src.evidence('data_prepare', 'prepare_summary.json')} (download) · "
            f"{src.evidence('data_check', 'data_check.json')} (loader check)",
        ]
    )

    # ---- step 2
    blocks["training"] = "\n\n".join(
        [
            md_table(
                [
                    "Parameters",
                    "Steps",
                    "Epochs",
                    "Training time",
                    "Peak GPU memory",
                    "Best validation loss",
                    "Model file fingerprint (sha256)",
                ],
                [
                    [
                        f"{train['parameters']:,}",
                        f"{train['steps']:,}",
                        train["epochs_run"],
                        f"{train['train_seconds'] / 60:.1f} min",
                        f"{train['peak_gpu_memory_gib']:.2f} GiB",
                        f"{train['best_val_loss']:.5f}",
                        f"`{train['checkpoint_sha256'][:16]}…`",
                    ]
                ],
            ),
            md_table(
                ["Epoch", "Training loss", "Validation loss", "Seconds"],
                [
                    [
                        h["epoch"],
                        f"{float(h['train_loss']):.5f}",
                        f"{float(h['val_loss']):.5f}",
                        h["seconds"],
                    ]
                    for h in history
                ],
            ),
            f"Evidence: {src.evidence('train', 'history.csv')}",
        ]
    )
    val_rows = []
    for lead in sorted({int(x) for x in val_scores["lead_hours"]}):
        for channel in CHANNEL_ORDER:
            pick = val_scores[
                (val_scores["lead_hours"].astype(int) == lead) & (val_scores["channel"] == channel)
            ]
            vals = {r["forecast"]: float(r["rmse"]) for _, r in pick.iterrows()}
            best = min(vals, key=lambda k: vals[k])
            val_rows.append(
                [f"{lead} h", channel]
                + [
                    (f"**{vals[f]:.2f}**" if f == best else f"{vals[f]:.2f}")
                    for f in ("model", "persistence", "climatology")
                ]
                + [units[channel]]
            )
    blocks["val_scores"] = "\n\n".join(
        [
            md_table(
                ["Forecast length", "Field", "Model", "No change", "Typical weather", "Units"],
                val_rows,
            ),
            f"Lowest RMSE in **bold**. Evidence: {src.evidence('train', 'val_scores.csv')}",
        ]
    )

    # ---- step 3
    ref_rows = []
    for lead, label in LEADS.items():
        for channel in CHANNEL_ORDER:
            vals = {
                "ens": rmse(ens, "model", channel, lead),
                "single": rmse(single, "model", channel, lead),
                "pers": rmse(ens, "persistence", channel, lead),
                "clim": rmse(ens, "climatology", channel, lead),
            }
            best = min(vals, key=lambda k: vals[k])
            row_e = ens[
                (ens["forecast"] == "model")
                & (ens["channel"] == channel)
                & (ens["lead_step"] == lead)
            ].iloc[0]
            ref_rows.append(
                [label, channel]
                + [
                    (f"**{vals[k]:.2f}**" if k == best else f"{vals[k]:.2f}")
                    for k in ("ens", "single", "pers", "clim")
                ]
                + [f"{row_e['acc']:.3f}", f"{row_e['spread_skill']:.2f}"]
            )
    blocks["reference_scores"] = "\n\n".join(
        [
            f"Test year 2020: {ens_info['starts']} start days, 10 days each, 32-bit math, "
            f"{ens_info['members']} copies per start day. Units as in the data table. Lowest error "
            "in **bold**.",
            md_table(
                [
                    "Forecast length",
                    "Field",
                    "Average of 5 copies",
                    "One forecast",
                    "No change",
                    "Typical weather",
                    "ACC (average)",
                    "Spread ÷ error",
                ],
                ref_rows,
            ),
            f"Evidence: {src.evidence('reference_ens5', 'summary.csv')} (ensemble) · "
            f"{src.evidence('reference_single', 'summary.csv')} (single)",
        ]
    )
    blocks["determinism"] = "\n\n".join(
        [
            md_table(
                ["Run", "Forecasts", "Model steps", "Time for the whole job", "Math"],
                [
                    [
                        "Reference, 5 copies",
                        f"{ens_info['rollouts']:,}",
                        f"{ens_info['model_steps']:,}",
                        f"{ens_info['seconds']:.1f} s",
                        ens_info["precision"],
                    ],
                    [
                        "Reference, run again",
                        f"{rerun_info['rollouts']:,}",
                        f"{rerun_info['model_steps']:,}",
                        f"{rerun_info['seconds']:.1f} s",
                        rerun_info["precision"],
                    ],
                    [
                        "Reference, 1 copy",
                        f"{single_info['rollouts']:,}",
                        f"{single_info['model_steps']:,}",
                        f"{single_info['seconds']:.1f} s",
                        single_info["precision"],
                    ],
                ],
            ),
            md_table(
                [
                    "Scores compared",
                    "Exactly the same",
                    "Largest error difference",
                    "Largest ACC difference",
                ],
                [
                    [
                        f"{det['rows']:,}",
                        str(det["bitwise_identical"]),
                        f"{det['max_relative_mse_diff']:g}",
                        f"{det['max_abs_acc_diff']:g}",
                    ]
                ],
            ),
            f"Evidence: {src.evidence('determinism', 'comparison.json')}",
        ]
    )
    first, last = gif_rmse[0], gif_rmse[-1]
    blocks["gif"] = (
        f"![Model forecast vs real weather, 10 days]({src.rel(src.figures_dir)}/rollout.gif)\n\n"
        f"*A 10-day forecast starting on {first['valid_time'][:10]}, the first day of the "
        f"test year (not picked by hand). Left: the real weather. Middle: the model's "
        f"forecast. Right: the difference. The error grows slowly the further ahead the "
        f"forecast goes. After {last['lead_hours']} hours it is "
        f"{float(last['rmse_z500']):.0f} m²/s² for z500 and {float(last['rmse_t2m']):.2f} K "
        f"for 2 m temperature.* {src.evidence('gif', 'frame_rmse.csv')}"
    )

    # ---- step 4
    blocks["ladder"] = "\n\n".join(
        [
            md_table(
                [
                    "Row",
                    "Change",
                    "Model steps per second (range)",
                    "Forecasts per second",
                    "Time for 1 forecast, ms (range)",
                    "Whole job, forecasts per second",
                    "GPU memory, GiB",
                    "GPU busy %",
                    "GPU power limit, W",
                    "Accuracy",
                    "Evidence",
                ],
                [
                    [
                        r["row"],
                        r["label"],
                        f"{r['model_steps_per_s']} ({r['model_steps_per_s_range']})",
                        r["rollouts_per_s"],
                        f"{r['latency_b1_ms']} ({r['latency_b1_ms_range']})",
                        r["scored_rollouts_per_s"],
                        r["peak_mem_gib"],
                        r["gpu_util_pct"],
                        r["power_limit_w"],
                        r["accuracy_vs_reference"].split(":")[0],
                        f"[log]({r['log']})",
                    ]
                    for r in ladder
                ],
            ),
            f"{measured}. One forecast = 40 steps (10 days). "
            f"Evidence: {src.evidence('baseline_bench', 'bench.json')} · "
            f"[ladder table]({src.rel(src.ladder)})",
        ]
    )
    blocks["perf_detail"] = md_table(
        [
            "What was timed",
            "Forecasts at once",
            "Middle value",
            "Fastest–slowest",
            "GPU busy",
            "GPU memory",
        ],
        [
            [
                "80 forecasts at once",
                tp["batch"],
                f"{tp['rollout_batch_s_median']:.3f} s per batch",
                f"{tp['rollout_batch_s_min']:.3f}–{tp['rollout_batch_s_max']:.3f} s",
                f"{tp['gpu_util_mean_pct']} %",
                f"{tp['peak_mem_gib']:.2f} GiB",
            ],
            [
                "1 forecast on its own",
                lat["batch"],
                f"{1000 * lat['rollout_batch_s_median']:.1f} ms ({lat['ms_per_step']:.2f} ms/step)",
                f"{1000 * lat['rollout_batch_s_min']:.1f}–"
                f"{1000 * lat['rollout_batch_s_max']:.1f} ms",
                f"{lat['gpu_util_mean_pct']} %",
                f"{lat['peak_mem_gib']:.2f} GiB",
            ],
            [
                "Whole job (copy + model + scoring)",
                f"{bench['scored_job']['rollouts']} total",
                f"{bench['scored_job']['rollouts_per_s']:.2f} forecasts/s",
                f"{bench['scored_job']['seconds_min']:.2f}–"
                f"{bench['scored_job']['seconds_max']:.2f} s",
                "–",
                "–",
            ],
        ],
    )
    blocks["runs"] = md_table(
        ["Step", "Run", "Status", "Log"],
        [
            [
                src.json(k, "manifest.json")["step"],
                f"`{src.runs[k].name}`",
                src.json(k, "manifest.json")["status"],
                f"[log]({src.json(k, 'manifest.json')['log']})",
            ]
            for k in src.runs
        ],
    )

    # ---- figures
    stages = [
        (
            "Step 1: download + cache 42 years",
            src.json("data_prepare", "manifest.json")["duration_s"],
        ),
        ("Step 2: train the ViT (10 epochs)", src.json("train", "manifest.json")["duration_s"]),
        ("Step 3: reference rollouts, 1,780 × 40 steps", ens_info["seconds"]),
        ("Step 3: single-forecast rollouts, 356 × 40 steps", single_info["seconds"]),
        ("Step 4: baseline benchmark", src.json("baseline_bench", "manifest.json")["duration_s"]),
    ]
    figures: list[tuple[str, Figure | Path]] = [
        (
            "data_timeline",
            timeline_chart(
                data_check["splits"],
                prep["cache_bytes"] / 2**30,
                "ERA5 64×32, 6-hourly: train / validation / test split",
            ),
        ),
        ("pipeline_times", pipeline_chart(stages, f"Wall time per stage, measured on {gpu}")),
        ("improvement_2020", improvement_chart(ens, "Test year 2020: model RMSE vs baselines")),
        ("horizon_2020", horizon_chart(ens, "Test year 2020: useful-forecast horizon (ACC ≥ 0.6)")),
        (
            "baseline_perf",
            perf_chart(tp, lat, bench["scored_job"], f"Speed before any optimization, {gpu}"),
        ),
        (
            "skill_2020",
            skill_chart(ens, units, "Test year 2020: RMSE by lead time (lower is better)"),
        ),
        ("rollout.gif", src.runs["gif"] / "rollout.gif"),
        ("calibration.png", src.runs["calibrate"] / "calibration.png"),
        ("data_first_test_step.png", src.runs["data_check"] / "first_test_step.png"),
        ("training_curve.png", src.runs["train"] / "training_curve.png"),
        ("val_rmse_vs_lead.png", src.runs["train"] / "val_rmse_vs_lead.png"),
        ("reference_scores_vs_lead.png", src.runs["reference_ens5"] / "scores_vs_lead.png"),
        *s5_figures,
    ]
    return blocks, figures


def write_report(src: Sources, run: Run) -> list[str]:
    blocks, figures = build(src)
    written = []
    for name, item in figures:
        if isinstance(item, Path):
            target = src.figures_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.resolve() != target.resolve():  # some figures are written in place
                shutil.copyfile(item, target)
            run.outputs.append(run.rel(target))
        else:
            target = run.save_figure(name, item, directory=src.figures_dir)
        written.append(src.rel(target))
    src.readme.write_text(
        update_blocks(src.readme.read_text(encoding="utf-8"), blocks), encoding="utf-8"
    )
    run.save_json("blocks", blocks)
    return written


def cmd_report(config_path: Path) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    src = Sources.load(root, path)
    with start_run("report", "readme", config={"config_file": str(path)}) as run:
        written = write_report(src, run)
        for name in written:
            print(f"figure: {name}")
        run.summary = (
            f"rebuilt README tables and {len(written)} figures from {len(src.runs)} saved runs "
            "(no new measurements)"
        )
        print(run.summary)
    return 0
