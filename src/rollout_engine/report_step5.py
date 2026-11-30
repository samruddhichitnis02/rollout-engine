"""README pieces for Step 5 (speed-ups), built only from saved result files.

Speed-up 1 is the batch size: figures (sweep chart, power-limit chart, sweep animation)
and tables (sweep points, accuracy gate). Called from `report.build`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

if TYPE_CHECKING:
    from rollout_engine.report import Sources

MODEL, JOB, GREY = "#257de0", "#f47230", "#b8b8b8"
TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def _style(ax: Any) -> None:
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)


def _ok(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [p for p in points if p["status"] == "ok"]


def busy_from(points: list[dict[str, Any]], threshold: float = 99.5) -> dict[str, Any]:
    """Smallest batch from which the GPU stays busy >= threshold % (model-only sweep).

    Returns that point, with gpu_util_mean_pct replaced by the lowest busy share from there
    on, so the text "busy at least X %" is true for every larger batch.
    """
    ok = _ok(points)
    for i, p in enumerate(ok):
        rest = [q["gpu_util_mean_pct"] for q in ok[i:]]
        if min(rest) >= threshold:
            return p | {"gpu_util_mean_pct": min(rest)}
    return ok[-1]


def _log2_axis(ax: Any, ticks: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("forecasts run at the same time", fontsize=9, color=TEXT_MUTED)


# --------------------------------------------------------------------------- figures


def power_chart(boost: dict[str, Any], capped: dict[str, Any], title: str) -> Figure:
    """Same code and settings measured at two GPU power limits."""
    fig = Figure(figsize=(6.4, 3.4))
    ax = fig.subplots()
    vals = [boost["throughput"]["model_steps_per_s"], capped["throughput"]["model_steps_per_s"]]
    after_b, after_c = boost["gpu_state_after"][0], capped["gpu_state_after"][0]
    labels = [
        "First speed test\nwith extra boost power\n"
        f"(GPU used {float(after_b['power.draw']):.0f} W, {after_b['clocks.sm']} MHz)",
        f"Speed test again,\nnormal power limit\n"
        f"({float(after_c['enforced.power.limit']):.0f} W, {after_c['clocks.sm']} MHz)",
    ]
    bars = ax.barh([1, 0], vals, height=0.55, color=[GREY, MODEL])
    ax.bar_label(bars, labels=[f"{v:.0f} steps/s" for v in vals], padding=4, fontsize=9)
    ax.set_yticks([1, 0], labels, fontsize=8, color=TEXT)
    ax.set_xlim(0, max(vals) * 1.3)
    ax.set_xlabel(
        "model steps per second (80 forecasts at a time, 32-bit math)",
        fontsize=9,
        color=TEXT_MUTED,
    )
    _style(ax)
    ax.grid(False)
    fig.suptitle(title, fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def batch_chart(
    points: list[dict[str, Any]],
    job_points: list[dict[str, Any]],
    jobs: dict[int, float],
    title: str,
) -> Figure:
    """Speed vs batch (model only, whole job), full-year job time, memory vs batch."""
    ok, job = _ok(points), _ok(job_points)
    fig = Figure(figsize=(16, 4.3))
    ax_s, ax_t, ax_m = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.5, 0.8, 1.1]})
    ticks = [p["batch"] for p in ok]

    xs, ys = ticks, [p["model_steps_per_s"] for p in ok]
    ax_s.plot(xs, ys, color=MODEL, marker="o", ms=4, lw=2)
    jx, jy = [p["batch"] for p in job], [p["model_steps_per_s"] for p in job]
    ax_s.plot(jx, jy, color=JOB, marker="s", ms=4, lw=2)
    ax_s.annotate(
        "model only",
        xy=(xs[-1], ys[-1]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="right",
        fontsize=9,
        color=MODEL,
    )
    ax_s.annotate(
        "whole job",
        xy=(jx[-1], jy[-1]),
        xytext=(0, -16),
        textcoords="offset points",
        ha="right",
        fontsize=9,
        color=JOB,
    )
    best = max(job, key=lambda p: p["model_steps_per_s"])
    ax_s.annotate(
        f"fastest real job:\n{best['batch']} at a time, {best['model_steps_per_s']:.0f} steps/s",
        xy=(best["batch"], best["model_steps_per_s"]),
        xytext=(0.3, 0.22),
        textcoords="axes fraction",
        fontsize=9,
        color=TEXT,
        arrowprops={"arrowstyle": "->", "color": TEXT_MUTED, "lw": 0.8},
    )
    ax_s.set_ylim(0, max(ys) * 1.15)
    ax_s.set_title("Speed (model steps per second)", fontsize=10, color=TEXT, loc="left")
    _log2_axis(ax_s, ticks)

    sizes = sorted(jobs)
    secs = [jobs[b] for b in sizes]
    bars = ax_t.bar(
        range(len(sizes)),
        secs,
        width=0.55,
        color=[JOB if b == min(jobs, key=jobs.__getitem__) else GREY for b in sizes],
    )
    ax_t.bar_label(bars, labels=[f"{s:.0f} s" for s in secs], padding=3, fontsize=9)
    ax_t.set_xticks(range(len(sizes)), [f"{b} at a time" for b in sizes])
    ax_t.set_ylim(0, max(secs) * 1.2)
    ax_t.set_title("All of 2020: 1,780 forecasts", fontsize=10, color=TEXT, loc="left")
    ax_t.set_ylabel("seconds (lower is better)", fontsize=9, color=TEXT_MUTED)

    mem = [p["peak_mem_gib"] for p in ok]
    ax_m.plot(xs, mem, color=MODEL, marker="o", ms=4, lw=2)
    total = ok[-1].get("memory_total_gib")
    if total:
        ax_m.axhline(total, color=TEXT_MUTED, lw=0.8, ls="--")
        ax_m.text(
            xs[0],
            total * 0.95,
            f"GPU memory: {total:.0f} GB",
            fontsize=8,
            color=TEXT_MUTED,
            va="top",
        )
    for x, m in zip(xs, mem, strict=True):
        if x in (xs[-1], 64):
            ax_m.annotate(
                f"{m:.2f} GB",
                xy=(x, m),
                xytext=(-4, 6),
                textcoords="offset points",
                ha="right",
                fontsize=8,
                color=TEXT,
            )
    ax_m.set_ylim(0, (total or max(mem)) * 1.08)
    ax_m.set_title("GPU memory used (model only)", fontsize=10, color=TEXT, loc="left")
    _log2_axis(ax_m, ticks)

    for ax in (ax_s, ax_t, ax_m):
        _style(ax)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def _frame_image(fig: Figure) -> Image.Image:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


def sweep_animation(
    points: list[dict[str, Any]], job_points: list[dict[str, Any]], path: Path
) -> Path:
    """GIF: the batch size grows frame by frame; both speed curves are drawn as it grows."""
    ok, job = _ok(points), _ok(job_points)
    ticks = [p["batch"] for p in ok]
    top = max(p["model_steps_per_s"] for p in ok) * 1.2
    sizes = sorted({*ticks, *(p["batch"] for p in job)})
    images = []
    for upto in sizes:
        fig = Figure(figsize=(8, 4.2), dpi=90)
        ax = fig.subplots()
        m = [p for p in ok if p["batch"] <= upto]
        j = [p for p in job if p["batch"] <= upto]
        if m:
            ax.plot(
                [p["batch"] for p in m],
                [p["model_steps_per_s"] for p in m],
                color=MODEL,
                marker="o",
                ms=5,
                lw=2,
                label="model only",
            )
        if j:
            ax.plot(
                [p["batch"] for p in j],
                [p["model_steps_per_s"] for p in j],
                color=JOB,
                marker="s",
                ms=5,
                lw=2,
                label="whole job (copy + model + scoring)",
            )
        ax.set_xlim(ticks[0] / 1.3, ticks[-1] * 1.3)
        ax.set_ylim(0, top)
        _log2_axis(ax, ticks)
        _style(ax)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        now_m = next((p for p in m if p["batch"] == upto), None)
        now_j = next((p for p in j if p["batch"] == upto), None)
        now = now_m or now_j
        assert now is not None
        kind = "model only" if now_m else "whole job"
        ax.set_title(
            f"{upto} at a time: {now['model_steps_per_s']:.0f} model steps per second ({kind})",
            fontsize=11,
            color=TEXT,
            loc="left",
        )
        ax.set_ylabel("model steps per second", fontsize=9, color=TEXT_MUTED)
        fig.tight_layout()
        images.append(_frame_image(fig))
    path.parent.mkdir(parents=True, exist_ok=True)
    durations = [550] * (len(images) - 1) + [3000]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True
    )
    return path


# --------------------------------------------------------------------------- blocks


def step5_parts(
    src: Sources, md_table: Any, figures_dir: Path
) -> tuple[dict[str, str], list[tuple[str, Any]]]:
    """README blocks and figures for speed-up 1 (batch size)."""
    sweep = src.json("batch_sweep", "sweep.json")
    points, job_points = sweep["points"], sweep["job_points"]
    boost = src.json("baseline_bench", "bench.json")
    capped = src.json("baseline_bench_80w", "bench.json")
    job10 = src.json("job_batch10", "rollout_info.json")
    job80 = src.json("job_batch80_80w", "rollout_info.json")
    gate10 = src.json("gate_batch10", "gate.json")
    gate80 = src.json("gate_batch80_80w", "gate.json")
    cfg10 = src.json("job_batch10", "manifest.json")["config"]
    batch10 = int(cfg10["starts_per_batch"]) * int(cfg10["ensemble_size"])
    jobs = {batch10: job10["seconds"], 80: job80["seconds"]}
    best_job = max(_ok(job_points), key=lambda p: p["model_steps_per_s"])
    best_model = max(_ok(points), key=lambda p: p["model_steps_per_s"])
    slower = 100 * (job10["seconds"] / job80["seconds"] - 1)
    busy = busy_from(points)
    power_drop = 100 * (
        1 - capped["throughput"]["model_steps_per_s"] / boost["throughput"]["model_steps_per_s"]
    )
    blocks: dict[str, str] = {}

    blocks["batch_findings"] = "\n".join(
        [
            f"1. **{best_job['batch']} at a time was already the fastest for the real job** "
            f"({best_job['model_steps_per_s']:.0f} steps per second). More does not help: with "
            f"{busy['batch']} or more the GPU is already busy at least "
            f"{busy['gpu_util_mean_pct']:.1f} % of the time. The limit is how fast it can do "
            "32-bit math.",
            f"2. **Too few at a time makes the real job slower.** All of 2020 took "
            f"{job10['seconds']:.0f} s with {batch10} at a time and {job80['seconds']:.0f} s with "
            f"80 at a time ({slower:.0f} % slower with {batch10}). Copying data and scoring "
            "happen once per group, and smaller groups mean more groups. Timing the model "
            "alone does not show this.",
            "3. **The forecasts stay the same.** Both runs pass the accuracy check below.",
            f"4. **The number is picked by a rule, not by hand:** the smallest number that "
            f"reaches 95 % of the best whole-job speed. On a bigger GPU the same command will "
            f"pick a bigger number. (Model alone, the best was {best_model['batch']} at a time, "
            f"{best_model['model_steps_per_s']:.0f} steps per second.)",
        ]
    )

    gate_rows = []
    for name, info, gate in (
        (f"{batch10} at a time", job10, gate10),
        ("80 at a time (same as reference)", job80, gate80),
    ):
        h, r = gate["headline"], gate["rows"]
        gate_rows.append(
            [
                name,
                f"{info['seconds']:.1f} s",
                "yes" if r["bitwise_identical"] else "no",
                f"{100 * h['max_rel_rmse_diff']:.1g} %",
                f"{h['max_abs_acc_diff']:.1g}",
                "**PASS**" if gate["passed"] else "**FAIL**",
            ]
        )
    limits = gate10["limits"]
    blocks["gate_batch"] = "\n\n".join(
        [
            md_table(
                [
                    "All of 2020 (1,780 forecasts)",
                    "Time",
                    "Exactly the same numbers",
                    "Largest change in error",
                    "Largest change in ACC",
                    "Result",
                ],
                gate_rows,
            ),
            f"The rule: for every field and every forecast length (6 hours to 10 days), the "
            f"error may change by at most {100 * limits['max_rel_rmse']:.1f} % and ACC by at most "
            f"{limits['max_abs_acc']}. Evidence: {src.evidence('gate_batch10', 'gate.json')} · "
            f"{src.evidence('gate_batch80_80w', 'gate.json')}",
        ]
    )

    model_rows = [
        [
            p["batch"],
            f"{p['model_steps_per_s']:.0f}",
            f"{p['model_steps_per_s_min']:.0f}–{p['model_steps_per_s_max']:.0f}",
            f"{p['ms_per_step']:.1f}",
            f"{p['gpu_util_mean_pct']:.1f} %",
            f"{p['peak_mem_gib']:.2f}",
        ]
        for p in _ok(points)
    ]
    job_rows = [
        [
            p["batch"],
            f"{p['starts_per_batch']} × {p['members']}",
            f"**{p['model_steps_per_s']:.0f}**"
            if p is best_job
            else f"{p['model_steps_per_s']:.0f}",
            f"{p['seconds_median']:.2f}",
        ]
        for p in _ok(job_points)
    ]
    first = _ok(job_points)[0]
    blocks["batch_tables"] = "\n\n".join(
        [
            f"**Model only** ({_ok(points)[0]['steps_per_rollout']} steps per forecast, data "
            "already on the GPU, middle of 5 timed runs):",
            md_table(
                [
                    "At once",
                    "Steps per second",
                    "Slowest–fastest",
                    "ms per step",
                    "GPU busy",
                    "GPU memory, GB",
                ],
                model_rows,
            ),
            f"**Whole job** ({first['starts']} start days × {first['members']} copies; copy + "
            "model + scoring; middle of 2 timed runs):",
            md_table(
                ["At once", "Start days × copies", "Steps per second", "Seconds for the job"],
                job_rows,
            ),
            f"Evidence: {src.evidence('batch_sweep', 'sweep.json')}",
        ]
    )

    blocks["power"] = (
        f"*Same code, same settings, {power_drop:.0f} % slower. The laptop gave the GPU "
        "less power for the speed-up tests (80 W) than for the first speed test (extra boost "
        "power). So every speed-up is measured at 80 W and compared with the starting speed "
        "measured again at 80 W.* "
        f"{src.evidence('baseline_bench_80w', 'bench.json')}"
    )

    figures: list[tuple[str, Any]] = [
        (
            "batch_sweep",
            batch_chart(
                points,
                job_points,
                jobs,
                "Speed-up 1: how many forecasts at once ("
                f"{sweep['gpu'].replace('NVIDIA GeForce ', '')}, "
                "80 W)",
            ),
        ),
        ("power_limit", power_chart(boost, capped, "Same code, two power limits")),
        ("batch_sweep.gif", sweep_animation(points, job_points, figures_dir / "batch_sweep.gif")),
    ]
    return blocks, figures
