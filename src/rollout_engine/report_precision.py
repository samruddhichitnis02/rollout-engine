"""README pieces for Step 5, speed-up 2 (number formats), built only from saved results.

Sources (configs/report.yaml, `runs`):
  precision_study            drift of every format vs FP32 at every step (119 start days)
  prec_job_<mode>            full 2020 job (1,780 forecasts) in that format
  prec_gate_<mode>           accuracy check of that job vs the FP32 reference
  prec_bench_<mode>          speed benchmark in that format (same settings as the baseline)
  batch_sweep_trt            batch sweep again with the fastest passing format
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from rollout_engine.bench.plots import spread_out

if TYPE_CHECKING:
    from rollout_engine.report import Sources

TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
PASS, FAIL = "#00b894", "#e74c3c"
BLUE = "#257de0"
LINE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#9b59b6", "#e84393", "#2d3436"]


def _style(ax: Any, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)


def _read_csv(src: Sources, run: str, name: str) -> list[dict[str, str]]:
    with (src.runs[run] / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def measured_modes(src: Sources) -> list[str]:
    """Modes that have a speed benchmark, in the order of configs/report.yaml."""
    return [k.removeprefix("prec_bench_") for k in src.runs if k.startswith("prec_bench_")]


def gated_modes(src: Sources) -> list[str]:
    return [k.removeprefix("prec_gate_") for k in src.runs if k.startswith("prec_gate_")]


# --------------------------------------------------------------------------- charts


def tradeoff_chart(points: list[dict[str, Any]], title: str) -> Figure:
    """Speed-up vs drift after 10 days; green = passes the accuracy check, red = fails."""
    fig = Figure(figsize=(9.5, 5.0))
    ax = fig.subplots()
    for p in points:
        color = PASS if p["passed"] else FAIL
        ax.scatter(p["speedup"], p["drift"], s=70, color=color, zorder=3, edgecolor="white")
    # Labels in one column right of all dots, spread so they never overlap; thin leader lines.
    order = sorted(points, key=lambda p: math.log10(p["drift"]))
    ys = spread_out([math.log10(p["drift"]) for p in order], 0.1)
    x_text = max(p["speedup"] for p in points) + 0.5
    for p, y in zip(order, ys, strict=True):
        ax.annotate(
            f"{p['label']}  ({p['speedup']:.2f}×)",
            xy=(p["speedup"], p["drift"]),
            xytext=(x_text, 10**y),
            fontsize=8,
            color=PASS if p["passed"] else FAIL,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#c8c8c8", "lw": 0.7},
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _pos: ""))
    ax.set_ylim(min(p["drift"] for p in points) / 1.6, 10 ** (ys[-1] + 0.15))
    ax.set_yticks([t for t in (10, 20, 50, 100, 200, 500, 1000) if t < 10 ** (ys[-1] + 0.15)])
    ax.set_xlim(0.8, x_text + 3.6)
    ax.set_xlabel(
        "speed vs 32-bit (model only, 80 forecasts at once) →  faster",
        fontsize=9,
        color=TEXT_MUTED,
    )
    ax.set_ylabel(
        "z500 difference from 32-bit after 10 days, m²/s²\n← closer to 32-bit",
        fontsize=9,
        color=TEXT_MUTED,
    )
    ax.scatter([], [], color=PASS, label="passes the accuracy check")
    ax.scatter([], [], color=FAIL, label="fails the accuracy check")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    return fig


def growth_chart(
    drift: list[dict[str, str]], modes: Sequence[tuple[str, str]], title: str
) -> Figure:
    """How the difference from 32-bit grows over 10 days (z500, log scale)."""
    fig = Figure(figsize=(9.5, 4.8))
    ax = fig.subplots()
    ends = []
    ref_line: tuple[list[float], list[float]] | None = None
    for i, (mode, label) in enumerate(modes):
        rows = sorted(
            (r for r in drift if r["mode"] == mode and r["channel"] == "z500"),
            key=lambda r: int(r["lead_hours"]),
        )
        days = [int(r["lead_hours"]) / 24 for r in rows]
        vals = [float(r["drift_rmse"]) for r in rows]
        color = LINE_COLORS[i % len(LINE_COLORS)]
        ax.plot(days, vals, color=color, lw=2)
        ends.append((days[-1], vals[-1], label, color))
        ref_line = (days, [float(r["rmse_fp32"]) for r in rows])
    if ref_line:
        ax.plot(*ref_line, color=TEXT_MUTED, lw=1.2, ls="--")
        ax.text(
            0.3,
            ref_line[1][3] * 1.25,
            "the forecast's own error (32-bit vs real weather)",
            fontsize=8,
            color=TEXT_MUTED,
        )
    ends.sort(key=lambda e: math.log10(e[1]))
    ys = spread_out([math.log10(e[1]) for e in ends], 0.12)
    for (x, _v, label, color), y in zip(ends, ys, strict=True):
        ax.text(x + 0.15, 10**y, label, fontsize=8, color=color, va="center")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    ax.set_xlim(0, 14.8)
    ax.set_xlabel("forecast length, days", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("z500 difference from 32-bit, m²/s²", fontsize=9, color=TEXT_MUTED)
    _style(ax)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    return fig


def bars_chart(
    items: list[tuple[str, float, str]],
    title: str,
    xlabel: str,
    limit: float | None = None,
    log: bool = False,
) -> Figure:
    """Horizontal bars (label, value, text shown next to the bar)."""
    fig = Figure(figsize=(9.5, 0.42 * len(items) + 1.3))
    ax = fig.subplots()
    vals = [v for _, v, _ in items]
    colors = [FAIL if limit is not None and v > limit else BLUE for v in vals]
    bars = ax.barh(range(len(items)), vals, color=colors, height=0.6)
    ax.bar_label(bars, labels=[t for _, _, t in items], padding=4, fontsize=8)
    ax.set_yticks(range(len(items)), [lab for lab, _, _ in items], fontsize=8)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
        low = min(min(vals), limit if limit is not None else min(vals)) / 2
        ax.set_xlim(low, max(vals) * 30)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g} %"))
    else:
        ax.set_xlim(0, max(vals) * 1.45)
    if limit is not None:
        ax.axvline(limit, color=TEXT_MUTED, lw=1, ls="--")
        ax.text(
            limit,
            len(items) - 0.3,
            f" accuracy limit ({limit:g} %)",
            fontsize=8,
            color=TEXT_MUTED,
            va="bottom",
        )
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT_MUTED)
    _style(ax, "x")
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- blocks


def precision_parts(src: Sources, md_table: Any) -> tuple[dict[str, str], list[tuple[str, Any]]]:
    study = {r["mode"]: r for r in _read_csv(src, "precision_study", "summary.csv")}
    drift = _read_csv(src, "precision_study", "drift.csv")
    base = src.json("baseline_bench_80w", "bench.json")
    base_speed = base["throughput"]["model_steps_per_s"]
    base_job = src.json("job_batch80_80w", "rollout_info.json")["seconds"]
    label = {m: study[m]["label"] for m in study}

    rows, points = [], []
    for mode in gated_modes(src):
        gate = src.json(f"prec_gate_{mode}", "gate.json")
        job = src.json(f"prec_job_{mode}", "rollout_info.json")
        bench = (
            src.json(f"prec_bench_{mode}", "bench.json")
            if f"prec_bench_{mode}" in src.runs
            else None
        )
        speed = bench["throughput"]["model_steps_per_s"] if bench else None
        sim = mode.endswith("_sim") or "sim." in label.get(mode, "")
        h = gate["headline"]
        rows.append(
            [
                label.get(mode, mode),
                f"{speed:.0f}" if speed else "– (simulated)",
                f"**{speed / base_speed:.2f}×**" if speed else "–",
                f"{job['seconds']:.0f} s" if not sim else "– (simulated)",
                f"{bench['throughput']['peak_mem_gib']:.2f}" if bench else "–",
                f"{float(study[mode]['z500_drift_day10']):.0f}" if mode in study else "–",
                f"{100 * h['max_rel_rmse_diff']:.2g} %",
                f"{h['max_abs_acc_diff']:.2g}",
                "**PASS**" if gate["passed"] else "FAIL",
            ]
        )
        if speed and mode in study:
            points.append(
                {
                    "label": label[mode],
                    "speedup": speed / base_speed,
                    "drift": float(study[mode]["z500_drift_day10"]),
                    "passed": gate["passed"],
                }
            )
    limits = src.json(f"prec_gate_{gated_modes(src)[0]}", "gate.json")["limits"]
    blocks: dict[str, str] = {}
    blocks["precision_table"] = "\n\n".join(
        [
            md_table(
                [
                    "Number format",
                    "Steps per second",
                    "Speed vs 32-bit",
                    "All of 2020",
                    "GPU memory, GiB",
                    "z500 difference after 10 days",
                    "Largest change in error",
                    "Largest change in ACC",
                    "Accuracy check",
                ],
                [
                    [
                        "32-bit (reference)",
                        f"{base_speed:.0f}",
                        "1.00×",
                        f"{base_job:.0f} s",
                        f"{base['throughput']['peak_mem_gib']:.2f}",
                        "0",
                        "0 %",
                        "0",
                        "reference",
                    ],
                    *rows,
                ],
            ),
            "All measured at the 80 W power limit, 80 forecasts at a time. *Steps per second*: "
            "model only. *All of 2020*: the whole job (1,780 ten-day forecasts, with copying "
            "and checking). The accuracy check allows at most "
            f"{100 * limits['max_rel_rmse']:.1f} % change in error and {limits['max_abs_acc']} "
            "in ACC, for every field and every forecast length. *z500 difference*: from the "
            "precision study (119 start days). Evidence: "
            + " · ".join(
                f"[{m}]({src.rel(src.runs[f'prec_gate_{m}'])}/gate.json)" for m in gated_modes(src)
            ),
        ]
    )

    sens_modes = [m for m in study if m.startswith("bf16_fp32map_keep_")]
    ref_sens = float(study["bf16_fp32map"]["z500_drift_day10"])
    sens_items = [
        (
            study[m]["label"],
            float(study[m]["z500_drift_day10"]),
            f"{float(study[m]['z500_drift_day10']):.0f}  "
            f"({100 * (float(study[m]['z500_drift_day10']) / ref_sens - 1):+.0f} %)",
        )
        for m in ["bf16_fp32map", *sens_modes, "bf16"]
    ]
    low_modes = [m for m in ("trt_int8",) if m in study]
    low_modes += [m for m in study if m.endswith("_sim") or m.endswith("_keep_ends")]
    low_items = [
        (
            study[m]["label"],
            float(study[m]["worst_rmse_change_pct"]),
            f"{float(study[m]['worst_rmse_change_pct']):.1f} % worse",
        )
        for m in low_modes
    ]
    growth_modes = [
        (m, label[m])
        for m in (
            "bf16_all",
            "bf16_fp32map",
            "bf16",
            "fp16_all",
            "fp16_fp32map",
            "fp16",
            "trt_fp16",
            "tf32",
        )
        if m in study
    ]
    figures: list[tuple[str, Any]] = [
        (
            "precision_tradeoff",
            tradeoff_chart(points, "Speed vs accuracy: every number format, measured"),
        ),
        (
            "precision_growth",
            growth_chart(drift, growth_modes, "How far each 16-bit format drifts from 32-bit"),
        ),
        (
            "precision_parts",
            bars_chart(
                sens_items,
                "BF16 network + 32-bit map: does keeping one part in 32-bit help?",
                "z500 difference from 32-bit after 10 days, m²/s² (lower is better)",
            ),
        ),
        (
            "precision_lowbit",
            bars_chart(
                low_items,
                "8-bit and 4-bit: how much worse the forecasts get",
                "largest increase in forecast error, any field, any length "
                "(precision study, log scale)",
                limit=100 * limits["max_rel_rmse"],
                log=True,
            ),
        ),
    ]
    blocks["precision_findings"] = precision_findings(study, src, base_speed)
    return blocks, figures


def precision_findings(study: dict[str, dict[str, str]], src: Sources, base_speed: float) -> str:
    """Plain-language findings; every number is read from the study, gate and bench files."""

    def drift10(m: str) -> float:
        return float(study[m]["z500_drift_day10"])

    def speed(m: str) -> float:
        return float(src.json(f"prec_bench_{m}", "bench.json")["throughput"]["model_steps_per_s"])

    def gate(m: str) -> dict[str, Any]:
        result: dict[str, Any] = src.json(f"prec_gate_{m}", "gate.json")
        return result

    lines = []
    best = best_passing(src)
    if best:
        lines.append(
            f"1. **The fastest version that passes: {best['label']}.** "
            f"{best['speed']:,.0f} model steps per second, {best['speedup']:.1f}× the 32-bit "
            f"speed ({base_speed:.0f}). All of 2020 takes {best['job_seconds']:.0f} s instead of "
            f"{best['base_job_seconds']:.0f} s."
        )
    fp16 = [m for m in gated_modes(src) if "fp16" in m]
    bf16 = [m for m in gated_modes(src) if "bf16" in m]
    if fp16 and bf16 and "fp16_fp32map" in study and "bf16_fp32map" in study:
        fp16_pass = sum(gate(m)["passed"] for m in fp16)
        bf16_pass = sum(gate(m)["passed"] for m in bf16)
        ratio = drift10("bf16_fp32map") / drift10("fp16_fp32map")
        lines.append(
            f"2. **FP16 beats BF16 on accuracy here.** {fp16_pass} of {len(fp16)} FP16 versions "
            f"pass the accuracy check, {bf16_pass} of {len(bf16)} BF16 versions. After 10 days "
            f"FP16 is {drift10('fp16_fp32map'):.0f} m²/s² away from 32-bit, BF16 "
            f"{drift10('bf16_fp32map'):.0f} ({ratio:.0f}× more). Both have 16 bits, but FP16 "
            "uses more of them for digits and fewer for range. Our numbers are scaled to a "
            "small range, so the extra digits matter more."
        )
    if all(m in study for m in ("bf16_all", "bf16_fp32map", "fp16_all", "fp16_fp32map")):
        cut = 100 * (1 - drift10("bf16_fp32map") / drift10("bf16_all"))
        cut16 = 100 * (1 - drift10("fp16_fp32map") / drift10("fp16_all"))
        cost = max(
            100 * (1 - speed("bf16_fp32map") / speed("bf16_all")),
            100 * (1 - speed("fp16_fp32map") / speed("fp16_all")),
        )
        lines.append(
            f"3. **Keeping the map in 32-bit helps, at almost no cost.** The difference after "
            f"10 days drops by {cut:.0f} % (BF16) and {cut16:.0f} % (FP16); the speed drops by "
            f"at most {max(cost, 0):.1f} %."
        )
    if "bf16" in study and "bf16_fp32map" in study:
        lines.append(
            "4. **No single layer is the problem.** Keeping any one part in 32-bit changes "
            "little (chart below). What helps more is keeping the running totals inside the "
            "network in 32-bit, which PyTorch's autocast does: "
            f"{drift10('bf16'):.0f} vs {drift10('bf16_fp32map'):.0f} m²/s²."
        )
    if "trt_int8" in gated_modes(src) and "nvfp4_sim_keep_ends" in gated_modes(src):
        i8 = gate("trt_int8")["headline"]["max_rel_rmse_diff"]
        f4 = gate("nvfp4_sim_keep_ends")["headline"]["max_rel_rmse_diff"]
        limit = 100 * gate("trt_int8")["limits"]["max_rel_rmse"]
        sq = "trt_int8_sq0.8"
        sq_text = (
            " SmoothQuant brings this down to "
            f"{100 * gate(sq)['headline']['max_rel_rmse_diff']:.1f}"
            f" % (and runs at {speed(sq):,.0f} steps per second), still too much."
            if f"prec_gate_{sq}" in src.runs and f"prec_bench_{sq}" in src.runs
            else ""
        )
        lines.append(
            f"5. **8-bit is the fastest but not accurate enough; 4-bit is far off.** TensorRT "
            f"INT8 runs at {speed('trt_int8'):,.0f} steps per second, but changes the error by up "
            f"to {100 * i8:.1f} % (limit {limit:.1f} %).{sq_text} The best 4-bit option (NVFP4, "
            f"simulated) changes it by up to {100 * f4:.0f} %. Without retraining the model for "
            "these formats, the rounding errors pile up over the 40 steps."
        )
    if "batch_sweep_trt" in src.runs:
        sweep = src.json("batch_sweep_trt", "sweep.json")
        lines.append(
            f"6. **The best batch size did not move.** With TensorRT FP16, "
            f"{sweep['choice']['chosen_batch']} forecasts at a time is still the fastest for the "
            "whole job."
        )
    return "\n".join(lines)


def best_passing(src: Sources) -> dict[str, Any] | None:
    """The fastest measured format (model-only speed) that passes the accuracy check."""
    base = src.json("baseline_bench_80w", "bench.json")["throughput"]["model_steps_per_s"]
    best: dict[str, Any] | None = None
    for mode in measured_modes(src):
        if f"prec_gate_{mode}" not in src.runs:
            continue
        if not src.json(f"prec_gate_{mode}", "gate.json")["passed"]:
            continue
        bench = src.json(f"prec_bench_{mode}", "bench.json")
        speed = bench["throughput"]["model_steps_per_s"]
        if best is None or speed > best["speed"]:
            job = src.json(f"prec_job_{mode}", "rollout_info.json")
            best = {
                "mode": mode,
                "label": bench["label"],
                "speed": speed,
                "speedup": speed / base,
                "job_seconds": job["seconds"],
                "base_job_seconds": src.json("job_batch80_80w", "rollout_info.json")["seconds"],
            }
    return best


# --------------------------------------------------------------------------- SmoothQuant


def smoothquant_parts(src: Sources, md_table: Any) -> dict[str, str]:
    """How the SmoothQuant alpha was chosen (validation years) and the 2020 result."""
    val = _read_csv(src, "smoothquant_val", "summary.csv")
    chosen = min((r for r in val if "sq" in r["mode"]), key=lambda r: float(r["z500_drift_day10"]))
    rows = [
        [
            f"**{r['label']}**" if r is chosen else r["label"],
            f"{float(r['z500_drift_day10']):.0f}",
            f"{float(r['worst_rmse_change_pct']):.2f} %",
        ]
        for r in val
    ]
    mode = chosen["mode"]
    plain = src.json("prec_gate_trt_int8", "gate.json")
    lines = [
        md_table(
            [
                "Validation years 2018-2019",
                "z500 difference after 10 days",
                "Largest increase in error",
            ],
            rows,
        ),
        "The SmoothQuant setting (alpha) with the smallest difference on the validation "
        "years was chosen (**bold**) before looking at 2020. "
        f"Evidence: {src.evidence('smoothquant_val', 'summary.csv')}",
    ]
    if f"prec_gate_{mode}" in src.runs:
        gate = src.json(f"prec_gate_{mode}", "gate.json")
        lines.append(
            "**On 2020:** the largest change in error drops from "
            f"{100 * plain['headline']['max_rel_rmse_diff']:.2f} % (plain INT8) to "
            f"{100 * gate['headline']['max_rel_rmse_diff']:.2f} % with SmoothQuant; the limit "
            f"is {100 * gate['limits']['max_rel_rmse']:.1f} %: "
            f"**{'PASS' if gate['passed'] else 'FAIL'}**. "
            f"Evidence: {src.evidence(f'prec_gate_{mode}', 'gate.json')}"
        )
    return {"smoothquant": "\n\n".join(lines)}


# --------------------------------------------------------------------------- profile


def profile_parts(src: Sources, md_table: Any) -> tuple[dict[str, str], list[tuple[str, Any]]]:
    """Where the GPU time of one step goes, per format (from `rollout-engine profile`)."""
    import json

    from rollout_engine.step_profile import profile_chart

    prof = src.json("profile_step", "profile.json")
    modes = prof["modes"]
    by = {m["mode"]: m for m in modes}
    hw = json.loads(src.hardware.read_text(encoding="utf-8"))
    peaks = {k: v["value"] for k, v in hw["peaks"]["matmul_tflops"].items()}

    def ms(mode: str, kind: str) -> float:
        return float(by[mode]["ms_by_kind"].get(kind, 0.0))

    def rest(mode: str) -> float:
        return float(by[mode]["kernel_ms_per_step"]) - ms(mode, "matmul") - ms(mode, "attention")

    table = md_table(
        [
            "Number format",
            "ms per step",
            "GPU tasks per step",
            "Matrix math, ms",
            "Attention, ms",
            "Everything else, ms",
            "TFLOPS reached",
            "Share of the top speed",
        ],
        [
            [
                m["label"],
                f"{m['wall_ms_per_step']:.1f}",
                f"{m['kernels_per_step']:.0f}",
                f"{ms(m['mode'], 'matmul'):.1f}",
                f"{ms(m['mode'], 'attention'):.1f}",
                f"{rest(m['mode']):.1f}",
                f"{m['tflops']:.1f}",
                f"{m['pct_of_peak']:.0f} %" if m.get("pct_of_peak") else "– (no INT8 top speed)",
            ]
            for m in modes
        ],
    )
    lines = []
    if all(k in by for k in ("fp32", "fp16_fp32map", "trt_fp16")):
        f32, f16, trt = by["fp32"], by["fp16_fp32map"], by["trt_fp16"]
        lines += [
            "1. **16-bit matrix math is about as much faster as the GPU's top speeds say.** "
            f"Matrix math takes {ms('fp32', 'matmul'):.0f} ms per step in 32-bit and "
            f"{ms('fp16_fp32map', 'matmul'):.0f} ms in FP16 "
            f"({ms('fp32', 'matmul') / ms('fp16_fp32map', 'matmul'):.1f}× faster; the measured "
            f"top speeds differ by {peaks['fp16'] / peaks['fp32']:.1f}×).",
            f"2. **Attention gains much more: {ms('fp32', 'attention'):.0f} ms → "
            f"{ms('fp16_fp32map', 'attention'):.0f} ms "
            f"({ms('fp32', 'attention') / ms('fp16_fp32map', 'attention'):.0f}×).** In 32-bit, "
            f"attention was {100 * ms('fp32', 'attention') / f32['kernel_ms_per_step']:.0f} % of "
            "the step: PyTorch's fastest attention method only works in 16-bit.",
            f"3. **TensorRT combines small steps.** {f16['kernels_per_step']:.0f} GPU tasks per "
            f"step become {trt['kernels_per_step']:.0f}. Layer norms, copies and other small "
            f"steps drop from {rest('fp16_fp32map'):.0f} ms to {rest('trt_fp16'):.0f} ms, and "
            f"matrix math from {ms('fp16_fp32map', 'matmul'):.0f} to "
            f"{ms('trt_fp16', 'matmul'):.0f} ms.",
            f"4. **What is left.** TensorRT FP16 reaches {trt['tflops']:.0f} TFLOPS, "
            f"{trt['pct_of_peak']:.0f} % of the FP16 top speed measured in Step 0. The rest of "
            "the time goes to attention and the combined small steps (Step 6 measures why).",
        ]
    if "trt_int8" in by and "trt_fp16" in by:
        lines.append(
            "5. **Why INT8 helps so little:** its matrix math is faster "
            f"({ms('trt_fp16', 'matmul'):.0f} → {ms('trt_int8', 'matmul'):.0f} ms), but matrix "
            "math is only part of the step; attention and the other steps do not get faster. "
            f"So the whole step only goes from {by['trt_fp16']['wall_ms_per_step']:.1f} to "
            f"{by['trt_int8']['wall_ms_per_step']:.1f} ms."
        )
    note = (
        f"\n\nOne step, {prof['batch']} forecasts at once, 80 W. *ms per step*: middle value of "
        "timed steps without the profiler. *Matrix math / attention / everything else*: GPU "
        "time from the profiler. *TFLOPS*: matrix and attention math, counted from the "
        "model's size, divided by the time per step. Evidence: "
        + src.evidence("profile_step", "profile.json")
    )
    blocks = {"profile_findings": "\n".join(lines), "profile_table": table + note}
    figures: list[tuple[str, Any]] = [
        ("precision_profile", profile_chart(modes, "Where the GPU time of one step goes")),
    ]
    return blocks, figures
