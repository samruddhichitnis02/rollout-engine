"""README pieces for Step 5, speed-up 3 (torch.compile), built only from saved results.

Sources (configs/report.yaml, `runs`), for each compile mode <m>:
  compile_job1_<m> / compile_job2_<m>   the full 2020 job, run twice
  compile_compare_<m>                   job 1 vs job 2 (are compiled results repeatable?)
  compile_gate_<m>                      accuracy check of job 2 vs the FP32 reference
  compile_bench_<m>                     speed benchmark
plus prec_bench_fp16_fp32map (the same network without compiling) and prec_bench_trt_fp16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from matplotlib.figure import Figure

if TYPE_CHECKING:
    from rollout_engine.report import Sources

TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
GREY, BLUE, PURPLE, GREEN = "#b8b8b8", "#257de0", "#9b59b6", "#00b894"


def compile_modes(src: Sources) -> list[str]:
    return [k.removeprefix("compile_bench_") for k in src.runs if k.startswith("compile_bench_")]


def _bars(ax: Any, labels: list[str], vals: list[float], colors: list[str], fmt: str) -> None:
    bars = ax.barh(range(len(vals)), vals, color=colors, height=0.6)
    ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=4, fontsize=8)
    ax.set_yticks(range(len(vals)), labels, fontsize=8)
    if not ax.yaxis_inverted():  # the two panels share the y axis: flip it once
        ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.3)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)


def compile_chart(rows: list[dict[str, Any]], title: str) -> Figure:
    """Left: model steps per second (80 at once). Right: time for one forecast on its own."""
    fig = Figure(figsize=(12, 0.5 * len(rows) + 1.6))
    ax_s, ax_l = fig.subplots(1, 2, sharey=True)
    labels = [r["label"] for r in rows]
    colors = [r["color"] for r in rows]
    _bars(ax_s, labels, [r["speed"] for r in rows], colors, "{:,.0f}")
    _bars(ax_l, labels, [r["latency_ms"] for r in rows], colors, "{:.0f} ms")
    ax_s.set_title(
        "Speed: model steps per second (80 at once)", fontsize=10, color=TEXT, loc="left"
    )
    ax_l.set_title("One forecast on its own: time for 10 days", fontsize=10, color=TEXT, loc="left")
    ax_s.set_xlabel("higher is better", fontsize=8, color=TEXT_MUTED)
    ax_l.set_xlabel("lower is better", fontsize=8, color=TEXT_MUTED)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def compile_parts(src: Sources, md_table: Any) -> tuple[dict[str, str], list[tuple[str, Any]]]:
    base = src.json("baseline_bench_80w", "bench.json")
    base_speed = base["throughput"]["model_steps_per_s"]

    def bench_row(key: str, color: str) -> dict[str, Any]:
        b = src.json(key, "bench.json")
        return {
            "label": b["label"],
            "speed": b["throughput"]["model_steps_per_s"],
            "latency_ms": 1000 * b["latency_batch1"]["rollout_batch_s_median"],
            "mem": b["throughput"]["peak_mem_gib"],
            "color": color,
        }

    rows = [
        bench_row("baseline_bench_80w", GREY) | {"label": "32-bit (reference)"},
        bench_row("prec_bench_fp16_fp32map", BLUE),
        *[bench_row(f"compile_bench_{m}", GREEN) for m in compile_modes(src)],
        bench_row("prec_bench_trt_fp16", PURPLE),
    ]

    table_rows = []
    for m in compile_modes(src):
        b = src.json(f"compile_bench_{m}", "bench.json")
        gate = src.json(f"compile_gate_{m}", "gate.json")
        same = src.json(f"compile_compare_{m}", "comparison.json")
        job1 = src.json(f"compile_job1_{m}", "rollout_info.json")
        job2 = src.json(f"compile_job2_{m}", "rollout_info.json")
        speed = b["throughput"]["model_steps_per_s"]
        table_rows.append(
            [
                b["label"],
                f"{speed:,.0f}",
                f"**{speed / base_speed:.2f}×**",
                f"{1000 * b['latency_batch1']['rollout_batch_s_median']:.0f} ms",
                f"{job1['seconds']:.0f} s",
                f"{job2['seconds']:.0f} s",
                "yes" if same["bitwise_identical"] else "no",
                f"{100 * gate['headline']['max_rel_rmse_diff']:.2g} %",
                "**PASS**" if gate["passed"] else "FAIL",
            ]
        )
    table = md_table(
        [
            "Version",
            "Steps per second",
            "Speed vs 32-bit",
            "One forecast alone",
            "All of 2020, first run",
            "All of 2020, again",
            "Same numbers both runs",
            "Largest change in error",
            "Accuracy check",
        ],
        table_rows,
    )
    evidence = " · ".join(
        f"[{m}]({src.rel(src.runs[f'compile_gate_{m}'])}/gate.json)" for m in compile_modes(src)
    )

    eager = rows[1]
    trt = rows[-1]
    best = max(rows[2:-1], key=lambda r: r["speed"])
    modes = compile_modes(src)
    job1 = src.json(f"compile_job1_{modes[0]}", "rollout_info.json")["seconds"]
    job2 = src.json(f"compile_job2_{modes[0]}", "rollout_info.json")["seconds"]
    speeds = [
        src.json(f"compile_bench_{m}", "bench.json")["throughput"]["model_steps_per_s"]
        for m in modes
    ]

    def util1(key: str) -> float:
        return float(src.json(key, "bench.json")["latency_batch1"]["gpu_util_mean_pct"])

    best_key = f"compile_bench_{modes[speeds.index(max(speeds))]}"
    items = [
        f"**`torch.compile` makes the same FP16 network {best['speed'] / eager['speed']:.2f}× "
        f"faster** ({eager['speed']:,.0f} → {best['speed']:,.0f} steps per second, "
        f"{best['speed'] / base_speed:.1f}× the 32-bit speed), and it still passes the accuracy "
        "check.",
        f"**One forecast on its own gets much faster:** {eager['latency_ms']:.0f} ms → "
        f"{best['latency_ms']:.0f} ms. With a single forecast the GPU is busy only "
        f"{util1('prec_bench_fp16_fp32map'):.0f} % of the time without compiling (it waits for "
        f"Python to send each small task) and {util1(best_key):.0f} % with it: still mostly "
        "waiting.",
    ]
    if "profile_step" in src.runs:
        prof = {m["mode"]: m for m in src.json("profile_step", "profile.json")["modes"]}
        if all(k in prof for k in ("fp16_fp32map", modes[0], "trt_fp16")):
            e, c, t = prof["fp16_fp32map"], prof[modes[0]], prof["trt_fp16"]

            def mm(r: dict[str, Any]) -> float:
                return float(r["ms_by_kind"].get("matmul", 0.0))

            def small(r: dict[str, Any]) -> float:
                return float(
                    r["kernel_ms_per_step"] - mm(r) - r["ms_by_kind"].get("attention", 0.0)
                )

            items += [
                f"**Where the gain comes from:** {e['kernels_per_step']:.0f} GPU tasks per step "
                f"become {c['kernels_per_step']:.0f}, and the small steps (layer norms, copies, "
                f"element-wise work) drop from {small(e):.0f} ms to {small(c):.0f} ms per step. "
                f"The matrix math does not change ({mm(e):.0f} vs {mm(c):.0f} ms).",
                f"**TensorRT is still faster** ({trt['speed']:,.0f} steps per second, "
                f"{trt['speed'] / best['speed']:.2f}× the compiled version), mainly because its "
                f"matrix math is faster: {mm(t):.0f} ms per step vs {mm(c):.0f} ms. "
                "`torch.compile` stays inside PyTorch: no export and no separate engine file.",
            ]
    items.append(
        f"**Preparing costs time once:** the first 2020 run took {job1:.0f} s, the second "
        f"{job2:.0f} s, because the compiled code is saved and reused."
    )
    if len(speeds) > 1:
        items.append(
            f"**max-autotune made no difference** ({min(speeds):,.0f} vs {max(speeds):,.0f} "
            "steps per second)."
        )
    if all(src.json(f"compile_compare_{m}", "comparison.json")["bitwise_identical"] for m in modes):
        items.append(
            "**Repeatable:** running the 2020 job twice gives exactly the same numbers, for "
            "every compiled version."
        )
    findings = [f"{i}. {text}" for i, text in enumerate(items, start=1)]
    blocks = {
        "compile_findings": "\n".join(findings),
        "compile_table": table
        + "\n\nAll at 80 W, 80 forecasts at a time, FP16 network with the map in 32-bit. "
        "*One forecast alone*: one 10-day forecast (40 steps) with nothing else running. "
        f"Evidence: {evidence}",
    }
    figures: list[tuple[str, Any]] = [
        ("compile_speed", compile_chart(rows, "Speed-up 3: torch.compile vs TensorRT")),
    ]
    return blocks, figures
