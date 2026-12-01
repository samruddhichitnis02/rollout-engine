"""README pieces for Step 5, speed-up 4 (CUDA graphs), built only from saved results.

Sources (configs/report.yaml, `runs`), for each graphed version <m> (see GRAPHED):
  graph_job_<m>       the full 2020 job
  graph_compare_<m>   that job vs the same job without the graph (same numbers?)
  graph_gate_<m>      accuracy check vs the FP32 reference
  graph_bench_<m>     speed benchmark
plus graph_sweep_<m> (batch 1..128, model only) for the versions in SWEEPS, and
profile_batch1 (one step with one forecast, incl. the GPU timeline).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from matplotlib.figure import Figure

from rollout_engine.report_compile import compile_chart

if TYPE_CHECKING:
    from rollout_engine.report import Sources

TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
GREY, GREEN, PURPLE = "#b8b8b8", "#00b894", "#9b59b6"
LIGHT_GREEN, LIGHT_PURPLE = "#9fe3d2", "#d2b4de"

# graphed version -> (version without the graph, bench key of that version)
GRAPHED = {
    "fp16_fp32map_compile_ro": ("fp16_fp32map_compile", "compile_bench_fp16_fp32map_compile"),
    "fp16_fp32map_compile_graph": ("fp16_fp32map_compile", "compile_bench_fp16_fp32map_compile"),
    "trt_fp16_graph": ("trt_fp16", "prec_bench_trt_fp16"),
}
SWEEPS = {  # sweep key suffix -> (line label, color, dashed = without graph)
    "fp16_fp32map_compile": ("torch.compile", GREEN, True),
    "fp16_fp32map_compile_graph": ("torch.compile + CUDA graph", GREEN, False),
    "trt_fp16": ("TensorRT", PURPLE, True),
    "trt_fp16_graph": ("TensorRT + CUDA graph", PURPLE, False),
}
SHORT = {
    "fp16_fp32map_compile": "torch.compile",
    "fp16_fp32map_compile_ro": "torch.compile, PyTorch's CUDA-graph mode",
    "fp16_fp32map_compile_graph": "torch.compile + whole step as one CUDA graph",
    "trt_fp16": "TensorRT",
    "trt_fp16_graph": "TensorRT + whole step as one CUDA graph",
}


def _ok(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [p for p in points if p["status"] == "ok"]


def sweep_chart(sweeps: dict[str, list[dict[str, Any]]], title: str) -> Figure:
    """Left: steps per second vs batch, with and without the graph.
    Right: how many times faster the graph makes each engine, per batch."""
    fig = Figure(figsize=(12, 4.4))
    ax, ax_r = fig.subplots(1, 2)
    for key, pts in sweeps.items():
        label, color, dashed = SWEEPS[key]
        ok = _ok(pts)
        ax.plot(
            [p["batch"] for p in ok],
            [p["model_steps_per_s"] for p in ok],
            color=color,
            ls="--" if dashed else "-",
            marker="o",
            ms=3.5,
            lw=1.8,
            label=label,
        )
    for plain, graphed, color in (
        ("fp16_fp32map_compile", "fp16_fp32map_compile_graph", GREEN),
        ("trt_fp16", "trt_fp16_graph", PURPLE),
    ):
        if plain in sweeps and graphed in sweeps:
            a = {p["batch"]: p["model_steps_per_s"] for p in _ok(sweeps[plain])}
            b = {p["batch"]: p["model_steps_per_s"] for p in _ok(sweeps[graphed])}
            xs = sorted(set(a) & set(b))
            ax_r.plot(
                xs,
                [b[x] / a[x] for x in xs],
                color=color,
                marker="o",
                ms=3.5,
                lw=1.8,
                label=SWEEPS[plain][0],
            )
    ax_r.axhline(1.0, color=TEXT_MUTED, lw=0.8, ls="--")
    for a_, ttl, ylab in (
        (ax, "Speed: model steps per second", "steps per second (higher is better)"),
        (ax_r, "How many times faster with the CUDA graph", "× faster"),
    ):
        a_.set_xscale("log", base=2)
        a_.set_xlabel("forecasts at once (batch size)", fontsize=9, color=TEXT_MUTED)
        a_.set_ylabel(ylab, fontsize=9, color=TEXT_MUTED)
        a_.set_title(ttl, fontsize=10, color=TEXT, loc="left")
        a_.grid(True, color=GRID, linewidth=0.8)
        a_.set_axisbelow(True)
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
        a_.tick_params(colors=TEXT_MUTED, labelsize=8)
        a_.legend(fontsize=8, frameon=False)
    ax.set_xticks([p["batch"] for p in _ok(next(iter(sweeps.values())))])
    ax.get_xaxis().set_major_formatter("{x:.0f}")
    ax_r.set_xticks(ax.get_xticks())
    ax_r.get_xaxis().set_major_formatter("{x:.0f}")
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def timeline_chart(modes: list[dict[str, Any]], window_ms: float, title: str) -> Figure:
    """When the GPU worked (bars) and when it waited (gaps), one forecast, measured."""
    fig = Figure(figsize=(12, 0.62 * len(modes) + 1.3))
    ax = fig.subplots()
    for i, m in enumerate(modes):
        spans = [(s / 1000, d / 1000) for s, d in m["timeline_us"] if s / 1000 < window_ms]
        ax.broken_barh(spans, (i - 0.32, 0.64), facecolors=m["color"], linewidth=0)
        ax.text(
            window_ms * 1.01,
            i,
            f"GPU busy {m['busy']:.0f} %",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yticks(range(len(modes)), [m["label"] for m in modes], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, window_ms * 1.13)
    ax.set_xlabel(
        "time (ms): coloured = GPU working, white = GPU waiting for the next task",
        fontsize=8,
        color=TEXT_MUTED,
    )
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    return fig


def graph_parts(src: Sources, md_table: Any) -> tuple[dict[str, str], list[tuple[str, Any]]]:
    base_speed = src.json("baseline_bench_80w", "bench.json")["throughput"]["model_steps_per_s"]
    modes = [m for m in GRAPHED if f"graph_bench_{m}" in src.runs]

    def bench(key: str) -> dict[str, Any]:
        b = src.json(key, "bench.json")
        return {
            "speed": b["throughput"]["model_steps_per_s"],
            "latency_ms": 1000 * b["latency_batch1"]["rollout_batch_s_median"],
            "util1": b["latency_batch1"]["gpu_util_mean_pct"],
            "mem": b["throughput"]["peak_mem_gib"],
        }

    plain = {GRAPHED[m][0]: bench(GRAPHED[m][1]) for m in modes}
    graphed = {m: bench(f"graph_bench_{m}") for m in modes}
    # GPU busy with one forecast, from the profiler (GPU task time / wall time per step).
    # nvidia-smi samples every 0.1 s, longer than a whole 25 ms forecast, so it is not used.
    busy: dict[str, float] = {}
    if "profile_batch1" in src.runs:
        busy = {
            r["mode"]: r["gpu_busy_pct"]
            for r in src.json("profile_batch1", "profile.json")["modes"]
        }

    def busy_text(before: str, after: str) -> str:
        if before in busy and after in busy:
            return f"{busy[before]:.0f} % → {busy[after]:.0f} %"
        return "–"

    # chart rows: each version without the graph, then with it
    color = {"fp16_fp32map_compile": (LIGHT_GREEN, GREEN), "trt_fp16": (LIGHT_PURPLE, PURPLE)}
    rows: list[dict[str, Any]] = []
    for parent in dict.fromkeys(GRAPHED[m][0] for m in modes):
        rows.append(plain[parent] | {"label": SHORT[parent], "color": color[parent][0]})
        rows += [
            graphed[m] | {"label": SHORT[m], "color": color[parent][1]}
            for m in modes
            if GRAPHED[m][0] == parent
        ]

    table_rows = []
    for m in modes:
        g = graphed[m]
        p = plain[GRAPHED[m][0]]
        gate = src.json(f"graph_gate_{m}", "gate.json")
        same = src.json(f"graph_compare_{m}", "comparison.json")
        job = src.json(f"graph_job_{m}", "rollout_info.json")
        table_rows.append(
            [
                SHORT[m],
                f"{p['latency_ms']:.0f} ms → **{g['latency_ms']:.0f} ms**",
                busy_text(GRAPHED[m][0], m),
                f"{p['speed']:,.0f} → {g['speed']:,.0f}",
                f"{g['speed'] / base_speed:.2f}×",
                f"{job['seconds']:.0f} s",
                "yes" if same["bitwise_identical"] else "no",
                "**PASS**" if gate["passed"] else "FAIL",
            ]
        )
    table = md_table(
        [
            "Version",
            "One forecast alone",
            "GPU busy, one forecast (profiler)",
            "Steps per second, 80 at once",
            "Speed vs 32-bit",
            "All of 2020",
            "Same numbers as without the graph",
            "Accuracy check",
        ],
        table_rows,
    )
    evidence = " · ".join(f"[{m}]({src.rel(src.runs[f'graph_gate_{m}'])}/gate.json)" for m in modes)

    items: list[str] = []
    for m in modes:
        p, g = plain[GRAPHED[m][0]], graphed[m]
        if m == "fp16_fp32map_compile_ro":
            continue
        items.append(
            f"**{SHORT[GRAPHED[m][0]]}: one forecast on its own takes {p['latency_ms']:.0f} ms "
            f"→ {g['latency_ms']:.0f} ms ({p['latency_ms'] / g['latency_ms']:.1f}× faster).** "
            + (
                f"The GPU is busy {busy_text(GRAPHED[m][0], m)} of the time."
                if GRAPHED[m][0] in busy and m in busy
                else ""
            )
        )
    if "fp16_fp32map_compile_ro" in modes and "fp16_fp32map_compile_graph" in modes:
        ro, wg = graphed["fp16_fp32map_compile_ro"], graphed["fp16_fp32map_compile_graph"]
        items.append(
            f"**PyTorch's own CUDA-graph mode** (`reduce-overhead`, one setting) does almost as "
            f"well: {ro['latency_ms']:.0f} ms for one forecast, vs {wg['latency_ms']:.0f} ms when "
            "our code records the whole step. PyTorch's mode records only the network; ours also "
            "records the change to 16-bit before it and the 32-bit add after it."
        )
    gains = [graphed[m]["speed"] / plain[GRAPHED[m][0]]["speed"] for m in modes]
    items.append(
        f"**With 80 forecasts at once, nothing changes** (speed ratio "
        f"{min(gains):.2f}–{max(gains):.2f}): the GPU was already busy almost all the time, so "
        "there was no waiting to remove."
    )
    if all(src.json(f"graph_compare_{m}", "comparison.json")["bitwise_identical"] for m in modes):
        items.append(
            "**The forecasts are exactly the same, bit for bit,** as without the graph, for the "
            "whole of 2020: the GPU does the same tasks in the same order."
        )

    figures: list[tuple[str, Any]] = [
        ("graph_speed", compile_chart(rows, "Speed-up 4: CUDA graphs")),
    ]
    sweeps = {
        k: src.json(f"graph_sweep_{k}", "sweep.json")["points"]
        for k in SWEEPS
        if f"graph_sweep_{k}" in src.runs
    }
    if len(sweeps) == len(SWEEPS):
        figures.append(
            ("graph_sweep", sweep_chart(sweeps, "Where CUDA graphs help: small batches"))
        )
        ratio = {}
        for p_key, g_key in (
            ("fp16_fp32map_compile", "fp16_fp32map_compile_graph"),
            ("trt_fp16", "trt_fp16_graph"),
        ):
            a = {p["batch"]: p["model_steps_per_s"] for p in _ok(sweeps[p_key])}
            b = {p["batch"]: p["model_steps_per_s"] for p in _ok(sweeps[g_key])}
            ratio[p_key] = {x: b[x] / a[x] for x in sorted(set(a) & set(b))}
        small = min(ratio["fp16_fp32map_compile"])
        large = max(ratio["fp16_fp32map_compile"])
        under = [x for x, r in ratio["fp16_fp32map_compile"].items() if r < 1.05]
        text = (
            f"**The gain shrinks as the batch grows.** With `torch.compile`, the graph is "
            f"{ratio['fp16_fp32map_compile'][small]:.1f}× faster at batch {small} but no faster "
            f"at batch {large} ({ratio['fp16_fp32map_compile'][large]:.2f}×)"
        )
        if under:
            text += f"; from batch {min(under)} on, the gain is under 5 %"
        items.append(text + ". Bigger batches make each task long enough to hide the sending.")
    if "profile_batch1" in src.runs:
        prof = src.json("profile_batch1", "profile.json")
        by = {m["mode"]: m for m in prof["modes"]}
        order = [k for k in SHORT if k in by and by[k].get("timeline_us")]
        if order:
            colors = {
                "fp16_fp32map_compile": LIGHT_GREEN,
                "fp16_fp32map_compile_ro": GREEN,
                "fp16_fp32map_compile_graph": GREEN,
                "trt_fp16": LIGHT_PURPLE,
                "trt_fp16_graph": PURPLE,
            }

            # Skip the first two steps (the profiler's own start-up delays them), start the
            # clock at the third step's first GPU task, and draw the window every row covers
            # (each row keeps the first 400 GPU tasks of the profile).
            def steady(k: str) -> list[list[float]]:
                spans = by[k]["timeline_us"][2 * round(by[k]["kernels_per_step"]) :]
                t0 = spans[0][0]
                return [[a - t0, d] for a, d in spans]

            window = min(sum(steady(k)[-1]) / 1000 for k in order)
            tl = [
                {
                    "label": SHORT[k],
                    "color": colors[k],
                    "timeline_us": steady(k),
                    "busy": by[k]["gpu_busy_pct"],
                }
                for k in order
            ]
            figures.append(
                (
                    "graph_timeline",
                    timeline_chart(
                        tl,
                        window,
                        "One forecast at a time: when the GPU works and when it waits (measured)",
                    ),
                )
            )
            pc, pg = by.get("fp16_fp32map_compile"), by.get("fp16_fp32map_compile_graph")
            if pc and pg:
                items.append(
                    f"**Per step with one forecast:** {pc['wall_ms_per_step']:.2f} ms → "
                    f"{pg['wall_ms_per_step']:.2f} ms. The GPU's own work is about the same "
                    f"({pc['kernel_ms_per_step']:.2f} vs {pg['kernel_ms_per_step']:.2f} ms); "
                    "what disappears is the waiting between tasks."
                )
    findings = [f"{i}. {text}" for i, text in enumerate(items, start=1)]
    blocks = {
        "graph_findings": "\n".join(findings),
        "graph_table": table
        + "\n\nAll at 80 W, FP16 network with the map in 32-bit. *One forecast alone*: one "
        "10-day forecast (40 steps) with nothing else running. *GPU busy*: share of each step "
        "the GPU spent working, from the profiler (one forecast, one step at a time). "
        f"Evidence: {evidence}",
    }
    return blocks, figures
