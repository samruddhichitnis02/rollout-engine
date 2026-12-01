"""`rollout-engine profile`: where the GPU time of one rollout step goes, per number format.

For each format, one batch of forecasts takes `warmup` untimed steps, then:
* `timed_steps` steps timed with CUDA events          -> wall time per step,
* `profiled_steps` steps under torch.profiler (CUPTI) -> every GPU kernel: name, time.

Kernels are sorted into kinds by name (matmul, attention, layer norm, copies and type
conversions, TensorRT fused kernels, other element-wise work). The FLOPs of one step are
counted from the model's shape (matmuls and attention only), so the achieved TFLOPS can be
compared with the peaks measured in Step 0.

Profiling adds overhead to the CPU side, so the wall time comes from the separate timed
steps, and only kernel times (GPU side) come from the profiler.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import torch
import yaml
from matplotlib.figure import Figure
from torch.autograd.profiler_util import DeviceType  # type: ignore[attr-defined]

from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.engine.commands import enable_determinism
from rollout_engine.engine.numerics import Numerics, Stepper, parse_numerics
from rollout_engine.engine.rollout import load_rollout_data
from rollout_engine.hardware import gpu_identity, gpu_state, power_cap_warning
from rollout_engine.models import StepModel, load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.training import sha256

# Order matters: the first matching pattern wins.
KINDS: list[tuple[str, str]] = [
    ("TensorRT fused", r"myl|myelin|__myl"),
    ("attention", r"fmha|flash|attention|attn|mha|softmax"),
    ("matmul", r"gemm|xmma|cutlass|cublas|matmul|s16816|s1688|i8816|hmma|imma|wgrad|dgrad|conv"),
    ("layer norm", r"layer_?norm|layernorm"),
    ("copy / convert", r"copy|cast|convert|_to_|memcpy|memset|cat"),
    ("other element-wise", r".*"),
]
DISPLAY = {  # plain names for charts
    "matmul": "matrix math",
    "attention": "attention",
    "layer norm": "layer norm",
    "copy / convert": "copying / converting numbers",
    "other element-wise": "other small steps",
    "TensorRT fused": "TensorRT combined steps",
}
KIND_COLORS = {
    "matmul": "#257de0",
    "attention": "#00b894",
    "layer norm": "#f2a600",
    "copy / convert": "#9b9b9b",
    "other element-wise": "#f47230",
    "TensorRT fused": "#9b59b6",
}


def kernel_kind(name: str) -> str:
    low = name.lower()
    for kind, pattern in KINDS:
        if re.search(pattern, low):
            return kind
    return "other element-wise"


def step_flops(model: StepModel, batch: int) -> float:
    """Matmul + attention FLOPs of one step (multiply-add = 2 FLOPs). WeatherViT shape."""
    cfg = model.config()
    height, width = cfg["grid"]
    p, d, c = int(cfg["patch"]), int(cfg["dim"]), int(cfg["channels"])
    n = (height // p) * (width // p)  # tokens
    hidden = int(d * float(cfg["mlp_ratio"]))
    per_block = 2 * n * (3 * d * d + d * d + 2 * d * hidden) + 2 * 2 * n * n * d
    embed = 2 * n * d * (c + int(cfg["n_static"])) * p * p
    head = 2 * n * d * c * p * p
    return float(batch * (int(cfg["depth"]) * per_block + embed + head))


def _timeline(spans: list[tuple[float, float]], keep: int = 400) -> list[list[float]]:
    """The first `keep` GPU tasks of the profiled steps, as [start, length] in us from the
    first task (to draw when the GPU worked and when it waited)."""
    spans = sorted(spans)[:keep]
    if not spans:
        return []
    t0 = spans[0][0]
    return [[round(a - t0, 2), round(b - a, 2)] for a, b in spans]


def profile_mode(
    model: StepModel,
    numerics: Numerics,
    x0: torch.Tensor,
    warmup: int,
    timed_steps: int,
    profiled_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    stepper = Stepper(model, numerics, device)
    state = stepper.prepare(x0)
    for _ in range(warmup):
        state = stepper.step(state)
    torch.cuda.synchronize(device)
    times = []
    for _ in range(timed_steps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        state = stepper.step(state)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))  # ms
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(profiled_steps):
            state = stepper.step(state)
        torch.cuda.synchronize(device)
    kernels: dict[str, dict[str, float]] = {}
    spans: list[tuple[float, float]] = []  # GPU timeline: (start, end) of every task, in us
    for evt in prof.events():
        if evt.device_type != DeviceType.CUDA:
            continue
        spans.append((evt.time_range.start, evt.time_range.end))
        k = kernels.setdefault(evt.name, {"count": 0.0, "us": 0.0})
        k["count"] += 1
        k["us"] += evt.time_range.elapsed_us()
    by_kind: dict[str, float] = {}
    for name, k in kernels.items():
        kind = kernel_kind(name)
        by_kind[kind] = by_kind.get(kind, 0.0) + k["us"] / 1000 / profiled_steps
    top = sorted(kernels.items(), key=lambda kv: -kv[1]["us"])[:12]
    return {
        "wall_ms_per_step": statistics.median(times),
        "wall_ms_range": [min(times), max(times)],
        "kernels_per_step": sum(k["count"] for k in kernels.values()) / profiled_steps,
        "kernel_ms_per_step": sum(by_kind.values()),
        "ms_by_kind": by_kind,
        "timeline_us": _timeline(spans),
        "top_kernels": [
            {
                "name": n[:120],
                "kind": kernel_kind(n),
                "count_per_step": k["count"] / profiled_steps,
                "ms_per_step": k["us"] / 1000 / profiled_steps,
            }
            for n, k in top
        ],
    }


def profile_chart(rows: list[dict[str, Any]], title: str) -> Figure:
    """Stacked bars: GPU time per step by kind of work, one bar per format."""
    fig = Figure(figsize=(10, 0.62 * len(rows) + 1.6))
    ax = fig.subplots()
    kinds = [k for k, _ in KINDS if any(k in r["ms_by_kind"] for r in rows)]
    for i, r in enumerate(rows):
        left = 0.0
        for kind in kinds:
            ms = r["ms_by_kind"].get(kind, 0.0)
            if ms <= 0:
                continue
            ax.barh(
                i,
                ms,
                left=left,
                color=KIND_COLORS[kind],
                height=0.6,
                label=DISPLAY.get(kind, kind)
                if i == 0 or kind not in rows[0]["ms_by_kind"]
                else None,
            )
            left += ms
        ax.text(
            left + 1,
            i,
            f"{r['wall_ms_per_step']:.1f} ms per step · {r['kernels_per_step']:.0f} GPU tasks · "
            f"{r['tflops']:.1f} TFLOPS",
            va="center",
            fontsize=8,
            color="#1f1f1f",
        )
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["kernel_ms_per_step"] for r in rows) * 1.9)
    ax.set_xlabel("GPU time per step (80 forecasts at once), ms", fontsize=9, color="#6b6b6b")
    handles, labels = ax.get_legend_handles_labels()
    seen = dict(zip(labels, handles, strict=True))
    ax.legend(
        seen.values(),
        seen.keys(),
        frameon=False,
        fontsize=8,
        ncol=len(seen),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#6b6b6b", labelsize=8)
    ax.set_title(title, fontsize=10.5, color="#1f1f1f", loc="left")
    fig.tight_layout()
    return fig


def cmd_profile(config_path: Path, device_name: str) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    enable_determinism()
    with start_run(int(raw.get("step", 5)), str(raw["name"]), config=raw) as run:
        device = torch.device(device_name)
        if device.type != "cuda":
            raise RuntimeError("profiling needs a CUDA GPU")
        checkpoint = root / raw["checkpoint"]
        digest = sha256(checkpoint)
        if raw.get("checkpoint_sha256") and digest != raw["checkpoint_sha256"]:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, _ = load_checkpoint(checkpoint)
        model.to(device).eval()
        _, data_cfg = resolve_config(Path(raw["data_config"]))
        data = load_rollout_data(Era5Cache.open(data_cfg.cache_dir), "test")
        batch = int(raw["batch"])
        x0 = data.series[torch.arange(batch) % data.series.shape[0]].to(device)
        hw = json.loads((root / raw["hardware"]).read_text(encoding="utf-8"))
        peaks = {k: v["value"] for k, v in hw["peaks"]["matmul_tflops"].items()}  # Step 0
        flops = step_flops(model, batch)
        state_before = gpu_state()
        warning = power_cap_warning(state_before)
        if warning:
            print(warning)
        rows = []
        for spec in raw["modes"]:
            numerics = parse_numerics(spec)
            r = profile_mode(
                model,
                numerics,
                x0,
                int(raw["warmup"]),
                int(raw["timed_steps"]),
                int(raw["profiled_steps"]),
                device,
            )
            r["mode"] = numerics.name
            r["label"] = numerics.label
            r["gpu_busy_pct"] = 100 * min(1.0, r["kernel_ms_per_step"] / r["wall_ms_per_step"])
            r["tflops"] = flops / (r["wall_ms_per_step"] / 1000) / 1e12
            peak = peaks.get(numerics.math)
            r["peak_tflops"] = peak
            r["pct_of_peak"] = 100 * r["tflops"] / peak if peak else None
            rows.append(r)
            print(
                f"  {numerics.name:<16} {r['wall_ms_per_step']:7.2f} ms/step, "
                f"{r['kernels_per_step']:5.0f} kernels/step, GPU busy {r['gpu_busy_pct']:5.1f} %, "
                f"{r['tflops']:5.2f} TFLOPS"
                + (f" ({r['pct_of_peak']:.0f} % of {peak} peak)" if peak else "")
                + "  | "
                + ", ".join(f"{k} {v:.2f}" for k, v in r["ms_by_kind"].items())
            )
        run.save_json(
            "profile",
            {
                "gpu": gpu_identity().get("name"),
                "batch": batch,
                "flops_per_step": flops,
                "flops_note": "matmuls + attention only, counted from the model shape",
                "gpu_state_before": state_before,
                "gpu_state_after": gpu_state(),
                "power_cap_warning": warning,
                "modes": rows,
            },
        )
        run.save_csv(
            "profile_summary",
            [
                {
                    k: r[k]
                    for k in (
                        "mode",
                        "label",
                        "wall_ms_per_step",
                        "kernels_per_step",
                        "kernel_ms_per_step",
                        "gpu_busy_pct",
                        "tflops",
                        "pct_of_peak",
                    )
                }
                | {f"ms_{k}": round(v, 4) for k, v in r["ms_by_kind"].items()}
                for r in rows
            ],
        )
        run.save_figure("profile", profile_chart(rows, "Where the GPU time of one step goes"))
        run.summary = "profile (ms/step, kernels/step): " + ", ".join(
            f"{r['mode']} {r['wall_ms_per_step']:.1f} ms / {r['kernels_per_step']:.0f}"
            for r in rows
        )
    return 0
