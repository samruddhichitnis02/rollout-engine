"""Charts for benchmark results (PNG, light background, colorblind-checked palette)."""

from __future__ import annotations

from typing import Any

from matplotlib.figure import Figure

# Fixed categorical order (validated palette): blue, orange, aqua, yellow.
MODE_COLORS = {"fp32": "#257de0", "tf32": "#f47230", "fp16": "#00b894", "bf16": "#f2a600"}
BAR_COLOR = "#257de0"
TEXT = "#1f1f1f"
TEXT_MUTED = "#6b6b6b"
GRID = "#e4e4e4"


def _style(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)


def spread_out(values: list[float], min_gap: float) -> list[float]:
    """Nudge sorted label positions upward so neighbours are at least min_gap apart."""
    placed: list[float] = []
    for v in sorted(values):
        placed.append(max(v, placed[-1] + min_gap) if placed else v)
    return placed


def _place_end_labels(ax: Any, labels: list[tuple[float, float, str]]) -> None:
    """Direct labels at line ends, pushed apart so close values never overlap."""
    if not labels:
        return
    labels = sorted(labels, key=lambda item: item[1])
    gap = 0.06 * ax.get_ylim()[1]
    ys = spread_out([y for _, y, _ in labels], gap)
    for (x, y, text), y_text in zip(labels, ys, strict=True):
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(x * 1.12, y_text),
            textcoords="data",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_ylim(top=max(ax.get_ylim()[1], ys[-1] + gap))


def plot_calibration(rows: list[dict[str, Any]], title: str) -> Figure:
    """Left: matmul TFLOPS vs matrix size per precision. Right: bandwidth bars."""
    ok = [r for r in rows if r["status"] == "ok"]
    fig = Figure(figsize=(12, 4.8))
    ax_mm, ax_bw = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})

    # --- matmul: one line per precision, whiskers = slowest..fastest trial
    end_labels: list[tuple[float, float, str]] = []  # (x, y, text) at each line's last point
    for mode, color in MODE_COLORS.items():
        pts = sorted(
            (r for r in ok if r["kind"] == "matmul" and r["mode"] == mode), key=lambda r: r["size"]
        )
        if not pts:
            continue
        xs = [r["size"] for r in pts]
        ys = [r["value_median"] for r in pts]
        lo = [r["value_median"] - r["value_worst"] for r in pts]
        hi = [r["value_best"] - r["value_median"] for r in pts]
        ax_mm.errorbar(
            xs,
            ys,
            yerr=[lo, hi],
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.2,
            capsize=3,
            elinewidth=1,
            label=mode.upper(),
        )
        end_labels.append((xs[-1], ys[-1], f"{mode.upper()}  {ys[-1]:.1f}"))
    ax_mm.set_xscale("log", base=2)
    sizes = sorted({r["size"] for r in ok if r["kind"] == "matmul"})
    ax_mm.set_xticks(sizes, [f"{int(s)}" for s in sizes])
    ax_mm.set_xlabel("Matrix size N (N x N @ N x N)", color=TEXT_MUTED, fontsize=9)
    ax_mm.set_ylabel("TFLOPS (median of trials)", color=TEXT_MUTED, fontsize=9)
    ax_mm.set_ylim(bottom=0)
    ax_mm.set_title("Dense matmul throughput", color=TEXT, fontsize=11, loc="left")
    ax_mm.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _style(ax_mm)
    if sizes:
        ax_mm.set_xlim(sizes[0] / 1.3, sizes[-1] * 2.2)  # room for end labels
    _place_end_labels(ax_mm, end_labels)

    # --- bandwidth: one bar per measurement
    names = {"d2d": "GPU memory copy", "h2d": "Host -> GPU (pinned)", "d2h": "GPU -> host (pinned)"}
    bw = [r for r in ok if r["kind"].startswith("copy_")]
    labels = [f"{names[r['mode']]}, {r['size']:g} MiB" for r in bw]
    values = [r["value_median"] for r in bw]
    ypos = list(range(len(bw)))[::-1]
    ax_bw.barh(ypos, values, color=BAR_COLOR, height=0.6)
    for y, v in zip(ypos, values, strict=True):
        ax_bw.annotate(
            f"{v:.1f}",
            xy=(v, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax_bw.set_yticks(ypos, labels)
    ax_bw.set_xlabel("GB/s (median; copy counts read + write)", color=TEXT_MUTED, fontsize=9)
    ax_bw.set_title("Memory bandwidth", color=TEXT, fontsize=11, loc="left")
    if values:
        ax_bw.set_xlim(0, max(values) * 1.18)
    _style(ax_bw)
    ax_bw.grid(False, axis="y")

    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return fig
