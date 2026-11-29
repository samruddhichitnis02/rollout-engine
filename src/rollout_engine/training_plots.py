"""Charts for Step 2: training curve and model-vs-baselines scores."""

from __future__ import annotations

from typing import Any

from matplotlib.figure import Figure

# Fixed categorical order from the validated palette: blue, orange, aqua.
COLORS = {"model": "#257de0", "persistence": "#f47230", "climatology": "#00b894"}
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def _style(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)


def plot_training(
    history: list[dict[str, Any]], step_log: list[dict[str, Any]], title: str
) -> Figure:
    """Loss per step (training batches) and per epoch (validation), log scale."""
    fig = Figure(figsize=(8, 4.2))
    ax = fig.subplots()
    if step_log:
        ax.plot(
            [r["step"] for r in step_log],
            [r["train_loss"] for r in step_log],
            color=TRAIN_COLOR,
            linewidth=2,
            label="train (mean of last log interval)",
        )
    ax.plot(
        [r["steps"] for r in history],
        [r["val_loss"] for r in history],
        color=VAL_COLOR,
        linewidth=2,
        marker="o",
        markersize=6,
        markeredgecolor="white",
        label="validation",
    )
    for r in history[-1:]:
        ax.annotate(
            f"val {r['val_loss']:.4f}",
            xy=(r["steps"], r["val_loss"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yscale("log")
    ax.set_xlabel("training step", color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel("latitude-weighted MSE (normalized units)", color=TEXT_MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_scores(scores: list[dict[str, Any]], units: dict[str, str | None], title: str) -> Figure:
    """RMSE vs lead time: one small panel per channel, one line per forecast."""
    channels = list(dict.fromkeys(r["channel"] for r in scores))
    fig = Figure(figsize=(3.3 * len(channels), 3.4))
    axes = fig.subplots(1, len(channels), squeeze=False)[0]
    for ax, channel in zip(axes, channels, strict=True):
        for name, color in COLORS.items():
            rows = sorted(
                (r for r in scores if r["channel"] == channel and r["forecast"] == name),
                key=lambda r: r["lead_hours"],
            )
            if rows:
                ax.plot(
                    [r["lead_hours"] for r in rows],
                    [r["rmse"] for r in rows],
                    color=color,
                    linewidth=2,
                    marker="o",
                    markersize=5,
                    markeredgecolor="white",
                    label=name,
                )
        ax.set_title(channel, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("lead time (hours)", color=TEXT_MUTED, fontsize=8)
        ax.set_ylabel(f"RMSE ({units.get(channel) or ''})", color=TEXT_MUTED, fontsize=8)
        ax.set_ylim(bottom=0)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig
