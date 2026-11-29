"""Chart for rollout scores: RMSE (top row) and ACC (bottom row) vs lead time, per channel."""

from __future__ import annotations

from typing import Any

import pandas as pd
from matplotlib.figure import Figure

# Validated categorical order: blue, orange, aqua, yellow.
COLORS = {"model": "#257de0", "persistence": "#f47230", "climatology": "#00b894"}
SPREAD_COLOR = "#f2a600"
TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def _style(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)


def plot_rollout_scores(summary: pd.DataFrame, units: dict[str, str | None], title: str) -> Figure:
    present = set(summary["channel"])
    channels = [c for c in units if c in present]  # config order (z500 first), not alphabetical
    fig = Figure(figsize=(3.3 * len(channels), 6.4))
    axes = fig.subplots(2, len(channels), squeeze=False)
    for col, channel in enumerate(channels):
        rmse_ax, acc_ax = axes[0][col], axes[1][col]
        for name, color in COLORS.items():
            rows = summary[(summary["channel"] == channel) & (summary["forecast"] == name)]
            if rows.empty:
                continue
            days = rows["lead_hours"] / 24
            label = (
                "model (ensemble mean)" if name == "model" and rows["members"].max() > 1 else name
            )
            rmse_ax.plot(days, rows["rmse"], color=color, linewidth=2, label=label)
            if name != "climatology":
                acc_ax.plot(days, rows["acc"], color=color, linewidth=2, label=label)
            if name == "model" and rows["members"].max() > 1:
                rmse_ax.plot(
                    days,
                    rows["spread"],
                    color=SPREAD_COLOR,
                    linewidth=2,
                    linestyle="--",
                    label="model ensemble spread",
                )
        rmse_ax.set_title(channel, color=TEXT, fontsize=10, loc="left")
        rmse_ax.set_ylabel(f"RMSE ({units.get(channel) or ''})", color=TEXT_MUTED, fontsize=8)
        acc_ax.set_ylabel("ACC", color=TEXT_MUTED, fontsize=8)
        acc_ax.set_xlabel("lead time (days)", color=TEXT_MUTED, fontsize=8)
        rmse_ax.set_ylim(bottom=0)
        acc_ax.set_ylim(-0.1, 1.0)
        for ax in (rmse_ax, acc_ax):
            _style(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
