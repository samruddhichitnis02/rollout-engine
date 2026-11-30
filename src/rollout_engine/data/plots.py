"""Map plots of weather fields, for eyeballing that the data looks like Earth."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

TEXT = "#1f1f1f"
TEXT_MUTED = "#6b6b6b"


def plot_fields(
    fields: np.ndarray,
    names: Sequence[str],
    units: Sequence[str | None],
    latitude: np.ndarray,
    longitude: np.ndarray,
    title: str,
) -> Figure:
    """One small map per channel. Winds (can be negative) use a diverging scale centred on 0."""
    n = len(names)
    fig = Figure(figsize=(4.0 * n, 2.6))
    axes = fig.subplots(1, n, squeeze=False)[0]
    extent = (
        float(longitude[0]),
        float(longitude[-1]),
        float(latitude[0]),
        float(latitude[-1]),
    )
    for ax, field, name, unit in zip(axes, fields, names, units, strict=True):
        diverging = bool(field.min() < 0 < field.max())
        if diverging:
            limit = float(np.abs(field).max())
            image = ax.imshow(
                field,
                origin="lower" if latitude[0] < latitude[-1] else "upper",
                extent=extent,
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                aspect="auto",
            )
        else:
            image = ax.imshow(
                field,
                origin="lower" if latitude[0] < latitude[-1] else "upper",
                extent=extent,
                cmap="Blues",
                aspect="auto",
            )
        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)  # vertical, beside the map
        cbar.ax.tick_params(labelsize=7, colors=TEXT_MUTED)
        cbar.set_label(unit or "", fontsize=8, color=TEXT_MUTED)
        ax.set_title(name, fontsize=10, color=TEXT, loc="left")
        ax.tick_params(labelsize=7, colors=TEXT_MUTED)
        ax.set_xlabel("longitude (deg E)", fontsize=8, color=TEXT_MUTED)
        ax.set_ylabel("latitude (deg N)", fontsize=8, color=TEXT_MUTED)
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    return fig
