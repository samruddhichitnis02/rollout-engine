"""Accuracy gate: a faster version only counts if its forecasts score like the FP32 reference.

The candidate must run the SAME forecasts as the reference (same starts, members, seed,
steps). It is compared at two levels:

1. Headline scores (what the README reports): for every forecast type, channel and lead,
   the year-mean RMSE and ACC. Limits: relative RMSE change <= max_rel_rmse, absolute ACC
   change <= max_abs_acc.  This decides PASS / FAIL.
2. Row by row (each start date): bitwise identical? largest relative MSE change? Reported,
   not gated: tiny rounding differences grow over a 10-day rollout for single dates, but
   must average out in the headline scores.

Limits live in configs/gate.yaml and are fixed before any speed-up is measured.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rollout_engine.engine.shards import KEYS, compare_scores, summarize

DEFAULT_GATE_CONFIG = Path("configs") / "gate.yaml"


@dataclass(frozen=True)
class GateLimits:
    max_rel_rmse: float
    max_abs_acc: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_gate_limits(path: Path) -> GateLimits:
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    limits = GateLimits(float(raw["max_rel_rmse"]), float(raw["max_abs_acc"]))
    if limits.max_rel_rmse < 0 or limits.max_abs_acc < 0:
        raise ValueError("gate limits must be >= 0")
    return limits


def headline_diff(reference: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Per (forecast, lead, channel): reference vs candidate year-mean RMSE and ACC."""
    ref, cand = summarize(reference), summarize(candidate)
    both = ref.merge(cand, on=KEYS, suffixes=("_ref", "_cand"), validate="one_to_one")
    both["rel_rmse_diff"] = (both["rmse_cand"] - both["rmse_ref"]).abs() / both["rmse_ref"]
    both["abs_acc_diff"] = (both["acc_cand"] - both["acc_ref"]).abs()
    cols = KEYS + ["rmse_ref", "rmse_cand", "rel_rmse_diff", "acc_ref", "acc_cand", "abs_acc_diff"]
    out: pd.DataFrame = both[cols]
    return out


def evaluate_gate(
    reference: pd.DataFrame, candidate: pd.DataFrame, limits: GateLimits
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows = compare_scores(reference, candidate)
    if not rows["same_rows"]:
        return {
            "passed": False,
            "reason": "different forecasts (rows do not match)",
        }, pd.DataFrame()
    diff = headline_diff(reference, candidate)
    model = diff[diff["forecast"] == "model"].reset_index(drop=True)
    worst_rmse = model.iloc[int(np.argmax(model["rel_rmse_diff"].to_numpy()))]
    acc = model["abs_acc_diff"].fillna(0.0)
    worst_acc = model.iloc[int(np.argmax(acc.to_numpy()))]
    max_rel_rmse = float(model["rel_rmse_diff"].max())
    max_abs_acc = float(np.nan_to_num(acc.max()))
    passed = max_rel_rmse <= limits.max_rel_rmse and max_abs_acc <= limits.max_abs_acc
    result = {
        "passed": bool(passed),
        "limits": limits.to_dict(),
        "headline": {
            "max_rel_rmse_diff": max_rel_rmse,
            "worst_rmse_at": {
                "channel": worst_rmse["channel"],
                "lead_hours": int(worst_rmse["lead_hours"]),
            },
            "max_abs_acc_diff": max_abs_acc,
            "worst_acc_at": {
                "channel": worst_acc["channel"],
                "lead_hours": int(worst_acc["lead_hours"]),
            },
            "z500_day5_rmse": _at(model, "z500", 120),
        },
        "rows": rows,
    }
    return result, diff


def _at(model: pd.DataFrame, channel: str, lead_hours: int) -> dict[str, float] | None:
    hit = model[(model["channel"] == channel) & (model["lead_hours"] == lead_hours)]
    if hit.empty:
        return None
    row = hit.iloc[0]
    return {"reference": float(row["rmse_ref"]), "candidate": float(row["rmse_cand"])}


def gate_text(result: dict[str, Any]) -> str:
    """One short line for the ladder table / README."""
    if "headline" not in result:
        return f"FAIL: {result.get('reason', 'unknown')}"
    h, r = result["headline"], result["rows"]
    verdict = "PASS" if result["passed"] else "FAIL"
    exact = "bitwise identical" if r["bitwise_identical"] else "not bitwise identical"
    return (
        f"{verdict}: {exact}; max RMSE change {100 * h['max_rel_rmse_diff']:.3g} %, "
        f"max ACC change {h['max_abs_acc_diff']:.2g}"
    )
