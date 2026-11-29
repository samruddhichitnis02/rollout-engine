"""Score shards (Parquet): one file per batch, written as soon as the batch is done.

Each row: forecast, init_time, lead_step, lead_hours, channel, mse, acc, ens_var, members.
`mse` and `ens_var` are latitude-weighted spatial means in physical units squared.

Summaries follow WeatherBench 2: RMSE = sqrt(mean over start times of mse);
ACC = mean over start times; spread = sqrt(mean over start times of ens_var).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KEYS = ["forecast", "lead_step", "lead_hours", "channel"]


def shard_path(directory: Path, index: int) -> Path:
    return directory / f"shard_{index:05d}.parquet"


def write_shard(directory: Path, index: int, columns: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "forecast": pa.array(columns["forecast"], pa.string()),
            "init_time": pa.array(np.asarray(columns["init_time"], "datetime64[ns]")),
            "lead_step": pa.array(columns["lead_step"], pa.int32()),
            "lead_hours": pa.array(columns["lead_hours"], pa.int32()),
            "channel": pa.array(columns["channel"], pa.string()),
            "mse": pa.array(columns["mse"], pa.float64()),
            "acc": pa.array(columns["acc"], pa.float64()),
            "ens_var": pa.array(columns["ens_var"], pa.float64()),
            "members": pa.array(columns["members"], pa.int32()),
        }
    )
    path = shard_path(directory, index)
    tmp = path.with_name(path.name + ".partial")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path


def read_scores(directory: Path) -> pd.DataFrame:
    files = sorted(directory.glob("shard_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no score shards in {directory}")
    frame = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    ordered: pd.DataFrame = frame.sort_values(KEYS + ["init_time"]).reset_index(drop=True)
    return ordered


def records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> list of row dicts with string keys (for CSV / JSON)."""
    return [{str(k): v for k, v in row.items()} for row in table.to_dict("records")]


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    grouped = scores.groupby(KEYS, sort=True)
    out = grouped.agg(
        mse=("mse", "mean"),
        acc=("acc", "mean"),
        ens_var=("ens_var", "mean"),
        n_starts=("init_time", "nunique"),
        members=("members", "max"),
    ).reset_index()
    out["rmse"] = np.sqrt(out["mse"])
    out["spread"] = np.sqrt(out["ens_var"])
    out["spread_skill"] = out["spread"] / out["rmse"]
    return out[KEYS + ["rmse", "acc", "spread", "spread_skill", "n_starts", "members"]]


def compare_scores(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    """Row-by-row comparison of two score tables with the same rows."""
    cols = KEYS + ["init_time"]
    left = a.sort_values(cols).reset_index(drop=True)
    right = b.sort_values(cols).reset_index(drop=True)
    if len(left) != len(right) or not left[cols].equals(right[cols]):
        return {"same_rows": False}
    mse_rel = (left["mse"] - right["mse"]).abs() / left["mse"].abs().clip(lower=1e-30)
    acc_abs = (left["acc"] - right["acc"]).abs()
    return {
        "same_rows": True,
        "rows": len(left),
        "bitwise_identical": bool(
            left["mse"].equals(right["mse"])
            and left["acc"].equals(right["acc"])
            and left["ens_var"].equals(right["ens_var"])
        ),
        "max_relative_mse_diff": float(mse_rel.max()),
        "max_abs_acc_diff": float(np.nan_to_num(acc_abs.max())),
    }
