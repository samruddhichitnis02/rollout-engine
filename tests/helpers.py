"""Shared test data: a tiny fake ERA5 laid out exactly like WeatherBench 2.

WB2 stores fields as (time, [level], longitude, latitude). Nothing here touches the network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

YEARS = (2001, 2002, 2003, 2004)  # 2004 is a leap year
LAT = np.array([-60.0, 0.0, 60.0])
LON = np.array([0.0, 90.0, 180.0, 270.0])
CHANNELS = [
    {"short": "z500", "variable": "geopotential", "level": 500},
    {"short": "t850", "variable": "temperature", "level": 850},
    {"short": "t2m", "variable": "2m_temperature"},
    {"short": "u10", "variable": "10m_u_component_of_wind"},
    {"short": "v10", "variable": "10m_v_component_of_wind"},
]
RUN_LOG = """# Run log

## Mistakes found and fixed

| Date | Step | What was wrong | How it was found | Fix |
|---|---|---|---|---|

## Large files kept out of git

| Date | Local path | Size | What it is |
|---|---|---|---|

## Runs

| Date | Step | What ran | Log | Result |
|---|---|---|---|---|
"""


def fake_source() -> xr.Dataset:
    times = np.arange(
        np.datetime64(f"{YEARS[0]}-01-01T00"),
        np.datetime64(f"{YEARS[-1] + 1}-01-01T00"),
        np.timedelta64(6, "h"),
    ).astype("datetime64[ns]")
    rng = np.random.default_rng(0)
    n = len(times)

    def field(*shape: int, base: float, spread: float = 1.0) -> np.ndarray:
        return (base + spread * rng.standard_normal(shape)).astype(np.float32)

    ds = xr.Dataset(
        {
            "geopotential": (  # realistic size: ~5e4 m^2 s^-2 with a spread of thousands
                ("time", "level", "longitude", "latitude"),
                field(n, 2, 4, 3, base=5e4, spread=3e3),
            ),
            "temperature": (
                ("time", "level", "longitude", "latitude"),
                field(n, 2, 4, 3, base=270),
            ),
            "2m_temperature": (("time", "longitude", "latitude"), field(n, 4, 3, base=280)),
            "10m_u_component_of_wind": (("time", "longitude", "latitude"), field(n, 4, 3, base=0)),
            "10m_v_component_of_wind": (("time", "longitude", "latitude"), field(n, 4, 3, base=0)),
            "land_sea_mask": (("longitude", "latitude"), rng.random((4, 3)).astype(np.float32)),
            "geopotential_at_surface": (("longitude", "latitude"), field(4, 3, base=100)),
        },
        coords={"time": times, "level": [500, 850], "longitude": LON, "latitude": LAT},
    )
    ds["2m_temperature"].attrs["units"] = "K"
    return ds


def fake_climatology() -> xr.Dataset:
    """Value = 100 * dayofyear + hour, so lookups are easy to check."""
    hours = np.array([0, 6, 12, 18])
    days = np.arange(1, 367)
    base = (100.0 * days[None, :] + hours[:, None]).astype(np.float32)  # (hour, dayofyear)
    flat = np.broadcast_to(base[:, :, None, None], (4, 366, 4, 3)).copy()
    levels = np.broadcast_to(base[:, :, None, None, None], (4, 366, 2, 4, 3)).copy()
    dims2 = ("hour", "dayofyear", "longitude", "latitude")
    dims3 = ("hour", "dayofyear", "level", "longitude", "latitude")
    return xr.Dataset(
        {
            "geopotential": (dims3, levels),
            "temperature": (dims3, levels),
            "2m_temperature": (dims2, flat),
            "10m_u_component_of_wind": (dims2, flat),
            "10m_v_component_of_wind": (dims2, flat),
        },
        coords={
            "hour": hours,
            "dayofyear": days,
            "level": [500, 850],
            "longitude": LON,
            "latitude": LAT,
        },
    )


def raw_config(tmp_path: Path) -> dict[str, Any]:
    return {
        "name": "fake",
        "source": str(tmp_path / "source.zarr"),
        "climatology": str(tmp_path / "clim.zarr"),
        "cache_dir": str(tmp_path / "cache"),
        "time_step_hours": 6,
        "channels": CHANNELS,
        "static": [
            {"short": "lsm", "variable": "land_sea_mask"},
            {"short": "orography", "variable": "geopotential_at_surface"},
        ],
        "splits": {"train": [2001, 2002], "val": [2003, 2003], "test": [2004, 2004]},
    }
