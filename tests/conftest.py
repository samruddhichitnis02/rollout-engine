"""Shared pytest fixtures: a fake WeatherBench 2 dataset and a prepared local cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from helpers import fake_climatology, fake_source, raw_config
from rollout_engine.data.config import parse_data_config
from rollout_engine.data.prepare import prepare


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.delenv("ROLLOUT_ENGINE_DATA_DIR", raising=False)
    source, clim = fake_source(), fake_climatology()
    source.to_zarr(tmp_path / "source.zarr", zarr_format=2)
    clim.to_zarr(tmp_path / "clim.zarr", zarr_format=2)
    raw = raw_config(tmp_path)
    return {"tmp": tmp_path, "source": source, "raw": raw, "cfg": parse_data_config(raw)}


@pytest.fixture
def prepared(workspace: dict[str, Any]) -> dict[str, Any]:
    workspace["summary"] = prepare(workspace["cfg"], log=lambda _: None)
    return workspace
