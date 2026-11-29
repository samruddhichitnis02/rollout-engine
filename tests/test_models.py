"""Tests for the pluggable model interface, the ViT, and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from rollout_engine.models import (
    StepModel,
    available_models,
    build_model,
    load_checkpoint,
    register_model,
    save_checkpoint,
)
from rollout_engine.models.vit import WeatherViT


def tiny_vit() -> WeatherViT:
    return WeatherViT(channels=5, n_static=2, grid=[8, 16], patch=2, dim=32, depth=2, heads=4)


def test_builtin_models_are_registered() -> None:
    assert {"vit", "persistence"} <= set(available_models())
    with pytest.raises(KeyError, match="unknown model"):
        build_model("does-not-exist")


def test_untrained_vit_equals_persistence_and_keeps_shape() -> None:
    model = tiny_vit()
    state = torch.randn(3, 5, 8, 16)
    out = model(state)
    assert out.shape == state.shape
    torch.testing.assert_close(out, state)  # output layer starts at zero


def test_vit_learns_something_on_a_simple_shift() -> None:
    """Sanity check: a few optimizer steps reduce the loss on 'next = state shifted east'."""
    torch.manual_seed(0)
    model = tiny_vit()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(16, 5, 8, 16)
    y = torch.roll(x, shifts=1, dims=-1)
    first = float(((model(x) - y) ** 2).mean().detach())
    for _ in range(30):
        loss = ((model(x) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert float(loss) < 0.9 * first


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model = tiny_vit()
    with torch.no_grad():
        model.head.weight.normal_()  # make the output non-trivial
    model.set_data_constants(torch.randn(2, 8, 16), torch.full((5,), 0.5))
    save_checkpoint(tmp_path / "m.pt", model, {"epoch": 3, "channels": ["a", "b"]})
    loaded, extra = load_checkpoint(tmp_path / "m.pt")
    assert extra == {"epoch": 3, "channels": ["a", "b"]}
    assert not loaded.training
    state = torch.randn(2, 5, 8, 16)
    model.eval()
    torch.testing.assert_close(loaded(state), model(state))


def test_a_new_architecture_plugs_in_by_name(tmp_path: Path) -> None:
    @register_model("test-conv")
    class TinyConv(StepModel):
        def __init__(self, channels: int = 5) -> None:
            super().__init__()
            self.channels = channels
            self.conv = nn.Conv2d(channels, channels, 3, padding=1)

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            return state + self.conv(state)

        def config(self) -> dict[str, Any]:
            return {"channels": self.channels}

    model = build_model("test-conv", channels=5)
    save_checkpoint(tmp_path / "c.pt", model, {})
    loaded, _ = load_checkpoint(tmp_path / "c.pt")
    assert isinstance(loaded, TinyConv)
    with pytest.raises(ValueError, match="already registered"):
        register_model("test-conv")(TinyConv)
