"""Persistence: "the weather will stay exactly as it is now". A baseline, and the
simplest possible StepModel (useful for testing the engine with no learned weights)."""

from __future__ import annotations

from typing import Any

import torch

from rollout_engine.models.base import StepModel, register_model


@register_model("persistence")
class Persistence(StepModel):
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return state.clone()

    def config(self) -> dict[str, Any]:
        return {}
