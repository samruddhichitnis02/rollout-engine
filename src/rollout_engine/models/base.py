"""The model interface: anything that maps state(t) -> state(t + 1 step) can plug in.

A model is a `StepModel` (a torch.nn.Module) with one job::

    next_state = model(state)      # both (batch, channels, lat, lon), normalized units

The rollout engine only ever calls this. It does not care whether the model is a
transformer, a CNN, a Fourier operator, or "copy the input" (persistence).

To add an architecture:
1. subclass StepModel and implement `forward` and `config`,
2. decorate it with @register_model("my_name"),
3. select it by name in a training config.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import torch
from torch import nn


class StepModel(nn.Module):
    """One autoregressive step on normalized state tensors of shape (B, C, H, W)."""

    name: ClassVar[str] = "base"

    def forward(self, state: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this model (JSON-friendly)."""
        raise NotImplementedError

    def delta(self, state: torch.Tensor) -> torch.Tensor:
        """The change over one step: model(state) = state + delta(state).

        Models that predict the change directly should override this, so the engine can
        add the change to a full-precision state itself (see engine/numerics.py)."""
        return self(state) - state

    def set_data_constants(self, static: torch.Tensor, residual_scale: torch.Tensor) -> None:
        """Optional: receive normalized static fields (S, H, W) and the per-channel typical
        6-hour change (C,) before training. Default: ignore them."""
        return None


_REGISTRY: dict[str, type[StepModel]] = {}
M = TypeVar("M", bound=type[StepModel])


def register_model(name: str) -> Callable[[M], M]:
    def decorator(cls: M) -> M:
        if name in _REGISTRY:
            raise ValueError(f"model name {name!r} is already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def available_models() -> list[str]:
    return sorted(_REGISTRY)


def build_model(name: str, **kwargs: Any) -> StepModel:
    if name not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {available_models()}")
    return _REGISTRY[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- checkpoints

CHECKPOINT_FORMAT = 1


def save_checkpoint(path: Path, model: StepModel, extra: dict[str, Any]) -> None:
    """Weights + everything needed to rebuild the model. Written atomically.

    `extra` must hold only plain Python types (str, int, float, bool, list, dict, None)
    so the file can be loaded safely with torch.load(weights_only=True).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_name": model.name,
        "model_config": model.config(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra,
    }
    tmp = path.with_name(path.name + ".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path, map_location: str | torch.device = "cpu"
) -> tuple[StepModel, dict[str, Any]]:
    """Rebuild the model from a checkpoint; returns (model in eval mode, extra info)."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {payload.get('format')!r}")
    model = build_model(payload["model_name"], **payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["extra"]
