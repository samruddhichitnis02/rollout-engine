"""SmoothQuant (Xiao et al., 2023): make activations easier to round to INT8.

With one INT8 scale per activation tensor, a few channels with very large values force a
large scale, and the many small values in other channels lose most of their bits.
SmoothQuant divides each input channel j of a linear layer by s_j and multiplies the
matching weight column by s_j:

    y = (x / s) @ (W * s).T       (exactly the same result in exact math)
    s_j = max|x_j| ** alpha / max|W_j| ** (1 - alpha)

so part of the "hard to round" size moves from the activations into the weights, which
have one scale per output channel and handle it better. The division by s is folded into
the layer that produces x, so no extra work is added at run time:

* qkv, mlp.0, head:  x comes from a LayerNorm   -> divide its weight and bias by s
* attn.proj:         x is softmax(QK^T) V       -> divide the V rows of qkv by s
* mlp.2:             x comes from GELU (not linear) -> left as is

This module knows the WeatherViT layout (models/vit.py).
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from rollout_engine.models import StepModel


def channel_amax(
    model: StepModel, samples: torch.Tensor, device: torch.device, batch: int = 64
) -> dict[str, torch.Tensor]:
    """Per-input-channel max |x| of every Linear layer over the calibration samples."""
    stats: dict[str, torch.Tensor] = {}
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):

            def hook(_m: nn.Module, args: tuple[Any, ...], name: str = name) -> None:
                x = args[0].detach().abs()
                amax = x.reshape(-1, x.shape[-1]).amax(dim=0).float().cpu()
                stats[name] = torch.maximum(stats[name], amax) if name in stats else amax

            hooks.append(module.register_forward_pre_hook(hook))
    model = model.to(device).eval()
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            model.delta(samples[i : i + batch].to(device))
    for h in hooks:
        h.remove()
    return stats


def _scale(act: torch.Tensor, weight: torch.Tensor, alpha: float) -> torch.Tensor:
    w = weight.detach().abs().amax(dim=0).float().cpu()  # per input channel
    s = act.clamp(min=1e-5) ** alpha / w.clamp(min=1e-5) ** (1 - alpha)
    return s.clamp(min=1e-5)


@torch.no_grad()
def smooth(model: StepModel, amax: dict[str, torch.Tensor], alpha: float) -> StepModel:
    """A smoothed copy of a WeatherViT: same outputs in exact math, easier INT8 inputs."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    out: Any = copy.deepcopy(model).cpu().float()
    blocks: Any = out.blocks
    dim = int(out.head.in_features)

    def fold_norm(norm: Any, linear: Any, name: str) -> None:
        s = _scale(amax[name], linear.weight, alpha)
        norm.weight.div_(s)
        norm.bias.div_(s)
        linear.weight.mul_(s)  # (out, in): scales input column j by s_j

    for i, block in enumerate(blocks):
        fold_norm(block.norm1, block.attn.qkv, f"blocks.{i}.attn.qkv")
        fold_norm(block.norm2, block.mlp[0], f"blocks.{i}.mlp.0")
        # proj input = attention output = softmax(QK^T) V; V comes from rows 2d..3d of qkv.
        s = _scale(amax[f"blocks.{i}.attn.proj"], block.attn.proj.weight, alpha)
        qkv = block.attn.qkv
        qkv.weight[2 * dim : 3 * dim].div_(s.view(-1, 1))
        qkv.bias[2 * dim : 3 * dim].div_(s)
        block.attn.proj.weight.mul_(s)
    fold_norm(out.norm, out.head, "head")
    smoothed: StepModel = out
    return smoothed
