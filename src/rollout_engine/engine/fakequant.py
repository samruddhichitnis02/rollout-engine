"""Simulated low-bit number formats ("fake quantization"): round values to exactly what a
format can hold, then keep computing in FP32.

This measures the ACCURACY of a format on any GPU. It does not make anything faster
(the math still runs in FP32); real speed needs hardware for the format.

Formats
-------
int8   symmetric integers -127..127. Weights: one scale per output channel.
       Activations: one scale per token (row), computed on the fly.
mxfp4  OCP Microscaling FP4: values on the FP4 (E2M1) grid, blocks of 32 along the
       reduction dimension share one power-of-two scale (E8M0).
nvfp4  NVIDIA FP4: FP4 (E2M1) values, blocks of 16 share one FP8 (E4M3) scale, plus one
       FP32 scale per tensor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

FORMATS = ("int8", "mxfp4", "nvfp4")
FP4_MAX = 6.0
E4M3_MAX = 448.0
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # all non-negative E2M1 values


def round_to_fp4(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest FP4 (E2M1) value; magnitudes above 6 saturate to 6."""
    grid = torch.tensor(_FP4_VALUES, device=x.device, dtype=x.dtype)
    mids = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(x.abs().clamp(max=FP4_MAX), mids)
    return torch.sign(x) * grid[idx]


def _blocks(x: torch.Tensor, block: int) -> tuple[torch.Tensor, int]:
    """(..., K) -> (..., K/block, block), padding K with zeros to a multiple of block."""
    k = x.shape[-1]
    pad = (-k) % block
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x.reshape(*x.shape[:-1], -1, block), k


def mxfp4(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    xb, k = _blocks(x.float(), block)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    # Shared exponent (OCP MX spec): floor(log2(amax)) - emax of the element format (2).
    exp = torch.floor(torch.log2(amax.clamp(min=2.0**-126))) - 2
    scale = torch.exp2(exp.clamp(-127, 127))
    q = round_to_fp4(xb / scale) * scale
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return q.reshape(*x.shape[:-1], -1)[..., :k].to(x.dtype)


def nvfp4(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    xb, k = _blocks(x.float(), block)
    tensor_amax = xb.abs().amax()
    if tensor_amax == 0:
        return torch.zeros_like(x)
    global_scale = tensor_amax / (FP4_MAX * E4M3_MAX)
    block_amax = xb.abs().amax(dim=-1, keepdim=True)
    block_scale = (block_amax / FP4_MAX / global_scale).clamp(max=E4M3_MAX)
    block_scale = block_scale.to(torch.float8_e4m3fn).float()  # stored as FP8 E4M3
    scale = block_scale * global_scale
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.where(scale > 0, round_to_fp4(xb / safe) * scale, torch.zeros_like(xb))
    return q.reshape(*x.shape[:-1], -1)[..., :k].to(x.dtype)


def int8(x: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 with one scale per row (last dim is the one that shares a scale)."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True) / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return (torch.round(xf / safe).clamp(-127, 127) * scale).to(x.dtype)


def fake_quant(x: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "int8":
        return int8(x)
    if fmt == "mxfp4":
        return mxfp4(x)
    if fmt == "nvfp4":
        return nvfp4(x)
    raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")


# --------------------------------------------------------------------------- model groups

# Named parts of a model, matched against module names (ViT naming; other models can
# use the same names or simply never ask for a group).
GROUPS = {
    "embed": r"^embed$",
    "attn": r"\.attn\.(qkv|proj)$",
    "mlp": r"\.mlp\.\d+$",
    "norm": r"(^|\.)norm\d*$",
    "head": r"^head$",
}


def module_group(name: str) -> str | None:
    for group, pattern in GROUPS.items():
        if re.search(pattern, name):
            return group
    return None


@dataclass(frozen=True)
class QuantSpec:
    fmt: str
    activations: bool  # also round the input of every quantized Linear, on the fly
    skip: tuple[str, ...] = ()  # groups left in full precision

    def __post_init__(self) -> None:
        if self.fmt not in FORMATS:
            raise ValueError(f"format must be one of {FORMATS}, got {self.fmt!r}")
        bad = set(self.skip) - set(GROUPS)
        if bad:
            raise ValueError(f"unknown groups {sorted(bad)}; known: {sorted(GROUPS)}")

    def to_dict(self) -> dict[str, Any]:
        return {"fmt": self.fmt, "activations": self.activations, "skip": list(self.skip)}


def apply_fake_quant(model: nn.Module, spec: QuantSpec) -> list[str]:
    """Round the weights of every Linear/Conv2d (in place) and, if asked, hook their inputs.

    Weights are rounded along the reduction dimension (the dimension a matmul sums over),
    which is how the formats are used by real kernels. Returns the quantized module names.
    """
    done = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear | nn.Conv2d):
            continue
        if module_group(name) in spec.skip:
            continue
        with torch.no_grad():
            w = module.weight
            flat = w.reshape(w.shape[0], -1)  # (out, reduction)
            w.copy_(fake_quant(flat, spec.fmt).reshape(w.shape))
        if spec.activations and isinstance(module, nn.Linear):
            module.register_forward_pre_hook(_quantize_input(spec.fmt))
        done.append(name)
    return done


def _quantize_input(fmt: str) -> Any:
    def hook(_module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return (fake_quant(args[0], fmt), *args[1:])

    return hook
