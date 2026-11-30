"""A compact Vision-Transformer forecaster (ViT-style), sized for a 6 GB GPU.

How it works, for a 32 x 64 grid with patch size 2:
1. Add the static fields (land-sea mask, orography) as extra input channels.
2. Cut the map into 2 x 2 patches -> 16 x 32 = 512 tokens (like words in an LLM).
3. Run `depth` standard pre-norm transformer blocks (self-attention + MLP).
4. Turn every token back into its 2 x 2 patch of *changes* for each channel.
5. next state = state + change * residual_scale.

Predicting the change (not the whole new state) is easier to learn: at a 6-hour
step the weather moves only a little. `residual_scale` = (std of 6-h change) /
(std of state) per channel, so the network's outputs are about unit size.
The output layer starts at zero, so an untrained model equals persistence.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from rollout_engine.models.base import StepModel, register_model


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).view(batch, tokens, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (batch, heads, tokens, head_dim)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


@register_model("vit")
class WeatherViT(StepModel):
    static: torch.Tensor  # buffers, declared so type checkers know they are tensors
    residual_scale: torch.Tensor

    def __init__(
        self,
        channels: int = 5,
        n_static: int = 2,
        grid: tuple[int, int] | list[int] = (32, 64),
        patch: int = 2,
        dim: int = 256,
        depth: int = 6,
        heads: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        height, width = (int(g) for g in grid)
        if height % patch or width % patch:
            raise ValueError("grid must be divisible by patch")
        self._config = {
            "channels": channels,
            "n_static": n_static,
            "grid": [height, width],
            "patch": patch,
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "mlp_ratio": mlp_ratio,
        }
        self.channels = channels
        self.patch = patch
        self.tokens_h, self.tokens_w = height // patch, width // patch
        # Data-dependent constants; filled by set_data_constants() and saved in checkpoints.
        self.register_buffer("static", torch.zeros(n_static, height, width))
        self.register_buffer("residual_scale", torch.ones(channels))

        self.embed = nn.Conv2d(channels + n_static, dim, kernel_size=patch, stride=patch)
        self.position = nn.Parameter(torch.zeros(1, self.tokens_h * self.tokens_w, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, channels * patch * patch)
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.zeros_(self.head.weight)  # start as persistence
        nn.init.zeros_(self.head.bias)

    def set_data_constants(self, static: torch.Tensor, residual_scale: torch.Tensor) -> None:
        """Normalized static fields (S, H, W) and per-channel change scale (C,)."""
        self.static.copy_(static)
        self.residual_scale.copy_(residual_scale)

    def config(self) -> dict[str, Any]:
        return dict(self._config)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return state + self.delta(state)

    def delta(self, state: torch.Tensor) -> torch.Tensor:
        """The 6-hour change only (already scaled): next state = state + delta(state)."""
        batch = state.shape[0]
        static = self.static.to(state.dtype).expand(batch, -1, -1, -1)
        x = self.embed(torch.cat([state, static], dim=1))  # (B, dim, H/p, W/p)
        x = x.flatten(2).transpose(1, 2) + self.position  # (B, tokens, dim)
        for block in self.blocks:
            x = block(x)
        x = self.head(self.norm(x))  # (B, tokens, C * p * p)
        p, c = self.patch, self.channels
        change = (
            x.view(batch, self.tokens_h, self.tokens_w, c, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, c, self.tokens_h * p, self.tokens_w * p)
        )
        return change * self.residual_scale.view(1, -1, 1, 1).to(change.dtype)
