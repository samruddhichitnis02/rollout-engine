"""Numeric precision for inference, set explicitly so a run's precision is never accidental.

* fp32: true IEEE FP32 everywhere. NOTE: PyTorch's default for cuDNN convolutions is
  TF32, so "plain" FP32 code is NOT fully FP32; we force both matmul and conv to IEEE.
* tf32: FP32 tensors, TF32 tensor-core math in matmuls and convolutions.
* bf16 / fp16: autocast (weights stay FP32; most math runs in 16-bit).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

PRECISIONS = ("fp32", "tf32", "bf16", "fp16")
_AUTOCAST = {"bf16": torch.bfloat16, "fp16": torch.float16}


@contextmanager
def precision_mode(name: str, device: torch.device) -> Iterator[None]:
    if name not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {name!r}")
    matmul = torch.backends.cuda.matmul
    conv = torch.backends.cudnn.conv  # type: ignore[attr-defined]  # missing from torch stubs
    old = (matmul.fp32_precision, conv.fp32_precision)
    fp32_math = "tf32" if name == "tf32" else "ieee"
    matmul.fp32_precision = fp32_math
    conv.fp32_precision = fp32_math
    dtype = _AUTOCAST.get(name)
    try:
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            yield
    finally:
        matmul.fp32_precision, conv.fp32_precision = old
