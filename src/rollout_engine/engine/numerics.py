"""How the numbers of one rollout step are stored and computed ("numerics").

A step is:  next_map = map + change(map)  where change() is the network (all the work).

Three independent choices:

* math   - the number format of the network's math: fp32, tf32, bf16, fp16.
* style  - "autocast": PyTorch mixed precision. Weights stay FP32; matmuls run in 16-bit;
           sensitive ops (layer norm, softmax, the residual adds) stay FP32.
           "pure": the whole network is cast to 16-bit (weights and every activation),
           except groups listed in `keep_fp32`.
* map    - how the map carried from step to step is stored:
           "fp32"  stays FP32; the 16-bit change is added to it in FP32,
           "low"   stored in the same 16-bit format as the network ("everything 16-bit"),
           "quant" rounded to the simulated format after every step.

`quant` adds a simulated low-bit format (INT8, MXFP4, NVFP4; see fakequant.py). Those
runs measure accuracy only: the math still runs in FP32, so their speed means nothing.

Presets are named here so configs, logs and charts all use the same names.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rollout_engine.engine.fakequant import (
    GROUPS,
    QuantSpec,
    apply_fake_quant,
    fake_quant,
    module_group,
)
from rollout_engine.engine.precision import precision_mode
from rollout_engine.models import StepModel

MATH = ("fp32", "tf32", "bf16", "fp16", "int8")
ENGINES = ("pytorch", "tensorrt")
# torch.compile modes without CUDA graphs ("reduce-overhead"/"max-autotune" add CUDA graphs,
# which is a separate speed-up measured on its own).
COMPILE_MODES = ("", "default", "max-autotune-no-cudagraphs")
STYLES = ("autocast", "pure")
MAPS = ("fp32", "low", "quant")
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass(frozen=True)
class Numerics:
    name: str
    math: str = "fp32"
    style: str = "autocast"
    map: str = "fp32"
    keep_fp32: tuple[str, ...] = ()
    quant: QuantSpec | None = None
    label: str = ""  # plain-language name for tables and charts
    engine: str = "pytorch"  # or "tensorrt": the network runs as a TensorRT engine
    variant: str = ""  # tensorrt only: engine variant, e.g. "sq0.5" (SmoothQuant alpha 0.5)
    compile: str = ""  # pytorch only: torch.compile mode ("" = off), see COMPILE_MODES

    def __post_init__(self) -> None:
        if self.math not in MATH or self.engine not in ENGINES:
            raise ValueError(f"math must be one of {MATH}, engine one of {ENGINES}")
        if self.compile not in COMPILE_MODES:
            raise ValueError(f"compile must be one of {COMPILE_MODES}")
        if self.engine == "tensorrt":
            if self.compile:
                raise ValueError("torch.compile is for the pytorch engine only")
            if self.math not in ("fp16", "bf16", "int8") or self.style != "pure":
                raise ValueError("tensorrt engines need style pure and math fp16/bf16/int8")
            if self.variant and self.math != "int8":
                raise ValueError("engine variants are INT8 only (e.g. SmoothQuant)")
            if self.map != "fp32" or self.quant or self.keep_fp32:
                raise ValueError("tensorrt engines keep the map in fp32, no sim. formats")
            return
        if self.math == "int8":
            raise ValueError("real int8 math needs engine tensorrt (use int8_sim to simulate)")
        if self.style not in STYLES or self.map not in MAPS:
            raise ValueError(f"style must be one of {STYLES}, map one of {MAPS}")
        if self.style == "pure" and self.math not in _DTYPES:
            raise ValueError("style 'pure' needs math bf16 or fp16")
        if self.map == "low" and self.style != "pure":
            raise ValueError("map 'low' needs style 'pure'")
        if self.map == "quant" and self.quant is None:
            raise ValueError("map 'quant' needs a quant format")
        if self.quant is not None and self.math != "fp32":
            raise ValueError("simulated formats run their math in fp32")
        bad = set(self.keep_fp32) - set(GROUPS)
        if bad:
            raise ValueError(f"unknown groups {sorted(bad)}; known: {sorted(GROUPS)}")

    @property
    def simulated(self) -> bool:
        return self.quant is not None

    @property
    def low_dtype(self) -> torch.dtype | None:
        return _DTYPES.get(self.math) if self.style == "pure" else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "math": self.math,
            "style": self.style,
            "map": self.map,
            "keep_fp32": list(self.keep_fp32),
            "quant": self.quant.to_dict() if self.quant else None,
            "simulated": self.simulated,
            "engine": self.engine,
            "variant": self.variant,
            "compile": self.compile,
            # recorded with every run that compiles (set in Stepper unless already set)
            "triton_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "1")
            if self.compile
            else None,
        }


def _preset(name: str, label: str, **kw: Any) -> Numerics:
    return Numerics(name=name, label=label, **kw)


PRESETS: dict[str, Numerics] = {
    p.name: p
    for p in (
        _preset("fp32", "32-bit (reference)"),
        _preset("tf32", "TF32 math", math="tf32"),
        _preset("bf16", "BF16, PyTorch autocast", math="bf16"),
        _preset("fp16", "FP16, PyTorch autocast", math="fp16"),
        _preset("bf16_all", "BF16 everywhere, map too", math="bf16", style="pure", map="low"),
        _preset("fp16_all", "FP16 everywhere, map too", math="fp16", style="pure", map="low"),
        _preset("bf16_fp32map", "BF16 network, 32-bit map", math="bf16", style="pure"),
        _preset("fp16_fp32map", "FP16 network, 32-bit map", math="fp16", style="pure"),
        _preset("int8_sim", "INT8 weights + activations (sim.)", quant=QuantSpec("int8", True)),
        _preset("mxfp4_w_sim", "MXFP4 weights (sim.)", quant=QuantSpec("mxfp4", False)),
        _preset("mxfp4_sim", "MXFP4 weights + activations (sim.)", quant=QuantSpec("mxfp4", True)),
        _preset("nvfp4_w_sim", "NVFP4 weights (sim.)", quant=QuantSpec("nvfp4", False)),
        _preset("nvfp4_sim", "NVFP4 weights + activations (sim.)", quant=QuantSpec("nvfp4", True)),
        _preset(
            "fp16_fp32map_compile",
            "FP16 network, 32-bit map, torch.compile",
            math="fp16",
            style="pure",
            compile="default",
        ),
        _preset(
            "fp16_fp32map_compile_autotune",
            "FP16 network, 32-bit map, torch.compile max-autotune",
            math="fp16",
            style="pure",
            compile="max-autotune-no-cudagraphs",
        ),
        _preset(
            "trt_fp16", "TensorRT FP16, 32-bit map", math="fp16", style="pure", engine="tensorrt"
        ),
        _preset(
            "trt_bf16", "TensorRT BF16, 32-bit map", math="bf16", style="pure", engine="tensorrt"
        ),
        _preset(
            "trt_int8",
            "TensorRT INT8 matmuls, 32-bit map",
            math="int8",
            style="pure",
            engine="tensorrt",
        ),
        _preset(
            "nvfp4_all_sim",
            "NVFP4 everywhere, map too (sim.)",
            map="quant",
            quant=QuantSpec("nvfp4", True),
        ),
    )
}


def parse_numerics(raw: str | dict[str, Any]) -> Numerics:
    """A preset name, or a mapping (optionally starting from a preset via `base`)."""
    if isinstance(raw, str):
        if raw not in PRESETS:
            raise ValueError(f"unknown precision {raw!r}; presets: {sorted(PRESETS)}")
        return PRESETS[raw]
    raw = dict(raw)
    base = PRESETS[raw.pop("base")].to_dict() if "base" in raw else {}
    base.pop("simulated", None)
    merged: dict[str, Any] = {**base, **raw}
    quant = merged.get("quant")
    if isinstance(quant, dict):
        quant = QuantSpec(
            str(quant["fmt"]), bool(quant["activations"]), tuple(quant.get("skip", ()))
        )
    return Numerics(
        name=str(merged["name"]),
        label=str(merged.get("label", merged["name"])),
        math=str(merged.get("math", "fp32")),
        style=str(merged.get("style", "autocast")),
        map=str(merged.get("map", "fp32")),
        keep_fp32=tuple(merged.get("keep_fp32", ())),
        quant=quant,
        engine=str(merged.get("engine", "pytorch")),
        variant=str(merged.get("variant", "")),
        compile=str(merged.get("compile", "")),
    )


# --------------------------------------------------------------------------- stepping


def _cast_inputs(dtype: torch.dtype) -> Any:
    def hook(_module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(a.to(dtype) if torch.is_tensor(a) else a for a in args)

    return hook


def _cast_output(dtype: torch.dtype) -> Any:
    def hook(_module: nn.Module, _args: tuple[Any, ...], out: Any) -> Any:
        return out.to(dtype) if torch.is_tensor(out) else out

    return hook


def _pure_copy(model: StepModel, dtype: torch.dtype, keep: tuple[str, ...]) -> StepModel:
    """The model cast to `dtype`, except the `keep` groups (FP32 inside, `dtype` outside)."""
    low = copy.deepcopy(model).to(dtype)
    for name, module in low.named_modules():
        if name and module_group(name) in keep:
            module.float()
            module.register_forward_pre_hook(_cast_inputs(torch.float32))
            module.register_forward_hook(_cast_output(dtype))
    return low


class Stepper:
    """Runs one rollout step under a `Numerics` setting. Usage::

    stepper = Stepper(model, numerics, device)
    state = stepper.prepare(x0)          # FP32 start maps -> stored format
    for _ in range(steps):
        state = stepper.step(state)
        score(state.float())
    """

    def __init__(self, model: StepModel, numerics: Numerics, device: torch.device) -> None:
        self.numerics = numerics
        self.device = device
        self.trt: Any = None
        if numerics.engine == "tensorrt":
            from rollout_engine.engine.tensorrt_backend import TrtRunner, plan_path

            self.model = model.to(device).eval()
            fmt = numerics.math + (f"_{numerics.variant}" if numerics.variant else "")
            self.trt = TrtRunner(plan_path(trt_cache_dir(), model, fmt), device)
            self._mode = "fp32"
            return
        net = model
        if numerics.quant is not None:
            net = copy.deepcopy(model)
            self.quantized = apply_fake_quant(net, numerics.quant)
        low = numerics.low_dtype
        if low is not None:
            net = _pure_copy(net, low, numerics.keep_fp32)
        self.model = net.to(device).eval()
        self._forward: Any = self.model
        self._delta: Any = getattr(self.model, "delta", None)  # plain nn.Modules may lack it
        if numerics.compile:
            # Triton 3.9 fuses multiply-add by default but will stop in 3.10; pin it so a
            # package update cannot silently change the numbers.
            os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
            # Fixed shapes (dynamic=False): a new batch size compiles once more.
            mode = numerics.compile
            self._forward = torch.compile(self.model, mode=mode, dynamic=False, fullgraph=True)
            self._delta = torch.compile(self.model.delta, mode=mode, dynamic=False, fullgraph=True)
        # Autocast style uses PyTorch's autocast; pure/simulated styles use plain IEEE math
        # for whatever is FP32 (TF32 never sneaks in).
        self._mode = numerics.math if numerics.style == "autocast" else "fp32"

    def prepare(self, state: torch.Tensor) -> torch.Tensor:
        if self.numerics.map == "low":
            assert self.numerics.low_dtype is not None
            return state.to(self.numerics.low_dtype)
        if self.numerics.map == "quant":
            assert self.numerics.quant is not None
            return fake_quant(state.float(), self.numerics.quant.fmt)
        return state.float()

    @torch.no_grad()
    def step(self, state: torch.Tensor) -> torch.Tensor:
        n = self.numerics
        nxt: torch.Tensor
        if self.trt is not None:
            out: torch.Tensor = state + self.trt(state)  # engine: FP32 map in, FP32 change
            return out
        with precision_mode(self._mode, self.device):
            if n.style == "autocast" and n.map == "fp32":
                # forward() = state + delta(state); under autocast the add runs in FP32.
                # For n.name == "fp32" this is exactly the original reference path.
                nxt = self._forward(state).float()
            elif n.map == "low":
                nxt = self._forward(state)  # everything, the map included, in 16-bit
            else:
                net_in = state.to(n.low_dtype) if n.low_dtype is not None else state
                nxt = state + self._delta(net_in).float()  # add in FP32
        if n.map == "quant":
            assert n.quant is not None
            nxt = fake_quant(nxt, n.quant.fmt)
        return nxt


def trt_cache_dir() -> Path:
    """Where TensorRT engines are cached (inside the git-ignored checkpoints folder)."""
    from rollout_engine.runlog import find_repo_root

    return find_repo_root() / "checkpoints" / "tensorrt"


def describe(n: Numerics) -> str:
    parts = [n.label or n.name]
    if n.keep_fp32:
        parts.append("kept in 32-bit: " + ", ".join(n.keep_fp32))
    if n.quant and n.quant.skip:
        parts.append("not quantized: " + ", ".join(n.quant.skip))
    return "; ".join(parts)


__all__ = [
    "MATH",
    "MAPS",
    "PRESETS",
    "STYLES",
    "Numerics",
    "Stepper",
    "describe",
    "parse_numerics",
]
