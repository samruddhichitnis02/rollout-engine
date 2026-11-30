"""TensorRT backend: run the network ("the change") as a TensorRT engine.

TensorRT 11 builds *strongly typed* networks: the number format of every tensor comes
from the ONNX file itself. So:

* FP16 / BF16 engine: export the network already cast to that format.
* INT8 engine: export the FP16 network, then insert QuantizeLinear/DequantizeLinear
  (Q/DQ) pairs in front of every weight matmul ("explicit quantization"):
    - weights: INT8, one scale per output channel (from the weights themselves),
    - activations: INT8, one scale per tensor, from calibration data (max |value|).
  TensorRT fuses DQ -> MatMul into INT8 tensor-core GEMMs. Attention score matmuls,
  layer norms and softmax stay FP16 (standard practice).

The map stays FP32 outside the engine: next = map + engine(map)  (see numerics.py).
Engines are cached by (model weights, format, TensorRT version, calibration settings).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from rollout_engine.models import StepModel

INPUT, OUTPUT = "state", "delta"
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _trt() -> Any:
    import tensorrt as trt  # optional dependency: imported only when TensorRT is used

    return trt


class DeltaNet(nn.Module):
    """FP32 map in -> FP32 change out; the network inside runs in `dtype`."""

    def __init__(self, model: StepModel, dtype: torch.dtype) -> None:
        super().__init__()
        self.model = model
        self.dtype = dtype

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.model.delta(state.to(self.dtype)).float()


def model_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def plan_path(cache_dir: Path, model: nn.Module, fmt: str) -> Path:
    trt = _trt()
    key = f"{model_digest(model)[:16]}_{fmt}_trt{trt.__version__}"
    return cache_dir / f"{key}.plan"


# --------------------------------------------------------------------------- export


def export_onnx(model: StepModel, fmt: str, path: Path, max_batch: int) -> Path:
    """Export the change network in FP16 / BF16 (INT8 starts from the FP16 export)."""
    import copy

    dtype = _DTYPES["fp16" if fmt.startswith("int8") else fmt]
    net = DeltaNet(copy.deepcopy(model).to(dtype).cpu().eval(), dtype).eval()
    example = torch.randn(2, *_state_shape(model))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        (example,),
        str(path),
        input_names=[INPUT],
        output_names=[OUTPUT],
        dynamic_shapes={"state": {0: torch.export.Dim("batch", min=1, max=max_batch)}},
        dynamo=True,
        opset_version=21,  # 19+ allows FP16 inputs to QuantizeLinear
    )
    return path


def _state_shape(model: StepModel) -> tuple[int, int, int]:
    cfg = model.config()
    height, width = cfg["grid"]
    return int(cfg["channels"]), int(height), int(width)


# --------------------------------------------------------------------------- INT8 (Q/DQ)


def calibrate(
    model: StepModel, samples: torch.Tensor, device: torch.device, batch: int = 64
) -> list[dict[str, Any]]:
    """Max |input| of every Linear layer over the calibration samples (FP32 model).

    Returned in the order the layers run, with each layer's weight for matching.
    """
    stats: dict[str, float] = {}
    hooks = []
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    for name, module in linears:

        def hook(_m: nn.Module, args: tuple[Any, ...], name: str = name) -> None:
            amax = float(args[0].detach().abs().amax())
            stats[name] = max(stats.get(name, 0.0), amax)

        hooks.append(module.register_forward_pre_hook(hook))
    model = model.to(device).eval()
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            model.delta(samples[i : i + batch].to(device))
    for h in hooks:
        h.remove()
    return [
        {"name": n, "amax": stats[n], "weight": m.weight.detach().float().cpu().numpy()}
        for n, m in linears
    ]


def insert_int8_qdq(onnx_in: Path, onnx_out: Path, layers: Sequence[dict[str, Any]]) -> int:
    """Insert Q/DQ before every weight MatMul whose weight matches a calibrated Linear."""
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(onnx_in))
    graph = m.graph
    inits = {i.name: i for i in graph.initializer}
    remaining = list(layers)
    new_nodes = []
    done = 0
    for node in graph.node:
        if node.op_type == "MatMul" and node.input[1] in inits:
            w16 = numpy_helper.to_array(inits[node.input[1]])  # (in, out), FP16
            match = next(
                (
                    layer
                    for layer in remaining
                    if layer["weight"].T.shape == w16.shape
                    and np.allclose(layer["weight"].T, w16.astype(np.float32), atol=1e-2)
                ),
                None,
            )
            if match is not None:
                remaining.remove(match)
                tag = f"q{done}"
                w = w16.astype(np.float32)
                w_scale = np.maximum(np.abs(w).max(axis=0), 1e-8) / 127.0  # per output column
                w_q = np.clip(np.round(w / w_scale), -127, 127).astype(np.int8)
                a_scale = max(match["amax"], 1e-8) / 127.0
                graph.initializer.extend(
                    [
                        numpy_helper.from_array(w_q, f"{tag}_w_int8"),
                        numpy_helper.from_array(w_scale.astype(np.float16), f"{tag}_w_scale"),
                        numpy_helper.from_array(np.array(a_scale, np.float16), f"{tag}_a_scale"),
                        numpy_helper.from_array(np.array(0, np.int8), f"{tag}_zero"),
                    ]
                )
                new_nodes += [
                    helper.make_node(
                        "QuantizeLinear",
                        [node.input[0], f"{tag}_a_scale", f"{tag}_zero"],
                        [f"{tag}_a_q"],
                    ),
                    helper.make_node(
                        "DequantizeLinear",
                        [f"{tag}_a_q", f"{tag}_a_scale", f"{tag}_zero"],
                        [f"{tag}_a_dq"],
                    ),
                    helper.make_node(
                        "DequantizeLinear",
                        [f"{tag}_w_int8", f"{tag}_w_scale"],
                        [f"{tag}_w_dq"],
                        axis=1,
                    ),
                ]
                node.input[0] = f"{tag}_a_dq"
                node.input[1] = f"{tag}_w_dq"
                done += 1
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(onnx_out))
    return done


# --------------------------------------------------------------------------- build / run


def build_engine(
    onnx_path: Path,
    plan: Path,
    opt_batch: int,
    max_batch: int,
    shape: Sequence[int],
    workspace_gib: float = 1.0,
) -> dict[str, Any]:
    trt = _trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT could not parse the ONNX file:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * 2**30))
    profile = builder.create_optimization_profile()
    shape = tuple(shape)
    profile.set_shape(INPUT, (1, *shape), (opt_batch, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed (see the log above)")
    plan.parent.mkdir(parents=True, exist_ok=True)
    tmp = plan.with_suffix(".partial")
    tmp.write_bytes(bytes(serialized))
    tmp.replace(plan)
    return {"plan": str(plan), "bytes": plan.stat().st_size, "layers": network.num_layers}


class TrtRunner:
    """Run a TensorRT engine on CUDA tensors, on PyTorch's current stream."""

    def __init__(self, plan: Path, device: torch.device) -> None:
        trt = _trt()
        if not plan.exists():
            raise FileNotFoundError(
                f"no TensorRT engine at {plan}; build it first with `rollout-engine trt-build`"
            )
        self.device = device
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(plan.read_bytes())
        self.context = self.engine.create_execution_context()
        # TensorRT on the default stream adds extra cudaStreamSynchronize calls, so the
        # engine gets its own stream, ordered with PyTorch's stream by events (no CPU wait).
        self.stream = torch.cuda.Stream(device)

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        x = state.float().contiguous()
        out = torch.empty_like(x)
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)  # input is ready before the engine starts
        self.context.set_input_shape(INPUT, tuple(x.shape))
        self.context.set_tensor_address(INPUT, x.data_ptr())
        self.context.set_tensor_address(OUTPUT, out.data_ptr())
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        current.wait_stream(self.stream)  # later PyTorch work waits for the engine
        x.record_stream(self.stream)  # keep the memory alive until the engine is done
        out.record_stream(self.stream)
        return out


def write_build_record(plan: Path, record: dict[str, Any]) -> None:
    plan.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str), "utf-8")
