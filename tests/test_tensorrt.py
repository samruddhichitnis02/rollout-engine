"""TensorRT backend: export, INT8 Q/DQ insertion, engine build and run (needs GPU + TensorRT)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rollout_engine.models.vit import WeatherViT

pytest.importorskip("tensorrt")
pytest.importorskip("onnx")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only machines
    pytest.skip("TensorRT tests need a CUDA GPU", allow_module_level=True)

from rollout_engine.engine.tensorrt_backend import (  # noqa: E402
    TrtRunner,
    build_engine,
    calibrate,
    export_onnx,
    insert_int8_qdq,
)

GPU = torch.device("cuda")


def tiny() -> WeatherViT:
    torch.manual_seed(0)
    model = WeatherViT(channels=5, n_static=2, grid=[8, 16], patch=2, dim=32, depth=2, heads=2)
    torch.nn.init.normal_(model.head.weight, std=0.05)
    return model.eval()


def test_fp16_and_int8_engines_match_pytorch(tmp_path: Path) -> None:
    import onnx

    model = tiny()
    x = torch.randn(6, 5, 8, 16, device=GPU)
    with torch.no_grad():
        ref = model.to(GPU).delta(x)

    fp16 = export_onnx(model, "fp16", tmp_path / "fp16.onnx", max_batch=16)
    build_engine(fp16, tmp_path / "fp16.plan", 8, 16, (5, 8, 16))
    out16 = TrtRunner(tmp_path / "fp16.plan", GPU)(x)
    assert out16.dtype == torch.float32 and out16.shape == ref.shape
    err16 = float((out16 - ref).norm() / ref.norm())
    assert err16 < 1e-2

    layers = calibrate(model, torch.randn(32, 5, 8, 16), GPU)
    base = export_onnx(model, "int8", tmp_path / "int8.onnx", max_batch=16)
    count = insert_int8_qdq(base, tmp_path / "int8_qdq.onnx", layers)
    assert count == len(layers) == 2 * 4 + 1  # qkv, proj, mlp x2 per block, + head
    ops = [n.op_type for n in onnx.load(str(tmp_path / "int8_qdq.onnx")).graph.node]
    assert ops.count("QuantizeLinear") == count and ops.count("DequantizeLinear") == 2 * count
    build_engine(tmp_path / "int8_qdq.onnx", tmp_path / "int8.plan", 8, 16, (5, 8, 16))
    out8 = TrtRunner(tmp_path / "int8.plan", GPU)(x)
    err8 = float((out8 - ref).norm() / ref.norm())
    assert err16 < err8 < 0.2  # 8 bits: less exact than FP16, still close


def test_runner_reports_a_missing_engine(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="trt-build"):
        TrtRunner(tmp_path / "missing.plan", GPU)
