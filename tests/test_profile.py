"""Tests for the step profiler: kernel kinds and FLOP counting."""

from __future__ import annotations

from rollout_engine.models.vit import WeatherViT
from rollout_engine.step_profile import kernel_kind, step_flops


def test_kernel_names_map_to_kinds() -> None:
    assert kernel_kind("ampere_sgemm_128x64_nn") == "matmul"
    assert kernel_kind("sm80_xmma_gemm_f16f16_f16f32") == "matmul"
    assert kernel_kind("void cutlass::Kernel<cutlass_80_tensorop_s1688gemm>") == "matmul"
    assert kernel_kind("fmha_cutlassF_f32_aligned_64x64_rf_sm80") == "attention"
    assert kernel_kind("void at::native::(anonymous)::vectorized_layer_norm_kernel") == "layer norm"
    assert kernel_kind("__myl_MulAddCastMul_0x1234") == "TensorRT fused"
    assert kernel_kind("void at::native::elementwise_kernel<copy_>") == "copy / convert"
    assert kernel_kind("void at::native::vectorized_elementwise_kernel<GeluCUDAKernel>") == (
        "other element-wise"
    )


def test_step_flops_counts_matmuls_and_attention() -> None:
    model = WeatherViT(channels=5, n_static=2, grid=[4, 8], patch=2, dim=16, depth=1, heads=2)
    n, d, hidden = 8, 16, 64  # 2 x 4 tokens
    block = 2 * n * (3 * d * d + d * d + 2 * d * hidden) + 4 * n * n * d
    embed = 2 * n * d * 7 * 4
    head = 2 * n * d * 5 * 4
    assert step_flops(model, batch=3) == 3 * (block + embed + head)
