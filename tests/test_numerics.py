"""Tests for number formats: simulated INT8 / MXFP4 / NVFP4 and the rollout Stepper."""

from __future__ import annotations

import pytest
import torch

from rollout_engine.engine.fakequant import (
    QuantSpec,
    apply_fake_quant,
    int8,
    module_group,
    mxfp4,
    nvfp4,
    round_to_fp4,
)
from rollout_engine.engine.numerics import PRESETS, Numerics, Stepper, parse_numerics
from rollout_engine.models.vit import WeatherViT

CPU = torch.device("cpu")
FP4 = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}


def tiny_vit() -> WeatherViT:
    torch.manual_seed(0)
    model = WeatherViT(channels=5, n_static=2, grid=[4, 8], patch=2, dim=32, depth=2, heads=2)
    torch.nn.init.normal_(model.head.weight, std=0.02)  # not zero, so the change matters
    return model.eval()


def weight(model: torch.nn.Module, name: str) -> torch.Tensor:
    w = model.get_submodule(name).weight
    assert isinstance(w, torch.Tensor)
    return w


# --------------------------------------------------------------------------- formats


def test_round_to_fp4_hits_the_grid_and_saturates() -> None:
    x = torch.tensor([0.1, 0.3, 0.74, 0.76, 2.4, 2.6, 5.1, 7.0, 100.0, -1.3])
    out = round_to_fp4(x)
    assert out.tolist() == [0.0, 0.5, 0.5, 1.0, 2.0, 3.0, 6.0, 6.0, 6.0, -1.5]


def test_mxfp4_blocks_share_a_power_of_two_scale() -> None:
    torch.manual_seed(1)
    x = torch.randn(4, 64)
    q = mxfp4(x)
    assert q.shape == x.shape
    for block in q.reshape(4, 2, 32).reshape(-1, 32):
        amax = block.abs().max()
        scale = 2.0 ** (torch.floor(torch.log2(amax)) - 2)  # recovered from the max value
        values = {round(v, 6) for v in (block.abs() / scale).tolist()}
        assert values <= FP4 | {8.0}  # amax in [4, 8) x scale; 8 never appears (saturates)
    rel = (q - x).norm() / x.norm()
    assert 0.05 < rel < 0.3  # 4 bits: clearly lossy, but not garbage


def test_nvfp4_is_more_accurate_than_mxfp4_on_the_same_data() -> None:
    torch.manual_seed(2)
    x = torch.randn(64, 256) * torch.logspace(-2, 2, 256)  # very different column sizes
    err_mx = (mxfp4(x) - x).norm() / x.norm()
    err_nv = (nvfp4(x) - x).norm() / x.norm()
    assert err_nv < err_mx  # smaller blocks + finer (FP8) scales


def test_int8_per_row_error_is_small_and_zero_rows_stay_zero() -> None:
    torch.manual_seed(3)
    x = torch.randn(8, 128)
    x[3] = 0
    q = int8(x)
    assert torch.all(q[3] == 0)
    assert ((q - x).norm() / x.norm()) < 0.01


def test_formats_handle_odd_lengths_and_zeros() -> None:
    x = torch.randn(3, 37)
    for fn in (mxfp4, nvfp4, int8):
        assert fn(x).shape == x.shape
        assert torch.all(fn(torch.zeros(2, 5)) == 0)


def test_module_groups_follow_vit_names() -> None:
    names = dict(tiny_vit().named_modules())
    assert module_group("embed") == "embed" and "embed" in names
    assert module_group("blocks.0.attn.qkv") == "attn"
    assert module_group("blocks.1.mlp.2") == "mlp"
    assert module_group("blocks.0.norm1") == "norm" and module_group("norm") == "norm"
    assert module_group("head") == "head"
    assert module_group("blocks.0.mlp.1") == "mlp"  # GELU: matched but has no weight


def test_apply_fake_quant_skips_groups_and_rounds_weights() -> None:
    model = tiny_vit()
    before = model.head.weight.clone()
    done = apply_fake_quant(model, QuantSpec("nvfp4", activations=True, skip=("head",)))
    assert "head" not in done and "embed" in done and "blocks.0.attn.qkv" in done
    assert torch.equal(model.head.weight, before)
    w = weight(model, "blocks.0.mlp.0")
    assert torch.equal(nvfp4(w), w)  # already on the grid: rounding again changes nothing


def test_quant_spec_rejects_unknown_format_or_group() -> None:
    with pytest.raises(ValueError):
        QuantSpec("int4", True)
    with pytest.raises(ValueError):
        QuantSpec("int8", True, skip=("decoder",))


# --------------------------------------------------------------------------- numerics


def test_presets_are_valid_and_named_by_their_key() -> None:
    assert {"fp32", "bf16_all", "bf16_fp32map", "nvfp4_sim", "mxfp4_sim"} <= set(PRESETS)
    for name, preset in PRESETS.items():
        assert preset.name == name and preset.label


def test_invalid_combinations_are_rejected() -> None:
    with pytest.raises(ValueError):
        Numerics("x", math="fp32", style="pure")  # pure needs a 16-bit format
    with pytest.raises(ValueError):
        Numerics("x", math="bf16", map="low")  # low map needs pure
    with pytest.raises(ValueError):
        Numerics("x", map="quant")  # quant map needs a format
    with pytest.raises(ValueError):
        parse_numerics("bf17")


def test_parse_mapping_with_base_preset() -> None:
    n = parse_numerics({"base": "bf16_fp32map", "name": "keep_norm", "keep_fp32": ["norm"]})
    assert n.math == "bf16" and n.style == "pure" and n.keep_fp32 == ("norm",)
    q = parse_numerics(
        {"name": "q", "quant": {"fmt": "mxfp4", "activations": False, "skip": ["head"]}}
    )
    assert q.quant == QuantSpec("mxfp4", False, ("head",)) and q.simulated


def test_fp32_stepper_equals_calling_the_model() -> None:
    model = tiny_vit()
    x = torch.randn(3, 5, 4, 8)
    stepper = Stepper(model, PRESETS["fp32"], CPU)
    assert torch.equal(stepper.step(stepper.prepare(x)), model(x))


def test_low_map_is_stored_in_16_bit_and_fp32_map_is_not() -> None:
    model = tiny_vit()
    x = torch.randn(2, 5, 4, 8)
    low = Stepper(model, PRESETS["bf16_all"], CPU)
    keep = Stepper(model, PRESETS["bf16_fp32map"], CPU)
    assert low.step(low.prepare(x)).dtype == torch.bfloat16
    assert keep.step(keep.prepare(x)).dtype == torch.float32
    # The original model is untouched (the stepper works on a copy).
    assert next(model.parameters()).dtype == torch.float32


def test_fp32_map_keeps_small_changes_that_a_16_bit_map_loses() -> None:
    """The point of the 32-bit map: bf16 has ~3 significant digits, so adding a small
    change to a large value rounds the change away; a 32-bit map keeps it."""
    model = tiny_vit()
    x = torch.full((1, 5, 4, 8), 3.0) + 0.001 * torch.randn(1, 5, 4, 8)
    ref = Stepper(model, PRESETS["fp32"], CPU)
    low = Stepper(model, PRESETS["bf16_all"], CPU)
    keep = Stepper(model, PRESETS["bf16_fp32map"], CPU)
    s_ref, s_low, s_keep = ref.prepare(x), low.prepare(x), keep.prepare(x)
    for _ in range(10):
        s_ref, s_low, s_keep = ref.step(s_ref), low.step(s_low), keep.step(s_keep)
    err_low = (s_low.float() - s_ref).abs().mean()
    err_keep = (s_keep - s_ref).abs().mean()
    assert err_keep < err_low / 2


def test_keep_fp32_group_runs_in_fp32_inside_a_bf16_model() -> None:
    model = tiny_vit()
    n = parse_numerics({"base": "bf16_fp32map", "name": "k", "keep_fp32": ["norm", "head"]})
    stepper = Stepper(model, n, CPU)
    net = stepper.model
    assert weight(net, "head").dtype == torch.float32
    assert weight(net, "blocks.0.norm1").dtype == torch.float32
    assert weight(net, "blocks.0.mlp.0").dtype == torch.bfloat16
    out = stepper.step(stepper.prepare(torch.randn(2, 5, 4, 8)))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_simulated_formats_change_the_forecast_a_little() -> None:
    model = tiny_vit()
    x = torch.randn(2, 5, 4, 8)
    ref = Stepper(model, PRESETS["fp32"], CPU)
    base = ref.step(ref.prepare(x))
    errors = {}
    for name in ("int8_sim", "nvfp4_sim", "mxfp4_sim", "nvfp4_all_sim"):
        s = Stepper(model, PRESETS[name], CPU)
        errors[name] = float((s.step(s.prepare(x)) - base).abs().mean())
    assert all(e > 0 for e in errors.values())
    assert errors["int8_sim"] < errors["nvfp4_sim"]  # 8 bits beat 4 bits
    assert errors["nvfp4_sim"] < errors["nvfp4_all_sim"]  # rounding the map adds error


# --------------------------------------------------------------------------- SmoothQuant


def test_smoothquant_keeps_the_fp32_answer_and_flattens_activations() -> None:
    from rollout_engine.engine.smoothquant import channel_amax, smooth

    model = tiny_vit()
    torch.manual_seed(5)
    samples = torch.randn(16, 5, 4, 8)
    samples[:, 0] *= 20  # one input channel much bigger than the rest: outliers downstream
    amax = channel_amax(model, samples, CPU)
    smoothed = smooth(model, amax, alpha=0.5)
    x = torch.randn(4, 5, 4, 8)
    x[:, 0] *= 20
    with torch.no_grad():
        assert torch.allclose(smoothed.delta(x), model.delta(x), rtol=1e-4, atol=1e-5)
    after = channel_amax(smoothed, samples, CPU)
    for name in ("blocks.0.attn.qkv", "blocks.1.mlp.0", "head"):
        spread_before = float(amax[name].max() / amax[name].median())
        spread_after = float(after[name].max() / after[name].median())
        assert spread_after < spread_before  # channels are more even: easier to round
    assert next(model.parameters()).dtype == torch.float32  # original untouched


def test_smoothquant_alpha_zero_changes_nothing() -> None:
    from rollout_engine.engine.smoothquant import channel_amax, smooth

    model = tiny_vit()
    amax = channel_amax(model, torch.randn(8, 5, 4, 8), CPU)
    with pytest.raises(ValueError):
        smooth(model, amax, alpha=1.5)
    x = torch.randn(2, 5, 4, 8)
    with torch.no_grad():
        assert torch.allclose(smooth(model, amax, 0.0).delta(x), model.delta(x), atol=1e-5)


def test_tensorrt_variant_only_for_int8() -> None:
    with pytest.raises(ValueError):
        parse_numerics({"base": "trt_fp16", "name": "x", "variant": "sq0.5"})
    n = parse_numerics({"base": "trt_int8", "name": "trt_int8_sq05", "variant": "sq0.5"})
    assert n.engine == "tensorrt" and n.variant == "sq0.5"


# --------------------------------------------------------------------------- torch.compile


def test_compile_setting_is_checked_and_recorded() -> None:
    with pytest.raises(ValueError):
        parse_numerics({"base": "fp16_fp32map", "name": "x", "compile": "max-autotune"})
    with pytest.raises(ValueError):
        parse_numerics({"base": "trt_fp16", "name": "x", "compile": "default"})
    n = PRESETS["fp16_fp32map_compile"]
    assert n.compile == "default" and n.math == "fp16" and n.map == "fp32"
    assert n.to_dict()["triton_fp_fusion"] in ("0", "1")
    assert PRESETS["fp16_fp32map"].to_dict()["triton_fp_fusion"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.compile test runs on the GPU")
def test_compiled_step_matches_eager_step_closely() -> None:
    gpu = torch.device("cuda")
    model = tiny_vit().to(gpu)
    x = torch.randn(4, 5, 4, 8, device=gpu)
    eager = Stepper(model, PRESETS["fp16_fp32map"], gpu)
    compiled = Stepper(model, PRESETS["fp16_fp32map_compile"], gpu)
    a = eager.step(eager.prepare(x))
    b = compiled.step(compiled.prepare(x))
    assert b.dtype == torch.float32
    assert torch.allclose(a, b, atol=5e-3)  # same math, different FP16 rounding order


def test_cuda_graph_setting_is_checked_and_recorded() -> None:
    with pytest.raises(ValueError):  # reduce-overhead already records CUDA graphs
        parse_numerics({"base": "fp16_fp32map_compile_ro", "name": "x", "cuda_graph": True})
    with pytest.raises(ValueError):
        Stepper(tiny_vit(), PRESETS["fp16_fp32map_compile_graph"], torch.device("cpu"))
    n = parse_numerics({"base": "trt_fp16", "name": "x", "cuda_graph": True})
    assert n.cuda_graph and n.to_dict()["cuda_graph"] is True
    assert PRESETS["fp16_fp32map"].to_dict()["cuda_graph"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test runs on the GPU")
def test_cuda_graph_step_gives_the_same_bits_and_a_fresh_tensor() -> None:
    gpu = torch.device("cuda")
    model = tiny_vit().to(gpu)
    plain = Stepper(model, PRESETS["fp16_fp32map"], gpu)
    graphed = Stepper(
        model, parse_numerics({"base": "fp16_fp32map", "name": "g", "cuda_graph": True}), gpu
    )
    for batch in (4, 2, 4):  # a new shape records a new graph; an old shape reuses its graph
        x = torch.randn(batch, 5, 4, 8, device=gpu)
        a, b = plain.prepare(x), graphed.prepare(x)
        outs = []
        for _ in range(3):
            a, b = plain.step(a), graphed.step(b)
            assert torch.equal(a, b)
            outs.append(b)
        assert not torch.equal(outs[0], outs[1])  # earlier outputs are not overwritten
    assert len(graphed._graphs) == 2
