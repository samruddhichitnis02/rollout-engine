"""`rollout-engine trt-build`: build TensorRT engines (FP16, BF16, INT8) for a checkpoint.

INT8 calibration uses a TRAINING year (never the test year): start maps every few days,
plus the model's own 32-bit forecasts from them at several lead times, because in a
rollout the network mostly sees its own forecasts, not real weather.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.data.prepare import year_paths
from rollout_engine.engine.numerics import PRESETS, Stepper, trt_cache_dir
from rollout_engine.engine.tensorrt_backend import (
    build_engine,
    calibrate,
    export_onnx,
    insert_int8_qdq,
    plan_path,
    write_build_record,
)
from rollout_engine.models import StepModel, load_checkpoint
from rollout_engine.runlog import find_repo_root, start_run
from rollout_engine.training import sha256


def calibration_samples(
    model: StepModel, cache: Era5Cache, cal: dict[str, Any], device: torch.device
) -> torch.Tensor:
    data_path, _ = year_paths(cache.root, int(cal["year"]))
    year = torch.from_numpy(np.load(data_path).astype(np.float32))
    cache.normalizer().normalize_(year)
    stride = int(cal["stride_hours"]) // cache.config.time_step_hours
    starts = year[::stride].to(device)
    leads = sorted(int(x) for x in cal["leads"])
    stepper = Stepper(model, PRESETS["fp32"], device)
    out, state = [], stepper.prepare(starts)
    for lead in range(max(leads) + 1):
        if lead in leads:
            out.append(state.cpu())
        state = stepper.step(state)
    return torch.cat(out)


def cmd_trt_build(config_path: Path, device_name: str) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    with start_run(5, "trt_build", config=raw | {"config_file": str(path)}) as run:
        device = torch.device(device_name)
        checkpoint = root / raw["checkpoint"]
        digest = sha256(checkpoint)
        if raw.get("checkpoint_sha256") and digest != raw["checkpoint_sha256"]:
            raise ValueError(f"checkpoint sha256 {digest} does not match the config")
        model, _ = load_checkpoint(checkpoint)
        model.eval()
        cache_dir = trt_cache_dir()
        work = run.results_dir / "onnx"
        records = []
        for fmt in raw["formats"]:
            t0 = time.perf_counter()
            onnx_path = export_onnx(model, fmt, work / f"delta_{fmt}.onnx", int(raw["max_batch"]))
            record: dict[str, Any] = {"format": fmt, "export_s": round(time.perf_counter() - t0, 1)}
            if fmt == "int8":
                _, data_cfg = resolve_config(Path(raw["data_config"]))
                cache = Era5Cache.open(data_cfg.cache_dir)
                samples = calibration_samples(model, cache, raw["calibration"], device)
                layers = calibrate(model, samples, device)
                qdq = work / "delta_int8_qdq.onnx"
                record["quantized_matmuls"] = insert_int8_qdq(onnx_path, qdq, layers)
                record["calibration_samples"] = len(samples)
                record["activation_amax"] = {layer["name"]: layer["amax"] for layer in layers}
                onnx_path = qdq
                print(
                    f"  int8: calibrated on {len(samples)} maps from {raw['calibration']['year']}; "
                    f"{record['quantized_matmuls']} of {len(layers)} weight matmuls quantized"
                )
            plan = plan_path(cache_dir, model, fmt)
            t1 = time.perf_counter()
            record |= build_engine(
                onnx_path,
                plan,
                int(raw["opt_batch"]),
                int(raw["max_batch"]),
                (int(model.config()["channels"]), *model.config()["grid"]),
                float(raw.get("workspace_gib", 1.0)),
            )
            record["build_s"] = round(time.perf_counter() - t1, 1)
            record["checkpoint_sha256"] = digest
            write_build_record(plan, record)
            records.append(record)
            print(
                f"  {fmt}: engine {record['bytes'] / 2**20:.1f} MiB, built in "
                f"{record['build_s']} s -> {run.rel(plan) if plan.is_relative_to(root) else plan}"
            )
        run.save_json("engines", {"engines": records})
        run.summary = "built TensorRT engines: " + ", ".join(
            f"{r['format']} ({r['bytes'] / 2**20:.1f} MiB)" for r in records
        )
        print(run.summary)
    return 0
