"""Command-line interface: `rollout-engine <command>`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from rollout_engine.bench.commands import cmd_bench
from rollout_engine.bench.peaks import CalibrationConfig, run_calibration
from rollout_engine.bench.plots import plot_calibration
from rollout_engine.data.commands import DEFAULT_DATA_CONFIG, cmd_data_check, cmd_data_prepare
from rollout_engine.engine.commands import cmd_compare, cmd_rollout
from rollout_engine.hardware import collect_hardware_report, format_report, gpu_state, slugify
from rollout_engine.precision_study import cmd_precision
from rollout_engine.report import cmd_report
from rollout_engine.runlog import start_run
from rollout_engine.seeding import set_seed
from rollout_engine.step5_commands import cmd_gate, cmd_sweep
from rollout_engine.step_profile import cmd_profile
from rollout_engine.train_command import DEFAULT_TRAIN_CONFIG, cmd_train
from rollout_engine.trt_command import cmd_trt_build
from rollout_engine.viz_command import cmd_gif


def cmd_hardware() -> int:
    with start_run(0, "hardware") as run:
        report = collect_hardware_report()
        print(format_report(report))
        run.save_json("hardware_report", report)
        gpu = report["gpu"]
        if gpu.get("cuda_available"):
            run.summary = (
                f"{gpu['name']}, {gpu['total_memory_gib']:.2f} GiB, driver "
                f"{gpu.get('driver_version')}, CUDA {gpu['cuda_runtime']}, "
                f"torch {report['software']['torch']}"
            )
        else:
            run.summary = "no CUDA GPU visible to PyTorch"
    return 0


def cmd_calibrate(quick: bool, device_name: str) -> int:
    config = CalibrationConfig.quick() if quick else CalibrationConfig()
    name = "calibrate_quick" if quick else "calibrate"
    with start_run(
        0, name, config=asdict(config) | {"device": device_name}, seeds={"torch": config.seed}
    ) as run:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if quick:
            print("NOTE: --quick uses tiny sizes. These numbers are NOT valid peaks.")
        report = collect_hardware_report()
        print(format_report(report))
        set_seed(config.seed)

        state_before = gpu_state()
        result = run_calibration(config, device)
        state_after = gpu_state()
        print(f"\nGPU state before: {state_before}\nGPU state after:  {state_after}")

        # Name the device that actually ran the benchmark (not just any GPU in the machine).
        if device.type == "cuda":
            gpu_name = report["gpu"].get("name") or "unknown CUDA GPU"
            gpu_uuid = report["gpu"].get("uuid")
        else:
            gpu_name = f"CPU ({report['host'].get('cpu_model') or device.type})"
            gpu_uuid = None
        label = "Measured" if not quick else "Measured (quick smoke test, not a valid peak)"
        payload = {
            "label": label,
            "gpu_name": gpu_name,
            "gpu_uuid": gpu_uuid,
            "run_id": run.run_id,
            "log": run.rel(run.log_path),
            "measured_at": run.started_at.isoformat(timespec="seconds"),
            "peaks": result["peaks"],
            "relative_error_vs_fp64": result["relative_error_vs_fp64"],
            "matmul_settings": result["settings"],
            "definitions": result["definitions"],
            "gpu_state_before": state_before,
            "gpu_state_after": state_after,
            "hardware": report,
        }
        run.save_csv("measurements", result["rows"])
        run.save_json("peaks", payload)
        fig = plot_calibration(result["rows"], f"{label} on {gpu_name}  ({run.run_id})")
        run.save_figure("calibration", fig)
        if not quick and device.type == "cuda":
            # Canonical copy that later steps read. Older versions stay in results/step0/<run>/.
            path = run.save_json(
                slugify(gpu_name), payload, directory=run.root / "results" / "hardware"
            )
            print(f"\nCalibrated peaks written to {run.rel(path)}")

        peaks = result["peaks"]
        mm = peaks["matmul_tflops"]
        parts = [f"{m.upper()} {v['value']:.1f}" for m, v in mm.items()]
        summary = f"{label} on {gpu_name}: matmul TFLOPS " + ", ".join(parts)
        if "d2d_copy_gbps" in peaks:
            summary += f"; device copy {peaks['d2d_copy_gbps']['value']:.0f} GB/s"
        run.summary = summary
        print("\n" + summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rollout-engine",
        description="Fast, reproducible batched autoregressive inference.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware", help="record GPU, driver, CUDA and software versions")
    cal = sub.add_parser("calibrate", help="measure matmul TFLOPS and memory bandwidth")
    cal.add_argument(
        "--quick",
        action="store_true",
        help="tiny sizes for a smoke test (results are not valid peaks)",
    )
    cal.add_argument("--device", default="cuda", help="torch device (default: cuda)")

    data = sub.add_parser("data", help="case-study data (ERA5 from WeatherBench 2)")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    for name, text in (
        ("prepare", "download ERA5, build the local cache, stats and climatology"),
        ("check", "load every split through the data loader and report it"),
    ):
        p = data_sub.add_parser(name, help=text)
        p.add_argument(
            "--config",
            type=Path,
            default=DEFAULT_DATA_CONFIG,
            help=f"data config YAML (default: {DEFAULT_DATA_CONFIG})",
        )

    tr = sub.add_parser("train", help="train a model (Step 2) and score it vs baselines")
    tr.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    tr.add_argument("--epochs", type=int, default=None, help="override epochs in the config")
    tr.add_argument("--max-steps", type=int, default=None, help="stop early (timing probe)")
    tr.add_argument("--device", default="cuda")

    ro = sub.add_parser("rollout", help="run + score batched rollouts from a YAML config (Step 3)")
    ro.add_argument("--config", type=Path, required=True)
    ro.add_argument("--device", default="cuda")
    ro.add_argument(
        "--save-reference",
        action="store_true",
        help="also store the summary under results/reference/<name>/",
    )

    cmp = sub.add_parser("compare", help="compare the score shards of two rollout runs")
    cmp.add_argument("run_a", type=Path, help="results folder of run A")
    cmp.add_argument("run_b", type=Path, help="results folder of run B")

    be = sub.add_parser("bench", help="measure rollout speed, latency, memory (Step 4)")
    be.add_argument("--config", type=Path, required=True)
    be.add_argument("--device", default="cuda")
    be.add_argument(
        "--ladder", action="store_true", help="also add a row to results/perf/ladder.csv"
    )

    sw = sub.add_parser("sweep", help="batch-size sweep: speed and memory vs batch (Step 5)")
    sw.add_argument("--config", type=Path, required=True)
    sw.add_argument("--device", default="cuda")

    pr = sub.add_parser("precision", help="precision study: drift of each number format vs FP32")
    pr.add_argument("--config", type=Path, default=Path("configs/precision/study.yaml"))
    pr.add_argument("--device", default="cuda")

    tb = sub.add_parser("trt-build", help="build TensorRT engines (FP16, BF16, INT8)")
    tb.add_argument("--config", type=Path, default=Path("configs/tensorrt/build.yaml"))
    tb.add_argument("--device", default="cuda")

    pf = sub.add_parser("profile", help="where the GPU time of one step goes, per number format")
    pf.add_argument("--config", type=Path, default=Path("configs/profile/step.yaml"))
    pf.add_argument("--device", default="cuda")

    ga = sub.add_parser("gate", help="accuracy gate: compare a rollout run with the FP32 reference")
    ga.add_argument("candidate", type=Path, help="results folder of the candidate rollout run")
    ga.add_argument("--reference", type=Path, default=None, help="default: the saved reference")
    ga.add_argument("--config", type=Path, default=Path("configs/gate.yaml"))

    gif = sub.add_parser("gif", help="animated truth/forecast/error GIF of one rollout")
    gif.add_argument(
        "--config", type=Path, default=Path("configs/rollout/reference_fp32_single.yaml")
    )
    gif.add_argument("--start", default="2020-01-01T00")
    gif.add_argument("--channels", nargs="+", default=["z500", "t2m"])
    gif.add_argument("--device", default="cuda")

    rep = sub.add_parser("report", help="rebuild README tables + figures from saved results")
    rep.add_argument("--config", type=Path, default=Path("configs/report.yaml"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "hardware":
            return cmd_hardware()
        if args.command == "calibrate":
            return cmd_calibrate(args.quick, args.device)
        if args.command == "data" and args.data_command == "prepare":
            return cmd_data_prepare(args.config)
        if args.command == "data" and args.data_command == "check":
            return cmd_data_check(args.config)
        if args.command == "train":
            return cmd_train(args.config, args.epochs, args.max_steps, args.device)
        if args.command == "rollout":
            return cmd_rollout(args.config, args.device, args.save_reference)
        if args.command == "compare":
            return cmd_compare(args.run_a, args.run_b)
        if args.command == "bench":
            return cmd_bench(args.config, args.device, args.ladder)
        if args.command == "sweep":
            return cmd_sweep(args.config, args.device)
        if args.command == "precision":
            return cmd_precision(args.config, args.device)
        if args.command == "trt-build":
            return cmd_trt_build(args.config, args.device)
        if args.command == "profile":
            return cmd_profile(args.config, args.device)
        if args.command == "gate":
            return cmd_gate(args.candidate, args.reference, args.config)
        if args.command == "gif":
            return cmd_gif(args.config, args.start, args.channels, args.device)
        if args.command == "report":
            return cmd_report(args.config)
    except Exception as exc:
        if getattr(exc, "_rollout_engine_logged", False):
            return 1  # traceback is already in the console and the log file
        raise
    return 2
