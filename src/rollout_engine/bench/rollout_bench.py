"""Step 4: measure how fast the rollout runs (the "before" numbers for Step 5).

Three measurements, all with warmup, CUDA-event timing and median + range over repeats:

1. throughput  - one batch of B rollouts x `steps` model steps, data already on the GPU.
                 -> model steps / second, rollouts / second, peak GPU memory, GPU utilization.
2. latency     - the same with B = 1: how long ONE full rollout takes.
3. scored job  - the real Step 3 path on a subset of start dates: copy inputs to the GPU,
                 roll out, score every step against the truth (no disk writes).
                 -> rollouts / second end to end. The gap between 1 and 3 is overhead.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from rollout_engine.bench.gpu_monitor import UtilizationSampler
from rollout_engine.bench.timing import synchronize, time_fn
from rollout_engine.engine.config import RolloutConfig
from rollout_engine.engine.numerics import PRESETS, Numerics, Stepper, parse_numerics
from rollout_engine.engine.rollout import RolloutData, RolloutEngine, select_starts
from rollout_engine.models import StepModel

LADDER_PATH = Path("results") / "perf" / "ladder.csv"
LADDER_COLUMNS = [
    "row",
    "label",
    "change",
    "result_type",
    "gpu",
    "precision",
    "batch",
    "model_steps_per_s",
    "model_steps_per_s_range",
    "rollouts_per_s",
    "latency_b1_ms",
    "latency_b1_ms_range",
    "scored_rollouts_per_s",
    "peak_mem_gib",
    "gpu_util_pct",
    "power_limit_w",
    "accuracy_vs_reference",
    "why",
    "run_id",
    "log",
]


@dataclass(frozen=True)
class BenchConfig:
    name: str
    label: str
    change: str
    checkpoint: Path
    checkpoint_sha256: str | None
    data_config: Path
    precision: str
    deterministic: bool
    steps: int
    batch_size: int
    warmup: int
    repeats: int
    scored_starts: int
    scored_starts_per_batch: int
    scored_members: int
    scored_perturbation_scale: float
    scored_repeats: int
    util_period_s: float
    accuracy: str
    why: str
    log_step: int = 4  # logs/stepN/ folder (Step 5 rungs use 5)
    accuracy_gate: Path | None = None  # gate run folder; its verdict fills the ladder column
    numerics: Numerics = PRESETS["fp32"]  # full precision setting; `precision` is its name

    def accuracy_text(self, root: Path) -> str:
        """The ladder's accuracy column: the gate run's verdict if given, else `accuracy`."""
        if self.accuracy_gate is None:
            return self.accuracy
        gate_dir = (
            self.accuracy_gate if self.accuracy_gate.is_absolute() else root / self.accuracy_gate
        )
        with (gate_dir / "gate.json").open(encoding="utf-8") as f:
            return str(json.load(f)["text"])

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["checkpoint"] = str(self.checkpoint)
        out["data_config"] = str(self.data_config)
        out["accuracy_gate"] = str(self.accuracy_gate) if self.accuracy_gate else None
        out["numerics"] = self.numerics.to_dict()
        return out


def parse_bench_config(raw: dict[str, Any]) -> BenchConfig:
    scored = raw["scored"]
    numerics = parse_numerics(raw["precision"])
    cfg = BenchConfig(
        name=str(raw["name"]),
        label=str(raw["label"]),
        change=str(raw["change"]),
        checkpoint=Path(raw["checkpoint"]),
        checkpoint_sha256=raw.get("checkpoint_sha256"),
        data_config=Path(raw["data_config"]),
        precision=numerics.name,
        deterministic=bool(raw.get("deterministic", False)),
        steps=int(raw["steps"]),
        batch_size=int(raw["batch_size"]),
        warmup=int(raw["warmup"]),
        repeats=int(raw["repeats"]),
        scored_starts=int(scored["starts"]),
        scored_starts_per_batch=int(scored["starts_per_batch"]),
        scored_members=int(scored["members"]),
        scored_perturbation_scale=float(scored["perturbation_scale"]),
        scored_repeats=int(scored["repeats"]),
        util_period_s=float(raw["util_period_s"]),
        accuracy=str(raw.get("accuracy", "")),
        why=str(raw.get("why", "")),
        log_step=int(raw.get("step", 4)),
        accuracy_gate=Path(raw["accuracy_gate"]) if raw.get("accuracy_gate") else None,
        numerics=numerics,
    )
    if min(cfg.steps, cfg.batch_size, cfg.repeats, cfg.scored_repeats) < 1:
        raise ValueError("steps, batch_size and repeats must be >= 1")
    return cfg


def load_bench_config(path: Path) -> BenchConfig:
    with path.open(encoding="utf-8") as f:
        return parse_bench_config(yaml.safe_load(f))


# --------------------------------------------------------------------------- measurements


def rollout_fn(
    model: StepModel,
    state0: torch.Tensor,
    steps: int,
    precision: str | Numerics,
    device: torch.device,
) -> Callable[[], torch.Tensor]:
    """One rollout batch: feed the model its own output `steps` times (nothing else)."""
    numerics = parse_numerics(precision) if isinstance(precision, str) else precision
    stepper = Stepper(model, numerics, device)
    start = stepper.prepare(state0)

    def run() -> torch.Tensor:
        state = start
        with torch.no_grad():
            for _ in range(steps):
                state = stepper.step(state)
        return state

    return run


def measure_rollout_loop(
    model: StepModel, series: torch.Tensor, batch: int, cfg: BenchConfig, device: torch.device
) -> dict[str, Any]:
    index = torch.arange(batch) % series.shape[0]
    fn = rollout_fn(model, series[index].to(device), cfg.steps, cfg.numerics, device)
    for _ in range(cfg.warmup):
        fn()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with UtilizationSampler(cfg.util_period_s) as util:
        timing = time_fn(fn, device, warmup=0, trials=cfg.repeats, min_trial_s=0.0)
    steps = batch * cfg.steps
    out: dict[str, Any] = {
        "batch": batch,
        "steps_per_rollout": cfg.steps,
        "rollout_batch_s_median": timing.median_s,
        "rollout_batch_s_min": timing.min_s,
        "rollout_batch_s_max": timing.max_s,
        "repeats": timing.trials,
        "model_steps_per_s": steps / timing.median_s,
        "model_steps_per_s_min": steps / timing.max_s,
        "model_steps_per_s_max": steps / timing.min_s,
        "rollouts_per_s": batch / timing.median_s,
        "ms_per_step": 1000 * timing.median_s / cfg.steps,
    }
    if device.type == "cuda":
        out["peak_mem_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        out["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
    return out | util.summary()


def measure_scored(
    model: StepModel, data: RolloutData, cfg: BenchConfig, device: torch.device
) -> dict[str, Any]:
    """End-to-end Step 3 path (gather + copy + rollout + scoring) on the first N daily starts."""
    rcfg = RolloutConfig(
        name=cfg.name,
        checkpoint=cfg.checkpoint,
        checkpoint_sha256=None,
        data_config=cfg.data_config,
        split="test",
        first_start=None,
        last_start=None,
        start_stride_hours=24,
        steps=cfg.steps,
        ensemble_size=cfg.scored_members,
        perturbation_scale=cfg.scored_perturbation_scale,
        seed=0,
        starts_per_batch=cfg.scored_starts_per_batch,
        precision=cfg.precision,
        numerics=cfg.numerics,
        deterministic=cfg.deterministic,
        baselines=True,
    )
    starts = select_starts(data.times, None, None, 24, cfg.steps, data.step_hours)
    starts = starts[: cfg.scored_starts]
    engine = RolloutEngine(model, data, rcfg, device)

    def job() -> None:
        for batch in engine.batches(starts):
            engine.run_batch(batch)
        synchronize(device)

    job()  # warmup
    seconds = []
    for _ in range(cfg.scored_repeats):
        t0 = time.perf_counter()
        job()
        seconds.append(time.perf_counter() - t0)
    rollouts = len(starts) * cfg.scored_members
    median = statistics.median(seconds)
    return {
        "starts": len(starts),
        "members": cfg.scored_members,
        "rollouts": rollouts,
        "seconds_median": median,
        "seconds_min": min(seconds),
        "seconds_max": max(seconds),
        "rollouts_per_s": rollouts / median,
        "model_steps_per_s": rollouts * cfg.steps / median,
        "note": "includes host->GPU copies and per-step scoring; excludes Parquet writing",
    }


# --------------------------------------------------------------------------- results table


def append_ladder_row(root: Path, row: dict[str, Any]) -> tuple[Path, int]:
    """Add one row to results/perf/ladder.csv (created with a header if missing)."""
    path = root / LADDER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    if existing and list(existing[0]) != LADDER_COLUMNS:
        raise ValueError(f"{path} has different columns than LADDER_COLUMNS; migrate it first")
    number = len(existing)  # row 0 = baseline
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LADDER_COLUMNS, lineterminator="\n")
        if not existing:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LADDER_COLUMNS} | {"row": number})
    return path, number
