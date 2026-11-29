"""Step 2: train a StepModel to predict the state 6 hours ahead, then score it on the
validation years against two baselines (persistence and climatology)."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from rollout_engine.data.config import DataConfig
from rollout_engine.data.dataset import Era5Cache, day_of_year_and_slot
from rollout_engine.models import StepModel, build_model, count_parameters, save_checkpoint
from rollout_engine.scoring import (
    latitude_weights,
    rmse_from_mse,
    weighted_acc,
    weighted_mse,
    weighted_mse_loss,
)
from rollout_engine.seeding import set_seed

# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class TrainSettings:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    warmup_steps: int
    grad_clip: float
    precision: str
    seed: int
    log_every: int
    max_steps: int | None


@dataclass(frozen=True)
class EvalSettings:
    lead_steps: tuple[int, ...]
    init_stride: int
    batch_size: int


@dataclass(frozen=True)
class TrainConfig:
    name: str
    data_config: Path
    model: dict[str, Any]
    train: TrainSettings
    eval: EvalSettings
    checkpoint_dir: Path

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["data_config"] = str(self.data_config)
        out["checkpoint_dir"] = str(self.checkpoint_dir)
        out["eval"]["lead_steps"] = list(self.eval.lead_steps)
        return out


PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def parse_train_config(raw: dict[str, Any]) -> TrainConfig:
    train = TrainSettings(**raw["train"])
    if train.precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    ev = raw["eval"]
    return TrainConfig(
        name=str(raw["name"]),
        data_config=Path(raw["data_config"]),
        model=dict(raw["model"]),
        train=train,
        eval=EvalSettings(
            tuple(int(x) for x in ev["lead_steps"]), int(ev["init_stride"]), int(ev["batch_size"])
        ),
        checkpoint_dir=Path(raw["checkpoint_dir"]),
    )


def load_train_config(path: Path) -> TrainConfig:
    with path.open(encoding="utf-8") as f:
        return parse_train_config(yaml.safe_load(f))


def with_overrides(cfg: TrainConfig, epochs: int | None, max_steps: int | None) -> TrainConfig:
    train = cfg.train
    if epochs is not None:
        train = replace(train, epochs=epochs)
    if max_steps is not None:
        train = replace(train, max_steps=max_steps)
    return replace(cfg, train=train)


# --------------------------------------------------------------------------- helpers


def learning_rate(step: int, total: int, warmup: int, peak: float) -> float:
    """Linear warmup to `peak`, then cosine decay to 0 at `total`."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def normalized_static(cache: Era5Cache) -> torch.Tensor:
    """Each static field scaled to mean 0, std 1 over the grid."""
    static = torch.from_numpy(cache.static()).float()
    mean = static.mean(dim=(1, 2), keepdim=True)
    std = static.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return (static - mean) / std


def residual_scale(cache: Era5Cache) -> torch.Tensor:
    """Typical 6-hour change of each channel, in normalized units."""
    return torch.tensor(cache.stats["diff_std"]) / torch.tensor(cache.stats["std"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- evaluation


@torch.no_grad()
def one_step_loss(
    model: StepModel, series: torch.Tensor, w_lat: torch.Tensor, batch: int, device: torch.device
) -> float:
    """Mean latitude-weighted MSE (normalized units) over every (t, t+1) pair, FP32."""
    model.eval()
    total, count = 0.0, 0
    for start in range(0, series.shape[0] - 1, batch):
        stop = min(start + batch, series.shape[0] - 1)
        x = series[start:stop].to(device)
        y = series[start + 1 : stop + 1].to(device)
        total += float(weighted_mse(model(x), y, w_lat).mean(dim=1).sum())
        count += stop - start
    return total / count


@torch.no_grad()
def evaluate_against_baselines(
    model: StepModel,
    series: torch.Tensor,
    times: np.ndarray,
    climatology_norm: torch.Tensor,
    std: torch.Tensor,
    w_lat: torch.Tensor,
    cfg: EvalSettings,
    step_hours: int,
    channels: list[str],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Roll the model forward from many start times; score model, persistence, climatology.

    Everything is in normalized units internally; RMSE is reported in physical units
    (RMSE_physical = RMSE_normalized * std, exact because normalization is linear).
    """
    model.eval()
    max_lead = max(cfg.lead_steps)
    inits = np.arange(0, series.shape[0] - max_lead, cfg.init_stride)
    n_ch = len(channels)
    names = ("model", "persistence", "climatology")
    mse = {
        (n, lead): torch.zeros(n_ch, dtype=torch.float64) for n in names for lead in cfg.lead_steps
    }
    acc = {
        (n, lead): torch.zeros(n_ch, dtype=torch.float64) for n in names for lead in cfg.lead_steps
    }

    def clim_at(index: np.ndarray) -> torch.Tensor:
        day, slot = day_of_year_and_slot(times[index], step_hours)
        return climatology_norm[torch.from_numpy(day - 1), torch.from_numpy(slot)].to(device)

    for start in range(0, len(inits), cfg.batch_size):
        batch = inits[start : start + cfg.batch_size]
        x0 = series[torch.from_numpy(batch)].to(device)
        state = x0
        for lead in range(1, max_lead + 1):
            state = model(state)
            if lead not in cfg.lead_steps:
                continue
            truth = series[torch.from_numpy(batch + lead)].to(device)
            clim = clim_at(batch + lead)
            for name, pred in (("model", state), ("persistence", x0), ("climatology", clim)):
                mse[(name, lead)] += weighted_mse(pred, truth, w_lat).double().sum(dim=0).cpu()
                if name != "climatology":  # ACC of climatology is undefined (zero anomaly)
                    acc[(name, lead)] += (
                        weighted_acc(pred, truth, clim, w_lat).double().sum(dim=0).cpu()
                    )

    rows = []
    n = len(inits)
    for name in names:
        for lead in cfg.lead_steps:
            rmse = rmse_from_mse((mse[(name, lead)] / n)[None].float()) * std
            for c, channel in enumerate(channels):
                rows.append(
                    {
                        "forecast": name,
                        "lead_steps": lead,
                        "lead_hours": lead * step_hours,
                        "channel": channel,
                        "rmse": float(rmse[c]),
                        "acc": None if name == "climatology" else float(acc[(name, lead)][c] / n),
                        "n_inits": n,
                    }
                )
    return rows


# --------------------------------------------------------------------------- training


@dataclass
class TrainResult:
    history: list[dict[str, Any]]
    step_log: list[dict[str, Any]]
    scores: list[dict[str, Any]]
    best_checkpoint: Path
    info: dict[str, Any]


def train(
    cfg: TrainConfig,
    data_cfg: DataConfig,
    checkpoint_dir: Path,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> TrainResult:
    settings = cfg.train
    set_seed(settings.seed)
    cache = Era5Cache.open(data_cfg.cache_dir)
    channels = cache.channels
    log("loading data ...")
    train_series, _ = cache.load_split("train", normalized=True)
    val_series, val_times = cache.load_split("val", normalized=True)
    n_pairs = train_series.shape[0] - 1
    log(f"train pairs {n_pairs}, val steps {val_series.shape[0]}, channels {channels}")

    static = normalized_static(cache)
    _, n_ch, height, width = train_series.shape
    model_kwargs = {k: v for k, v in cfg.model.items() if k != "name"}
    model = build_model(
        cfg.model["name"],
        channels=n_ch,
        n_static=static.shape[0],
        grid=[height, width],
        **model_kwargs,
    )
    model.set_data_constants(static, residual_scale(cache))
    model.to(device)
    n_params = count_parameters(model)
    log(f"model {cfg.model['name']}: {n_params:,} parameters")

    w_lat = latitude_weights(cache.latitude).to(device)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": settings.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=settings.lr,
        betas=(0.9, 0.95),
    )
    steps_per_epoch = n_pairs // settings.batch_size
    total_steps = settings.epochs * steps_per_epoch
    if settings.max_steps is not None:
        total_steps = min(total_steps, settings.max_steps)
    autocast_dtype = PRECISIONS[settings.precision]
    generator = torch.Generator().manual_seed(settings.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    extra_base = {
        "train_config": cfg.to_dict(),
        "data_config": data_cfg.to_dict(),
        "channels": channels,
        "stats_mean": list(cache.stats["mean"]),
        "stats_std": list(cache.stats["std"]),
        "parameters": n_params,
    }
    history: list[dict[str, Any]] = []
    step_log: list[dict[str, Any]] = []
    best_val = math.inf
    best_path = checkpoint_dir / "best.pt"
    step = 0
    t_start = time.perf_counter()
    log(
        f"training: {settings.epochs} epochs x {steps_per_epoch} steps "
        f"(batch {settings.batch_size}), total {total_steps} steps, precision {settings.precision}"
    )

    for epoch in range(1, settings.epochs + 1):
        model.train()
        order = torch.randperm(n_pairs, generator=generator)
        running = torch.zeros((), device=device)  # whole epoch (for the epoch row)
        running_n = 0
        window = torch.zeros((), device=device)  # since the last log line (for the chart)
        window_n = 0
        t_epoch = t_window = time.perf_counter()
        for b in range(steps_per_epoch):
            if step >= total_steps:
                break
            index = order[b * settings.batch_size : (b + 1) * settings.batch_size]
            x = train_series[index].to(device, non_blocking=True)
            y = train_series[index + 1].to(device, non_blocking=True)
            lr = learning_rate(step, total_steps, settings.warmup_steps, settings.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            with torch.autocast(
                device.type,
                dtype=autocast_dtype or torch.float32,
                enabled=autocast_dtype is not None,
            ):
                pred = model(x)
            loss = weighted_mse_loss(pred.float(), y, w_lat)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            optimizer.step()
            running += loss.detach()
            running_n += 1
            window += loss.detach()
            window_n += 1
            step += 1
            if step % settings.log_every == 0 or step == total_steps:
                avg = float(window) / window_n  # mean over the last `log_every` steps only
                rate = window_n * settings.batch_size / (time.perf_counter() - t_window)
                step_log.append({"step": step, "epoch": epoch, "train_loss": avg, "lr": lr})
                window.zero_()
                window_n = 0
                t_window = time.perf_counter()
                log(
                    f"epoch {epoch} step {step}/{total_steps}  loss {avg:.5f}  lr {lr:.2e}  "
                    f"{rate:.0f} samples/s"
                )
        epoch_loss = float(running) / max(1, running_n)
        val_loss = one_step_loss(model, val_series, w_lat, cfg.eval.batch_size * 2, device)
        seconds = time.perf_counter() - t_epoch
        history.append(
            {
                "epoch": epoch,
                "steps": step,
                "train_loss": epoch_loss,
                "val_loss": val_loss,
                "seconds": round(seconds, 1),
            }
        )
        log(
            f"== epoch {epoch}: train loss {epoch_loss:.5f}  val loss {val_loss:.5f}  "
            f"({seconds:.0f} s)"
        )
        extra = extra_base | {"epoch": epoch, "step": step, "val_loss": val_loss}
        save_checkpoint(checkpoint_dir / "last.pt", model, extra)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(best_path, model, extra)
            log(f"   new best -> {best_path.name}")
        if step >= total_steps:
            break

    train_seconds = time.perf_counter() - t_start
    peak_gib = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None

    log("\nscoring the best checkpoint on the validation years (FP32) ...")
    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["state_dict"])
    std = torch.tensor(cache.stats["std"])
    mean = torch.tensor(cache.stats["mean"])
    clim = torch.from_numpy(cache.climatology().values)
    clim_norm = (clim - mean.view(1, 1, -1, 1, 1)) / std.view(1, 1, -1, 1, 1)
    scores = evaluate_against_baselines(
        model,
        val_series,
        val_times,
        clim_norm,
        std,
        w_lat,
        cfg.eval,
        data_cfg.time_step_hours,
        channels,
        device,
    )
    info = {
        "parameters": n_params,
        "steps": step,
        "epochs_run": len(history),
        "train_seconds": round(train_seconds, 1),
        "peak_gpu_memory_gib": round(peak_gib, 3) if peak_gib is not None else None,
        "best_val_loss": best_val,
        "best_epoch": best["extra"]["epoch"],
        "checkpoint_sha256": sha256(best_path),
        "checkpoint_bytes": best_path.stat().st_size,
    }
    return TrainResult(history, step_log, scores, best_path, info)
