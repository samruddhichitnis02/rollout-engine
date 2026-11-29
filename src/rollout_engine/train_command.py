"""`rollout-engine train`: train a model, save checkpoint + training log + scores."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import torch

from rollout_engine.data.commands import resolve_config
from rollout_engine.data.dataset import Era5Cache
from rollout_engine.runlog import find_repo_root, human_size, record_large_file, start_run
from rollout_engine.training import load_train_config, train, with_overrides
from rollout_engine.training_plots import plot_scores, plot_training

DEFAULT_TRAIN_CONFIG = Path("configs/train/vit_small.yaml")


def cmd_train(
    config_path: Path, epochs: int | None, max_steps: int | None, device_name: str
) -> int:
    root = find_repo_root()
    path = config_path if config_path.is_file() else root / config_path
    cfg = with_overrides(load_train_config(path), epochs, max_steps)
    probe = cfg.train.max_steps is not None
    name = f"train_{cfg.name}" + ("_probe" if probe else "")
    _, data_cfg = resolve_config(cfg.data_config)
    with start_run(
        2, name, config=cfg.to_dict() | {"config_file": str(path)}, seeds={"torch": cfg.train.seed}
    ) as run:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if probe:
            print(f"NOTE: timing probe (max_steps={cfg.train.max_steps}); not a finished model.")
        ckpt_dir = (root / cfg.checkpoint_dir / cfg.name / run.run_id).resolve()
        result = train(cfg, data_cfg, ckpt_dir, device)

        run.save_csv("history", result.history)
        run.save_csv("step_log", result.step_log)
        run.save_csv("val_scores", result.scores)
        checkpoint = {
            "best": run.rel(result.best_checkpoint),
            "last": run.rel(result.best_checkpoint.with_name("last.pt")),
        } | result.info
        run.save_json("training_summary", checkpoint)
        run.save_figure(
            "training_curve",
            plot_training(result.history, result.step_log, f"Training {cfg.name} ({run.run_id})"),
        )
        cache = Era5Cache.open(data_cfg.cache_dir)
        units = {c["short"]: c.get("units") for c in cache.meta["channels"]}
        run.save_figure(
            "val_rmse_vs_lead",
            plot_scores(
                result.scores, units, f"Validation RMSE 2018-2019, {cfg.name} vs baselines"
            ),
        )

        record_large_file(
            root,
            run.rel(ckpt_dir),
            2 * result.info["checkpoint_bytes"],
            f"Step 2 checkpoints (best.pt, last.pt) of {cfg.name}; best sha256 "
            f"{result.info['checkpoint_sha256'][:16]}...",
            date=dt.date.today().isoformat(),
        )

        def score(forecast: str, channel: str, lead: int) -> float:
            return float(
                next(
                    r["rmse"]
                    for r in result.scores
                    if r["forecast"] == forecast
                    and r["channel"] == channel
                    and r["lead_steps"] == lead
                )
            )

        lead = max(cfg.eval.lead_steps)
        hours = lead * data_cfg.time_step_hours
        z = {f: score(f, "z500", lead) for f in ("model", "persistence", "climatology")}
        info = result.info
        label = "probe, " if probe else ""
        run.summary = (
            f"{label}{cfg.name}: {info['parameters']:,} params, {info['steps']} steps "
            f"in {info['train_seconds'] / 60:.1f} min, best val loss "
            f"{info['best_val_loss']:.5f}; z500 RMSE at {hours} h (val 2018-19): model "
            f"{z['model']:.0f}, persistence {z['persistence']:.0f}, climatology "
            f"{z['climatology']:.0f} m2/s2; checkpoint {human_size(info['checkpoint_bytes'])}"
        )
        print("\n" + run.summary)
    return 0
