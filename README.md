# rollout-engine

A fast, reproducible engine for batched autoregressive inference — profiled,
optimized, and scaled out with Ray. Case study: weather forecast backtesting.

> **Status: work in progress (Step 3 of 11).** No results are reported yet.
> Every number that appears here later will link to the log and results file
> that produced it.

## Setup (WSL2 Ubuntu, NVIDIA GPU)

Everything installs into a virtual environment; nothing is installed globally.

```bash
bash scripts/setup_env.sh               # creates ~/venvs/rollout-engine
source ~/venvs/rollout-engine/bin/activate
```

## Step 0 commands

```bash
pytest                                  # unit tests (CPU; GPU tests run if a GPU is present)
rollout-engine hardware                 # hardware report
rollout-engine calibrate                # measured matmul TFLOPS + memory bandwidth
```

## Step 1 commands (case-study data)

```bash
rollout-engine data prepare             # download ERA5 64x32 (WeatherBench 2), build cache
rollout-engine data check               # load every split, report shapes and cache size
```

Data: ERA5 from [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html),
64 x 32 grid, 6-hourly; train 1979-2017, validation 2018-2019, test 2020 (the WeatherBench 2
headline evaluation year). Settings: [configs/data/era5_64x32.yaml](configs/data/era5_64x32.yaml).
The cache lives outside the repo (`~/data/rollout-engine/`) and is listed in RUN_LOG.md.

## Step 2 and 3 commands (model + reference rollouts)

```bash
rollout-engine train                                                   # ViT, ~20 min on RTX 3060 Laptop
rollout-engine rollout --config configs/rollout/reference_fp32_ens5.yaml --save-reference
rollout-engine rollout --config configs/rollout/reference_fp32_single.yaml --save-reference
rollout-engine compare <results-folder-A> <results-folder-B>            # determinism check
```

Reference scores (FP32, deterministic) live in [results/reference/](results/reference/).

Logs go to `logs/stepN/`, results to `results/stepN/`, and every run adds one
line to [RUN_LOG.md](RUN_LOG.md).
