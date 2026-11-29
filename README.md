# rollout-engine

A fast, reproducible engine for batched autoregressive inference — profiled,
optimized, and scaled out with Ray. Case study: weather forecast backtesting.

> **Status: work in progress (Step 0 of 11).** No results are reported yet.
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

Logs go to `logs/stepN/`, results to `results/stepN/`, and every run adds one
line to [RUN_LOG.md](RUN_LOG.md).
