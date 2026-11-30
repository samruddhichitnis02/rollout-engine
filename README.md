# rollout-engine

**A fast, reproducible engine for batched autoregressive inference — profiled, optimized, and
scaled out with Ray. Case study: weather forecast backtesting.**

Autoregressive models run one step at a time and feed each output back in as the next input:
an LLM decoding tokens, a weather model stepping forward six hours, a physics simulator, a
robot policy. At scale (many start points × many steps × ensembles) this loop dominates the
cost of inference. `rollout-engine` is a pluggable engine for running, scoring and optimizing
that loop on GPUs, with every number traceable to a logged run.

> **Status:** Steps 0–4 of 11 complete (environment, data, model, rollout harness, baseline
> performance). The optimization ladder (Step 5), profiling, performance model, Ray, and
> Kubernetes/Slurm come next. See [Roadmap](#roadmap).
>
> **Every number below is generated from a saved results file by `rollout-engine report`
> and links to the log of the run that produced it.** Labels: **Measured** = run on real
> hardware (named). Later steps add *Local cluster* and *Predicted* labels.

<!-- report:gif -->
![One 10-day rollout: truth, forecast, error](docs/figures/rollout.gif)

*One deterministic FP32 rollout from the first test start time (2020-01-01T00 UTC), not hand-picked. Latitude-weighted RMSE at +240 h: z500 780 m²/s², t2m 3.21 K.* [log](logs/step3/2026-11-29_16-12-15_rollout_gif.log) · [manifest](results/step3/2026-11-29_16-12-15_rollout_gif/manifest.json) · [frame_rmse.csv](results/step3/2026-11-29_16-12-15_rollout_gif/frame_rmse.csv)
<!-- /report:gif -->

## Contents

- [Results at a glance](#results-at-a-glance)
- [How the engine works](#how-the-engine-works)
- [Step 0 — Environment and hardware calibration](#step-0--environment-and-hardware-calibration)
- [Step 1 — Case-study data](#step-1--case-study-data)
- [Step 2 — Model and training](#step-2--model-and-training)
- [Step 3 — Rollout and scoring harness](#step-3--rollout-and-scoring-harness)
- [Step 4 — Baseline performance](#step-4--baseline-performance)
- [Reproducibility and logging](#reproducibility-and-logging)
- [How this carries over to LLM inference](#how-this-carries-over-to-llm-inference)
- [Case study: weather forecast backtesting](#case-study-weather-forecast-backtesting)
- [Honest limits (so far)](#honest-limits-so-far)
- [Reproduce everything](#reproduce-everything)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)

## Results at a glance

All results measured on one **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB, Ampere sm_86)**,
WSL2 Ubuntu 24.04, PyTorch 2.15.0 + CUDA 13.2.

<!-- report:glance -->
| Result | Value | Type | Evidence |
|---|---|---|---|
| Dense matmul peak, FP32 / TF32 / FP16 / BF16 | 8.6 / 13.3 / 26.3 / 26.6 TFLOPS | Measured (RTX 3060 Laptop GPU) | [log](logs/step0/2026-11-29_11-01-51_calibrate.log) · [manifest](results/step0/2026-11-29_11-01-51_calibrate/manifest.json) · [peaks.json](results/step0/2026-11-29_11-01-51_calibrate/peaks.json) |
| GPU memory bandwidth (device copy) | 314 GB/s | Measured (RTX 3060 Laptop GPU) | [log](logs/step0/2026-11-29_11-01-51_calibrate.log) · [manifest](results/step0/2026-11-29_11-01-51_calibrate/manifest.json) · [peaks.json](results/step0/2026-11-29_11-01-51_calibrate/peaks.json) |
| Case-study data (ERA5 64x32, 6-hourly) | 61,364 snapshots, 2.40 GiB cache | Measured (local disk) | [log](logs/step1/2026-11-29_12-05-01_data_check.log) · [manifest](results/step1/2026-11-29_12-05-01_data_check/manifest.json) · [data_check.json](results/step1/2026-11-29_12-05-01_data_check/data_check.json) |
| Model (ViT, Step 2) | 4,882,708 parameters, trained in 19.6 min | Measured (RTX 3060 Laptop GPU) | [log](logs/step2/2026-11-29_12-20-47_train_vit_small.log) · [manifest](results/step2/2026-11-29_12-20-47_train_vit_small/manifest.json) · [training_summary.json](results/step2/2026-11-29_12-20-47_train_vit_small/training_summary.json) |
| z500 RMSE at 5 days, test year 2020 (model / persistence / climatology) | 708 / 1025 / 800 m²/s² | Measured (RTX 3060 Laptop GPU) | [log](logs/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5.log) · [manifest](results/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5/manifest.json) · [summary.csv](results/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5/summary.csv) |
| Determinism (same config, run twice) | 213,600 scores bitwise identical: True | Measured (RTX 3060 Laptop GPU) | [log](logs/step3/2026-11-29_13-56-14_compare.log) · [manifest](results/step3/2026-11-29_13-56-14_compare/manifest.json) · [comparison.json](results/step3/2026-11-29_13-56-14_compare/comparison.json) |
| Baseline throughput (FP32, batch 80) | 543 model steps/s = 13.6 10-day rollouts/s | Measured (RTX 3060 Laptop GPU) | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) · [manifest](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/manifest.json) · [bench.json](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/bench.json) |
| Baseline latency (FP32, batch 1, one 10-day rollout) | 216 ms | Measured (RTX 3060 Laptop GPU) | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) · [manifest](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/manifest.json) · [bench.json](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/bench.json) |
<!-- /report:glance -->

## How the engine works

```mermaid
flowchart LR
    A[(WeatherBench 2<br/>ERA5 on GCS)] -->|data prepare| B[(Local cache<br/>per-year .npy,<br/>stats, climatology)]
    B -->|train| C[StepModel<br/>state t → state t+1]
    C --> D{{Rollout engine}}
    B --> D
    D -->|batch of starts × ensemble members| E[Autoregressive loop<br/>N steps, own output fed back]
    E -->|every step| F[Streaming scores<br/>RMSE, ACC, spread]
    F --> G[(Parquet score shards)]
    G --> H[Summary + reference<br/>accuracy gate]
    D --> I[Benchmark harness<br/>throughput, latency, memory]
    I --> J[(Optimization ladder<br/>results/perf/ladder.csv)]
    K[[Run logger: log file, manifest,<br/>results folder, RUN_LOG.md row]] -.wraps every command.- D
```

- **Pluggable model interface.** Any `torch.nn.Module` that maps `state(t) → state(t+1)` on
  `(batch, channels, lat, lon)` tensors plugs in by name (`@register_model("name")`); the
  engine never depends on the architecture. See
  [`models/base.py`](src/rollout_engine/models/base.py).
- **Batched autoregressive rollouts.** Many start times × ensemble members run as one batch;
  only the model's own output is fed back (truth is used for scoring only).
- **Streaming scores.** Each step is scored against ERA5 the moment it is produced; full
  forecasts are never stored. Scores follow the WeatherBench 2 definitions (area-weighted
  RMSE with the square root after time averaging; per-time ACC averaged over time).
- **Explicit precision.** `fp32` forces IEEE FP32 for both matmuls *and* cuDNN convolutions
  (PyTorch's default for convolutions is TF32). `tf32`, `bf16`, `fp16` are opt-in.
- **Deterministic by design.** Ensemble noise comes from a per-start-time random stream, so
  scores do not depend on batch size or on how start times are split across workers.

## Step 0 — Environment and hardware calibration

Achievable peaks of this GPU, measured (not taken from a spec sheet). They calibrate the
roofline (Step 6) and the performance model (Step 7). Each mode's numerical error vs FP64
proves it really used the precision it claims.

<!-- report:calibration -->
**Dense matmul** (square N×N, FLOPs = 2N³; peak = best median over N = 1024…8192). Measured (RTX 3060 Laptop GPU).

| Precision | Peak TFLOPS | Range over trials | At size | Rel. error vs FP64 |
|---|---|---|---|---|
| FP32 | **8.56** | 8.48–8.60 | 8192 N | 2.6e-07 |
| TF32 | **13.25** | 13.16–13.40 | 8192 N | 2.9e-04 |
| FP16 | **26.26** | 25.90–26.44 | 8192 N | 3.6e-04 |
| BF16 | **26.61** | 26.18–26.78 | 8192 N | 2.9e-03 |

**Memory and transfer bandwidth.**

| Transfer | GB/s | Range over trials | At size |
|---|---|---|---|
| GPU memory copy (read + write) | **313.6** | 313.1–313.8 | 1024 MiB |
| Host → GPU, pinned (PCIe) | **12.9** | 12.7–13.0 | 256 MiB |
| GPU → host, pinned (PCIe) | **13.1** | 13.0–13.1 | 256 MiB |

**Roofline ridge point** = peak FLOP/s ÷ copy bandwidth: a kernel must do at least this many FLOPs per byte of memory traffic to be compute-bound. *Derived from the two measured numbers above.*

| Precision | FLOPs per byte |
|---|---|
| FP32 | 27 |
| TF32 | 42 |
| FP16 | 84 |
| BF16 | 85 |

Evidence: [log](logs/step0/2026-11-29_11-01-51_calibrate.log) · [manifest](results/step0/2026-11-29_11-01-51_calibrate/manifest.json) · [measurements.csv](results/step0/2026-11-29_11-01-51_calibrate/measurements.csv) · [canonical peaks file](results/hardware/nvidia-geforce-rtx-3060-laptop-gpu.json)
<!-- /report:calibration -->

![Hardware calibration](docs/figures/calibration.png)

## Step 1 — Case-study data

ERA5 reanalysis from [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html)
at its lowest resolution (64 × 32 grid, 5.625°, 6-hourly), with the official WeatherBench 2
1990–2019 climatology for anomaly scores. The test year 2020 is the WeatherBench 2 headline
evaluation year and is never used for training or model selection. Normalization statistics
use training years only.

<!-- report:data -->
| Split | Years | Snapshots | Tensor (T×C×H×W) | First | Last |
|---|---|---|---|---|---|
| Train | 1979–2017 | 56,980 | 56980×5×32×64 | 1979-01-01T00 | 2017-12-31T18 |
| Val | 2018–2019 | 2,920 | 2920×5×32×64 | 2018-01-01T00 | 2019-12-31T18 |
| Test | 2020–2020 | 1,464 | 1464×5×32×64 | 2020-01-01T00 | 2020-12-31T18 |

| Channel | ERA5 variable | Units |
|---|---|---|
| z500 | geopotential @ 500 hPa | m**2 s**-2 |
| t850 | temperature @ 850 hPa | K |
| t2m | 2m_temperature | K |
| u10 | 10m_u_component_of_wind | m s**-1 |
| v10 | 10m_v_component_of_wind | m s**-1 |

| Cache size | Download + cache time | Static inputs |
|---|---|---|
| 2.40 GiB | 239 s | lsm, orography |

Evidence: [log](logs/step1/2026-11-29_11-57-07_data_prepare.log) · [manifest](results/step1/2026-11-29_11-57-07_data_prepare/manifest.json) · [prepare_summary.json](results/step1/2026-11-29_11-57-07_data_prepare/prepare_summary.json) (download) · [log](logs/step1/2026-11-29_12-05-01_data_check.log) · [manifest](results/step1/2026-11-29_12-05-01_data_check/manifest.json) · [data_check.json](results/step1/2026-11-29_12-05-01_data_check/data_check.json) (loader check)
<!-- /report:data -->

![First test snapshot](docs/figures/data_first_test_step.png)

## Step 2 — Model and training

A compact Vision Transformer ([`models/vit.py`](src/rollout_engine/models/vit.py)): the
32 × 64 map is cut into 2 × 2 patches (512 tokens, like words in an LLM), passed through 6
pre-norm transformer blocks (dim 256, 8 heads), and turned back into a map of **changes**;
next state = state + change. Land–sea mask and orography are extra input channels. The
output layer starts at zero, so the untrained model equals persistence. Trained with
latitude-weighted MSE, AdamW, warmup + cosine schedule, BF16 autocast (training only).

<!-- report:training -->
| Parameters | Steps | Epochs | Training time | Peak GPU memory | Best val loss | Checkpoint sha256 |
|---|---|---|---|---|---|---|
| 4,882,708 | 17,800 | 10 | 19.6 min | 0.99 GiB | 0.00542 | `57d543ed42010ca4…` |

| Epoch | Train loss | Val loss | Seconds |
|---|---|---|---|
| 1 | 0.02080 | 0.01072 | 115.3 |
| 2 | 0.00875 | 0.00768 | 115.6 |
| 3 | 0.00724 | 0.00684 | 115.2 |
| 4 | 0.00665 | 0.00640 | 116.9 |
| 5 | 0.00628 | 0.00612 | 117.3 |
| 6 | 0.00600 | 0.00588 | 118.7 |
| 7 | 0.00578 | 0.00567 | 119.2 |
| 8 | 0.00560 | 0.00553 | 118.0 |
| 9 | 0.00548 | 0.00545 | 119.3 |
| 10 | 0.00540 | 0.00542 | 119.5 |

Evidence: [log](logs/step2/2026-11-29_12-20-47_train_vit_small.log) · [manifest](results/step2/2026-11-29_12-20-47_train_vit_small/manifest.json) · [history.csv](results/step2/2026-11-29_12-20-47_train_vit_small/history.csv)
<!-- /report:training -->

![Training curve](docs/figures/training_curve.png)

*Note: in this run the "train" line is a running mean that resets every epoch, which causes
the drops at epoch boundaries (recorded in [RUN_LOG.md](RUN_LOG.md); fixed for future runs).
The validation line is unaffected.*

**Validation years 2018–2019** (model selection only), RMSE vs two baselines:

<!-- report:val_scores -->
| Lead | Channel | Model | Persistence | Climatology | Units |
|---|---|---|---|---|---|
| 6 h | z500 | **60.17** | 218.55 | 783.35 | m**2 s**-2 |
| 6 h | t850 | **0.47** | 1.18 | 3.18 | K |
| 6 h | t2m | **0.52** | 2.55 | 2.34 | K |
| 6 h | u10 | **0.49** | 1.48 | 3.44 | m s**-1 |
| 6 h | v10 | **0.51** | 1.79 | 3.59 | m s**-1 |
| 24 h | z500 | **172.06** | 569.93 | 784.11 | m**2 s**-2 |
| 24 h | t850 | **0.96** | 2.69 | 3.19 | K |
| 24 h | t2m | **0.86** | 1.72 | 2.32 | K |
| 24 h | u10 | **1.06** | 3.31 | 3.41 | m s**-1 |
| 24 h | v10 | **1.12** | 4.06 | 3.57 | m s**-1 |
| 120 h | z500 | **715.80** | 1001.47 | 784.34 | m**2 s**-2 |
| 120 h | t850 | **3.04** | 4.20 | 3.19 | K |
| 120 h | t2m | **2.23** | 2.84 | 2.32 | K |
| 120 h | u10 | 3.65 | 4.59 | **3.41** | m s**-1 |
| 120 h | v10 | 3.85 | 4.96 | **3.57** | m s**-1 |

Lowest RMSE in **bold**. Evidence: [log](logs/step2/2026-11-29_12-20-47_train_vit_small.log) · [manifest](results/step2/2026-11-29_12-20-47_train_vit_small/manifest.json) · [val_scores.csv](results/step2/2026-11-29_12-20-47_train_vit_small/val_scores.csv)
<!-- /report:val_scores -->

![Validation RMSE vs lead](docs/figures/val_rmse_vs_lead.png)

## Step 3 — Rollout and scoring harness

10-day rollouts (40 steps) from every day of the test year, with a 5-member ensemble
(Gaussian perturbations of the initial state, fixed seeds) and a single-forecast variant.
This FP32 run is the **reference**: every optimization in Step 5 must reproduce its scores
within a stated tolerance.

![RMSE at 1, 3, 5 and 10 days](docs/figures/skill_2020.png)

<!-- report:reference_scores -->
Test year 2020: 356 daily start times, 40 steps (10 days), FP32. Ensemble: 5 members. Units as in the data table. Lowest RMSE in **bold**.

| Lead | Channel | Ensemble mean | Single forecast | Persistence | Climatology | ACC (ens. mean) | Spread / skill |
|---|---|---|---|---|---|---|---|
| 1 day | z500 | 178.90 | **176.86** | 578.48 | 799.88 | 0.975 | 0.34 |
| 1 day | t850 | 0.98 | **0.98** | 2.72 | 3.24 | 0.952 | 0.26 |
| 1 day | t2m | 0.86 | **0.85** | 1.71 | 2.37 | 0.930 | 0.30 |
| 1 day | u10 | 1.07 | **1.06** | 3.30 | 3.42 | 0.949 | 0.34 |
| 1 day | v10 | 1.14 | **1.13** | 4.08 | 3.58 | 0.948 | 0.34 |
| 3 days | z500 | **470.03** | 471.01 | 929.57 | 799.72 | 0.820 | 0.27 |
| 3 days | t850 | **2.03** | 2.04 | 4.02 | 3.23 | 0.791 | 0.27 |
| 3 days | t2m | **1.54** | 1.55 | 2.60 | 2.37 | 0.774 | 0.24 |
| 3 days | u10 | **2.59** | 2.62 | 4.36 | 3.42 | 0.689 | 0.32 |
| 3 days | v10 | **2.73** | 2.77 | 4.95 | 3.58 | 0.680 | 0.33 |
| 5 days | z500 | **707.53** | 721.70 | 1025.22 | 800.13 | 0.583 | 0.31 |
| 5 days | t850 | **2.95** | 3.03 | 4.30 | 3.23 | 0.548 | 0.32 |
| 5 days | t2m | **2.15** | 2.20 | 2.89 | 2.37 | 0.561 | 0.30 |
| 5 days | u10 | 3.48 | 3.62 | 4.61 | **3.42** | 0.412 | 0.38 |
| 5 days | v10 | 3.69 | 3.84 | 5.05 | **3.58** | 0.390 | 0.38 |
| 10 days | z500 | 935.78 | 1025.74 | 1104.79 | **800.97** | 0.189 | 0.52 |
| 10 days | t850 | 3.77 | 4.18 | 4.54 | **3.24** | 0.175 | 0.54 |
| 10 days | t2m | 2.75 | 3.05 | 3.17 | **2.37** | 0.228 | 0.54 |
| 10 days | u10 | 3.99 | 4.50 | 4.79 | **3.42** | 0.107 | 0.59 |
| 10 days | v10 | 4.16 | 4.74 | 5.07 | **3.58** | 0.080 | 0.61 |

Evidence: [log](logs/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5.log) · [manifest](results/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5/manifest.json) · [summary.csv](results/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5/summary.csv) (ensemble) · [log](logs/step3/2026-11-29_13-56-23_rollout_reference_fp32_single.log) · [manifest](results/step3/2026-11-29_13-56-23_rollout_reference_fp32_single/manifest.json) · [summary.csv](results/step3/2026-11-29_13-56-23_rollout_reference_fp32_single/summary.csv) (single)
<!-- /report:reference_scores -->

![Scores vs lead time](docs/figures/reference_scores_vs_lead.png)

**Determinism.** The same config run twice gives the same scores bit for bit:

<!-- report:determinism -->
| Run | Rollouts | Model steps | Wall time (scored job) | Precision |
|---|---|---|---|---|
| Reference, 5 members | 1,780 | 71,200 | 137.2 s | fp32 |
| Reference, rerun | 1,780 | 71,200 | 139.0 s | fp32 |
| Reference, single forecast | 356 | 14,240 | 28.5 s | fp32 |

| Scores compared | Bitwise identical | Max relative MSE diff | Max ACC diff |
|---|---|---|---|
| 213,600 | True | 0 | 0 |

Evidence: [log](logs/step3/2026-11-29_13-56-14_compare.log) · [manifest](results/step3/2026-11-29_13-56-14_compare/manifest.json) · [comparison.json](results/step3/2026-11-29_13-56-14_compare/comparison.json)
<!-- /report:determinism -->

## Step 4 — Baseline performance

Timing method: untimed warmup rollouts, then CUDA-event timing of full 40-step rollouts,
median and range over repeated trials; peak memory from the CUDA caching allocator; GPU
utilization sampled with NVML every 100 ms (NVML "utilization" = fraction of time a kernel
was running, not compute efficiency). This is row 0 of the optimization ladder that Step 5
extends one change at a time.

![Baseline performance](docs/figures/baseline_perf.png)

<!-- report:ladder -->
| Row | Change | Model steps/s (range) | Rollouts/s | Batch-1 latency, ms (range) | Scored job rollouts/s | Peak mem GiB | GPU util % | Accuracy | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Baseline: FP32 eager | 543.0 (538.7-548.5) | 13.574 | 215.7 (180.2-240.0) | 13.0 | 0.454 | 99.9 | is the reference (Step 3) | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) |

Measured (RTX 3060 Laptop GPU); batch = rollouts per batch; one rollout = 40 steps (10 days). Evidence: [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) · [manifest](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/manifest.json) · [bench.json](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/bench.json) · [ladder table](results/perf/ladder.csv)
<!-- /report:ladder -->

<!-- report:perf_detail -->
| Measurement | Batch | Median | Range (fastest–slowest) | GPU util (mean) | Peak memory |
|---|---|---|---|---|---|
| Throughput: one batch of rollouts | 80 | 5.893 s per batch | 5.834–5.941 s | 99.9 % | 0.45 GiB |
| Latency: one rollout | 1 | 215.7 ms (5.39 ms/step) | 180.2–240.0 ms | 53.0 % | 0.02 GiB |
| Scored job (copy + rollout + scoring) | 320 total | 13.00 rollouts/s | 24.57–24.65 s | – | – |
<!-- /report:perf_detail -->

**What the baseline already shows:** with many rollouts per batch the GPU is kept busy; with a
single rollout it is idle a large share of the time, because each step is many small kernels
launched one by one from Python (the classic decode-latency problem). Memory use is far below
6 GB, leaving room for much larger batches. Scoring adds little on top of the model itself.
These observations set up Step 5 (batch sweep, BF16, `torch.compile`, CUDA graphs).

## Reproducibility and logging

- **Every command is a logged run.** One context manager
  ([`runlog.py`](src/rollout_engine/runlog.py)) captures all console output at the
  file-descriptor level (including C/C++ library output) into `logs/stepN/<timestamp>_<name>.log`,
  writes results to `results/stepN/<timestamp>_<name>/`, and appends a row to
  [RUN_LOG.md](RUN_LOG.md). Failed runs are kept, with their tracebacks.
- **Run manifest** next to every result: date and time, git commit and uncommitted files,
  config, seeds, package versions, GPU name and UUID, duration, status, output files.
- **Pinned environment:** exact versions in [`pyproject.toml`](pyproject.toml) and
  [`requirements-lock.txt`](requirements-lock.txt), installed only into a virtual environment
  ([`scripts/setup_env.sh`](scripts/setup_env.sh)).
- **Checkpoints are content-addressed:** rollout configs pin the checkpoint's SHA-256 and refuse
  any other file.
- **Mistakes are recorded,** with how they were found and fixed, in
  [RUN_LOG.md → Mistakes found and fixed](RUN_LOG.md#mistakes-found-and-fixed). Large files
  kept out of git (data cache, checkpoints) are listed there with path and size.

Runs this README is built from:

<!-- report:runs -->
| Step | Run | Status | Log |
|---|---|---|---|
| step0 | `2026-11-29_10-59-26_hardware` | ok | [log](logs/step0/2026-11-29_10-59-26_hardware.log) |
| step0 | `2026-11-29_11-01-51_calibrate` | ok | [log](logs/step0/2026-11-29_11-01-51_calibrate.log) |
| step1 | `2026-11-29_11-57-07_data_prepare` | ok | [log](logs/step1/2026-11-29_11-57-07_data_prepare.log) |
| step1 | `2026-11-29_12-05-01_data_check` | ok | [log](logs/step1/2026-11-29_12-05-01_data_check.log) |
| step2 | `2026-11-29_12-20-47_train_vit_small` | ok | [log](logs/step2/2026-11-29_12-20-47_train_vit_small.log) |
| step3 | `2026-11-29_13-49-03_rollout_reference_fp32_ens5` | ok | [log](logs/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5.log) |
| step3 | `2026-11-29_13-51-37_rollout_reference_fp32_ens5` | ok | [log](logs/step3/2026-11-29_13-51-37_rollout_reference_fp32_ens5.log) |
| step3 | `2026-11-29_13-56-14_compare` | ok | [log](logs/step3/2026-11-29_13-56-14_compare.log) |
| step3 | `2026-11-29_13-56-23_rollout_reference_fp32_single` | ok | [log](logs/step3/2026-11-29_13-56-23_rollout_reference_fp32_single.log) |
| step3 | `2026-11-29_16-12-15_rollout_gif` | ok | [log](logs/step3/2026-11-29_16-12-15_rollout_gif.log) |
| step4 | `2026-11-29_14-08-48_bench_baseline_fp32_eager` | ok | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) |
<!-- /report:runs -->

## How this carries over to LLM inference

| Here (weather rollouts) | LLM inference |
|---|---|
| Rollout loop: `state = model(state)` for 40 steps | Decode loop: one token per step, fed back as input |
| Start times × ensemble members in one batch | Many requests / sampled sequences in one batch |
| Batch-1 latency (one 10-day rollout) | Per-request decode latency (time per output token) |
| Throughput in model steps/s at large batch | Tokens/s in batched serving |
| Many small kernels per step at batch 1 → idle GPU | Launch-bound decode at small batch |
| CUDA graphs for the rollout loop (Step 5) | CUDA graphs for decode steps (vLLM, TensorRT-LLM) |
| BF16/FP16 + accuracy gate vs FP32 reference | Quantization (FP8/INT8) with eval-score gates |
| ONNX → TensorRT engine (Step 5) | TensorRT-LLM engines |
| Roofline: FLOPs per byte vs measured ridge point | Decode is memory-bound; prefill is compute-bound |
| Sharded backtest over start times with Ray | Sharded offline batch inference / evals with Ray |
| ViT over 512 patch tokens | Transformer over text tokens: same attention + MLP blocks |

## Case study: weather forecast backtesting

Backtesting a forecast model means re-running it from many past start dates and scoring every
step against what actually happened. It is a demanding inference workload: long rollouts (tens
of steps, errors compound), very many start points (every day of a year or decades), ensembles
that multiply the work, and a strict, well-defined accuracy metric (WeatherBench 2) to catch
any optimization that silently changes the answer.

## Honest limits (so far)

- One laptop GPU (RTX 3060 Laptop, 6 GB, power- and temperature-limited); the GPU reached high
  temperatures during benchmarks (recorded in each run's `bench.json`), and clocks vary with
  heat. Other GPUs will be measured (Kaggle/Colab) or predicted (labelled) in Step 7.
- The model is deliberately small and coarse (64 × 32 grid). It beats persistence at all leads
  and climatology at short-to-medium range; at the longest leads, and for 10 m winds,
  climatology is better (see the tables). The engine, not the model, is the focus.
- The ensemble uses simple Gaussian perturbations of the initial state. Its spread is well
  below its error (spread/skill < 1 in the table), i.e. it is under-dispersive; it exercises
  the ensemble code path and cost, not a calibrated probabilistic forecast.
- Single-step training only (no multi-step fine-tuning), which limits long-lead skill.
- Throughput and latency are for the FP32 eager baseline only; optimizations come in Step 5.

## Reproduce everything

```bash
# WSL2 Ubuntu with an NVIDIA GPU; everything installs into a virtual environment
bash scripts/setup_env.sh
source ~/venvs/rollout-engine/bin/activate

pytest                                       # unit + integration tests
rollout-engine hardware                      # Step 0: hardware report
rollout-engine calibrate                     # Step 0: measured TFLOPS + bandwidth
rollout-engine data prepare                  # Step 1: download ERA5 64x32 (WeatherBench 2)
rollout-engine data check                    # Step 1: loader + cache size
rollout-engine train                         # Step 2: train the ViT
rollout-engine rollout --config configs/rollout/reference_fp32_ens5.yaml --save-reference
rollout-engine rollout --config configs/rollout/reference_fp32_single.yaml --save-reference
rollout-engine compare <results/step3/run-A> <results/step3/run-B>   # determinism
rollout-engine gif                           # animated rollout (README figure)
rollout-engine bench --config configs/bench/baseline_fp32.yaml --ladder   # Step 4
rollout-engine report                        # rebuild README tables + figures from results
```

New training runs produce a new checkpoint; update `checkpoint` and `checkpoint_sha256` in
the rollout and bench configs to use it.

## Repository layout

```
configs/            data, training, rollout, benchmark and report configs (YAML)
src/rollout_engine/
  runlog.py         run logger: log capture, manifests, RUN_LOG.md
  hardware.py       GPU / driver / CUDA report
  bench/            calibration (Step 0), rollout benchmarks (Step 4), GPU monitor
  data/             ERA5 download, cache, normalization, climatology, loader
  models/           StepModel interface, registry, checkpoints, ViT, persistence
  engine/           rollout engine, precision modes, score shards, comparison
  scoring.py        WeatherBench 2 RMSE / ACC with latitude weights
  training.py       training loop + validation against baselines
  report.py         README tables and figures from saved results
tests/              unit and integration tests (fake WeatherBench 2 data, no network)
logs/stepN/         full console log of every run
results/stepN/      results + manifest of every run; results/reference, results/perf
docs/figures/       figures used in this README (copied/generated from results)
RUN_LOG.md          one row per run, mistakes found and fixed, large files
```

## Roadmap

| Step | What | Status |
|---|---|---|
| 0 | Environment, run logging, hardware calibration | ✅ done |
| 1 | Case-study data (ERA5, WeatherBench 2) | ✅ done |
| 2 | Model interface + small ViT forecaster | ✅ done |
| 3 | Rollout + streaming scoring harness, FP32 reference | ✅ done |
| 4 | Baseline performance | ✅ done |
| 5 | Optimization ladder: batch sweep, BF16, compile, CUDA graphs, data overlap, TensorRT | next |
| 6 | Profiling (PyTorch profiler, Nsight) and roofline | planned |
| 7 | Performance model; validate on Kaggle/Colab GPUs; predict H100 / B200 / Rubin | planned |
| 8 | Distributed inference with Ray (fault tolerance, 1 vs N workers identical) | planned |
| 9 | Docker, GitHub Actions, Kubernetes (KubeRay on kind), Slurm | planned |
| 10 | Observability, CI smoke test, README evidence checker | planned |
| 11 | Final results write-up | planned |

## License

[MIT](LICENSE)
