# rollout-engine

**A fast, reproducible engine for batched autoregressive inference — profiled, optimized, and
scaled out with Ray. Case study: weather forecast backtesting.**

![task](https://img.shields.io/badge/task-batched%20autoregressive%20inference-blue)
![case study](https://img.shields.io/badge/case%20study-weather%20backtesting%20(ERA5)-green)
![hardware](https://img.shields.io/badge/measured%20on-RTX%203060%20Laptop%20GPU%2C%206%20GB-lightgrey)
![stack](https://img.shields.io/badge/PyTorch-2.15%20%2B%20CUDA%2013.2-orange)

**The problem.** Some models work step by step: they predict the next moment, then use their
own prediction to predict the moment after that. A language model does this one word at a
time; a weather model does it six hours at a time. Running millions of these steps is what
makes this kind of inference slow and expensive.

**What this is.** An engine that runs those step-by-step forecasts in large batches on a GPU,
scores every step as it goes, measures exactly how fast it runs, and then speeds it up one
change at a time. The test case: re-running a small weather model over a whole year of real
weather and checking every forecast against what actually happened.

> **Jump to:** [Result in one minute](#1-the-result-in-one-minute) ·
> [What we did](#2-what-we-did-in-order) · [The GPU](#3-the-gpu-measured-not-assumed) ·
> [The data](#4-the-data) · [The model](#5-the-model) ·
> [How good are the forecasts](#6-how-good-are-the-forecasts) ·
> [How fast is it](#7-how-fast-is-it-before-any-speed-ups) ·
> [Why this matters for LLMs](#8-why-this-matters-for-llm-inference) ·
> [Limits](#9-limits) · [Reproduce](#10-how-to-reproduce)

Every number on this page is read from a saved results file by `rollout-engine report` and
links to the log of the run that produced it. Nothing is typed in by hand.

---

## 1. The result in one minute

<table>
<tr>
<td width="58%">

### A correct, repeatable engine, with a measured starting point for the speed work

<!-- report:headline -->
|  | Number |
|---|---|
| 10-day forecasts scored on the test year 2020 | **1,780** (356 start days × 5 ensemble copies, 71,200 model steps) |
| Same job run twice: identical scores | **213,600 of 213,600**, bit for bit |
| Forecast error at 5 days (z500): model vs 'no change' vs 'typical weather' | **708** vs 1025 vs 800 m²/s² |
| Speed, 80 forecasts at a time | **543 model steps/s** = 13.6 10-day forecasts per second |
| Time for a forecast run on its own | **216 ms** for 40 steps |
| GPU working time, forecasts run one at a time | **53 %** (the rest is spent waiting for Python) |
| GPU memory used | **0.45 GB** of 6 GB |
<!-- /report:headline -->

</td>
<td>

**Three things to remember**

<!-- report:takeaways -->
1. **The engine is correct and repeatable.** 213,600 scores, computed twice, match to the last bit.
2. **The small model is useful for about 5 days** (z500 stays at ACC ≥ 0.6), against 1.5 days for a 'no change' forecast; after about 6 days, 'typical weather for the date' becomes the better guess.
3. **The GPU mostly waits when forecasts run one at a time:** 53 % working at batch 1 vs 99.9 % at batch 80, and only 0.45 GB of 6 GB memory is used. That is where the speed-ups will come from.
<!-- /report:takeaways -->

</td>
</tr>
</table>

<!-- report:gif -->
![Model forecast vs real weather, 10 days](docs/figures/rollout.gif)

*A 10-day forecast started on 2020-01-01, the first day of the test year (not hand-picked), at full precision (FP32). Left: the real weather (ERA5). Middle: the model's forecast. Right: forecast minus real. The error grows slowly as the forecast gets further from its start; at +240 h it is 780 m²/s² for z500 and 3.21 K for 2 m temperature.* [log](logs/step3/2026-11-29_16-48-04_rollout_gif.log) · [manifest](results/step3/2026-11-29_16-48-04_rollout_gif/manifest.json) · [frame_rmse.csv](results/step3/2026-11-29_16-48-04_rollout_gif/frame_rmse.csv)
<!-- /report:gif -->

---

## 2. What we did, in order

```mermaid
flowchart LR
    A["0 · Set up<br/>measure the GPU"] --> B["1 · Data<br/>42 years of ERA5"]
    B --> C["2 · Train<br/>a small ViT"]
    C --> D["3 · Rollouts<br/>score 1,780 forecasts"]
    D --> E["4 · Speed<br/>before any speed-ups"]
    E --> F["Next: speed-ups<br/>one change at a time"]
    style E fill:#d5e8d4,stroke:#2ca02c
    style F fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
```

| Step | What happened | Where |
|---|---|---|
| 0 | Built the run logger (every command saves its log, results and a manifest), measured the GPU's real peak speed | [`runlog.py`](src/rollout_engine/runlog.py), [`bench/peaks.py`](src/rollout_engine/bench/peaks.py) |
| 1 | Downloaded 42 years of ERA5 weather (WeatherBench 2), split by year, cached locally | [`data/`](src/rollout_engine/data) |
| 2 | Wrote a plug-in model interface and trained a small Vision Transformer to predict the weather 6 hours ahead | [`models/`](src/rollout_engine/models), [`training.py`](src/rollout_engine/training.py) |
| 3 | Built the rollout engine: 10-day forecasts from every day of 2020, scored at every step, with ensembles | [`engine/`](src/rollout_engine/engine) |
| 4 | Measured speed, latency, memory and GPU usage with a careful benchmark | [`bench/rollout_bench.py`](src/rollout_engine/bench/rollout_bench.py) |

![Wall time per stage](docs/figures/pipeline_times.png)

*How long each stage took on the laptop GPU. Training is the only long one.*

### How the engine works

```mermaid
flowchart LR
    A[("ERA5<br/>local cache")] --> B["Model<br/>now → +6 h"]
    A --> C{{"Rollout<br/>engine"}}
    B --> C
    C --> D["Feed output back<br/>40 times"]
    D --> E["Score every step<br/>against ERA5"]
    E --> F[("Score files")]
    C --> G["Speed<br/>benchmark"]
    G --> H[("Ladder table")]
```

- **Any model plugs in.** Anything that maps `state(t) → state(t+1)` registers by name
  ([`models/base.py`](src/rollout_engine/models/base.py)). The engine never depends on the
  architecture.
- **Only the model's own output is fed back.** The real weather is used for scoring only.
- **Forecasts are never stored.** Each step is scored the moment it is produced
  (WeatherBench 2 definitions of RMSE and ACC), then thrown away.
- **Precision is explicit.** `fp32` forces true FP32 for matmuls *and* convolutions
  (PyTorch quietly uses TF32 for convolutions by default). `tf32`, `bf16`, `fp16` are opt-in.
- **Results never depend on batch size.** Ensemble noise comes from a per-start-date random
  stream, so splitting the work across batches or workers changes nothing.

---

## 3. The GPU, measured not assumed

Spec sheets quote the desktop chip. This is a laptop GPU with power and heat limits, so its
real peak speed was measured first; later roofline and cost estimates use these numbers.

![Hardware calibration](docs/figures/calibration.png)

*Left: dense matmul speed in four number formats (16-bit math is about 3× faster than FP32).
Right: memory speed inside the GPU (about 314 GB/s) and over PCIe (about 13 GB/s).*

<details>
<summary><b>Full calibration numbers (click to open)</b></summary>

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

</details>

---

## 4. The data

ERA5 is a record of the Earth's past weather. We use the 64 × 32 grid version from
[WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html), a snapshot
every 6 hours, five fields per grid box: air pressure height (z500), temperature at 1.5 km
(t850), temperature at 2 m (t2m), and the two wind components at 10 m (u10, v10).

![Data split timeline](docs/figures/data_timeline.png)

*The model learns from 1979–2017, is tuned on 2018–2019, and is graded on 2020, which it never
sees before the final test.*

![First test snapshot](docs/figures/data_first_test_step.png)

*The five fields on 1 January 2020, 00 UTC: the first snapshot of the test year.*

<details>
<summary><b>Data tables (click to open)</b></summary>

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

Evidence: [log](logs/step1/2026-11-29_11-57-07_data_prepare.log) · [manifest](results/step1/2026-11-29_11-57-07_data_prepare/manifest.json) · [prepare_summary.json](results/step1/2026-11-29_11-57-07_data_prepare/prepare_summary.json) (download) · [log](logs/step1/2026-11-29_16-43-28_data_check.log) · [manifest](results/step1/2026-11-29_16-43-28_data_check/manifest.json) · [data_check.json](results/step1/2026-11-29_16-43-28_data_check/data_check.json) (loader check)
<!-- /report:data -->

</details>

---

## 5. The model

A compact Vision Transformer, the same family of model as an LLM, applied to a weather map
instead of text ([`models/vit.py`](src/rollout_engine/models/vit.py)).

```mermaid
flowchart LR
    P["Weather map<br/>5 fields × 32 × 64<br/>+ land/sea + terrain"] --> T["2 × 2 patches<br/>512 tokens"]
    T --> B["6 transformer blocks<br/>8 heads"]
    B --> H["Change per patch"]
    H --> O["Next map =<br/>map + change"]
```

It predicts the **change** over 6 hours rather than the whole new map, which is easier to
learn. The output layer starts at zero, so before training the model predicts "no change".

![Training curve](docs/figures/training_curve.png)

*Error on the training data (blue) and on the unseen validation years (orange) during the
20-minute training run. The two lines stay together: the model is not memorizing.*

<details>
<summary><b>Training numbers and validation table (click to open)</b></summary>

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

Validation years 2018–2019, used only to pick the best epoch:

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

</details>

---

## 6. How good are the forecasts?

Every day of 2020 was used as a starting point for a 10-day forecast, five times each with
slightly different starting conditions (an *ensemble*). Each forecast is compared against two
simple guesses: **persistence** ("the weather stays as it is now") and **climatology** ("the
weather is typical for this date").

![RMSE at 1, 3, 5 and 10 days](docs/figures/skill_2020.png)

*Forecast error by lead time. Lower is better. The model (blue) wins clearly up to 5 days.*

![Model vs baselines](docs/figures/improvement_2020.png)

*The same thing as percentages: how much lower the model's error is than each simple guess.
Positive = model better. Against climatology the model falls behind after about a week.*

![Useful-forecast horizon](docs/figures/horizon_2020.png)

*How many days each forecast stays useful (ACC ≥ 0.6, the usual threshold). The model stays
useful 3 to 10 times longer than "no change".*

![Scores vs lead time](docs/figures/reference_scores_vs_lead.png)

*Full curves at every 6-hour step. Dashed yellow = how much the five ensemble copies disagree;
it grows as the forecast gets further out, as it should.*

<details>
<summary><b>Score table and determinism check (click to open)</b></summary>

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

The whole job was run twice with the same settings:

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

</details>

---

## 7. How fast is it, before any speed-ups?

This is the starting line. Every speed-up that follows is measured against it and must give
the same scores as the FP32 reference above.

**How it was measured.** Warm-up runs first, then full 40-step forecasts timed with GPU
events, repeated 10 times; the middle value and the range are reported. GPU memory from the
CUDA allocator; GPU working time sampled every 100 ms with NVML.

![Baseline performance](docs/figures/baseline_perf.png)

*Left to right: throughput, time per forecast, how much of the time the GPU is working, and
the cost of scoring. With one forecast at a time the GPU waits almost half the time, because
each step is many small operations launched one by one from Python.*

<!-- report:ladder -->
| Row | Change | Model steps/s (range) | Rollouts/s | Batch-1 latency, ms (range) | Scored job rollouts/s | Peak mem GiB | GPU util % | Accuracy | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Baseline: FP32 eager | 543.0 (538.7-548.5) | 13.574 | 215.7 (180.2-240.0) | 13.0 | 0.454 | 99.9 | is the reference (Step 3) | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) |

Measured (RTX 3060 Laptop GPU); batch = rollouts per batch; one rollout = 40 steps (10 days). Evidence: [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) · [manifest](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/manifest.json) · [bench.json](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/bench.json) · [ladder table](results/perf/ladder.csv)
<!-- /report:ladder -->

<details>
<summary><b>Measurement detail (click to open)</b></summary>

<!-- report:perf_detail -->
| Measurement | Batch | Median | Range (fastest–slowest) | GPU util (mean) | Peak memory |
|---|---|---|---|---|---|
| Throughput: one batch of rollouts | 80 | 5.893 s per batch | 5.834–5.941 s | 99.9 % | 0.45 GiB |
| Latency: one rollout | 1 | 215.7 ms (5.39 ms/step) | 180.2–240.0 ms | 53.0 % | 0.02 GiB |
| Scored job (copy + rollout + scoring) | 320 total | 13.00 rollouts/s | 24.57–24.65 s | – | – |
<!-- /report:perf_detail -->

</details>

**What this tells us.** The GPU is nowhere near its limits: memory use is a fraction of the
6 GB, and at small batch the GPU is idle half the time. Larger batches, 16-bit math, kernel
fusion (`torch.compile`), CUDA graphs and TensorRT are the next steps, each added on its own
so that its effect can be measured.

---

## 8. Why this matters for LLM inference

The rollout loop here and the decode loop of a language model are the same problem.

| Here (weather) | LLM inference |
|---|---|
| `state = model(state)`, 40 times | one token per step, fed back as input |
| start days × ensemble copies in a batch | requests × samples in a batch |
| time for a forecast on its own | time per output token for a request |
| model steps per second at large batch | tokens per second in batched serving |
| GPU idle at small batch: many small kernels | launch-bound decode at small batch |
| CUDA graphs for the loop | CUDA graphs for decode (vLLM, TensorRT-LLM) |
| BF16/FP16 with a score check against FP32 | FP8/INT8 quantization with eval gates |
| ONNX → TensorRT engine | TensorRT-LLM engines |
| FLOPs per byte vs the measured GPU | memory-bound decode, compute-bound prefill |
| sharded backtest with Ray | sharded offline batch inference and evals |
| ViT over 512 map patches | transformer over text tokens |

---

## 9. Limits

- All measurements come from a laptop GPU (RTX 3060 Laptop, 6 GB) that slows down when hot;
  the temperature is recorded with each run. Other GPUs are measured or estimated later.
- The model is small and the grid is coarse (64 × 32). "Typical weather" beats it at the
  longest leads and for the 10 m winds.
- The ensemble uses simple random noise on the starting state; it tests the cost of
  ensembles, not a calibrated probabilistic forecast.
- The model is trained on 6-hour steps only, which limits long-range skill.
- Speed numbers so far are for plain FP32 PyTorch; the speed-ups come next.

---

## 10. How to reproduce

```bash
bash scripts/setup_env.sh && source ~/venvs/rollout-engine/bin/activate   # WSL2 Ubuntu + NVIDIA GPU
pytest
rollout-engine hardware && rollout-engine calibrate                        # step 0
rollout-engine data prepare && rollout-engine data check                   # step 1
rollout-engine train                                                       # step 2
rollout-engine rollout --config configs/rollout/reference_fp32_ens5.yaml --save-reference
rollout-engine rollout --config configs/rollout/reference_fp32_single.yaml --save-reference
rollout-engine compare <results/step3/run-A> <results/step3/run-B>         # step 3
rollout-engine gif
rollout-engine bench --config configs/bench/baseline_fp32.yaml --ladder    # step 4
rollout-engine report                                                      # rebuild this page
```

A new training run gives a new checkpoint; point the rollout and bench configs at it
(`checkpoint` and `checkpoint_sha256`).

**Everything is logged.** Each command writes its full console output to `logs/stepN/`, its
results and a manifest (git commit, config, seeds, package versions, GPU, duration) to
`results/stepN/`, and one row to [RUN_LOG.md](RUN_LOG.md), which also lists the mistakes
found along the way and the large files kept out of git. Checkpoints are pinned by SHA-256.
Exact package versions: [`requirements-lock.txt`](requirements-lock.txt).

<details>
<summary><b>Runs this page is built from (click to open)</b></summary>

<!-- report:runs -->
| Step | Run | Status | Log |
|---|---|---|---|
| step0 | `2026-11-29_10-59-26_hardware` | ok | [log](logs/step0/2026-11-29_10-59-26_hardware.log) |
| step0 | `2026-11-29_11-01-51_calibrate` | ok | [log](logs/step0/2026-11-29_11-01-51_calibrate.log) |
| step1 | `2026-11-29_11-57-07_data_prepare` | ok | [log](logs/step1/2026-11-29_11-57-07_data_prepare.log) |
| step1 | `2026-11-29_16-43-28_data_check` | ok | [log](logs/step1/2026-11-29_16-43-28_data_check.log) |
| step2 | `2026-11-29_12-20-47_train_vit_small` | ok | [log](logs/step2/2026-11-29_12-20-47_train_vit_small.log) |
| step3 | `2026-11-29_13-49-03_rollout_reference_fp32_ens5` | ok | [log](logs/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5.log) |
| step3 | `2026-11-29_13-51-37_rollout_reference_fp32_ens5` | ok | [log](logs/step3/2026-11-29_13-51-37_rollout_reference_fp32_ens5.log) |
| step3 | `2026-11-29_13-56-14_compare` | ok | [log](logs/step3/2026-11-29_13-56-14_compare.log) |
| step3 | `2026-11-29_13-56-23_rollout_reference_fp32_single` | ok | [log](logs/step3/2026-11-29_13-56-23_rollout_reference_fp32_single.log) |
| step3 | `2026-11-29_16-48-04_rollout_gif` | ok | [log](logs/step3/2026-11-29_16-48-04_rollout_gif.log) |
| step4 | `2026-11-29_14-08-48_bench_baseline_fp32_eager` | ok | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) |
<!-- /report:runs -->

</details>

### Repository map

```
configs/            data, training, rollout, benchmark and report settings (YAML)
src/rollout_engine/
  runlog.py         run logger: log capture, manifests, RUN_LOG.md
  bench/            GPU calibration, rollout benchmarks, GPU monitor
  data/             ERA5 download, cache, normalization, climatology, loader
  models/           model interface, registry, checkpoints, ViT, persistence
  engine/           rollout engine, precision modes, score files, comparison
  scoring.py        WeatherBench 2 RMSE / ACC
  training.py       training loop and validation against baselines
  report.py         this page's tables and figures, from saved results
tests/              unit and integration tests (fake data, no network)
logs/ results/      every run's log, results and manifest
docs/figures/       the figures on this page
RUN_LOG.md          one row per run, mistakes found and fixed, large files
```

## License

[MIT](LICENSE)
