# rollout-engine

**A fast, reproducible engine for batched autoregressive inference — profiled, optimized, and
scaled out with Ray. Case study: weather forecast backtesting.**

![task](https://img.shields.io/badge/task-batched%20autoregressive%20inference-blue)
![case study](https://img.shields.io/badge/case%20study-weather%20backtesting%20(ERA5)-green)
![hardware](https://img.shields.io/badge/measured%20on-RTX%203060%20Laptop%20GPU%2C%206%20GB-lightgrey)
![stack](https://img.shields.io/badge/PyTorch-2.15%20%2B%20CUDA%2013.2-orange)

**The problem.** Some AI models make predictions one step at a time. They predict the next
moment, then feed that prediction back in to predict the moment after. A chatbot does this
one word at a time. A weather model does it six hours at a time. Running millions of these
steps is slow and costs a lot of GPU time.

**What this project does.** It runs many of these step-by-step forecasts at once on a GPU,
checks every step against real data, measures how fast it runs, and then makes it faster one
change at a time. The test case is a small weather model: make a 10-day forecast from every
day of a whole year and check each one against the weather that really happened.

> **Jump to:** [Result in one minute](#1-the-result-in-one-minute) ·
> [What we did](#2-what-we-did-in-order) · [The GPU](#3-the-gpu-measured-not-assumed) ·
> [The data](#4-the-data) · [The model](#5-the-model) ·
> [How good are the forecasts](#6-how-good-are-the-forecasts) ·
> [How fast is it](#7-how-fast-is-it-before-any-speed-ups) ·
> [Speed-up 1: batch size](#8-speed-up-1-how-many-forecasts-at-once) ·
> [Speed-up 2: fewer bits](#9-speed-up-2-fewer-bits-per-number) ·
> [Speed-up 3: torch.compile](#10-speed-up-3-torchcompile) ·
> [Speed-up 4: CUDA graphs](#11-speed-up-4-cuda-graphs) ·
> [Reproduce](#12-how-to-reproduce)

Every number on this page comes from a saved result file (`rollout-engine report` fills them
in) and links to the log of the run that made it. No number is typed in by hand.

---

## 1. The result in one minute

<!-- report:headline -->
|  | Number |
|---|---|
| 10-day forecasts made and checked for the test year 2020 | **1,780** (356 start days × 5 slightly different copies, 71,200 model steps) |
| Same job run twice: scores that match exactly | **213,600 of 213,600**, bit for bit |
| Error after 5 days (z500, lower is better): model vs 'no change' vs 'typical weather' | **708** vs 1025 vs 800 m²/s² |
| Speed with 80 forecasts at a time | **543 model steps per second** = 13.6 ten-day forecasts per second |
| Time for one forecast on its own | **216 ms** for 40 steps (10 days) |
| Share of time the GPU is busy, one forecast at a time | **53 %** (the rest of the time it waits for Python) |
| GPU memory used | **0.45 GB** of 6 GB |
| Fastest version that passes the accuracy check (speed-up 2) | **TensorRT FP16, 32-bit map: 2,625 model steps per second**, 5.6× the 32-bit speed at the same 80 W power limit; all of 2020 in 31 s instead of 157 s |
| Quickest single forecast that passes the accuracy check (speed-up 4) | **25 ms** for 10 days (FP16 network, 32-bit map, torch.compile + one CUDA graph per step), 7× quicker than 32-bit (187 ms) at the same 80 W power limit |
| Best number of forecasts at once (speed-up 1) | **80**; running more at once is not faster |
<!-- /report:headline -->

**Three things to remember**

<!-- report:takeaways -->
1. **The engine gives the same answer every time.** 213,600 scores, computed twice, match exactly.
2. **The small model gives useful forecasts for about 5 days** (ACC ≥ 0.6 for z500). A 'no change' guess is useful for only 1.5 days. After about 6 days, 'typical weather for the date' becomes the better guess.
3. **Running more forecasts at once helps only up to a point.** With 1 forecast the GPU is busy 53 % of the time. With 16 or more it is busy at least 99.6 % of the time, so adding more does not make it faster: the limit is how fast the GPU can do 32-bit math.
<!-- /report:takeaways -->

<!-- report:gif -->
![Model forecast vs real weather, 10 days](docs/figures/rollout.gif)

*A 10-day forecast starting on 2020-01-01, the first day of the test year (not picked by hand). Left: the real weather. Middle: the model's forecast. Right: the difference. The error grows slowly the further ahead the forecast goes. After 240 hours it is 780 m²/s² for z500 and 3.21 K for 2 m temperature.* [log](logs/step3/2026-11-29_16-48-04_rollout_gif.log) · [manifest](results/step3/2026-11-29_16-48-04_rollout_gif/manifest.json) · [frame_rmse.csv](results/step3/2026-11-29_16-48-04_rollout_gif/frame_rmse.csv)
<!-- /report:gif -->

---

## 2. What we did, in order

```mermaid
flowchart LR
    A["0 · Set up<br/>measure the GPU"] --> B["1 · Data<br/>42 years of ERA5"]
    B --> C["2 · Train<br/>a small ViT"]
    C --> D["3 · Rollouts<br/>score 1,780 forecasts"]
    D --> E["4 · Speed<br/>the starting line"]
    E --> F["5 · Speed-ups<br/>one change at a time"]
```

| Step | What happened | Where |
|---|---|---|
| 0 | Set up logging (every command saves its output, results and settings) and measured the GPU's real top speed | [`runlog.py`](src/rollout_engine/runlog.py), [`bench/peaks.py`](src/rollout_engine/bench/peaks.py) |
| 1 | Downloaded 42 years of real weather data (ERA5), split it by year and saved it locally | [`data/`](src/rollout_engine/data) |
| 2 | Trained a small Vision Transformer to predict the weather 6 hours ahead. Any other model can be plugged in | [`models/`](src/rollout_engine/models), [`training.py`](src/rollout_engine/training.py) |
| 3 | Built the engine: a 10-day forecast from every day of 2020, 5 copies each, every step checked | [`engine/`](src/rollout_engine/engine) |
| 4 | Measured speed, time per forecast, memory and how busy the GPU is | [`bench/rollout_bench.py`](src/rollout_engine/bench/rollout_bench.py) |
| 5 | Made it faster, one change at a time, checking every time that the forecasts stay the same. Speed-up 1: how many forecasts run at once. Speed-up 2: fewer bits per number (16, 8, 4) and TensorRT. Speed-up 3: `torch.compile`. Speed-up 4: CUDA graphs | [`bench/sweep.py`](src/rollout_engine/bench/sweep.py), [`engine/gate.py`](src/rollout_engine/engine/gate.py), [`engine/numerics.py`](src/rollout_engine/engine/numerics.py), [`engine/tensorrt_backend.py`](src/rollout_engine/engine/tensorrt_backend.py) |

![Wall time per stage](docs/figures/pipeline_times.png)

*How long each step took on the laptop. Only training takes long.*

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
    G --> H[("Speed table")]
```

- **Any model works.** Any model that takes the weather now and returns the weather 6 hours
  later can be plugged in by name ([`models/base.py`](src/rollout_engine/models/base.py)).
- **The model only sees its own predictions.** The real weather is used only to check them.
- **Forecasts are not saved.** Each step is checked right away (RMSE and ACC, as defined by
  WeatherBench 2) and then thrown away, so memory and disk use stay small.
- **The number format is chosen on purpose.** `fp32` means real 32-bit math everywhere
  (PyTorch otherwise quietly uses a less exact format for some layers). `tf32`, `bf16` and
  `fp16` must be turned on by choice.
- **Splitting the work does not change the answer.** The random noise for each start day is
  fixed, so the same forecasts come out however the work is split up.

---

## 3. The GPU, measured not assumed

A laptop GPU has less power and cooling than the desktop version on the spec sheet, so we
measured its real top speed first. Later speed and cost estimates use these numbers.

![Hardware calibration](docs/figures/calibration.png)

*Left: how fast the GPU multiplies large matrices with four number formats (16-bit is about
3× faster than 32-bit). Right: how fast data moves inside the GPU (about 314 GB/s) and
between the computer and the GPU (about 13 GB/s).*

<details>
<summary><b>Full calibration numbers (click to open)</b></summary>

<!-- report:calibration -->
**Matrix multiply speed** (two N×N matrices, N = 1024 to 8192; we report the best size). Measured (RTX 3060 Laptop GPU).

| Number format | Top speed, TFLOPS | Slowest–fastest run | Matrix size | Error vs 64-bit |
|---|---|---|---|---|
| FP32 | **8.56** | 8.48–8.60 | 8192 N | 2.6e-07 |
| TF32 | **13.25** | 13.16–13.40 | 8192 N | 2.9e-04 |
| FP16 | **26.26** | 25.90–26.44 | 8192 N | 3.6e-04 |
| BF16 | **26.61** | 26.18–26.78 | 8192 N | 2.9e-03 |

**How fast data moves.**

| Copy | GB/s | Slowest–fastest run | Data size |
|---|---|---|---|
| Inside GPU memory | **313.6** | 313.1–313.8 | 1024 MiB |
| Computer → GPU (PCIe) | **12.9** | 12.7–13.0 | 256 MiB |
| GPU → computer (PCIe) | **13.1** | 13.0–13.1 | 256 MiB |

**Math per byte needed to keep the GPU busy** = top math speed ÷ memory speed. A GPU task that does less math than this per byte it reads waits on memory, not on math. *Worked out from the two tables above.*

| Number format | Math (FLOPs) per byte |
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

ERA5 is a record of the Earth's past weather. We use the small version from
[WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html): the world
split into a 64 × 32 grid, one snapshot every 6 hours, and five values in each grid box:
- **z500**: the height of the 500 hPa pressure level (about 5.5 km up)
- **t850**: the temperature about 1.5 km up
- **t2m**: the temperature 2 m above the ground
- **u10, v10**: the wind 10 m above the ground (east–west and north–south)

![Data split timeline](docs/figures/data_timeline.png)

*The model learns from 1979–2017, is tuned on 2018–2019, and is tested on 2020, which it
never sees before the final test.*

![First test snapshot](docs/figures/data_first_test_step.png)

*The five fields on 1 January 2020, 00 UTC: the first snapshot of the test year.*

<details>
<summary><b>Data tables (click to open)</b></summary>

<!-- report:data -->
| Part | Years | Snapshots | Shape (time × fields × lat × lon) | First | Last |
|---|---|---|---|---|---|
| Train | 1979–2017 | 56,980 | 56980×5×32×64 | 1979-01-01T00 | 2017-12-31T18 |
| Val | 2018–2019 | 2,920 | 2920×5×32×64 | 2018-01-01T00 | 2019-12-31T18 |
| Test | 2020–2020 | 1,464 | 1464×5×32×64 | 2020-01-01T00 | 2020-12-31T18 |

| Field | ERA5 name | Units |
|---|---|---|
| z500 | geopotential @ 500 hPa | m**2 s**-2 |
| t850 | temperature @ 850 hPa | K |
| t2m | 2m_temperature | K |
| u10 | 10m_u_component_of_wind | m s**-1 |
| v10 | 10m_v_component_of_wind | m s**-1 |

| Size on disk | Download time | Fixed maps given to the model |
|---|---|---|
| 2.40 GiB | 239 s | lsm, orography |

Evidence: [log](logs/step1/2026-11-29_11-57-07_data_prepare.log) · [manifest](results/step1/2026-11-29_11-57-07_data_prepare/manifest.json) · [prepare_summary.json](results/step1/2026-11-29_11-57-07_data_prepare/prepare_summary.json) (download) · [log](logs/step1/2026-11-29_16-43-28_data_check.log) · [manifest](results/step1/2026-11-29_16-43-28_data_check/manifest.json) · [data_check.json](results/step1/2026-11-29_16-43-28_data_check/data_check.json) (loader check)
<!-- /report:data -->

</details>

---

## 5. The model

A small Vision Transformer, the same kind of model that powers chatbots, but reading a
weather map instead of text ([`models/vit.py`](src/rollout_engine/models/vit.py)).

```mermaid
flowchart LR
    P["Weather map<br/>5 fields × 32 × 64<br/>+ land/sea + terrain"] --> T["2 × 2 patches<br/>512 tokens"]
    T --> B["6 transformer blocks<br/>8 heads"]
    B --> H["Change per patch"]
    H --> O["Next map =<br/>map + change"]
```

It predicts how much the weather **changes** in 6 hours, not the whole new map, because that
is easier to learn. Before training it predicts "no change".

![Training curve](docs/figures/training_curve.png)

*Error on the training years (blue) and on years it has not seen (orange) during the
20-minute training. The two lines stay close, so the model is learning, not memorizing.*

<details>
<summary><b>Training numbers and validation table (click to open)</b></summary>

<!-- report:training -->
| Parameters | Steps | Epochs | Training time | Peak GPU memory | Best validation loss | Model file fingerprint (sha256) |
|---|---|---|---|---|---|---|
| 4,882,708 | 17,800 | 10 | 19.6 min | 0.99 GiB | 0.00542 | `57d543ed42010ca4…` |

| Epoch | Training loss | Validation loss | Seconds |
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

Error on 2018–2019 (used only to pick the best training round):

<!-- report:val_scores -->
| Forecast length | Field | Model | No change | Typical weather | Units |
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

We made a 10-day forecast from every day of 2020. Each one was made five times, starting from
slightly different versions of the weather (an *ensemble*). Each forecast is compared with two
simple guesses: **no change** ("the weather stays as it is now") and **typical weather** ("the
usual weather for this date").

![RMSE at 1, 3, 5 and 10 days](docs/figures/skill_2020.png)

*Forecast error after 1, 3, 5 and 10 days. Lower is better. The model (blue) is clearly best
up to 5 days.*

![Model vs baselines](docs/figures/improvement_2020.png)

*The same as percentages: how much smaller the model's error is than each simple guess.
Above zero = model better. After about a week, "typical weather" beats the model.*

![Useful-forecast horizon](docs/figures/horizon_2020.png)

*How many days each forecast stays useful (ACC ≥ 0.6, the usual cut-off). The model stays
useful 3 to 10 times longer than "no change".*

![Scores vs lead time](docs/figures/reference_scores_vs_lead.png)

*Every 6-hour step. Dashed yellow = how much the five copies disagree with each other. It
grows the further ahead the forecast goes, as it should.*

<details>
<summary><b>Score table and repeat-run check (click to open)</b></summary>

<!-- report:reference_scores -->
Test year 2020: 356 start days, 10 days each, 32-bit math, 5 copies per start day. Units as in the data table. Lowest error in **bold**.

| Forecast length | Field | Average of 5 copies | One forecast | No change | Typical weather | ACC (average) | Spread ÷ error |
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

We ran the whole job twice with the same settings to check that the results match exactly:

<!-- report:determinism -->
| Run | Forecasts | Model steps | Time for the whole job | Math |
|---|---|---|---|---|
| Reference, 5 copies | 1,780 | 71,200 | 137.2 s | fp32 |
| Reference, run again | 1,780 | 71,200 | 139.0 s | fp32 |
| Reference, 1 copy | 356 | 14,240 | 28.5 s | fp32 |

| Scores compared | Exactly the same | Largest error difference | Largest ACC difference |
|---|---|---|---|
| 213,600 | True | 0 | 0 |

Evidence: [log](logs/step3/2026-11-29_13-56-14_compare.log) · [manifest](results/step3/2026-11-29_13-56-14_compare/manifest.json) · [comparison.json](results/step3/2026-11-29_13-56-14_compare/comparison.json)
<!-- /report:determinism -->

</details>

---

## 7. How fast is it, before any speed-ups?

This is the starting speed. Every speed-up is compared with it, and must give the same
forecasts as the 32-bit results above.

**How we measured.** A few untimed runs first, to warm up the GPU. Then ten full 40-step
forecasts, timed on the GPU itself. We report the middle time and the fastest and slowest.
We also record GPU memory and check every 0.1 s whether the GPU is busy.

![Baseline performance](docs/figures/baseline_perf.png)

*Left to right: speed, time per forecast, how much of the time the GPU is busy, and the extra
time for checking the forecasts. With one forecast at a time the GPU sits idle almost half the
time, because Python sends it many small tasks one by one.*

<!-- report:ladder -->
| Row | Change | Model steps per second (range) | Forecasts per second | Time for 1 forecast, ms (range) | Whole job, forecasts per second | GPU memory, GiB | GPU busy % | GPU power limit, W | Accuracy | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Baseline: FP32 eager | 543.0 (538.7-548.5) | 13.574 | 215.7 (180.2-240.0) | 13.0 | 0.454 | 99.9 | >=103 (Dynamic Boost active; drew 103 W) | is the reference (Step 3) | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) |
| 1 | Baseline at 80 W: FP32 eager | 472.3 (471.0-476.4) | 11.806 | 187.2 (183.4-200.5) | 11.518 | 0.454 | 99.9 | 80.00 | is the reference (Step 3) | [log](logs/step5/2026-11-29_17-38-15_bench_baseline_fp32_eager_80w.log) |
| 2 | TF32 math | 593.0 (592.5-593.7) | 14.824 | 182.9 (175.3-210.9) | 14.373 | 0.454 | 99.9 | 80.00 | PASS | [log](logs/step5/2026-11-29_20-42-11_bench_prec_tf32.log) |
| 3 | BF16, PyTorch autocast | 1476.2 (1474.9-1478.6) | 36.905 | 366.5 (344.2-381.3) | 34.551 | 0.306 | 99.7 | 80.00 | FAIL | [log](logs/step5/2026-11-29_20-45-08_bench_prec_bf16.log) |
| 4 | FP16, PyTorch autocast | 1376.0 (1373.7-1379.6) | 34.399 | 462.9 (432.6-493.9) | 32.973 | 0.306 | 99.8 | 80.00 | PASS | [log](logs/step5/2026-11-29_20-46-29_bench_prec_fp16.log) |
| 5 | BF16 everywhere, map too | 1733.2 (1730.7-1735.5) | 43.33 | 270.1 (197.4-310.6) | 40.616 | 0.245 | 99.8 | 80.00 | FAIL | [log](logs/step5/2026-11-29_20-47-57_bench_prec_bf16_all.log) |
| 6 | FP16 everywhere, map too | 1578.9 (1575.2-1580.9) | 39.472 | 205.8 (192.1-216.7) | 37.327 | 0.245 | 99.7 | 80.00 | PASS | [log](logs/step5/2026-11-29_20-49-08_bench_prec_fp16_all.log) |
| 7 | BF16 network, 32-bit map | 1732.8 (1728.0-1734.8) | 43.32 | 199.4 (179.3-266.5) | 40.453 | 0.25 | 99.7 | 80.00 | FAIL | [log](logs/step5/2026-11-29_20-50-22_bench_prec_bf16_fp32map.log) |
| 8 | FP16 network, 32-bit map | 1563.8 (1559.5-1575.7) | 39.096 | 310.9 (274.5-329.4) | 37.337 | 0.25 | 99.7 | 80.00 | PASS | [log](logs/step5/2026-11-29_20-51-32_bench_prec_fp16_fp32map.log) |
| 9 | TensorRT FP16, 32-bit map | 2624.8 (2620.7-2628.5) | 65.621 | 56.3 (46.5-78.4) | 58.985 | 0.03 | 99.5 | 80.00 | PASS | [log](logs/step5/2026-11-29_21-08-15_bench_prec_trt_fp16.log) |
| 10 | TensorRT BF16, 32-bit map | 2354.4 (2351.3-2363.5) | 58.86 | 47.8 (39.7-63.0) | 53.976 | 0.03 | 99.6 | 80.00 | FAIL | [log](logs/step5/2026-11-29_21-09-04_bench_prec_trt_bf16.log) |
| 11 | TensorRT INT8 matmuls, 32-bit map | 2844.6 (2842.3-2848.3) | 71.114 | 72.3 (49.5-83.1) | 63.169 | 0.03 | 99.5 | 80.00 | FAIL | [log](logs/step5/2026-11-29_21-09-57_bench_prec_trt_int8.log) |
| 12 | TensorRT INT8 + SmoothQuant (alpha 0.8) | 3076.4 (3074.8-3080.1) | 76.91 | 63.4 (44.0-78.1) | 66.975 | 0.03 | 99.4 | 80.00 | FAIL | [log](logs/step5/2026-11-29_22-24-57_bench_prec_trt_int8_sq0.8.log) |
| 13 | FP16 network, 32-bit map, torch.compile | 2119.1 (2114.0-2128.4) | 52.978 | 117.0 (111.6-126.2) | 48.337 | 0.271 | 99.6 | 80.00 | PASS | [log](logs/step5/2026-11-30_21-13-47_bench_compile_fp16_fp32map_compile.log) |
| 14 | FP16 network, 32-bit map, torch.compile max-autotune | 2117.6 (42.2-2127.5) | 52.939 | 148.3 (106.9-199.0) | 48.46 | 0.271 | 97.9 | 80.00 | PASS | [log](logs/step5/2026-11-30_21-17-24_bench_compile_fp16_fp32map_compile_autotune.log) |
| 15 | FP16 network, 32-bit map, torch.compile reduce-overhead | 2106.9 (2103.4-2115.7) | 52.674 | 25.8 (24.3-32.9) | 48.563 | 0.041 | 99.6 | 80.00 | PASS | [log](logs/step5/2026-11-30_22-20-24_bench_graph_fp16_fp32map_compile_ro.log) |
| 16 | FP16 network, 32-bit map, torch.compile + one CUDA graph per step | 2106.8 (2102.2-2117.4) | 52.67 | 25.2 (24.9-29.8) | 48.749 | 0.043 | 99.7 | 80.00 | PASS | [log](logs/step5/2026-11-30_22-22-53_bench_graph_fp16_fp32map_compile_graph.log) |
| 17 | TensorRT FP16, 32-bit map, one CUDA graph per step | 2629.6 (2626.0-2635.1) | 65.741 | 26.1 (26.0-26.2) | 59.096 | 0.033 | 99.6 | 80.00 | PASS | [log](logs/step5/2026-11-30_22-24-58_bench_graph_trt_fp16_graph.log) |

Measured (RTX 3060 Laptop GPU). One forecast = 40 steps (10 days). Evidence: [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) · [manifest](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/manifest.json) · [bench.json](results/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager/bench.json) · [ladder table](results/perf/ladder.csv)
<!-- /report:ladder -->

<details>
<summary><b>Measurement detail (click to open)</b></summary>

<!-- report:perf_detail -->
| What was timed | Forecasts at once | Middle value | Fastest–slowest | GPU busy | GPU memory |
|---|---|---|---|---|---|
| 80 forecasts at once | 80 | 5.893 s per batch | 5.834–5.941 s | 99.9 % | 0.45 GiB |
| 1 forecast on its own | 1 | 215.7 ms (5.39 ms/step) | 180.2–240.0 ms | 53.0 % | 0.02 GiB |
| Whole job (copy + model + scoring) | 320 total | 13.00 forecasts/s | 24.57–24.65 s | – | – |
<!-- /report:perf_detail -->

</details>

**What this tells us.** With one forecast at a time the GPU keeps waiting for Python. With
many at a time it is always busy, and it uses only a small part of its memory.

---

## 8. Speed-up 1: how many forecasts at once

**The question.** The GPU can run many forecasts at the same time (this number is called the
*batch size*). Does running more at once make the job faster?

**How we tested it.** We doubled the number step by step (1, 2, 4, … 512) and timed it in two
ways:

```mermaid
flowchart LR
    subgraph J["Whole job (what really runs)"]
        direction LR
        A["Load start dates<br/>+ ensemble noise"] --> B["Copy to GPU"]
        B --> M["Model: 6 h step<br/>× 40"]
        M --> S["Score every step<br/>vs real weather"]
    end
    subgraph O["Model only"]
        M2["Model: 6 h step<br/>× 40"]
    end
```

- **Model only:** the starting weather is already on the GPU. We time only the model's steps.
- **Whole job:** everything the real 2020 run does, timed from start to end.

![Batch size sweep, animated](docs/figures/batch_sweep.gif)

*The number of forecasts at once grows frame by frame. Blue: model only. Orange: whole job.*

![Batch size sweep](docs/figures/batch_sweep.png)

*Left: speed for each number. Middle: all of 2020 (1,780 ten-day forecasts) with 10 and with
80 at a time. Right: GPU memory used.*

**What we found**

<!-- report:batch_findings -->
1. **80 at a time was already the fastest for the real job** (457 steps per second). More does not help: with 16 or more the GPU is already busy at least 99.6 % of the time. The limit is how fast it can do 32-bit math.
2. **Too few at a time makes the real job slower.** All of 2020 took 188 s with 10 at a time and 157 s with 80 at a time (20 % slower with 10). Copying data and scoring happen once per group, and smaller groups mean more groups. Timing the model alone does not show this.
3. **The forecasts stay the same.** Both runs pass the accuracy check below.
4. **The number is picked by a rule, not by hand:** the smallest number that reaches 95 % of the best whole-job speed. On a bigger GPU the same command will pick a bigger number. (Model alone, the best was 64 at a time, 480 steps per second.)
<!-- /report:batch_findings -->

**Accuracy check.** Every speed-up must give the same forecasts as the original 32-bit run.

<!-- report:gate_batch -->
| All of 2020 (1,780 forecasts) | Time | Exactly the same numbers | Largest change in error | Largest change in ACC | Result |
|---|---|---|---|---|---|
| 10 at a time | 188.4 s | no | 5e-06 % | 6e-08 | **PASS** |
| 80 at a time (same as reference) | 157.1 s | yes | 0 % | 0 | **PASS** |

The rule: for every field and every forecast length (6 hours to 10 days), the error may change by at most 0.5 % and ACC by at most 0.005. Evidence: [log](logs/step5/2026-11-29_17-48-06_gate.log) · [manifest](results/step5/2026-11-29_17-48-06_gate/manifest.json) · [gate.json](results/step5/2026-11-29_17-48-06_gate/gate.json) · [log](logs/step5/2026-11-29_17-51-14_gate.log) · [manifest](results/step5/2026-11-29_17-51-14_gate/manifest.json) · [gate.json](results/step5/2026-11-29_17-51-14_gate/gate.json)
<!-- /report:gate_batch -->

![Same code, two power limits](docs/figures/power_limit.png)

<!-- report:power -->
*Same code, same settings, 13 % slower. The laptop gave the GPU less power for the speed-up tests (80 W) than for the first speed test (extra boost power). So every speed-up is measured at 80 W and compared with the starting speed measured again at 80 W.* [log](logs/step5/2026-11-29_17-38-15_bench_baseline_fp32_eager_80w.log) · [manifest](results/step5/2026-11-29_17-38-15_bench_baseline_fp32_eager_80w/manifest.json) · [bench.json](results/step5/2026-11-29_17-38-15_bench_baseline_fp32_eager_80w/bench.json)
<!-- /report:power -->

<details>
<summary><b>All sweep numbers (click to open)</b></summary>

<!-- report:batch_tables -->
**Model only** (8 steps per forecast, data already on the GPU, middle of 5 timed runs):

| At once | Steps per second | Slowest–fastest | ms per step | GPU busy | GPU memory, GB |
|---|---|---|---|---|---|
| 1 | 193 | 148–199 | 5.2 | 32.0 % | 0.02 |
| 2 | 361 | 340–382 | 5.5 | 65.3 % | 0.03 |
| 4 | 430 | 397–432 | 9.3 | 96.6 % | 0.04 |
| 8 | 462 | 415–464 | 17.3 | 99.0 % | 0.06 |
| 16 | 470 | 461–478 | 34.0 | 99.6 % | 0.11 |
| 32 | 479 | 476–480 | 66.8 | 99.9 % | 0.19 |
| 64 | 480 | 480–481 | 133.3 | 100.0 % | 0.37 |
| 128 | 465 | 465–467 | 275.1 | 100.0 % | 0.72 |
| 256 | 466 | 463–466 | 549.8 | 100.0 % | 1.41 |
| 512 | 453 | 452–454 | 1129.3 | 100.0 % | 2.81 |

**Whole job** (128 start days × 5 copies; copy + model + scoring; middle of 2 timed runs):

| At once | Start days × copies | Steps per second | Seconds for the job |
|---|---|---|---|
| 5 | 1 × 5 | 340 | 15.06 |
| 10 | 2 × 5 | 397 | 12.91 |
| 20 | 4 × 5 | 427 | 12.00 |
| 40 | 8 × 5 | 450 | 11.38 |
| 80 | 16 × 5 | **457** | 11.21 |
| 160 | 32 × 5 | 446 | 11.48 |
| 320 | 64 × 5 | 452 | 11.32 |

Evidence: [log](logs/step5/2026-11-29_17-55-34_sweep_batch_fp32.log) · [manifest](results/step5/2026-11-29_17-55-34_sweep_batch_fp32/manifest.json) · [sweep.json](results/step5/2026-11-29_17-55-34_sweep_batch_fp32/sweep.json)
<!-- /report:batch_tables -->

</details>

---

## 9. Speed-up 2: fewer bits per number

**The idea.** Every number in the model is normally stored with 32 bits. With fewer bits
(16, 8 or even 4) the GPU does the math faster and moves less data, but every number gets
rounded a little.

**Why this is harder for our model.** It feeds its own forecast back in 40 times. A small
rounding error at step 1 becomes part of the input to step 2, and so on. So we did not check
one step; we measured the difference from 32-bit **at every step, out to 10 days**.

**Our extra idea: keep the map in 32-bit.** Each step is *new map = map + change*. Computing
the change is almost all the work, so it runs in 16-bit. The map itself, which is passed from
step to step, stays in 32-bit, so it is never rounded.

```mermaid
flowchart LR
    M["Map<br/>(32-bit)"] --> N["Network computes the change<br/>(16-bit, fast)"]
    N --> A["map + change<br/>(32-bit)"]
    M --> A
    A -->|"next step (× 40)"| M
```

**What we tried**

| Format | Bits | How it ran |
|---|---|---|
| TF32 | 19 (inside 32-bit) | measured |
| BF16 / FP16 | 16 | measured: everything 16-bit, or network 16-bit with the map in 32-bit, or PyTorch autocast |
| TensorRT FP16 / BF16 / INT8 | 16 / 16 / 8 | measured with NVIDIA TensorRT (map kept in 32-bit), INT8 calibrated on 2017 weather (a training year), also with SmoothQuant |
| INT8, MXFP4, NVFP4 | 8 / 4 | simulated: numbers rounded exactly like the format, math still 32-bit. Accuracy only: this GPU has no 4-bit hardware |

![Speed vs accuracy](docs/figures/precision_tradeoff.png)

*Each dot is one number format. Right = faster, down = closer to the 32-bit forecast. Green
dots pass the accuracy check.*

**What we found**

<!-- report:precision_findings -->
1. **The fastest version that passes: TensorRT FP16, 32-bit map.** 2,625 model steps per second, 5.6× the 32-bit speed (472). All of 2020 takes 31 s instead of 157 s.
2. **FP16 beats BF16 on accuracy here.** 4 of 4 FP16 versions pass the accuracy check, 0 of 4 BF16 versions. After 10 days FP16 is 27 m²/s² away from 32-bit, BF16 201 (7× more). Both have 16 bits, but FP16 uses more of them for digits and fewer for range. Our numbers are scaled to a small range, so the extra digits matter more.
3. **Keeping the map in 32-bit helps, at almost no cost.** The difference after 10 days drops by 20 % (BF16) and 26 % (FP16); the speed drops by at most 1.0 %.
4. **No single layer is the problem.** Keeping any one part in 32-bit changes little (chart below). What helps more is keeping the running totals inside the network in 32-bit, which PyTorch's autocast does: 163 vs 201 m²/s².
5. **8-bit is the fastest but not accurate enough; 4-bit is far off.** TensorRT INT8 runs at 2,845 steps per second, but changes the error by up to 1.5 % (limit 0.5 %). SmoothQuant brings this down to 1.3 % (and runs at 3,076 steps per second), still too much. The best 4-bit option (NVFP4, simulated) changes it by up to 26 %. Without retraining the model for these formats, the rounding errors pile up over the 40 steps.
6. **The best batch size did not move.** With TensorRT FP16, 80 forecasts at a time is still the fastest for the whole job.
<!-- /report:precision_findings -->

![How the difference grows](docs/figures/precision_growth.png)

*The difference from the 32-bit forecast at every step (log scale). It grows steadily over the
10 days for every format, but stays far below the forecast's own error (dashed line).*

<!-- report:precision_table -->
| Number format | Steps per second | Speed vs 32-bit | All of 2020 | GPU memory, GiB | z500 difference after 10 days | Largest change in error | Largest change in ACC | Accuracy check |
|---|---|---|---|---|---|---|---|---|
| 32-bit (reference) | 472 | 1.00× | 157 s | 0.45 | 0 | 0 % | 0 | reference |
| TF32 math | 593 | **1.26×** | 126 s | 0.45 | 19 | 0.015 % | 0.00023 | **PASS** |
| FP16, PyTorch autocast | 1376 | **2.91×** | 57 s | 0.31 | 23 | 0.018 % | 0.00018 | **PASS** |
| FP16 everywhere, map too | 1579 | **3.34×** | 50 s | 0.25 | 37 | 0.041 % | 0.00058 | **PASS** |
| FP16 network, 32-bit map | 1564 | **3.31×** | 50 s | 0.25 | 27 | 0.041 % | 0.00072 | **PASS** |
| TensorRT FP16, 32-bit map | 2625 | **5.56×** | 31 s | 0.03 | 45 | 0.051 % | 0.0003 | **PASS** |
| BF16, PyTorch autocast | 1476 | **3.13×** | 54 s | 0.31 | 163 | 0.31 % | 0.0069 | FAIL |
| BF16 everywhere, map too | 1733 | **3.67×** | 47 s | 0.25 | 251 | 0.55 % | 0.013 | FAIL |
| BF16 network, 32-bit map | 1733 | **3.67×** | 46 s | 0.25 | 201 | 0.44 % | 0.013 | FAIL |
| TensorRT BF16, 32-bit map | 2354 | **4.99×** | 36 s | 0.03 | 202 | 0.38 % | 0.011 | FAIL |
| TensorRT INT8 matmuls, 32-bit map | 2845 | **6.02×** | 29 s | 0.03 | 521 | 1.5 % | 0.013 | FAIL |
| INT8 weights + activations (sim.) | – (simulated) | – | – (simulated) | – | 406 | 1.9 % | 0.0077 | FAIL |
| NVFP4, input + output layers 32-bit (sim.) | – (simulated) | – | – (simulated) | – | 988 | 26 % | 0.13 | FAIL |
| TensorRT INT8 + SmoothQuant (alpha 0.8) | 3076 | **6.51×** | 29 s | 0.03 | 423 | 1.3 % | 0.018 | FAIL |

All measured at the 80 W power limit, 80 forecasts at a time. *Steps per second*: model only. *All of 2020*: the whole job (1,780 ten-day forecasts, with copying and checking). The accuracy check allows at most 0.5 % change in error and 0.005 in ACC, for every field and every forecast length. *z500 difference*: from the precision study (119 start days). Evidence: [tf32](results/step5/2026-11-29_20-10-18_gate/gate.json) · [fp16](results/step5/2026-11-29_20-12-45_gate/gate.json) · [fp16_all](results/step5/2026-11-29_20-15-14_gate/gate.json) · [fp16_fp32map](results/step5/2026-11-29_20-17-23_gate/gate.json) · [trt_fp16](results/step5/2026-11-29_21-04-28_gate/gate.json) · [bf16](results/step5/2026-11-29_20-11-30_gate/gate.json) · [bf16_all](results/step5/2026-11-29_20-14-06_gate/gate.json) · [bf16_fp32map](results/step5/2026-11-29_20-16-16_gate/gate.json) · [trt_bf16](results/step5/2026-11-29_21-07-19_gate/gate.json) · [trt_int8](results/step5/2026-11-29_21-08-06_gate/gate.json) · [int8_sim](results/step5/2026-11-29_20-21-15_gate/gate.json) · [nvfp4_sim_keep_ends](results/step5/2026-11-29_20-28-38_gate/gate.json) · [trt_int8_sq0.8](results/step5/2026-11-29_22-24-35_gate/gate.json)
<!-- /report:precision_table -->

![Which part needs 32-bit](docs/figures/precision_parts.png)

*Starting from a BF16 network with a 32-bit map, we kept one part at a time in 32-bit. No
single part makes much difference.*

![8-bit and 4-bit](docs/figures/precision_lowbit.png)

*8-bit and 4-bit formats (TensorRT INT8 measured, the rest simulated). Red bars go past the
accuracy limit.*

### Can SmoothQuant rescue 8-bit?

8-bit numbers share one scale per layer input. If a few input values are much bigger than
the rest, the scale has to be large, and the small values lose most of their detail.
SmoothQuant moves part of that size from the inputs into the weights, which round more
easily. In exact math the result is the same; only what gets rounded changes. Its one
setting (alpha) was chosen on 2018-2019, then checked once on 2020.

<!-- report:smoothquant -->
| Validation years 2018-2019 | z500 difference after 10 days | Largest increase in error |
|---|---|---|
| TensorRT FP16, 32-bit map | 43 | 0.09 % |
| TensorRT INT8 matmuls, 32-bit map | 506 | 2.46 % |
| TensorRT INT8 + SmoothQuant (alpha 0.5) | 445 | 1.52 % |
| TensorRT INT8 + SmoothQuant (alpha 0.65) | 442 | 1.40 % |
| **TensorRT INT8 + SmoothQuant (alpha 0.8)** | 422 | 1.44 % |

The SmoothQuant setting (alpha) with the smallest difference on the validation years was chosen (**bold**) before looking at 2020. Evidence: [log](logs/step5/2026-11-29_22-16-15_smoothquant_alpha_val.log) · [manifest](results/step5/2026-11-29_22-16-15_smoothquant_alpha_val/manifest.json) · [summary.csv](results/step5/2026-11-29_22-16-15_smoothquant_alpha_val/summary.csv)

**On 2020:** the largest change in error drops from 1.47 % (plain INT8) to 1.26 % with SmoothQuant; the limit is 0.5 %: **FAIL**. Evidence: [log](logs/step5/2026-11-29_22-24-35_gate.log) · [manifest](results/step5/2026-11-29_22-24-35_gate/manifest.json) · [gate.json](results/step5/2026-11-29_22-24-35_gate/gate.json)
<!-- /report:smoothquant -->

### Why 5.6× faster, and not more?

We recorded every GPU task during one model step and sorted the time by kind of work.

![Where the GPU time goes](docs/figures/precision_profile.png)

*GPU time of one step (80 forecasts at once), split by kind of work. TensorRT runs far fewer,
bigger tasks.*

<!-- report:profile_findings -->
1. **16-bit matrix math is about as much faster as the GPU's top speeds say.** Matrix math takes 65 ms per step in 32-bit and 22 ms in FP16 (3.0× faster; the measured top speeds differ by 3.1×).
2. **Attention gains much more: 76 ms → 8 ms (10×).** In 32-bit, attention was 45 % of the step: PyTorch's fastest attention method only works in 16-bit.
3. **TensorRT combines small steps.** 164 GPU tasks per step become 71. Layer norms, copies and other small steps drop from 20 ms to 10 ms, and matrix math from 22 to 15 ms.
4. **What is left.** TensorRT FP16 reaches 17 TFLOPS, 64 % of the FP16 top speed measured in Step 0. The rest of the time goes to attention and the combined small steps (Step 6 measures why).
5. **Why INT8 helps so little:** its matrix math is faster (15 → 10 ms), but matrix math is only part of the step; attention and the other steps do not get faster. So the whole step only goes from 30.5 to 28.0 ms.
<!-- /report:profile_findings -->

<details>
<summary><b>Profile numbers (click to open)</b></summary>

<!-- report:profile_table -->
| Number format | ms per step | GPU tasks per step | Matrix math, ms | Attention, ms | Everything else, ms | TFLOPS reached | Share of the top speed |
|---|---|---|---|---|---|---|---|
| 32-bit (reference) | 168.7 | 173 | 65.3 | 75.7 | 27.3 | 3.1 | 36 % |
| FP16, PyTorch autocast | 57.7 | 294 | 24.9 | 7.9 | 24.6 | 9.0 | 34 % |
| FP16 network, 32-bit map | 50.3 | 164 | 21.9 | 7.9 | 19.9 | 10.3 | 39 % |
| FP16 network, 32-bit map, torch.compile | 38.1 | 83 | 22.6 | 7.8 | 6.9 | 13.6 | 52 % |
| FP16 network, 32-bit map, torch.compile max-autotune | 38.3 | 83 | 22.6 | 7.8 | 6.9 | 13.5 | 51 % |
| TensorRT FP16, 32-bit map | 30.5 | 71 | 15.2 | 5.3 | 10.2 | 16.9 | 64 % |
| TensorRT INT8 matmuls, 32-bit map | 28.0 | 78 | 9.6 | 8.3 | 10.8 | 18.4 | – (no INT8 top speed) |
| TensorRT INT8 + SmoothQuant (alpha 0.8) | 26.1 | 79 | 9.7 | 8.0 | 8.6 | 19.8 | – (no INT8 top speed) |

One step, 80 forecasts at once, 80 W. *ms per step*: middle value of timed steps without the profiler. *Matrix math / attention / everything else*: GPU time from the profiler. *TFLOPS*: matrix and attention math, counted from the model's size, divided by the time per step. Evidence: [log](logs/step5/2026-11-30_21-20-20_profile_step.log) · [manifest](results/step5/2026-11-30_21-20-20_profile_step/manifest.json) · [profile.json](results/step5/2026-11-30_21-20-20_profile_step/profile.json)
<!-- /report:profile_table -->

</details>

---

## 10. Speed-up 3: torch.compile

**The question.** TensorRT got its speed partly by combining many small GPU tasks into fewer,
bigger ones. `torch.compile` does the same kind of combining, but inside PyTorch, with no
separate tool. How close does it get?

**What changed.** Only one thing: the FP16 network (with the map in 32-bit) from speed-up 2
is now compiled. Two settings were tried: the default, and *max-autotune*, which also tries
many ways of doing each matrix multiply and keeps the fastest. Settings that add CUDA graphs
were left out on purpose: that is the next speed-up.

![torch.compile vs TensorRT](docs/figures/compile_speed.png)

*Left: speed with 80 forecasts at a time. Right: time for one 10-day forecast on its own.*

**What we found**

<!-- report:compile_findings -->
1. **`torch.compile` makes the same FP16 network 1.36× faster** (1,564 → 2,119 steps per second, 4.5× the 32-bit speed), and it still passes the accuracy check.
2. **One forecast on its own gets much faster:** 311 ms → 117 ms. With a single forecast the GPU is busy only 22 % of the time without compiling (it waits for Python to send each small task) and 31 % with it: still mostly waiting.
3. **Where the gain comes from:** 164 GPU tasks per step become 83, and the small steps (layer norms, copies, element-wise work) drop from 20 ms to 7 ms per step. The matrix math does not change (22 vs 23 ms).
4. **TensorRT is still faster** (2,625 steps per second, 1.24× the compiled version), mainly because its matrix math is faster: 15 ms per step vs 23 ms. `torch.compile` stays inside PyTorch: no export and no separate engine file.
5. **Preparing costs time once:** the first 2020 run took 57 s, the second 43 s, because the compiled code is saved and reused.
6. **max-autotune made no difference** (2,118 vs 2,119 steps per second).
7. **Repeatable:** running the 2020 job twice gives exactly the same numbers, for every compiled version.
<!-- /report:compile_findings -->

<!-- report:compile_table -->
| Version | Steps per second | Speed vs 32-bit | One forecast alone | All of 2020, first run | All of 2020, again | Same numbers both runs | Largest change in error | Accuracy check |
|---|---|---|---|---|---|---|---|---|
| FP16 network, 32-bit map, torch.compile | 2,119 | **4.49×** | 117 ms | 57 s | 43 s | yes | 0.041 % | **PASS** |
| FP16 network, 32-bit map, torch.compile max-autotune | 2,118 | **4.48×** | 148 ms | 64 s | 43 s | yes | 0.039 % | **PASS** |

All at 80 W, 80 forecasts at a time, FP16 network with the map in 32-bit. *One forecast alone*: one 10-day forecast (40 steps) with nothing else running. Evidence: [fp16_fp32map_compile](results/step5/2026-11-30_21-13-35_gate/gate.json) · [fp16_fp32map_compile_autotune](results/step5/2026-11-30_21-17-15_gate/gate.json)
<!-- /report:compile_table -->

---

## 11. Speed-up 4: CUDA graphs

**The question.** With one forecast at a time, each GPU task is tiny. The GPU finishes it
before Python has sent the next one, so it spends most of its time waiting. Can we remove
that waiting?

**What changed.** Only how the work is sent to the GPU. Normally Python sends the tasks of
a step (about 80 of them) one at a time. With a **CUDA graph**, we run one step once while
the GPU records the full list of tasks. After that, each step is a single instruction:
"run the recorded list". The GPU then goes from one task to the next without waiting for
Python. The tasks and their order do not change, so the numbers should not change either.

Three versions, each compared with the same version without the graph:
- `torch.compile` with PyTorch's own CUDA-graph mode (`reduce-overhead`),
- `torch.compile` with the whole step recorded as one graph by our code,
- TensorRT with the whole step recorded as one graph by our code.

![CUDA graphs: one forecast and 80 at once](docs/figures/graph_speed.png)

*Left: speed with 80 forecasts at a time. Right: time for one 10-day forecast on its own.*

![GPU timeline with one forecast](docs/figures/graph_timeline.png)

![CUDA graphs at every batch size](docs/figures/graph_sweep.png)

**What we found**

<!-- report:graph_findings -->
1. **torch.compile: one forecast on its own takes 117 ms → 25 ms (4.6× faster).** The GPU is busy 20 % → 90 % of the time.
2. **TensorRT: one forecast on its own takes 56 ms → 26 ms (2.2× faster).** The GPU is busy 54 % → 96 % of the time.
3. **PyTorch's own CUDA-graph mode** (`reduce-overhead`, one setting) does almost as well: 26 ms for one forecast, vs 25 ms when our code records the whole step. PyTorch's mode records only the network; ours also records the change to 16-bit before it and the 32-bit add after it.
4. **With 80 forecasts at once, nothing changes** (speed ratio 0.99–1.00): the GPU was already busy almost all the time, so there was no waiting to remove.
5. **The forecasts are exactly the same, bit for bit,** as without the graph, for the whole of 2020: the GPU does the same tasks in the same order.
6. **The gain shrinks as the batch grows.** With `torch.compile`, the graph is 4.9× faster at batch 1 but no faster at batch 128 (0.99×); from batch 16 on, the gain is under 5 %. Bigger batches make each task long enough to hide the sending.
7. **Per step with one forecast:** 3.84 ms → 0.81 ms. The GPU's own work is about the same (0.75 vs 0.73 ms); what disappears is the waiting between tasks.
<!-- /report:graph_findings -->

<!-- report:graph_table -->
| Version | One forecast alone | GPU busy, one forecast (profiler) | Steps per second, 80 at once | Speed vs 32-bit | All of 2020 | Same numbers as without the graph | Accuracy check |
|---|---|---|---|---|---|---|---|
| torch.compile, PyTorch's CUDA-graph mode | 117 ms → **26 ms** | 20 % → 59 % | 2,119 → 2,107 | 4.46× | 58 s | yes | **PASS** |
| torch.compile + whole step as one CUDA graph | 117 ms → **25 ms** | 20 % → 90 % | 2,119 → 2,107 | 4.46× | 53 s | yes | **PASS** |
| TensorRT + whole step as one CUDA graph | 56 ms → **26 ms** | 54 % → 96 % | 2,625 → 2,630 | 5.57× | 32 s | yes | **PASS** |

All at 80 W, FP16 network with the map in 32-bit. *One forecast alone*: one 10-day forecast (40 steps) with nothing else running. *GPU busy*: share of each step the GPU spent working, from the profiler (one forecast, one step at a time). Evidence: [fp16_fp32map_compile_ro](results/step5/2026-11-30_22-20-15_gate/gate.json) · [fp16_fp32map_compile_graph](results/step5/2026-11-30_22-22-44_gate/gate.json) · [trt_fp16_graph](results/step5/2026-11-30_22-24-49_gate/gate.json)
<!-- /report:graph_table -->

---

## 12. How to reproduce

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
rollout-engine bench --config configs/bench/step5_00_baseline_80w.yaml --ladder
rollout-engine sweep --config configs/sweep/batch_fp32.yaml                # speed-up 1
rollout-engine rollout --config configs/rollout/step5_01_batch10_fp32_ens5.yaml
rollout-engine rollout --config configs/rollout/step5_00_batch80_fp32_ens5.yaml
rollout-engine gate <results/step5/run>                                    # accuracy check
rollout-engine precision                                                   # speed-up 2: drift study
pip install -e ".[tensorrt]" && rollout-engine trt-build                    # TensorRT engines
bash scripts/step5_precision_gates.sh                                      # full 2020 job + check, per format
rollout-engine bench --config configs/bench/step5_02_prec_<format>.yaml --ladder
rollout-engine trt-build --config configs/tensorrt/build_smoothquant.yaml        # SmoothQuant INT8
rollout-engine precision --config configs/precision/smoothquant_val.yaml    # pick alpha on 2018-2019
rollout-engine profile                                                     # where the GPU time goes
bash scripts/step5_compile.sh                                              # speed-up 3: torch.compile
bash scripts/step5_cuda_graphs.sh                                          # speed-up 4: CUDA graphs
rollout-engine report                                                      # rebuild this page
```

Training again gives a new model file. To use it, update `checkpoint` and
`checkpoint_sha256` in the rollout and bench settings files.

**Everything is logged.** Each command saves:
- its full screen output in `logs/stepN/`,
- its results and a record of how it ran (code version, settings, random seeds, package
  versions, GPU, time taken) in `results/stepN/`,
- one line in [RUN_LOG.md](RUN_LOG.md). That file also lists the mistakes we found and fixed,
  and the large files kept out of git.

Model files are checked by their SHA-256 fingerprint. Exact package versions are in
[`requirements-lock.txt`](requirements-lock.txt).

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
| step5 | `2026-11-29_17-38-15_bench_baseline_fp32_eager_80w` | ok | [log](logs/step5/2026-11-29_17-38-15_bench_baseline_fp32_eager_80w.log) |
| step5 | `2026-11-29_17-55-34_sweep_batch_fp32` | ok | [log](logs/step5/2026-11-29_17-55-34_sweep_batch_fp32.log) |
| step5 | `2026-11-29_17-44-40_rollout_batch10_fp32_ens5` | ok | [log](logs/step5/2026-11-29_17-44-40_rollout_batch10_fp32_ens5.log) |
| step5 | `2026-11-29_17-48-27_rollout_batch80_fp32_ens5_80w` | ok | [log](logs/step5/2026-11-29_17-48-27_rollout_batch80_fp32_ens5_80w.log) |
| step5 | `2026-11-29_17-48-06_gate` | ok | [log](logs/step5/2026-11-29_17-48-06_gate.log) |
| step5 | `2026-11-29_17-51-14_gate` | ok | [log](logs/step5/2026-11-29_17-51-14_gate.log) |
| step5 | `2026-11-30_21-21-34_precision_study` | ok | [log](logs/step5/2026-11-30_21-21-34_precision_study.log) |
| step5 | `2026-11-29_20-31-53_trt_build` | ok | [log](logs/step5/2026-11-29_20-31-53_trt_build.log) |
| step5 | `2026-11-29_20-08-02_rollout_prec_tf32_ens5` | ok | [log](logs/step5/2026-11-29_20-08-02_rollout_prec_tf32_ens5.log) |
| step5 | `2026-11-29_20-10-18_gate` | ok | [log](logs/step5/2026-11-29_20-10-18_gate.log) |
| step5 | `2026-11-29_20-11-39_rollout_prec_fp16_ens5` | ok | [log](logs/step5/2026-11-29_20-11-39_rollout_prec_fp16_ens5.log) |
| step5 | `2026-11-29_20-12-45_gate` | ok | [log](logs/step5/2026-11-29_20-12-45_gate.log) |
| step5 | `2026-11-29_20-14-16_rollout_prec_fp16_all_ens5` | ok | [log](logs/step5/2026-11-29_20-14-16_rollout_prec_fp16_all_ens5.log) |
| step5 | `2026-11-29_20-15-14_gate` | ok | [log](logs/step5/2026-11-29_20-15-14_gate.log) |
| step5 | `2026-11-29_20-16-25_rollout_prec_fp16_fp32map_ens5` | ok | [log](logs/step5/2026-11-29_20-16-25_rollout_prec_fp16_fp32map_ens5.log) |
| step5 | `2026-11-29_20-17-23_gate` | ok | [log](logs/step5/2026-11-29_20-17-23_gate.log) |
| step5 | `2026-11-29_21-03-47_rollout_prec_trt_fp16_ens5` | ok | [log](logs/step5/2026-11-29_21-03-47_rollout_prec_trt_fp16_ens5.log) |
| step5 | `2026-11-29_21-04-28_gate` | ok | [log](logs/step5/2026-11-29_21-04-28_gate.log) |
| step5 | `2026-11-29_20-10-28_rollout_prec_bf16_ens5` | ok | [log](logs/step5/2026-11-29_20-10-28_rollout_prec_bf16_ens5.log) |
| step5 | `2026-11-29_20-11-30_gate` | ok | [log](logs/step5/2026-11-29_20-11-30_gate.log) |
| step5 | `2026-11-29_20-12-54_rollout_prec_bf16_all_ens5` | ok | [log](logs/step5/2026-11-29_20-12-54_rollout_prec_bf16_all_ens5.log) |
| step5 | `2026-11-29_20-14-06_gate` | ok | [log](logs/step5/2026-11-29_20-14-06_gate.log) |
| step5 | `2026-11-29_20-15-23_rollout_prec_bf16_fp32map_ens5` | ok | [log](logs/step5/2026-11-29_20-15-23_rollout_prec_bf16_fp32map_ens5.log) |
| step5 | `2026-11-29_20-16-16_gate` | ok | [log](logs/step5/2026-11-29_20-16-16_gate.log) |
| step5 | `2026-11-29_21-04-36_rollout_prec_trt_bf16_ens5` | ok | [log](logs/step5/2026-11-29_21-04-36_rollout_prec_trt_bf16_ens5.log) |
| step5 | `2026-11-29_21-07-19_gate` | ok | [log](logs/step5/2026-11-29_21-07-19_gate.log) |
| step5 | `2026-11-29_21-07-28_rollout_prec_trt_int8_ens5` | ok | [log](logs/step5/2026-11-29_21-07-28_rollout_prec_trt_int8_ens5.log) |
| step5 | `2026-11-29_21-08-06_gate` | ok | [log](logs/step5/2026-11-29_21-08-06_gate.log) |
| step5 | `2026-11-29_20-17-31_rollout_prec_int8_sim_ens5` | ok | [log](logs/step5/2026-11-29_20-17-31_rollout_prec_int8_sim_ens5.log) |
| step5 | `2026-11-29_20-21-15_gate` | ok | [log](logs/step5/2026-11-29_20-21-15_gate.log) |
| step5 | `2026-11-29_20-21-23_rollout_prec_nvfp4_sim_keep_ends_ens5` | ok | [log](logs/step5/2026-11-29_20-21-23_rollout_prec_nvfp4_sim_keep_ends_ens5.log) |
| step5 | `2026-11-29_20-28-38_gate` | ok | [log](logs/step5/2026-11-29_20-28-38_gate.log) |
| step5 | `2026-11-29_20-42-11_bench_prec_tf32` | ok | [log](logs/step5/2026-11-29_20-42-11_bench_prec_tf32.log) |
| step5 | `2026-11-29_20-46-29_bench_prec_fp16` | ok | [log](logs/step5/2026-11-29_20-46-29_bench_prec_fp16.log) |
| step5 | `2026-11-29_20-49-08_bench_prec_fp16_all` | ok | [log](logs/step5/2026-11-29_20-49-08_bench_prec_fp16_all.log) |
| step5 | `2026-11-29_20-51-32_bench_prec_fp16_fp32map` | ok | [log](logs/step5/2026-11-29_20-51-32_bench_prec_fp16_fp32map.log) |
| step5 | `2026-11-29_21-08-15_bench_prec_trt_fp16` | ok | [log](logs/step5/2026-11-29_21-08-15_bench_prec_trt_fp16.log) |
| step5 | `2026-11-29_20-45-08_bench_prec_bf16` | ok | [log](logs/step5/2026-11-29_20-45-08_bench_prec_bf16.log) |
| step5 | `2026-11-29_20-47-57_bench_prec_bf16_all` | ok | [log](logs/step5/2026-11-29_20-47-57_bench_prec_bf16_all.log) |
| step5 | `2026-11-29_20-50-22_bench_prec_bf16_fp32map` | ok | [log](logs/step5/2026-11-29_20-50-22_bench_prec_bf16_fp32map.log) |
| step5 | `2026-11-29_21-09-04_bench_prec_trt_bf16` | ok | [log](logs/step5/2026-11-29_21-09-04_bench_prec_trt_bf16.log) |
| step5 | `2026-11-29_21-09-57_bench_prec_trt_int8` | ok | [log](logs/step5/2026-11-29_21-09-57_bench_prec_trt_int8.log) |
| step5 | `2026-11-29_21-12-34_sweep_batch_trt_fp16` | ok | [log](logs/step5/2026-11-29_21-12-34_sweep_batch_trt_fp16.log) |
| step5 | `2026-11-29_22-23-55_rollout_prec_trt_int8_sq0.8_ens5` | ok | [log](logs/step5/2026-11-29_22-23-55_rollout_prec_trt_int8_sq0.8_ens5.log) |
| step5 | `2026-11-29_22-24-35_gate` | ok | [log](logs/step5/2026-11-29_22-24-35_gate.log) |
| step5 | `2026-11-29_22-24-57_bench_prec_trt_int8_sq0.8` | ok | [log](logs/step5/2026-11-29_22-24-57_bench_prec_trt_int8_sq0.8.log) |
| step5 | `2026-11-29_22-11-59_trt_build` | ok | [log](logs/step5/2026-11-29_22-11-59_trt_build.log) |
| step5 | `2026-11-29_22-16-15_smoothquant_alpha_val` | ok | [log](logs/step5/2026-11-29_22-16-15_smoothquant_alpha_val.log) |
| step5 | `2026-11-30_21-20-20_profile_step` | ok | [log](logs/step5/2026-11-30_21-20-20_profile_step.log) |
| step5 | `2026-11-30_21-11-21_rollout_compile_fp16_fp32map_compile_ens5` | ok | [log](logs/step5/2026-11-30_21-11-21_rollout_compile_fp16_fp32map_compile_ens5.log) |
| step5 | `2026-11-30_21-12-35_rollout_compile_fp16_fp32map_compile_ens5` | ok | [log](logs/step5/2026-11-30_21-12-35_rollout_compile_fp16_fp32map_compile_ens5.log) |
| step3 | `2026-11-30_21-13-28_compare` | ok | [log](logs/step3/2026-11-30_21-13-28_compare.log) |
| step5 | `2026-11-30_21-13-35_gate` | ok | [log](logs/step5/2026-11-30_21-13-35_gate.log) |
| step5 | `2026-11-30_21-13-47_bench_compile_fp16_fp32map_compile` | ok | [log](logs/step5/2026-11-30_21-13-47_bench_compile_fp16_fp32map_compile.log) |
| step5 | `2026-11-30_21-14-58_rollout_compile_fp16_fp32map_compile_autotune_ens5` | ok | [log](logs/step5/2026-11-30_21-14-58_rollout_compile_fp16_fp32map_compile_autotune_ens5.log) |
| step5 | `2026-11-30_21-16-14_rollout_compile_fp16_fp32map_compile_autotune_ens5` | ok | [log](logs/step5/2026-11-30_21-16-14_rollout_compile_fp16_fp32map_compile_autotune_ens5.log) |
| step3 | `2026-11-30_21-17-08_compare` | ok | [log](logs/step3/2026-11-30_21-17-08_compare.log) |
| step5 | `2026-11-30_21-17-15_gate` | ok | [log](logs/step5/2026-11-30_21-17-15_gate.log) |
| step5 | `2026-11-30_21-17-24_bench_compile_fp16_fp32map_compile_autotune` | ok | [log](logs/step5/2026-11-30_21-17-24_bench_compile_fp16_fp32map_compile_autotune.log) |
| step5 | `2026-11-30_22-18-56_rollout_graph_fp16_fp32map_compile_ro_ens5` | ok | [log](logs/step5/2026-11-30_22-18-56_rollout_graph_fp16_fp32map_compile_ro_ens5.log) |
| step3 | `2026-11-30_22-20-09_compare` | ok | [log](logs/step3/2026-11-30_22-20-09_compare.log) |
| step5 | `2026-11-30_22-20-15_gate` | ok | [log](logs/step5/2026-11-30_22-20-15_gate.log) |
| step5 | `2026-11-30_22-20-24_bench_graph_fp16_fp32map_compile_ro` | ok | [log](logs/step5/2026-11-30_22-20-24_bench_graph_fp16_fp32map_compile_ro.log) |
| step5 | `2026-11-30_22-21-34_rollout_graph_fp16_fp32map_compile_graph_ens5` | ok | [log](logs/step5/2026-11-30_22-21-34_rollout_graph_fp16_fp32map_compile_graph_ens5.log) |
| step3 | `2026-11-30_22-22-37_compare` | ok | [log](logs/step3/2026-11-30_22-22-37_compare.log) |
| step5 | `2026-11-30_22-22-44_gate` | ok | [log](logs/step5/2026-11-30_22-22-44_gate.log) |
| step5 | `2026-11-30_22-22-53_bench_graph_fp16_fp32map_compile_graph` | ok | [log](logs/step5/2026-11-30_22-22-53_bench_graph_fp16_fp32map_compile_graph.log) |
| step5 | `2026-11-30_22-24-01_rollout_graph_trt_fp16_graph_ens5` | ok | [log](logs/step5/2026-11-30_22-24-01_rollout_graph_trt_fp16_graph_ens5.log) |
| step3 | `2026-11-30_22-24-42_compare` | ok | [log](logs/step3/2026-11-30_22-24-42_compare.log) |
| step5 | `2026-11-30_22-24-49_gate` | ok | [log](logs/step5/2026-11-30_22-24-49_gate.log) |
| step5 | `2026-11-30_22-24-58_bench_graph_trt_fp16_graph` | ok | [log](logs/step5/2026-11-30_22-24-58_bench_graph_trt_fp16_graph.log) |
| step5 | `2026-11-30_22-25-47_sweep_graph_batch_fp16_fp32map_compile` | ok | [log](logs/step5/2026-11-30_22-25-47_sweep_graph_batch_fp16_fp32map_compile.log) |
| step5 | `2026-11-30_22-26-59_sweep_graph_batch_fp16_fp32map_compile_graph` | ok | [log](logs/step5/2026-11-30_22-26-59_sweep_graph_batch_fp16_fp32map_compile_graph.log) |
| step5 | `2026-11-30_22-27-28_sweep_graph_batch_trt_fp16` | ok | [log](logs/step5/2026-11-30_22-27-28_sweep_graph_batch_trt_fp16.log) |
| step5 | `2026-11-30_22-27-46_sweep_graph_batch_trt_fp16_graph` | ok | [log](logs/step5/2026-11-30_22-27-46_sweep_graph_batch_trt_fp16_graph.log) |
| step5 | `2026-11-30_22-28-04_profile_step_batch1` | ok | [log](logs/step5/2026-11-30_22-28-04_profile_step_batch1.log) |
<!-- /report:runs -->

</details>

### Repository map

```
configs/            data, training, rollout, benchmark and report settings (YAML)
src/rollout_engine/
  runlog.py         run logger: log capture, manifests, RUN_LOG.md
  bench/            GPU calibration, rollout benchmarks, batch sweep, GPU monitor
  data/             ERA5 download, cache, normalization, climatology, loader
  models/           model interface, registry, checkpoints, ViT, persistence
  engine/           rollout engine, number formats (16/8/4-bit, TensorRT), score files,
                    accuracy check
  scoring.py        WeatherBench 2 RMSE / ACC
  training.py       training loop and validation against baselines
  report*.py        this page's tables, figures and animations, from saved results
tests/              unit and integration tests (fake data, no network)
logs/ results/      every run's log, results and manifest
docs/figures/       the figures on this page
RUN_LOG.md          one row per run, mistakes found and fixed, large files
```

## License

[MIT](LICENSE)
