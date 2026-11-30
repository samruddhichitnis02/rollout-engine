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
> [Reproduce](#9-how-to-reproduce)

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
| 5 | Made it faster, one change at a time, checking every time that the forecasts stay the same. Speed-up 1: how many forecasts run at once | [`bench/sweep.py`](src/rollout_engine/bench/sweep.py), [`engine/gate.py`](src/rollout_engine/engine/gate.py) |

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

## 9. How to reproduce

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
  engine/           rollout engine, precision modes, score files, accuracy check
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
