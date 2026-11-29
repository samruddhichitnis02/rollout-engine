# Run log

Every script run adds one row to the **Runs** table at the bottom of this file
(automatically, via `rollout_engine.runlog.start_run`). Never delete a row or a
log file, even from a failed or wrong run.

## Mistakes found and fixed

| Date | Step | What was wrong | How it was found | Fix |
|---|---|---|---|---|
| 2026-11-29 | step0 | `calibrate --device cpu` would have labeled CPU numbers with the GPU's name, because the name came from "any GPU in the machine", not "the device that ran the benchmark". | Code review before the first run; no wrong results were ever written. | `cli.py` now names the device that actually ran the benchmark (CPU model for CPU runs). |
| 2026-11-29 | step0 | Chart end-labels overlapped when two precisions had similar TFLOPS (FP16 vs BF16), and the legend covered the lines. | Looked at the first chart (`results/step0/2026-11-29_10-44-50_calibrate_quick/calibration.png`). | Labels are now pushed apart (`spread_out`, unit-tested); legend moved below the plot. That first chart is kept as-is. |
| 2026-11-29 | step0 | CSV results were written with Windows line endings (CRLF); Git warned during the Step 0 commit. Contents were correct. | Git warning in the user's terminal. | `save_csv` now writes `\n` line endings. |
| 2026-11-29 | step1 | Normalization std used the shortcut E[x²] − E[x]², which loses precision when values are large compared to their spread (e.g. geopotential). | Unit test against NumPy failed (relative error 1.6e-6 on a field with mean 5e4, spread 1), before any real data was processed. | Exact per-year moments merged with Chan's formula (`RunningMoments`); regression test with mean 1e8 passes at rtol 1e-9. |
| 2026-11-29 | step1 | `.gitignore` rule `data/` matched every folder named `data`, so the new code in `src/rollout_engine/data/` and `configs/data/` would never have been committed. | Checked `git status` before handing over Step 1; `git check-ignore -v` confirmed the rule. | Changed to `/data/` (top-level folder only). |

## Large files kept out of git

| Date | Local path | Size | What it is |
|---|---|---|---|
| 2026-11-29 | `~/data/rollout-engine/era5_64x32` | 2.40 GiB | ERA5 era5_64x32 cache: 1979-2020 6-hourly, 5 channels, static fields, climatology, stats (rebuild: rollout-engine data prepare) |

## Runs

<!-- New rows are appended below this line by the run helper. Keep this table last. -->

| Date | Step | What ran | Log | Result |
|---|---|---|---|---|
| 2026-11-29 10:44:50 | step0 | calibrate_quick (`rollout-engine calibrate --quick --device cpu`) | [log](logs/step0/2026-11-29_10-44-50_calibrate_quick.log) | Measured (quick smoke test, not a valid peak) on CPU (12th Gen Intel(R) Core(TM) i7-12700H): matmul TFLOPS FP32 0.1, TF32 0.1, FP16 0.0, BF16 0.0; device copy 27 GB/s |
| 2026-11-29 10:59:26 | step0 | hardware (`rollout-engine hardware`) | [log](logs/step0/2026-11-29_10-59-26_hardware.log) | NVIDIA GeForce RTX 3060 Laptop GPU, 6.00 GiB, driver 610.91, CUDA 13.2, torch 2.15.0+cu132 |
| 2026-11-29 11:01:51 | step0 | calibrate (`rollout-engine calibrate`) | [log](logs/step0/2026-11-29_11-01-51_calibrate.log) | Measured on NVIDIA GeForce RTX 3060 Laptop GPU: matmul TFLOPS FP32 8.6, TF32 13.3, FP16 26.3, BF16 26.6; device copy 314 GB/s |
| 2026-11-29 11:57:07 | step1 | data_prepare (`rollout-engine data prepare`) | [log](logs/step1/2026-11-29_11-57-07_data_prepare.log) | Cached ERA5 era5_64x32 1979-2020 (42 years; 42 downloaded, 0 already cached) at ~/data/rollout-engine/era5_64x32: 2.40 GiB; steps train 56980, val 2920, test 1464 |
| 2026-11-29 12:03:15 | step1 | data_check (`rollout-engine data check`) | [log](logs/step1/2026-11-29_12-03-15_data_check.log) | Loader OK: train [56980, 5, 32, 64], val [2920, 5, 32, 64], test [1464, 5, 32, 64] float32; normalized train mean within 0.0000 of 0 and std within 0.0000 of 1; cache 2.40 GiB |
| 2026-11-29 12:05:01 | step1 | data_check (`rollout-engine data check`) | [log](logs/step1/2026-11-29_12-05-01_data_check.log) | Loader OK: train [56980, 5, 32, 64], val [2920, 5, 32, 64], test [1464, 5, 32, 64] float32; normalized train mean within 0.0000 of 0 and std within 0.0000 of 1; cache 2.40 GiB |
