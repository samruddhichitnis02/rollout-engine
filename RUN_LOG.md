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
| 2026-11-29 | step2 | The train line in the training chart was a running mean since the start of each epoch, so it reset every epoch and showed fake drops at epoch boundaries. Validation line and all scores were correct. | Looked at `results/step2/2026-11-29_12-20-47_train_vit_small/training_curve.png`. | Train loss is now the mean over the last `log_every` steps only. That run's chart and `step_log.csv` are kept as-is. |

## Large files kept out of git

| Date | Local path | Size | What it is |
|---|---|---|---|
| 2026-11-29 | `~/data/rollout-engine/era5_64x32` | 2.40 GiB | ERA5 era5_64x32 cache: 1979-2020 6-hourly, 5 channels, static fields, climatology, stats (rebuild: rollout-engine data prepare) |
| 2026-11-29 | `checkpoints/vit_small/2026-11-29_12-19-22_train_vit_small_probe` | 37.3 MiB | Step 2 checkpoints (best.pt, last.pt) of vit_small; best sha256 18f4fac45a703dcf... |
| 2026-11-29 | `checkpoints/vit_small/2026-11-29_12-20-47_train_vit_small` | 37.3 MiB | Step 2 checkpoints (best.pt, last.pt) of vit_small; best sha256 57d543ed42010ca4... |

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
| 2026-11-29 12:19:22 | step2 | train_vit_small_probe (`rollout-engine train --max-steps 300`) | [log](logs/step2/2026-11-29_12-19-22_train_vit_small_probe.log) | probe, vit_small: 4,882,708 params, 300 steps in 0.4 min, best val loss 0.03033; z500 RMSE at 120 h (val 2018-19): model 1117, persistence 1001, climatology 784 m2/s2; checkpoint 18.7 MiB |
| 2026-11-29 12:20:47 | step2 | train_vit_small (`rollout-engine train`) | [log](logs/step2/2026-11-29_12-20-47_train_vit_small.log) | vit_small: 4,882,708 params, 17800 steps in 19.6 min, best val loss 0.00542; z500 RMSE at 120 h (val 2018-19): model 716, persistence 1001, climatology 784 m2/s2; checkpoint 18.7 MiB |
| 2026-11-29 13:49:03 | step3 | rollout_reference_fp32_ens5 (`rollout-engine rollout --config configs/rollout/reference_fp32_ens5.yaml --save-reference`) | [log](logs/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5.log) | reference_fp32_ens5: 356 starts x 5 members x 40 steps (fp32) in 137.2 s; model z500 RMSE day 1/5/10 = 179 / 708 / 936 m2/s2; saved as reference |
| 2026-11-29 13:51:37 | step3 | rollout_reference_fp32_ens5 (`rollout-engine rollout --config configs/rollout/reference_fp32_ens5.yaml`) | [log](logs/step3/2026-11-29_13-51-37_rollout_reference_fp32_ens5.log) | reference_fp32_ens5: 356 starts x 5 members x 40 steps (fp32) in 139.0 s; model z500 RMSE day 1/5/10 = 179 / 708 / 936 m2/s2 |
| 2026-11-29 13:56:14 | step3 | compare (`rollout-engine compare results/step3/2026-11-29_13-49-03_rollout_reference_fp32_ens5 results/step3/2026-11-29_13-51-37_rollout_reference_fp32_ens5`) | [log](logs/step3/2026-11-29_13-56-14_compare.log) | 2026-11-29_13-49-03_rollout_reference_fp32_ens5 vs 2026-11-29_13-51-37_rollout_reference_fp32_ens5: 213600 rows, bitwise identical True, max relative MSE diff 0, max ACC diff 0 |
| 2026-11-29 13:56:23 | step3 | rollout_reference_fp32_single (`rollout-engine rollout --config configs/rollout/reference_fp32_single.yaml --save-reference`) | [log](logs/step3/2026-11-29_13-56-23_rollout_reference_fp32_single.log) | reference_fp32_single: 356 starts x 1 members x 40 steps (fp32) in 28.5 s; model z500 RMSE day 1/5/10 = 177 / 722 / 1026 m2/s2; saved as reference |
| 2026-11-29 14:08:48 | step4 | bench_baseline_fp32_eager (`rollout-engine bench --config configs/bench/baseline_fp32.yaml --ladder`) | [log](logs/step4/2026-11-29_14-08-48_bench_baseline_fp32_eager.log) | Baseline: FP32 eager on NVIDIA GeForce RTX 3060 Laptop GPU: 543 model steps/s at batch 80 (13.57 rollouts/s), batch-1 rollout 216 ms, scored job 13.00 rollouts/s, peak mem 0.45 GiB, GPU util 99.9 % |
| 2026-11-29 16:12:15 | step3 | rollout_gif (`rollout-engine gif`) | [log](logs/step3/2026-11-29_16-12-15_rollout_gif.log) | GIF of one fp32 rollout from 2020-01-01T00 (41 frames, 4.2 MiB); RMSE at +240 h: z500 779.54, t2m 3.21 |
| 2026-11-29 16:16:43 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-16-43_readme.log) | rebuilt README tables and 8 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:19:00 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-19-00_readme.log) | rebuilt README tables and 8 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:19:57 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-19-57_readme.log) | rebuilt README tables and 8 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:28:48 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-28-48_readme.log) | rebuilt README tables and 12 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:29:22 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-29-22_readme.log) | rebuilt README tables and 12 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:30:27 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-30-27_readme.log) | rebuilt README tables and 12 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:30:59 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-30-59_readme.log) | rebuilt README tables and 12 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:43:28 | step1 | data_check (`rollout-engine data check`) | [log](logs/step1/2026-11-29_16-43-28_data_check.log) | Loader OK: train [56980, 5, 32, 64], val [2920, 5, 32, 64], test [1464, 5, 32, 64] float32; normalized train mean within 0.0000 of 0 and std within 0.0000 of 1; cache 2.40 GiB |
| 2026-11-29 16:48:04 | step3 | rollout_gif (`rollout-engine gif`) | [log](logs/step3/2026-11-29_16-48-04_rollout_gif.log) | GIF of one fp32 rollout from 2020-01-01T00 (41 frames, 4.2 MiB); RMSE at +240 h: z500 779.54, t2m 3.21 |
| 2026-11-29 16:49:08 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-49-08_readme.log) | failed: ValueError: README has no block named 'glance' |
| 2026-11-29 16:50:14 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-50-14_readme.log) | rebuilt README tables and 12 figures from 11 saved runs (no new measurements) |
| 2026-11-29 16:54:26 | report | readme (`rollout-engine report`) | [log](logs/report/2026-11-29_16-54-26_readme.log) | rebuilt README tables and 12 figures from 11 saved runs (no new measurements) |
