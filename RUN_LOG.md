# Run log

Every script run adds one row to the **Runs** table at the bottom of this file
(automatically, via `rollout_engine.runlog.start_run`). Never delete a row or a
log file, even from a failed or wrong run.

## Mistakes found and fixed

| Date | Step | What was wrong | How it was found | Fix |
|---|---|---|---|---|
| 2026-11-29 | step0 | `calibrate --device cpu` would have labeled CPU numbers with the GPU's name, because the name came from "any GPU in the machine", not "the device that ran the benchmark". | Code review before the first run; no wrong results were ever written. | `cli.py` now names the device that actually ran the benchmark (CPU model for CPU runs). |
| 2026-11-29 | step0 | Chart end-labels overlapped when two precisions had similar TFLOPS (FP16 vs BF16), and the legend covered the lines. | Looked at the first chart (`results/step0/2026-11-29_10-44-50_calibrate_quick/calibration.png`). | Labels are now pushed apart (`spread_out`, unit-tested); legend moved below the plot. That first chart is kept as-is. |

## Large files kept out of git

| Date | Local path | Size | What it is |
|---|---|---|---|

## Runs

<!-- New rows are appended below this line by the run helper. Keep this table last. -->

| Date | Step | What ran | Log | Result |
|---|---|---|---|---|
| 2026-11-29 10:44:50 | step0 | calibrate_quick (`rollout-engine calibrate --quick --device cpu`) | [log](logs/step0/2026-11-29_10-44-50_calibrate_quick.log) | Measured (quick smoke test, not a valid peak) on CPU (12th Gen Intel(R) Core(TM) i7-12700H): matmul TFLOPS FP32 0.1, TF32 0.1, FP16 0.0, BF16 0.0; device copy 27 GB/s |
