#!/usr/bin/env bash
# Step 5, speed-up 2: speed of each number format (same settings as the 80 W baseline).
# The 32-bit baseline is measured first, in the same session, as a check (not a ladder row).
set -euo pipefail
rollout-engine bench --config configs/bench/step5_00_baseline_80w.yaml | tail -1
for m in tf32 bf16 fp16 bf16_all fp16_all bf16_fp32map fp16_fp32map trt_fp16 trt_bf16 trt_int8; do
  rollout-engine bench --config "configs/bench/step5_02_prec_${m}.yaml" --ladder | tail -1
done
