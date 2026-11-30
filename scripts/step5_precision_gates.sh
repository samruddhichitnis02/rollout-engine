#!/usr/bin/env bash
# Step 5, speed-up 2: full 2020 job (5-member ensemble) + accuracy check for each format.
# Usage: bash scripts/step5_precision_gates.sh [format ...]   (default: all formats below)
# TensorRT formats need their engines first: rollout-engine trt-build
set -euo pipefail
formats=("$@")
if [ ${#formats[@]} -eq 0 ]; then
  formats=(tf32 bf16 fp16 bf16_all fp16_all bf16_fp32map fp16_fp32map int8_sim
           nvfp4_sim_keep_ends trt_fp16 trt_bf16 trt_int8)
fi
for m in "${formats[@]}"; do
  rollout-engine rollout --config "configs/rollout/step5_02_prec_${m}_ens5.yaml" | tail -1
  run=$(ls -d results/step5/*_rollout_prec_${m}_ens5 | tail -1)
  rollout-engine gate "$run" | tail -2 | head -1 || true
done
