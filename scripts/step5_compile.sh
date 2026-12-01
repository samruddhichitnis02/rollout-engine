#!/usr/bin/env bash
# Step 5, speed-up 3: torch.compile on the FP16 network (32-bit map).
# For each mode: the full 2020 job twice (are compiled results repeatable?), the accuracy
# check, then the speed benchmark (its ladder row links to the accuracy check).
set -euo pipefail
for m in fp16_fp32map_compile fp16_fp32map_compile_autotune; do
  rollout-engine rollout --config "configs/rollout/step5_03_${m}_ens5.yaml" | tail -1
  rollout-engine rollout --config "configs/rollout/step5_03_${m}_ens5.yaml" | tail -1
  a=$(ls -d results/step5/*_rollout_compile_${m}_ens5 | tail -2 | head -1)
  b=$(ls -d results/step5/*_rollout_compile_${m}_ens5 | tail -1)
  rollout-engine compare "$a" "$b" | tail -2 | head -1
  rollout-engine gate "$b" | tail -2 | head -1 || true
  gate=$(dirname "$(grep -l "\"candidate\": \"$b\"" results/step5/*_gate/gate.json | tail -1)")
  sed -i "/^accuracy_gate:/d; s|^accuracy: .*|accuracy: \"see accuracy_gate\"\naccuracy_gate: $gate|" \
    "configs/bench/step5_03_${m}.yaml"
  rollout-engine bench --config "configs/bench/step5_03_${m}.yaml" --ladder | tail -1
done
