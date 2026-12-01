#!/usr/bin/env bash
# Step 5, speed-up 4: CUDA graphs. For each version: the full 2020 job once, compared with the
# same job without the graph (expected: the same numbers, bit for bit), the accuracy check,
# then the speed benchmark (its ladder row links to the accuracy check).
# Then batch sweeps (1..128) with and without the graph, and a profile at batch 1.
set -euo pipefail
parent_job() {  # the 2020 job of the version without the graph
  case "$1" in
    trt_fp16_graph) ls -d results/step5/*_rollout_prec_trt_fp16_ens5 | tail -1 ;;
    *) ls -d results/step5/*_rollout_compile_fp16_fp32map_compile_ens5 | tail -1 ;;
  esac
}
for m in fp16_fp32map_compile_ro fp16_fp32map_compile_graph trt_fp16_graph; do
  rollout-engine rollout --config "configs/rollout/step5_04_${m}_ens5.yaml" | tail -1
  b=$(ls -d results/step5/*_rollout_graph_${m}_ens5 | tail -1)
  rollout-engine compare "$(parent_job "$m")" "$b" | tail -2 | head -1
  rollout-engine gate "$b" | tail -2 | head -1 || true
  gate=$(dirname "$(grep -l "\"candidate\": \"$b\"" results/step5/*_gate/gate.json | tail -1)")
  sed -i "/^accuracy_gate:/d; s|^accuracy: .*|accuracy: \"see accuracy_gate\"\naccuracy_gate: $gate|" \
    "configs/bench/step5_04_${m}.yaml"
  rollout-engine bench --config "configs/bench/step5_04_${m}.yaml" --ladder | tail -1
done
for m in fp16_fp32map_compile fp16_fp32map_compile_graph trt_fp16 trt_fp16_graph; do
  rollout-engine sweep --config "configs/sweep/step5_04_batch_${m}.yaml" | tail -3
done
rollout-engine profile --config configs/profile/step_batch1.yaml | grep -E "ms/step"
