#!/usr/bin/env bash
# Train the three matched PPO variants (3 angles, 5 angles, continuous) with
# several seeds each. Finished runs are skipped, so it can be started again
# after an interruption; an unfinished run directory is moved aside first.
#
#   scripts/train_seeds.sh [output root]
#
# Settings: JOBS (runs at a time), SEEDS, PYTHON, EXTRA (further train.py flags).
set -euo pipefail
cd "$(dirname "$0")/.."
export OUT="${1:-models}" PYTHON="${PYTHON:-.venv/bin/python}" EXTRA="${EXTRA:-}"
JOBS="${JOBS:-5}"; SEEDS="${SEEDS:-1 2 3 4 5}"
# The networks are small: training is limited by the simulator on the CPU.
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
mkdir -p "$OUT/logs"

run_one() {
  local exp=$1 seed=$2 dir="$OUT/$1/seed_$2" log="$OUT/logs/$1_seed_$2.log"
  if [ -f "$dir/metrics.json" ]; then echo "skip  $exp seed $seed (finished)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "$dir.unfinished.$(date +%Y%m%d_%H%M%S)"; fi
  echo "start $exp seed $seed $(date '+%F %T')"
  # shellcheck disable=SC2086
  if "$PYTHON" scripts/train.py "configs/$exp.yaml" --set "seed=$seed" --run-name "seed_$seed" \
      --output-root "$OUT" $EXTRA >"$log" 2>&1 </dev/null; then
    echo "done  $exp seed $seed $(date '+%F %T')"
  else
    echo "FAIL  $exp seed $seed, see $log"; return 1
  fi
}
export -f run_one

for seed in $SEEDS; do
  for exp in ppo_3_action ppo_5_action ppo_continuous; do echo "$exp $seed"; done
done | xargs -P "$JOBS" -n 2 bash -c 'run_one "$1" "$2"' _
