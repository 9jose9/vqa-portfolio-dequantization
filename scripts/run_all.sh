#!/usr/bin/env bash
# Full battery. Sequential on purpose: the machine shares its CPU with other
# jobs, and launching everything in parallel would lengthen the whole run
# instead of shortening it.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results

# A step that fails stops the battery: later steps read what earlier ones write.
run () {
  local name="$1"; shift
  local status=0
  echo "[$(date +%H:%M:%S)] $name"
  python -u "$@" > "logs/${name}.log" 2>&1 || status=$?
  if [ "$status" -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] $name FAILED (exit code $status), see logs/${name}.log" >&2
    exit "$status"
  fi
  echo "[$(date +%H:%M:%S)] $name finished"
}

# 1. Main table: the three universes, with and without costs.
for cost in 0 10; do
  run "backtest_all_${cost}bps" scripts/run_backtest.py \
      --universes u5 u10 u15 --seeds 42 0 1 2 3 --cost-bps "$cost"
done

# 2. The same table respecting data availability, which starts in 2018.
run "backtest_available" scripts/run_backtest.py \
    --universes u5 u10 u15 --seeds 42 0 1 2 3 --respect-availability

# 3. Permutation of the asset order in the other two universes.
for uni in u5 u10; do
  run "permutation_${uni}" scripts/run_permutation.py --universe "$uni" --n-perm 30
done

# 4. Budget in the other two universes.
for uni in u5 u10; do
  run "budget_${uni}" scripts/run_budget_sweep.py --universe "$uni"
done

# 5. Noise control in the other two universes.
for uni in u5 u10; do
  run "random_tilt_${uni}" scripts/run_random_tilt.py --universe "$uni"
done

# 6. Ansatz sweep. Goes last because it simulates circuits and is the most costly.
run "ansatz_u10" scripts/run_ansatz_sweep.py --universe u10

echo "[$(date +%H:%M:%S)] first battery complete"
