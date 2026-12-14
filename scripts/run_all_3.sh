#!/usr/bin/env bash
# Third battery: the broad, clean universe.
#
# Thirty-two assets (country and sector ETFs, none chosen for having performed
# well) from 2006. It answers the most obvious objection to the earlier
# results: that nine assets are too few for a portfolio study, and that the
# effect might not extend to realistic dimensions.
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

run "broad_backtest_0"  scripts/run_backtest.py --universes broad \
                         --seeds 42 0 1 2 3 --first-year 2006
run "broad_backtest_10" scripts/run_backtest.py --universes broad \
                         --seeds 42 0 1 2 3 --first-year 2006 --cost-bps 10
run "broad_budget"      scripts/run_budget_sweep.py --universe broad \
                         --first-year 2006
run "broad_random_tilt" scripts/run_random_tilt.py --universe broad \
                         --first-year 2006
run "broad_strong"      scripts/run_strong_vqa.py --universe broad --first-year 2006
run "broad_permtest"    scripts/run_permutation_test.py --universe broad \
                         --n-perm 200 --first-year 2006

run "final_broad"       scripts/run_final_analysis.py --universes broad --cost-bps 0

echo "[$(date +%H:%M:%S)] third battery complete"
