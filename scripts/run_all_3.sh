#!/usr/bin/env bash
# Third battery: the broad, clean universe.
#
# Thirty-two assets (country and sector ETFs, none chosen for having performed
# well) from 2006. It answers the most obvious objection to the earlier
# results: that nine assets are too few for a portfolio study, and that the
# effect might not extend to realistic dimensions.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs results

run () {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] $name"
  python -u "$@" > "logs/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] $name finished (exit code $?)"
}

run "amplio_backtest_0"  scripts/run_backtest.py --universes amplio \
                         --seeds 42 0 1 2 3 --first-year 2006
run "amplio_backtest_10" scripts/run_backtest.py --universes amplio \
                         --seeds 42 0 1 2 3 --first-year 2006 --cost-bps 10
run "amplio_budget"      scripts/run_budget_sweep.py --universe amplio \
                         --first-year 2006
run "amplio_random_tilt" scripts/run_random_tilt.py --universe amplio \
                         --first-year 2006
run "amplio_strong"      scripts/run_strong_vqa.py --universe amplio --first-year 2006
run "amplio_permtest"    scripts/run_permutation_test.py --universe amplio \
                         --n-perm 200 --first-year 2006

run "final_amplio"       scripts/run_final_analysis.py --universes amplio --cost-bps 0

echo "[$(date +%H:%M:%S)] third battery complete"
