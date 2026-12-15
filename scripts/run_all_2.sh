#!/usr/bin/env bash
# Second battery: the five fixes from the statistical audit.
#
# The order follows the value of each fix, not its cost. First the sector
# universe, which decides whether the mechanism depends on the universe of the
# audited study or on the method; then the formal permutation test; finally
# the corrected inference over everything.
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

# ---- Fix 5: the universe without survivorship bias, 2004-2024.
run "sect_backtest_0"   scripts/run_backtest.py --universes sector \
                        --seeds 42 0 1 2 3 --respect-availability
run "sect_backtest_10"  scripts/run_backtest.py --universes sector \
                        --seeds 42 0 1 2 3 --cost-bps 10 --first-year 2004
run "sect_budget"       scripts/run_budget_sweep.py --universe sector \
                        --first-year 2004
run "sect_random_tilt"  scripts/run_random_tilt.py --universe sector \
                        --first-year 2004

# ---- Fix 1: formal permutation test, 200 resamples.
run "permtest_sector" scripts/run_permutation_test.py --universe sector --n-perm 200
run "permtest_u15"      scripts/run_permutation_test.py --universe u15 --n-perm 200

# ---- Fixes 2, 3 and 4: corrected and deflated inference over everything.
run "ledger"            scripts/build_ledger.py
run "final_0bps"        scripts/run_final_analysis.py --cost-bps 0
run "final_10bps"       scripts/run_final_analysis.py --cost-bps 10

# ---- The 2016-2024 backtests at zero cost, next to those from 2018.
run "backtest_2016_0"   scripts/run_backtest.py --universes u5 u10 u15 \
                        --seeds 42 0 1 2 3 --cost-bps 0

# Some figures read results of the third battery or of scripts outside the
# batteries, so a missing file is not an error here.
run "figures"           scripts/make_figures.py --allow-missing

echo "[$(date +%H:%M:%S)] second battery complete"
