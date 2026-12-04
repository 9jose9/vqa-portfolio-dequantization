#!/usr/bin/env bash
# Second battery: the five fixes from the statistical audit.
#
# The order follows the value of each fix, not its cost. First the sector
# universe, which decides whether the mechanism depends on the universe of the
# audited study or on the method; then the formal permutation test; finally
# the corrected inference over everything.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs results

run () {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] $name"
  python -u "$@" > "logs/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] $name finished (exit code $?)"
}

# ---- Fix 5: the universe without survivorship bias, 2004-2024.
run "sect_backtest_0"   scripts/run_backtest.py --universes sectores \
                        --seeds 42 0 1 2 3 --respect-availability
run "sect_backtest_10"  scripts/run_backtest.py --universes sectores \
                        --seeds 42 0 1 2 3 --cost-bps 10 --first-year 2004
run "sect_budget"       scripts/run_budget_sweep.py --universe sectores \
                        --first-year 2004
run "sect_random_tilt"  scripts/run_random_tilt.py --universe sectores \
                        --first-year 2004

# ---- Fix 1: formal permutation test, 200 resamples.
run "permtest_sectores" scripts/run_permutation_test.py --universe sectores --n-perm 200
run "permtest_u15"      scripts/run_permutation_test.py --universe u15 --n-perm 200

# ---- Fixes 2, 3 and 4: corrected and deflated inference over everything.
run "ledger"            scripts/build_ledger.py
run "final_0bps"        scripts/run_final_analysis.py --cost-bps 0
run "final_10bps"       scripts/run_final_analysis.py --cost-bps 10

# ---- Redo the 2016 backtests that the availability run overwrote.
run "backtest_2016_0"   scripts/run_backtest.py --universes u5 u10 u15 \
                        --seeds 42 0 1 2 3 --cost-bps 0

run "figuras"           scripts/make_figures.py

echo "[$(date +%H:%M:%S)] second battery complete"
