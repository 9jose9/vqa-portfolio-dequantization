#!/usr/bin/env bash
# Tercera bateria: el universo amplio y limpio.
#
# Treinta y dos activos --ETF de pais y de sector, ninguno elegido por haber
# rendido bien-- desde 2006. Responde a la objecion mas obvia contra los
# resultados anteriores: que nueve activos son pocos para un trabajo de
# carteras, y que el efecto podria no extenderse a dimensiones realistas.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs results

run () {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] $name"
  python -u "$@" > "logs/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] $name terminado (codigo $?)"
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

echo "[$(date +%H:%M:%S)] tercera bateria completa"
