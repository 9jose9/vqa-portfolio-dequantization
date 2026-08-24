#!/usr/bin/env bash
# Segunda bateria: los cinco arreglos de la auditoria estadistica.
#
# El orden lo fija el valor de cada arreglo, no su coste. Primero el universo
# sectorial, que es el que decide si el mecanismo depende del universo del
# articulo auditado o es del metodo; despues el contraste de permutacion formal;
# al final la inferencia corregida sobre todo.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs results

run () {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] $name"
  python -u "$@" > "logs/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] $name terminado (codigo $?)"
}

# ---- Arreglo 5: el universo sin sesgo de supervivencia, 2004-2024.
run "sect_backtest_0"   scripts/run_backtest.py --universes sectores \
                        --seeds 42 0 1 2 3 --respect-availability
run "sect_backtest_10"  scripts/run_backtest.py --universes sectores \
                        --seeds 42 0 1 2 3 --cost-bps 10 --first-year 2004
run "sect_budget"       scripts/run_budget_sweep.py --universe sectores \
                        --first-year 2004
run "sect_random_tilt"  scripts/run_random_tilt.py --universe sectores \
                        --first-year 2004

# ---- Arreglo 1: contraste de permutacion formal, 200 remuestreos.
run "permtest_sectores" scripts/run_permutation_test.py --universe sectores --n-perm 200
run "permtest_u15"      scripts/run_permutation_test.py --universe u15 --n-perm 200

# ---- Arreglos 2, 3 y 4: inferencia corregida y deflactada sobre todo.
run "ledger"            scripts/build_ledger.py
run "final_0bps"        scripts/run_final_analysis.py --cost-bps 0
run "final_10bps"       scripts/run_final_analysis.py --cost-bps 10

# ---- Rehacer los backtests de 2016 que la corrida de disponibilidad piso.
run "backtest_2016_0"   scripts/run_backtest.py --universes u5 u10 u15 \
                        --seeds 42 0 1 2 3 --cost-bps 0

run "figuras"           scripts/make_figures.py

echo "[$(date +%H:%M:%S)] segunda bateria completa"
