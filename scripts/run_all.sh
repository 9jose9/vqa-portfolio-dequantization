#!/usr/bin/env bash
# Bateria completa. Secuencial a proposito: la maquina comparte CPU con otros
# trabajos y lanzarlo todo en paralelo alargaria el conjunto en lugar de
# acortarlo.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs results

run () {
  local name="$1"; shift
  echo "[$(date +%H:%M:%S)] $name"
  python -u "$@" > "logs/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] $name terminado (codigo $?)"
}

# 1. Tabla principal: los tres universos, con y sin costes.
for cost in 0 10; do
  run "backtest_all_${cost}bps" scripts/run_backtest.py \
      --universes u5 u10 u15 --seeds 42 0 1 2 3 --cost-bps "$cost"
done

# 2. La misma tabla respetando la disponibilidad de datos, que empieza en 2018.
run "backtest_available" scripts/run_backtest.py \
    --universes u5 u10 u15 --seeds 42 0 1 2 3 --respect-availability

# 3. Permutacion del orden de activos en los otros dos universos.
for uni in u5 u10; do
  run "permutation_${uni}" scripts/run_permutation.py --universe "$uni" --n-perm 30
done

# 4. Presupuesto en los otros dos universos.
for uni in u5 u10; do
  run "budget_${uni}" scripts/run_budget_sweep.py --universe "$uni"
done

# 5. Control de ruido en los otros dos universos.
for uni in u5 u10; do
  run "random_tilt_${uni}" scripts/run_random_tilt.py --universe "$uni"
done

# 6. Barrido de ansatz. Va al final porque simula circuitos y es lo mas caro.
run "ansatz_u10" scripts/run_ansatz_sweep.py --universe u10

echo "[$(date +%H:%M:%S)] bateria completa"
