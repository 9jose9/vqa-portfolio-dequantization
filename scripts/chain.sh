#!/usr/bin/env bash
# Espera a que termine la primera bateria y arranca la segunda. Secuencial
# porque la maquina comparte CPU y solaparlas alargaria el conjunto.
set -u
cd "$(dirname "$0")/.."
while ! grep -q "bateria completa" logs/run_all.log 2>/dev/null; do
  sleep 30
done
echo "[$(date +%H:%M:%S)] primera bateria terminada, arrancando la segunda"
bash scripts/run_all_2.sh
