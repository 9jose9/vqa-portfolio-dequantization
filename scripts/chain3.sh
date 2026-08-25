#!/usr/bin/env bash
# El umbral del universo amplio se declara ANTES de correr nada alli. Correr el
# VQA fuerte en un segundo universo es un segundo contraste, no un reemplazo del
# primero, y se cuenta como tal en el registro de configuraciones.
set -u
cd "$(dirname "$0")/.."
python -u scripts/build_ledger.py > logs/ledger.log 2>&1
echo "[$(date +%H:%M:%S)] declarando umbral del universo amplio"
python -u scripts/declare_threshold.py --universe amplio --first-year 2006 \
    > logs/declare_amplio.log 2>&1
echo "[$(date +%H:%M:%S)] umbral declarado, arrancando tercera bateria"
bash scripts/run_all_3.sh
