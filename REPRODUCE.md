# Reproducir

Todos los números del trabajo salen de aquí. Nada se calcula a mano ni se copia
de una ejecución anterior.

## Entorno

```
Python 3.10.11 · Windows 11 (26200)
```

Versiones exactas en `requirements-lock.txt`. `pyproject.toml` declara rangos
para poder instalar el paquete; el lockfile fija lo que realmente se ejecutó.

```bash
pip install -r requirements-lock.txt
pip install -e .
pytest -q                      # la suite completa
pytest -q -m "not slow"        # sin los estudios de tamaño por simulación
```

## Orden de ejecución

Las baterías son secuenciales entre sí porque comparten el registro de
configuraciones y los umbrales declarados.

```bash
bash scripts/run_all.sh        # universos del articulo, permutacion, presupuesto, ruido
bash scripts/run_all_2.sh      # universo sectorial, permutacion formal, analisis deflactado
bash scripts/run_all_3.sh      # universo amplio de 32 activos
```

Cada guion escribe su propio log en `logs/` y sus resultados en `results/`.

## El orden importa en dos sitios

**Los umbrales se declaran antes de los contrastes que juzgan.**
`scripts/declare_threshold.py` calcula el umbral deflactado a partir de series
que ya existen, lo escribe en `results/threshold_<universo>.json`, y solo
entonces `scripts/run_strong_vqa.py` lo lee. Ejecutarlos al revés convertiría el
contraste en una racionalización.

**El registro de configuraciones se construye antes de deflactar.**
`scripts/build_ledger.py` cuenta las rejillas declaradas en los guiones, no los
ficheros de resultados, para que incluya también lo que se ejecutó y se
descartó.

## Coste

| batería | tiempo aproximado |
|---|--:|
| `run_all.sh` | ~11 h (el barrido de ansatz simula circuitos) |
| `run_all_2.sh` | ~5 h (200 permutaciones × 21 años) |
| `run_all_3.sh` | ~6 h (32 activos) |

En una máquina de ocho hilos, compartida. El barrido de ansatz guarda después de
cada configuración y se puede reanudar; los demás no lo necesitan.

## Verificaciones que conviene correr aparte

```bash
python scripts/verify_backtest_equivalence.py   # circuito vs forma cerrada, backtest completo
python scripts/check_order_convergence.py       # invariancia al orden frente a K
python scripts/run_sensitivity.py               # bloque del bootstrap y banda HAC
python scripts/run_ordering_mechanism.py        # por que el orden alfabetico gana en el universo amplio
```

La primera es la que autoriza a usar la forma cerrada en lugar de simular el
circuito: sobre un backtest completo con el optimizador dentro, la discrepancia
máxima en pesos es 4,3e-08 y el Sharpe coincide en ocho decimales.

## Figuras

```bash
python scripts/make_figures.py     # lee results/, escribe figures/
```
