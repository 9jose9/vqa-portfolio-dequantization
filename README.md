# ¿Qué hace realmente el ansatz variacional en optimización cuántica de carteras?

Auditoría de los algoritmos cuánticos variacionales (VQA) aplicados a
construcción de carteras, y del trabajo propio *Stable and Diversified Portfolio
Optimization using Variational Quantum Algorithms* en particular.

## La tesis

> Las ventajas reportadas para VQA en optimización de carteras son atribuibles a
> una **reparametrización clásica e infra-optimizada del símplex** que sesga la
> solución hacia la cartera equiponderada. Y 1/N ya bate a la media-varianza
> fuera de muestra por razones conocidas desde DeMiguel, Garlappi y Uppal (2009).

Tres afirmaciones, en orden decreciente de generalidad.

### 1. Ningún VQC con lectura por qubit puede tener ventaja de expresividad

Sea cual sea el ansatz, se miden `n` valores esperados `<Z_i>` que un mapa fijo
lleva a un punto del símplex de `n-1` dimensiones. El símplex se parametriza por
completo con `n-1` números reales. Cualquier cartera alcanzable por el circuito
lo es por una parametrización clásica con los mismos grados de libertad. Si hay
ventaja, solo puede venir del sesgo inductivo o de la dinámica de optimización.

### 2. El ansatz auditado tiene forma cerrada elemental

Una capa `RY(θ_i)` sobre `|0⟩` y una cadena `CNOT(0,1), CNOT(1,2), …`. En imagen
de Heisenberg el observable se propaga hacia atrás por la cadena hasta
`Z_0 Z_1 ⋯ Z_k`, y como el estado tras las rotaciones es un producto:

```
⟨Z_k⟩ = ∏_{i≤k} cos(θ_i)
```

Un producto acumulado de cosenos. `np.cumprod(np.cos(theta))` reproduce el
circuito de quince qubits con error de 1e-15 y unas cien veces más rápido.
Comprobado en `tests/test_ansatz.py` contra el simulador de estados.

### 3. La consecuencia es una cartera casi equiponderada, ordenada por alfabeto

El producto de cosenos decae geométricamente, así que `⟨Z_k⟩ → 0` y todos los
activos del final de la cadena reciben **el mismo peso**. Y la cadena sigue el
orden de las columnas que devuelve `yfinance`, que es alfabético. En una ventana
real del universo de quince activos:

```
GLD = JNJ = JPM = 0.0548        MRK = MSFT = NVDA = 0.0843
VNQ = VOO = VXUS = WMT = XOM = 0.0702
```

Pesos idénticos hasta el cuarto decimal por posición en el alfabeto, no por
riesgo ni por retorno.

**Importante y deliberado:** esto *no* es una limitación de expresividad. El mapa
alcanza los vértices del símplex (`test_the_map_can_reach_the_corners_in_principle`);
lo que no hace es llegar a ellos por descenso de gradiente desde una
inicialización aleatoria con el presupuesto empleado. La afirmación es sobre
dinámica de optimización, no sobre representabilidad.

## Estructura

```
vqaudit/
  ansatz.py     circuitos, formas cerradas y controles clásicos
  weights.py    el mapa de lectura y sus dos propiedades no enunciadas
  baselines.py  1/N, Markowitz, mínima varianza, paridad de riesgo, inversa de vol
  optimise.py   Adam común a todos los brazos; el presupuesto es una variable
  backtest.py   motor rodante con costes y turnover
  data.py       universos y auditoría de disponibilidad
```

## Reproducir

```bash
pip install -e ".[dev]"
pytest -q                  # 49 pruebas
```

## Estado

En construcción. El resultado analítico está cerrado y probado; los experimentos
empíricos están en curso.
