# ¿Qué hace realmente el ansatz variacional en optimización cuántica de carteras?

Análisis de la construcción variacional que la línea de aprendizaje por refuerzo
cuántico y políticas variacionales usa para construir carteras: medir `⟨Z_i⟩` por
qubit y normalizar clásicamente. Se caracteriza qué hace ese mapa, con qué
decisiones no documentadas se juega su resultado, y qué haría falta medir para
sostener una afirmación de ventaja. Incluye trabajo propio del mismo grupo, que
se declara.

## La tesis

> La construcción es una **reparametrización clásica del símplex** cuyo resultado
> lo deciden tres cosas que nadie declara —el orden de los activos, el
> presupuesto del optimizador y la semilla— y no el circuito. Con los
> competidores adecuados y la búsqueda contabilizada, no queda ventaja. Y 1/N ya
> bate a la media-varianza fuera de muestra por razones conocidas desde DeMiguel,
> Garlappi y Uppal (2009).

**Sobre qué se apoya.** Todas las afirmaciones empíricas de este repositorio se
sostienen sobre experimentos propios, ejecutables desde `scripts/`, sobre cinco
universos de los cuales tres no tienen sesgo de supervivencia. No se reproducen
ni se citan cifras publicadas por nadie como evidencia: cuando el resultado
contradice a un trabajo previo —incluido el nuestro— lo que se contrasta es la
construcción, no su tabla.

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
  fast.py       evaluación en lote del circuito, quince veces más rápida
  backtest.py   motor rodante con costes y turnover, con y sin deriva
  data.py       cinco universos y auditoría de disponibilidad
  noise.py      canal despolarizante y su forma cerrada contraída
  sharpe_test.py  Ledoit-Wolf con HAC y bootstrap estudentizado
  deflation.py  umbral deflactado por la búsqueda, con y sin equicorrelación
  stats.py      Holm por familia, bootstrap estacionario, contraste pareado
```

## Reproducir

```bash
pip install -e ".[dev]"
pytest -q                  # 172 pruebas
```

Las cifras exactas y el entorno congelado están en `REPRODUCE.md`. El protocolo
se fijó en `ANALYSIS_PLAN.md` antes de ejecutar la batería, y sus desviaciones
están declaradas en la adenda de ese mismo fichero.

## Estado

El resultado analítico está cerrado y probado: la identidad se verifica contra el
simulador de estados, contra el de matriz densidad con ruido, y a lo largo de un
backtest completo con discrepancia de 4e-08.

La batería empírica está ejecutada sobre cinco universos, tres sin sesgo de
supervivencia. Los resultados están en `docs/findings.md`, en diecisiete
secciones. Los principales:

- **Ninguno de los veinticinco brazos VQA sobrevive a Holm** sobre la métrica
  primaria, en ningún universo ni a ningún nivel de coste. El único brazo que
  sobrevive en todo el proyecto es `risk_parity`, una heurística clásica.
- El **orden de los activos** decide el resultado, y no hay mecanismo que lo
  explique: fallaron las dos hipótesis contrastadas. Mover tres tickers a lo
  largo de la cadena abre el mismo rango que permutar los treinta y dos.
- El **ruido de hardware** degrada la cartera hacia 1/N y no hacia el azar, de
  modo que un experimento en hardware puede parecer que funciona justo cuando el
  circuito ha dejado de elegir.
- El **VQA fuerte**, preespecificado y con las cuatro debilidades corregidas,
  falla el umbral que se declaró antes de ejecutarlo.

Queda abierto el contraste de H1 con semillas, y una decisión editorial que no es
técnica y está descrita al final de `docs/paper_outline.md`.
