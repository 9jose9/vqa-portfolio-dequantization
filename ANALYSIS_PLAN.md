# Plan de análisis, congelado antes de la batería completa

Este trabajo audita un resultado propio. Esa es exactamente la situación en la
que es más fácil engañarse, así que conviene fijar de antemano qué contará como
evidencia y qué no. El commit que introduce este fichero es su marca temporal.

No es un pre-registro en sentido estricto —parte de la evidencia ya está
recogida y se declara cuál— sino un compromiso sobre el análisis restante.

## 1. Lo que ya estaba medido antes de escribir esto

Se declara explícitamente para que no se confunda con predicción:

- La identidad `⟨Z_k⟩ = ∏_{i≤k} cos θ_i`, verificada contra el simulador de
  estados hasta quince qubits.
- Que la cartera resultante recorre entre el 78% y el 85% del camino hacia 1/N
  en los tres universos.
- Que en el backtest 2016–2024 el VQA no supera a 1/N en Sharpe agregado en
  ninguno de los tres universos.
- Que 2022 da −6,68% para el VQA y −6,51% para 1/N.

Estos hallazgos **motivan** el trabajo. No se vuelven a contar como si fueran
confirmaciones independientes.

## 2. Hipótesis, declaradas antes de correr la batería

**H1 (estructural).** Ningún circuito con lectura por qubit superará a un
control clásico con el mismo optimizador, el mismo presupuesto y el mismo número
de parámetros, más allá de lo esperable por azar. Se contrasta en
`run_ansatz_sweep`.

**H2 (mecanismo).** La proximidad a 1/N proviene de que la optimización se
detiene antes del óptimo. Predicción: al aumentar el presupuesto, la fracción
equiponderada **baja de forma monótona** y el Sharpe fuera de muestra
**empeora**. Se contrasta en `run_budget_sweep`.

**H3 (arbitrariedad).** La dispersión de resultados que produce permutar el
orden de los activos será **comparable o mayor** que la diferencia entre el VQA
y sus competidores. Se contrasta en `run_permutation`.

**H4 (empírica).** El VQA no supera a 1/N con corrección por comparación
múltiple, en ningún universo y a ningún nivel de coste. Se contrasta en
`run_backtest`.

Se declara que **H2 puede resultar falsa** sin que el trabajo pierda valor: si
más presupuesto no destruye la ventaja, la explicación por infra-optimización
queda refutada y habría que buscar otra, lo cual se reportaría como tal. H1 y H3
son las que sostienen la conclusión.

## 3. Qué haría falso este trabajo

La tesis cae si ocurre cualquiera de estas cosas:

1. Algún circuito supera de forma consistente a **ambos** controles clásicos con
   presupuesto y parámetros igualados, sobrevivendo a Holm-Bonferroni.
2. La ventaja del VQA sobre 1/N sobrevive a la corrección múltiple en los tres
   universos y a 10 pb de coste.
3. La dispersión por permutación resulta despreciable frente a la diferencia
   entre estrategias, en cuyo caso el orden de los activos sería irrelevante y
   H3 sería falsa.

Ninguna de las tres se considera improbable *a priori* hasta el punto de no
merecer la medición. La 2 en particular sigue viva: el VQA obtiene mayor retorno
medio que 1/N en los tres universos, y solo pierde en Sharpe.

## 4. Decisiones de análisis, fijadas ahora

| Decisión | Valor | Por qué |
|---|---|---|
| Métrica primaria | Sharpe agregado sobre todos los meses | Es la función que el VQA optimiza explícitamente. Juzgarlo por otra sería cambiarle el objetivo |
| Métricas secundarias | Retorno medio anual, turnover, máximo *drawdown* | El artículo auditado apoya su tesis en turnover y protección bajista |
| Contraste | Pareado sobre retornos mensuales | Todas las estrategias ven las mismas ventanas y los mismos meses |
| Corrección múltiple | Holm-Bonferroni por familia = universo | El artículo narra la mejor de treinta celdas sin corregir |
| Intervalos | Bootstrap estacionario, bloque medio 6 | Los retornos mensuales están autocorrelacionados |
| Nivel | 0,05 | — |
| Costes | 0 y 10 pb | 0 replica el original; 10 pb es lo que el propio grupo usa en su otro trabajo |
| Semillas del VQA | 42, 0, 1, 2, 3 | El original usa solo la 42 y no reporta varianza |
| Años | Todos con ventana completa | El original reporta cinco elegidos |

## 5. Lo que NO se hará

- **No se afinará el VQA para que gane ni para que pierda.** El brazo por
  defecto reproduce el artículo: 100 pasos, paso 0,01, semilla 42, covarianza sin
  shrinkage. Las variaciones son ejes declarados del experimento, no búsqueda.
- **No se cambiará la métrica primaria después de ver los resultados.**
- **No se ampliará el universo de activos.** Los tres conjuntos son los del
  artículo auditado, con su sesgo de supervivencia incluido, que se reporta como
  limitación en lugar de corregirse. Corregirlo cambiaría el objeto de estudio.
- **No se reportará ningún año aislado como resultado.** El error típico del
  Sharpe con doce observaciones es del orden de la unidad, y eso se reporta.

## 6. Contabilidad de configuraciones

La batería completa evalúa: 3 universos × (5 competidores clásicos + 5 semillas
VQA) para `run_backtest`, más 5 presupuestos, más 9 combinaciones de
capa/entrelazador, más 2 controles clásicos, más 30 permutaciones. La corrección
de Holm se aplica por familia dentro de cada universo, y el número de
configuraciones se reporta íntegro aunque no todas entren en el mismo contraste.
