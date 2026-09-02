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

---

# Adenda de desviaciones, 2026-09-02

El cuerpo de arriba queda **como se congeló**. Reescribirlo destruiría lo único
que lo hace valer, que es su marca temporal. Lo que sigue registra en qué se
apartó el trabajo de lo planeado, con el motivo y la dirección del efecto.

## 1. Se amplió el universo, y el plan decía que no

El apartado 5 declara: «No se ampliará el universo de activos. Los tres conjuntos
son los del artículo auditado». Se añadieron dos:

- **sectores**: los nueve SPDR sectoriales, 2004–2024, 252 meses.
- **amplio**: 32 ETF de país y de sector, 2006–2024, 228 meses.

**Motivo.** Los tres universos originales se escribieron en 2025 y contienen a
NVDA. El apartado 5 justificaba no corregir ese sesgo diciendo que corregirlo
cambiaría el objeto de estudio, y eso era un error de razonamiento: mantiene el
objeto y añade el control que dice si el mecanismo depende de aquel universo o es
del método. Sin los universos limpios, la sección 9 de `findings.md` —donde H2 se
comporta al revés que en u15— no existiría.

**Dirección del efecto.** Contra el método, no a favor. En sectores y amplio el
VQA rinde peor en términos relativos que en u15, y en amplio queda por debajo de
los dos clásicos principales. Ampliar no fue buscar un universo donde ganara: fue
encontrar dos donde pierde más. Un desvío que hubiera ido en la otra dirección
exigiría mucha más justificación que este.

## 2. H2 no tiene el signo que se predijo, y el signo depende del universo

El plan declaraba que H2 podía resultar falsa sin que el trabajo perdiera valor,
y así se reporta. Lo que no estaba previsto es que **el signo dependiera del
universo**: se cumple en sectores y falla en u15 y amplio. No se ha identificado
qué propiedad lo decide. Se reporta como cabo suelto, no como hallazgo.

## 3. Holm se declaró sobre la métrica primaria y durante meses se aplicó a la
secundaria

La tabla del apartado 4 fija el Sharpe agregado como primaria y Holm por familia
como corrección. `holm_bonferroni` solo se invocaba sobre los p-valores de la
diferencia de retorno medio. Corregido; `findings.md` §16 tiene el resultado.
Ninguno de los veinticinco brazos VQA sobrevive.

## 4. La contabilidad de configuraciones creció de 725 a 1.040

El apartado 6 enumeraba la batería prevista. El proyecto ejecutó más: dos
universos nuevos, el contraste de permutación formal, el VQA fuerte, el barrido
de ruido, el mecanismo del orden y el barrido de ansatz sobre el universo limpio.
Todas están en `results/configuration_ledger.json` con su familia. Añadir
configuraciones **sube** el umbral deflactado —de z = 3,3104 a z = 3,7455— de modo
que declararlas solo puede perjudicar a una afirmación de ventaja. Ningún
contraste ya reportado cambia de signo.

## 5. Lo que NO se desvió

La métrica primaria no ha cambiado en ningún momento. El brazo por defecto sigue
siendo 100 pasos, paso 0,01, semilla 42 y covarianza sin shrinkage. No se ha
afinado ningún brazo para que gane ni para que pierda. Y ningún año aislado se
reporta como resultado.

---

# Pre-especificacion del barrido de tamano, 2026-09-02

**Congelado antes de ejecutarlo.** El commit que introduce esta seccion es su
marca temporal. Si esta seccion y los resultados entran en el mismo commit, la
pre-especificacion **no vale** y hay que reportarla como analisis exploratorio.

## Por que existe

La pregunta es si el VQA mejora su posicion relativa en universos de otro tamano.
Es legitima y esta abierta, pero es exactamente la forma que tiene el error que
este trabajo denuncia: barrer una dimension hasta encontrar la celda que gana y
narrar esa. Se contrasta con prediccion declarada y reportando todas las celdas.

Lo que hay hoy **no es** un contraste de tamano: son cinco universos que difieren
en tamano *y* en periodo, clase de activo y sesgo de supervivencia. La fraccion
hacia 1/N va 0,81 (n=15), 0,59 (n=9) y 0,55 (n=32), que ni siquiera es monotona,
porque no mide `n` sino cinco cosas a la vez.

## El diseno, fijado

| decision | valor | motivo |
|---|---|---|
| Universo base | **amplio**, 32 activos, 2006-2024 | limpio, y el unico con activos suficientes para subconjuntos grandes |
| Tamanos | **4, 8, 12, 16, 20, 24, 28, 32** | |
| Subconjuntos | **5 por tamano, anidados** dentro de cada extraccion | anidar reduce la varianza entre tamanos y aisla `n` |
| Orden dentro del subconjunto | **alfabetico** | es la convencion del proveedor; mantenerla evita confundir tamano con orden |
| Semilla del VQA | **una por extraccion**, de la lista declarada 42, 0, 1, 2, 3 | la media por tamano promedia ruido de subconjunto y de inicializacion a la vez, con 40 corridas en vez de 200 |
| Brazos | vqa (presupuesto 100) y los cinco clasicos | |
| Metricas | Sharpe agregado, fraccion hacia 1/N, turnover | |

## Prediccion, declarada antes de medir

Se deriva de la ley de escala ya establecida, `E[<Z_k>] = exp(-k sigma^2/2)`: la
cola de la cadena se aplana exponencialmente con la posicion, de modo que a mayor
`n` mas indistinguibles son los pesos del final.

- **P1.** La fraccion del camino hacia 1/N **crece** con `n`. Spearman positivo.
- **P2.** La diferencia entre el mejor VQA y el mejor clasico **decrece** con `n`.
- **P3.** En ningun tamano el VQA supera al mejor clasico por mas que el suelo de
  ruido de inicializacion medido en la seccion 19, que es **0,120** de Sharpe.

## Que haria falso esto, y por que se corre

Si existe un regimen de `n` donde el VQA mejora de forma **sistematica** su
posicion frente a los clasicos, la ley de escala esta incompleta y ese es un
resultado publicable por si mismo, mejor que el actual. No se considera
improbable hasta el punto de no medirlo: la no monotonia de la fraccion entre los
cinco universos deja sitio real para que salga al reves.

## Que NO se hara

- **No se anadiran tamanos despues de ver los resultados.** La rejilla esta fija
  arriba.
- **No se reportara el mejor tamano como resultado.** Se reporta la curva entera.
- **Las 40 configuraciones nuevas entran en el registro** y suben el umbral
  deflactado, como todas las demas.

---

# Pre-especificacion del barrido de esfuerzo, 2026-09-02

**Congelado antes de ejecutarlo.** Este commit contiene la prediccion y el
instrumental, y ningun resultado.

## Por que existe: una objecion propia, y es correcta

Todo el argumento sobre **dinamica de optimizacion** se ha contrastado con un
unico optimizador (Adam), un unico paso (0,01) y una unica inicializacion
(`randn`). El barrido de presupuesto exploro un eje, pero **solo para el brazo
cuantico**: los controles clasicos emparejados, `control_coseno` y
`control_tanh`, nunca se barrieron. Concluir «no hay ventaja» habiendo explorado
un solo punto del espacio de optimizacion es precisamente el tipo de atajo que
este trabajo denuncia, cometido en la direccion contraria.

Lo que **no** esta en duda es la expresividad: la salida es un punto del simplex
de dimension `n-1` y ninguna configuracion del optimizador puede cambiar eso. Lo
que se contrasta aqui es lo unico que queda abierto, que es si el circuito tiene
mejor **sesgo inductivo** o es **mas facil de entrenar**.

## La regla que hace que el resultado signifique algo

**Todo lo que se le da al circuito se le da a su control.** Mismo optimizador,
mismo paso, misma inicializacion, mismos reinicios, mismo presupuesto. Afinar el
brazo cuantico y dejar el clasico en su configuracion por defecto encontraria una
ventaja que seria de ajuste, no de metodo.

Y **el presupuesto se cuenta en evaluaciones de la funcion de coste, no en
pasos**: Adam con diferencias centradas gasta `2n+1` por paso y SPSA gasta dos,
de modo que igualar pasos regalaria el experimento a SPSA por un factor de `n`.
Los cien pasos del articulo con nueve activos son **1.901 evaluaciones**.

## La rejilla, fijada

| eje | valores |
|---|---|
| Brazos | `vqc_L1_chain` (el auditado), `control_coseno`, `control_tanh` |
| Optimizador | Adam, SPSA, Nelder-Mead |
| Paso | Adam 0,003 / 0,01 / 0,03 / 0,1; SPSA 0,05 / 0,2; Nelder-Mead no lo usa |
| Presupuesto | **200, 2.000, 20.000** evaluaciones |
| Inicializacion | `randn`, `small` (sigma 0,1), `uniform` (**arranque caliente exactamente en 1/N**) |
| Reinicios | 1 y 8, **repartiendo** el presupuesto, elegidos por coste de entrenamiento |
| Ventanas | 12, repartidas por el universo sectorial 2004-2024 |

La inicializacion `uniform` merece constar: con `theta_i = pi/2` el mapa da
exactamente la equiponderada, de modo que el circuito **arranca en la cartera que
tiene que batir**. Es la mejor oportunidad que se le puede dar.

## Etapa 2, declarada ahora para que no sea un anadido posterior

De la etapa 1 sale **una configuracion por brazo**, la de menor **coste de
entrenamiento medio**. Nunca la de mejor resultado fuera de muestra: seleccionar
por eso es el error que el trabajo denuncia. Esas configuraciones, y solo esas,
pasan al backtest completo con contraste de Ledoit-Wolf.

## Prediccion, declarada antes de medir

- **P1 (entrenabilidad).** Con la mejor configuracion de cada uno, el circuito
  **no** alcanza un coste de entrenamiento medio mejor que el mejor de sus dos
  controles.
- **P2 (transferencia).** Aunque lo alcanzara, la ventaja fuera de muestra no
  superara el suelo de ruido de inicializacion medido en la seccion 19,
  **0,120** de Sharpe.
- **P3 (el arranque caliente).** Partir de 1/N no producira una cartera que bata
  a 1/N fuera de muestra de forma consistente entre ventanas.

## Que lo haria falso, y por que se corre

Si el circuito entrena mejor **y** eso se transfiere fuera de muestra por encima
del suelo de ruido, entonces la construccion tiene un sesgo inductivo util que
solo aparece bien optimizada. Seria un resultado **mejor que el actual** y
cambiaria la conclusion del articulo de «no aporta» a «no aporta como se usa,
pero si optimizada asi».

Se declara que la objecion que motiva este experimento es razonable y que el
resultado no esta decidido: el eje del optimizador es real y estaba sin explorar.

## Que NO se hara

- No se anadiran valores a la rejilla despues de ver los resultados.
- No se seleccionara ninguna configuracion por su resultado fuera de muestra.
- No se afinara el circuito sin afinar identicamente sus controles.
- Las configuraciones nuevas entran en el registro y suben el umbral deflactado.
