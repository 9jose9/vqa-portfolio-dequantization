# Pre-especificación: el óptimo sobre el conjunto alcanzable

**Congelado antes de ejecutar el experimento.** El commit que introduce este
fichero es su marca temporal. Si este fichero y `results/reachable_optimum_sectores.csv`
entran en el mismo commit, la pre-especificación no vale y el análisis debe
reportarse como exploratorio.

Redactado el 2026-12-03, durante la revisión mayor de *Quantum Machine
Intelligence*. Responde a una objeción que comparten tres revisores.

## Por qué existe

La tabla de alcanzabilidad por ventanas (`results/reachability_windows_sectores.csv`)
compara el coste de entrenamiento del circuito con el óptimo del control clásico,
y clasifica cada ventana según si ese óptimo es alcanzable. El manuscrito enviado
concluía de ahí que «lo que separa a los brazos es el alcance, no el
condicionamiento».

Los revisores señalan, con razón, que esa tabla no lo establece. Que el óptimo
del control sea inalcanzable no dice lo cerca que queda el entrenamiento del
circuito de **la mejor cartera que el circuito sí puede representar**. La brecha
observada puede ser toda de representación, toda de búsqueda, o una mezcla. Para
separarlo hace falta el mínimo del coste sobre el conjunto alcanzable, calculado
por una vía que no pase por entrenar el circuito.

## Qué se calcula

Para cada ventana, con media `mu` y covarianza `Sigma` anualizadas:

| símbolo | qué es | cómo se obtiene |
|---|---|---|
| `C*` | coste óptimo sobre todo el símplex | programa convexo (máximo Sharpe homogeneizado) |
| `R*` | coste óptimo sobre el conjunto alcanzable, con el orden alfabético | enumeración de los `2^9 = 512` patrones de signo; en cada uno, un programa cuadrático convexo. `vqaudit/reach_optimum.py` |
| `T_NM` | mejor coste del circuito en 25 reinicios de Nelder–Mead | **ya calculado**, columna `coste_circuito` del CSV existente; no se recalcula |
| `T_aud` | coste de la configuración auditada | 100 pasos de Adam a 0,01 desde `randn`, semillas 42, 0, 1, 2, 3; se reporta la media y cada semilla |

El coste es el negativo del Sharpe dentro de muestra, como en el resto del
trabajo. De ahí salen dos cantidades, ambas no negativas por construcción:

- **brecha de representación** `= R* − C*`. No depende de ningún optimizador.
- **brecha de optimización** `= T − R*`. Depende del optimizador; se calcula para
  `T_NM` y para `T_aud`.

`R*` queda acotado por los dos lados: por abajo porque cada pieza es un programa
convexo y se enumeran todas, y por arriba porque el módulo devuelve los ángulos
que lo realizan y el coste se evalúa con la forma cerrada del circuito en esos
ángulos. La cota inferior vale salvo la tolerancia del solver; no es un
certificado formal.

## El diseño, fijado

| decisión | valor | motivo |
|---|---|---|
| Universo | **sectores**, 9 activos | el único de los dos universos de la tabla donde la enumeración es viable; con 32 activos serían `2^32` programas |
| Ventanas | las **mismas 40** del CSV existente | misma construcción (`ventanas` de `scripts/run_reachability.py`), mismo estimador (covarianza muestral) |
| Orden de los activos | alfabético | el de todo el estudio |
| Solver | CLARABEL; se repite con OSQP y se reporta la diferencia máxima | dos solvers independientes en vez de fiarse de uno |
| Igualdad de costes | **1e-6** | muy por encima de la tolerancia del solver (~1e-8) y dos órdenes por debajo de la brecha mediana ya observada (0,0030) |
| Ventanas sin ningún `mu_i > 0` | se excluyen y se cuenta cuántas | el programa homogeneizado exige Sharpe positivo |

El universo de 32 activos **no se analiza**. No se sustituirá la enumeración por
una heurística: una heurística daría otra cota superior, que es justo lo que ya
tenemos.

## Lo que ya se ha visto, declarado

Este experimento se especifica antes de ejecutarse, pero **no a ciegas**. Las
mismas cuarenta ventanas ya se han analizado, y se conocen `T_NM`, el óptimo del
control por Nelder–Mead y la clasificación (6 alcanzables, 34 no). También se
conoce, del barrido de esfuerzo, que con el presupuesto auditado el mejor coste
del circuito es −0,9010 frente a −0,9397 con diez veces más presupuesto y
−0,9495 del control. Las predicciones de abajo se apoyan en esos datos.

Lo que **no** se ha calculado nunca sobre datos reales es `R*`, ni `C*` por
programa convexo, ni `T_aud` sobre estas ventanas. El código se ha probado solo
con problemas sintéticos (`tests/test_reach_optimum.py`).

## Predicciones, declaradas antes de medir

- **H-A (la búsqueda encuentra el óptimo alcanzable).** `|T_NM − R*| ≤ 1e-6` en
  las 40 ventanas. Es decir: con 25 reinicios de Nelder–Mead, toda la brecha
  frente al control es de representación.
- **H-B (la configuración auditada no lo encuentra).** En la mayoría de las
  ventanas con brecha de representación positiva, la brecha de optimización de
  `T_aud` es **mayor** que la de representación. Es decir: con 100 pasos de Adam,
  lo que más separa al circuito del control es el presupuesto de optimización, no
  el alcance.
- **H-C (el control por Nelder–Mead estaba bien resuelto).** El óptimo del control
  ya guardado coincide con `C*` salvo 1e-6 en las 40 ventanas.

## Qué haría falsa cada una, y qué cambia en el artículo

- **Si H-A se cumple**, la frase «la brecha de la tabla es de representación»
  queda respaldada para esa tabla (mejor de 25 reinicios), con un valor
  calculado y no con una cota. Si **falla** en alguna ventana, en esa ventana hay
  una parte de la brecha que es de búsqueda, se reporta cuánta, y la afirmación
  se rebaja en consecuencia.
- **Si H-B se cumple**, el artículo debe decir que para la configuración que se
  audita la limitación dominante es de optimización, y que la de representación
  es una cota inferior que ningún optimizador elimina pero que aquí es la menor
  de las dos. Eso **contradice** la frase del manuscrito enviado, y es la lectura
  que R2 y R4 sospechaban. Si **falla**, la representación domina también con el
  presupuesto auditado.
- **Si H-C falla**, la clasificación alcanzable/no alcanzable del CSV existente se
  hizo sobre un óptimo mal resuelto en esas ventanas y hay que rehacerla con `C*`.

Los tres desenlaces se reportan. Ninguno se omite por resultar incómodo.

## Análisis secundario, descriptivo

Estabilidad de la clasificación (petición de R4): número de ventanas cuyo óptimo
`C*` es alcanzable con la tolerancia final de `is_reachable` en 1e-12, 1e-9
(la del artículo), 1e-6 y 1e-3. Se reporta la tabla entera. Además, por ventana:
número de activos con peso en `C*` y en `R*`, y distancia L1 entre las dos
carteras.

## Qué NO se hará

- No se añadirán ventanas, universos ni órdenes después de ver los resultados.
- No se cambiará el umbral de igualdad de 1e-6.
- No se sustituirá `T_NM` por una búsqueda más larga si H-A falla: se reporta el
  fallo. Una búsqueda mayor, si se hace, será un análisis posterior etiquetado
  como tal.
- No entra en el registro de configuraciones: no produce ninguna serie de
  retornos comparable con 1/N, solo costes de entrenamiento.

## Cómo se ejecuta

```
python scripts/run_reachable_optimum.py
```

Interprete: el Python 3.10.11 global, con cvxpy 1.7.5 y numpy 2.2.6; el venv del
doctorado no tiene cvxpy. Antes de la ejecucion completa se lanza `--quick`, que
recorre las dos primeras ventanas y no escribe nada, solo para comprobar que el
codigo corre sobre datos reales.

Tiempo estimado: unos 20 segundos por ventana (512 programas con cada solver),
del orden de un cuarto de hora en total. Salida:
`results/reachable_optimum_sectores.csv`, una fila por ventana.
