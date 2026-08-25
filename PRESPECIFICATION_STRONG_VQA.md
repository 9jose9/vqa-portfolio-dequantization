# Pre-especificación del VQA fuerte

**Congelado antes de ejecutar el experimento.** El commit que introduce este
fichero es su marca temporal. Los umbrales de abajo se calcularon con
`scripts/declare_threshold.py` usando únicamente series ya existentes, y están
en `results/threshold_declaration.json`.

## Por qué existe

Un revisor razonable preguntará si la construcción falla porque está mal
configurada. Este experimento responde: se corrigen las cuatro debilidades que
el propio análisis identificó y se contrasta el resultado contra un umbral
declarado de antemano.

Es **una sola configuración**, no una búsqueda. Buscar hasta encontrar una que
gane es exactamente lo que este trabajo denuncia, y hacerlo aquí lo invalidaría.

## La estrategia, fijada

| Corrección | Valor | Motivo, declarado antes de medir |
|---|---|---|
| Invariancia al orden | promedio sobre **64** órdenes aleatorios | El VQA estándar tiene error L1 de 0,7032 sobre un máximo de 1,78. Con 64 órdenes baja a 0,0784, un 89% menos |
| Presupuesto | **400** pasos de Adam | El barrido muestra saturación del coste hacia 400; los 100 habituales quedan cortos |
| Covarianza | **Ledoit-Wolf** | La construcción estándar da shrinkage al brazo clásico y covarianza cruda al cuántico. Es un confundido que perjudica al cuántico |
| Reinicios | **2** por orden, elegidos por coste **de entrenamiento** | Optimización legítima. Seleccionar por resultado fuera de muestra sería el error que el trabajo denuncia |

Todo lo demás es idéntico al resto del estudio: rebalanceo mensual, ventana de
cinco años, composición geométrica dentro del mes.

## Dónde se evalúa

**Universo sectorial**, los nueve SPDR, **2004–2024**, **252 meses**. Se elige
este y no los del artículo por una razón declarada: no tiene sesgo de
supervivencia y triplica la muestra. Evaluar la mejor versión del método sobre
el universo que contiene a NVDA no probaría nada.

## Métrica primaria y umbral

**Diferencia de Sharpe frente a 1/N, estadístico de Ledoit-Wolf (2008).**

| | valor |
|---|--:|
| Correlación media entre configuraciones | 0,6074 |
| Configuraciones contabilizadas | **725** |
| Equivalente independiente | 23,5 |
| Umbral sin deflactar (5%) | z = 1,6449 |
| **Umbral deflactado (5%)** | **z = 3,3104** |

El VQA fuerte cuenta como victoria **si y solo si su estadístico supera 3,3104**.

Se usa el recuento completo del proyecto y no solo el de esta comparación porque
el diseño del VQA fuerte está informado por todo lo explorado antes. Fingir que
es una prueba aislada subestimaría la búsqueda.

## Qué se reporta pase lo que pase

1. El estadístico observado y si supera el umbral.
2. La comparación contra los cinco competidores clásicos, no solo contra 1/N.
3. El error de invariancia al orden que **queda** tras promediar, porque 64
   órdenes no son n!.
4. El coste computacional frente a los competidores clásicos.

## Qué haría falso el resultado principal del trabajo

Si el VQA fuerte supera 3,3104 sobre el universo limpio, entonces la
construcción **sí** aporta algo una vez bien configurada, y la conclusión del
artículo pasaría de «no aporta» a «no aporta tal como se usa en la literatura,
pero sí corregida así». Sería un resultado mejor y se reportaría como tal.

Se declara además que el argumento estructural —la identidad en forma cerrada y
el argumento del símplex— **no depende de este experimento**. Un VQA fuerte que
ganase seguiría sin tener ventaja de expresividad: seguiría siendo una
reparametrización del símplex. Lo que cambiaría es si esa reparametrización
concreta es un sesgo inductivo útil.

## Qué NO se hará

- No se probarán otros valores de las cuatro correcciones. Están fijados arriba.
- No se cambiará el universo si el resultado no gusta.
- No se cambiará la métrica primaria ni el umbral después de mirar.
- Si el resultado queda entre 1,6449 y 3,3104 se reportará exactamente así:
  significativo sin corregir, no significativo tras contabilizar la búsqueda.
