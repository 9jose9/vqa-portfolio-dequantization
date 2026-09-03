"""Cuenta cada configuracion evaluada en el proyecto.

Un trabajo que critica a otro por narrar la mejor de treinta celdas sin corregir
tiene que contar las suyas. El recuento se hace desde las rejillas declaradas en
los guiones, no desde los ficheros de resultados, para que incluya tambien lo que
se ejecuto y se descarto.

La cifra es deliberadamente **conservadora**: se cuenta toda evaluacion que
produjo una serie de retornos comparable con 1/N, aunque muchas de ellas midan
casi lo mismo. Esa redundancia no se ignora, se estima como correlacion y entra
en la deflacion a traves del numero efectivo de pruebas.
"""
from __future__ import annotations

import json
from pathlib import Path

GRIDS = {
    "backtest": {
        "descripcion": "4 universos x 10 brazos x 2 niveles de coste x 2 rangos de anos",
        "n": 4 * 10 * 2 * 2,
    },
    "permutacion_exploratoria": {
        "descripcion": "30 permutaciones x 3 universos",
        "n": 30 * 3,
    },
    "permutacion_contraste": {
        "descripcion": "200 permutaciones x 2 universos",
        "n": 200 * 2,
    },
    "presupuesto": {
        "descripcion": "5 presupuestos x 3 universos",
        "n": 5 * 3,
    },
    "ruido_control": {
        "descripcion": "16 realizaciones de ruido x 3 universos",
        "n": 16 * 3,
    },
    "ansatz": {
        "descripcion": "3 capas x 3 entrelazadores + 2 controles clasicos",
        "n": 3 * 3 + 2,
    },
    "vqa_fuerte": {
        "descripcion": "1 configuracion pre-especificada x 2 universos",
        "n": 2,
    },
    "universo_amplio": {
        "descripcion": ("32 activos: 10 brazos x 2 costes, 5 presupuestos, "
                        "16 ruidos, 200 permutaciones"),
        "n": 10 * 2 + 5 + 16 + 200,
    },
    # Posterior a la declaracion del umbral de amplio, y por eso se anota aparte.
    # Anadirlas SUBE el umbral, nunca lo baja, de modo que incluirlas solo puede
    # perjudicar a una eventual afirmacion de ventaja: es la direccion segura.
    # Los contrastes ya publicados con el umbral anterior siguen siendo validos
    # porque ninguno lo superaba, y con mas configuraciones lo superarian menos.
    "mecanismo_del_orden": {
        "descripcion": ("3 ordenes construidos + 40 aleatorios + 1/N sobre "
                        "amplio; posterior al umbral declarado"),
        "n": 3 + 40 + 1,
    },
    # El barrido de ruido NO es una busqueda de configuracion ganadora: cada
    # nivel es una prediccion declarada de antemano sobre la direccion del
    # efecto, no un candidato a mejor resultado. Se cuenta igualmente, porque el
    # criterio del registro es "toda evaluacion que produjo una serie comparable
    # con 1/N" y no "toda evaluacion que aspiraba a ganar".
    "ruido_hardware": {
        "descripcion": "8 niveles de despolarizacion x 2 universos",
        "n": 8 * 2,
    },
    "mecanismo_posicional": {
        "descripcion": "11 posiciones del bloque IWM/QQQ/SPY sobre amplio",
        "n": 11,
    },
    "h1_semillas": {
        "descripcion": "3 brazos x 5 semillas sobre sectores, menos las 3 ya contadas en el barrido",
        "n": 12,
    },
    # Se cuentan los 240 brazos y no los 40 cuanticos que anticipo la
    # pre-especificacion. El criterio del registro es "toda evaluacion que
    # produjo una serie comparable con 1/N", y las familias anteriores cuentan
    # asi sus brazos clasicos. Contar de mas sube el umbral, que es la direccion
    # segura.
    "barrido_tamano": {
        "descripcion": "8 tamanos x 5 extracciones anidadas x 6 brazos sobre amplio",
        "n": 8 * 5 * 6,
    },
    # La ETAPA 1 del barrido de esfuerzo NO entra: sus 378 configuraciones miden
    # coste de ENTRENAMIENTO y no producen ninguna serie de retornos comparable
    # con 1/N. Es seleccion de modelo, no una familia de contrastes fuera de
    # muestra. Entra la etapa 2, que si hace backtest.
    "esfuerzo_etapa2": {
        "descripcion": "3 brazos afinados x 3 semillas + 1/N sobre sectores",
        "n": 10,
    },
    "ansatz_sectores": {
        "descripcion": ("3 capas x 3 entrelazadores + 2 controles + 2 clasicos "
                        "sobre el universo limpio"),
        "n": 13,
    },
}


def build() -> dict:
    total = sum(g["n"] for g in GRIDS.values())
    return {
        "total": total,
        "detalle": GRIDS,
        "nota": (
            "Recuento conservador de configuraciones evaluadas sobre los mismos "
            "meses. La redundancia entre ellas no se descuenta aqui: se estima "
            "como correlacion media y entra en la deflacion via el numero "
            "efectivo de pruebas."
        ),
    }


if __name__ == "__main__":
    ledger = build()
    Path("results").mkdir(exist_ok=True)
    Path("results/configuration_ledger.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'familia':28s} {'n':>6s}  descripcion")
    for name, grid in ledger["detalle"].items():
        print(f"{name:28s} {grid['n']:6d}  {grid['descripcion']}")
    print(f"{'TOTAL':28s} {ledger['total']:6d}")
