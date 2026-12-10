"""Count every configuration evaluated in the project.

A study that criticises another for reporting the best of thirty cells without
correction has to count its own. The count is made from the grids declared in
the scripts, not from the result files, so that it also includes what was run
and discarded.

The figure is deliberately **conservative**: every evaluation that produced a
return series comparable with 1/N is counted, even though many of them measure
almost the same thing. That redundancy is not ignored; it is estimated as a
correlation and enters the deflation through the effective number of trials.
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
    # Later than the declaration of the threshold for the broad universe, and
    # therefore noted separately. Adding them RAISES the threshold, never lowers
    # it, so including them can only count against an eventual claim of
    # advantage: it is the safe direction. The tests already published with the
    # earlier threshold remain valid because none of them exceeded it, and with
    # more configurations they would exceed it even less.
    "mecanismo_del_orden": {
        "descripcion": ("3 ordenes construidos + 40 aleatorios + 1/N sobre "
                        "amplio; posterior al umbral declarado"),
        "n": 3 + 40 + 1,
    },
    # The noise sweep is NOT a search for a winning configuration: each level is
    # a prediction declared in advance about the direction of the effect, not a
    # candidate for best result. It is counted all the same, because the ledger
    # criterion is "every evaluation that produced a series comparable with
    # 1/N" and not "every evaluation that aimed to win".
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
    # All 240 arms are counted, not the 40 quantum ones anticipated by the
    # pre-specification. The ledger criterion is "every evaluation that produced
    # a series comparable with 1/N", and the earlier families count their
    # classical arms in the same way. Over-counting raises the threshold, which
    # is the safe direction.
    "barrido_tamano": {
        "descripcion": "8 tamanos x 5 extracciones anidadas x 6 brazos sobre amplio",
        "n": 8 * 5 * 6,
    },
    # STAGE 1 of the effort sweep is NOT counted: its 378 configurations measure
    # TRAINING cost and produce no return series comparable with 1/N. It is
    # model selection, not a family of out-of-sample tests. Stage 2 is counted,
    # since it does run a backtest.
    "esfuerzo_etapa2": {
        "descripcion": "3 brazos afinados x 3 semillas + 1/N sobre sectores",
        "n": 10,
    },
    "ansatz_sectores": {
        "descripcion": ("3 capas x 3 entrelazadores + 2 controles + 2 clasicos "
                        "sobre el universo limpio"),
        "n": 13,
    },
    # Revision R1. The series at 10 bp were recomputed with turnover measured
    # against the drifted portfolio: first as a robustness analysis
    # (`run_revision_checks.py`, 5 universes x 10 arms) and then as the primary
    # measure with the January rebalance charged (`run_realised_turnover.py`,
    # the same 50 arms plus the two samples of the secondary result, 10 arms
    # each). They differ from series already counted only in the cost charged,
    # but each is a return series comparable with 1/N, so all 120 are counted.
    "rotacion_realizada": {
        "descripcion": ("5 universos x 10 brazos a 10 pb con rotacion tras la deriva, "
                        "sin y con arrastre entre anos, + 2 muestras secundarias x 10 "
                        "brazos; revision R1"),
        "n": 5 * 10 * 2 + 2 * 10,
    },
    # Revision R1. The final analysis recomputed with the return within the month
    # of a portfolio that is held and not rebalanced daily
    # (`run_buy_and_hold_robustness.py`). Counted for the same reason.
    "retorno_mantenido": {
        "descripcion": ("5 universos x 10 brazos x 2 niveles de coste con el retorno "
                        "mensual de comprar y mantener; revision R1"),
        "n": 5 * 10 * 2,
    },
    # Revision R1. Each backtest of the finite-shot analysis is one realisation
    # of sampling noise on a configuration already counted, not a candidate for
    # best result. It is counted all the same, as the noise sweeps are.
    "disparos_finitos": {
        "descripcion": ("2 universos x 3 niveles de despolarizacion x 4 niveles de "
                        "disparos x 16 repeticiones; revision R1"),
        "n": 2 * 3 * 4 * 16,
    },
    # Revision R1. The same remark applies to the backtests trained on sampled
    # expectation values.
    "entrenamiento_muestreado": {
        "descripcion": ("2 universos x 2 niveles de despolarizacion x 2 niveles de "
                        "disparos x 16 repeticiones, entrenando con lecturas "
                        "muestreadas; revision R1"),
        "n": 2 * 2 * 2 * 16,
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

    print(f"{'family':28s} {'n':>6s}  description")
    for name, grid in ledger["detalle"].items():
        print(f"{name:28s} {grid['n']:6d}  {grid['descripcion']}")
    print(f"{'TOTAL':28s} {ledger['total']:6d}")
