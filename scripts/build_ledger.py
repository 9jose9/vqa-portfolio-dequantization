"""Count every configuration evaluated in the project.

A study that reports the best of many configurations has to say how many it
tried. The count is made from the grids of the
experiments, which are transcribed in `GRIDS` below, and not from the result
files, so that it also includes what was run and discarded.

The criterion is **conservative**: an evaluation that produced a return series
comparable with 1/N is counted (`REPRODUCE.md` lists the few that the
transcribed grids miss and those they count in excess), even though many of them measure
almost the same thing. That redundancy is not ignored; it is estimated as a
correlation and enters the deflation through the effective number of trials.
"""
from __future__ import annotations

import argparse
import json

from vqaudit.paths import RESULTS_DIR

GRIDS = {
    "backtest": {
        "description": "4 universes x 10 arms x 2 cost levels x 2 ranges of years",
        "n": 4 * 10 * 2 * 2,
    },
    "exploratory_permutation": {
        "description": "30 permutations x 3 universes",
        "n": 30 * 3,
    },
    "permutation_test": {
        "description": "200 permutations x 2 universes",
        "n": 200 * 2,
    },
    "budget": {
        "description": "5 budgets x 3 universes",
        "n": 5 * 3,
    },
    "noise_control": {
        "description": "16 noise realisations x 3 universes",
        "n": 16 * 3,
    },
    "ansatz": {
        "description": "3 layers x 3 entanglers + 2 classical controls",
        "n": 3 * 3 + 2,
    },
    "vqa_strong": {
        "description": "1 pre-specified configuration x 2 universes",
        "n": 2,
    },
    "broad_universe": {
        "description": ("32 assets: 10 arms x 2 costs, 5 budgets, "
                        "16 noise realisations, 200 permutations"),
        "n": 10 * 2 + 5 + 16 + 200,
    },
    # Later than the declaration of the threshold for the broad universe, and
    # therefore noted separately. Adding them RAISES the threshold, never lowers
    # it, so including them can only count against an eventual claim of
    # advantage: it is the safe direction. The tests already published with the
    # earlier threshold remain valid because none of them exceeded it, and with
    # more configurations they would exceed it even less.
    "ordering_mechanism": {
        "description": ("3 constructed orders + 40 random + 1/N on the 32-asset "
                        "universe; later than the declared threshold"),
        "n": 3 + 40 + 1,
    },
    # The noise sweep is NOT a search for a winning configuration: each level is
    # a prediction declared in advance about the direction of the effect, not a
    # candidate for best result. It is counted all the same, because the ledger
    # criterion is "every evaluation that produced a series comparable with
    # 1/N" and not "every evaluation that aimed to win".
    "hardware_noise": {
        "description": "8 depolarising levels x 2 universes",
        "n": 8 * 2,
    },
    "positional_mechanism": {
        "description": "11 positions of the IWM/QQQ/SPY block on the 32-asset universe",
        "n": 11,
    },
    "h1_seeds": {
        "description": "3 arms x 5 seeds on the sector universe, minus the 3 already counted in the sweep",
        "n": 12,
    },
    # All 240 arms are counted, not the 40 quantum ones anticipated by the
    # pre-specification. The ledger criterion is "every evaluation that produced
    # a series comparable with 1/N", and the earlier families count their
    # classical arms in the same way. Over-counting raises the threshold, which
    # is the safe direction.
    "size_sweep": {
        "description": "8 sizes x 5 nested draws x 6 arms on the 32-asset universe",
        "n": 8 * 5 * 6,
    },
    # STAGE 1 of the effort sweep is NOT counted: its 378 configurations measure
    # TRAINING cost and produce no return series comparable with 1/N. It is
    # model selection, not a family of out-of-sample tests. Stage 2 is counted,
    # since it does run a backtest.
    "effort_stage2": {
        "description": "3 tuned arms x 3 seeds + 1/N on the sector universe",
        "n": 10,
    },
    "ansatz_sector": {
        "description": ("3 layers x 3 entanglers + 2 controls + 2 classical arms "
                        "on the sector universe"),
        "n": 13,
    },
    # Added after the first submission.
    # The series at 10 bp were recomputed with turnover measured
    # against the drifted portfolio: first as a robustness analysis
    # (`run_block_deflation_and_drift.py`, 5 universes x 10 arms) and then as the
    # primary
    # measure with the January rebalance charged (`run_realised_turnover.py`,
    # the same 50 arms plus the two samples of the secondary result, 10 arms
    # each). They differ from series already counted only in the cost charged,
    # but each is a return series comparable with 1/N, so all 120 are counted.
    "realised_turnover": {
        "description": ("5 universes x 10 arms at 10 bp with turnover after drift, "
                        "without and with carry-over between years, + 2 secondary "
                        "samples x 10 arms"),
        "n": 5 * 10 * 2 + 2 * 10,
    },
    # Added after the first submission.
    # The final analysis recomputed with the return within the month
    # of a portfolio that is held and not rebalanced daily
    # (`run_buy_and_hold_robustness.py`). Counted for the same reason.
    "held_return": {
        "description": ("5 universes x 10 arms x 2 cost levels with the buy-and-hold "
                        "return within the month"),
        "n": 5 * 10 * 2,
    },
    # Added after the first submission.
    # Each backtest of the finite-shot analysis is one realisation
    # of sampling noise on a configuration already counted, not a candidate for
    # best result. It is counted all the same, as the noise sweeps are.
    "finite_shots": {
        "description": ("2 universes x 3 depolarising levels x 4 shot levels "
                        "x 16 repetitions"),
        "n": 2 * 3 * 4 * 16,
    },
    # Added after the first submission.
    # The same remark applies to the
    # backtests trained on sampled expectation values.
    "sampled_training": {
        "description": ("2 universes x 2 depolarising levels x 2 shot levels "
                        "x 16 repetitions, training on sampled readouts"),
        "n": 2 * 2 * 2 * 16,
    },
    # Added after the first submission.
    # The final analysis with the portfolio bought one trading day later
    # (`run_execution_delay.py`). Counted for the same reason as `held_return`.
    "execution_delay": {
        "description": ("5 universes x 10 arms x 2 cost levels with the portfolio "
                        "bought one trading day later"),
        "n": 5 * 10 * 2,
    },
}


def build() -> dict:
    total = sum(g["n"] for g in GRIDS.values())
    return {
        "total": total,
        "detail": GRIDS,
        "note": (
            "Conservative count of the configurations evaluated on the same "
            "months. The redundancy among them is not discounted here: it is "
            "estimated as a mean correlation and enters the deflation through "
            "the effective number of trials."
        ),
    }


def main() -> None:
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    ledger = build()
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "configuration_ledger.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'family':28s} {'n':>6s}  description")
    for name, grid in ledger["detail"].items():
        print(f"{name:28s} {grid['n']:6d}  {grid['description']}")
    print(f"{'TOTAL':28s} {ledger['total']:6d}")


if __name__ == "__main__":
    main()
