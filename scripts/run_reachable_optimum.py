"""Decompose the training gap into representation and optimisation.

Pre-specified in PRESPECIFICATION_REACHABLE_OPTIMUM.md. Do not run before that
file is in a commit: its commit is the timestamp.

For each of the forty windows of `results/reachability_windows_sector.csv`
(same construction, same moment estimator) it computes:

  C*  optimal cost over the whole simplex, by a convex program;
  R*  optimal cost over the reachable set, by enumeration of sign patterns and
      a convex program in each (`vqaudit.reach_optimum`);
  T   cost reached by training the circuit: the best of 25 Nelder-Mead restarts
      already stored, and the audited configuration (100 Adam steps at 0.01
      from `randn`) with the five declared seeds.

and from these

  representation gap = R* - C*   (>= 0, does not depend on any optimiser)
  optimisation gap   = T  - R*   (>= 0, depends on the optimiser)

Usage:
    python scripts/run_reachable_optimum.py
    python scripts/run_reachable_optimum.py --quick   # two windows, writes nothing
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_reachability import windows  # noqa: E402

from vqaudit.ansatz import paper_closed_form  # noqa: E402
from vqaudit.data import load  # noqa: E402
from vqaudit.optimise import optimise  # noqa: E402
from vqaudit.reach import feasible_interval  # noqa: E402
from vqaudit.reach_optimum import reachable_optimum, simplex_optimum  # noqa: E402
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings  # noqa: E402

quiet_third_party_warnings()

UNIVERSE = "sector"
N_WINDOWS = 40
SEEDS = (42, 0, 1, 2, 3)
TOLERANCES = (1e-12, 1e-9, 1e-6, 1e-3)
EQUALITY = 1e-6          # two costs are considered equal below this


def _reachable_with(weights: np.ndarray, tol: float) -> bool:
    """`is_reachable` with the classification tolerance as a parameter."""
    lo, hi = feasible_interval(weights)
    return bool(lo <= hi + tol)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="reduced run that writes nothing")
    args = ap.parse_args()
    quick = args.quick

    previous = pd.read_csv(RESULTS_DIR / f"reachability_windows_{UNIVERSE}.csv")
    prices = load(UNIVERSE)
    n = prices.shape[1]
    vs = windows(prices, N_WINDOWS)
    assert len(vs) == len(previous), "the windows do not match those already stored"

    rows = []
    for k, (label, mu, cov) in enumerate(vs):
        assert label == previous.end[k]
        if quick and k >= 2:
            break
        t0 = time.time()
        row = {"window": k, "end": label,
                "control_cost_nm": previous.control_cost[k],
                "circuit_cost_nm": previous.circuit_cost[k]}
        if mu.max() <= 0:
            row["excluded_no_positive_return"] = True
            rows.append(row)
            continue
        row["excluded_no_positive_return"] = False

        simplex = simplex_optimum(mu, cov)
        reachable_opt = reachable_optimum(mu, cov)
        other = reachable_optimum(mu, cov, solver="OSQP")
        row["simplex_cost"] = simplex.cost
        row["reachable_cost"] = reachable_opt.cost
        row["reachable_cost_osqp"] = other.cost
        row["feasible_pieces"] = reachable_opt.feasible_pieces
        row["pattern"] = "".join("+" if s > 0 else "-" for s in reachable_opt.pattern)
        row["assets_in_reachable_optimum"] = int((reachable_opt.weights > 1e-6).sum())
        row["assets_in_simplex_optimum"] = int((simplex.weights > 1e-6).sum())
        row["l1_between_optima"] = float(np.abs(reachable_opt.weights - simplex.weights).sum())

        audited = [optimise(paper_closed_form, n, mu, cov, budget=100,
                              stepsize=0.01, seed=s).final_cost for s in SEEDS]
        for s, c in zip(SEEDS, audited):
            row[f"audited_cost_s{s}"] = c

        row["representation_gap"] = reachable_opt.cost - simplex.cost
        row["search_gap_nm"] = previous.circuit_cost[k] - reachable_opt.cost
        row["audited_optimisation_gap"] = float(np.mean(audited)) - reachable_opt.cost
        for tol in TOLERANCES:
            row[f"reachable_tol_{tol:g}"] = _reachable_with(simplex.weights, tol)
        rows.append(row)
        print(f"  window {k:2d} {label}  repr {row['representation_gap']:+.6f}"
              f"  NM search {row['search_gap_nm']:+.2e}"
              f"  audited optim {row['audited_optimisation_gap']:+.6f}"
              f"  ({time.time() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    output = RESULTS_DIR / f"reachable_optimum_{UNIVERSE}.csv"
    if quick:
        print("--quick mode: no file is written")
        return
    df.to_csv(output, index=False)
    ok = df[~df.excluded_no_positive_return]

    print()
    print(f"written {output}; windows analysed {len(ok)} of {len(df)}")
    print("H-A  the search finds the reachable optimum (|T_NM - R*| <= 1e-6):",
          int((ok.search_gap_nm.abs() <= EQUALITY).sum()), "of", len(ok),
          " max", float(ok.search_gap_nm.abs().max()))
    outside = ok[ok.representation_gap > EQUALITY]
    print("H-B  with the audited configuration, optimisation > representation:",
          int((outside.audited_optimisation_gap > outside.representation_gap).sum()),
          "of", len(outside), "windows with a positive representation gap")
    print("     medians: representation", float(ok.representation_gap.median()),
          " audited optimisation", float(ok.audited_optimisation_gap.median()))
    print("     agreement between solvers, max:",
          float((ok.reachable_cost - ok.reachable_cost_osqp).abs().max()))
    print("     bounds respected (R* >= C*, T >= R*):",
          bool((ok.representation_gap >= -EQUALITY).all()),
          bool((ok.search_gap_nm >= -EQUALITY).all()))
    for tol in TOLERANCES:
        print(f"     reachable with tolerance {tol:g}:", int(ok[f"reachable_tol_{tol:g}"].sum()))


if __name__ == "__main__":
    main()
