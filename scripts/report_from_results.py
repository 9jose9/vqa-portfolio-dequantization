"""Figures quoted in the article that no table of results/ holds directly: the
rate table of the effort sweep, the per-draw correlations of the size sweep, the
deflated threshold, the Jacobian at pi/2 and the summary of the optimum over the
reachable set. It only reads results/; it launches no experiment and writes
nothing.

Usage: python scripts/report_from_results.py
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from vqaudit.deflation import critical_z, effective_trials
from vqaudit.paths import RESULTS_DIR

R = RESULTS_DIR


def z(t):
    return np.cumprod(np.cos(t))


def w(t):
    r = (1 - z(t)) / 2
    return r / r.sum()


def report():
    rho = json.loads((R / 'block_deflation_2145.json').read_text())['mean_correlation']
    print('== deflation, mean correlation %.4f' % rho)
    for n in (1040, 1313, 1917, 2045, 2145):
        print(n, 'critical 5%%: %.4f' % critical_z(n, rho, 0.05), 'indep. equiv.: %.1f' % effective_trials(n, rho))

    print('== effort sweep: distribution of the 126 configurations by arm')
    e = pd.read_csv(R / 'effort_sweep_sector.csv')
    best_ctrl = e[e.arm != 'vqc_L1_chain'].mean_cost.min()
    print('best control', best_ctrl)
    for arm, g in e.groupby('arm'):
        c = g.mean_cost
        q = c.quantile([0.25, 0.5, 0.75]).round(4).tolist()
        print(arm, len(g), 'best %.4f' % c.min(), 'quartiles', q, 'worst %.4f' % c.max(),
              '| within <=0.001 of the best control: %d' % (c <= best_ctrl + 1e-3).sum(),
              '| within <=0.01: %d' % (c <= best_ctrl + 1e-2).sum(),
              '| within <=0.05: %d' % (c <= best_ctrl + 5e-2).sum())
    print('circuit by initialisation (n, median, within <=0.01):')
    for k, g in e[e.arm == 'vqc_L1_chain'].groupby('initialisation'):
        print('  ', k, len(g), round(g.mean_cost.median(), 4), (g.mean_cost <= best_ctrl + 1e-2).sum())
    for arm in ('control_cosine', 'control_tanh'):
        print(arm, 'by initialisation:')
        for k, g in e[e.arm == arm].groupby('initialisation'):
            print('  ', k, len(g), round(g.mean_cost.median(), 4), (g.mean_cost <= best_ctrl + 1e-2).sum())

    print('== size sweep')
    s = pd.read_csv(R / 'size_sweep_broad.csv')
    print(s.arm.unique(), s.draw.unique(), sorted(s.n.unique()))
    piv = s.pivot_table(index=['draw', 'n'], columns='arm', values='aggregate_sharpe')
    frac = s[s.arm == 'vqa'].set_index(['draw', 'n']).equal_weight_share
    classical = [c for c in piv.columns if c not in ('vqa', 'equal_weight')]
    piv['best'] = piv[classical].max(axis=1)
    m = piv.groupby('n').mean()
    out = pd.DataFrame({'frac': frac.groupby('n').mean(), 'vqa': m.vqa, 'minvar': m.min_variance,
                        'best': m.best, '1n': m.equal_weight,
                        'vqa-mv': m.vqa - m.min_variance, 'vqa-best': m.vqa - m.best,
                        'vqa-1n': m.vqa - m.equal_weight})
    print(out.round(3).to_string())
    ns = out.index.to_numpy()
    print('Spearman of means: frac', stats.spearmanr(ns, out.frac)[0], ' vqa-mv', stats.spearmanr(ns, out['vqa-mv'])[0],
          ' vqa-best', stats.spearmanr(ns, out['vqa-best'])[0])
    print('per draw: rho(frac,n), rho(vqa-mv,n), n with vqa>mv, n with vqa>1n')
    for d in sorted(s.draw.unique()):
        p = piv.loc[d]
        f = frac.loc[d]
        print('  ', d, round(stats.spearmanr(p.index, f.loc[p.index])[0], 3),
              round(stats.spearmanr(p.index, p.vqa - p.min_variance)[0], 3),
              int((p.vqa > p.min_variance).sum()), int((p.vqa > p.equal_weight).sum()))
    print('cells (40): vqa>mv', int((piv.vqa > piv.min_variance).sum()), ' vqa>1n', int((piv.vqa > piv.equal_weight).sum()))

    print('== power')
    print(pd.read_csv(R / 'power_analysis.csv').round(4).to_string())

    print('== Jacobian at pi/2')
    n = 5
    th = np.full(n, np.pi / 2)
    h = 1e-6
    Jz = np.array([(z(th + h * np.eye(n)[j]) - z(th - h * np.eye(n)[j])) / (2 * h) for j in range(n)]).T
    Jw = np.array([(w(th + h * np.eye(n)[j]) - w(th - h * np.eye(n)[j])) / (2 * h) for j in range(n)]).T
    print('dz/dtheta\n', Jz.round(6))
    print('dw/dtheta\n', Jw.round(6), ' expected column 1:', (n - 1) / n**2, -1 / n**2)


# ---------------------------------------------------------------------------
# Optimum over the reachable set (PRESPECIFICATION_REACHABLE_OPTIMUM.md)
# ---------------------------------------------------------------------------
def reachable_optimum():
    d = pd.read_csv(RESULTS_DIR / 'reachable_optimum_sector.csv')
    print()
    print('REACHABLE OPTIMUM, sector,', len(d), 'windows; excluded',
          int(d.excluded_no_positive_return.sum()))
    rep, nm, aud = d.representation_gap, d.search_gap_nm, d.audited_optimisation_gap
    pos = d[rep > 1e-6]
    print('  H-C max |control NM - C*|: %.2e' % (d.control_cost_nm - d.simplex_cost).abs().max())
    print('  representation: <=1e-6 in %d (max abs %.2e); >1e-6 in %d: median %.4f min %.2e max %.4f'
          % ((rep <= 1e-6).sum(), rep[rep <= 1e-6].abs().max(), len(pos),
             pos.representation_gap.median(), pos.representation_gap.min(),
             pos.representation_gap.max()))
    ok = nm.abs() <= 1e-6
    print('  H-A NM search: <=1e-6 in %d (max abs %.2e); failing:' % (ok.sum(), nm[ok].abs().max()))
    for _, f in d[~ok].iterrows():
        print('     %s  search %.4f  representation %.4f' % (f.end, f.search_gap_nm, f.representation_gap))
    print('  H-B audited > representation in %d of %d' %
          ((pos.audited_optimisation_gap > pos.representation_gap).sum(), len(pos)))
    print('     audited (mean of 5 seeds): median %.4f min %.4f max %.4f' % (aud.median(), aud.min(), aud.max()))
    r = pos.audited_optimisation_gap / pos.representation_gap
    print('     ratio audited/representation: median %.1f min %.1f' % (r.median(), r.min()))
    sem = d[[c for c in d.columns if c.startswith('audited_cost')]]
    print('     per seed, T - R* minimum %.4f; range across seeds, median %.4f'
          % (sem.sub(d.reachable_cost, axis=0).min().min(), (sem.max(axis=1) - sem.min(axis=1)).median()))
    print('  agreement between solvers, max %.2e' % (d.reachable_cost - d.reachable_cost_osqp).abs().max())
    print('  classification of C* by tolerance:',
          {c.replace('reachable_tol_', ''): int(d[c].sum()) for c in d.columns if c.startswith('reachable_tol')})
    print('  assets in C* / R*, median: %.0f / %.0f; L1 between both, median %.3f'
          % (d.assets_in_simplex_optimum.median(), d.assets_in_reachable_optimum.median(), d.l1_between_optima.median()))


def main():
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    report()
    reachable_optimum()


if __name__ == '__main__':
    main()
