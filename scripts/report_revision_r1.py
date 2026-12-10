"""Figures added in revision R1 (rate table of the effort sweep, per-draw
correlations of the size sweep, deflated threshold, Jacobian at pi/2). It only
reads results/; it launches no experiment.

Usage: python scripts/report_revision_r1.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from scipy import stats

from vqaudit.deflation import critical_z, effective_trials

R = 'results/'
print('== deflation')
for n in (1040, 1313, 1917, 2045):
    print(n, 'critical 5%%: %.4f' % critical_z(n, 0.2721, 0.05), 'indep. equiv.: %.1f' % effective_trials(n, 0.2721))

print('== effort sweep: distribution of the 126 configurations by arm')
e = pd.read_csv(R + 'effort_sweep_sectores.csv')
best_ctrl = e[e.brazo != 'vqc_L1_chain'].coste_medio.min()
print('best control', best_ctrl)
for arm, g in e.groupby('brazo'):
    c = g.coste_medio
    q = c.quantile([0.25, 0.5, 0.75]).round(4).tolist()
    print(arm, len(g), 'best %.4f' % c.min(), 'quartiles', q, 'worst %.4f' % c.max(),
          '| within <=0.001 of the best control: %d' % (c <= best_ctrl + 1e-3).sum(),
          '| within <=0.01: %d' % (c <= best_ctrl + 1e-2).sum(),
          '| within <=0.05: %d' % (c <= best_ctrl + 5e-2).sum())
print('circuit by initialisation (n, median, within <=0.01):')
for k, g in e[e.brazo == 'vqc_L1_chain'].groupby('inicializacion'):
    print('  ', k, len(g), round(g.coste_medio.median(), 4), (g.coste_medio <= best_ctrl + 1e-2).sum())
for arm in ('control_coseno', 'control_tanh'):
    print(arm, 'by initialisation:')
    for k, g in e[e.brazo == arm].groupby('inicializacion'):
        print('  ', k, len(g), round(g.coste_medio.median(), 4), (g.coste_medio <= best_ctrl + 1e-2).sum())

print('== size sweep')
s = pd.read_csv(R + 'size_sweep_amplio.csv')
print(s.brazo.unique(), s.extraccion.unique(), sorted(s.n.unique()))
piv = s.pivot_table(index=['extraccion', 'n'], columns='brazo', values='sharpe_agregado')
frac = s[s.brazo == 'vqa'].set_index(['extraccion', 'n']).fraccion_equiponderada
clas = [c for c in piv.columns if c not in ('vqa', 'equal_weight')]
piv['best'] = piv[clas].max(axis=1)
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
for d in sorted(s.extraccion.unique()):
    p = piv.loc[d]
    f = frac.loc[d]
    print('  ', d, round(stats.spearmanr(p.index, f.loc[p.index])[0], 3),
          round(stats.spearmanr(p.index, p.vqa - p.min_variance)[0], 3),
          int((p.vqa > p.min_variance).sum()), int((p.vqa > p.equal_weight).sum()))
print('cells (40): vqa>mv', int((piv.vqa > piv.min_variance).sum()), ' vqa>1n', int((piv.vqa > piv.equal_weight).sum()))

print('== power')
print(pd.read_csv(R + 'power_analysis.csv').round(4).to_string())

print('== Jacobian at pi/2')
n = 5
th = np.full(n, np.pi / 2)
def z(t): return np.cumprod(np.cos(t))
def w(t):
    r = (1 - z(t)) / 2
    return r / r.sum()
h = 1e-6
Jz = np.array([(z(th + h * np.eye(n)[j]) - z(th - h * np.eye(n)[j])) / (2 * h) for j in range(n)]).T
Jw = np.array([(w(th + h * np.eye(n)[j]) - w(th - h * np.eye(n)[j])) / (2 * h) for j in range(n)]).T
print('dz/dtheta\n', Jz.round(6))
print('dw/dtheta\n', Jw.round(6), ' expected column 1:', (n - 1) / n**2, -1 / n**2)


# ---------------------------------------------------------------------------
# Optimum over the reachable set (PRESPECIFICATION_REACHABLE_OPTIMUM.md)
# ---------------------------------------------------------------------------
def optimo_alcanzable():
    import pandas as pd
    d = pd.read_csv(RAIZ_R1 / 'results' / 'reachable_optimum_sectores.csv')
    print()
    print('REACHABLE OPTIMUM, sectores,', len(d), 'windows; excluded',
          int(d.excluida_sin_retorno_positivo.sum()))
    rep, nm, aud = d.brecha_representacion, d.brecha_busqueda_nm, d.brecha_optimizacion_auditada
    pos = d[rep > 1e-6]
    print('  H-C max |control NM - C*|: %.2e' % (d.coste_control_nm - d.coste_simplex).abs().max())
    print('  representation: <=1e-6 in %d (max abs %.2e); >1e-6 in %d: median %.4f min %.2e max %.4f'
          % ((rep <= 1e-6).sum(), rep[rep <= 1e-6].abs().max(), len(pos),
             pos.brecha_representacion.median(), pos.brecha_representacion.min(),
             pos.brecha_representacion.max()))
    ok = nm.abs() <= 1e-6
    print('  H-A NM search: <=1e-6 in %d (max abs %.2e); failing:' % (ok.sum(), nm[ok].abs().max()))
    for _, f in d[~ok].iterrows():
        print('     %s  search %.4f  representation %.4f' % (f.fin, f.brecha_busqueda_nm, f.brecha_representacion))
    print('  H-B audited > representation in %d of %d' %
          ((pos.brecha_optimizacion_auditada > pos.brecha_representacion).sum(), len(pos)))
    print('     audited (mean of 5 seeds): median %.4f min %.4f max %.4f' % (aud.median(), aud.min(), aud.max()))
    r = pos.brecha_optimizacion_auditada / pos.brecha_representacion
    print('     ratio audited/representation: median %.1f min %.1f' % (r.median(), r.min()))
    sem = d[[c for c in d.columns if c.startswith('coste_auditado')]]
    print('     per seed, T - R* minimum %.4f; range across seeds, median %.4f'
          % (sem.sub(d.coste_alcanzable, axis=0).min().min(), (sem.max(axis=1) - sem.min(axis=1)).median()))
    print('  agreement between solvers, max %.2e' % (d.coste_alcanzable - d.coste_alcanzable_osqp).abs().max())
    print('  classification of C* by tolerance:',
          {c.replace('alcanzable_tol_', ''): int(d[c].sum()) for c in d.columns if c.startswith('alcanzable_tol')})
    print('  assets in C* / R*, median: %.0f / %.0f; L1 between both, median %.3f'
          % (d.activos_en_optimo_simplex.median(), d.activos_en_optimo_alcanzable.median(), d.l1_entre_optimos.median()))


if __name__ == '__main__':
    from pathlib import Path
    RAIZ_R1 = Path(__file__).resolve().parent.parent
    optimo_alcanzable()
