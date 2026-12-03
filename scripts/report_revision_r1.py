"""Cifras anadidas en la revision R1 (tabla de tasas del barrido de esfuerzo,
correlaciones por extraccion del barrido de tamano, umbral deflactado, jacobiano
en pi/2). Solo lee results/; no lanza ningun experimento.

Uso: python scripts/report_revision_r1.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from scipy import stats

from vqaudit.deflation import critical_z, effective_trials

R = 'results/'
print('== deflacion')
for n in (1040, 1313):
    print(n, 'critico 5%%: %.4f' % critical_z(n, 0.2721, 0.05), 'equiv indep: %.1f' % effective_trials(n, 0.2721))

print('== barrido de esfuerzo: distribucion de las 126 configuraciones por brazo')
e = pd.read_csv(R + 'effort_sweep_sectores.csv')
best_ctrl = e[e.brazo != 'vqc_L1_chain'].coste_medio.min()
print('mejor control', best_ctrl)
for arm, g in e.groupby('brazo'):
    c = g.coste_medio
    q = c.quantile([0.25, 0.5, 0.75]).round(4).tolist()
    print(arm, len(g), 'mejor %.4f' % c.min(), 'cuartiles', q, 'peor %.4f' % c.max(),
          '| a <=0.001 del mejor control: %d' % (c <= best_ctrl + 1e-3).sum(),
          '| a <=0.01: %d' % (c <= best_ctrl + 1e-2).sum(),
          '| a <=0.05: %d' % (c <= best_ctrl + 5e-2).sum())
print('circuito por inicializacion (n, mediana, a<=0.01):')
for k, g in e[e.brazo == 'vqc_L1_chain'].groupby('inicializacion'):
    print('  ', k, len(g), round(g.coste_medio.median(), 4), (g.coste_medio <= best_ctrl + 1e-2).sum())
for arm in ('control_coseno', 'control_tanh'):
    print(arm, 'por inicializacion:')
    for k, g in e[e.brazo == arm].groupby('inicializacion'):
        print('  ', k, len(g), round(g.coste_medio.median(), 4), (g.coste_medio <= best_ctrl + 1e-2).sum())

print('== barrido de tamano')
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
print('Spearman medias: frac', stats.spearmanr(ns, out.frac)[0], ' vqa-mv', stats.spearmanr(ns, out['vqa-mv'])[0],
      ' vqa-best', stats.spearmanr(ns, out['vqa-best'])[0])
print('por extraccion: rho(frac,n), rho(vqa-mv,n), n con vqa>mv, n con vqa>1n')
for d in sorted(s.extraccion.unique()):
    p = piv.loc[d]
    f = frac.loc[d]
    print('  ', d, round(stats.spearmanr(p.index, f.loc[p.index])[0], 3),
          round(stats.spearmanr(p.index, p.vqa - p.min_variance)[0], 3),
          int((p.vqa > p.min_variance).sum()), int((p.vqa > p.equal_weight).sum()))
print('celdas (40): vqa>mv', int((piv.vqa > piv.min_variance).sum()), ' vqa>1n', int((piv.vqa > piv.equal_weight).sum()))

print('== potencia')
print(pd.read_csv(R + 'power_analysis.csv').round(4).to_string())

print('== jacobiano en pi/2')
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
print('dw/dtheta\n', Jw.round(6), ' esperado columna 1:', (n - 1) / n**2, -1 / n**2)


# ---------------------------------------------------------------------------
# Optimo sobre el conjunto alcanzable (PRESPECIFICATION_REACHABLE_OPTIMUM.md)
# ---------------------------------------------------------------------------
def optimo_alcanzable():
    import pandas as pd
    d = pd.read_csv(RAIZ_R1 / 'results' / 'reachable_optimum_sectores.csv')
    print()
    print('OPTIMO ALCANZABLE, sectores,', len(d), 'ventanas; excluidas',
          int(d.excluida_sin_retorno_positivo.sum()))
    rep, nm, aud = d.brecha_representacion, d.brecha_busqueda_nm, d.brecha_optimizacion_auditada
    pos = d[rep > 1e-6]
    print('  H-C max |control NM - C*|: %.2e' % (d.coste_control_nm - d.coste_simplex).abs().max())
    print('  representacion: <=1e-6 en %d (max abs %.2e); >1e-6 en %d: mediana %.4f min %.2e max %.4f'
          % ((rep <= 1e-6).sum(), rep[rep <= 1e-6].abs().max(), len(pos),
             pos.brecha_representacion.median(), pos.brecha_representacion.min(),
             pos.brecha_representacion.max()))
    ok = nm.abs() <= 1e-6
    print('  H-A busqueda NM: <=1e-6 en %d (max abs %.2e); fallan:' % (ok.sum(), nm[ok].abs().max()))
    for _, f in d[~ok].iterrows():
        print('     %s  busqueda %.4f  representacion %.4f' % (f.fin, f.brecha_busqueda_nm, f.brecha_representacion))
    print('  H-B auditada > representacion en %d de %d' %
          ((pos.brecha_optimizacion_auditada > pos.brecha_representacion).sum(), len(pos)))
    print('     auditada (media de 5 semillas): mediana %.4f min %.4f max %.4f' % (aud.median(), aud.min(), aud.max()))
    r = pos.brecha_optimizacion_auditada / pos.brecha_representacion
    print('     cociente auditada/representacion: mediana %.1f min %.1f' % (r.median(), r.min()))
    sem = d[[c for c in d.columns if c.startswith('coste_auditado')]]
    print('     por semilla, T - R* minimo %.4f; rango entre semillas, mediana %.4f'
          % (sem.sub(d.coste_alcanzable, axis=0).min().min(), (sem.max(axis=1) - sem.min(axis=1)).median()))
    print('  acuerdo entre solvers, max %.2e' % (d.coste_alcanzable - d.coste_alcanzable_osqp).abs().max())
    print('  clasificacion de C* por tolerancia:',
          {c.replace('alcanzable_tol_', ''): int(d[c].sum()) for c in d.columns if c.startswith('alcanzable_tol')})
    print('  activos en C* / R*, mediana: %.0f / %.0f; L1 entre ambos, mediana %.3f'
          % (d.activos_en_optimo_simplex.median(), d.activos_en_optimo_alcanzable.median(), d.l1_entre_optimos.median()))


if __name__ == '__main__':
    from pathlib import Path
    RAIZ_R1 = Path(__file__).resolve().parent.parent
    optimo_alcanzable()
