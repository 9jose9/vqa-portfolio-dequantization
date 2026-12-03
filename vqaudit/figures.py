"""Figuras del articulo.

Cada figura existe para sostener una afirmacion concreta, y se nombra por ella.
Nada decorativo: si una figura no cambia lo que el lector cree, sobra.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# Paleta sobria y legible en escala de grises, que es como se imprime.
INK = "#1a1a1a"
ACCENT = "#b2182b"
MUTED = "#7f7f7f"
LIGHT = "#cfcfcf"


def _setup():
    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    })
    FIG_DIR.mkdir(exist_ok=True)


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    return FIG_DIR / f"{name}.pdf"


def figure_weight_blocks(weights_by_date: dict[str, np.ndarray], labels: list[str],
                         name="weight_blocks"):
    """La cartera es una union de intervalos de la lista de activos.

    Un mapa de calor de pesos por fecha. Lo que debe verse a simple vista son
    bandas horizontales contiguas: el mapa selecciona tramos del orden en que se
    listan los activos, no activos sueltos por sus propiedades.
    """
    _setup()
    dates = list(weights_by_date)
    matrix = np.array([weights_by_date[d] for d in dates]).T

    fig, ax = plt.subplots(figsize=(7.0, 0.28 * len(labels) + 1.2))
    im = ax.imshow(matrix, aspect="auto", cmap="Greys", vmin=0,
                   interpolation="nearest")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    step = max(1, len(dates) // 12)
    ax.set_xticks(range(0, len(dates), step))
    ax.set_xticklabels([dates[i] for i in range(0, len(dates), step)],
                       rotation=90, fontsize=7)
    ax.set_ylabel("asset, in the order assigned to wires")
    fig.colorbar(im, ax=ax, label="weight", fraction=0.025, pad=0.02)
    return _save(fig, name)


def figure_permutation(perm_returns: np.ndarray, alphabetical: float,
                       method_spread: float, name="permutation", period=""):
    """El orden de los tickers mueve mas que la diferencia entre metodos.

    Se dibuja la distribucion bajo permutacion y, sobre ella, la banda que
    separa a los metodos comparados en el articulo auditado. Si esa banda cabe
    holgadamente dentro de la distribucion, la comparacion no distingue metodos.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))

    counts, _, _ = ax.hist(perm_returns * 100, bins=18, color=LIGHT,
                           edgecolor=MUTED, linewidth=0.6)
    ax.axvline(alphabetical * 100, color=ACCENT, linewidth=1.6,
               label="alphabetical order")

    # La anotacion va en una banda despejada POR ENCIMA de la barra mas alta.
    # Anclarla a una fraccion del ylim, como se hacia antes, la dejaba encima de
    # las barras: el ylim lo fija la barra mas alta, asi que el 0,86 de ese
    # limite cae dentro de los datos siempre que haya una barra alta cerca.
    techo = counts.max()
    ax.set_ylim(0, techo * 1.42)
    banda = techo * 1.12

    # La etiqueta va centrada sobre la mediana, que cae a la izquierda del
    # histograma, asi que sin margen su extremo izquierdo se monta sobre las
    # marcas del eje Y. Se abre sitio ensanchando el limite izquierdo.
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0 - 0.16 * (x1 - x0), x1)

    centre = float(np.median(perm_returns)) * 100
    ax.annotate("", xy=(centre - method_spread * 50, banda),
                xytext=(centre + method_spread * 50, banda),
                arrowprops=dict(arrowstyle="<->", color=INK, linewidth=1.1))
    ax.text(centre, banda + techo * 0.06,
            f"1/N vs. mean-variance: {method_spread*100:.1f} points",
            ha="center", va="bottom", fontsize=8)

    # El revisor pide que la figura diga cuantas permutaciones lleva y sobre
    # que periodo: van en el eje, no solo en el pie.
    donde = f", {period}" if period else ""
    ax.set_xlabel(f"mean annual return (%)\n{len(perm_returns)} random "
                  f"permutations of the asset order{donde}")
    ax.set_ylabel("permutations")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return _save(fig, name)


def figure_budget(budgets, sharpe, equal_fraction, reference_sharpe,
                  paper_budget=100, name="budget"):
    """Una decision no documentada mueve el resultado de un extremo al otro.

    Dos ejes: el Sharpe y cuanto se parece la cartera a 1/N. El presupuesto del
    articulo se marca porque es un punto arbitrario del continuo, no un optimo.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(budgets))

    ax.plot(x, sharpe, "o-", color=INK, linewidth=1.4, markersize=4,
            label="aggregate Sharpe")
    ax.axhline(reference_sharpe, color=MUTED, linestyle=":", linewidth=1.1,
               label="equal weight")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in budgets])
    # Los presupuestos no estan equiespaciados y las posiciones si: se dice.
    ax.set_xlabel("optimiser steps (categorical positions, not to scale)")
    ax.set_ylabel("aggregate Sharpe")

    twin = ax.twinx()
    twin.plot(x, equal_fraction, "s--", color=ACCENT, linewidth=1.2, markersize=4,
              label="closeness to 1/N")
    twin.set_ylabel("fraction of the way to 1/N", color=ACCENT)
    twin.tick_params(axis="y", colors=ACCENT)
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_color(ACCENT)

    if paper_budget in list(budgets):
        # La etiqueta iba anclada a min(sharpe), que es justo donde se cruzan las
        # dos curvas y la linea de equiponderada: se leia encima de los datos.
        # Se abre cabecera arriba y se cuelga de ella, junto a la vertical.
        lo, hi = min(min(sharpe), reference_sharpe), max(sharpe)
        margen = (hi - lo) or 1.0
        ax.set_ylim(lo - 0.10 * margen, hi + 0.22 * margen)
        i = list(budgets).index(paper_budget)
        ax.axvline(i, color=INK, linewidth=0.8, alpha=0.35)
        ax.text(i + 0.12, hi + 0.17 * margen, "audited configuration",
                fontsize=7.5, va="top", ha="left", color=INK)

    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + twin.get_legend_handles_labels()[1]
    ax.legend(handles, labels, frameon=False, fontsize=8, loc="center left")
    return _save(fig, name)


def figure_noise_control(vqa_sharpe: float, noise_sharpe: np.ndarray,
                         equal_sharpe: float, name="noise_control"):
    """En la metrica que optimiza, el VQA es indistinguible del ruido."""
    _setup()
    fig, ax = plt.subplots(figsize=(6.0, 2.4))

    ax.scatter(noise_sharpe, np.zeros_like(noise_sharpe), s=34, color=LIGHT,
               edgecolor=MUTED, linewidth=0.6, zorder=2,
               label="noise matched on distance to 1/N")
    ax.scatter([equal_sharpe], [0], s=60, marker="D", color=MUTED, zorder=3,
               label="equal weight")
    ax.scatter([vqa_sharpe], [0], s=80, marker="*", color=ACCENT, zorder=4,
               label="VQA")

    ax.set_yticks([])
    ax.set_xlabel("aggregate Sharpe")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, 1.45), ncol=3)
    return _save(fig, name)


def figure_noise_collapse(levels, fraction, sharpe, equal_sharpe,
                          universe_label="", note=None,
                          name="noise_collapse"):
    """La trampa: el circuito deja de elegir y el Sharpe apenas cae.

    Es la figura central del articulo, y por eso lleva las dos series juntas. La
    de la izquierda muestra que la cartera se va a 1/N; la de la derecha, que el
    Sharpe no se entera. Separadas, cada una parece un resultado menor; juntas
    dicen que la metrica que se reporta no ve el fallo.
    """
    _setup()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.arange(len(levels))
    labels = [f"{p:g}" for p in levels]

    ax.plot(x, fraction, "o-", color=ACCENT, linewidth=1.5, markersize=4)
    ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.1)
    ax.text(0, 1.0, " equal weight", fontsize=7.5, va="bottom", color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("depolarising noise p\n(categorical positions, not to scale)")
    ax.set_ylabel("fraction of the way to 1/N")

    bx.plot(x, sharpe, "o-", color=INK, linewidth=1.5, markersize=4)
    bx.axhline(equal_sharpe, color=MUTED, linestyle=":", linewidth=1.1)
    # Se rotula la linea en vez de poner leyenda: con la curva descendiendo de
    # izquierda a derecha, cualquier caja de leyenda cae encima de los datos.
    bx.text(0.02, equal_sharpe, " equal weight", fontsize=7.5, va="bottom",
            color=MUTED)
    bx.set_xticks(x); bx.set_xticklabels(labels)
    bx.set_xlabel("depolarising noise p\n(categorical positions, not to scale)")
    bx.set_ylabel("aggregate Sharpe")

    # Hubo aqui una anotacion, "no longer selecting", que los revisores
    # objetaron con razon: la rotacion contra el objetivo no mide si el circuito
    # elige. Se retira; `note` se conserva en la firma y se ignora.
    span = max(sharpe) - min(sharpe)
    bx.set_ylim(min(equal_sharpe, min(sharpe)) - 0.25 * span,
                max(sharpe) + 0.25 * span)
    if universe_label:
        fig.suptitle(universe_label, fontsize=8.5, color=MUTED, y=1.02)
    fig.tight_layout()
    return _save(fig, name)


def figure_size_scaling(sizes, vqa, best_classical, equal, name="size_scaling",
                         min_variance=None, sd=None, n_draws=None):
    """El circuito queda entre 1/N y la minima varianza a todos los tamanos.

    `sd` es {serie: desviacion tipica entre extracciones}. Las barras son esa
    desviacion, no un intervalo de confianza: con cinco extracciones anidadas no
    hay base para uno, y el eje lo dice.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.asarray(sizes, dtype=float)
    sd = sd or {}
    top = min_variance if min_variance is not None else best_classical

    def serie(y, clave, fmt, color, etiqueta, **kw):
        if clave in sd:
            ax.errorbar(x, y, yerr=sd[clave], fmt=fmt, color=color, capsize=2,
                        elinewidth=0.8, label=etiqueta, **kw)
        else:
            ax.plot(x, y, fmt, color=color, label=etiqueta, **kw)

    ax.fill_between(x, equal, vqa, color=LIGHT, alpha=0.45)
    ax.fill_between(x, vqa, top, color=ACCENT, alpha=0.12)
    serie(top, "min_variance", "s-", INK, "minimum variance", linewidth=1.4, markersize=4)
    if min_variance is not None:
        ax.plot(x, best_classical, "x", color=INK, markersize=5,
                label="best classical per draw")
    serie(vqa, "vqa", "o-", ACCENT, "circuit", linewidth=1.5, markersize=4)
    serie(equal, "equal_weight", "^:", MUTED, "equal weight", linewidth=1.2, markersize=4)

    ax.set_xlabel("number of assets")
    draws = f"mean and s.d. over {n_draws} draws" if n_draws else "mean over draws"
    ax.set_ylabel(f"aggregate Sharpe\n({draws})")
    ax.set_xticks(x)
    # La leyenda va DEBAJO: las series ocupan toda la caja y cualquier posicion
    # interior tapaba datos.
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), handlelength=1.6, columnspacing=1.2)
    return _save(fig, name)


def figure_effort_robustness(arms, labels, name="effort_robustness"):
    """El control clasico llega al mismo optimo desde cualquier sitio. El
    circuito no.

    `arms` es {nombre: [costes por configuracion]}. Se dibuja la distribucion
    completa y no solo el mejor, porque el hallazgo no es el minimo --que
    tambien-- sino la DISPERSION: la version clasica del mapa es robusta a todo y
    la cuantica es fragil a todo.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    colours = [MUTED, LIGHT, ACCENT]
    for i, (key, values) in enumerate(arms.items()):
        v = np.asarray(values, dtype=float)
        y = np.full_like(v, i, dtype=float) + np.random.default_rng(i).normal(0, 0.06, len(v))
        ax.scatter(v, y, s=13, color=colours[i % len(colours)],
                   edgecolor=INK, linewidth=0.25, alpha=0.75, zorder=2)
        ax.scatter([v.min()], [i], s=70, marker="|", color=INK, zorder=3,
                   linewidth=1.6)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("training cost attained (lower is better)\n"
                  "each point is one of the 126 configurations; "
                  "the bar marks the best of each arm", fontsize=8.5)
    ax.invert_xaxis()
    return _save(fig, name)
