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
    ax.set_ylabel("activo, en el orden en que se asigna a los cables")
    fig.colorbar(im, ax=ax, label="peso", fraction=0.025, pad=0.02)
    return _save(fig, name)


def figure_permutation(perm_returns: np.ndarray, alphabetical: float,
                       method_spread: float, name="permutation"):
    """El orden de los tickers mueve mas que la diferencia entre metodos.

    Se dibuja la distribucion bajo permutacion y, sobre ella, la banda que
    separa a los metodos comparados en el articulo auditado. Si esa banda cabe
    holgadamente dentro de la distribucion, la comparacion no distingue metodos.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))

    ax.hist(perm_returns * 100, bins=18, color=LIGHT, edgecolor=MUTED, linewidth=0.6)
    ax.axvline(alphabetical * 100, color=ACCENT, linewidth=1.6,
               label="orden alfabetico (el del articulo)")

    centre = float(np.median(perm_returns)) * 100
    ax.annotate("", xy=(centre - method_spread * 50, ax.get_ylim()[1] * 0.82),
                xytext=(centre + method_spread * 50, ax.get_ylim()[1] * 0.82),
                arrowprops=dict(arrowstyle="<->", color=INK, linewidth=1.1))
    ax.text(centre, ax.get_ylim()[1] * 0.86,
            f"1/N frente a Markowitz: {method_spread*100:.1f} puntos",
            ha="center", fontsize=8)

    ax.set_xlabel("retorno medio anual (%) al permutar el orden de los activos")
    ax.set_ylabel("permutaciones")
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
            label="Sharpe agregado")
    ax.axhline(reference_sharpe, color=MUTED, linestyle=":", linewidth=1.1,
               label="equiponderada")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("pasos del optimizador")
    ax.set_ylabel("Sharpe agregado")

    twin = ax.twinx()
    twin.plot(x, equal_fraction, "s--", color=ACCENT, linewidth=1.2, markersize=4,
              label="cercania a 1/N")
    twin.set_ylabel("fraccion del camino hacia 1/N", color=ACCENT)
    twin.tick_params(axis="y", colors=ACCENT)
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_color(ACCENT)

    if paper_budget in list(budgets):
        ax.axvline(list(budgets).index(paper_budget), color=INK, linewidth=0.8,
                   alpha=0.35)
        ax.text(list(budgets).index(paper_budget), min(sharpe),
                " presupuesto del articulo", fontsize=7.5, va="bottom")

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
               label="ruido con la misma desviacion respecto a 1/N")
    ax.scatter([equal_sharpe], [0], s=60, marker="D", color=MUTED, zorder=3,
               label="equiponderada")
    ax.scatter([vqa_sharpe], [0], s=80, marker="*", color=ACCENT, zorder=4,
               label="VQA")

    ax.set_yticks([])
    ax.set_xlabel("Sharpe agregado")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, 1.45), ncol=3)
    return _save(fig, name)
