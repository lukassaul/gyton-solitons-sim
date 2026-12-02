"""Shared figure style: one look for every plot, paper or diagnostic."""

import matplotlib.pyplot as plt

# Colour-blind-safe categorical palette (Okabe-Ito order, black removed).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
SEQUENTIAL = "viridis"   # magnitudes (density, |S|)
DIVERGING = "RdBu_r"     # signed deviations (delta n, delta H, S_z)

RC = {
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.prop_cycle": plt.cycler(color=PALETTE),
    "legend.frameon": False,
    "image.cmap": SEQUENTIAL,
}


def apply():
    plt.rcParams.update(RC)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path
