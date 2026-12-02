"""Time series of conserved quantities and diagnostics from a run's summary.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import style

# Quantities that should be conserved: plotted as relative drift, not raw value.
CONSERVED = ("energy", "momentum", "circulation", "helicity", "number", "angular_momentum")


def _is_conserved(key):
    return any(key == c or key.startswith(c + "_") for c in CONSERVED)


def plot_history(summary, out=None, keys=None):
    """Plot every diagnostic in a run's history. Conserved quantities as relative drift.

    summary: path to summary.json, or the loaded dict.
    Returns the path of the written figure.
    """
    style.apply()
    if not isinstance(summary, dict):
        path = Path(summary)
        summary = json.loads(path.read_text())
        out = out or path.with_name("history.png")
    hist = summary["history"]
    t = np.array([h["t"] for h in hist])
    keys = keys or [k for k in hist[0] if k not in ("step", "t")]
    if not keys:
        raise ValueError("history has no diagnostics to plot")

    cons = [k for k in keys if _is_conserved(k)]
    other = [k for k in keys if k not in cons]
    nrow = int(bool(cons)) + len(other)
    fig, axes = plt.subplots(nrow, 1, figsize=(6.5, 1.9 * nrow + 0.4), sharex=True, squeeze=False)
    axes = axes[:, 0]
    i = 0
    if cons:
        ax = axes[0]
        for k in cons:
            y = np.array([h[k] for h in hist], float)
            ref = y[0] if y[0] != 0 else (np.abs(y).max() or 1.0)
            ax.plot(t, (y - y[0]) / abs(ref), label=k)
        ax.set_ylabel("relative drift")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.legend(fontsize=8, ncol=min(3, len(cons)))
        ax.set_title("Conserved quantities", loc="left", fontsize=10)
        i = 1
    for k in other:
        ax = axes[i]
        ax.plot(t, [h[k] for h in hist])
        ax.set_ylabel(k)
        i += 1
    axes[-1].set_xlabel("t")
    fig.suptitle(f"{summary.get('name', '')}  [{summary.get('solver', '')}]", fontsize=10, x=0.02, ha="left")
    return style.save(fig, out)
