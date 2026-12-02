"""Validation plots: numerical results against exact answers."""

import matplotlib.pyplot as plt
import numpy as np

from . import style


def plot_dispersion(k, omega_num, exact, out, title="Dispersion"):
    """Measured omega(k) as points, analytic curves as lines.

    omega_num: dict label -> array (same length as k); exact: dict label -> callable(k).
    """
    style.apply()
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(5.5, 5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    kk = np.linspace(0, np.max(k) * 1.05, 400)
    for i, (lab, f) in enumerate(exact.items()):
        c = style.PALETTE[i % len(style.PALETTE)]
        ax.plot(kk, f(kk), color=c, label=f"{lab} (exact)")
        if lab in omega_num:
            w = np.asarray(omega_num[lab])
            ax.plot(k, w, "o", color=c, ms=4, mfc="none")
            axr.plot(k, (w - f(np.asarray(k))) / f(np.asarray(k)), "o-", color=c, ms=3)
    ax.set_ylabel(r"$\omega$")
    ax.legend(fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    axr.set_ylabel("rel. error")
    axr.set_xlabel(r"$k$")
    axr.axhline(0, color="0.5", lw=0.6)
    return style.save(fig, out)


def plot_decay(t, amplitude, rate, out, title="Damping"):
    """|amplitude|(t) on a log scale against the predicted exp(-rate*t) envelope."""
    style.apply()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    a = np.abs(np.asarray(amplitude))
    ax.semilogy(t, a, label="measured")
    ax.semilogy(t, a[0] * np.exp(-rate * np.asarray(t)), "--", label=f"predicted, rate {rate:.4g}")
    ax.set_xlabel("t")
    ax.set_ylabel("|amplitude|")
    ax.legend(fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    return style.save(fig, out)


def convergence_order(h, err):
    """Least-squares slope of log(err) against log(h)."""
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def plot_convergence(h, err, out, expected_order=None, title="Convergence"):
    """Error against resolution on log-log axes, with the fitted (and expected) order."""
    style.apply()
    h, err = np.asarray(h, float), np.asarray(err, float)
    p = convergence_order(h, err)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.loglog(h, err, "o-", label=f"measured, order {p:.2f}")
    if expected_order is not None:
        ax.loglog(h, err[-1] * (h / h[-1]) ** expected_order, "--", color="0.5",
                  label=f"order {expected_order}")
    ax.set_xlabel("resolution h")
    ax.set_ylabel("error")
    ax.legend(fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    return style.save(fig, out)
