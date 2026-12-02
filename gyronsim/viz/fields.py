"""Field maps in the (r, z) half-plane, branch diagrams, and stability spectra."""

import matplotlib.pyplot as plt
import numpy as np

from . import style


def plot_rz(r, z, panels, out, flow=None, title=None, diverging=()):
    """One colour map per field on the (r, z) half-plane, mirrored to -r for readability.

    r, z: 1D grids. panels: dict label -> 2D array of shape (len(z), len(r)).
    flow: optional (u_r, u_z) drawn as streamlines on every panel.
    diverging: labels of signed fields, drawn with a symmetric diverging map.
    """
    style.apply()
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), squeeze=False)
    skip = 1 if r[0] == 0 else 0  # don't duplicate the axis column
    rr = np.concatenate([-r[skip:][::-1], r])

    def mirror(a, odd=False):
        left = a[:, skip:][:, ::-1]
        return np.concatenate([-left if odd else left, a], axis=1)

    for ax, (lab, a) in zip(axes[0], panels.items()):
        a = np.asarray(a)
        if lab in diverging:
            v = np.nanmax(np.abs(a)) or 1.0
            im = ax.pcolormesh(rr, z, mirror(a), cmap=style.DIVERGING, vmin=-v, vmax=v, shading="auto")
        else:
            im = ax.pcolormesh(rr, z, mirror(a), cmap=style.SEQUENTIAL, shading="auto")
        fig.colorbar(im, ax=ax, shrink=0.85)
        if flow is not None:
            ur, uz = (np.asarray(f) for f in flow)
            ax.streamplot(rr, z, mirror(ur, odd=True), mirror(uz), color="w", linewidth=0.6,
                          density=0.9, arrowsize=0.6)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("r")
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0, 0].set_ylabel("z")
    if title:
        fig.suptitle(title, fontsize=10, x=0.02, ha="left")
    return style.save(fig, out)


def plot_branch(x, y, out, stable=None, xlabel="impulse P", ylabel="energy E", title="Solution branch"):
    """A solution family from continuation; stable parts solid, unstable dashed."""
    style.apply()
    x, y = np.asarray(x), np.asarray(y)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    if stable is None:
        ax.plot(x, y, "-")
    else:
        stable = np.asarray(stable, bool)
        ys, yu = np.where(stable, y, np.nan), np.where(~stable, y, np.nan)
        ax.plot(x, ys, "-", color=style.PALETTE[0], label="stable")
        ax.plot(x, yu, "--", color=style.PALETTE[3], label="unstable")
        ax.legend(fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    return style.save(fig, out)


def plot_spectrum(eigs_by_m, out, title="Linear stability"):
    """Eigenvalues in the complex plane for each azimuthal number m, and max growth rate vs m.

    eigs_by_m: dict m -> array of complex eigenvalues lambda, perturbation ~ exp(lambda t + i m phi).
    """
    style.apply()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ms = sorted(eigs_by_m)
    for i, m in enumerate(ms):
        e = np.asarray(eigs_by_m[m])
        ax.plot(e.real, e.imag, "o", ms=3, color=style.PALETTE[i % len(style.PALETTE)], label=f"m={m}")
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlabel(r"Re $\lambda$ (growth)")
    ax.set_ylabel(r"Im $\lambda$ (frequency)")
    ax.legend(fontsize=7, ncol=2)
    growth = [np.max(np.asarray(eigs_by_m[m]).real) for m in ms]
    ax2.bar(ms, growth, color=[style.PALETTE[3] if g > 0 else style.PALETTE[0] for g in growth])
    ax2.axhline(0, color="0.4", lw=0.8)
    ax2.set_xlabel("m")
    ax2.set_ylabel(r"max Re $\lambda$")
    fig.suptitle(title, fontsize=10, x=0.02, ha="left")
    return style.save(fig, out)
