"""Visualizations of a computed clinon bag (M1/M2).

Usage: python scripts/viz_clinon.py BAG.npz OUTDIR --N 80 --alpha 8 --m 8 --cells 120 [--box 11]

BAG.npz holds h, A (normalised), omega on the grid used by m1_bag_scan.py.
Writes: topview.gif/.mp4 (the wave running round inside the bag), torus.png (3D render),
clinopause.png (cut through the wall), and optionally spectrum.png (see --spectrum).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from gyronsim.solvers import clinon_rz as cr  # noqa: E402
from gyronsim.viz import style  # noqa: E402


def load(path, N, cells, box):
    d = np.load(path)
    L = (N / 40.0) ** 0.25
    g = cr.Grid(nr=cells, nz=cells, rmax=box * L, zmax=0.5 * box * L)
    return g, d["h"], d["A"], float(d["omega"])


def interp(g, f):
    return RegularGridInterpolator((g.z, g.r), f, bounds_error=False, fill_value=0.0)


def topview(g, h, A, omega, m, out, frames=32):
    """Re psi in the plane z = 0, with the bag outline. Loops over one pattern shift 2 pi / m."""
    style.apply()
    R = 0.8 * g.r[-1]
    x = np.linspace(-R, R, 420)
    X, Y = np.meshgrid(x, x)
    rr, ph = np.hypot(X, Y), np.arctan2(Y, X)
    pts = np.stack([np.zeros_like(rr), rr], -1)
    Aplane = interp(g, A)(pts)
    hplane = RegularGridInterpolator((g.z, g.r), h, bounds_error=False, fill_value=1.0)(pts)
    vmax = np.abs(Aplane).max()
    fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=90)
    im = ax.imshow(Aplane * np.cos(m * ph), extent=[-R, R, -R, R], origin="lower",
                   cmap=style.DIVERGING, vmin=-vmax, vmax=vmax, interpolation="bilinear")
    ax.contour(X, Y, hplane, levels=[0.5], colors="k", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"clinon, top view (z = 0): the trapped wave, winding m = {m}\n"
                 "black: the clinopause (h = 0.5); the pattern turns at omega/m", fontsize=9)
    period = 2 * np.pi / omega

    def frame(k):
        t = k / frames * period / m * m  # one full wave period: pattern advances 2 pi / m
        im.set_data(Aplane * np.cos(m * ph - omega * t))
        return (im,)

    ani = animation.FuncAnimation(fig, frame, frames=frames, interval=60, blit=True)
    ani.save(out.with_suffix(".gif"), writer=animation.PillowWriter(fps=16))
    try:
        ani.save(out.with_suffix(".mp4"), writer=animation.FFMpegWriter(fps=24, bitrate=2400))
    except Exception:
        pass
    frame(0)
    style.save(fig, out.with_suffix(".png"))


def torus(g, h, A, m, out):
    """3D surface of the clinopause (h = 0.5), coloured by the wave on it: Re[A e^{i m phi}]."""
    style.apply()
    fig_c, axc = plt.subplots()
    cs = axc.contour(g.r, g.z, h, levels=[0.5])
    plt.close(fig_c)
    path = max(cs.allsegs[0], key=len)                     # outer contour of the tube section
    rs, zs = path[:, 0], path[:, 1]
    Aw = interp(g, A)(np.stack([zs, rs], -1))
    Aw = Aw / np.abs(Aw).max()
    phi = np.linspace(0, 2 * np.pi, 361)
    P, Rs = np.meshgrid(phi, rs)
    Zs = np.broadcast_to(zs[:, None], P.shape)
    X, Y = Rs * np.cos(P), Rs * np.sin(P)
    C = Aw[:, None] * np.cos(m * P)
    cmap = plt.get_cmap(style.DIVERGING)
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Zs, facecolors=cmap(0.5 + 0.5 * C), rstride=1, cstride=2,
                    linewidth=0, antialiased=True, shade=True)
    lim = rs.max() * 1.05
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim / 2.2, lim / 2.2)
    ax.set_box_aspect((1, 1, 1 / 2.2), zoom=1.3)
    ax.view_init(elev=28, azim=-60)
    ax.set_axis_off()
    ax.set_title(f"clinon: the clinopause (h = 0.5) as a torus, coloured by the trapped wave "
                 f"Re[A e^(i {m} phi)]", fontsize=9)
    style.save(fig, out)


def clinopause(g, h, A, omega, alpha, m, out):
    """Radial cut through the tube at z = 0: inclination, light speed, wave, and the turning point."""
    style.apply()
    j = np.argmin(np.abs(g.z))
    r, hz, Az = g.r, h[j], A[j]
    c = np.sqrt(1 + alpha * hz)
    rt = m * c.max() / omega                                # where omega r / m = c_out
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(r, hz, label="inclination h", color=style.PALETTE[0])
    ax.plot(r, c / c.max(), label=r"light speed $c/c_{\rm out}$", color=style.PALETTE[2])
    ax.plot(r, Az**2 / (Az**2).max(), label=r"wave $|A|^2$ (normalised)", color=style.PALETTE[3])
    ax.plot(r, omega * r / m / c.max(), "--", color="0.5", lw=0.9,
            label=r"pattern speed $\omega r/m$ (/ $c_{\rm out}$)")
    ax.axvline(rt, color="0.5", ls=":", lw=0.9)
    ax.text(rt, 0.95, " turning point", fontsize=8, va="top", color="0.4")
    ax.set_xlabel("r"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, loc="center right")
    ax.set_title("cut through the clinon at z = 0: the wave sits where the pattern is slower than "
                 "outside light", fontsize=9)
    style.save(fig, out)


def spectrum(results, out):
    """Eigenvalues near the four-wave band, hard bound vs smooth floor."""
    style.apply()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (label, lamdict) in zip(axs, results.items()):
        for i, (J, lam) in enumerate(sorted(lamdict.items())):
            lam = np.asarray(lam)
            ax.plot(lam.real, lam.imag, "o", ms=4, color=style.PALETTE[i], label=f"J = {J}")
        ax.axvline(0, color="0.4", lw=0.8)
        ax.set_xlabel(r"Re $\lambda$ (growth)")
        ax.set_title(label, fontsize=9)
        ax.set_xlim(-0.008, 0.008)
        ax.set_xticks([-0.005, 0, 0.005])
    axs[0].set_ylabel(r"Im $\lambda$")
    axs[0].legend(fontsize=7)
    fig.suptitle("Firth–Skryabin band J = 1–3, the two sideband modes at each J. Hard wall (left): they "
                 "collide and leave the axis, one grows. Smooth floor (right): they stay apart on the axis.",
                 fontsize=8.5, x=0.02, ha="left")
    style.save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("outdir")
    ap.add_argument("--N", type=float, default=80); ap.add_argument("--alpha", type=float, default=8)
    ap.add_argument("--m", type=int, default=8); ap.add_argument("--cells", type=int, default=120)
    ap.add_argument("--box", type=float, default=11.0)
    ap.add_argument("--spectrum", help="json with {label: {J: [[re, im], ...]}}")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    g, h, A, omega = load(a.bag, a.N, a.cells, a.box)
    topview(g, h, A, omega, a.m, out / "topview")
    torus(g, h, A, a.m, out / "torus.png")
    clinopause(g, h, A, omega, a.alpha, a.m, out / "clinopause.png")
    if a.spectrum:
        raw = json.loads(Path(a.spectrum).read_text())
        res = {lab: {int(J): [complex(*z) for z in v] for J, v in d.items()} for lab, d in raw.items()}
        spectrum(res, out / "spectrum.png")


if __name__ == "__main__":
    main()
