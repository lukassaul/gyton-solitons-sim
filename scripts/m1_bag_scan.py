"""M1: scan the clinon bag family in N and plot it.

Usage:  python scripts/m1_bag_scan.py [--alpha 8] [--m 8] [--xi 0.3] [--N 20 40 80 160] [--cells 165]

Writes runs/m1_bag/<tag>/: one .npz per N, family.json, and figures (r,z maps, branch).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gyronsim.solvers import clinon_rz as cr
from gyronsim.viz import fields, style


def solve_one(N, alpha, m, xi, cells, box=11.0):
    # Bag size scales as N^(1/4); keep the box and resolution fixed in those units.
    L = (N / 40.0) ** 0.25
    g = cr.Grid(nr=cells, nz=cells, rmax=box * L, zmax=0.5 * box * L)
    h0 = cr.seed_torus(g, R0=6.8 * L, a0=1.0 * L)
    t = time.time()
    res = cr.solve_bag(g, alpha, m, N, xi, h0, omega_guess=2.01 / L, damping=0.5, max_iter=300)
    inside = res.h < 0.5
    vol = g.integrate(inside.astype(float))
    out = dict(N=N, omega=res.omega, E=res.energy, E_wave=res.energy_wave, E_bag=res.energy_bag,
               localisation=res.localisation, converged=res.converged, iterations=res.iterations,
               volume=vol, ring_radius=g.integrate(np.where(inside, g.R, 0.0)) / vol,
               seconds=time.time() - t)
    return g, res, {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--xi", type=float, default=0.3)
    ap.add_argument("--N", type=float, nargs="+", default=[20, 40, 80, 160])
    ap.add_argument("--cells", type=int, default=165)
    a = ap.parse_args()
    tag = f"alpha{a.alpha:g}_m{a.m}_xi{a.xi:g}"
    out = Path("runs/m1_bag") / tag
    out.mkdir(parents=True, exist_ok=True)

    family = []
    for N in a.N:
        g, res, d = solve_one(N, a.alpha, a.m, a.xi, a.cells)
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in d.items()}), flush=True)
        family.append(d)
        np.savez(out / f"bag_N{N:g}.npz", h=res.h, A=res.A, r=g.r, z=g.z)
        fields.plot_rz(g.r, g.z, {"inclination h": res.h, r"wave $|A|^2$": res.A**2,
                                  r"light speed $c^2$": 1 + a.alpha * res.h},
                       out / f"bag_N{N:g}.png",
                       title=f"clinon bag  N={N:g}  m={a.m}  contrast n_r={np.sqrt(1 + a.alpha):.2g}"
                             f"  omega={d['omega']:.3f}")
    (out / "family.json").write_text(json.dumps(family, indent=1))
    plot_family(family, out / "family.png", a)


def plot_family(family, path, a):
    import matplotlib.pyplot as plt
    style.apply()
    N = np.array([f["N"] for f in family])
    E = np.array([f["E"] for f in family])
    w = np.array([f["omega"] for f in family])
    pE = np.polyfit(np.log(N), np.log(E), 1)[0]
    pw = np.polyfit(np.log(N), np.log(w), 1)[0]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].loglog(N, E, "o-", label=f"bag, slope {pE:.3f}")
    ax[0].loglog(N, E[0] * (N / N[0]) ** 0.75, "--", color="0.5", label="slope 3/4 (bulk bag)")
    ax[0].loglog(N, E[0] * (N / N[0]) ** (2 / 3), ":", color="0.5", label="slope 2/3 (surface)")
    ax[0].set_xlabel("wave action N"); ax[0].set_ylabel("energy E"); ax[0].legend(fontsize=7)
    ax[1].loglog(N, w, "o-", label=f"slope {pw:.3f}")
    ax[1].set_xlabel("N"); ax[1].set_ylabel(r"$\omega$"); ax[1].legend(fontsize=7)
    ax[1].set_title(r"$d N/d\omega<0$: Vakhitov–Kolokolov stable", fontsize=9)
    ax[2].plot(N, E / N, "o-", label="E / N")
    ax[2].plot(N, [f["E_wave"] / f["E_bag"] for f in family], "s-", label=r"$E_{\rm wave}/E_{\rm bag}$")
    ax[2].axhline(3, color="0.5", ls="--", lw=0.8)
    ax[2].set_xlabel("N"); ax[2].legend(fontsize=7)
    ax[2].set_title("E/N falls: fission costs energy", fontsize=9)
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    for x in ax[:2]:
        for axis in (x.xaxis, x.yaxis):
            axis.set_major_formatter(ScalarFormatter()); axis.set_minor_formatter(NullFormatter())
        x.set_xticks(N); x.set_xticklabels([f"{n:g}" for n in N])
    ax[0].set_yticks(E); ax[0].set_yticklabels([f"{e:.0f}" for e in E])
    ax[1].set_yticks(w); ax[1].set_yticklabels([f"{v:.2f}" for v in w])
    fig.suptitle(f"Clinon bag family  (alpha={a.alpha:g}, m={a.m}, xi={a.xi:g})", fontsize=10, x=0.02, ha="left")
    style.save(fig, path)


if __name__ == "__main__":
    main()
