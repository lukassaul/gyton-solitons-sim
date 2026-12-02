"""The spin distribution rho(s_hat) at a point, as a sky map on the sphere.

From the l <= 2 moments carried by the solver,
    n   = int rho dO,
    D_i = int s_i rho dO,
    Q_ij = int (s_i s_j - delta_ij/3) rho dO,
the distribution is
    rho(s) = (1/4pi) [ n + 3 D.s + (15/2) Q_ij s_i s_j ].
"""

import matplotlib.pyplot as plt
import numpy as np

from . import style


def unit_vectors(lon, lat):
    """Unit vectors for longitude/latitude grids (radians)."""
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def rho_on_sphere(n, D, Q, s):
    """Evaluate rho at unit vectors s (..., 3) from monopole n, dipole D (3,), traceless Q (3, 3)."""
    D = np.asarray(D, float)
    Q = np.asarray(Q, float)
    quad = np.einsum("...i,ij,...j->...", s, Q, s)
    return (n + 3.0 * s @ D + 7.5 * quad) / (4.0 * np.pi)


def moments_from_samples(rho, s, weights):
    """Inverse check: n, D, Q from rho sampled at unit vectors s with quadrature weights."""
    n = np.sum(weights * rho)
    D = np.einsum("k,k,ki->i", weights, rho, s)
    Q = np.einsum("k,k,ki,kj->ij", weights, rho, s, s) - n * np.eye(3) / 3.0
    return n, D, Q


def plot_sphere_maps(entries, out, title="Spin distribution on the sphere", nlon=181, nlat=91):
    """Mollweide maps of rho(s_hat) for several points.

    entries: list of (label, n, D, Q). Each map is normalised by n/4pi, so 1 means isotropic.
    A negative value means the l <= 2 truncation is not a valid distribution there (flagged in the title).
    """
    style.apply()
    lon = np.linspace(-np.pi, np.pi, nlon)
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    LON, LAT = np.meshgrid(lon, lat)
    s = unit_vectors(LON, LAT)
    k = len(entries)
    maps = [rho_on_sphere(n, D, Q, s) / (n / (4 * np.pi)) for _, n, D, Q in entries]
    vmin, vmax = min(m.min() for m in maps), max(m.max() for m in maps)
    if vmax - vmin < 1e-9:
        vmin, vmax = 0.9, 1.1
    fig = plt.figure(figsize=(4.2 * k, 2.9))
    for i, ((lab, n, D, Q), r) in enumerate(zip(entries, maps)):
        ax = fig.add_subplot(1, k, i + 1, projection="mollweide")
        im = ax.pcolormesh(LON, LAT, r, cmap=style.SEQUENTIAL, shading="auto", vmin=vmin, vmax=vmax)
        p = np.linalg.norm(D) / n if n else 0.0
        flag = "\n(negative: truncation invalid)" if r.min() < 0 else ""
        ax.set_title(f"{lab}   |D|/n = {p:.2f}{flag}", fontsize=9, pad=12)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, alpha=0.3)
    fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.4, pad=0.06,
                 label=r"$\rho(\hat s)\,/\,(n/4\pi)$   (1 = isotropic; shared scale)")
    fig.suptitle(title, fontsize=10, x=0.02, ha="left")
    return style.save(fig, out)
