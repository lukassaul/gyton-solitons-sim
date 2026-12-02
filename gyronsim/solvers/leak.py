"""Leak rates of trapped modes: complex resonance frequencies with an absorbing outer layer.

Wave equation with a damping layer sigma(x) near the box edge (zero inside):
    (1/c^2)(psi_tt + sigma psi_t) = Lap psi
For psi = A e^{i(m phi - omega t)}:
    K_m A = (omega^2 M + i omega S) A,   M = diag(dV / c^2),  S = diag(sigma dV / c^2),
with K_m the r-weighted operator of clinon_rz. A leaky mode has Im(omega) < 0; the leak rate of
the wave energy is Gamma = -2 Im(omega) (amplitude rate -Im omega).

The resonance is found by nonlinear Rayleigh-quotient (inverse) iteration from a real starting
guess, using the unconjugated bilinear form (the problem is complex symmetric).
A reliable result is insensitive to the layer's strength and width (checked by callers/tests).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .clinon_rz import Grid, stiffness


def absorber(g: Grid, width, strength, power=2):
    """sigma(x) = strength * (d / width)^power in a layer of given width inside the outer faces."""
    dr_out = g.rmax - g.R                                   # distance to the outer r face
    dz_out = g.zmax - np.abs(g.z)[:, None] + 0 * g.R        # distance to the z faces
    d = np.maximum(np.clip(width - dr_out, 0, None), np.clip(width - dz_out, 0, None))
    return strength * (d / width) ** power


def resonance(g: Grid, c2, m, omega0, sigma, A0=None, tol=1e-12, max_iter=60):
    """Complex resonance frequency nearest omega0 and its mode. Returns (omega, A)."""
    dV = g.dV.ravel()
    K = stiffness(g) + sp.diags(m**2 * dV / g.R.ravel() ** 2)
    M = sp.diags(dV / c2.ravel())
    S = sp.diags(sigma.ravel() * dV / c2.ravel())
    x = (np.ones(g.R.size) if A0 is None else A0.ravel()).astype(complex)
    w = complex(omega0)
    for _ in range(max_iter):
        T = (K - w**2 * M - 1j * w * S).tocsc()
        y = spla.spsolve(T, M @ x)
        x = y / np.sqrt(y @ (M @ y))                         # bilinear normalisation
        a, b, k = x @ (M @ x), x @ (S @ x), x @ (K @ x)
        # a w^2 + i b w - k = 0, take the root nearest the current w
        disc = np.sqrt(-(b**2) + 4 * a * k + 0j)
        roots = np.array([(-1j * b + disc) / (2 * a), (-1j * b - disc) / (2 * a)])
        w_new = roots[np.argmin(np.abs(roots - w))]
        if abs(w_new - w) < tol * abs(w):
            w = w_new
            break
        w = w_new
    return complex(w), x.reshape(g.shape)


def sphere_resonance(a, c_out, l, omega0):
    """Exact scalar resonance of a sphere (speed 1 inside, c_out outside), angular number l.

    Matching psi and d_r psi at r = a: k1 j_l'(k1 a)/j_l(k1 a) = k2 h_l'(k2 a)/h_l(k2 a),
    k1 = omega, k2 = omega / c_out, h_l = j_l + i y_l (outgoing for e^{-i omega t}).
    """
    from scipy.special import spherical_jn, spherical_yn

    def f(w):
        k1, k2 = w, w / c_out
        j, jp = spherical_jn(l, k1 * a), spherical_jn(l, k1 * a, derivative=True)
        hh = spherical_jn(l, k2 * a) + 1j * spherical_yn(l, k2 * a)
        hp = spherical_jn(l, k2 * a, derivative=True) + 1j * spherical_yn(l, k2 * a, derivative=True)
        return k1 * jp * hh - k2 * hp * j

    w = complex(omega0)
    for _ in range(100):  # secant iteration
        w1 = w * (1 + 1e-7)
        fw, f1 = f(w), f(w1)
        step = fw * (w1 - w) / (f1 - fw)
        w -= step
        if abs(step) < 1e-14 * abs(w):
            break
    return w


# ------------------------------------------------------------------------------ PML version
def _stretch(x, x0, width, beta):
    """Complex coordinate x~ and stretch factor s = dx~/dx for a PML starting at x0 (>= 0 side)."""
    d = np.clip(x - x0, 0, None) / width
    s = 1.0 + 1j * beta * d**2
    xt = x + 1j * beta * width * d**3 / 3.0
    return xt, s


def pml_operators(g: Grid, m, width, beta):
    """Complex-symmetric (K, Mw) for -div(grad) + m^2/r^2 with PML layers of given width at r = rmax and
    |z| = zmax, in r-weighted form: K A = omega^2 Mw (1/c^2) A. Dirichlet A = 0 behind the layers."""
    nr, nz, dr, dz = g.nr, g.nz, g.dr, g.dz
    r0, z0 = g.rmax - width, g.zmax - width
    rc, src = _stretch(g.r, r0, width, beta)                       # cell centres
    rf, srf = _stretch(np.arange(nr + 1) * dr, r0, width, beta)    # radial faces
    zc_abs = np.abs(g.z)
    _, szc = _stretch(zc_abs, z0, width, beta)
    zf = -g.zmax + np.arange(nz + 1) * dz
    _, szf = _stretch(np.abs(zf), z0, width, beta)

    RC, SR = rc[None, :], src[None, :]
    SZ = szc[:, None]
    # face coefficients
    aE = (rf[1:] / srf[1:])[None, :] * SZ / dr**2 * dr * dz          # east faces of each cell
    aW = (rf[:-1] / srf[:-1])[None, :] * SZ / dr**2 * dr * dz
    aN = (RC * SR) / szf[1:, None] / dz**2 * dr * dz               # north faces (z + dz/2)
    aS = (RC * SR) / szf[:-1, None] / dz**2 * dr * dz
    idx = np.arange(nr * nz).reshape(nz, nr)
    diag = aE + aW + aN + aS
    diag[:, -1] += aE[:, -1]; diag[0, :] += aS[0, :]; diag[-1, :] += aN[-1, :]   # Dirichlet ghosts
    diag = diag + m**2 * SR * SZ / RC * dr * dz
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    i, j = idx[:, :-1].ravel(), idx[:, 1:].ravel(); c = aE[:, :-1].ravel()
    rows += [i, j]; cols += [j, i]; vals += [-c, -c]
    i, j = idx[:-1, :].ravel(), idx[1:, :].ravel(); c = aN[:-1, :].ravel()
    rows += [i, j]; cols += [j, i]; vals += [-c, -c]
    n = nr * nz
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    Mw = (RC * SR * SZ * dr * dz).ravel()
    return K, Mw


def resonance_pml(g: Grid, c2, m, omega0, width, beta, A0=None, tol=1e-13, max_iter=50):
    """Complex resonance nearest omega0 with PML boundaries. Returns (omega, A)."""
    K, Mw = pml_operators(g, m, width, beta)
    M = sp.diags(Mw / c2.ravel())
    x = (np.ones(g.R.size) if A0 is None else A0.ravel()).astype(complex)
    w2 = complex(omega0) ** 2
    lu = spla.splu((K - w2 * M).tocsc())
    for it in range(max_iter):
        y = lu.solve(M @ x)
        x = y / np.sqrt(y @ (M @ y))
        w2_new = (x @ (K @ x)) / (x @ (M @ x))
        if abs(w2_new - w2) < tol * abs(w2):
            w2 = w2_new
            break
        if it % 8 == 7:                                   # refresh the shift occasionally
            lu = spla.splu((K - w2_new * M).tocsc())
        w2 = w2_new
    w = np.sqrt(w2)
    w = w if w.real > 0 else -w
    return complex(w), x.reshape(g.shape)
