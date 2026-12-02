"""M2: linear stability of the M1 clinon bag, wave and bag coupled (Firth-Skryabin type).

Dynamics behind the M1 energy (complex scalar wave psi, normalised inclination h):

  wave:  d_t( psi_t / c^2 ) = Lap psi,                      c^2 = 1 + alpha h
  bag:   mu h_tt = Lap Pi,   Pi = 2(h - 1) - 2 xi^2 Lap h + (alpha/2) |psi_t|^2 / c^4
         (labels conserved: h changes only by flux, d_t h = -div j, mu j_t = -grad Pi;
          in the vacuum this is the segregation wave, c_H^2 = 2/mu, with Korteweg dispersion)

The M1 bag is the stationary state psi = A e^{i(m phi - omega t)}, with N = omega Int A^2/c^2 dV.

Perturbation with azimuthal number J (Firth & Skryabin, PRL 79, 2450 (1997)):
  psi = e^{i(m phi - omega t)} [ A + u e^{i J phi + lam t} + conj(v) e^{-i J phi + conj(lam) t} ]
  h   = h0 + eta e^{i J phi + lam t} + c.c.
Linearising gives a generalised eigenproblem  lam B X = C X  for X = (u, v, eta, lam u, lam v, lam eta).
Re(lam) > 0 is instability.

Saturated region: where h0 = 0 the bound is active, so eta = 0 there (strict complementarity), and
there is no composition flux into it (zero-flux condition on Pi at the contact line).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .clinon_rz import Grid, stiffness


def _pointwise_laplacian(g: Grid, K, k):
    """L_k u = (1/r)d_r(r d_r u) + d_z^2 u - k^2 u / r^2, as a sparse matrix (pointwise form)."""
    dV = g.dV.ravel()
    return -sp.diags(1.0 / dV) @ (K + sp.diags(k**2 * dV / g.R.ravel() ** 2))


def build(g: Grid, h0, A_norm, omega, N, alpha, m, xi, mu, J, contact_tol=1e-8, floor_eps=None):
    """Assemble (B, C, free_index) for azimuthal number J.

    floor_eps: if the bag was computed with the smooth floor, pass the same eps. Then h0 > 0
    everywhere, every cell is free, and Pi gains eps * eta / h0.
    """
    n = g.nr * g.nz
    K = stiffness(g)
    c2 = (1.0 + alpha * h0).ravel()
    A = (np.sqrt(N / omega) * A_norm).ravel()      # Int A^2/c^2 = N/omega
    kap = alpha / c2**2                              # -d(1/c^2)/dh

    free = h0.ravel() > (-1.0 if floor_eps else contact_tol)
    fidx = np.flatnonzero(free)
    cidx = np.flatnonzero(~free)
    f = fidx.size
    P = sp.csr_matrix((np.ones(f), (np.arange(f), fidx)), shape=(f, n))   # restriction to free cells

    Lp = _pointwise_laplacian(g, K, m + J)
    Lm = _pointwise_laplacian(g, K, m - J)
    LJ = _pointwise_laplacian(g, K, J)
    LD = (P @ LJ @ P.T).tocsr()                      # eta = 0 on contact cells (Dirichlet)
    # Zero flux into the contact region: drop those face couplings from the diagonal as well.
    Kfc = K[fidx][:, cidx]
    dVf = g.dV.ravel()[fidx]
    leak = np.asarray(-Kfc.sum(axis=1)).ravel()      # sum of face coefficients to contact cells
    LN = (LD - sp.diags(leak / dVf)).tocsr()

    I_n, I_f = sp.identity(n, format="csr"), sp.identity(f, format="csr")
    Z = None
    w = omega
    Af, c2f = A[fidx], c2[fidx]
    D = sp.diags

    # Rows of C
    row_u = [Z, Z, Z, I_n, Z, Z]
    row_v = [Z, Z, Z, Z, I_n, Z]
    row_e0 = [Z, Z, Z, Z, Z, I_f]
    PT = P.T
    row_a = [Lp + D(w**2 / c2), Z, -w**2 * D(kap * A) @ PT, D(2j * w / c2), Z, -1j * w * D(kap * A) @ PT]
    row_b = [Z, Lm + D(w**2 / c2), -w**2 * D(kap * A) @ PT, Z, D(-2j * w / c2), 1j * w * D(kap * A) @ PT]
    # Pi = (2 - 2 xi^2 LD - alpha^2 w^2 A^2 / c^6) eta + (alpha/2) i w (A/c^4) P (a - i w u - b - i w v)
    q = 0.5 * alpha * 1j * w * Af / c2f**2
    Pi_eta = 2.0 * I_f - 2.0 * xi**2 * LD - D(alpha**2 * w**2 * Af**2 / c2f**3)
    if floor_eps:
        Pi_eta = Pi_eta + D(floor_eps / h0.ravel()[fidx])
    row_e = [LN @ D(q * (-1j * w)) @ P, LN @ D(q * (-1j * w)) @ P, LN @ Pi_eta,
             LN @ D(q) @ P, LN @ D(-q) @ P, Z]
    C = sp.bmat([row_u, row_v, row_e0, row_a, row_b, row_e], format="csc").astype(complex)
    Bd = np.concatenate([np.ones(2 * n + f), 1.0 / c2, 1.0 / c2, mu * np.ones(f)])
    B = sp.diags(Bd).tocsc()
    return B, C, fidx


def spectrum(B, C, shifts, k=24):
    """Eigenvalues of lam B X = C X near each shift (shift-invert). Returns unique eigenvalues."""
    out = []
    for s in shifts:
        try:
            lam = spla.eigs(C, k=k, M=B, sigma=s, which="LM", return_eigenvectors=False, tol=1e-9)
            out.append(lam)
        except Exception:  # ARPACK non-convergence near a shift: skip that shift
            continue
    lam = np.concatenate(out) if out else np.array([])
    return np.unique(np.round(lam, 8))


def growth(lam, floor=0.0):
    """Largest real part, ignoring eigenvalues within `floor` of zero (neutral and zero modes)."""
    lam = lam[np.abs(lam) > floor]
    return float(lam.real.max()) if lam.size else 0.0
