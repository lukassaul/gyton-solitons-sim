"""M1: stationary clinon (saturated bag soliton) on the axisymmetric (r, z) grid.

Model (claude/m0b-clinon-scaling.md, built on claude/operational-equations.md):

  - Inclination field, normalised: h(r, z) = H / (X0 n), vacuum h = 1, bounded below by 0
    (saturation: only tumblers left).
  - Light speed: c^2 = 1 + alpha h  (units c_in = 1), so the index contrast is n_r^2 = 1 + alpha.
  - Trapped mode: psi = A(r, z) exp(i(m phi - omega t)), scalar stand-in for the transverse
    spin wave (prefactors only; see M0b caveat 3). Stationary wave equation
        -(1/r) d_r(r d_r A) - d_z^2 A + (m^2/r^2) A = (omega^2 / c^2) A.
  - Energy at fixed wave action N:
        F[h] = N omega[h] + Int [ (h - 1)^2 + xi^2 |grad h|^2 ] dV,   dV = r dr dz
    (energy density unit P_b, 2 pi absorbed into N).
  - Stationarity in h, with the bound h >= 0, is an obstacle problem:
        (1 - xi^2 Lap) h = 1 - S,   S = N omega alpha |A|^2 / (4 c^4),   h >= 0,
    with A normalised so Int |A|^2 / c^2 dV = 1.

The self-consistent bag is found by alternating: trapped mode for the current h (sparse
generalised eigenproblem, most localised eigenvector near the expected frequency), then the
obstacle problem for h (projected SOR), with damping.

Grid: cell-centred, r_i = (i + 1/2) dr on [0, Rmax], z_j on [-Zmax, Zmax]. A = 0 on the outer
faces (a large box: leaky modes become quasi-bound; the leak is estimated separately). h = 1 on
the outer faces; the axis is a natural (zero-flux) boundary for both.
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------------------------- grid
@dataclass
class Grid:
    nr: int
    nz: int
    rmax: float
    zmax: float
    r: np.ndarray = field(init=False)
    z: np.ndarray = field(init=False)
    dr: float = field(init=False)
    dz: float = field(init=False)

    def __post_init__(self):
        self.dr = self.rmax / self.nr
        self.dz = 2 * self.zmax / self.nz
        self.r = (np.arange(self.nr) + 0.5) * self.dr
        self.z = -self.zmax + (np.arange(self.nz) + 0.5) * self.dz

    @property
    def shape(self):
        return (self.nz, self.nr)  # arrays indexed [iz, ir]

    @property
    def R(self):
        return np.broadcast_to(self.r[None, :], self.shape)

    @property
    def dV(self):
        """Volume weight r dr dz per cell (2 pi dropped)."""
        return self.R * self.dr * self.dz

    def integrate(self, f):
        return float(np.sum(f * self.dV))


def stiffness(g: Grid):
    """Sparse matrix of the r-weighted operator -div(r grad u) (times dr dz), u = 0 on outer faces.

    Symmetric positive definite. Ordering: k = iz * nr + ir.
    """
    nr, nz, dr, dz = g.nr, g.nz, g.dr, g.dz
    rf = np.arange(nr + 1) * dr                      # face radii, rf[0] = 0 (axis)
    aE = rf[1:] / dr**2 * dr * dz                    # east face of cell i
    aW = rf[:-1] / dr**2 * dr * dz                   # west face (0 at axis)
    aZ = g.r / dz**2 * dr * dz                       # north/south faces
    idx = np.arange(nr * nz).reshape(nz, nr)
    diag = np.zeros((nz, nr))
    rows, cols, vals = [], [], []

    # radial couplings
    diag += aW[None, :] + aE[None, :]
    diag[:, -1] += aE[-1]                            # Dirichlet at r = rmax: ghost = -u -> 2 aE
    i, j = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    c = np.broadcast_to(aE[None, :-1], (nz, nr - 1)).ravel()
    rows += [i, j]; cols += [j, i]; vals += [-c, -c]
    # axial couplings
    diag += 2 * aZ[None, :]
    diag[0, :] += aZ                                 # Dirichlet at z = +-zmax
    diag[-1, :] += aZ
    i, j = idx[:-1, :].ravel(), idx[1:, :].ravel()
    c = np.broadcast_to(aZ[None, :], (nz - 1, nr)).ravel()
    rows += [i, j]; cols += [j, i]; vals += [-c, -c]

    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    n = nr * nz
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


# ------------------------------------------------------------------------------ the mode
def modes(g: Grid, c2: np.ndarray, m: int, sigma: float, k: int = 8, K=None):
    """Eigenpairs of  K A + (m^2/r) A dV = omega^2 (r/c^2) A dV  nearest omega^2 = sigma.

    Returns (omega array, list of A arrays normalised to Int |A|^2/c^2 dV = 1).
    """
    K = stiffness(g) if K is None else K
    dV = g.dV.ravel()
    Kt = K + sp.diags(m**2 / g.R.ravel()**2 * dV)
    M = sp.diags(dV / c2.ravel())
    w2, vecs = spla.eigsh(Kt, k=k, M=M, sigma=sigma, which="LM")
    order = np.argsort(w2)
    out_w, out_A = [], []
    for o in order:
        A = vecs[:, o].reshape(g.shape)
        A = A / np.sqrt(g.integrate(A**2 / c2))
        out_w.append(np.sqrt(max(w2[o], 0.0)))
        out_A.append(A)
    return np.array(out_w), out_A


def localisation(g: Grid, A, c2, inside):
    """Fraction of the mode's norm inside the region `inside` (boolean array)."""
    return g.integrate(np.where(inside, A**2 / c2, 0.0))


def trapped_mode(g, h, alpha, m, omega_guess, K=None, k=10):
    """The most localised mode (largest norm fraction where h < 0.5) near omega_guess."""
    c2 = 1.0 + alpha * h
    inside = h < 0.5
    ws, As = modes(g, c2, m, sigma=omega_guess**2, k=k, K=K)
    fr = np.array([localisation(g, A, c2, inside) for A in As])
    best = int(np.argmax(fr))
    return ws[best], As[best], fr[best]


# ------------------------------------------------------------------------- the obstacle
def solve_obstacle(g: Grid, rhs, xi, h0=None, sweeps=400, omega_sor=1.8, tol=1e-9):
    """Solve (1 - xi^2 Lap) h = rhs with h >= 0, h = 1 on outer faces, by red-black projected SOR.

    Discrete form: (diag(dV) + xi^2 K) h = rhs dV + boundary terms, h >= 0.
    Returns (h, final max update).
    """
    nr, nz, dr, dz = g.nr, g.nz, g.dr, g.dz
    rf = np.arange(nr + 1) * dr
    aE = np.broadcast_to((rf[1:] / dr**2 * dr * dz)[None, :], g.shape) * xi**2
    aW = np.broadcast_to((rf[:-1] / dr**2 * dr * dz)[None, :], g.shape) * xi**2
    aZ = np.broadcast_to((g.r / dz**2 * dr * dz)[None, :], g.shape) * xi**2
    dV = g.dV
    D = dV + aE + aW + 2 * aZ
    # Dirichlet h = 1 on outer faces (ghost = 2 - h): diag += a, rhs += 2a
    b = rhs * dV
    D = D.copy(); b = b.copy()
    D[:, -1] += aE[:, -1]; b[:, -1] += 2 * aE[:, -1]
    D[0, :] += aZ[0, :]; b[0, :] += 2 * aZ[0, :]
    D[-1, :] += aZ[-1, :]; b[-1, :] += 2 * aZ[-1, :]

    h = np.ones(g.shape) if h0 is None else h0.copy()
    I, J = np.meshgrid(np.arange(nz), np.arange(nr), indexing="ij")
    colours = [(I + J) % 2 == 0, (I + J) % 2 == 1]
    delta = np.inf
    for _ in range(sweeps):
        delta = 0.0
        for mask in colours:
            nb = np.zeros(g.shape)
            nb[:, :-1] += aE[:, :-1] * h[:, 1:]
            nb[:, 1:] += aW[:, 1:] * h[:, :-1]
            nb[:-1, :] += aZ[:-1, :] * h[1:, :]
            nb[1:, :] += aZ[1:, :] * h[:-1, :]
            gs = (b + nb) / D
            new = np.maximum(0.0, h + omega_sor * (gs - h))
            d = np.abs(new - h)[mask].max()
            delta = max(delta, d)
            h = np.where(mask, new, h)
        if delta < tol:
            break
    return h, delta


# ------------------------------------------------------------------- the smooth floor
def floor_energy_density(h, eps):
    """Smooth floor: eps (h ln h - h + 1). Convex, zero at h = 1, slope -> -inf as h -> 0.

    Physically: the mixing entropy of the labels at a small effective temperature eps, which
    keeps h > 0 everywhere and replaces the hard bound h >= 0 (recovered as eps -> 0).
    """
    return eps * (h * np.log(h) - h + 1.0)


def solve_floor(g: Grid, S, xi, eps, h0=None, K=None, tol=1e-10, max_newton=80):
    """Solve (h - 1) - xi^2 Lap h + (eps/2) ln h = -S, h = 1 on outer faces, h > 0.

    Newton in phi = ln h (so h = e^phi > 0 always), with a backtracking line search.
    r-weighted form, q = e^phi - 1 vanishing on the outer faces:
        R(phi) = (dV + xi^2 K) q + dV ((eps/2) phi + S) = 0,
        dR/dphi = (dV + xi^2 K) diag(e^phi) + dV eps/2.
    """
    K = stiffness(g) if K is None else K
    dV = g.dV.ravel()
    A0 = (sp.diags(dV) + xi**2 * K).tocsr()
    phi = np.log(np.maximum((np.ones(g.shape) if h0 is None else h0).ravel(), 1e-300))
    s = S.ravel()

    def resid(p):
        return A0 @ np.expm1(p) + dV * (0.5 * eps * p + s)

    R = resid(phi)
    for _ in range(max_newton):
        if np.max(np.abs(R / dV)) < tol:
            break
        Jm = A0 @ sp.diags(np.exp(phi)) + sp.diags(0.5 * eps * dV)
        dphi = spla.spsolve(Jm.tocsc(), -R)
        t, r0 = 1.0, np.linalg.norm(R / dV)
        while t > 1e-4:
            Rn = resid(phi + t * dphi)
            if np.linalg.norm(Rn / dV) < (1 - 1e-4 * t) * r0:
                break
            t *= 0.5
        phi = phi + t * dphi
        R = resid(phi)
    return np.exp(phi).reshape(g.shape)


# ---------------------------------------------------------------------------- the bag
@dataclass
class BagResult:
    h: np.ndarray
    A: np.ndarray
    omega: float
    N: float
    energy_wave: float
    energy_bag: float
    localisation: float
    iterations: int
    converged: bool
    history: list

    @property
    def energy(self):
        return self.energy_wave + self.energy_bag


def bag_energy(g, h, xi, eps=None):
    gr = np.gradient(h, g.dr, axis=1)
    gz = np.gradient(h, g.dz, axis=0)
    e = (h - 1.0) ** 2 + xi**2 * (gr**2 + gz**2)
    if eps:
        e = e + floor_energy_density(h, eps)
    return g.integrate(e)


def seed_torus(g, R0, a0):
    """h = 0 inside a torus of major radius R0 and minor radius a0 (a ball if R0 = 0), smoothed."""
    d = np.sqrt((g.R - R0) ** 2 + g.z[:, None] ** 2)
    return 0.5 * (1 + np.tanh((d - a0) / (0.5 * max(g.dr, g.dz))))


def solve_bag(g, alpha, m, N, xi, h0, omega_guess, damping=0.3, max_iter=200, tol=1e-6,
              anderson=6, etol=3e-3, window=20, floor_eps=None, log=None):
    """Self-consistent bag at fixed wave action N. Returns BagResult.

    floor_eps: None for the hard bound h >= 0 (obstacle problem); a positive number for the
    smooth floor eps (h ln h - h + 1), which keeps h > 0 and the problem smooth.

    Fixed-point map G(h) = obstacle solution for the current trapped mode. Iterated with
    Anderson acceleration of depth `anderson` (0 = plain damped iteration), projected onto h >= 0.
    """
    K = stiffness(g)
    h = h0.copy()
    omega = omega_guess
    hist = []
    converged = False
    Hs, Fs = [], []  # Anderson history of iterates and residuals (flattened)
    for it in range(1, max_iter + 1):
        omega, A, loc = trapped_mode(g, h, alpha, m, omega, K=K)
        c2 = 1.0 + alpha * h
        S = N * omega * alpha * A**2 / (4 * c2**2)
        if floor_eps:
            h_new = solve_floor(g, S, xi, floor_eps, h0=h, K=K)
        else:
            h_new, _ = solve_obstacle(g, 1.0 - S, xi, h0=h)
        f = (h_new - h).ravel()
        dh = float(np.max(np.abs(f)))
        if anderson:
            Hs.append(h.ravel().copy()); Fs.append(f.copy())
            Hs, Fs = Hs[-(anderson + 1):], Fs[-(anderson + 1):]
            if len(Fs) > 1:
                dF = np.array([Fs[i + 1] - Fs[i] for i in range(len(Fs) - 1)]).T
                dH = np.array([Hs[i + 1] - Hs[i] for i in range(len(Hs) - 1)]).T
                gamma = np.linalg.lstsq(dF, f, rcond=None)[0]
                x = h.ravel() + damping * f - (dH + damping * dF) @ gamma
            else:
                x = h.ravel() + damping * f
            h = np.clip(x.reshape(g.shape), 1e-12 if floor_eps else 0.0, None)
        else:
            h = (1 - damping) * h + damping * h_new
        Ew, Eb = N * omega, bag_energy(g, h, xi, floor_eps)
        hist.append({"it": it, "omega": float(omega), "E": float(Ew + Eb), "dh": dh, "loc": float(loc)})
        if log:
            log(f"it {it:3d}  omega {omega:.6f}  E {Ew + Eb:.6f}  dh {dh:.2e}  loc {loc:.3f}")
        if dh < tol:
            converged = True
            break
        # Cells at the contact line can flip across h = 0 indefinitely, leaving a max-norm floor.
        # Stationarity is judged by energy and frequency settling over a window instead.
        if etol and it >= window + 10:
            Es = [x["E"] for x in hist[-window:]]
            ws = [x["omega"] for x in hist[-window:]]
            if (max(Es) - min(Es)) / abs(Es[-1]) < etol and (max(ws) - min(ws)) / ws[-1] < etol:
                converged = True
                break
        if loc < 0.2:  # the bag has dissolved: below threshold
            break
    omega, A, loc = trapped_mode(g, h, alpha, m, omega, K=K)
    return BagResult(h, A, omega, N, N * omega, bag_energy(g, h, xi, floor_eps), loc, it, converged, hist)
