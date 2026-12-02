"""Validation of the M1 axisymmetric solver against exact results."""

import numpy as np
import pytest
from scipy.special import jn_zeros

from gyronsim.solvers import clinon_rz as cr


def _cylinder_omega(m, R, Z):
    return np.hypot(jn_zeros(m, 1)[0] / R, np.pi / (2 * Z))


@pytest.mark.parametrize("m", [1, 3])
def test_mode_matches_bessel_cylinder(m):
    """Uniform medium in a Dirichlet cylinder: omega = sqrt((j_m1/R)^2 + (pi/2Z)^2)."""
    g = cr.Grid(nr=60, nz=60, rmax=1.0, zmax=1.0)
    w, _ = cr.modes(g, np.ones(g.shape), m, sigma=0.0, k=3)
    assert w[0] == pytest.approx(_cylinder_omega(m, 1.0, 1.0), rel=2e-3)


def test_mode_second_order_convergence():
    errs, hs = [], []
    for n in (20, 40, 80):
        g = cr.Grid(nr=n, nz=n, rmax=1.0, zmax=1.0)
        w, _ = cr.modes(g, np.ones(g.shape), 2, sigma=0.0, k=2)
        errs.append(abs(w[0] - _cylinder_omega(2, 1.0, 1.0)))
        hs.append(1.0 / n)
    order = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    assert 1.8 < order < 2.3


def test_speed_scaling():
    """c^2 = const * (1 + alpha) everywhere rescales omega by sqrt(1 + alpha)."""
    g = cr.Grid(nr=30, nz=30, rmax=1.0, zmax=1.0)
    w0, _ = cr.modes(g, np.ones(g.shape), 1, sigma=0.0, k=1)
    w1, _ = cr.modes(g, 4.0 * np.ones(g.shape), 1, sigma=0.0, k=1)
    assert w1[0] == pytest.approx(2.0 * w0[0], rel=1e-10)


def test_obstacle_trivial_and_bound():
    g = cr.Grid(nr=30, nz=60, rmax=3.0, zmax=3.0)
    h, _ = cr.solve_obstacle(g, np.ones(g.shape), xi=0.3)
    np.testing.assert_allclose(h, 1.0, atol=1e-6)          # no forcing: vacuum
    rhs = np.where(np.hypot(g.R, g.z[:, None]) < 1.0, -5.0, 1.0)
    h, _ = cr.solve_obstacle(g, rhs, xi=0.3)
    assert h.min() >= 0.0                                   # the bound holds
    assert h[g.shape[0] // 2, 0] == pytest.approx(0.0, abs=1e-8)   # saturated at the centre
    assert h[0, -1] > 0.9                                   # vacuum far away


def test_obstacle_kkt():
    """Where h > 0 the equation holds; where h = 0 the residual pushes downward (>= 0 sense)."""
    g = cr.Grid(nr=25, nz=50, rmax=3.0, zmax=3.0)
    rhs = 1.0 - 4.0 * np.exp(-(g.R**2 + g.z[:, None] ** 2))
    xi = 0.4
    h, _ = cr.solve_obstacle(g, rhs, xi, sweeps=4000, tol=1e-12)
    lap = (np.gradient(np.gradient(h, g.dz, axis=0), g.dz, axis=0)
           + np.gradient(g.R * np.gradient(h, g.dr, axis=1), g.dr, axis=1) / g.R)
    res = h - xi**2 * lap - rhs
    # The Laplacian jumps across the contact line, so test away from it (3 cells).
    contact = h <= 1e-3
    near = contact.copy()
    for _ in range(3):
        near[1:] |= near[:-1].copy(); near[:-1] |= near[1:].copy()
        near[:, 1:] |= near[:, :-1].copy(); near[:, :-1] |= near[:, 1:].copy()
    inner = np.zeros_like(h, bool)
    inner[3:-3, 3:-3] = True
    assert contact.any()
    assert np.abs(res[inner & ~near]).max() < 0.02          # equation holds where h > 0
    assert res[inner & contact].min() > -1e-6              # bound active only where pushed down


def test_smooth_floor_solver():
    g = cr.Grid(nr=30, nz=60, rmax=3.0, zmax=3.0)
    h = cr.solve_floor(g, np.zeros(g.shape), xi=0.3, eps=0.05)
    np.testing.assert_allclose(h, 1.0, atol=1e-10)                 # no forcing: vacuum
    S = 4.0 * np.exp(-(g.R**2 + g.z[:, None] ** 2))
    h = cr.solve_floor(g, S, xi=0.3, eps=0.05)
    assert h.min() > 0 and h.min() < 1e-6                          # deep but positive core
    lap = (np.gradient(np.gradient(h, g.dz, axis=0), g.dz, axis=0)
           + np.gradient(g.R * np.gradient(h, g.dr, axis=1), g.dr, axis=1) / g.R)
    res = (h - 1) - 0.09 * lap + 0.025 * np.log(h) + S
    assert np.abs(res[3:-3, 3:-3]).max() < 0.05 * np.abs(S).max()  # equation holds (O(dx^2) check)
