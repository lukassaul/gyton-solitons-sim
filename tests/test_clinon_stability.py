"""M2 operator checks: with no wave, every mode must be neutral and match the vacuum dispersion."""
import numpy as np
import pytest
from scipy.special import jn_zeros

from gyronsim.solvers import clinon_rz as cr, clinon_stability as cs


def test_vacuum_segregation_wave_is_neutral_and_matches_dispersion():
    g = cr.Grid(nr=24, nz=24, rmax=1.0, zmax=1.0)
    h0 = np.ones(g.shape); A = np.zeros(g.shape)
    mu, xi, J = 2.0, 0.1, 2
    B, C, _ = cs.build(g, h0, A, omega=1.0, N=0.0, alpha=3.0, m=3, xi=xi, mu=mu, J=J)
    k2 = (jn_zeros(J, 1)[0]) ** 2 + (np.pi / 2) ** 2
    w_exact = np.sqrt(2.0 / mu * (k2 + xi**2 * k2**2))
    lam = cs.spectrum(B, C, shifts=[1j * w_exact], k=6)
    assert np.abs(lam.real).max() < 1e-6                       # neutral
    assert np.min(np.abs(lam.imag - w_exact)) / w_exact < 0.02  # segregation wave at the right frequency


def test_vacuum_wave_sidebands_neutral():
    g = cr.Grid(nr=24, nz=24, rmax=1.0, zmax=1.0)
    B, C, _ = cs.build(g, np.ones(g.shape), np.zeros(g.shape), omega=1.0, N=0.0, alpha=3.0, m=2,
                       xi=0.1, mu=2.0, J=1)
    lam = cs.spectrum(B, C, shifts=[0.5j, 3j, -3j], k=10)
    assert np.abs(lam.real).max() < 1e-6
