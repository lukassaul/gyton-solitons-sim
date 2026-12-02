"""Leak solver against the exact scalar resonance of a sphere (speed 1 inside, 3 outside)."""
import numpy as np
import pytest

from gyronsim.solvers import clinon_rz as cr, leak


@pytest.mark.parametrize("l", [6, 8])
def test_pml_matches_exact_sphere_resonance(l):
    a, cout = 3.0, 3.0
    w_ex = leak.sphere_resonance(a, cout, l, (l + 2.0) / a)
    g = cr.Grid(nr=120, nz=240, rmax=12.0, zmax=12.0)
    c2 = np.where(np.hypot(g.R, g.z[:, None]) < a, 1.0, cout**2)
    w, _ = leak.resonance_pml(g, c2, l, w_ex.real, width=4.0, beta=3.0)
    assert w.real == pytest.approx(w_ex.real, rel=2e-3)          # staircase sphere
    assert w.imag == pytest.approx(w_ex.imag, rel=0.03)          # the leak rate
