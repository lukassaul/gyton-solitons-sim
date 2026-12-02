import json

import numpy as np
import pytest

from gyronsim import runner
from gyronsim.viz import diagnostics, fields, sphere, validation, vtk


def test_sphere_moments_roundtrip():
    """rho(s) built from (n, D, Q) must give back exactly (n, D, Q) under quadrature."""
    rng = np.random.default_rng(0)
    n = 2.0
    D = 0.3 * rng.standard_normal(3)
    A = 0.1 * rng.standard_normal((3, 3))
    Q = (A + A.T) / 2
    Q -= np.trace(Q) / 3 * np.eye(3)
    # Gauss-Legendre in cos(theta) x uniform in phi: exact for these low-degree polynomials.
    x, wx = np.polynomial.legendre.leggauss(8)
    phi = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    X, P = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1 - X**2)
    s = np.stack([st * np.cos(P), st * np.sin(P), X], -1).reshape(-1, 3)
    w = (wx[:, None] * np.full(16, 2 * np.pi / 16)[None, :]).ravel()
    rho = sphere.rho_on_sphere(n, D, Q, s)
    n2, D2, Q2 = sphere.moments_from_samples(rho, s, w)
    assert n2 == pytest.approx(n, rel=1e-12)
    np.testing.assert_allclose(D2, D, atol=1e-12)
    np.testing.assert_allclose(Q2, Q, atol=1e-12)


def test_vtk_layout(tmp_path):
    nx, ny, nz = 3, 4, 5
    a = np.arange(nx * ny * nz, dtype=float).reshape(nx, ny, nz)
    v = np.stack([a, 2 * a, 3 * a], -1)
    p = vtk.write_structured_points(tmp_path / "f.vtk", (0, 0, 0), (1, 1, 1), {"a": a}, {"v": v})
    raw = p.read_bytes()
    assert b"DIMENSIONS 3 4 5" in raw
    i = raw.index(b"LOOKUP_TABLE default\n") + len(b"LOOKUP_TABLE default\n")
    vals = np.frombuffer(raw[i:i + 4 * a.size], ">f4")
    # x fastest: second value is a[1,0,0]
    assert vals[0] == a[0, 0, 0] and vals[1] == a[1, 0, 0] and vals[nx] == a[0, 1, 0]


def test_vtk_rejects_mismatched_grids(tmp_path):
    with pytest.raises(ValueError):
        vtk.write_structured_points(tmp_path / "f.vtk", (0, 0, 0), (1, 1, 1),
                                    {"a": np.zeros((2, 2, 2)), "b": np.zeros((3, 2, 2))})


def test_plots_write_files(tmp_path):
    k = np.linspace(0.1, 2, 8)
    validation.plot_dispersion(k, {"sound": k * 1.001}, {"sound": lambda q: q}, tmp_path / "d.png")
    t = np.linspace(0, 5, 50)
    validation.plot_decay(t, np.exp(-0.3 * t) * np.cos(4 * t), 0.3, tmp_path / "l.png")
    h = np.array([0.4, 0.2, 0.1])
    validation.plot_convergence(h, 3 * h**2, tmp_path / "c.png", expected_order=2)
    assert validation.convergence_order(h, 3 * h**2) == pytest.approx(2.0)
    r = np.linspace(0, 2, 20)
    z = np.linspace(-2, 2, 40)
    R, Z = np.meshgrid(r, z)
    ring = np.exp(-((R - 1) ** 2 + Z**2) / 0.1)
    fields.plot_rz(r, z, {"n": 1 - ring, "dH": -ring}, tmp_path / "rz.png",
                   flow=(Z * ring, -(R - 1) * ring), diverging=("dH",))
    fields.plot_branch(np.linspace(1, 3, 10), np.linspace(1, 3, 10) ** 1.5, tmp_path / "b.png",
                       stable=np.arange(10) < 6)
    fields.plot_spectrum({0: np.array([-0.1 + 1j, -0.1 - 1j]), 2: np.array([0.05 + 0.5j])},
                         tmp_path / "s.png")
    sphere.plot_sphere_maps([("vacuum", 1.0, [0, 0, 0], np.zeros((3, 3))),
                             ("core", 1.0, [0, 0, 0.25], np.zeros((3, 3)))], tmp_path / "sph.png")
    for f in ["d", "l", "c", "rz", "b", "s", "sph"]:
        assert (tmp_path / f"{f}.png").stat().st_size > 1000


def test_runner_writes_history_plot(tmp_path):
    cfg = {"run": {"name": "t", "solver": "decay", "dt": 0.01, "n_steps": 50,
                   "checkpoint_every": 25, "diag_every": 5, "outdir": str(tmp_path)},
           "params": {"lam": 1.0}}
    runner.run(cfg, resume=False, log=lambda *a: None)
    assert (tmp_path / "t" / "history.png").exists()
    # conserved-quantity detection
    s = json.loads((tmp_path / "t" / "summary.json").read_text())
    s["history"] = [dict(h, energy=1.0 + 1e-9 * h["step"]) for h in s["history"]]
    diagnostics.plot_history(s, tmp_path / "h2.png")
    assert (tmp_path / "h2.png").exists()
