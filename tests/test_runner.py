import numpy as np

from gyronsim import runner


def _cfg(tmp_path, n_steps=100):
    return {
        "run": {"name": "t", "solver": "decay", "dt": 0.01, "n_steps": n_steps,
                "checkpoint_every": 30, "diag_every": 10, "outdir": str(tmp_path)},
        "params": {"lam": 2.0, "n": 4},
    }


def test_exact_solution(tmp_path):
    state, hist = runner.run(_cfg(tmp_path), resume=False, log=lambda *a: None)
    u0 = np.linspace(1.0, 2.0, 4)
    np.testing.assert_allclose(state["u"], u0 * np.exp(-2.0 * 1.0), rtol=1e-12)
    assert hist[0]["step"] == 0 and hist[-1]["step"] == 100


def test_resume_matches_uninterrupted(tmp_path):
    full, _ = runner.run(_cfg(tmp_path / "a"), resume=False, log=lambda *a: None)
    runner.run(_cfg(tmp_path / "b", n_steps=60), resume=False, log=lambda *a: None)
    resumed, hist = runner.run(_cfg(tmp_path / "b"), resume=True, log=lambda *a: None)
    np.testing.assert_array_equal(full["u"], resumed["u"])
    steps = [h["step"] for h in hist]
    assert steps == sorted(set(steps))  # no duplicated history after resume
