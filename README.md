# gyron-solitons-sim

Simulations of localized structures in the conservative-force (cold, mean-field) gyron model: a neutral vortex ring, a ring with a self-trapped inclination cavity, and the clinon.

The approach is to find stationary solutions directly, then simulate only to test their stability. The full plan, the open physics decisions and the milestones are in the gyrons Project doc `claude/simulation-plan.md`.

## Milestones

| | Milestone | Where it runs |
|---|---|---|
| M0 | Derrick/virial scaling of the energy functional | paper |
| M1 | Axisymmetric (r, z) stationary solver with continuation | workspace / laptop |
| M2 | Linear stability, e^{imφ} eigenproblems | workspace / laptop |
| M3 | Hermite–Fourier 1D1V toy plus validation | workspace |
| M4 | 3D pseudo-spectral solver (cold multi-fluid, then Hermite) | laptop |
| M5 | A few 3D stability runs | laptop |
| M6 | Kinetic cross-checks (geometric PIC or Hermite), optional | laptop |

## Layout

```
gyronsim/          package: runner, backends, solvers
gyronsim/solvers/  one module per solver
gyronsim/viz/      plots and VTK export (see below)
configs/           TOML run configurations
tests/             validation suite (pytest); must pass before any physics run
runs/              run outputs (git-ignored except summaries)
```

## Running

```bash
python3 -m venv --system-site-packages .venv && . .venv/bin/activate   # reuses Debian's numpy/numba
pip install -r requirements.txt
pytest                                   # validation suite
python -m gyronsim.runner configs/example.toml
```

A run writes checkpoints to `runs/<name>/` and resumes from the latest one if restarted. It ends with `summary.json` (conserved quantities and diagnostics over time). Push `summary.json` and the plots back; checkpoints stay local.

Python 3.11+ (uses `tomllib`). numba is used when present, plain numpy otherwise.

## Visualization (`gyronsim.viz`)

| Module | Shows | Used from |
|---|---|---|
| `diagnostics` | conserved quantities as relative drift, other diagnostics over time; written automatically as `history.png` at the end of every run | all runs |
| `validation` | numerical vs exact dispersion, damping against a predicted rate, convergence order | test suite, M3, M4 |
| `fields` | (r, z) colour maps mirrored about the axis with flow streamlines; solution branches (stable solid, unstable dashed); eigenvalue spectra and growth rate vs m | M1, M2 |
| `sphere` | the spin distribution rho(s_hat) at chosen points as Mollweide maps, from the l <= 2 moments, on a shared scale | M1, M4 |
| `vtk` | 3D snapshots as binary VTK for ParaView (`apt install paraview`) or pyvista | M4, M5 |

One style for every figure (`viz/style.py`): colour-blind-safe palette, viridis for magnitudes, a symmetric diverging map for signed deviations.
