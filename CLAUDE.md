# Instructions for agents working in this repo

- Before starting, read the gyrons Project doc `claude/simulation-plan.md`. It holds the model basis, the open decisions and the milestones. Work on one milestone at a time.
- Physics decisions (the form and location of the gradient energy, new interaction terms such as U_SH) belong to the user. Do not settle them in code; make them config options and flag the choice.
- Every solver gets validation tests in `tests/` against exact results (dispersion relations, Landau damping, exact precession, conservation to round-off, convergence). A solver without passing tests produces no physics results.
- Track energy and every Casimir (circulation, helicity, label numbers) in each run, and write them to `summary.json`.
- A physics result counts only if it converges under refinement (grid, time step, spectral truncation).
- Keep runs config-driven and checkpointed; the user runs the large ones on a Debian 12 laptop (4 cores, 62 GB RAM, numba 0.56, no usable GPU).
- After each milestone, add a short results note to the Project.
