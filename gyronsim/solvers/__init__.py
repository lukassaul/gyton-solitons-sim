"""Solver registry.

A solver is a class with:
    __init__(self, params: dict)
    init_state(self) -> dict[str, np.ndarray]
    step(self, state, dt) -> state
    diagnostics(self, state) -> dict[str, float]   # energy, Casimirs, ...
"""

from .decay import ExponentialDecay

SOLVERS = {
    "decay": ExponentialDecay,
}


def get(name):
    try:
        return SOLVERS[name]
    except KeyError:
        raise KeyError(f"unknown solver {name!r}; known: {sorted(SOLVERS)}") from None
