"""Trivial test solver: u' = -lam*u, integrated exactly. Used to test the runner."""

import numpy as np


class ExponentialDecay:
    def __init__(self, params):
        self.lam = float(params.get("lam", 1.0))
        self.n = int(params.get("n", 8))

    def init_state(self):
        return {"u": np.linspace(1.0, 2.0, self.n)}

    def step(self, state, dt):
        return {"u": state["u"] * np.exp(-self.lam * dt)}

    def diagnostics(self, state):
        return {"sum_u": float(state["u"].sum())}
