"""Config-driven, checkpointed run loop.

Usage: python -m gyronsim.runner configs/<name>.toml

Config keys:
    [run]    name, solver, dt, n_steps, checkpoint_every, diag_every, outdir (default "runs")
    [params] passed unchanged to the solver
"""

import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from . import backend, solvers


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def _latest_checkpoint(outdir):
    cks = sorted(outdir.glob("checkpoint_*.npz"))
    return cks[-1] if cks else None


def save_checkpoint(outdir, step, state):
    path = outdir / f"checkpoint_{step:09d}.npz"
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, __step__=step, **state)
    tmp.replace(path)  # atomic: a killed run never leaves a half-written checkpoint
    for old in sorted(outdir.glob("checkpoint_*.npz"))[:-2]:
        old.unlink()   # keep the last two
    return path


def load_checkpoint(path):
    with np.load(path) as d:
        step = int(d["__step__"])
        state = {k: d[k] for k in d.files if k != "__step__"}
    return step, state


def run(cfg, resume=True, log=print):
    r = cfg["run"]
    name = r["name"]
    dt = float(r["dt"])
    n_steps = int(r["n_steps"])
    ck_every = int(r.get("checkpoint_every", max(1, n_steps // 10)))
    diag_every = int(r.get("diag_every", max(1, n_steps // 100)))
    outdir = Path(r.get("outdir", "runs")) / name
    outdir.mkdir(parents=True, exist_ok=True)

    solver = solvers.get(r["solver"])(cfg.get("params", {}))
    summary_path = outdir / "summary.json"

    ck = _latest_checkpoint(outdir) if resume else None
    if ck is not None:
        step, state = load_checkpoint(ck)
        history = json.loads(summary_path.read_text())["history"] if summary_path.exists() else []
        history = [h for h in history if h["step"] <= step]
        log(f"[{name}] resuming from step {step}")
    else:
        step, state = 0, solver.init_state()
        history = []

    def write_summary(done):
        summary_path.write_text(json.dumps({
            "name": name, "solver": r["solver"], "backend": backend.describe(),
            "config": cfg, "step": step, "done": done, "history": history,
        }, indent=1))

    if not history or history[-1]["step"] != step:
        history.append({"step": step, "t": step * dt, **solver.diagnostics(state)})

    t0 = time.time()
    while step < n_steps:
        state = solver.step(state, dt)
        step += 1
        if step % diag_every == 0 or step == n_steps:
            history.append({"step": step, "t": step * dt, **solver.diagnostics(state)})
        if step % ck_every == 0 or step == n_steps:
            save_checkpoint(outdir, step, state)
            write_summary(done=step == n_steps)
            log(f"[{name}] step {step}/{n_steps}  {time.time() - t0:.1f}s")
    write_summary(done=True)
    if cfg.get("viz", {}).get("history", True):
        try:
            from .viz import diagnostics
            diagnostics.plot_history(summary_path)
        except Exception as e:  # plotting must never kill a finished run
            log(f"[{name}] history plot skipped: {e}")
    return state, history


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    run(load_config(argv[0]), resume="--fresh" not in argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
