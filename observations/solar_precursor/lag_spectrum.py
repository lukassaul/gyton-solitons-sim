#!/usr/bin/env python3
"""Shape-free lag spectrum: spin-plane-only power before type III onsets,
band by band over Wind/WAVES RAD1 (60 kHz-1 MHz) and RAD2 (1-14 MHz).

No template. For each burst and each fixed frequency band:
  - t_on(f): the band's own onset on the spin-axis (Z) channel,
  - x(t) = e_S(t) - rho * e_Z(t): spin-plane power with the ordinary part
    removed, rho = the burst's spin-plane/Z ratio at peak, in units of the
    band's burst peak,
  - X(tau) = mean of x in a box of width w centred tau seconds before
    t_on(f), for tau >= gap + w/2 (gap avoids onset leakage).
X(tau) is stacked over bursts per band (10% trimmed mean). Nulls lay the
same bursts' onsets, peaks and rho on quiet windows.

Model test: a precursor arrives L(f; l_g) before the burst in every band, so
for each trial l_g the statistic is the mean over bands of X_f(L_f), compared
with the same quantity in the nulls. The frequency dependence of L(f) is the
fingerprint; onset leakage sits at short tau in every band.

Usage:
    python lag_spectrum.py selftest
    python lag_spectrum.py fetch --start 2012-03-01 --end 2012-06-30
    python lag_spectrum.py run [--inject 1e-3 --inject-lg 3000]
Needs: numpy cdflib requests matplotlib (and precursor_search.py alongside).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import precursor_search as ps

warnings.simplefilter("ignore", RuntimeWarning)
OUT = Path(__file__).resolve().parent / "out"
WIN = OUT / "lagwin"
BASES = {"rad1": "https://spdf.gsfc.nasa.gov/pub/data/wind/waves/rad1_l2",
         "rad2": "https://spdf.gsfc.nasa.gov/pub/data/wind/waves/rad2_l2"}
EDGES = {"rad1": np.geomspace(60e3, 1.05e6, 9),       # 8 bands
         "rad2": np.geomspace(1.07e6, 13.9e6, 13)}    # 12 bands
SPAN = {"rad1": (1300.0, 3600.0), "rad2": (1300.0, 900.0)}   # s before / after the RAD2 onset
BOX = {"rad1": 140.0, "rad2": 60.0}                   # box width ~3 sweeps


@dataclass
class LCfg:
    gap: float = 150.0
    tau_max: float = 1000.0
    tau_step: float = 20.0
    onset_frac: float = 0.1        # onset = first sample above this fraction of the band's peak
    min_peak: float = 3.0          # band must burst at least this strongly (e_Z)
    n_null: int = 100
    seed: int = 11
    harmonic: float = 2.0
    lg_grid: tuple = tuple(np.geomspace(5, 3e6, 41))


# ----------------------------------------------------------------------------
# Fetch: RAD2 burst detection, then matching RAD1 + RAD2 windows on fixed bands
# ----------------------------------------------------------------------------

def download(band, day):
    import requests
    OUT.mkdir(exist_ok=True)
    name = f"wi_l2_wav_{band}_{day:%Y%m%d}_v01.cdf"
    dest = OUT / name
    if dest.exists():
        return dest
    with requests.get(f"{BASES[band]}/{day.year}/{name}", stream=True, timeout=(15, 600)) as r:
        if r.status_code == 404:
            return None
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def read_band(path, band):
    """Per-sample arrays on the band's fixed bins: t_abs [nrec] (s from J2000),
    tch [nrec, nb] sample times, eS, eZ [nrec, nb] fractional excesses."""
    import cdflib
    c = cdflib.CDF(str(path))
    ep = np.asarray(c.varget("Epoch"), dtype=np.int64)
    t = ep.astype(float) * 1e-9
    freq = np.asarray(c.varget("FREQUENCY"), float).ravel()
    get = lambda v: np.asarray(c.varget(v), float)
    S, SP, Z = get("PSD_V2_S"), get("PSD_V2_SP"), get("PSD_V2_Z")
    mode = np.asarray(c.varget("RECEIVER_MODE"))
    tim = get("TIMING_S")
    ok_mode = (mode == 2) | ((mode == 3) & (band == "rad1"))
    for a in (S, SP, Z):
        a[(a <= 0) | ~np.isfinite(a) | (a > 1e-5) | ~ok_mode] = np.nan
    tim[~np.isfinite(tim) | (np.abs(tim) > 300)] = 0.0
    xs = 0.5 * (S + SP)
    edges = EDGES[band]
    idx = np.digitize(freq, edges) - 1
    nb = len(edges) - 1
    def binned(a):
        return np.column_stack([np.nanmean(a[:, idx == b], axis=1) if (idx == b).any()
                                else np.full(len(t), np.nan) for b in range(nb)])
    xs_b, z_b = binned(xs), binned(Z)
    tch = t[:, None] + binned(tim)
    trel = t - t[0]
    bgS, bgZ = ps.background(xs_b, trel), ps.background(z_b, trel)
    return dict(t=t, tch=tch, eS=xs_b / bgS - 1, eZ=z_b / bgZ - 1,
                fc=np.sqrt(edges[:-1] * edges[1:]))


def fetch(start, end, keep_raw=False):
    WIN.mkdir(parents=True, exist_ok=True)
    cfg = ps.Cfg()
    day, nb_tot, nq_tot = start, 0, 0
    while day <= end:
        tag = f"{day:%Y%m%d}"
        try:
            p2, p1 = download("rad2", day), download("rad1", day)
            if p2 is None or p1 is None:
                print(f"{tag}: missing file"); day += dt.timedelta(days=1); continue
            d2, d1 = read_band(p2, "rad2"), read_band(p1, "rad1")
            starts, peaks = ps.detect_bursts(d2["eZ"], d2["t"] - d2["t"][0], cfg)
            ts = d2["t"][starts]
            nb = nq = 0
            def cut(d, band, t0, kind):
                pre, post = SPAN[band]
                m = (d["t"] >= t0 - pre) & (d["t"] <= t0 + post)
                if m.sum() < 20 or d["t"][m][0] > t0 - pre + 120 or d["t"][m][-1] < t0 + post - 120:
                    return None
                return dict(t=d["t"][m] - t0, tch=d["tch"][m] - t0, eS=d["eS"][m], eZ=d["eZ"][m], fc=d["fc"])
            for s, pk, t0 in zip(starts, peaks, ts):
                if pk < cfg.min_peak:
                    continue
                if np.any((ts != t0) & (ts > t0 - 1000) & (ts < t0 + 600)):
                    continue
                w2, w1 = cut(d2, "rad2", t0, "b"), cut(d1, "rad1", t0, "b")
                if w2 is None or w1 is None:
                    continue
                np.savez_compressed(WIN / f"burst_{tag}_{int(t0) % 86400:05d}.npz",
                                    **{f"r2_{k}": v for k, v in w2.items()}, **{f"r1_{k}": v for k, v in w1.items()})
                nb += 1
            rng = np.random.default_rng(int(tag))
            for _ in range(300):
                t0 = rng.uniform(d2["t"][0] + 1400, d2["t"][-1] - 3700)
                if np.any(np.abs(ts - t0) < 5000):
                    continue
                w2, w1 = cut(d2, "rad2", t0, "q"), cut(d1, "rad1", t0, "q")
                if w2 is None or w1 is None:
                    continue
                if np.nanmax(np.nanmean(w2["eZ"] > 3, axis=1)) > 0.1:
                    continue
                np.savez_compressed(WIN / f"quiet_{tag}_{int(t0) % 86400:05d}.npz",
                                    **{f"r2_{k}": v for k, v in w2.items()}, **{f"r1_{k}": v for k, v in w1.items()})
                nq += 1
                if nq >= 4:
                    break
            nb_tot += nb; nq_tot += nq
            print(f"{tag}: {nb} bursts, {nq} quiet windows", flush=True)
            if not keep_raw:
                p2.unlink(); p1.unlink()
        except Exception as e:
            print(f"{tag}: failed ({e})")
        day += dt.timedelta(days=1)
    print(f"Total: {nb_tot} bursts, {nq_tot} quiet windows in {WIN}")


# ----------------------------------------------------------------------------
# Lag spectrum
# ----------------------------------------------------------------------------

def band_params(w, band, cfg):
    """Per band: onset time, peak, rho from a burst window (NaN where unusable)."""
    t, eS, eZ = w[f"{band}_tch"], w[f"{band}_eS"], w[f"{band}_eZ"]
    nb = eZ.shape[1]
    on, pk, rho = np.full(nb, np.nan), np.full(nb, np.nan), np.full(nb, np.nan)
    post = SPAN["rad1" if band == "r1" else "rad2"][1]
    for j in range(nb):
        m = (t[:, j] > -120) & np.isfinite(eZ[:, j])
        if m.sum() < 5:
            continue
        z = np.where(m, eZ[:, j], -np.inf)
        ib = int(np.argmax(z)); p = z[ib]
        if not p > cfg.min_peak:
            continue
        above = np.where(m & (eZ[:, j] >= cfg.onset_frac * p))[0]
        if not len(above):
            continue
        t_on = t[above[0], j]
        if t_on > post - 300:
            continue
        r = np.nanmedian(eS[max(0, ib - 1):ib + 2, j]) / p
        on[j], pk[j], rho[j] = t_on, p, float(np.clip(r, 0.1, 10)) if np.isfinite(r) else 1.0
    return on, pk, rho


def lag_curves(w, band, on, pk, rho, cfg, taus, inject=None, fc=None, tmpl=None):
    """X[band j, tau] for one window given (possibly borrowed) onset/peak/rho."""
    key = "r1" if band == "r1" else "r2"
    t, eS, eZ = w[f"{key}_tch"], w[f"{key}_eS"].copy(), w[f"{key}_eZ"]
    box = BOX["rad1" if key == "r1" else "rad2"]
    nb = eZ.shape[1]
    X = np.full((nb, len(taus)), np.nan)
    for j in range(nb):
        if not np.isfinite(on[j]):
            continue
        if inject is not None:                    # box-shaped precursor of amp x peak, 3 boxes long
            amp, lg = inject
            L = float(ps.lead_time(fc[j], lg, cfg.harmonic))
            sel = (t[:, j] > on[j] - L - 1.5 * box) & (t[:, j] < on[j] - L + 1.5 * box)
            eS[sel, j] += amp * pk[j]
        x = (eS[:, j] - rho[j] * eZ[:, j]) / pk[j]
        for i, tau in enumerate(taus):
            c = on[j] - tau
            sel = (np.abs(t[:, j] - c) <= box / 2) & np.isfinite(x)
            if sel.sum() >= 1 and c + box / 2 <= on[j] - cfg.gap:
                X[j, i] = np.mean(x[sel])
    return X


def trimmed(a, axis=0, trim=0.1):
    a = np.sort(a, axis=axis)
    n = np.sum(np.isfinite(a), axis=axis)
    out = np.full(np.delete(a.shape, axis), np.nan)
    it = np.nditer(out, flags=["multi_index"], op_flags=["writeonly"])
    for _ in it:
        idx = list(it.multi_index); idx.insert(axis, slice(None))
        col = a[tuple(idx)]
        col = col[np.isfinite(col)]
        if len(col) >= 5:
            k = int(trim * len(col))
            it[0] = col[k:len(col) - k].mean()
    return out


def run(cfg, bursts, quiet, inject=None, label="run"):
    taus = np.arange(cfg.gap + 70, cfg.tau_max, cfg.tau_step)
    rng = np.random.default_rng(cfg.seed)
    bands = [("r1", None), ("r2", None)]
    params = []
    for b in bursts:
        params.append({k: band_params(b, k, cfg) for k, _ in bands})
    fc = {k: (bursts[0][f"{k}_fc"]) for k, _ in bands}
    def stack(windows, use_params, inj):
        per = {k: [] for k, _ in bands}
        for w, prm in zip(windows, use_params):
            for k, _ in bands:
                on, pk, rho = prm[k]
                per[k].append(lag_curves(w, k, on, pk, rho, cfg, taus, inj, fc[k]))
        return {k: trimmed(np.array(v), axis=0) for k, v in per.items()}
    data = stack(bursts, params, inject)
    nulls = []
    for n in range(cfg.n_null):
        qs = [quiet[rng.integers(len(quiet))] for _ in bursts]
        nulls.append(stack(qs, params, None))
        if (n + 1) % 25 == 0:
            print(f"  null {n+1}/{cfg.n_null}", flush=True)
    # Per-band, per-lag significance (heat map) and the model scan.
    out = {}
    infl = np.sqrt(1 + len(bursts) / max(len(quiet), 1))   # null mean from a finite quiet pool
    for k, _ in bands:
        N = np.array([nl[k] for nl in nulls])
        mu, sd = np.nanmean(N, axis=0), np.nanstd(N, axis=0, ddof=1) * infl
        out[k] = dict(X=data[k], mu=mu, sd=sd, sig=(data[k] - mu) / sd)
    lg = np.array(cfg.lg_grid)
    def model_stat(stacks):
        vals = np.full(len(lg), np.nan)
        for i, l in enumerate(lg):
            terms = []
            for k, _ in bands:
                for j, f in enumerate(fc[k]):
                    L = float(ps.lead_time(f, l, cfg.harmonic))
                    if taus[0] <= L <= taus[-1] and np.isfinite(stacks[k][j]).any():
                        v = np.interp(L, taus, stacks[k][j], left=np.nan, right=np.nan)
                        if np.isfinite(v):
                            terms.append(v)
            if len(terms) >= 3:
                vals[i] = np.mean(terms)
        return vals
    M = model_stat(data)
    MN = np.array([model_stat(nl) for nl in nulls])
    mu, sd = np.nanmean(MN, axis=0), np.nanstd(MN, axis=0, ddof=1) * infl
    sig = (M - mu) / sd
    nmax = np.nanmax((MN - mu) / sd, axis=1)
    print(f"\n[{label}] {len(bursts)} bursts, {len(quiet)} quiet windows, gap {cfg.gap:.0f} s")
    print("   l_g (m)    model stat     null sd    sigma")
    for i in range(len(lg)):
        flag = "  <--" if abs(sig[i]) > 3 else ""
        print(f"  {lg[i]:9.3g}   {M[i]:+.2e}    {sd[i]:.2e}   {sig[i]:+5.1f}{flag}")
    best = int(np.nanargmax(sig))
    print(f"largest: {sig[best]:+.1f} sigma at l_g = {lg[best]:.3g} m; null maxima median "
          f"{np.nanmedian(nmax):+.1f}, worst {np.nanmax(nmax):+.1f}; fraction beating data "
          f"{np.mean(nmax >= sig[best]):.2f}")
    for k, name in (("r1", "RAD1"), ("r2", "RAD2")):
        s = out[k]["sig"]
        if np.isfinite(s).any():
            j, i = np.unravel_index(np.nanargmax(s), s.shape)
            print(f"  {name}: hottest cell {s[j, i]:+.1f} sigma at {fc[k][j]/1e3:.0f} kHz, tau = {taus[i]:.0f} s")
    res = dict(label=label, taus=taus.tolist(), lg=lg.tolist(), model=M.tolist(), model_sigma=sig.tolist(),
               null_max=nmax.tolist(), inject=inject,
               bands={k: dict(fc=fc[k].tolist(), sig=np.nan_to_num(out[k]["sig"], nan=0).tolist())
                      for k, _ in bands})
    return res, out, taus, fc


def plot(res, out, taus, fc, cfg, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw=dict(width_ratios=[1.4, 1]))
    f_all = np.r_[fc["r1"], fc["r2"]]
    S = np.vstack([out["r1"]["sig"], out["r2"]["sig"]])
    a1.pcolormesh(taus, f_all / 1e6, S, cmap="RdBu_r", vmin=-4, vmax=4, shading="nearest")
    for l in (30, 300, 3e3, 3e4):
        L = ps.lead_time(f_all, l, cfg.harmonic)
        a1.plot(L, f_all / 1e6, "k-", lw=0.7)
        a1.text(L[-1], f_all[-1] / 1e6, f" {l:g} m", fontsize=7)
    a1.set_yscale("log"); a1.set_xlabel("lag before band onset tau (s)"); a1.set_ylabel("frequency (MHz)")
    a1.set_title("spin-plane-only excess, sigma vs null (lines: predicted lead)", fontsize=9)
    a2.semilogx(res["lg"], res["model_sigma"], marker=".")
    a2.axhline(np.median(res["null_max"]), ls="--", color="gray", lw=0.8, label="median null max")
    a2.axhline(0, color="k", lw=0.5)
    a2.set_xlabel("trial l_g (m)"); a2.set_ylabel("sigma"); a2.legend(fontsize=8)
    a2.set_title("excess along the predicted L(f) curve", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=150)


def load(kind):
    return [dict(np.load(f)) for f in sorted(glob.glob(str(WIN / f"{kind}_*.npz")))]


# ----------------------------------------------------------------------------
# Synthetic self-test
# ----------------------------------------------------------------------------

def synth(rng, kind, inj=None, cfg=None):
    w = {}
    for key, band in (("r1", "rad1"), ("r2", "rad2")):
        pre, post = SPAN[band]
        step = 45.8 if key == "r1" else 16.2
        t = np.arange(-pre, post, step)
        e = EDGES[band]; fc = np.sqrt(e[:-1] * e[1:]); nb = len(fc)
        tch = t[:, None] + np.linspace(0, step * 0.9, nb)[None, :]
        noise = lambda: rng.gamma(20, 1 / 20, size=tch.shape) - 1
        eS, eZ = noise(), noise()
        if kind == "burst":
            on = 120 * np.log(13.9e6 / fc)          # drift: low f later (s)
            for j in range(nb):
                x = tch[:, j] - on[j]
                lc = np.where(x < 0, np.exp(-(x / 40) ** 2), np.exp(-x / (100 + 2e8 / fc[j]))) * rng.uniform(10, 60)
                eZ[:, j] += lc; eS[:, j] += rng.uniform(0.6, 1.4) * lc
                if inj is not None:
                    L = float(ps.lead_time(fc[j], inj[1], cfg.harmonic))
                    eS[:, j] += inj[0] * lc.max() * (np.abs(x + L) < 1.5 * BOX[band])
        w.update({f"{key}_t": t, f"{key}_tch": tch, f"{key}_eS": eS, f"{key}_eZ": eZ, f"{key}_fc": fc})
    return w


def selftest():
    cfg = LCfg(n_null=40, lg_grid=tuple(np.geomspace(30, 3e6, 21)))
    rng = np.random.default_rng(5)
    quiet = [synth(rng, "quiet") for _ in range(200)]
    b0 = [synth(rng, "burst") for _ in range(40)]
    r0, *_ = run(cfg, b0, quiet, label="synthetic null")
    b1 = [synth(rng, "burst", (0.02, 3000.0), cfg) for _ in range(40)]
    r1, *_ = run(cfg, b1, quiet, label="synthetic, 2% precursor at l_g = 3 km")
    s0, s1 = np.array(r0["model_sigma"]), np.array(r1["model_sigma"])
    best = r1["lg"][int(np.nanargmax(s1))]
    # Above ~1 km the leads differ by less than a box width, so l_g is only bounded below there.
    ok = np.nanmax(s1) > 5 and best >= 300 and np.nanmax(np.abs(s0)) < 4
    print(f"\nnull max |sigma| {np.nanmax(np.abs(s0)):.1f}; injected peak {np.nanmax(s1):.1f} at l_g = {best:.3g} m")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["selftest", "fetch", "run"])
    p.add_argument("--start"); p.add_argument("--end"); p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--inject", type=float); p.add_argument("--inject-lg", type=float, default=3000.0)
    p.add_argument("--gap", type=float, default=150.0)
    p.add_argument("--harmonic", type=float, default=2.0)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "fetch":
        s = dt.date.fromisoformat(a.start); e = dt.date.fromisoformat(a.end or a.start)
        fetch(s, e, a.keep_raw); return
    cfg = LCfg(gap=a.gap, harmonic=a.harmonic)
    bursts, quiet = load("burst"), load("quiet")
    if not bursts or not quiet:
        sys.exit("No windows; run 'fetch' first.")
    inj = (a.inject, a.inject_lg) if a.inject else None
    name = "lag" + ("_inj" if inj else "") + (f"_{a.tag}" if a.tag else "")
    res, out, taus, fc = run(cfg, bursts, quiet, inj, label=name)
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    plot(res, out, taus, fc, cfg, name)
    print(f"Wrote {OUT/(name + '.json')} and .png")


if __name__ == "__main__":
    main()
