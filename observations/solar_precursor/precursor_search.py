#!/usr/bin/env python3
"""Search Wind/WAVES RAD2 data for longitudinal precursors of solar type III bursts.

Hypothesis (gyron model; project notes claude/longitudinal_field_note.tex,
claude/coulomb-propagation-calc.md): a burst's oscillating charge density also
emits a longitudinal electric wave with group speed v_g = 2c sqrt(k l_g),
k = 2 pi f / c. Above f = c/(8 pi l_g) it outruns light, so it reaches Wind a
lead time

    L(f) = D/c - D/v_g        (D = source-Wind distance)

before the ordinary burst. A longitudinal field from the Sun points along the
Sun line, which lies in Wind's spin plane: it appears on the spin-plane
antenna (S, SP channels) and never on the spin-axis antenna (Z).

v1 statistic (spin-averaged). For each burst and frequency, fractional excesses
e_S = (S+SP)/2 over background and e_Z = Z over background are formed. The
burst template T(t) is e_Z (pure transverse). In a window around the burst

    e_S(t) = a * e_Z(t) + A * T(t + L) + c

The term a*e_Z absorbs the ordinary burst on the spin-plane antenna with
whatever geometry factor it has; A is the extra spin-plane power, absent on Z,
arriving L earlier with the burst's own shape. A is combined over frequencies
and bursts for each trial l_g. Significance comes from random quiet epochs:
the same burst templates applied to data windows with no burst.

v2 (planned): spin-phase self-calibration from the burst modulation; the
precursor's modulation should be 90 deg out of phase with the burst's.

Usage (internet needed for fetch; pip install numpy cdflib requests matplotlib):
    python precursor_search.py selftest
    python precursor_search.py fetch --start 2012-03-01 --end 2012-03-14
    python precursor_search.py search
    python precursor_search.py search --inject 0.05 --inject-lg 3000
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
WIN = OUT / "windows"
C = 299792458.0
AU = 1.495978707e11
RSUN = 6.957e8
WIND_R = 0.99 * AU
BASE = "https://spdf.gsfc.nasa.gov/pub/data/wind/waves/rad2_l2"


@dataclass
class Cfg:
    fmin: float = 1.0e6            # Hz, RAD2 band
    fmax: float = 14.0e6
    burst_thresh: float = 3.0      # e_Z > 3 (Z > 4x background) counts a channel as bursting
    burst_frac: float = 0.3        # fraction of channels bursting to call a burst
    min_peak: float = 10.0         # median peak e_Z over channels
    pre: float = 1000.0            # s of data kept before onset
    post: float = 700.0            # s kept after onset
    iso_before: float = 1000.0     # no other burst this long before onset
    iso_after: float = 600.0
    harmonic: float = 2.0          # emission at harmonic of local plasma frequency
    min_lead: float = 60.0         # skip |L| below this (degenerate with the burst itself)
    gap: float = 150.0             # exclude data within this many s before the burst onset (onset leakage)
    lg_grid: tuple = tuple(np.geomspace(30, 3e6, 31))
    n_null: int = 30
    n_bands: int = 24              # channels are averaged into this many log-spaced bands
    seed: int = 7


# ----------------------------------------------------------------------------
# Physics helpers
# ----------------------------------------------------------------------------

def source_radius(f, harmonic=2.0):
    """Heliocentric radius (m) where f = harmonic * f_p, Leblanc et al. (1998)
    density model n = 3.3e5 r^-2 + 4.1e6 r^-4 + 8e7 r^-6 cm^-3 (r in R_sun)."""
    n_need = (np.asarray(f, float) / (harmonic * 8980.0)) ** 2
    lo, hi = np.full_like(n_need, 1.0), np.full_like(n_need, 400.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        n = 3.3e5 / mid ** 2 + 4.1e6 / mid ** 4 + 8e7 / mid ** 6
        lo = np.where(n > n_need, mid, lo)
        hi = np.where(n > n_need, hi, mid)
    return 0.5 * (lo + hi) * RSUN


def lead_time(f, lg, harmonic=2.0):
    """Arrival lead (s) of the longitudinal wave over light; negative = delay."""
    f = np.asarray(f, float)
    D = WIND_R - source_radius(f, harmonic)
    k = 2 * np.pi * f / C
    vg = 2 * C * np.sqrt(k * lg)
    return D / C - D / vg


# ----------------------------------------------------------------------------
# Data: download, read, detect bursts, extract windows
# ----------------------------------------------------------------------------

def day_url(day):
    return f"{BASE}/{day.year}/wi_l2_wav_rad2_{day:%Y%m%d}_v01.cdf"


def download(day):
    import requests
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"wi_l2_wav_rad2_{day:%Y%m%d}_v01.cdf"
    if dest.exists():
        return dest
    with requests.get(day_url(day), stream=True, timeout=(15, 600)) as r:
        if r.status_code == 404:
            return None
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def read_day(path, cfg):
    """Return per-record arrays restricted to RAD2 band channels in linear-sweep mode:
    t [nrec] (s, day-relative, sweep epoch), dts [nrec, nch] (channel time offsets),
    S, SP, Z [nrec, nch] (V^2/Hz, NaN where bad), freq [nch]."""
    import cdflib
    c = cdflib.CDF(str(path))
    ep = np.asarray(c.varget("Epoch"), dtype=np.int64)
    t = (ep - ep[0]).astype(float) * 1e-9
    freq = np.asarray(c.varget("FREQUENCY"), float).ravel()
    get = lambda v: np.asarray(c.varget(v), float)
    S, SP, Z = get("PSD_V2_S"), get("PSD_V2_SP"), get("PSD_V2_Z")
    mode = np.asarray(c.varget("RECEIVER_MODE"))
    tim = get("TIMING_S")
    keep = (freq >= cfg.fmin) & (freq <= cfg.fmax)
    bad = (mode[:, keep] != 2)
    out = []
    for arr in (S, SP, Z):
        a = arr[:, keep].copy()
        a[(a <= 0) | ~np.isfinite(a) | (a > 1e-5) | bad] = np.nan
        out.append(a)
    dts = tim[:, keep]
    dts[~np.isfinite(dts) | (np.abs(dts) > 300)] = 0.0
    day0 = dt.datetime(2000, 1, 1, 11, 58, 55, 816000) + dt.timedelta(microseconds=int(ep[0] // 1000))
    return dict(t=t, dts=dts, S=out[0], SP=out[1], Z=out[2], freq=freq[keep], t0=str(day0))


def background(x, t, block=3600.0):
    """Robust slowly varying background per channel: median in 1 h blocks,
    lower half only (bursts are positive excursions), interpolated in time."""
    nb = max(1, int(np.ceil((t[-1] - t[0]) / block)))
    centers, meds = [], []
    for b in range(nb):
        m = (t >= t[0] + b * block) & (t < t[0] + (b + 1) * block)
        if m.sum() < 10:
            continue
        blk = x[m]
        q = np.nanpercentile(blk, 40, axis=0)
        centers.append(t[m].mean()); meds.append(q)
    centers, meds = np.array(centers), np.array(meds)
    bg = np.empty_like(x)
    for j in range(x.shape[1]):
        ok = np.isfinite(meds[:, j])
        bg[:, j] = np.interp(t, centers[ok], meds[ok, j]) if ok.sum() >= 1 else np.nan
    return bg


def detect_bursts(eZ, t, cfg):
    """Burst onsets (record indices): first record of each run where at least
    burst_frac of channels exceed burst_thresh."""
    frac = np.nanmean(eZ > cfg.burst_thresh, axis=1)
    on = frac >= cfg.burst_frac
    starts = np.where(on & ~np.r_[False, on[:-1]])[0]
    peaks = []
    for s in starts:
        m = (t >= t[s]) & (t < t[s] + 600)
        peaks.append(np.nanmedian(np.nanmax(eZ[m], axis=0)))
    return starts, np.array(peaks)


def extract_windows(day_data, cfg, day_tag):
    d = day_data
    xs = 0.5 * (d["S"] + d["SP"])
    bgS, bgZ = background(xs, d["t"]), background(d["Z"], d["t"])
    eS, eZ = xs / bgS - 1, d["Z"] / bgZ - 1
    t = d["t"]
    starts, peaks = detect_bursts(eZ, t, cfg)
    ts = t[starts] if len(starts) else np.array([])
    saved = 0
    for s, pk, t0 in zip(starts, peaks, ts):
        if pk < cfg.min_peak:
            continue
        others = ts[(ts != t0)]
        if np.any((others > t0 - cfg.iso_before) & (others < t0 + cfg.iso_after)):
            continue
        m = (t >= t0 - cfg.pre) & (t <= t0 + cfg.post)
        if m.sum() < 40 or t[m][0] > t0 - cfg.pre + 60:
            continue
        np.savez_compressed(WIN / f"burst_{day_tag}_{int(t0):05d}.npz",
                            t=t[m] - t0, dts=d["dts"][m], eS=eS[m], eZ=eZ[m],
                            freq=d["freq"], peak=pk)
        saved += 1
    # Quiet windows for the null: no burst within the window plus margins.
    rng = np.random.default_rng(abs(hash(day_tag)) % 2**32)
    q = 0
    for _ in range(200):
        t0 = rng.uniform(t[0] + cfg.pre + 60, t[-1] - cfg.post - 60)
        if np.any(np.abs(ts - t0) < cfg.pre + cfg.post):
            continue
        m = (t >= t0 - cfg.pre) & (t <= t0 + cfg.post)
        if m.sum() < 40 or np.nanmax(np.nanmean(eZ[m] > cfg.burst_thresh, axis=1)) > 0.1:
            continue
        np.savez_compressed(WIN / f"quiet_{day_tag}_{int(t0):05d}.npz",
                            t=t[m] - t0, dts=d["dts"][m], eS=eS[m], eZ=eZ[m], freq=d["freq"])
        q += 1
        if q >= 6:
            break
    return saved, q


def fetch(cfg, start, end, keep_raw=False):
    WIN.mkdir(parents=True, exist_ok=True)
    day = start
    tot_b = tot_q = 0
    while day <= end:
        tag = f"{day:%Y%m%d}"
        try:
            p = download(day)
            if p is None:
                print(f"{tag}: no file")
            else:
                b, q = extract_windows(read_day(p, cfg), cfg, tag)
                tot_b += b; tot_q += q
                print(f"{tag}: {b} isolated bursts, {q} quiet windows", flush=True)
                if not keep_raw:
                    p.unlink()
        except Exception as e:
            print(f"{tag}: failed ({e})")
        day += dt.timedelta(days=1)
    print(f"Total: {tot_b} bursts, {tot_q} quiet windows in {WIN}")


# ----------------------------------------------------------------------------
# The statistic
# ----------------------------------------------------------------------------

def fit_cell(t, eS, eZ, tmpl_t, tmpl, L, rho, gap=0.0):
    """Fit only data before the burst reaches this channel:
        eS = A_S * T(t+L) + c_S,    eZ = A_Z * T(t+L) + c_Z
    and return A = A_S - rho * A_Z (spin-plane-only part) with its variance.
    rho = the burst's own spin-plane / spin-axis amplitude ratio, so ordinary
    (transverse) early emission cancels. T is the burst template, unit peak."""
    shifted = np.interp(t + L, tmpl_t, tmpl, left=0.0, right=0.0)
    own = np.interp(t, tmpl_t, tmpl, left=0.0, right=0.0)
    pre = own < 0.02
    tail = np.cumsum(own >= 0.02) == 0              # strictly before the burst starts
    if gap > 0 and (~tail).any():
        t_on = t[np.argmax(~tail)]
        tail &= t < t_on - gap
    m = pre & tail & np.isfinite(eS) & np.isfinite(eZ)
    if m.sum() < 25 or np.sum(shifted[m] ** 2) < 0.5 * np.sum(shifted ** 2) or shifted[m].max() < 0.2:
        return None
    X = np.column_stack([shifted[m], np.ones(m.sum())])
    out = []
    for y in (eS[m], eZ[m]):
        yy, XX = y, X
        for _ in range(2):                           # one round of robust clipping
            coef, *_ = np.linalg.lstsq(XX, yy, rcond=None)
            r = yy - XX @ coef
            sc = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
            k = np.abs(r) < 6 * sc
            if k.all():
                break
            XX, yy = XX[k], yy[k]
        var = np.linalg.pinv(XX.T @ XX)[0, 0] * np.var(yy - XX @ coef)
        out.append((coef[0], var))
    (aS, vS), (aZ, vZ) = out
    return aS - rho * aZ, vS + rho ** 2 * vZ, aZ


def window_stats(w, tmpl_from, cfg, lg_grid, inject=None):
    """Per l_g: the mean spin-plane-only amplitude over this window's usable
    frequency bands (equal weights; NaN where none). tmpl_from supplies the
    burst template (the window itself for real bursts; a real burst for the
    null quiet windows)."""
    t, eS, eZ, freq = w["t"], w["eS"].copy(), w["eZ"], w["freq"]
    tt, tz = tmpl_from["t"], tmpl_from["eZ"]
    if inject is not None:                       # synthetic precursor into the spin-plane channel
        amp, lg_true = inject
        for j, f in enumerate(freq):
            L = float(lead_time(f, lg_true, cfg.harmonic))
            pkj = np.nanmax(tz[:, j]) if np.isfinite(tz[:, j]).any() else 0
            if not pkj > 0:
                continue
            T = np.clip(np.nan_to_num(tz[:, j]) / pkj, 0, None)
            T[T < 0.05] = 0
            eS[:, j] += amp * pkj * np.interp(t + w["dts"][:, j] + L, tt + tmpl_from["dts"][:, j],
                                               T, left=0, right=0)
    vals = [[] for _ in lg_grid]
    zvals = [[] for _ in lg_grid]
    for j, f in enumerate(freq):
        tzj = tz[:, j]
        pk = np.nanmax(tzj) if np.isfinite(tzj).any() else 0
        if not pk > cfg.burst_thresh:
            continue
        T = np.clip(np.nan_to_num(tzj) / pk, 0, None)
        T[T < 0.05] = 0                          # drop the noise floor of the template
        tsj = tmpl_from["eS"][:, j]
        ib = int(np.nanargmax(tzj))
        rho = float(np.nanmedian(tsj[max(0, ib - 1):ib + 2]) / pk) if np.isfinite(tsj[ib]) else 1.0
        rho = float(np.clip(rho, 0.1, 10.0)) if np.isfinite(rho) else 1.0
        L_all = lead_time(f, np.asarray(lg_grid), cfg.harmonic)
        for i, L in enumerate(L_all):
            if abs(L) < cfg.min_lead or L > cfg.pre - 120 or L < -cfg.post + 120:
                continue
            res = fit_cell(t + w["dts"][:, j], eS[:, j], eZ[:, j], tt + tmpl_from["dts"][:, j], T, L, rho,
                           cfg.gap)
            if res is None or not np.isfinite(res[0]):
                continue
            vals[i].append(res[0] / pk)          # amplitude relative to the burst peak
            zvals[i].append(res[2] / pk)         # ordinary (Z) early emission, for diagnosis
    a = np.array([np.mean(v) if v else np.nan for v in vals])
    window_stats.last_z = np.array([np.mean(v) if v else np.nan for v in zvals])
    return a


def combine(per_window, trim=0.1):
    """Trimmed mean over windows (rows), per l_g (columns), ignoring NaN."""
    out = np.full(per_window.shape[1], np.nan)
    for i in range(per_window.shape[1]):
        x = np.sort(per_window[:, i][np.isfinite(per_window[:, i])])
        if len(x) < 5:
            continue
        k = int(trim * len(x))
        out[i] = x[k:len(x) - k].mean()
    return out


def rebin(w, nb):
    """Average a window's channels into nb log-spaced frequency bands
    (cuts run time; a precursor spans many channels anyway)."""
    f = np.asarray(w["freq"], float)
    if len(f) <= nb:
        return w
    edges = np.geomspace(f.min(), f.max() * 1.0001, nb + 1)
    idx = np.digitize(f, edges) - 1
    out = dict(w)
    cols = [np.where(idx == b)[0] for b in range(nb)]
    cols = [c for c in cols if len(c)]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in ("eS", "eZ", "dts"):
            out[k] = np.column_stack([np.nanmean(w[k][:, c], axis=1) for c in cols])
        out["freq"] = np.array([np.exp(np.mean(np.log(f[c]))) for c in cols])
    return out


def search(cfg, inject=None, files=None):
    rng = np.random.default_rng(cfg.seed)
    bursts = files["bursts"] if files else [rebin(dict(np.load(f)), cfg.n_bands) for f in sorted(glob.glob(str(WIN / "burst_*.npz")))]
    quiet = files["quiet"] if files else [rebin(dict(np.load(f)), cfg.n_bands) for f in sorted(glob.glob(str(WIN / "quiet_*.npz")))]
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    if not bursts or not quiet:
        sys.exit("No windows; run 'fetch' first.")
    lg = np.array(cfg.lg_grid)
    print(f"{len(bursts)} bursts, {len(quiet)} quiet windows; {len(lg)} trial l_g", flush=True)

    # Null: each burst's template laid on a random quiet window with the same
    # frequency channels (the RAD2 channel set can change from day to day).
    key = lambda w: tuple(np.round(np.asarray(w["freq"]) / 1e3).astype(int))
    pool = {}
    for q in quiet:
        pool.setdefault(key(q), []).append(q)
    matched = [b for b in bursts if key(b) in pool]
    print(f"{len(matched)}/{len(bursts)} bursts have quiet windows with matching channels", flush=True)
    if not matched:
        sys.exit("No quiet windows share a burst's channel set; fetch more days.")
    nullA = np.zeros((cfg.n_null, len(lg)))
    zrows_null = []
    for k in range(cfg.n_null):
        rows = []
        for b in matched:
            cand = pool[key(b)]
            q = cand[rng.integers(len(cand))]
            rows.append(window_stats(q, b, cfg, lg, inject=None))
            zrows_null.append(window_stats.last_z)
        nullA[k] = combine(np.array(rows))
        if (k + 1) % 10 == 0:
            print(f"  null {k+1}/{cfg.n_null}", flush=True)
    print("data pass ...", flush=True)
    per_burst, zrows = [], []
    for b in matched:
        per_burst.append(window_stats(b, b, cfg, lg, inject))
        zrows.append(window_stats.last_z)
    per_burst = np.array(per_burst)
    A = combine(per_burst)
    AZ = combine(np.array(zrows))
    zn = np.array(zrows_null)
    AZ0, AZsd = np.nanmean(zn, axis=0), np.nanstd(zn, axis=0, ddof=1) / np.sqrt(max(len(matched), 1))
    mu, sd = np.nanmean(nullA, axis=0), np.nanstd(nullA, axis=0, ddof=1)
    sig = (A - mu) / sd
    nsig = (nullA - mu) / sd
    worst = np.nanmax(nsig, axis=1)
    zsig = (AZ - AZ0) / AZsd
    print(f"\n(gap before onset: {cfg.gap:.0f} s)")
    print("   l_g (m)    A (rel. to burst)   null sd     sigma  |  Z-only early emission (sigma)")
    for i in range(len(lg)):
        flag = "  <--" if abs(sig[i]) > 3 else "     "
        print(f"  {lg[i]:9.3g}   {A[i]:+.2e}          {sd[i]:.2e}   {sig[i]:+5.1f}{flag} |  {AZ[i]:+.2e} ({zsig[i]:+5.1f})")
    best = int(np.nanargmax(sig))
    print(f"\nlargest positive: {sig[best]:+.1f} sigma at l_g = {lg[best]:.3g} m")
    col = per_burst[:, best]
    order = np.argsort(-np.nan_to_num(col, nan=-np.inf))[:5]
    print("  top bursts at that l_g (index, amplitude, peak e_Z):",
          [(int(o), round(float(col[o]), 4), round(float(matched[o].get("peak", np.nan)), 1)) for o in order])
    print(f"  bursts contributing: {int(np.isfinite(col).sum())}/{len(matched)}")
    print(f"null scans: median max {np.nanmedian(worst):+.1f}, worst {np.nanmax(worst):+.1f};"
          f" fraction beating the data {np.mean(worst >= sig[best]):.2f}")
    res = dict(config={k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
               lg=lg.tolist(), A=A.tolist(), null_sd=sd.tolist(), sigma=sig.tolist(),
               null_max=worst.tolist(), inject=inject, n_bursts=len(matched),
               Z_early=AZ.tolist(), Z_early_sigma=zsig.tolist(), gap=cfg.gap)
    return res


def save_and_plot(res, name):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(res["lg"], res["sigma"], marker=".", lw=1.5, label="data")
    ax.axhline(np.median(res["null_max"]), ls="--", color="gray", lw=0.8, label="median null maximum")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("trial l_g (m)"); ax.set_ylabel("precursor amplitude, empirical sigma")
    ax.set_title("Wind/WAVES RAD2: spin-plane-only precursor of type III bursts")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=150)


# ----------------------------------------------------------------------------
# Synthetic self-test
# ----------------------------------------------------------------------------

def synth_window(rng, cfg, freq, kind="burst", inj=None):
    """A burst or quiet window with RAD2-like sampling (16.2 s sweeps), spin-
    modulation noise, drifting type III light curves, and optionally a
    precursor injected into the spin-plane channel only."""
    t = np.arange(-cfg.pre, cfg.post, 16.19)
    nch = len(freq)
    dts = np.tile(np.linspace(0, 15, nch), (len(t), 1))
    tt = t[:, None] + dts
    noise = lambda: rng.gamma(20, 1 / 20, size=tt.shape) - 1     # ~22% multiplicative scatter
    eS, eZ = noise() * 1.0, noise() * 1.0
    if kind == "burst":
        peak = rng.uniform(10, 100)
        rho = rng.uniform(0.5, 1.5)                                # spin-plane / axis geometry factor
        drift = 60 * (np.log(freq.max()) - np.log(freq))           # high f first
        rise, decay = 30.0, rng.uniform(60, 150)
        x = tt - drift[None, :]
        lc = np.where(x < 0, np.exp(-(x / rise) ** 2), np.exp(-x / decay)) * peak
        eZ = eZ + lc * (1 + 0.1 * noise())
        eS = eS + rho * lc * (1 + 0.1 * noise())
        if inj is not None:
            amp, lg_true = inj
            for j, f in enumerate(freq):
                L = float(lead_time(f, lg_true, cfg.harmonic))
                eS[:, j] += amp * np.interp(tt[:, j] + L, tt[:, j], lc[:, j], left=0, right=0)
    return dict(t=t, dts=dts, eS=eS, eZ=eZ, freq=freq, peak=50.0)


def selftest():
    cfg = Cfg(n_null=20, lg_grid=tuple(np.geomspace(100, 1e6, 25)))
    rng = np.random.default_rng(3)
    freq = np.geomspace(1.1e6, 13.8e6, 24)
    print("Lead times at 1 / 5 / 13 MHz for l_g = 3 km:",
          [round(float(lead_time(f, 3000.0)), 1) for f in (1e6, 5e6, 13e6)], "s")
    quiet = [synth_window(rng, cfg, freq, "quiet") for _ in range(30)]
    print("\nNull (no precursor):")
    b0 = [synth_window(rng, cfg, freq, "burst") for _ in range(25)]
    r0 = search(cfg, files=dict(bursts=b0, quiet=quiet))
    print("\nInjected precursor, 3% of burst peak, l_g = 3 km:")
    b1 = [synth_window(rng, cfg, freq, "burst", inj=(0.03, 3000.0)) for _ in range(25)]
    r1 = search(cfg, files=dict(bursts=b1, quiet=quiet))
    s0, s1 = np.array(r0["sigma"]), np.array(r1["sigma"])
    best = r1["lg"][int(np.nanargmax(s1))]
    # Leads saturate near D/c above ~1 km, so l_g is only loosely located there.
    ok = np.nanmax(s1) > 5 and 300 <= best <= 30000 and np.nanmax(np.abs(s0)) < 4.0
    print(f"\nnull max |sigma| {np.nanmax(np.abs(s0)):.1f}; injected peak {np.nanmax(s1):.1f} sigma "
          f"at l_g = {best:.3g} m (true 3000)")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["selftest", "fetch", "search"])
    p.add_argument("--start"); p.add_argument("--end")
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--inject", type=float, help="inject a precursor at this fraction of each burst peak")
    p.add_argument("--inject-lg", type=float, default=3000.0)
    p.add_argument("--harmonic", type=float, default=2.0, help="1 = fundamental, 2 = harmonic emission")
    p.add_argument("--lg-min", type=float, default=30.0, help="smallest trial l_g (m)")
    p.add_argument("--lg-max", type=float, default=3e6, help="largest trial l_g (m)")
    p.add_argument("--n-lg", type=int, default=31)
    p.add_argument("--tag", default="", help="suffix for output file names")
    p.add_argument("--gap", type=float, default=150.0, help="exclude data within this many s before onset")
    a = p.parse_args()
    cfg = Cfg(harmonic=a.harmonic, gap=a.gap, lg_grid=tuple(np.geomspace(a.lg_min, a.lg_max, a.n_lg)))
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "fetch":
        s = dt.date.fromisoformat(a.start); e = dt.date.fromisoformat(a.end or a.start)
        fetch(cfg, s, e, a.keep_raw)
    else:
        inj = (a.inject, a.inject_lg) if a.inject else None
        res = search(cfg, inject=inj)
        name = ("search_injected" if inj else "search") + (f"_{a.tag}" if a.tag else "")
        save_and_plot(res, name)
        print(f"Wrote {OUT/(name + '.json')} and .png")


if __name__ == "__main__":
    main()
