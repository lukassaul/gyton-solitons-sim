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
    python lag_spectrum.py screen --start 2011-01-01 --end 2014-12-31   # cheap 1-min scan
    python lag_spectrum.py fetch --from-candidates                      # full-res only where needed
    python lag_spectrum.py fetch --start 2012-03-01 --end 2012-06-30    # or a plain date range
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


def per_sample_freq(freq, shape):
    """FREQUENCY may be one list for all records or one per record (RAD1 list mode)."""
    freq = np.asarray(freq, float)
    if freq.size == shape[1]:
        return np.broadcast_to(freq.ravel(), shape)
    if freq.size == shape[0] * shape[1]:
        return freq.reshape(shape)
    raise ValueError(f"FREQUENCY shape {freq.shape} does not match data {shape}")


def bin_by_freq(a, idx, nb):
    """Mean of finite samples per record in each band bin; idx may vary per record."""
    out = np.full((a.shape[0], nb), np.nan)
    for b in range(nb):
        m = (idx == b) & np.isfinite(a)
        n = m.sum(axis=1)
        tot = np.where(m, a, 0.0).sum(axis=1)
        out[:, b] = np.where(n > 0, tot / np.maximum(n, 1), np.nan)
    return out


def read_band(path, band):
    """Per-sample arrays on the band's fixed bins: t_abs [nrec] (s from J2000),
    tch [nrec, nb] sample times, eS, eZ [nrec, nb] fractional excesses."""
    import cdflib
    c = cdflib.CDF(str(path))
    ep = np.asarray(c.varget("Epoch"), dtype=np.int64)
    t = ep.astype(float) * 1e-9
    get = lambda v: np.asarray(c.varget(v), float)
    S, SP, Z = get("PSD_V2_S"), get("PSD_V2_SP"), get("PSD_V2_Z")
    F = per_sample_freq(get("FREQUENCY"), S.shape)
    mode = np.asarray(c.varget("RECEIVER_MODE")).reshape(S.shape)
    tim = get("TIMING_S").reshape(S.shape)
    # RAD2 sweeps (mode 2); RAD1 runs a 32-frequency list (mode 1 on these days, 3 in older files).
    ok_mode = (mode == 2) | (((mode == 1) | (mode == 3)) & (band == "rad1"))
    for a in (S, SP, Z):
        a[(a <= 0) | ~np.isfinite(a) | (a > 1e20) | ~ok_mode | ~(F > 0)] = np.nan
    tim[~np.isfinite(tim) | (np.abs(tim) > 300)] = 0.0
    xs = 0.5 * (S + SP)
    edges = EDGES[band]
    nb = len(edges) - 1
    idx = np.digitize(np.where(F > 0, F, -1.0), edges) - 1
    binned = lambda a: bin_by_freq(a, idx, nb)
    xs_b, z_b = binned(xs), binned(Z)
    tch = t[:, None] + binned(tim)
    trel = t - t[0]
    bgS, bgZ = ps.background(xs_b, trel), ps.background(z_b, trel)
    return dict(t=t, tch=tch, eS=xs_b / bgS - 1, eZ=z_b / bgZ - 1,
                fc=np.sqrt(edges[:-1] * edges[1:]))


DAYLOG = OUT / "lag_days.json"


def load_daylog():
    log = {}
    if DAYLOG.exists():
        log = json.loads(DAYLOG.read_text())
    for f in glob.glob(str(WIN / "*_*.npz")):        # days fetched before the log existed
        tag = Path(f).name.split("_")[1]
        log.setdefault(tag, {"bursts": [], "from_files": True})
    return log


def save_daylog(log):
    OUT.mkdir(exist_ok=True)
    DAYLOG.write_text(json.dumps(log, indent=0, sort_keys=True))


def diag_band(day, band):
    """Print what reading one day of RAD1/RAD2 keeps and rejects."""
    import cdflib
    p = download(band, day)
    if p is None:
        print("no file"); return
    c = cdflib.CDF(str(p))
    mode = np.asarray(c.varget("RECEIVER_MODE")); cfgm = np.asarray(c.varget("SENSOR_CONFIG"))
    S = np.asarray(c.varget("PSD_V2_S"), float); freq = np.asarray(c.varget("FREQUENCY"), float).ravel()
    freq = freq[freq > 0]
    for v in ("FREQUENCY", "RECEIVER_MODE", "SENSOR_CONFIG"):
        try:
            at = c.varattsget(v)
            print(f"  {v} shape {np.shape(c.varget(v))}: " +
                  "; ".join(f"{k}={at[k]}" for k in ("CATDESC", "VAR_NOTES", "FIELDNAM") if k in at))
        except Exception as e:
            print(f"  {v}: {e}")
    vals, cnts = np.unique(mode, return_counts=True)
    print(f"{band} {day}: records {S.shape[0]}, channels {S.shape[1]}, freq {freq.min():.4g}..{freq.max():.4g} Hz")
    print(f"  RECEIVER_MODE counts: {dict(zip(vals.tolist(), cnts.tolist()))}")
    v, n = np.unique(cfgm, return_counts=True); print(f"  SENSOR_CONFIG counts: {dict(zip(v.tolist(), n.tolist()))}")
    fin = S[np.isfinite(S) & (S > 0)]
    if fin.size:
        print(f"  PSD_V2_S positive finite: {fin.size}/{S.size}; percentiles 1/50/99: "
              f"{np.percentile(fin, [1, 50, 99])}")
    d = read_band(p, band)
    print(f"  after read_band: finite fraction eS {np.isfinite(d['eS']).mean():.2f}, eZ {np.isfinite(d['eZ']).mean():.2f}")


def fetch(start, end, keep_raw=False, days=None, force=False):
    WIN.mkdir(parents=True, exist_ok=True)
    cfg = ps.Cfg()
    log = load_daylog()
    if days is None:
        days, d = [], start
        while d <= end:
            days.append(d); d += dt.timedelta(days=1)
    nb_tot = nq_tot = skipped = 0
    for day in days:
        tag = f"{day:%Y%m%d}"
        if tag in log and not force:
            skipped += 1
            continue
        try:
            p2, p1 = download("rad2", day), download("rad1", day)
            if p2 is None or p1 is None:
                print(f"{tag}: missing file")
                log[tag] = {"bursts": [], "missing": True}; save_daylog(log)
                continue
            d2, d1 = read_band(p2, "rad2"), read_band(p1, "rad1")
            starts, peaks = ps.detect_bursts(d2["eZ"], d2["t"] - d2["t"][0], cfg)
            ts = d2["t"][starts]
            nb = nq = 0
            saved_t0 = []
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
                saved_t0.append(t0)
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
            log[tag] = {"bursts": [int(x) % 86400 for x in saved_t0], "quiet": nq, "v": 3}
            save_daylog(log)
            print(f"{tag}: {nb} bursts, {nq} quiet windows", flush=True)
            if not keep_raw:
                p2.unlink(); p1.unlink()
        except Exception as e:
            print(f"{tag}: failed ({e})")
    print(f"Total: {nb_tot} bursts, {nq_tot} quiet windows in {WIN}; {skipped} days already done (skipped)")



# ----------------------------------------------------------------------------
# Screening: candidate isolated bursts from 1-minute summaries (cheap)
# ----------------------------------------------------------------------------

HAPI = "https://cdaweb.gsfc.nasa.gov/hapi"
CAND = OUT / "candidates.csv"


def screen(start, end, thresh=3.0, frac=0.3, iso_before=17, iso_after=10):
    """Scan WI_H1_WAV (1-min E_VOLTAGE_RAD2) month by month for isolated
    bursts; write date,time candidates to out/candidates.csv. ~1/30 of the
    volume of the full-resolution L2 files."""
    import requests
    OUT.mkdir(exist_ok=True)
    rows_out = []
    m0 = dt.date(start.year, start.month, 1)
    while m0 <= end:
        m1 = (m0.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        a, b = max(m0, start), min(m1 - dt.timedelta(days=1), end)
        params = dict(dataset="WI_H1_WAV@0", parameters="E_VOLTAGE_RAD2", format="csv",
                      start=f"{a}T00:00:00Z", stop=f"{b + dt.timedelta(days=1)}T00:00:00Z")
        try:
            r = requests.get(f"{HAPI}/data", params=params, timeout=(15, 900))
            r.raise_for_status()
        except Exception as e:
            print(f"{a:%Y-%m}: failed ({e})"); m0 = m1; continue
        times, vals = [], []
        for line in r.text.splitlines():
            parts = line.split(",")
            if len(parts) < 10 or not parts[0][:1].isdigit():
                continue
            times.append(np.datetime64(parts[0].rstrip("Z"), "s"))
            v = np.array(parts[1:], float)
            v[(v <= 0) | (v > 1e30)] = np.nan
            vals.append(v)
        if not vals:
            print(f"{a:%Y-%m}: no data"); m0 = m1; continue
        T = np.array(times); V = np.vstack(vals)
        n_month = 0
        for day in np.unique(T.astype("datetime64[D]")):
            m = T.astype("datetime64[D]") == day
            Vd, Td = V[m], T[m]
            bg = np.nanpercentile(Vd, 40, axis=0)
            e = (Vd / bg) ** 2 - 1                      # voltage -> power excess
            on = np.nanmean(e > thresh, axis=1) >= frac
            starts = np.where(on & ~np.r_[False, on[:-1]])[0]
            for s_ in starts:
                t0 = Td[s_]
                others = Td[starts]
                dtm = (others - t0).astype("timedelta64[m]").astype(int)
                if np.any((dtm != 0) & (dtm > -iso_before) & (dtm < iso_after)):
                    continue
                rows_out.append((str(day), str(t0)[11:19]))
                n_month += 1
        print(f"{a:%Y-%m}: {n_month} candidate isolated bursts", flush=True)
        m0 = m1
    with open(CAND, "w") as f:
        f.write("date,time\n")
        for d_, t_ in rows_out:
            f.write(f"{d_},{t_}\n")
    days = sorted({d_ for d_, _ in rows_out})
    print(f"Wrote {CAND}: {len(rows_out)} candidates on {len(days)} days")


def candidate_days():
    if not CAND.exists():
        sys.exit("No out/candidates.csv; run 'screen' first.")
    days = set()
    for line in CAND.read_text().splitlines()[1:]:
        if line.strip():
            days.add(dt.date.fromisoformat(line.split(",")[0]))
    return sorted(days)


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
    Y = np.full((nb, len(taus)), np.nan)
    for j in range(nb):
        if not np.isfinite(on[j]):
            continue
        if inject is not None:                    # box-shaped precursor of amp x peak, 3 boxes long
            amp, lg = inject
            L = float(ps.lead_time(fc[j], lg, cfg.harmonic))
            sel = (t[:, j] > on[j] - L - 1.5 * box) & (t[:, j] < on[j] - L + 1.5 * box)
            eS[sel, j] += amp * pk[j]
        x = (eS[:, j] - rho[j] * eZ[:, j]) / pk[j]
        y = eZ[:, j] / pk[j]                       # ordinary early emission (Z)
        # Subtract this burst's own pre-onset baseline, so a uniform offset
        # (activity before bursts that quiet windows lack) cancels; what remains
        # is extra power at particular lags.
        ref = (t[:, j] >= on[j] - 1300) & (t[:, j] <= on[j] - cfg.gap) & np.isfinite(x) & np.isfinite(y)
        if ref.sum() < 5:
            continue
        x = x - np.median(x[ref]); y = y - np.median(y[ref])
        for i, tau in enumerate(taus):
            c = on[j] - tau
            sel = (np.abs(t[:, j] - c) <= box / 2) & np.isfinite(x) & np.isfinite(y)
            if sel.sum() >= 1 and c + box / 2 <= on[j] - cfg.gap:
                X[j, i] = np.mean(x[sel]); Y[j, i] = np.mean(y[sel])
    lag_curves.last_y = Y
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
    for k, name in (("r1", "RAD1"), ("r2", "RAD2")):
        cnt = np.sum([np.isfinite(prm[k][0]) for prm in params], axis=0)
        nfin = np.sum([np.isfinite(b[f"{k}_eZ"]).mean() for b in bursts]) / max(len(bursts), 1)
        print(f"  {name}: bursts with a usable onset per band {cnt.tolist()} "
              f"(bands at {[round(f/1e3) for f in fc[k]]} kHz); finite data fraction {nfin:.2f}", flush=True)
    def stack(windows, use_params, inj):
        per = {k: [] for k, _ in bands}; pery = {k: [] for k, _ in bands}
        for w, prm in zip(windows, use_params):
            for k, _ in bands:
                on, pk, rho = prm[k]
                per[k].append(lag_curves(w, k, on, pk, rho, cfg, taus, inj, fc[k]))
                pery[k].append(lag_curves.last_y)
        out_ = {}
        for k, _ in bands:
            Xs = trimmed(np.array(per[k]), axis=0); Ys = trimmed(np.array(pery[k]), axis=0)
            R = np.full_like(Xs, np.nan); kap = np.full(Xs.shape[0], np.nan)
            for j in range(Xs.shape[0]):           # remove the part of X that tracks ordinary emission
                m = np.isfinite(Xs[j]) & np.isfinite(Ys[j])
                if m.sum() >= 5 and np.sum(Ys[j][m] ** 2) > 0:
                    kap[j] = np.sum(Xs[j][m] * Ys[j][m]) / np.sum(Ys[j][m] ** 2)
                    R[j] = Xs[j] - kap[j] * Ys[j]
            out_[k] = R; out_[k + "_X"] = Xs; out_[k + "_Y"] = Ys; out_[k + "_kappa"] = kap
        return out_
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
    def model_stat(stacks):                      # raw diagnostic: mean of the stack along L(f)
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

    def profile(L, box):
        """Expected stacked excess vs tau for a unit precursor 3 boxes long centred at lead L."""
        lo, hi = taus - box / 2, taus + box / 2
        return np.clip(np.minimum(hi, L + 1.5 * box) - np.maximum(lo, L - 1.5 * box), 0, None) / box

    def amps(stk):
        """Per l_g and band: precursor amplitude A from X = kappa*Y + A*profile, fitted jointly,
        so the leakage term cannot absorb a precursor and vice versa."""
        cols = [(k, j) for k, _ in bands for j in range(len(fc[k]))]
        A = np.full((len(lg), len(cols)), np.nan)
        for c, (k, j) in enumerate(cols):
            x, y = stk[k + "_X"][j], stk[k + "_Y"][j]
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 8:
                continue
            box = BOX["rad1" if k == "r1" else "rad2"]
            for i, l in enumerate(lg):
                pr = profile(float(ps.lead_time(fc[k][j], l, cfg.harmonic)), box)
                if (pr[m] > 0.5).sum() < 2:
                    continue
                D = np.column_stack([y[m], pr[m]])
                A[i, c] = np.linalg.lstsq(D, x[m], rcond=None)[0][1]
        return A

    AD = amps(data)
    AN = np.array([amps(nl) for nl in nulls])
    wv = 1.0 / np.nanvar(AN, axis=0, ddof=1)           # band weights from the nulls only
    wv[~np.isfinite(wv)] = 0.0
    def combine_amps(A):
        w = np.where(np.isfinite(A), wv, 0.0)
        tot = w.sum(axis=-1)
        return np.where(tot > 0, np.nansum(np.where(np.isfinite(A), A, 0) * w, axis=-1) / np.maximum(tot, 1e-300), np.nan)
    M = combine_amps(AD)
    MN = combine_amps(AN)
    MX = model_stat({k: data[k + "_X"] for k, _ in bands})
    MXN = np.array([model_stat({k: nl[k + "_X"] for k, _ in bands}) for nl in nulls])
    MY = model_stat({k: data[k + "_Y"] for k, _ in bands})
    MYN = np.array([model_stat({k: nl[k + "_Y"] for k, _ in bands}) for nl in nulls])
    mu, sd = np.nanmean(MN, axis=0), np.nanstd(MN, axis=0, ddof=1) * infl
    sig = (M - mu) / sd
    nmax = np.nanmax((MN - mu) / sd, axis=1)
    zx = lambda a, an: (a - np.nanmean(an, axis=0)) / (np.nanstd(an, axis=0, ddof=1) * infl)
    sigX, sigY = zx(MX, MXN), zx(MY, MYN)
    print(f"\n[{label}] {len(bursts)} bursts, {len(quiet)} quiet windows, gap {cfg.gap:.0f} s")
    print("   l_g (m)   amplitude A   null sd   sigma  |  raw X sigma | Z early (Y) sigma")
    for i in range(len(lg)):
        flag = "  <--" if abs(sig[i]) > 3 else "     "
        print(f"  {lg[i]:9.3g}   {M[i]:+.2e}    {sd[i]:.2e}  {sig[i]:+5.1f}{flag} |  {sigX[i]:+5.1f}      | {sigY[i]:+5.1f}")
    best = int(np.nanargmax(sig))
    print(f"largest: {sig[best]:+.1f} sigma at l_g = {lg[best]:.3g} m; null maxima median "
          f"{np.nanmedian(nmax):+.1f}, worst {np.nanmax(nmax):+.1f}; fraction beating data "
          f"{np.mean(nmax >= sig[best]):.2f}")
    for k, name in (("r1", "RAD1"), ("r2", "RAD2")):
        s = out[k]["sig"]
        if np.isfinite(s).any() and np.nanmax(np.abs(s)) > 0:
            j, i = np.unravel_index(np.nanargmax(s), s.shape)
            print(f"  {name}: hottest cell {s[j, i]:+.1f} sigma at {fc[k][j]/1e3:.0f} kHz, tau = {taus[i]:.0f} s")
    # ---- Amplitude limits per band and the (l_g, g) exclusion curve -------------------
    # Prediction: A_f = g * R_f(l_g), R_f = (1/4) (k_T l_g)^(-3/2), k_T = 2 pi f / c, with g <= 1
    # the share of the oscillation along the line of sight (beaming, cos theta).
    cols = [(k, j) for k, _ in bands for j in range(len(fc[k]))]
    fcol = np.array([fc[k][j] for k, j in cols])
    sdA = np.nanstd(AN, axis=0, ddof=1) * infl
    print("\n  per-band amplitude limits at large l_g (leads saturated), 95% one-sided:")
    print("   band (kHz)   A          sd        A95       l_g reach for g=1 (km)")
    A95 = np.maximum(AD[-1], 0) + 1.645 * sdA[-1]
    for c, f in enumerate(fcol):
        if np.isfinite(A95[c]):
            reach = (3e8 / (2 * np.pi * f)) * (1 / (4 * A95[c])) ** (2 / 3) / 1e3
            print(f"   {f/1e3:9.0f}   {AD[-1, c]:+.2e}  {sdA[-1, c]:.2e}  {A95[c]:.2e}   {reach:8.1f}")
    Rm = 0.25 * (2 * np.pi * fcol[None, :] / 3e8 * lg[:, None]) ** -1.5
    def gfit(A):
        ok = np.isfinite(A) & (wv > 0)
        num = np.where(ok, wv * Rm * np.where(ok, A, 0), 0).sum(-1)
        den = np.where(ok, wv * Rm ** 2, 0).sum(-1)
        return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)
    gD, gN = gfit(AD), gfit(AN)
    gsd = np.nanstd(gN, axis=0, ddof=1) * infl
    g95 = np.maximum(gD, 0) + 1.645 * gsd
    print("\n  exclusion: largest allowed g (share of oscillation along line of sight) vs l_g")
    print("   l_g (m)     g_hat      g95")
    for i in range(len(lg)):
        if np.isfinite(g95[i]):
            note = "  excluded for any g<=1" if g95[i] < 1 else ""
            print(f"  {lg[i]:9.3g}   {gD[i]:+.2e}   {g95[i]:.2e}{note}")
    res = dict(label=label, taus=taus.tolist(), lg=lg.tolist(), model=M.tolist(), model_sigma=sig.tolist(),
               null_max=nmax.tolist(), inject=inject, g95=g95.tolist(), g_hat=gD.tolist(),
               band_f=fcol.tolist(), band_A95=A95.tolist(),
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
    p.add_argument("cmd", choices=["selftest", "screen", "fetch", "run", "diag"])
    p.add_argument("--days-file", help="fetch the dates (YYYY-MM-DD, one per line) listed in this file")
    p.add_argument("--from-log", action="store_true", help="re-fetch days in out/lag_days.json that had bursts")
    p.add_argument("--from-candidates", action="store_true", help="fetch only days in out/candidates.csv")
    p.add_argument("--force", action="store_true", help="re-fetch days already processed")
    p.add_argument("--start"); p.add_argument("--end"); p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--inject", type=float); p.add_argument("--inject-lg", type=float, default=3000.0)
    p.add_argument("--gap", type=float, default=150.0)
    p.add_argument("--harmonic", type=float, default=2.0)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "screen":
        screen(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end or a.start)); return
    if a.cmd == "diag":
        d0 = dt.date.fromisoformat(a.start)
        diag_band(d0, "rad1"); diag_band(d0, "rad2"); return
    if a.cmd == "fetch":
        if a.days_file:
            days = [dt.date.fromisoformat(l.strip()) for l in open(a.days_file)
                    if l.strip() and not l.startswith("#")]
            fetch(None, None, a.keep_raw, days=days, force=a.force); return
        if a.from_log:
            log = load_daylog()
            burst_files = {Path(f).name.split("_")[1] for f in glob.glob(str(WIN / "burst_*.npz"))}
            keys = sorted(k for k, v in log.items()
                          if (v.get("bursts") or k in burst_files)
                          and (v.get("v") != 3 or k not in burst_files))   # stale, or missing on this machine
            print(f"re-fetching {len(keys)} burst days (days with no bursts and days already done here are skipped)")
            days = [dt.date(int(k[:4]), int(k[4:6]), int(k[6:])) for k in keys]
            fetch(None, None, a.keep_raw, days=days, force=True); return
        if a.from_candidates:
            fetch(None, None, a.keep_raw, days=candidate_days(), force=a.force); return
        s = dt.date.fromisoformat(a.start); e = dt.date.fromisoformat(a.end or a.start)
        fetch(s, e, a.keep_raw, force=a.force); return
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
