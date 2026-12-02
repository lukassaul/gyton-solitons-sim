#!/usr/bin/env python3
"""Search GLEAM source spectra for a vacuum resonance near 78 MHz.

Hypothesis (gyron model, Project doc claude/roll-transfer-suppression.md):
a resonance between waves and the vacuum's rolling gyrons absorbs light at a
fixed vacuum-frame frequency nu_0. Unlike 21-cm absorption, it acts on compact
sources, and its depth grows with path length. Harmonics may appear at m*nu_0.

Test: for each GLEAM source with a redshift, fit the spectrum on reference
bands away from the feature, measure the fractional residual in the feature
bands, and stack residuals in redshift bins. A vacuum resonance predicts a
residual that becomes more negative with distance. Band calibration errors
are common to all sources, so they shift every bin equally and cancel in the
slope versus distance.

Usage (needs internet; pip install numpy scipy matplotlib astropy astroquery):
    python gleam_resonance.py download          # GLEAM EGC + redshift cross-match
    python gleam_resonance.py analyse           # fits, stacks, null tests, plots
    python gleam_resonance.py selftest          # synthetic injection/recovery

Outputs go to ./out/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"

# GLEAM EGC sub-band centres (MHz), 7.68 MHz wide each.
GLEAM_FREQS = np.array([76, 84, 92, 99, 107, 115, 122, 130, 143, 151,
                        158, 166, 174, 181, 189, 197, 204, 212, 220, 227], float)


@dataclass
class Config:
    # Feature reported by EDGES: centre ~78.5 MHz, width ~20 MHz (69-89 MHz).
    feature_bands: tuple = (76.0, 84.0)
    edge_bands: tuple = (92.0,)                      # partially inside; reported separately
    harmonic_bands: tuple = (151.0, 158.0)           # 2 nu_0 ~ 157 MHz
    exclude_from_fit: tuple = (143.0, 151.0, 158.0, 166.0)   # keep the harmonic window out of the fit
    fit_min_mhz: float = 99.0
    curved: bool = False         # q*x^2 term; extrapolating curvature below the fit range is fragile
    min_fit_bands: int = 8
    max_frac_err: float = 0.3    # drop band points with sigma_S/S above this
    z_bins: tuple = (0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 6.0)
    n_boot: int = 500
    seed: int = 1
    match_radius_arcsec: float = 15.0


# ----------------------------------------------------------------------------
# Download (needs astropy + astroquery)
# ----------------------------------------------------------------------------

REDSHIFT_CATALOGS = {
    # name: (VizieR table, redshift column)
    "milliquas": ("VII/294/catalog", "z"),
    "6dfgs": ("VII/259/6dfgs", "cz"),     # cz in km/s; converted below
}


def download(cfg: Config, source: str = "auto") -> None:
    from astropy.table import Table, vstack
    import astropy.units as u
    from astroquery.xmatch import XMatch

    OUT.mkdir(exist_ok=True)
    gleam_path = OUT / "gleam_egc.fits"
    if not gleam_path.exists():
        t = _fetch_gleam(source)
        _save_table(t, gleam_path)
    gleam = Table.read(gleam_path)
    ra, dec = _radec_cols(gleam)
    print(f"GLEAM rows: {len(gleam)}  (RA/Dec columns: {ra}, {dec})")
    print(f"Sub-band flux columns found: {len(flux_columns(gleam.colnames))}")

    pos = Table({"gid": np.arange(len(gleam)),
                 "ra": _filled(gleam[ra]), "dec": _filled(gleam[dec])})
    matches = []
    import socket
    try:
        socket.create_connection(("cdsxmatch.u-strasbg.fr", 443), timeout=10).close()
        xmatch_ok = True
    except OSError:
        print("CDS XMatch host unreachable; skipping it.")
        xmatch_ok = False
    if source == "heasarc":
        xmatch_ok = False
    for name, (vtab, zcol) in (REDSHIFT_CATALOGS.items() if xmatch_ok else []):
        print(f"Cross-matching with {name} ({vtab}) within {cfg.match_radius_arcsec}\" ...")
        parts = []
        try:
            for s in range(0, len(pos), 50000):      # chunk uploads to CDS XMatch
                parts.append(XMatch.query(cat1=pos[s:s + 50000], cat2=f"vizier:{vtab}",
                                          max_distance=cfg.match_radius_arcsec * u.arcsec,
                                          colRA1="ra", colDec1="dec"))
                print(f"  rows {s}-{min(s + 50000, len(pos))}: {len(parts[-1])} matches")
            m = vstack(parts)
        except Exception as e:  # keep going with whatever catalogues work
            print(f"  failed: {e}")
            continue
        zc = _find_col(m, [zcol, "z", "Z", "zhelio", "cz"])
        if zc is None:
            print(f"  no redshift column found in {m.colnames}")
            continue
        z = _filled(m[zc])
        if zc.lower() == "cz":
            z = z / 299792.458
        keep = np.isfinite(z) & (z > 0)
        sub = Table({"gid": m["gid"][keep], "z": z[keep],
                     "sep": m["angDist"][keep], "zsrc": [name] * keep.sum()})
        print(f"  {keep.sum()} matches with redshift")
        matches.append(sub)
    if not matches:
        print("CDS XMatch unavailable; falling back to a local cross-match with HEASARC catalogues.")
        matches = _local_xmatch(pos, cfg)
    if not matches:
        sys.exit("No redshift matches; check network / catalogue names.")
    allm = vstack(matches)
    # One redshift per GLEAM source: nearest counterpart; drop sources whose
    # counterparts disagree strongly (confusion).
    order = np.lexsort((allm["sep"], allm["gid"]))
    allm = allm[order]
    best, conflict = {}, set()
    for row in allm:
        g = int(row["gid"])
        if g not in best:
            best[g] = float(row["z"])
        elif abs(float(row["z"]) - best[g]) > 0.05 * (1 + best[g]):
            conflict.add(g)
    gids = np.array([g for g in best if g not in conflict], dtype=int)
    zs = np.array([best[g] for g in gids])
    print(f"  {len(conflict)} sources dropped for conflicting redshifts")
    np.savez(OUT / "redshifts.npz", gid=gids, z=zs)
    print(f"Saved {len(gids)} GLEAM sources with redshifts.")


CDS_FTP_HOSTS = ["https://cdsarc.cds.unistra.fr/ftp/cats/VIII/100/",
                 "https://cdsarc.u-strasbg.fr/ftp/cats/VIII/100/"]
TAP_SERVICES = [  # (url, table name)
    ("https://tapvizier.cds.unistra.fr/TAPVizieR/tap", '"VIII/100/gleamegc"'),
    ("http://tapvizier.cds.unistra.fr/TAPVizieR/tap", '"VIII/100/gleamegc"'),
    ("https://heasarc.gsfc.nasa.gov/xamin/vo/tap", "gleamegcat"),
]
VIZIER_MIRRORS = ["vizier.cds.unistra.fr", "vizier.iucaa.in", "vizieridia.saao.ac.za"]


def _reachable(url, timeout=10):
    """Quick TCP check so dead servers are skipped instead of hanging."""
    import socket
    from urllib.parse import urlparse
    u = urlparse(url if "://" in url else "https://" + url)
    port = u.port or (443 if u.scheme == "https" else 80)
    try:
        socket.create_connection((u.hostname, port), timeout=timeout).close()
        return True
    except OSError as e:
        print(f"  {u.hostname}:{port} unreachable ({e}); skipping")
        return False


def _fetch_gleam(source="auto"):
    """GLEAM EGC, trying in turn: CDS archive file, TAP (VizieR, HEASARC),
    VizieR mirrors. Prints why each route failed. source='heasarc' goes
    straight to HEASARC."""
    from astropy.table import Table
    from astropy.utils.data import download_file
    print("Downloading GLEAM EGC (VIII/100), ~307k rows ...")
    hosts = [] if source == "heasarc" else CDS_FTP_HOSTS
    taps = [t for t in TAP_SERVICES if source != "heasarc" or "heasarc" in t[0]]
    mirrors = [] if source == "heasarc" else VIZIER_MIRRORS
    for base in hosts:
        if not _reachable(base):
            continue
        try:
            readme = download_file(base + "ReadMe", cache=True)
            dat = None
            for name in ("gleamegc.dat.gz", "gleamegc.dat"):
                try:
                    dat = download_file(base + name, cache=True, show_progress=True)
                    break
                except Exception:
                    pass
            if dat is None:
                raise IOError("gleamegc.dat not found")
            print(f"  got it from {base}")
            return Table.read(dat, readme=readme, format="ascii.cds")
        except Exception as e:
            print(f"  {base}: {e}")
    try:
        import pyvo
        for url, table in taps:
            if not _reachable(url):
                continue
            try:
                print(f"  TAP {url} ...")
                svc = pyvo.dal.TAPService(url)
                cols = _needed_columns(svc, table)
                sel = ", ".join(cols) if cols else "*"
                print(f"    requesting {len(cols) if cols else 'all'} columns")
                t = _run_tap(svc, f"SELECT {sel} FROM {table}", maxrec=400000)
                print(f"  got {len(t)} rows from {url}")
                return t
            except Exception as e:
                print(f"    failed: {e}")
    except ImportError:
        print("  pyvo not installed; skipping TAP")
    from astroquery.vizier import Vizier
    for server in mirrors:
        if not _reachable(server):
            continue
        try:
            print(f"  VizieR {server} ...")
            v = Vizier(row_limit=-1, columns=["**"], timeout=600, vizier_server=server)
            cats = v.get_catalogs("VIII/100")
            keys = list(cats.keys())
            key = next((k for k in keys if k.endswith("gleamegc")), keys[0])
            return cats[key]
        except Exception as e:
            print(f"    failed: {e}")
    sys.exit("All download routes failed. Run the network checks in the README.")


HEASARC_TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
HEASARC_REDSHIFT_TABLES = ["milliquas", "sixdfgs", "zcat"]   # tried in turn; missing ones are skipped


def _local_xmatch(pos, cfg):
    """Download (ra, dec, z) from HEASARC redshift tables and match locally."""
    import pyvo
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import astropy.units as u
    svc = pyvo.dal.TAPService(HEASARC_TAP)
    gc = SkyCoord(pos["ra"] * u.deg, pos["dec"] * u.deg)
    out = []
    for tab in HEASARC_REDSHIFT_TABLES:
        cache = OUT / f"heasarc_{tab}.fits"
        try:
            if cache.exists():
                t = Table.read(cache)
            else:
                print(f"  HEASARC {tab}: downloading ra, dec, redshift ...")
                cols = [c.name for c in svc.tables[tab].columns]
                zc = next((c for c in ("redshift", "z", "zhelio") if c in cols), None)
                if zc is not None:
                    zexpr, cond = zc, f"{zc} > 0"
                elif "radial_velocity" in cols:            # 6dFGS: cz in km/s
                    zexpr, cond = "radial_velocity / 299792.458", "radial_velocity > 0"
                else:
                    print(f"    no redshift column in {cols[:15]}")
                    continue
                t = _run_tap(svc, f"SELECT ra, dec, {zexpr} AS z FROM {tab} WHERE {cond}",
                             maxrec=3_000_000)
                _save_table(t, cache)
            ra, dec, z = _filled(t["ra"]), _filled(t["dec"]), _filled(t["z"])
            ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z) & (z > 0)
            cc = SkyCoord(ra[ok] * u.deg, dec[ok] * u.deg)
            idx, sep, _ = gc.match_to_catalog_sky(cc)
            m = sep.arcsec < cfg.match_radius_arcsec
            print(f"  HEASARC {tab}: {ok.sum()} objects with z, {m.sum()} GLEAM matches")
            out.append(Table({"gid": np.asarray(pos["gid"])[m], "z": z[ok][idx[m]],
                              "sep": sep.arcsec[m], "zsrc": [tab] * int(m.sum())}))
        except Exception as e:
            print(f"    {tab} failed: {e}")
    return out


def _needed_columns(svc, table):
    """Position and sub-band flux/error columns of the GLEAM table, from the
    service's table metadata. Returns [] if the metadata can't be read."""
    import time
    name = table.strip('"')
    try:
        t0 = time.time()
        res = svc.run_sync(f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = '{name}'")
        names = [str(c) for c in res.to_table()["column_name"]]
        print(f"    table has {len(names)} columns (metadata in {time.time()-t0:.0f} s)")
    except Exception as e:
        print(f"    could not read column list ({e}); requesting all columns")
        return []
    keep = [n for n in names if n.lower() in ("ra", "dec", "raj2000", "dej2000", "name", "gleam")]
    fc = flux_columns(names)
    for c, e in fc.values():
        keep += [c, e]
    if len(fc) < 15 or not any(n.lower() in ("ra", "raj2000") for n in keep):
        print(f"    expected columns not found (fluxes: {len(fc)}); sample: {names[:30]}")
        return []
    return [f'"{n}"' if not n.isidentifier() else n for n in keep]


def _run_tap(svc, query, maxrec):
    """Async TAP query with a status line every 30 s; 60 min limit."""
    import time
    job = svc.submit_job(query, maxrec=maxrec)
    job.run()
    t0 = time.time()
    while True:
        phase = job.phase
        print(f"    job {phase} after {time.time()-t0:.0f} s", flush=True)
        if phase in ("COMPLETED", "ERROR", "ABORTED"):
            break
        if time.time() - t0 > 3600:
            job.abort()
            raise TimeoutError("TAP job exceeded 60 min")
        time.sleep(30)
    job.raise_if_error()
    url = job.result_uri
    OUT.mkdir(exist_ok=True)
    import hashlib
    dest = OUT / f"tap_result_{hashlib.md5(query.encode()).hexdigest()[:10]}.vot"
    dest.unlink(missing_ok=True)       # a partial file from an earlier job can't be resumed
    _download_resumable(url, dest)
    from astropy.io.votable import parse_single_table
    print("    parsing ...", flush=True)
    return parse_single_table(str(dest)).to_table()


def _download_resumable(url, dest, attempts=10):
    """Stream a URL to disk with read timeouts, progress, and Range resume."""
    import time
    import requests
    for attempt in range(1, attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, stream=True, timeout=(15, 60), headers=headers) as r:
                if have and r.status_code != 206:      # server ignored Range: restart
                    have = 0
                    dest.unlink(missing_ok=True)
                if r.status_code == 416:               # already complete
                    return
                r.raise_for_status()
                total = r.headers.get("Content-Length")
                total = int(total) + have if total else None
                mode = "ab" if have else "wb"
                got, t0, last = have, time.time(), 0.0
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 5:
                            pct = f" / {total/1e6:.1f} MB" if total else ""
                            print(f"    {got/1e6:.1f} MB{pct}", flush=True)
                            last = time.time()
                if total is None or got >= total:
                    print(f"    downloaded {got/1e6:.1f} MB in {time.time()-t0:.0f} s")
                    return
                print(f"    connection ended at {got/1e6:.1f} MB; resuming")
        except Exception as e:
            print(f"    attempt {attempt} interrupted: {e}")
        time.sleep(min(5 * attempt, 30))
    raise IOError(f"download failed after {attempts} attempts: {url}")


def _save_table(t, path):
    """Write a table to FITS after dropping or converting columns FITS can't
    hold (object/mixed types such as HEASARC's '__row'). Falls back to a
    pickle so a long download is never lost."""
    import pickle
    from astropy.table import Table
    t = Table(t, masked=True, copy=False)
    for c in list(t.colnames):
        if c.startswith("__"):
            t.remove_column(c)
            continue
        if t[c].dtype.kind == "O":
            try:
                t[c] = np.array([float(v) if v not in (None, "") else np.nan for v in t[c]])
            except (TypeError, ValueError):
                t[c] = np.array([str(v) for v in t[c]])
    try:
        t.write(path, overwrite=True)
    except Exception as e:
        alt = Path(str(path) + ".pkl")
        print(f"  FITS write failed ({e}); saving {alt.name} instead")
        with open(alt, "wb") as f:
            pickle.dump(t, f)
        raise
    print(f"  saved {path.name}: {len(t)} rows, {len(t.colnames)} columns")


def _filled(col):
    """Masked column -> float array with NaN where masked (ignores odd fill values)."""
    mask = np.ma.getmaskarray(col)
    data = np.ma.getdata(col)
    try:
        out = np.array(data, dtype=float)
    except (TypeError, ValueError):
        out = np.array([float(v) if str(v).strip() not in ("", "?", "--", "None") else np.nan
                        for v in data])
    out[mask] = np.nan
    return out


def _radec_cols(t):
    for a, b in [("RAJ2000", "DEJ2000"), ("RA_ICRS", "DE_ICRS"), ("ra", "dec"), ("RA", "Dec")]:
        if a in t.colnames and b in t.colnames:
            return a, b
    raise KeyError(f"RA/Dec columns not found in {t.colnames[:20]}")


def _find_col(t, names):
    for n in names:
        if n in t.colnames:
            return n
    return None


def flux_columns(colnames):
    """Map frequency -> (flux col, error col) for integrated sub-band fluxes.

    Handles VizieR names (Fint076, e_Fint076) and original names
    (int_flux_076, err_int_flux_076).
    """
    out = {}
    for c in colnames:
        m = re.fullmatch(r"(?:Fint|int_flux_)(\d{2,3})(_mhz)?", c, flags=re.I)
        if m:
            f = float(m.group(1))
            for e in (f"e_{c}", f"err_{c}", f"{c}_error", f"{c}_err"):
                if e in colnames:
                    out[f] = (c, e)
                    break
    return dict(sorted(out.items()))


def load_spectra():
    from astropy.table import Table
    gleam = Table.read(OUT / "gleam_egc.fits")
    fc = flux_columns(gleam.colnames)
    if len(fc) < 15:
        sys.exit(f"Found only {len(fc)} sub-band flux columns: {list(fc)}")
    freqs = np.array(list(fc))
    S = np.column_stack([_filled(gleam[c]) for c, _ in fc.values()])
    E = np.column_stack([_filled(gleam[e]) for _, e in fc.values()])
    r = np.load(OUT / "redshifts.npz")
    return freqs, S[r["gid"]], E[r["gid"]], r["z"]


# ----------------------------------------------------------------------------
# Analysis (numpy only)
# ----------------------------------------------------------------------------

def fit_residuals(freqs, S, E, cfg: Config, test_bands):
    """Per-source log-residuals ln(S_obs/S_fit) at test_bands.

    The fit uses bands >= fit_min_mhz, excluding exclude_from_fit and the test
    bands themselves. Returns (resid [N, len(test_bands)], sigma, ok mask).
    """
    test_bands = tuple(test_bands)
    x = np.log(freqs / 150.0)
    good = np.isfinite(S) & np.isfinite(E) & (S > 0) & (E > 0) & (E / np.where(S > 0, S, 1) < cfg.max_frac_err)
    in_fit = (freqs >= cfg.fit_min_mhz) & ~np.isin(freqs, cfg.exclude_from_fit) & ~np.isin(freqs, test_bands)
    ti = [int(np.argmin(abs(freqs - b))) for b in test_bands]

    N = S.shape[0]
    resid = np.full((N, len(ti)), np.nan)
    sig = np.full((N, len(ti)), np.nan)
    ok = np.zeros(N, bool)
    ncoef = 3 if cfg.curved else 2
    for i in range(N):
        m = good[i] & in_fit
        if m.sum() < max(cfg.min_fit_bands, ncoef + 2):
            continue
        y = np.log(S[i, m])
        w = (S[i, m] / E[i, m]) ** 2          # 1/sigma_lnS^2
        A = np.vander(x[m], ncoef, increasing=True)
        Aw = A * w[:, None]
        cov = np.linalg.inv(A.T @ Aw)
        coef = cov @ (Aw.T @ y)
        for k, j in enumerate(ti):
            if not good[i, j]:
                continue
            a = np.vander(np.array([x[j]]), ncoef, increasing=True)[0]
            pred = a @ coef
            resid[i, k] = np.log(S[i, j]) - pred
            sig[i, k] = np.sqrt((E[i, j] / S[i, j]) ** 2 + a @ cov @ a)
        ok[i] = np.isfinite(resid[i]).any()
    return resid, sig, ok


def stack(z, r, s, bins, n_boot=500, seed=1, clip=5.0):
    """Weighted-mean residual per redshift bin with bootstrap errors.

    Each source's residual is averaged over the test bands first. Sources more
    than `clip` robust sigmas from the bin median are dropped (peaked-spectrum
    and confused sources).
    """
    rng = np.random.default_rng(seed)
    rr = np.nanmean(r, axis=1)
    ss = np.sqrt(np.nansum(s ** 2, axis=1)) / np.sum(np.isfinite(r), axis=1).clip(1)
    fin = np.isfinite(rr) & np.isfinite(ss) & (ss > 0)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = fin & (z >= lo) & (z < hi)
        if m.sum() < 20:
            continue
        x, w = rr[m], 1 / ss[m] ** 2
        med = np.median(x)
        mad = 1.4826 * np.median(abs(x - med))
        k = abs(x - med) < clip * max(mad, 1e-6)
        x, w, zz = x[k], w[k], z[m][k]
        mean = np.sum(w * x) / np.sum(w)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(x), len(x))
            boots.append(np.sum(w[idx] * x[idx]) / np.sum(w[idx]))
        rows.append(dict(z_lo=lo, z_hi=hi, z_med=float(np.median(zz)), n=int(len(x)),
                         mean=float(mean), err=float(np.std(boots)),
                         median=float(np.median(x))))
    return rows


def trend(rows, xkey="z_med"):
    """Weighted linear fit mean = a + b*x over bins; returns a, b, sigma_b."""
    if len(rows) < 3:
        return dict(a=np.nan, b=np.nan, sb=np.nan)
    x = np.array([r[xkey] for r in rows])
    y = np.array([r["mean"] for r in rows])
    e = np.array([r["err"] for r in rows])
    A = np.vstack([np.ones_like(x), x]).T
    W = 1 / e ** 2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    a, b = cov @ (A.T @ (W * y))
    chi2 = float(np.sum(W * (y - a - b * x) ** 2))
    return dict(a=float(a), b=float(b), sb=float(np.sqrt(cov[1, 1])),
                chi2=chi2, dof=len(x) - 2)


def run_test(freqs, S, E, z, cfg, bands, label):
    r, s, ok = fit_residuals(freqs, S, E, cfg, bands)
    rows = stack(z[ok], r[ok], s[ok], np.array(cfg.z_bins), cfg.n_boot, cfg.seed)
    t = trend(rows)
    print(f"{label:>22s} bands {bands}: slope d(resid)/dz = {t['b']:+.4f} +/- {t['sb']:.4f}"
          f"  (offset {t['a']:+.4f}; {sum(r['n'] for r in rows)} sources)")
    return dict(label=label, bands=list(bands), rows=rows, trend=t)


def analyse(cfg: Config, freqs=None, S=None, E=None, z=None, plot=True):
    if freqs is None:
        freqs, S, E, z = load_spectra()
    OUT.mkdir(exist_ok=True)
    results = {"config": asdict(cfg), "tests": []}
    results["tests"].append(run_test(freqs, S, E, z, cfg, cfg.feature_bands, "feature (76-84)"))
    results["tests"].append(run_test(freqs, S, E, z, cfg, cfg.edge_bands, "edge (92)"))
    results["tests"].append(run_test(freqs, S, E, z, cfg, cfg.harmonic_bands, "harmonic (151-158)"))

    # Null tests: same procedure on bands where the hypothesis predicts nothing.
    null_cfg = Config(**{**asdict(cfg), "exclude_from_fit": ()})
    for bands in [(107.0, 115.0), (189.0, 197.0), (220.0, 227.0)]:
        results["tests"].append(run_test(freqs, S, E, z, null_cfg, bands, "null"))
    # Shuffled redshifts: destroys any genuine distance dependence.
    rng = np.random.default_rng(cfg.seed + 7)
    results["tests"].append(run_test(freqs, S, E, rng.permutation(z), cfg,
                                     cfg.feature_bands, "feature, z shuffled"))

    with open(OUT / "summary.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    if plot:
        _plot(results)
    print(f"Wrote {OUT/'summary.json'}")
    return results


def scan(cfg: Config, freqs=None, S=None, E=None, z=None, plot=True):
    """Slope of residual vs redshift in each sub-band separately. The fit uses
    every other band from 72 MHz up, excluding the tested band and its
    neighbours within 10 MHz. A real line is localized; curvature evolution
    is smooth across bands."""
    if freqs is None:
        freqs, S, E, z = load_spectra()
    OUT.mkdir(exist_ok=True)
    rows = []
    for f in freqs:
        neigh = tuple(float(g) for g in freqs if abs(g - f) <= 10 and g != f)
        c = Config(**{**asdict(cfg), "fit_min_mhz": 70.0, "exclude_from_fit": neigh})
        r, s_, ok = fit_residuals(freqs, S, E, c, (float(f),))
        st = stack(z[ok], r[ok], s_[ok], np.array(cfg.z_bins), cfg.n_boot, cfg.seed)
        t = trend(st)
        rng = np.random.default_rng(cfg.seed + int(f))
        st0 = stack(rng.permutation(z[ok]), r[ok], s_[ok], np.array(cfg.z_bins), cfg.n_boot, cfg.seed)
        t0 = trend(st0)
        rows.append(dict(freq=float(f), slope=t["b"], err=t["sb"],
                         shuffled=t0["b"], shuffled_err=t0["sb"],
                         n=int(sum(x["n"] for x in st))))
        print(f"  {f:5.0f} MHz: slope {t['b']:+.4f} +/- {t['sb']:.4f}  ({t['b']/t['sb']:+.1f} sigma)"
              f"   shuffled {t0['b']:+.4f} +/- {t0['sb']:.4f}")
    sl = np.array([r["slope"] for r in rows]); er = np.array([r["err"] for r in rows])
    sh = np.array([r["shuffled"] for r in rows]); she = np.array([r["shuffled_err"] for r in rows])
    print(f"  scatter of slope/err across bands: {np.std(sl/er):.2f} (1 if errors are right);"
          f" shuffled: {np.std(sh/she):.2f}")
    with open(OUT / f"scan{'_curved' if cfg.curved else ''}.json", "w") as fh:
        json.dump({"config": asdict(cfg), "bands": rows}, fh, indent=1, default=float)
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        x = [r["freq"] for r in rows]
        ax.errorbar(x, 100 * sl, 100 * er, marker="o", ms=3, capsize=2, label="data")
        ax.errorbar(np.array(x) + 1.5, 100 * sh, 100 * she, marker=".", ms=2, capsize=1,
                    alpha=0.4, label="redshifts shuffled")
        ax.axhline(0, color="k", lw=0.6)
        for v in (78.5, 157.0):
            ax.axvline(v, color="r", lw=0.6, ls=":")
        ax.set_xlabel("sub-band (MHz)")
        ax.set_ylabel("d(residual)/dz  [% per unit z]")
        ax.set_title("Per-band slope vs redshift (a line is localized)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"scan{'_curved' if cfg.curved else ''}.png", dpi=150)
    return rows


def _plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for t in results["tests"]:
        if not t["rows"] or "shuffled" in t["label"]:
            continue
        x = [r["z_med"] for r in t["rows"]]
        y = [100 * r["mean"] for r in t["rows"]]
        e = [100 * r["err"] for r in t["rows"]]
        style = dict(alpha=0.35, lw=1) if t["label"] == "null" else dict(lw=1.8)
        ax.errorbar(x, y, e, marker="o", ms=3, capsize=2,
                    label=f"{t['label']} {t['bands']}", **style)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("redshift")
    ax.set_ylabel("stacked residual, ln(S_obs/S_fit) [%]")
    ax.set_title("GLEAM: residuals vs distance (vacuum resonance predicts a falling feature curve)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "resonance_stack.png", dpi=150)


# ----------------------------------------------------------------------------
# Synthetic injection / recovery
# ----------------------------------------------------------------------------

def synthetic(n=60000, depth_per_z=0.0, nu0=78.5, width=20.0, calib=0.03,
              noise=0.05, seed=3, curvature=0.05):
    """Power-law sources with scatter in index and curvature, per-band
    calibration offsets common to all sources, Gaussian noise, and an
    injected absorption exp(-depth_per_z * z * profile(nu))."""
    rng = np.random.default_rng(seed)
    f = GLEAM_FREQS
    x = np.log(f / 150)
    z = rng.lognormal(np.log(0.4), 0.9, n).clip(0.005, 5)
    S0 = 10 ** rng.uniform(-0.7, 1.0, n)
    alpha = rng.normal(-0.8, 0.2, n)
    q = rng.normal(0, curvature, n)
    lnS = np.log(S0)[:, None] + alpha[:, None] * x + q[:, None] * x ** 2
    band_cal = rng.normal(0, calib, f.size)                 # same for every source
    profile = np.exp(-0.5 * ((f - nu0) / (width / 2.355)) ** 2)
    lnS += band_cal - depth_per_z * z[:, None] * profile
    S = np.exp(lnS)
    E = noise * S
    S = S + rng.normal(0, 1, S.shape) * E
    return f, S, E, z


def selftest():
    cfg = Config(n_boot=100)
    print("Null injection (no feature):")
    f, S, E, z = synthetic(depth_per_z=0.0)
    r0 = analyse(cfg, f, S, E, z, plot=False)
    b0 = r0["tests"][0]["trend"]
    print("\nInjected feature, 1% per unit z at line centre:")
    f, S, E, z = synthetic(depth_per_z=0.01)
    r1 = analyse(cfg, f, S, E, z, plot=False)
    b1 = r1["tests"][0]["trend"]
    print(f"\nnull slope {b0['b']:+.4f}+/-{b0['sb']:.4f}; injected slope {b1['b']:+.4f}+/-{b1['sb']:.4f}")
    passed = abs(b0["b"]) < 4 * b0["sb"] and b1["b"] < -4 * b1["sb"]
    print("SELFTEST", "PASSED" if passed else "FAILED")
    return passed


# ----------------------------------------------------------------------------
# Redshift-sweep test: a resonance at vacuum-frame nu0 absorbs, in band nu_b,
# only light from sources behind the absorber distance 1 + z_a = nu0 / nu_b.
# ----------------------------------------------------------------------------

def band_residuals(freqs, S, E, cfg: Config):
    """Per-source, per-band log residuals; each band left out of its own fit
    together with neighbours within 10 MHz. Returns R, Sig [N, nbands]."""
    N, nb = S.shape
    R = np.full((N, nb), np.nan)
    Sig = np.full((N, nb), np.nan)
    for j, f in enumerate(freqs):
        neigh = tuple(float(g) for g in freqs if abs(g - f) <= 10 and g != f)
        c = Config(**{**asdict(cfg), "fit_min_mhz": 70.0, "exclude_from_fit": neigh})
        r, sg, _ = fit_residuals(freqs, S, E, c, (float(f),))
        R[:, j], Sig[:, j] = r[:, 0], sg[:, 0]
    return R, Sig


def step_fit(z, r, sg, za, min_side=80, clip=5.0):
    """Fit r = a + b z + A H(z - za) (weighted); A is the extra dimming of
    sources behind za. Errors scaled by sqrt(chi2/dof). Returns (A, sigma_A)."""
    m = np.isfinite(r) & np.isfinite(sg) & (sg > 0)
    z, r, sg = z[m], r[m], sg[m]
    med = np.median(r); mad = 1.4826 * np.median(abs(r - med))
    k = abs(r - med) < clip * max(mad, 1e-6)
    z, r, sg = z[k], r[k], sg[k]
    H = (z > za).astype(float)
    if H.sum() < min_side or (1 - H).sum() < min_side:
        return np.nan, np.nan
    A = np.column_stack([np.ones_like(z), z, H])
    s2int = 0.0
    for _ in range(3):   # add intrinsic scatter until chi2/dof ~ 1
        w = 1 / (sg ** 2 + s2int)
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        coef = cov @ (A.T @ (w * r))
        res = r - A @ coef
        s2int = max(0.0, np.median(res ** 2) / 0.455 - np.median(sg ** 2))
    chi2 = np.sum(w * res ** 2) / max(len(r) - 3, 1)
    return float(coef[2]), float(np.sqrt(cov[2, 2] * max(chi2, 1.0)))


def sweep(cfg: Config, freqs=None, S=None, E=None, z=None, plot=True,
          nu0_grid=None, za_range=(0.02, 3.5), quiet=False, n_shuffle=30):
    """Map of step amplitude A(nu0, z_a) and its combination over z_a.

    Uniform vacuum resonance at nu0: A < 0 in every band below nu0 (a stripe
    across z_a). A resonance confined to a slab of distance: A < 0 only for
    z_a inside the slab (a patch). A redshift-shuffled control calibrates the
    look-elsewhere effect."""
    if freqs is None:
        freqs, S, E, z = load_spectra()
    if nu0_grid is None:
        nu0_grid = np.geomspace(80, 460, 70)
    OUT.mkdir(exist_ok=True)
    print("Per-band residuals ...", flush=True)
    R, Sig = band_residuals(freqs, S, E, cfg)
    rng = np.random.default_rng(cfg.seed + 11)

    def run(zz):
        cells, comb = [], []
        for nu0 in nu0_grid:
            As, Es = [], []
            for j, fb in enumerate(freqs):
                if fb >= nu0:
                    continue
                za = nu0 / fb - 1
                if not (za_range[0] <= za <= za_range[1]):
                    continue
                a, e = step_fit(zz, R[:, j], Sig[:, j], za)
                if np.isfinite(a):
                    cells.append(dict(nu0=float(nu0), band=float(fb), za=float(za), A=a, err=e))
                    As.append(a); Es.append(e)
            if As:
                w = 1 / np.array(Es) ** 2
                Am = float(np.sum(w * np.array(As)) / np.sum(w))
                comb.append(dict(nu0=float(nu0), A=Am, err=float(1 / np.sqrt(np.sum(w))), nb=len(As)))
        return cells, comb

    cells, comb = run(z)
    # Empirical null: repeat with shuffled redshifts; significance of each nu0
    # is measured against the spread of the shuffled amplitudes at that nu0.
    nulls = []
    for k in range(n_shuffle):
        _, cb = run(rng.permutation(z))
        nulls.append({c["nu0"]: c["A"] for c in cb})
        if not quiet and (k + 1) % 10 == 0:
            print(f"  shuffle {k+1}/{n_shuffle}", flush=True)
    for c in comb:
        a0 = np.array([nl[c["nu0"]] for nl in nulls if c["nu0"] in nl])
        c["null_mean"], c["null_std"] = float(a0.mean()), float(a0.std(ddof=1))
        c["sig_emp"] = (c["A"] - c["null_mean"]) / c["null_std"]
        c["sig_formal"] = c["A"] / c["err"]
    # Look-elsewhere: most negative empirical significance in each shuffle.
    worst = []
    for i in range(n_shuffle):
        vals = [(nulls[i][c["nu0"]] - c["null_mean"]) / c["null_std"] for c in comb if c["nu0"] in nulls[i]]
        worst.append(min(vals))
    sig = np.array([c["sig_emp"] for c in comb])
    comb0 = [dict(nu0=c["nu0"], A=nulls[0].get(c["nu0"], np.nan)) for c in comb]
    if not quiet:
        print("\n  nu0 (MHz)  A_combined   null spread   sig_emp  (formal)  bands")
        for c in comb:
            flag = "  <--" if abs(c["sig_emp"]) > 3 else ""
            print(f"  {c['nu0']:7.1f}   {c['A']:+.4f}    {c['null_std']:.4f}     {c['sig_emp']:+5.1f}"
                  f"   ({c['sig_formal']:+5.1f})   {c['nb']}{flag}")
    worst = np.array(worst)
    print(f"\n  data: most negative {sig.min():+.1f} (empirical sigma) at "
          f"{comb[int(sig.argmin())]['nu0']:.0f} MHz")
    print(f"  shuffles: most negative per scan, median {np.median(worst):+.1f}, "
          f"worst {worst.min():+.1f}  (the data must beat this to count)")
    print(f"  fraction of shuffles with a deeper minimum: {np.mean(worst <= sig.min()):.2f}")
    res = dict(config=asdict(cfg), combined=comb, combined_shuffled=comb0,
               cells=cells, shuffle_minima=worst.tolist())
    with open(OUT / f"sweep{'_curved' if cfg.curved else ''}.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    if plot:
        _plot_sweep(res, cfg)
    return res


def _plot_sweep(res, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 1.3]))
    x = [c["nu0"] for c in res["combined"]]
    a1.plot(x, [c["sig_emp"] for c in res["combined"]], marker=".", lw=1.6, label="data")
    a1.plot(x, [(q["A"] - c["null_mean"]) / c["null_std"]
                for q, c in zip(res["combined_shuffled"], res["combined"])],
            marker=".", lw=1, alpha=0.5, label="one shuffle")
    a1.axhline(0, color="k", lw=0.6)
    w = np.median(res["shuffle_minima"])
    a1.axhline(w, color="gray", lw=0.6, ls="--", label="median shuffle minimum")
    a1.set_ylabel("combined step, empirical sigma\n(negative = absorption)")
    a1.legend(fontsize=8)
    c = res["cells"]
    sc = a2.scatter([q["nu0"] for q in c], [q["za"] for q in c],
                    c=[q["A"] / q["err"] for q in c], cmap="RdBu", vmin=-4, vmax=4, s=14)
    fig.colorbar(sc, ax=a2, label="step / sigma")
    a2.set_yscale("log")
    a2.set_xscale("log")
    a2.set_xlabel("vacuum-frame resonance frequency nu0 (MHz)")
    a2.set_ylabel("absorber redshift z_a")
    a2.set_title("uniform vacuum: blue vertical stripe; slab: blue patch", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"sweep{'_curved' if cfg.curved else ''}.png", dpi=150)


def synthetic_sweep(n=40000, nu0=150.0, depth=0.01, slab=None, seed=5, calib=0.03, noise=0.05):
    """Synthetic sources absorbed by a narrow vacuum line at nu0: in band b,
    sources behind z_a(b) = nu0/nu_b - 1 lose `depth`. Optional slab=(z1, z2)."""
    f, S, E, z = synthetic(n=n, depth_per_z=0.0, seed=seed, calib=calib, noise=noise)
    za = nu0 / f - 1
    hit = (f[None, :] < nu0) & (z[:, None] > za[None, :])
    if slab is not None:
        hit &= (za[None, :] >= slab[0]) & (za[None, :] <= slab[1])
    S = S * np.exp(-depth * hit)
    return f, S, E, z


def selftest_sweep():
    cfg = Config(curved=True, n_boot=50)
    grid = np.geomspace(90, 400, 30)
    print("Null:")
    r0 = sweep(cfg, *synthetic_sweep(depth=0.0), plot=False, nu0_grid=grid, quiet=True, n_shuffle=15)
    print("\nInjected 1% line at nu0 = 150 MHz:")
    r1 = sweep(cfg, *synthetic_sweep(depth=0.01), plot=False, nu0_grid=grid, quiet=True, n_shuffle=15)
    s1 = np.array([c["sig_emp"] for c in r1["combined"]])
    best = r1["combined"][int(s1.argmin())]["nu0"]
    s0 = np.array([c["sig_emp"] for c in r0["combined"]])
    ok = abs(best - 150) / 150 < 0.08 and s1.min() < -5 and abs(s0).max() < 4.5
    print(f"\nrecovered nu0 = {best:.0f} MHz at {s1.min():+.1f} sigma; null max |sigma| {abs(s0).max():.1f}")
    print("SWEEP SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["download", "analyse", "scan", "sweep", "selftest", "selftest-sweep"])
    p.add_argument("--curved", action="store_true", help="include curvature in the reference fit")
    p.add_argument("--source", choices=["auto", "heasarc"], default="auto",
                   help="download route; 'heasarc' skips all CDS services")
    a = p.parse_args()
    cfg = Config(curved=a.curved)
    if a.cmd in ("analyse", "scan", "sweep") and not (OUT / "redshifts.npz").exists():
        sys.exit("No downloaded data in out/; run 'download' first and check it finished.")
    if a.cmd == "download":
        download(cfg, a.source)
    elif a.cmd == "analyse":
        analyse(cfg)
    elif a.cmd == "scan":
        scan(cfg)
    elif a.cmd == "sweep":
        sweep(cfg)
    elif a.cmd == "selftest-sweep":
        sys.exit(0 if selftest_sweep() else 1)
    else:
        sys.exit(0 if selftest() else 1)


if __name__ == "__main__":
    main()
