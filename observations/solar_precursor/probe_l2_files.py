#!/usr/bin/env python3
"""Second probe: open the original Wind/WAVES RAD1/RAD2 L2 daily CDF files
(the HAPI view may hide per-sample timing) and report what each contains.

Looks for: per-sample time stamps for the s, sp, z channels; a mode flag
(SWEEP vs LIST, SUM vs SEP); spin-phase or sun-pulse fields; and the actual
sampling interval at a single frequency.

Needs internet and:  pip install cdflib
Usage:  python probe_l2_files.py [YYYY-MM-DD]     (default 2012-03-07)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import requests

BASE = "https://spdf.gsfc.nasa.gov/pub/data/wind/waves"
OUT = Path(__file__).resolve().parent / "out"
TIMEOUT = (15, 300)


def find_file(band, day):
    y = day[:4]
    url = f"{BASE}/{band}_l2/{y}/"
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    names = sorted(set(re.findall(r'href="([^"]+\.cdf)"', r.text)))
    tag = day.replace("-", "")
    hits = [n for n in names if tag in n]
    if not hits:
        print(f"  no file for {day} in {url}; first entries: {names[:5]}")
        return None
    return url + hits[-1]


def download(url):
    OUT.mkdir(exist_ok=True)
    dest = OUT / url.rsplit("/", 1)[-1]
    if not dest.exists():
        with requests.get(url, stream=True, timeout=TIMEOUT) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    return dest


def report(path):
    import cdflib
    c = cdflib.CDF(str(path))
    info = c.cdf_info()
    def field(obj, name, default=None):
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)
    zvars = list(field(info, "zVariables", []) or [])
    rvars = list(field(info, "rVariables", []) or [])
    print(f"  file {path.name}: {len(zvars)} zVariables, {len(rvars)} rVariables")
    for v in zvars + rvars:
        try:
            vi = c.varinq(v)
            shape = field(vi, "Dim_Sizes")
            nrec = field(vi, "Last_Rec")
            att = c.varattsget(v) or {}
            desc = str(att.get("CATDESC", att.get("FIELDNAM", "")))[:70]
            units = att.get("UNITS", "")
            print(f"    {v:<26s} dims={str(shape):<10s} recs={str(nrec):<8s} units={str(units):<10s} {desc}")
        except Exception as e:
            print(f"    {v}: {e}")
    # Try to measure sampling: any variable whose name suggests time.
    for v in zvars + rvars:
        if re.search(r"time|epoch|sec", v, re.I):
            try:
                t = np.asarray(c.varget(v)).astype(float).ravel()
                t = t[np.isfinite(t)]
                if t.size > 3:
                    d = np.diff(np.sort(t))
                    d = d[d > 0]
                    scale = 1e-9 if t.max() > 1e15 else (1e-3 if t.max() > 1e10 else 1.0)
                    print(f"    spacing of {v}: median {np.median(d)*scale:.4g} s, "
                          f"min {d.min()*scale:.4g} s, n={t.size}")
            except Exception as e:
                print(f"    {v} spacing: {e}")
    g = c.globalattsget() or {}
    for k in ("Data_type", "Descriptor", "TEXT", "Logical_source_description"):
        if k in g:
            print(f"    global {k}: {str(g[k])[:300]}")


def main():
    day = sys.argv[1] if len(sys.argv) > 1 else "2012-03-07"
    for band in ("rad1", "rad2"):
        print(f"\n=== {band.upper()} L2, {day} ===")
        try:
            url = find_file(band, day)
            if url:
                print(f"  {url}")
                report(download(url))
        except Exception as e:
            print(f"  failed: {e}")
    print("\nNeed: per-sample times for s/sp/z (sub-second spacing at one frequency), "
          "a mode flag, or spin-phase / sun-pulse fields.")


if __name__ == "__main__":
    main()
