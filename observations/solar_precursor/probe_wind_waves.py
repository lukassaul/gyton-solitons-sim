#!/usr/bin/env python3
"""Probe the Wind/WAVES archive at CDAWeb before building the precursor search.

Question to settle: do the public datasets keep enough time / spin-phase
resolution to separate a field along the Sun line from one across it?
Wind spins once every ~3 s, so averages over 17 s or 1 min are not enough
unless the files carry per-antenna, spin-resolved samples or direction-
finding (goniopolarimetric) products.

What it does (needs internet; only the 'requests' and 'numpy' packages):
  1. Lists every Wind WAVES dataset in the CDAWeb HAPI catalog.
  2. For each, prints its parameters (name, units, size, description) and
     flags anything that looks spin-, antenna- or direction-related.
  3. Downloads a short window around a strong type III burst and reports
     the actual spacing between samples, per dataset.

Usage:
    python probe_wind_waves.py                       # default event 2012-03-07 00:00-01:00 UTC
    python probe_wind_waves.py 2017-09-10T15:30Z 2017-09-10T16:30Z

Output: printed report, plus out/probe_report.json. Paste the report back.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests

HAPI = "https://cdaweb.gsfc.nasa.gov/hapi"
OUT = Path(__file__).resolve().parent / "out"
KEYWORDS = re.compile(r"spin|antenna|ant|phase|angle|azimuth|elev|direction|stokes|"
                      r"polari|\bS\b|\bQ\b|\bU\b|\bV\b|gonio|ex|ey|ez|sum|sep|z_?ant", re.I)
TIMEOUT = (15, 120)


def get_json(path, **params):
    r = requests.get(f"{HAPI}/{path}", params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def list_datasets():
    cat = get_json("catalog")
    ids = [d["id"] for d in cat.get("catalog", [])]
    return sorted(i for i in ids if i.upper().startswith("WI_") and "WAV" in i.upper())


def describe(ds):
    info = get_json("info", id=ds)
    params = info.get("parameters", [])
    rows = []
    for p in params:
        desc = " ".join(str(p.get(k, "")) for k in ("description", "label")).strip()
        rows.append(dict(name=p.get("name"), units=p.get("units"), size=p.get("size"),
                         type=p.get("type"), description=desc[:120],
                         flag=bool(KEYWORDS.search(f"{p.get('name')} {desc}"))))
    return dict(id=ds, cadence=info.get("cadence"), start=info.get("startDate"),
                stop=info.get("stopDate"), parameters=rows)


def sample_spacing(ds, start, stop):
    """Download the time column (and first data parameter) and measure the
    actual spacing between records."""
    info = get_json("info", id=ds)
    names = [p["name"] for p in info.get("parameters", [])]
    time_name = names[0]
    want = ",".join(names[:2]) if len(names) > 1 else time_name
    text, why = None, "no response"
    for keys in (dict(dataset=ds, start=start, stop=stop),            # HAPI 3
                 {"id": ds, "time.min": start, "time.max": stop}):    # HAPI 2
        try:
            r = requests.get(f"{HAPI}/data", params=dict(keys, parameters=want, format="csv"),
                             timeout=TIMEOUT)
            if r.status_code == 200 and r.text.strip():
                text = r.text
                break
            why = f"HTTP {r.status_code}: {r.text[:120]!r}"
        except requests.RequestException as e:
            why = str(e)
    if text is None:
        return dict(error=f"no data returned ({why})")
    r_text = text
    times = []
    for line in io.StringIO(r_text):
        t = line.split(",", 1)[0].strip()
        if t and t[0].isdigit():
            times.append(np.datetime64(t.rstrip("Z")))
    if len(times) < 3:
        return dict(n=len(times), error="too few records in window")
    t = np.array(times, dtype="datetime64[ms]")
    dt = np.diff(t).astype(float) / 1000.0
    return dict(n=int(len(t)), first=str(t[0]), last=str(t[-1]),
                dt_median_s=float(np.median(dt)), dt_min_s=float(dt.min()),
                dt_max_s=float(dt.max()),
                dt_unique_s=sorted({round(x, 3) for x in dt})[:12])


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else "2012-03-07T00:00:00Z"
    stop = sys.argv[2] if len(sys.argv) > 2 else "2012-03-07T01:00:00Z"
    OUT.mkdir(exist_ok=True)
    print(f"CDAWeb HAPI: {HAPI}\nEvent window: {start} to {stop}\n")
    try:
        sets = list_datasets()
    except Exception as e:
        sys.exit(f"Could not read the HAPI catalog: {e}")
    print(f"Wind WAVES datasets found: {len(sets)}")
    for s in sets:
        print("  ", s)
    report = []
    for ds in sets:
        print(f"\n=== {ds} ===")
        try:
            d = describe(ds)
        except Exception as e:
            print(f"  info failed: {e}")
            continue
        print(f"  coverage {d['start']} .. {d['stop']}; declared cadence {d['cadence']}")
        for p in d["parameters"]:
            mark = "  <-- spin/antenna/direction?" if p["flag"] else ""
            print(f"  {p['name']:<28s} size={str(p['size']):<10s} units={str(p['units']):<12s} "
                  f"{p['description'][:60]}{mark}")
        try:
            sp = sample_spacing(ds, start, stop)
        except Exception as e:
            sp = dict(error=str(e))
        d["spacing"] = sp
        if "error" in sp:
            print(f"  sample spacing: {sp['error']}")
        else:
            print(f"  sample spacing in window: {sp['n']} records, median {sp['dt_median_s']:.2f} s "
                  f"(min {sp['dt_min_s']:.2f}, max {sp['dt_max_s']:.2f}); distinct {sp['dt_unique_s']}")
        report.append(d)
    with open(OUT / "probe_report.json", "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"\nWrote {OUT/'probe_report.json'}")
    print("Need: spacing well under the 3 s spin period, OR parameters that carry spin phase,\n"
          "per-antenna values, or direction-finding results (Stokes / azimuth / elevation).")


if __name__ == "__main__":
    main()
