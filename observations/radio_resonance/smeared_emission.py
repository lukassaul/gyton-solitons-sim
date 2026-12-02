#!/usr/bin/env python3
"""Forward model: diffuse background from redshift-smeared vacuum line emission.

A resonance at vacuum-frame frequency nu0 emitting everywhere along the path
produces, after redshifting, a diffuse isotropic background below nu0 with a
sharp edge at nu0. For a narrow line with comoving line emissivity
L(z) = L0 (1+z)^beta,

    I_nu(nu) = c L(z*) / (4 pi nu (1+z*) H(z*)),   1 + z* = nu0 / nu,

valid for nu0/(1+z_max) <= nu <= nu0, so the brightness temperature is

    T(nu) = c^2 I_nu / (2 k nu^2)  ∝  nu^-3 (1+z*)^(beta-1) / E(z*).

beta = 3 is constant emissivity per proper volume (a uniform vacuum property);
beta = 0 is constant per comoving volume. H(z) = H0 E(z) with E from LCDM or
a phenomenological E = (1+z)^p (the redshift-distance relation is not fixed
in the island picture).

Data: the extragalactic radio excess T = 24.1 K (nu/310 MHz)^-2.599 over
22 MHz-10 GHz (Fixsen et al. 2011, ApJ 734, 5), used as pseudo-points with
10% errors, plus an upper limit on any excess in the FIRAS band
(60-600 GHz) of dT/T_CMB < 1e-4.

Run: python smeared_emission.py   (no network; writes out/smeared_*.png/json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

OUT = Path(__file__).resolve().parent / "out"
T_CMB = 2.725

NU_DATA = np.geomspace(22e6, 10e9, 14)                    # Hz
T_DATA = 24.1 * (NU_DATA / 310e6) ** -2.599               # K
E_DATA = 0.10 * T_DATA
NU_FIRAS = np.geomspace(60e9, 600e9, 12)
FIRAS_LIMIT = 1e-4 * T_CMB                                # K, conservative


def E_of_z(z, cosmo):
    if cosmo == "lcdm":
        return np.sqrt(0.3 * (1 + z) ** 3 + 0.7)
    p = float(cosmo.split("=")[1])                        # "power=p"
    return (1 + z) ** p


def T_model(nu, logA, beta, nu0, cosmo, zmax=1e4):
    """Brightness temperature (K) of the smeared line; zero above nu0 and
    below nu0/(1+zmax). Normalized so T(310 MHz) = 10**logA when in range."""
    nu = np.atleast_1d(nu).astype(float)
    opz = nu0 / nu
    out = np.zeros_like(nu)
    ok = (opz >= 1) & (opz <= 1 + zmax)
    shape = lambda n, o: n ** -3 * o ** (beta - 1) / E_of_z(o - 1, cosmo)
    ref_opz = nu0 / 310e6
    norm = 10 ** logA / shape(310e6, ref_opz)
    out[ok] = norm * shape(nu[ok], opz[ok])
    return out


def fit(nu0, cosmo, beta_fixed=None):
    def resid(p):
        logA, beta = (p[0], p[1]) if beta_fixed is None else (p[0], beta_fixed)
        r = (T_model(NU_DATA, logA, beta, nu0, cosmo) - T_DATA) / E_DATA
        f = T_model(NU_FIRAS, logA, beta, nu0, cosmo)
        rf = np.clip(f / FIRAS_LIMIT - 1, 0, None) * 10      # penalty only above the limit
        return np.concatenate([r, rf])
    p0 = [np.log10(24.1), 2.0] if beta_fixed is None else [np.log10(24.1)]
    sol = least_squares(resid, p0)
    chi2 = float(np.sum(sol.fun ** 2))
    logA = sol.x[0]
    beta = sol.x[1] if beta_fixed is None else beta_fixed
    firas_max = float(T_model(NU_FIRAS, logA, beta, nu0, cosmo).max())
    return dict(nu0=nu0, cosmo=cosmo, logA=float(logA), beta=float(beta),
                chi2=chi2, dof=len(NU_DATA) - (2 if beta_fixed is None else 1),
                firas_max_K=firas_max, zmax_needed=float(nu0 / NU_DATA.min() - 1))


def main():
    OUT.mkdir(exist_ok=True)
    cosmos = ["lcdm", "power=0", "power=1", "power=1.5"]
    nu0s = np.geomspace(10e9, 1000e9, 9)
    results = []
    print(f"{'cosmology':>10s} {'nu0 (GHz)':>9s} {'beta':>6s} {'chi2/dof':>9s}  "
          f"{'FIRAS excess / limit':>20s}  z_max needed   | beta=3 (uniform vacuum) chi2/dof")
    for cosmo in cosmos:
        for nu0 in nu0s:
            r = fit(nu0, cosmo)
            r3 = fit(nu0, cosmo, beta_fixed=3.0)
            r["chi2_beta3"], r["dof_beta3"] = r3["chi2"], r3["dof"]
            results.append(r)
            print(f"{cosmo:>10s} {nu0/1e9:9.0f} {r['beta']:6.2f} {r['chi2']/r['dof']:9.2f}  "
                  f"{r['firas_max_K']/FIRAS_LIMIT:20.2e}  {r['zmax_needed']:11.0f}   "
                  f"| {r3['chi2']/r3['dof']:8.1f}")
    with open(OUT / "smeared_emission.json", "w") as f:
        json.dump(results, f, indent=1)
    _plot(results)
    print(f"\nWrote {OUT/'smeared_emission.json'} and {OUT/'smeared_emission.png'}")


def _plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nu = np.geomspace(10e6, 1e12, 600)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(NU_DATA / 1e9, T_DATA, E_DATA, fmt="o", ms=3, color="k",
                label="radio excess (Fixsen+2011 fit, 10%)")
    ax.plot(NU_FIRAS / 1e9, np.full_like(NU_FIRAS, FIRAS_LIMIT), "v", color="gray",
            label="FIRAS-band limit (1e-4 T_CMB)")
    for r in results:
        if r["cosmo"] == "lcdm" and r["nu0"] in (10e9, results[4]["nu0"], 1000e9):
            ax.plot(nu / 1e9, T_model(nu, r["logA"], r["beta"], r["nu0"], "lcdm"),
                    label=f"LCDM, nu0={r['nu0']/1e9:.0f} GHz, beta={r['beta']:.2f}")
    r3 = fit(100e9, "lcdm", beta_fixed=3.0)
    ax.plot(nu / 1e9, T_model(nu, r3["logA"], 3.0, 100e9, "lcdm"), "--",
            label="LCDM, uniform vacuum (beta=3), nu0=100 GHz")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-6, 1e4)
    ax.set_xlabel("frequency (GHz)"); ax.set_ylabel("excess brightness temperature (K)")
    ax.set_title("Redshift-smeared vacuum line emission vs the radio excess")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "smeared_emission.png", dpi=150)


if __name__ == "__main__":
    main()
