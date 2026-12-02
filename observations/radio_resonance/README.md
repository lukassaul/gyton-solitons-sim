# Radio test for a vacuum resonance near 78 MHz

Kept here for safekeeping; this is observational analysis, not one of the simulation milestones.

**Hypothesis** (Project docs `claude/roll-transfer-suppression.md`, `claude/experiments-priority.md`): rolling gyrons give the vacuum a resonance at a fixed vacuum-frame frequency $\nu_0$, absorbing (or amplifying) waves there, with harmonics at $m\nu_0$. The EDGES sky-averaged trough (centre ~78.5 MHz, width ~20 MHz) is a candidate. Unlike 21-cm absorption, a vacuum resonance:

1. acts on compact sources, not only on the background;
2. deepens with path length;
3. may have harmonics (156 MHz for $m=2$).

**Test:** take GLEAM EGC sources with redshifts, fit each spectrum on reference bands ($\ge 99$ MHz, harmonic window excluded), and stack the fractional residuals in the 76 and 84 MHz bands by redshift. A resonance predicts a residual that falls with $z$. Calibration offsets are common to all sources, so they cancel in the slope.

## Run

Needs internet:

```
pip install numpy scipy matplotlib astropy astroquery
python gleam_resonance.py selftest     # synthetic injection/recovery, no network
python gleam_resonance.py download     # GLEAM EGC (VIII/100) + MILLIQUAS / 6dFGS redshifts via CDS XMatch
python gleam_resonance.py analyse      # fits, stacks, null tests -> out/summary.json, out/resonance_stack.png
python gleam_resonance.py analyse --curved
```

The self-test injects a 1% per unit $z$ dip into 60k synthetic sources with per-band calibration errors, and recovers it at about $20\sigma$. The null slope is consistent with zero. Statistical sensitivity is about $4\times10^{-4}$ per unit $z$ for 60k sources; real redshift matches will be fewer.

## Redshift-sweep test (`sweep`)

If redshift accrues along the path, a resonance at vacuum-frame $\nu_0$ absorbs light observed in band $\nu_b$ only at absorber distance $1+z_a=\nu_0/\nu_b$, so only sources *behind* $z_a$ are dimmed. For each trial $\nu_0$ (80–460 MHz) and each band below it, `sweep` fits per-source residuals as $a+bz+A\,H(z-z_a)$. The linear term absorbs the smooth redshift systematics; $A<0$ is the extra dimming behind $z_a$. Steps are combined over bands for each $\nu_0$, and a redshift-shuffled run calibrates the look-elsewhere effect.

- A uniform vacuum line shows as a negative stripe across all $z_a$ at one $\nu_0$ in `out/sweep_curved.png`.
- A resonance confined to a slab of distance (or to some regions) shows as a patch.
- `selftest-sweep` injects a 1% line at 150 MHz into synthetic data and recovers it at the right $\nu_0$.

```
python gleam_resonance.py selftest-sweep
python gleam_resonance.py sweep --curved
```

## Read before believing any result

- **Intrinsic spectral curvature that evolves with redshift is the main systematic.** At higher $z$ the observed band samples higher rest-frame frequencies, so ordinary curved spectra produce a $z$-dependent low-frequency residual without any new physics. Checks:
  - A resonance is a **notch**: 76/84 MHz low, with 92/99 MHz recovering. Curvature is a smooth roll-off. Compare the feature and edge rows.
  - Add a band below the feature (LoLSS 54 MHz, VLSSr 74 MHz) to see the notch close.
  - Repeat with `--curved` and with `fit_min_mhz` varied.
  - Split by source class (quasars vs galaxies) and by spectral index.
- Peaked-spectrum sources are removed by robust clipping only. Excluding the Callingham et al. (2017) peaked-spectrum sample explicitly is better.
- Null rows (107/115, 189/197, 220/227 MHz) and the shuffled-redshift row must show no trend.
- Expected size: if the EDGES 0.5 K is absorption of the full extragalactic background, the dip is roughly 0.1–0.5% integrated over the source distribution. Whether that is detectable depends on the systematics above, not on counts.
- Catalogue column names are detected automatically (`Fint076` / `e_Fint076` in VizieR, `int_flux_076` in the original). If download fails, check the VizieR table names in `REDSHIFT_CATALOGS`.

## If the download fails

The script tries the CDS archive (two hostnames), then TAP services (VizieR, HEASARC), then VizieR mirrors, and prints why each one failed. To check the network directly:

```
getent hosts cdsarc.cds.unistra.fr vizier.cds.unistra.fr tapvizier.cds.unistra.fr cdsxmatch.u-strasbg.fr
curl -sI https://cdsarc.cds.unistra.fr/ftp/cats/VIII/100/ReadMe | head -1
curl -sI https://heasarc.gsfc.nasa.gov/xamin/vo/tap/capabilities | head -1
```

The redshift cross-match uses the CDS XMatch service (`cdsxmatch.u-strasbg.fr`), so that host must resolve too.
