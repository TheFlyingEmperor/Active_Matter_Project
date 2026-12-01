# 2D front stability check

I used Claude Code to help me modify the existing PDE simulations from 1D polar (enforcing radial symmetry) to 2D cartesian (allowing asymmetric growth). Long story short, I tried a few different points in parameter space and didn't see any asymmetry, so for now I think it's fine to continue assuming radial symmetry. Claude generated the following report/summary along with the plots:

**Question:** the PDE runs assume radial symmetry. Is the
infection front sideways-unstable once that assumption is lifted?

**Answer, for the points tested: no.** The fronts stay circular for 3 days in
both the pulled-front model (v1) and the pushed-front model (v5). Small
perturbations do not grow.

## Models and parameter points

Equations are copied from Rico's scripts into [`models.py`](models.py):

| Model | Source | Infection term | Front type |
|---|---|---|---|
| v1 | `basic_sims/model_v1.py` | k·V·ρ_h (linear in V) | pulled |
| v5 | `paramsweep_sim/param_sweep_v5.py` | k·V/(V+V_bind)·V/(V_inf+V)·ρ_h (∝ V² at small V) | pushed / bistable |

We varied only `k_release`; every other parameter is at its default in the
scripts above.

### Step 1: radially symmetric scan to choose points ([`radial_scan.py`](radial_scan.py))

Front speed, measured where ρ_i > 10⁻³, between 48 and 72 h:

| v1 k_release | 0 | 0.1 | 1 | 10 |
|---|---|---|---|---|
| speed (µm/h) | 112 | 111 | 110 | 110 |
| max ρ_i | 0.88 | 0.37 | 0.09 | 0.04 |

| v5 k_release | 0 | 0.01 | 0.03 | 0.06 | 0.12 |
|---|---|---|---|---|---|
| speed (µm/h) | ≥23* | 12 | 3 | 1 | 0.2 |
| max ρ_i | 0.86 | 0.42 | 0.26 | 0.20 | 0.17 |

\*reaches the domain edge.

- **v1:** the speed does not depend on interferon, as expected for a pulled
  front. Interferon only lowers the amount of infection.
- **v5:** the front slows and stalls as `k_release` increases.
- **Note:** at v5's default `k_uptake = 2`, the virus is contained for every
  `k_release` in the sweep's range (2–100).

**Points chosen for 2D:**
- v1: `k_release` = 0.1 and 10. Same speed, 10× different amplitude.
- v5: `k_release` = 0.01 (moving) and 0.03 (nearly stalled).

Figures: `figures/kymographs_v1.png`, `figures/kymographs_v5.png`,
`figures/front_radius.png`.

### Step 2: 2D runs ([`run_2d.py`](run_2d.py), [`analyze_2d.py`](analyze_2d.py))

**Domain.** Cartesian grid covering one quadrant, with no-flux walls. The walls
act as mirrors, so the run represents the full domain with mirror symmetry
about the x and y axes; only even angular modes cos(nθ) are present.
- v1: dx = 20 µm, L = 8.5 mm
- v5: dx = 10 µm, L = 1–1.5 mm

These resolve the virus decay lengths √(D_v/k_enter): about 90 µm for v1 and
about 20 µm for v5.

**Initial condition.** A smooth Gaussian virus patch at the origin (peak 3,
σ = 40 µm for v1, 20 µm for v5), plus 2% white noise in the healthy-cell
density: ρ_h = 1 − 0.02·U[0,1] in each grid cell. Noise in ρ_h perturbs the
front throughout the run, not just at t = 0.

**Controls.** Each point also has an identical run without noise. Subtracting
the two front shapes, R_noise(θ) − R_control(θ), removes grid artifacts and
leaves only the response to the noise.

**Resolution check.** v5 at `k_release` = 0.03 was rerun at dx = 5 µm.

## Results

| Point | ⟨R⟩ at 72 h, 2D (1D) | Noise-driven deformation: 24 → 48 → 72 h | cos 4θ grid artifact at 72 h |
|---|---|---|---|
| v1, k_release = 0.1 | 7870 µm (7712) | 0.4 → 0.5 → 0.5 µm | 8 µm |
| v1, k_release = 10 | 6993 µm (6922) | 2.3 → 2.3 → 2.6 µm | 8 µm |
| v5, k_release = 0.01 | 972 µm (932) | 0.2 → 0.2 → 0.2 µm | 0.2 µm |
| v5, k_release = 0.03 | 372 µm (338) | 0.1 → 0.15 → 0.17 µm | 0.3 µm |

The deformation is the standard deviation over angle of R_noise − R_control.

- **No growth.** The noise-driven deformation levels off within about 10–20 h
  and then stays flat. The angular spectra
  (`figures/2d_mode_spectra.png`) stay flat and noisy, with no mode developing
  a peak.
- **What this rules out:** growth rates above about 0.01 h⁻¹, for modes up to
  n = 60. That is wavelengths down to about 100 µm for v5 and about 800 µm for
  v1. Anything slower would not matter within a 3-day window.
- **2D matches 1D.** The 2D fronts run 40–160 µm ahead of the 1D fronts, a
  nearly constant lead caused by the wider initial seed. The speeds agree.
- **Grid artifacts are negligible:** under 0.1% of the radius.
- **Resolution check:** at dx = 5 µm the v5 front is at 372 µm at 72 h, the
  same as at dx = 10 µm.

Figures: `figures/2d_final_snapshots.png`, `figures/2d_front_timeseries.png`,
`figures/2d_mode_spectra.png`.

## Caveats and open questions

- **Not ruled out elsewhere.** Only four points were tested, with all other
  parameters at defaults. A sideways instability could still exist elsewhere
  in parameter space. The most likely place is v5 even closer to stalling
  (`k_release` between about 0.03 and 0.06), or at the sweep's
  higher-`k_uptake` values.
- **Odd modes are excluded** by the mirror walls.
- **Weak v1 fronts are hard to track.** For v1 at `k_release` = 10, ρ_i is
  barely above the detection level of 10⁻³. That causes the jump in its front
  position around 20 h; it comes from the measurement, not the dynamics.
- **Possible follow-up:** a linear stability analysis of a flat front, giving
  the growth rate as a function of sideways wavenumber. It would settle the
  question for every parameter set, but it needs a traveling-wave base state,
  which v5 does not have near stalling.

## Reproducing

Use the `active-matter` conda env, which has py-pde. Run from this folder:

```bash
python radial_scan.py   # ~1.5 min on 12 cores
python run_2d.py        # ~13 min on 12 cores (9 runs in parallel)
python analyze_2d.py
```

Raw output (`figures/*.npz`, about 470 MB) is gitignored and regenerated by the
scripts.
