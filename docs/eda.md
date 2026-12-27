# Exploratory data analysis

The analysis suite run on the eight readable datasets, and what it found
about the flow.

## The datasets in full (`check_split.py`)

Every `scripts/analysis/*.py` script below reads `configs/analysis/split.yaml`
directly and analyzes each configured dataset's *entire* recorded length --
there's no more per-dataset region to precompute or bound reads by, since
only whole-dataset exclusion matters now.

```bash
uv run scripts/analysis/check_split.py  # describes each configured dataset in full
```

`check_split.py` computes, per time step, the spatial mean/std/min/max of
each channel plus (when there are 2 channels, i.e. velocity components) a
kinetic energy proxy per direction (`0.5*u_x^2`, `0.5*u_y^2`) and in total,
and the spatial `u_x`-`u_y` correlation. It produces two plots per dataset:
every series over time (`<name>_split_check.png`) and a value histogram per
channel (`<name>_split_hist.png`) — so a drift or trend would be visible
rather than hidden inside a single aggregate number.

For `re16k_t400_0`: `u_x` mean 1.0, std 0.822, range [-3.23, 4.87]; `u_y`
mean ~0 (-0.0002), std 0.424, range [-2.97, 2.63] -- `u_x` (streamwise)
carries most of the flow's energy and variance, as expected. Kinetic energy
is 0.838 (`u_x`) + 0.090 (`u_y`) = 0.928 total, with small std relative to
the mean (~2%) -- consistent with the "slow energy variation" found in the
autocorrelation section being a real but modest-amplitude effect. `u_x`-`u_y`
correlation is essentially zero (0.006 +- 0.039), i.e. the two velocity
components are spatially uncorrelated on average, as expected for a
shear-dominated channel flow. (These specific numbers predate the switch to
full-length reads and haven't been re-run against the extra ~34-46% of each
dataset now in scope; given the stationarity check below already found no
meaningful shift between a dataset's first and second half, they're not
expected to move much -- worth a refresh before relying on exact values,
not worth blocking on.)

## Earlier: a per-dataset time split (retired)

Before the dataset-level split ([Train / val / test
split](evaluation.md#train--val--test-split)), `configs/analysis/split.yaml`
also configured a *within*-dataset trailing split --
`val_steps`/`test_steps`/`buffer_steps`, a generated `split_manifest.json`,
and every `scripts/analysis/*.py` script bounding its reads to a `[0,
trainval_end)` region -- so that developing the analysis suite couldn't see
data that would later be held out for evaluating a model trained
per-dataset. That plan (train/evaluate one dataset at a time) is superseded
now that all 9 datasets are confirmed to be one regime rather than different
ones: training pools multiple datasets,
held out *whole*, so a within-dataset time split no longer serves the
purpose it was built for. `trailing_split`, `scripts/data/split_data.py`,
and the generated manifest are gone; `src/mhd_surrogate/data/dataset.py`'s
`load_full_dataset` (whole-dataset windowed sampling) replaced the
manifest-based loader.

That earlier design is kept here as history, not deleted outright, because
the numbers it produced are still referenced elsewhere in this document
(the autocorrelation section's `buffer_steps` discussion, and the ~24-40
step reference period T=40 that motivated `val_steps`/`test_steps`'s
sizing): `val_steps` (160) and `test_steps` (400) were fixed absolute step
counts (`4T`/`10T`), not fractions of a dataset's length, since seven
independent analyses below all converged on that ~24-40 step dominant
oscillation as this flow's best-characterized timescale; `buffer_steps`
(20 = `T/2`) dropped that many snapshots at each internal boundary, derived
from the autocorrelation check's finding that direct field decorrelation
crosses zero within 6-11 steps across all 9 datasets. See "Where this
leaves the split-sizing question" below for the full original reasoning.

**A note on everything below:** most of the findings in the rest of this
document -- "across all 9 datasets", specific numbers for `re16k_t400_0`,
etc. -- were produced while all 9 datasets were still in scope for the
analysis suite and each script read a fixed-size `train+val` region rather
than a dataset's full length. Re-running any script now touches only the 8
configured datasets (never `re16k_t400_5`) and reads each one in full. The
qualitative conclusions aren't expected to change -- the stationarity
check below already found no meaningful shift between a dataset's first
and second half, which is direct evidence the extra data wouldn't shift
things much -- but the exact numbers throughout predate this change and
haven't all been individually re-verified against it. What that analysis
saw of the test dataset, and what rests on it, is in [What the EDA saw of
the test dataset](evaluation.md#what-the-eda-saw-of-the-test-dataset).

## Incompressibility check

```bash
uv run scripts/analysis/check_divergence.py [--dx DX --dy DY]
```

Computes `div(u) = du_x/dx + du_y/dy` per time step (second-order central
differences, layout assumed `(T, 2, Nx, Ny)` with `x` = axis 2) over the
train+val region, and plots the RMS divergence, the RMS normalized by the
RMS of the two derivative terms, and divergence maps at the first/middle/last
step of that region. The long axis (axis 2) is the streamwise x direction.
Grid spacing is derived from the domain lengths in `configs/analysis/grid.yaml`
(see the Grid section): `dx = 25/1150`, `dy = 2/126`. `--dx/--dy` override
the config (e.g. `--dx 1 --dy 1` for grid units).

For `re16k_t400_0`'s train+val region, the normalized divergence is ~0.42
(RMS divergence ~1.05, essentially unchanged from the pre-overhaul ~0.41,
as expected since divergence was already stationary in time). In grid units
(`dx = dy = 1`) it was ~0.53, and swapping the two axes was much worse
(~0.93 in grid units), confirming `x` = axis 2 (measured against the
previous split; not re-verified, but this is a static geometric check
unaffected by the split boundary). The divergence maps show large-scale
structure tied to the flow features rather than grid-scale noise.

The divergence is only mildly sensitive to the exact `dx/dy` ratio: a
least-squares fit on 13 snapshots (best-fit ratio ~1.66) gives ~0.37, close
to but not equal to the ~0.41 from the confirmed ratio (~1.37, i.e.
`dx/dy = (25/1150)/(2/126)`). So that fit was never a reliable way to infer
the grid spacing from the data alone -- it was a rough cross-check, not a
source of truth, and the domain length has since been supplied directly
(and corrected once already; see the Origin section).

So the 2D field is not exactly incompressible, which is expected: the
quasi-2D hypothesis is only approximate, so `du_z/dz` in the slice does not
vanish, and this residual (~41% of the derivative magnitude) is a rough
measure of how far the slice is from ideal 2D. Whether it is "good enough"
is a modeling judgement. The linear interpolation in y (piecewise-constant
`du_y/dy`, smoothed wall layers) and the DNS's own discretization would also
contribute and cannot be separated from `du_z/dz` here. Since the flow varies
little along z away from the Hartmann layers (see the Origin section), a
large `du_z/dz` alone would be somewhat surprising, so the interpolation and
discretization may account for more of this residual than first assumed; this
was not tested.

## Vorticity and enstrophy

```bash
uv run scripts/analysis/check_vorticity.py [--dx DX --dy DY]
```

Computes the out-of-plane vorticity `w = du_y/dx - du_x/dy` (same central
differences, layout and `configs/analysis/grid.yaml` spacing as the
divergence check) and the enstrophy proxy `0.5*w^2` (spatial mean per time
step, matching the `0.5*u^2` energy convention), over the train+val region.
Only the z-component exists in a 2D slice, so this is a 2D enstrophy, not
the full 3D one. It prints mean/std for the mean vorticity and the
enstrophy, plots both over time, and maps the vorticity at the
first/middle/last step of that region.

Vorticity scales with 1/length and enstrophy with 1/length^2, so the absolute
values below depend on the domain lengths in `configs/analysis/grid.yaml`. The
`du_x/dy` term inherits the y-interpolation caveat (see the Grid section):
the thin wall layers, which dominate the vorticity extremes, are the part of
the field most affected by the linear interpolation onto the uniform y grid.

For `re16k_t400_0`'s train+val region, the maps show shear layers and jets
near the inlet (x < ~150), large coherent vortices of roughly channel-width
size downstream, and thin high-vorticity layers along both y walls, which
dominate the extremes. Mean enstrophy is ~27.7 (essentially unchanged from
the pre-overhaul ~27.5), with slow variations over time; the spatially
averaged vorticity is a regular oscillation (period ~25-30 steps, amplitude
~0.03; see the autocorrelation section) with a small mean (~0.012), tiny
compared with the local vorticity magnitude of order 10-20.

## Spatial power spectrum

```bash
uv run scripts/analysis/check_spectrum.py [--dx DX --dy DY]
```

Computes 1D power spectra E(k) of `u_x` and `u_y` along x (axis 2) and along
y (axis 3), each averaged over the other spatial axis and over time, over the
train+val region. The domain is not periodic (inlet, walls in y), so each
line has its mean removed and a Hann window applied before the FFT. Spectra
are one-sided and normalized so that E(k) integrated over the angular
wavenumber equals the window-weighted variance; this was verified on
synthetic sine waves (integral 0.500 for a unit-amplitude sine, peak at the
expected wavenumber). Output: a log-log plot (`<name>_spectrum.png`) and a
summary of the peak and total variance per direction and channel.

Wavenumbers use the domain lengths in `configs/analysis/grid.yaml` (`k = 2*pi /
wavelength` in physical units; see the Grid section). Because the flow is not
homogeneous in x (the inlet region differs from the developed region), the x
spectrum averages over a non-stationary signal. In y the data was linearly
interpolated from a non-uniform DNS grid, which acts as a smoothing filter
and gives a piecewise-linear profile, so the high-k part of the y spectrum
cannot be attributed purely to the flow.

For `re16k_t400_0`'s train+val region (re-measured after the retired
split's overhaul above;
peak location and shape are essentially unchanged from the pre-overhaul
numbers, as expected since the spectrum is dominated by spatial structure
rather than the exact time range averaged over):

- **x direction:** the spectrum peaks at k ~ 2.0 (wavelength ~3.1, about 1.6
  channel widths for `ly=2`), on the scale of the large coherent vortices seen
  in the vorticity maps (a rough visual match, not measured). Above the peak
  it decays as a power law with slope ~ -2.9 to -3.0 over k ~ 10-90 for `u_x`
  (log-log fit; ~-2.9 for `u_y` over the same range, noisier at k ~ 3-10:
  -2.6 to -3.1). It flattens at the highest wavenumbers (the axis ends at
  k ~ 144); the cause was not investigated (grid-scale content, leakage from
  the wall layers, numerical noise, or aliasing from the factor-2 x
  subsampling if no filter was applied are all possible).
- **y direction:** no interior peak; the spectrum decreases monotonically
  from the lowest resolved wavenumber (dominated by the cross-stream
  profile and wall layers), with slope ~ -3.6 for `u_x` and ~ -3.2 for `u_y`
  over k ~ 10-60, flattening above k ~ 130. `u_x` has roughly 10x the power
  of `u_y` at low k, closing to a factor of a few at high k (read from the
  plot). Given the interpolation, these y slopes and the high-k flattening
  are probably not clean flow properties.
- The slope of ~ -3 in x (-2.9 measured) is the classic 2D enstrophy-cascade
  value, but it is also what smooth fields dominated by isolated vortices
  and shear layers give, and the 1D spectra of a bounded, inhomogeneous
  domain are not a clean test, so this is consistent with rather than
  evidence for such a cascade.

The train-vs-test spectral comparison this section used to report is gone:
it directly compared test-region power against train, which is exactly the
kind of held-out-set snooping the dataset-level split removes.

## Temporal autocorrelation

```bash
uv run scripts/analysis/check_autocorrelation.py [--max-lag N]
```

Two analyses, both over the train+val region only, with lags in snapshot
steps (the physical time between snapshots is not stored in the data, so no
physical time scales here):

1. **Field autocorrelation:** the pointwise fluctuation `u' = u - <u>_t`
   (about the train+val time-mean field) correlated with itself at lag `tau`,
   pooled over all grid points via an FFT along time, per channel.
2. **Scalar autocorrelation** over the whole train+val series: spatial means
   of `u_x` and `u_y` and the per-direction kinetic energy, with the
   approximate `+-1.96/sqrt(N)` white-noise band.

The estimators were validated on synthetic AR(1) data (measured
autocorrelation matches `phi^lag` to within ~0.005 at every lag, and is
insensitive to a mean offset and scale). The reported lags, integral time
`tau_int` and `N_eff = N/(2*tau_int)` are rough: `tau_int` is truncated at
the first zero crossing, which ignores the negative lobe and the recurring
oscillations described below, and the tail of the estimate is noisy.

For `re16k_t400_0`'s train+val region (729 steps):

- **Fast decorrelation, then oscillation.** The field autocorrelation
  (`u_x`: rho(1) = 0.898, `u_y`: 0.824) falls below 1/e after 6 and 5 steps
  respectively and crosses zero after 9 and 7 steps, with a negative lobe
  (down to ~-0.4 near lag ~14). It then keeps oscillating with a period of
  ~30 steps (peaks near lags 32, 62, 88, 116, 146, still ~0.3 at lag ~146),
  so the flow contains a persistent quasi-periodic component.
- **Slow energy variation.** The kinetic energy per direction has much
  longer memory than the field autocorrelation (`tau_int` 30.9 steps for
  `u_x`, 16.7 for `u_y`), with `N_eff` over train+val of only ~12 (`u_x`)
  and ~22 (`u_y`) — even the sized-up val/test windows below hold just a
  handful of effectively independent samples of this slow variation. This
  estimate is itself sensitive to how much of the series is available (an
  earlier, longer pre-overhaul window found a noticeably different tail),
  since the tail of the FFT-based estimate is noisy for a diagnostic this
  slowly varying relative to the window; treat it as rough and expect it to
  keep moving as the analysis window changes.
- **Implication for the split, checked across all 9 datasets:** snapshots
  are highly correlated at short lags, so a random split would leak
  information, as assumed. The direct (monotone) correlation crosses zero
  within 6-11 steps and drops below 0.05 within 6-10 steps in every
  dataset/channel -- consistently tight, and this is the part a buffer
  actually removes. The recurring oscillatory correlation is a different
  matter: every dataset shows one (period ~24-40 steps, dataset-dependent),
  and its amplitude does *not* decay away -- it's still routinely 0.2-0.5 at
  lag ~150 in every dataset checked, sometimes higher for the scalar
  diagnostics. No buffer size within a practical fraction of the train+val
  region removes this component; it's a structural feature of the dynamics,
  not something a gap between regions fixes. Given that, `buffer_steps: 20`
  in `configs/analysis/split.yaml` clears the fast decorrelation with margin
  (roughly 2x the worst-case 11-step zero crossing) without pretending a
  larger buffer would meaningfully reduce the periodic component's
  contribution at the boundary -- that would cost train+val data for
  diminishing returns instead.

Only temporal autocorrelation is covered; spatial autocorrelation (integral
length scales) and the enstrophy autocorrelation are not.

## Stationarity check

```bash
uv run scripts/analysis/check_stationarity.py
uv run scripts/analysis/check_stationarity.py --dataset re16k_t400_0
```

Every method below (Welch spectra, DMD, POD, SPOD) implicitly assumes the
process is statistically stationary over the analysis window -- Welch
averages segments together, DMD fits one linear operator for the whole
window, SPOD averages cross-spectral density across segments -- but none of
them test that assumption directly. The DNS discards a 400-step warm-up
(spin-up) phase before the saved series begins (see [Origin: from the 3D DNS
to this dataset](data.md#origin-from-the-3d-dns-to-this-dataset)), so a
strong startup transient wasn't expected in what's recorded, but that's a
design choice made upstream of this project, not something verified against
the actual data here until now.

This is a lightweight, direct check: split train+val into two contiguous
halves and compare, per channel, the spatial mean/std, the kinetic energy
proxy, and the domain-mean series' own dominant period (a plain periodogram
per half -- each half is already short, and Welch would need to shrink
segments further to fit). A meaningful shift between halves would be direct
evidence of non-stationarity within the window.

Across all 9 datasets, the mean is flat: `u_x`'s half-to-half change is
under 0.3% everywhere, and `u_y`'s (reported as an absolute delta, not a
percentage, since its mean is ~0 by the channel's own symmetry -- a
relative change there is a near-zero-denominator artifact, not a
meaningful number) stays at the ~1e-4 level in both halves. `u_y`'s
dominant period -- the meaningful one to check, since `u_y` (unlike `u_x`)
has a sharp, isolated spectral peak to begin with -- stays firmly in the
already-established ~24-40 step range in both halves of every dataset,
several nearly unchanged (`re16k_t400_10`: 29.5 -> 29.5, `re16k_t400_9`:
34.6 -> 34.7): direct evidence the dominant oscillation itself is a stable,
recurring feature, not an artifact of analyzing the whole window at once.
(`u_x`'s own "dominant period" swings much more between halves, e.g.
51.8 -> 207.0 for `re16k_t400_0` -- expected, not new evidence of
non-stationarity, since `u_x`'s spectrum has no clean isolated peak to
begin with, a broad low bump as already found in the domain-mean spectrum
section below; a short periodogram on a peakless spectrum bounces around
regardless of stationarity.)

One honest secondary finding: `std`/energy shows a small, fairly consistent
*increase* from first to second half for `u_x` in 8 of 9 datasets
(+0.8% to +3.7%; `re16k_t400_9` is the one decrease, -2.2%), and a more
variable one for `u_y` (-3.3% to +21.4%, `re16k_t400_10` notably higher
than the rest). Small enough not to undermine the spectral/DMD/POD/SPOD
methods' stationarity assumption, but a real, small, mostly-consistent
drift in variance worth keeping in mind rather than treating the question
as fully closed.

## Frequency analysis

The autocorrelation check above found a persistent quasi-periodic
component but could only infer its period indirectly, from zero crossings.
The seven scripts below read it off directly, from several independent
angles -- four spectral (FFT-based), then three based on data-driven mode
decompositions (DMD, POD, SPOD) -- and are what train/val/test ended up
sized off of (see "Earlier: a per-dataset time split (retired)" above). They are
exploratory and, unlike the check scripts above, not wired into
`run_all_checks.py`. The shared FFT machinery (`power_spectrum`,
`welch_spectrum`, `dominant_periods`) lives in
`src/mhd_surrogate/analysis/spectral.py`, used by the first two scripts
below.

### Point spectrum

```bash
uv run scripts/analysis/check_point_spectrum.py
```

FFT of `u_x(t)` and `u_y(t)` at a few fixed grid points, over train+val.
Two estimators, plotted together: a plain periodogram, and Welch's method
(averaging the periodogram over overlapping segments). A single
periodogram bin is a high-variance estimate (effectively 2 degrees of
freedom) -- not strong evidence against being a random fluctuation on its
own -- so a peak that survives Welch's averaging is real, not an artifact
of that variance; this was checked directly against synthetic white noise
(the estimated variance at a bin drops roughly as expected from averaging
independent segments).

Default points: `core_mid`/`core_downstream` (mid-channel, two streamwise
stations) and `wall_bottom`/`wall_top` (near each wall, same downstream
station as `core_downstream`) -- all past the inlet's developing region. A
near-inlet point was tried and dropped: it showed a persistent negative
mean `u_x` (backflow) in every dataset, and watching the video confirms
that region is either backflow or laminar, neither useful here.

Across all 9 datasets, every point locks onto the *same* dominant period
per dataset (~24-40 steps, matching the autocorrelation check's range),
with a physically sensible pattern in how it shows up: at the walls it
dominates `u_x` (up to 43% of variance in one Welch peak), in the core it
dominates `u_y` (up to 51%) -- consistent with a no-slip wall suppressing
the wall-normal (`u_y`) component. Welch confirms, and often sharpens, the
periodogram's peak wherever it was already strong; where the periodogram
peak was weak, Welch correctly declines to confirm it rather than
manufacturing a spurious one.

### Spatially averaged spectrum

```bash
uv run scripts/analysis/check_spatial_mean_spectrum.py
```

Same periodogram + Welch analysis, applied to the domain-averaged series
instead of a single point: the spatial mean of `u_x`, `u_y`, and the
per-channel kinetic energy proxy `0.5*u^2` (matching `check_split.py`'s
per-timestep spatial means/energy).

`u_y` gives the cleanest signal in the whole suite: a single, sharp,
isolated peak at the same ~24-40 step period, with Welch power fractions
of 30-51% and essentially no competing peak, across all 9 datasets.
Averaging over the *whole* domain reinforcing rather than washing out the
signal confirms it is a coherent, domain-wide mode, not a localized
artifact. `u_x` shows no such peak -- a broad, low bump with periodogram
and Welch disagreeing on the exact period -- and the energy series show a
monotonically rising ("red") spectrum with no isolated peak at all, still
climbing at the longest period the window allows. `dominant_periods`'s
"top period" for a still-rising spectrum like that is an edge artifact
(the boundary bin trivially beats its only neighbor), not a real spectral
line -- documented directly in its docstring after this was caught by
looking at the plot, not the printed numbers. The corrected reading:
global kinetic energy has no resolvable characterizing period within a
single train+val window (~500-730 steps); its true slow timescale exceeds
what this much data can measure, consistent with (and more precise than)
the pre-overhaul note about a slow ~500-700 step oscillation.

### 2D wavenumber spectrum

```bash
uv run scripts/analysis/check_wavenumber_spectrum.py
```

The "Spatial power spectrum" section above computes two 1D spectra,
`E(kx)` and `E(ky)`, each averaged over the *other* spatial axis; it can't
say whether energy at a given `kx` and a given `ky` occur together in the
same structure. This keeps both wavenumbers: a full 2D FFT per snapshot,
averaged over time, over the train+val region.

Getting this right needed a real fix along the way. The first version
detrended each snapshot by its own scalar spatial mean, which leaves a
channel's (near time-invariant) mean *profile* shape -- e.g. `u_x`'s
cross-channel shear profile -- inside what gets called the "fluctuation".
Present in every snapshot, it dominated the time-averaged spectrum as a
broad blob centered at `kx=0`, drowning out the actual coherent structure.
Fixing it to subtract the true time-mean *field* (matching
`check_autocorrelation.py`'s `u' = u - <u>_t` convention) moved the peak
from `kx=0` to `kx~-2` -- verified numerically, not just by eye: the
reported peak is ~54x the power at the origin, not merely nominally
different.

Across all 9 datasets, `u_x` and `u_y` consistently agree on
`|kx| ~ 1.76-2.26` (wavelength ~2.78-3.57, matching the ~2.0/~3.1 found in
the 1D spectrum above), and `u_x` additionally shows `ky=3.12` (wavelength
~2.02, essentially the channel width `ly=2`) in every dataset, while
`u_y`'s peak sits at `ky=0`.

### Space-time (dispersion) spectrum

```bash
uv run scripts/analysis/check_spacetime_spectrum.py
```

The wavenumber and the period above were found independently -- they could
be two unrelated features of the flow that merely coexist. This computes
the joint spectrum `E(kx, ky, omega)`, a full 3D FFT over x, y *and* time
together, so a peak at their combination is direct evidence of one
coherent, moving structure (a traveling wave, with phase velocity
`omega/kx`), not a coincidence of two separate analyses.

Unlike every other script here, this can't process time in independent
chunks -- it's itself an FFT axis -- so it loads the whole train+val
region for one channel into memory at once (matching
`check_autocorrelation.py`'s `field_acf`). That peaks at ~6 GB and
~15-20s per dataset/channel, clearly heavier than the rest of the suite,
so it is deliberately not run in parallel across datasets the way
`run_all_checks.py` runs the other scripts.

Across all 9 datasets, `u_x` and `u_y` peak at the same period (matching
to one decimal in 8 of 9 datasets) and the same `|kx|` -- direct
confirmation these are one linked structure, not separate coincidences.
The dispersion plot shows something more nuanced than a single clean
traveling wave, though: a nearly *vertical* ridge -- `kx` staying close to
~1.8-2.3 across almost the entire `omega` range, rather than a diagonal
line through one frequency. The dominant spatial wavenumber (vortex size)
is present across a broad range of frequencies, with only a statistical
preference toward the ~24-40 step period, rather than a pure periodic
oscillator -- consistent with quasi-periodic vortex shedding, not a clean
single-tone wave. (A minor cross-check note: this script's single-bin peak
`kx` can differ slightly from the 2D script's `omega`-pooled peak `kx` for
the same dataset -- expected, since the ridge is not perfectly uniform
across `omega`, not a discrepancy between the two analyses.)

### Dynamic Mode Decomposition (DMD)

```bash
uv run scripts/analysis/check_dmd.py --dataset re16k_t400_0
uv run scripts/viz/make_dmd_video.py --dataset re16k_t400_0
```

The scripts above all assume energy sits on a fixed grid of FFT
frequencies. DMD instead fits the best linear dynamical system `A` (in a
least-squares sense, `x_{t+1} ~= A x_t`) directly to the snapshot sequence
and eigendecomposes it: each eigenvalue gives a mode's frequency *and*
growth/decay rate, at whatever frequency the data actually supports, not a
grid-locked bin. Uses "exact DMD" (Tu et al., 2014); `u_x` and `u_y` are
stacked into one state vector per snapshot (DMD models their joint
dynamics, not each channel independently), with the time-mean field
subtracted first. The SVD is truncated to rank 100 for robustness against
small, noise-dominated singular values -- standard DMD practice; for
`re16k_t400_0` this captures 91.5% of the variance.

Modes are selected by "power" (amplitude at the first snapshot, the
standard DMD convention), but a fast-decaying mode can have high power yet
vanish within a handful of steps, contributing far less to the actual
recorded series than a lower-power but near-neutral mode that persists
throughout. `re16k_t400_0` shows this directly: mode 94 has the highest raw
power (101) of the top 5, but decays at -0.0255/step (half-life ~27
steps), giving it an rms-power-over-the-whole-window of only 15.8 --
*fourth* of the five once decay is accounted for. Mode 70 (period 29.3
steps, matching the range found above) has lower raw power (85.2) but
barely decays (-0.00236/step, half-life ~294 steps), so its rms power
(42.7) is actually the highest of the five -- the opposite ranking. Fixed
by adding an `rms_power` (root-mean-square power over the whole recorded
window) alongside `power`; `check_dmd.py` prints modes sorted by it, and
both the mode-shape plot and `make_dmd_video.py`'s default mode selection
use it too. The top `rms_power` mode's shape matches the same coherent
structure the spectral methods above found -- a genuinely different method
(a fitted linear operator, not any kind of FFT) arriving at the same
answer.

### Proper Orthogonal Decomposition (POD)

```bash
uv run scripts/analysis/check_pod.py --dataset re16k_t400_0
uv run scripts/viz/make_pod_video.py --dataset re16k_t400_0
uv run scripts/viz/make_pod_video.py --dataset re16k_t400_0 --mode-index 0 --mode-index 1 --combine
```

POD (aka PCA) gives up DMD's per-mode frequency (a POD mode's time
coefficient typically mixes many frequencies) in exchange for modes that
are mutually orthogonal and exactly ranked by the variance ("energy") they
capture over the whole window, with no eigenvalue problem or complex
arithmetic -- just the SVD of the same (channel-stacked,
mean-subtracted) state matrix DMD uses. It's also cheaper: no
eigendecomposition or least-squares step.

Across all 9 datasets, modes 0 and 1 have nearly identical energy --
e.g. `re16k_t400_0`: 12.79% vs 12.43%; `re16k_t400_4`: 21.38% vs 21.24%;
`re16k_t400_10`: 17.08% vs 16.77% (`re16k_t400_5` is the one partial
exception, at 17.08% vs 13.56%). This is the textbook signature of POD
needing *two* modes in spatial quadrature to represent one traveling
structure, since a single real orthogonal mode can't do it alone -- and it
was confirmed visually too: both modes show the same vortex-street pattern,
spatially offset. `make_pod_video.py --combine` sums a chosen set of modes'
actual (recorded, non-extrapolated) time coefficients into one video;
combining modes 0+1 this way visibly travels, while either mode alone just
pulses in place -- direct confirmation of the quadrature reading. Together
the two modes capture 24-43% of all velocity-fluctuation variance,
dataset-dependent; 53-84 modes are needed to reach 90% of the variance
overall, consistently ~10-14% of each dataset's total mode count (487-828,
i.e. `min(state_dim, n_snapshots)`).

### Spectral Proper Orthogonal Decomposition (SPOD)

```bash
uv run scripts/analysis/check_spod.py --dataset re16k_t400_0
```

SPOD (Towne, Schmidt & Colonius, 2018) gets DMD's single-frequency modes
*and* POD's spatial orthogonality at once: split the snapshot sequence into
overlapping, Hann-windowed segments (same Welch convention as the point/
domain-mean spectra above), Fourier transform each segment in time, then --
independently at each frequency -- take the SVD of that frequency's
segment coefficients, exactly as POD does in the time domain. The result is
a set of modes *at each frequency*, ranked by the share of that frequency's
energy they capture; each oscillates at exactly one frequency, like a DMD
mode, but with no growth/decay to estimate, since SPOD assumes the process
is statistically stationary. Verified directly: summing the eigenvalues at
a frequency exactly equals summing that frequency's Welch power spectral
density over every channel -- SPOD only reorganizes each frequency's
energy into orthogonal modes, it doesn't add or remove any of it.

For `re16k_t400_0`, energy concentrates sharply in the leading mode around
T=28.6 (22.1% of the total), T=33.3 (18.0%) and T=40.0 (15.1%) --
`re16k_t400_4` similarly at T=28.6 (33.9%), T=33.3 (20.7%) and T=25.0
(9.8%), a visibly *more* concentrated spectrum, consistent with that
dataset's higher POD mode-0/1 energy above. In both cases the leading
mode's shape is the same vortex-street structure DMD and POD found -- yet
another confirmation (see "Where this leaves the split-sizing question"
below), and a third genuinely different method (per-frequency
eigendecomposition, neither a whole-window SVD nor a fitted linear
operator) arriving at it.

### Where this leaves the split-sizing question

Seven independent analyses (pooled autocorrelation, per-point, domain-mean,
and joint space-time spectra above, plus DMD, POD and SPOD) all agree on
the same ~24-40 step (dataset-dependent) oscillation as the
flow's best-characterized frequency -- confirmed independently, not just
detected once. It is a broad, quasi-periodic feature rather than a pure
tone, which is itself useful to know: it argues for buffer/margin choices
with headroom rather than a razor-precise period. Kinetic energy's slow
variation remains a genuine open question -- its own characterizing
timescale exceeds what a single train+val window can resolve, and even the
sizing below only holds a handful of effectively independent samples of it
(see the autocorrelation section's `N_eff` estimate).

**Decision (at the time, since superseded):** `val_steps`/`test_steps` in
`configs/analysis/split.yaml` were sized as a multiple of a conservative
reference period T=40 (the upper end of the confirmed range): val = 4T =
160 steps, test = 10T = 400 steps, with `buffer_steps: 20` (= T/2) applied
at both the train/val and val/test boundaries. Fixed absolute sizes rather
than fractions of each dataset's length, so every dataset would get a
comparably meaningful number of periods regardless of how long it happens
to be.

That was the right sizing *for a per-dataset time split* -- once it became
clear all 9 datasets are one regime rather than different ones, the split
moved to the dataset level instead (see [Train / val / test
split](evaluation.md#train--val--test-split), and [Earlier: a per-dataset
time split (retired)](#earlier-a-per-dataset-time-split-retired) for what
this decision looked like in practice before that change). T=40 and
`buffer_steps: 20` are still the right numbers, though: they're properties
of the flow itself, not of how the split is structured, and still explain
why `buffer_steps` shows up in the autocorrelation section above.

## Running the suite across all datasets

`configs/analysis/split.yaml` lists 8 of the 9 available datasets
(`re16k_t400_0` through `re16k_t400_10`, excluding the two known-bad ones
and `re16k_t400_5`, the model's held-out test set).

Each of the six `check_*.py` scripts accepts `--dataset NAME` (repeatable;
default: every configured dataset) and now writes a JSON summary of its
key numbers per dataset to `reports/summaries/<dataset>__<script>.json`
(gitignored, like the figures), in addition to its existing printed output
and plots — this is what makes cross-dataset comparison possible instead of
having to read 48 separate walls of text.

```bash
uv run scripts/analysis/run_all_checks.py
uv run scripts/analysis/run_all_checks.py --dataset re16k_t400_0 --dataset re16k_t400_1
uv run scripts/analysis/run_all_checks.py --script check_split.py --workers 4
```

`scripts/analysis/run_all_checks.py` runs every (script, dataset) pair — 48 by
default (6 scripts x 8 configured datasets) — and builds a comparison table
(printed and written to `reports/summaries/comparison.csv`) from the
resulting JSON summaries, with one row per dataset and a handful of
headline numbers (step count, divergence residual, enstrophy, the `u_x`
field decorrelation time and effective sample size, and the `u_x` mean's
half-to-half change from the stationarity check). The full detail stays in
the individual JSON files; the table is meant for a quick side-by-side
look, not the final word.

**Parallelization:** each (script, dataset) pair is independent, so the
suite dispatches them as separate `python check_*.py --dataset X`
subprocesses via `mhd_surrogate.utils.parallel`, on a backend chosen with
`--backend` (`sequential`, `processes` — the default, a thread pool whose
threads block on `subprocess.run` — or `ray`); see [Parallel
backends](infrastructure.md#parallel-backends) for timings and for the
memory constraint that dominates this workload. `make_all_videos.py` uses
the same layer.

**First cross-dataset result:** the divergence residual clusters tightly
across all 8 configured datasets (0.4146-0.4251), and so does enstrophy
(26.6-27.5) — consistent with the `re16k_t400_0` numbers above being
representative of this simulation family rather than a fluke of one run.
The tooling working end-to-end on the new dataset-level split, with every
configured dataset read in full, is confirmed.

## Video

```bash
uv run scripts/viz/make_video.py --dataset re16k_t400_0
uv run scripts/viz/make_video.py --dataset re16k_t400_0 --field speed --stride 2 --fps 30
```

Renders an animation of the flow over time to `reports/videos/` (gitignored,
like the figures). Fields: `vorticity` (default, same convention as
`check_vorticity.py`), `u_x`, `u_y`, or `speed` (`sqrt(u_x^2+u_y^2)`). The
color scale is fixed across the whole video, from the 1st/99th percentile of
a strided subsample of frames, so brightness is comparable frame to frame.
`--start/--end/--stride` select a sub-range or downsample in time; `--dx/--dy`
override the grid spacing (relevant only for `vorticity`).

Encoding uses the static ffmpeg binary bundled by the `imageio-ffmpeg`
package, so no system ffmpeg install is required. The default vorticity video
for `re16k_t400_0` (1248 frames, 24 fps) is ~52s and ~19.5 MB, taking about a
minute to render.

Watching the full vorticity video, the flow looks visually consistent over
a dataset's whole length — no obvious change in structure, scale, or
activity level. This is a subjective, qualitative check, not a measurement.
(It was first made across the retired per-dataset split's train/test
boundary; the test dataset is now excluded from every script, the videos
included.)

To render every dataset at once (same field/stride/fps for all of them):

```bash
uv run scripts/viz/make_all_videos.py
uv run scripts/viz/make_all_videos.py --field speed --stride 2 --fps 30
```

Same parallel dispatch as `run_all_checks.py` (see "Running the suite across
all datasets"): one `make_video.py --dataset X` subprocess per dataset,
concurrently. All 9 default (vorticity) videos took ~157s wall time against
~25 minutes of aggregate CPU time on this 12-core machine, ~133 MB total
(measured before the test dataset left the list; it renders the 8
configured datasets now).

### Forecast videos

```bash
uv run scripts/viz/make_forecast_video.py --model-id <m-...>       # a logged MLflow model
uv run scripts/viz/make_forecast_video.py --checkpoint outputs/<date>/<time>/model
uv run scripts/viz/make_forecast_video.py --model-id <m-...> --max-steps 120 --log-to-mlflow
```

Shows how a model's forecast loses the flow, which the scores only
summarize: truth, prediction and their difference stacked full width (the
domain is 1151 x 127, so side by side would leave thin slivers), above the
scored RMSE-vs-lead-time curve with a cursor at the current frame. The
forecast is made exactly as it is scored (80 context steps, then frame k is
lead time k + 1), on the validation dataset by default (training datasets are
allowed, the test dataset is refused). Color scales are fixed for the whole
video: truth and prediction share the truth's 1st/99th percentile range, and
the difference panel is centered on zero with the same half-range, so an
error as large as the flow itself saturates it. `--field`, `--stride` and
`--fps` work as in `make_video.py`; `--max-steps` cuts a short clip (120
frames take ~25 s). With `--log-to-mlflow` the video is attached to the run
that logged the model, under `videos/`, next to its scores. For the mean field
the video makes its failure obvious: the prediction is a smooth band, so the
difference panel is the truth's whole vortex street.

The test evaluation saved its forecasts while it ran, because no script may
read the test dataset afterwards ([The test
evaluation](evaluation.md#the-test-evaluation)):

```bash
uv run dvc pull test_evaluation      # the saved forecasts, if they aren't there
uv run scripts/viz/make_saved_forecast_video.py outputs/final_evaluation/2026-12-26/23-33-30/forecasts.zarr --name test
```

The truth, two members of the served model and Hankel DMD's forecast are
stacked on the truth's color scale: a picture at five lead times
(`reports/figures/`) and a video of the first 237 (`reports/videos/`; 20 s to
render). The vorticity shows flow matching's main weakness: round swirls blur
into patches, and the filaments between them are gone. Most of that is lost
in its codec, before anything is forecast ([POD rank
sweep](models.md#pod-rank-sweep-2026-10-21)). `--field u_y`, a velocity as
the models forecast it, shows what it keeps: on validation the rms of its
`u_y` behind the jet stays at 0.84-1.13 of the truth's over those steps,
where Hankel DMD's falls to half by step 100 and a third by step 237. The
README's picture is `--field u_y --leads 10 100`, with matplotlib's
`savefig.bbox` set to `tight` (two lead times leave the first title too
little room) and reduced to 256 colors.
