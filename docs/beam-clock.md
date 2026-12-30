# Same wing, same step size, different grids

The [90% release](beam-tracking.md#matching-grids-at-the-same-speed) at 24.96312 m/s has a decaying twist at 16 cells per chord and a growing twist at 24. Neither sharp-wall run changes which lattice sites lie inside the structure. Both the time step and the spatial grid changed. This experiment fixes one at a time. The comparison plan below was set after seeing the sign reversal and before measuring the new full releases.

**The reversal persists with identical 30.525 µs steps and inlet samples.** The combined screen gives decay at 16 cells per chord and growth at 24. Shortening the step on the original 16-cell grid makes the fitted twist decay faster. No flutter speed follows from these grid-sensitive results.

## Controls

Each identifier specifies a grid followed by the resolution whose time step to use. The unshifted uniform grids are `u`, the uniform grids with a half-cell vertical shift are `z`, and locally refined grids are `b`. For example, `u16-24` uses 16 cells per chord and the clock from the 24-cell case. All runs have the same clamped structural basis, dry inertia and stiffness, 0.0002 m/s gust, physical viscosity and speed. A letter change alone alters the near-wall placement or outer grid. None changes the motion by prescribing it.

| Comparison | Quantity held fixed | What changes |
| --- | --- | --- |
| `u16-16` to `u16-24` to `u16-32` | Interior and exterior grid, wall placement | Step size, lattice velocity and collision scaling |
| `u16-24` to `u24-24` | Physical time step, every sample in the inlet ramp and gust | Cells per chord, lattice velocity, location of the wall relative to nearby sites |
| `u16-16` to `z16-16` and `u16-24` to `z16-24` | Step size, spatial resolution and prescribed inflow | Half-cell vertical shift of the initial wall |
| `z16-16` to `z16-24` | Shift and spatial grid | Time step and lattice scaling for the same shifted geometry |

For each grid of spacing $\Delta x$ choose the lattice velocity $u_\ell=U\Delta t/\Delta x$. The clocks for labels 16, 24 and 32 have 32,760, 49,140 and 65,520 steps in 1.5 s. Shortening the time step also changes lattice Mach number and the dimensionless molecular viscosity $\nu\Delta t/\Delta x^2$. The numerical collision and subgrid treatment can respond to these changes. This is a sensitivity test, without an assumed convergence order.

## Checks fixed before comparison

1. Match a 128-step pilot for each 16-cell case or an 80-step pilot for each finer case. Require exact equality of the early CSV records, modal positions, velocities, accelerations, generalized forces and initial operators. Check common solver sources and dry frequencies.
2. Retain the [same three windows](beam-growth.md#one-rule-for-all-speeds), single-channel and joint fits, crest rates, energy check, angle limit and direction rules. Count covered and released sites, retries and fallback links.
3. At equal time steps require identical physical times, inlet speed and gust at every step. Compare the unshifted waveforms for 0–0.25 s, 0.25–0.8 s and 0.8–1.5 s. For equal grids under different clocks, sample only their common instants. The shared sample count is the greatest common divisor of the two step counts. Report the change in the prescribed inlet at those instants because the discrete ramp length is rounded. Do not interpolate, time-shift or infer frequencies from the reduced records.
4. Report disagreements regardless of sign. An uncertain station stays uncertain. Even an unchanged sign at matched time step would leave wall resolution and lattice scaling coupled.

## Matched times and matched grids

The [first three controls](studies/beam-clock.json) have the same dry frequencies. Each reproduces its own pilot exactly. There were no site changes, retries or fallback links. Twist frequency, twist growth and the work-based energy rate use 0.75–1.50 s. The [direction check](beam-growth.md#one-rule-for-all-speeds) requires agreement across all three windows and multiple channels.

| Grid | Cells/chord | Lattice speed | Step (µs) | Hz | Twist (1/s) | Energy (1/s) | Covered sites | Direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| u16-16 | 16 | 0.060 | 45.7875 | 9.9528 | -0.2263 | -0.1814 | 0 | uncertain |
| u16-24 | 16 | 0.040 | 30.5250 | 9.9709 | -0.3088 | -0.2796 | 0 | decay |
| u24-24 | 24 | 0.060 | 30.5250 | 9.4067 | 2.1694 | 2.1002 | 0 | growth |

**Same grid.** The first two releases share 16,380 instants. The ramp spans 874 and 1,310 steps respectively. The peak command differences on this common sample are 0.01733 m/s streamwise and 1.35 × 10⁻⁷ m/s transverse. Relative to `u16-16`, the late twist waveform differs by 5.74% in L2. Twist decays in both runs. The early quarter-chord tip residual falls from 24.65% to 19.52%, crossing the 20% criterion. The original run retains its uncertain combined result.

**Same clock.** The last two releases match in time, streamwise command and gust on all 49,140 steps. Their freely evolving responses differ from the first interval. The [RMS twist ratio](beam-grid.md#response-amplitudes) of `u24-24` to `u16-24` rises from 1.68 to 4.22 to 21.04 over the three intervals. In the last interval the waveform differences in tip displacement, twist, lift coefficient and clamp torque are respectively 11.36, 21.63, 32.37 and 21.12 times the corresponding `u16-24` norms. The same inlet command does not impose the same mechanical excitation.

Waveform comparisons retain the original `start < t <= end + 1e-12` rule in seconds. At the matched clock, floating-point rounding includes one shared sample in each pair of adjacent intervals. The [endpoint check](beam-grid.md#response-amplitudes) bounds its effect on tip and twist RMS.

![U16-24 and U24 have opposite signs of tracked growth at equal steps. Both meet all three tip fit residual limits.](figures/beam-sensitivity.png)

U16, U16-24 and U24 denote the three rows above. The shaded pair shares the shorter clock. Panel A shows the range of 18 [tracked motion estimates](beam-tracking.md#holding-the-clock-or-the-grid-fixed). Diamonds mark the rank-6 fit over 0.55–1.50 s. Panel B compares tip fit residuals to the 20% limit. B16 and B24 are [separate box controls](beam-grid.md#four-matched-releases).

At the matched clock the tracked rate changes from −0.307 to +2.172 s⁻¹ in the reference fit. All 18 choices of rank and interval reverse sign. At a common 10 µrad twist, the [fitted exterior power](studies/beam-mode-work-clocks.json) increases by 7.754 nW, including +7.844 nW from torsion and −0.090 nW from bending. This is a decomposition of recorded forces and motion. It supplies no independent validation of the aerodynamics. The matched step leaves lattice velocity and wall sampling different.

## Reproduction

Without running a solver, print the archived table and regenerate the [paired figure](../tools/beam_sensitivity.py) with the optional Matplotlib dependency.

~~~sh
python -m tools.beam_clock --study docs/studies/beam-clock.json
python -m tools.beam_sensitivity --out runs/beam-clock-sensitivity.png
~~~

Use the [ASTRA installation](../README.md#add-astra-for-physical-time-flow). The [generator](../tools/beam_clock.py) writes new and baseline cases together. The two baseline inputs coincide with the uniform [grid experiment](beam-grid.md). Reuse completed baseline runs only with the same solver build and pilot. Otherwise run all in fresh folders.

```sh
set -- u16-16 u16-24 u24-24 u16-32 z16-16 z16-24
python -m tools.beam_clock --generate runs/clock-inputs --controls "$@"
for input in runs/clock-inputs/pilot-*.json
do
    key=$(basename "$input" .json)
    terra run "$input" --out "runs/$key"
done
```

Inspect the pilots before proceeding. To test just the first matched-clock comparison, supply the first three codes to both commands.

```sh
for input in runs/clock-inputs/*.json
do
    key=$(basename "$input" .json)
    case "$key" in pilot-*) continue ;; esac
    terra run "$input" --out "runs/$key"
done
python -m tools.beam_clock --runs runs --controls "$@" --out runs/clock.json
python -m tools.beam_clock --study runs/clock.json
```
