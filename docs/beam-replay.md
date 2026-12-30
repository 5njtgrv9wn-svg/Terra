# Aerodynamic work on the same recorded wing motion

The [replay tool](../tools/beam_replay.py) asks how much work the [unsteady vortex lattice](vortex.md) would do **if forced to follow the motion recorded by an ASTRA beam-wing run**. The [example](../cases/beam-wing.json) uses the 0.50-chord mass axis and measured 27.7368 m/s speed from the [Molyneux comparison](molyneux.md). No new CFD or structural integration is needed. The vortex model cannot change the prescribed path, so this test alone cannot identify a flutter boundary.

## What changes on replay

The reference 16-cell Roma case produces similar bending work in both
models but very different torsional work. Over 0.4200–0.84857 s the
largest rotation is 2.57°. ASTRA supplies 37.31 mJ of net work on the
filtered path, using the exterior estimate. The vortex lattice removes
10.13 mJ at 12 × 24 panels and 3.68 mJ at 30 × 60. The panel sensitivity
matters because the net is a small difference between two large terms.
These are finite-interval integrals on a growing motion. A periodic
orbit would have a different phase and amplitude history. See the
[fixed-amplitude cycle comparison](beam-orbit.md) for that separate test.

![The same recorded twist, cumulative work, bending and torsion terms and the effect of panel refinement](figures/beam-work.png)

| Flow model | Bending (mJ) | Torsion (mJ) | Net (mJ) |
| --- | ---: | ---: | ---: |
| ASTRA, sampled on 12 × 24 clock | +65.65 | −28.33 | +37.31 |
| Vortex lattice, 12 × 24 | +68.15 | −78.28 | −10.13 |
| Vortex lattice, 18 × 36 | +67.64 | −74.18 | −6.54 |
| Vortex lattice, 24 × 48 | +67.37 | −72.12 | −4.75 |
| Vortex lattice, 30 × 60 | +67.20 | −70.88 | −3.68 |

On the original fluid clock, the raw work is +37.20 mJ and the
displaced-fluid correction brings it to +37.34 mJ. Filtering and
resampling on the coarsest vortex clock leave a balance gap of 0.046%
of peak dry energy. Restarting the wake after the pulse changes net
vortex work by less than 0.000005 mJ. These differences are small
compared with the torsion discrepancy.

A second test narrows the window to 0.56250–0.84272 s to allow a
30-chord wake. At 12 × 24 panels the vortex integral is −2.19 mJ.
Extending the wake from 20 to 30 chords changes that by less than
0.001 mJ. Mirroring the wing gives −2.34 mJ, and reducing the filter
cutoff from 182 to 60 Hz gives −2.16 mJ. Changing to 18 × 36 panels
gives **+0.78 mJ**. The ASTRA estimate stays between +37.78 and +37.89 mJ.
Even the sign of the smaller vortex integral depends on the grid and
time range. The record does not support a grid-independent damping
estimate.

[Download the panel study](studies/beam-work.json) or regenerate it.
The [comparison script](../tools/beam_work.py) verifies the force and
motion histories, the work partition and identical integration endpoints
before producing a figure.

```sh
python -m tools.beam_work --study docs/studies/beam-work.json --plot runs/beam-work.png
python -m tools.beam_work --run runs/beam-wing --out runs/replayed.json
```

## Check with a much smaller pulse

The [second record](studies/beam-work-small.json) uses a 0.0002 m/s
inlet pulse. All section rotations stay below 0.01 rad over the entire
release. Over 0.56250–1.35371 s the exterior estimate supplies +604 µJ.
The vortex lattice supplies +52, +87, +105 and +115 µJ as resolution
increases from 12 × 24 to 30 × 60. Extending the wake changes the first
value by less than 0.02 µJ. A 60 Hz filter increases it to +66 µJ.

![Work in the longer comparison on the weak release](figures/beam-work-small.png)

Over 0.4191–1.4740 s instead, the 12 × 24 vortex work is −330 µJ and
the exterior estimate is +1,589 µJ. The [frequency check](beam-frequency.md)
uses a shared complex motion to separate the phase-dependent endpoint
term. Changing the sign of the vortex integral this way does not
require a sign reversal in the phase-averaged work.

```sh
python -m tools.beam_work --long --run runs/cantilever-roma-100-16-small \
    --out runs/beam-work-small.json --plot runs/beam-work-small.png
```

## Run after a complete release

Use the original output folder containing `case.json`, `metadata.json`, `status.json` and `coordinates.npz`. The command checks the accepted step count, time origin and spacing, load convention, beam matrices and displaced mass. It rejects restart segments, incomplete runs and continuous gusts.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.beam_replay runs/beam-wing --out runs/beam-work.json --fields runs/beam-work.npz
python -m pytest -q tests/test_beam_replay.py
```

Choose new output paths. Optional `--fields` saves the common times `t`, motion `q`, rates `qv` and four forces `Q_raw`, `Q_exterior_estimate`, `Q_uvlm` and `Q_reset`. Columns are bending then torsion in [beam basis](../terra/cantilever_flutter.py) order, positive down and nose up. The bending amplitudes scale displacement by semichord. Work is positive into the solid.

## Matching the clocks and the wake

The default exposed-root lattice uses 12 × 24 panels and a 20-chord planar wake. At constant speed $U$, set $\Delta t=c/(12U)$. Prescribe the recorded $q$ and $\dot q$ separately. Solve for circulation with zero incident gust and the recorded downwash at each step. Initialize the whole wake and both pressure-history samples at the first downwash held steady. Shed one trailing-edge row per step, apply the second-order backward pressure derivative and project loads by virtual work. The result includes an independent panel-force reconstruction error at 11 instants.

* Apply the same centered low-pass filter to motion, velocities and ASTRA reactions before cubic interpolation. With $T=c/U$ the cutoff defaults to $2/T$, capped at half the lower Nyquist frequency. Use a Kaiser-windowed sinc with shape parameter 8.6 and half-width $\lceil4/(f_c\Delta t_\mathrm{ASTRA})\rceil$ samples. Keep only full filter support. For sharp-wall impulse exchange place each interval load at its midpoint and ignore the empty step-zero load. Its averaging attenuation remains.
* Start the second replay after the later of ramp end and last inlet gust command, plus estimated inlet-to-trailing-edge travel at $U$, two chord transits and the filter margin. Start scoring after another full wake length and three lattice steps. This gives both initializations time to settle. The first replay retains earlier motion, so `reset_vs_uvlm` measures initial-history sensitivity. Neither reproduces a convecting gust, prior separation or acoustic transients.
* Trim the far end for filter support. Prefer a shared end step within the last chord, recording any native endpoint offset. The example's 1.5 s clock gives approximately 0.419–1.474 s with a 182 Hz cutoff. `later` drops another fifth of the interval.

For a matched sensitivity check on that clock, set `--start-s 0.5625 --end-s 1.354` in all runs. Compare the default with `--m 18 --n 36 --wake-chords 30`, `--mirror` and `--cutoff-hz 60` separately. These options retain 72 chord transits through 1.353709 s at 27.7368 m/s. For other speeds verify the reported endpoints.

## Interpreting the summary

`native` integrates each accepted displacement increment against the average endpoint load, or the interval load directly for impulse exchange. A diffuse wall may contain artificial moving fluid. With $M_d$ the recorded displaced-fluid correction, the raw beam equation uses $M-M_d$. Report both raw work and work from the equivalent dry-mass load $Q_\mathrm{est}=Q_\mathrm{raw}+M_d\ddot q$. Check each against its matching energy change and damping loss. This is an inertia estimate. It cannot separate the actual inner and outer tractions or remove interface slip. A diffuse calculation with the correction disabled retains the raw ambiguity. Sharp walls use $M_d=0$.

`common` and `later` use identical filtered paths and trapezoidal force work $\sum \bar Q^\mathsf{T}\Delta q$ for each candidate load. Inspect bending and torsion separately. The sum of absolute step works shows cancellation. The normalized work $W/(2\int E_\mathrm{dry}dt)$ is a finite-window energy measure, sensitive to endpoint phase. `resampled_balance_gap_J` measures how much structural energy change plus damping differs from the common exterior estimate after filtering and resampling. Compare that gap with any claimed work difference.

Force comparisons use $\|Q\|^2=\sum Q^\mathsf{T}K^{-1}Q$ and the corresponding cosine. `uvlm_vs_exterior` subtracts the exterior estimate from the vortex prediction. Undefined ratios are null. The 3-D ASTRA surface includes thickness, shear and finite boundaries. The linear vortex sheet assumes attached, incompressible flow on the mean plane. Disagreement can reflect any of those differences, residual forcing or the wet inertia estimate.

[Tests](../tests/test_beam_replay.py) check exact harmonic work and phase against the discrete frequency response, static loading, alias rejection, dry free vibration, endpoint and impulse timing, the two energy balances and rejected records.
