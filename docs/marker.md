# Can smoother transfer suppress spurious lift?

A wider kernel greatly reduced the dependence of lift on grid position
in this [symmetric section](grid-phase.md). It also increased mean drag.
At 24 cells per chord the lift bias almost vanished, then **grew** on
the 32-cell grid. A near-zero value on one grid can be misleading.

![Mean lift curves at fixed incidence, with lift bias and pitching bias on logarithmic axes and drag on a linear axis](figures/marker.png)

## What changed

Use the [three-site Roma and five-site Bao kernels in ASTRA](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/METHOD.md#immersed-projection).
The latter follows [Bao et al., section 2.1](https://arxiv.org/pdf/1505.07529#page=4).
A row of the interpolation matrix samples the local velocity. Its
transpose spreads the impulse with the same weights. The overlap of two
rows determines how an impulse at one marker affects another.
The [isolated pair check](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/VALIDATION.md#marker-alignment)
demonstrates less variation in this overlap when a pair of markers moves
across the lattice. The wider kernel also couples surfaces farther apart.
Even the thickest part of this profile spans fewer than four sites on
the 32-cell grid.

Repeat the stationary section at 6 and 9 m/s on each grid with a
periodic span of one cell. The body stays at zero incidence, with no gust.
Use the same 40 ms ramp, recursive collision, four immersed passes,
radiation outlet and Smagorinsky coefficient 0.16 throughout. Shift
the body relative to the lattice through a full interval, in eighths
from −½ to +½. Include ±0.005, ±0.015 and ±0.030 cell near the symmetry
plane. The [original alignment study](grid-phase.md) motivated these
comparisons. The symmetry and domain arguments there apply here too.

Each value is a time mean from 18 to 24 chord transit times. For the
bias, take the RMS of **eight time means** at the evenly spaced positions,
including −½ and excluding the equivalent +½. An ideal symmetric solution
would give zero mean lift and zero mean moment about the elastic axis
at 40% chord. The extra points near zero enter only the local secants.
The comparison is of position dependence. The RMS does not measure
unsteady lift within a run.

| Cells per chord | Speed (m/s) | Lift bias, Roma → Bao | Moment bias, Roma → Bao | Mean drag, Roma → Bao |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 6 | 0.01634 → 0.003437 | 0.004105 → 0.001455 | 0.21252 → 0.22638 |
| 16 | 9 | 0.01614 → 0.003922 | 0.004147 → 0.001481 | 0.21188 → 0.22482 |
| 24 | 6 | 0.007846 → 0.000073 | 0.001833 → 0.000561 | 0.14000 → 0.14860 |
| 24 | 9 | 0.007810 → 0.000102 | 0.001854 → 0.000581 | 0.13941 → 0.14784 |
| 32 | 6 | 0.005427 → 0.000356 | 0.001174 → 0.000080 | 0.10647 → 0.11050 |
| 32 | 9 | 0.005425 → 0.000308 | 0.001144 → 0.000082 | 0.10566 → 0.10953 |

At 32 cells and 6 m/s the near-center lift slope changes from −0.0595
to +0.00196 per cell. The range of drag **increases** from 0.00118 to
0.00167. The mean of RMS slip rises from 0.0236 to 0.0263 m/s. No
physical drag reference is assumed here. The [independent sheet test](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/VALIDATION.md#marker-alignment)
shows that smoothing can increase force error while making forces less
sensitive to position. This is why `marker_kernel="bao5"` is optional.
Motion and net work require their own experiments.

## Reproduce the 180 controls

Use the [pinned ASTRA build](../README.md#add-astra-for-physical-time-flow).
To replot only, run the first command with the `plots` extra.
All inputs and outputs use new directories.

```sh
python -m tools.marker_plot docs/studies/marker.json --out runs/marker.png
python -m tools.marker_study --generate runs/marker-inputs
for input in runs/marker-inputs/*.json
do
  label=$(basename "$input" .json)
  terra run "$input" --out "runs/marker-runs/$label" || exit 1
done
python -m tools.marker_study --runs runs/marker-runs --out runs/marker.json
```

The [audit](../tools/marker_study.py) verifies clocks and settings, reconstructs
nodal force and moment at all 1,620 frames, tests integer translations
and compares reflected positions. The largest coefficient discrepancy
after a whole-cell shift was below $5\times10^{-13}$. After reflection
it was below $4\times10^{-12}$. Peak sampled lattice Mach number was
0.1434 and peak fractional density departure reached 0.1012. The
[archive](studies/marker.json) records the previous six transit times
as well. Passing `--reference runs/grid-phase/results` to the last command
additionally checks all 42 common Roma histories against the original
alignment study. Those histories matched byte for byte on the study host.

We repeated all 180 configurations with the [published ASTRA source](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les)
after combining the new optional kernel and closure. The settings,
accepted histories, summaries and saved field arrays agreed byte for byte
with the preliminary kernel build for every run. The numerical groups
and figure also matched. The archive above records the published build.
These cases use Smagorinsky throughout. They check reproducibility for
one build environment and sensitivity to registration. They do not test
WALE, moving wings or aeroelastic stability.
