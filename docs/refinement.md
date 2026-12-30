# Keeping fine spacing near a moving wing

Terra can use [ASTRA's fixed 2:1 box](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/REFINEMENT.md).
The wall and a portion of the wake remain on a fine grid. The exterior
uses twice the spacing and twice the time step. This reduces memory for a
large exterior. It also changes the flow arriving at the wing. Start with a
uniform case and check both the incoming wave and the structural response.

The [prescribed cantilever](orbit-refinement.md) isolates how the grid affects the loads on an identical motion. The [free cantilever](beam-grid.md) also allows the wing to respond.

## Specify a box

Use the [LES build](../README.md#add-astra-for-physical-time-flow).
`wing`, `rigid-wing`, `pitch` and `square-flag` accept two
**inclusive** corners in zero-based indices of the equivalent fine grid.
For the 16-site gust study one full input change is

```json
{"fine_box": [[10, 4, 8], [68, 58, 38]]}
```

Merge that field into the existing input. Omitting it keeps uniform flow.
`terra estimate` reports the equivalent uniform shape, two actual grid
sizes and estimated storage. The site-update estimate omits repeated
coupling trials, synchronous transfer and halo processing. The checkpoint
estimate counts populations on both lattices. Allow extra space for
odd-step flux registers, wall history, elastic state and atomic writes.

1. Use an odd inlet-to-outlet size and even periodic extents. A single
   periodic span site is allowed for a two-dimensional section.
2. For a local extent, choose even corner indices at least 12 fine
   intervals apart and at least four intervals from both domain ends.
   A periodic direction can instead cover its entire extent. Inlet and
   outlet always belong to the coarse lattice.
3. Check the complete path of the structure. Keep every marker or sharp
   vertex at least ten fine spacings from every inter-grid face. Allow
   additional space for the wake, probes and changes in the oscillation.
   The box is stationary. It cannot follow a body out of its bounds.
4. Compare the results with a larger box and the uniform fine mesh.
   The local spacing alone cannot establish force or frequency accuracy.

## Reproduce a pair

Prepare a fresh pair from the 16-site gust setting. The generator also
accepts six corner indices as `--box X0 Y0 Z0 X1 Y1 Z1`. Its automatic
bounds apply to the study geometries. It cannot check future deformations.

```sh
python tools/wing_matrix.py --out runs/library --levels 16 --speeds 6 --threads 1
python -m tools.fine_box runs/library/rec-rad-gust-wake-16.json --out runs/settings
for grid in uniform refined
do
    terra run runs/settings/pilot-$grid.json --out runs/pilot-$grid
    terra estimate runs/settings/$grid.json --pilot runs/pilot-$grid
done
```

After reviewing the cost and clearance, run both full cases.

```sh
terra run runs/settings/uniform.json --out runs/uniform
terra run runs/settings/refined.json --out runs/refined
python -m tools.refined_pair runs/uniform runs/refined --out runs/paired.json
terra view runs/uniform runs/refined --out runs/boxes.html
```

For the sharp comparison, regenerate the library in a new directory with
`--wall sharp` and select `sharp-rec-rad-gust-wake-16.json`. Reference
controls are earlier uniform runs with five requested workers, paired
with single-worker fine-box runs. Timing comparisons need a matched
executable, thread count and system load. All inputs, native fingerprints
and timing metadata are retained for each pair. The original uniform
versions lack local refinement.

For a sharp trajectory with a [bounded retry](wing.md#repeated-changes-of-sharp-wall-classification),
retain its strict failure. Copy the original input with `"link_retry": true`
and repeat it in a new directory from rest. In the comparison, supply
the completed repeated run as the positional argument and point
`--strict-refined` or `--strict-uniform` to its original failed run.
The auditor requires every accepted value before the failure to match,
including cumulative energy and grid transfer. It checks the rejected
iterations at the first failure and the location, moment and work
bounds at all retries. A failed run by itself cannot enter a pair.

## What happens inside one iteration

The independent structure still exchanges wall velocities, positions and
reaction forces with the fine fluid at **every** accepted physical step.
The outer predictor brackets two fine steps. The fluid constructs ghost
values at the required time and reconciles the two lattices at even
fine endpoints. A rejected structural trial never commits a fine step,
advances the outer clock or books the transfer twice. A restart after
an odd step includes the pending flux register. Tests repeat that split
with diffuse markers and with sharp links, including the final velocity,
force, pressure and vorticity fields.

In `history.csv` use rows with `grid_sync=1` for the pressure and velocity
mismatch and the four flux diagnostics. Zeros in odd rows mark absence
of a synchronized comparison. The mismatch measures the two predictions
at the grid interface before reconciliation. It is distinct from the
structural load residual and from the error against a uniform calculation.
Repeated wall trials are excluded. The display samples a composite plane
in physical coordinates. Coarse cells outside the box have interpolated
values at the fine display points.

## Moving gust comparison

The planned screening limits for the last six cycles are 5% change in
amplitude, 3° change in phase and 10% relative waveform error for both
applied lift and tip displacement. Compare the same clock and inlet
command, with the upstream probe available as a separate diagnostic.
Relative waveform error is the L2 norm of the difference divided by
the uniform signal norm, including its mean. The records also report
differences after centring. An amplitude change below is relative to
the uniform result. A positive phase shift advances the fine-box signal
under the harmonic convention in Terra.

| Wall, 16 sites per chord | Signal | Amplitude change | Phase change | Waveform error | Change in amplitude per unit measured gust |
| --- | --- | ---: | ---: | ---: | ---: |
| [Diffuse](studies/refinement/rec-rad-gust-wake-16.json) | Upstream velocity | −3.76% | +0.126° | 3.63% | — |
| Diffuse | Lift | −3.54% | −0.094° | 3.35% | +0.224% |
| Diffuse | Tip | −3.61% | −0.090° | 3.59% | +0.146% |
| [Sharp links](studies/refinement/sharp-rec-rad-gust-wake-16.json) | Upstream velocity | −4.28% | +0.686° | 4.21% | — |
| Sharp links | Lift | −4.08% | +0.044° | 2.20% | +0.209% |
| Sharp links | Tip | −4.18% | +0.014° | 3.17% | +0.106% |

The two coupled runs met all six comparison criteria each. Normalizing
the response by the measured upstream amplitude accounts for much of
the difference. The upstream probe is also affected by the moving body.
Its ratio does not identify the inlet transfer function in isolation.
The [empty-duct study](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/REFINEMENT.md#inlet-and-nonperiodic-boundaries)
independently finds attenuation of the imposed gust.

The local box reduces estimated native grid storage from 96.8 to 48.6 MB.
On the two coupled runs the change of net work over the last six periods,
divided by the sum of absolute step work on the uniform mesh, was −0.474%
and −0.040%, respectively. The sums of the absolute **differences** were
6.62% and 4.59% of the same denominators. Net cancellation can hide force
errors. ASTRA's separate oblique-wave pressure comparison missed its 10%
criterion at the coarse resolution (10.086%) and measured 2.238% after
refinement. These are controls on grid transfer, separate from validation
of the wing aerodynamics.

### Repeat at 24 sites per chord

| Wall | Signal | Amplitude change | Phase change | Waveform error | Change in amplitude per unit measured gust |
| --- | --- | ---: | ---: | ---: | ---: |
| [Diffuse](studies/refinement/rec-rad-gust-wake-24.json) | Upstream velocity | −1.81% | +0.061° | 1.81% | — |
| Diffuse | Lift | −1.86% | −0.007° | 1.82% | −0.051% |
| Diffuse | Tip | −1.82% | −0.036° | 1.76% | −0.013% |
| [Sharp, with one retry](studies/refinement/sharp-rec-rad-gust-wake-24.json) | Upstream velocity | −1.72% | +0.075° | 1.68% | — |
| Sharp | Lift | −1.72% | −0.105° | 1.09% | +0.003% |
| Sharp | Tip | −1.75% | −0.124° | 1.39% | −0.030% |

The refined sharp trajectory stopped at step 7,273. A [bounded geometry retry](wing.md) reproduced all 7,272 preceding endpoints and the rejected iteration history, then completed the 12,000 steps with one retry. The largest departure of the selected wall from the final position was 1.24 × 10⁻¹¹ m. To audit that record, add `"link_retry": true` to a copy of the refined case, run it into a fresh directory, then supply that result as the second argument of `tools.refined_pair` and add `--strict-refined` followed by the original failed run. The strict failure remains a separate result.

At this resolution the difference in step work integrated in absolute value falls to 3.36% for the diffuse pair and 2.16% for the sharp pair. The corresponding signed changes are −0.114% and +0.0062% of the absolute uniform work. Both pairs meet the three gust criteria. The upstream amplitude accounts for most of the remaining difference. This compares two treatments of the outer domain at common near-wall spacing. A close match between them does not establish convergence at the wall.

## Two controls without a prescribed gust

For the [16-site pitching wing](studies/refinement/pitch-sharp-u6-16.json),
the final three complete periods at reduced speed 6 gave mean
dimensionless power −0.00010188 on the uniform grid and −0.00010104
with refinement. Both signs differ from the [reference](pitch.md).
The differences in the last-half lift and drag histories were 1.22% and
0.41% in relative L2. A limited effect of the far grid cannot correct an
error in the resolved wall load. The hinge stores accumulated work, so
the comparison differences consecutive totals before measuring the
absolute work sum. There is no free-hinge residual during prescribed motion.

With the [stationary aspect-ratio 2.5 wing](studies/refinement/sharp-rec-rad-fixed-re1000-16.json)
at Reynolds number 1,000 the last-half mean lift coefficient changed
from 0.14386 to 0.14323. Mean drag changed from 0.13918 to 0.13901.
The corresponding time-history errors were 0.44% and 0.12%.
The [rigid-wing validation](rigid.md) uses the last quarter, so its values
differ slightly. Holding the airfoil stationary does not eliminate the
error against the independent force reference.

### Finer pitch and stationary controls

At 24 sites per chord the [pitch control](studies/refinement/pitch-sharp-u6-24.json)
has positive mean power in each of the last three cycles on both grids.
The averages are +0.00059979 and +0.00059930. Changes in the last-half
lift and drag histories are 0.483% and 0.174% in relative L2. The large
change from 16 to 24 sites per chord has a much stronger influence on
the sign than the choice of outer-grid spacing in this pair.

For the [stationary wing](studies/refinement/sharp-rec-rad-fixed-re1000-24.json),
mean lift changes from 0.13703 to 0.13710 and drag from 0.13609 to
0.13610. The waveform differences are 0.055% and 0.012%, respectively.
Agreement on the same near-wall spacing leaves the discrepancy against
the independent lift and drag reference essentially unchanged.
