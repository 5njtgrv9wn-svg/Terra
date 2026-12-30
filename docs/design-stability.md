# Does a lighter wing become more stable?

The [internal layouts](manifold.md) remove 32.11% of the wing material,
preserve the skin, and give two equal-mass designs. Each has a higher
first natural frequency in a dry cantilever test. Each reaches **static
divergence at a lower speed** in both linear aerodynamic models. With
the original spring fixture the oscillatory neutral speed also moves
slightly lower. Changing the ballast reverses that last comparison.

![Dry frequency, divergence speed, neutral speed and the release of a lighter wing](figures/design-stability.png)

## Recover the designs and repeat a release

These commands require Terra and SciPy. They do not need ASTRA. Run
them from the repository root with a new output directory for each run.

```sh
python -m tools.restore_wings --out runs/recovered-geometry
terra screen cases/wing-springs-cut.json --design runs/recovered-geometry/stress \
  --min-speed 1 --max-speed 27 --samples 85 --out runs/stress-screen.json
terra run cases/wing-vortex-cut.json --design runs/recovered-geometry/stress \
  --out runs/stress-release
terra view runs/stress-release --out runs/stress-release.html
```

The [reconstruction](../tools/restore_wings.py) reads protected cells
and active original cell IDs from the [stress study](studies/manifold-screen.json).
It checks that each layout forms one face-connected body with a regular
boundary and reconciles all restored and removed cells.
On both specimens the node IDs, cell IDs, connectivity and coordinates
matched the original designs exactly. The smaller files contain geometry
only. For integrated loads, material gradients or optimization history
use the original design folders. Their file digests differ.

When a design is supplied, `terra screen`, `terra run` with a wing and
`terra run` with a nested [vortex wing](../cases/wing-vortex-cut.json)
use the same compact structural mesh. The source wing is at 5°.
The spring experiment uses 0°. The reader checks the source coordinates
at the recorded incidence and the target dimensions, keeps the original
cell map and generates new material axes at 0°. It rejects changes to the
mesh, thickness, span or chord. For a clamped wing, dry screens allow
explicit empty [pockets](pockets.md) with `filled=false` and zero initial
pressure. Filled chambers require a coupled calculation. Spring-mounted
cases reject all `pockets` entries, even empty ones. The mounted specimens
here use the unoccupied cells of a physical cut as dry voids.

## What stays fixed

All three specimens use a 12 × 20 × 6 Hex8 envelope, 80 mm chord, 160 mm
span, the same foam and an elastic axis at 40% chord. The solid damping
is stiffness-proportional, adjusted to 1% at each first clamped frequency.
The [spring case](../cases/wing-springs-cut.json) specifies plunge,
pitch, damping, combined dry mass, centre of gravity and inertia.

* `mount.mass_reference = "uncut"` calibrates the fixture once on the
  full wing. Project the uncut physical mass matrix onto the two rigid
  support fields and subtract this block from the target dry inertia.
  Add the remaining fixture block to **each** cut, preserving the
  translation and rotation coupling, springs and dashpots. The reference
  includes every cell of the full solid envelope. Only retained cells
  contribute wing inertia on the actual hollow specimen.
* `"current"`, the default, treats the specified combined dry properties
  as the target for the specimen in hand. This represents a rebalanced
  apparatus. Check the realized fixture mass and the `rig` block in
  the output. A negative fixture inertia is rejected.

In both cases elastic modes, cross-inertia and aerodynamic forces
are recomputed on the actual retained mesh. The fixture is 16.7652 g.
Restoring the original combined mass and moments on either cut requires
17.5797 g of ballast. The original combined centre of gravity was 45% of
the chord. With fixed ballast the lighter assemblies have a centre of
gravity at 45.307% and a radius of gyration of 0.5021 semichords.

## Separate two instability mechanisms

Divergence is a zero-frequency loss of stiffness. Oscillatory instability
requires growth of a nonzero-frequency mode. In these calculations the
clamped wing and the two-spring wing have different constraints. An
increased dry bending frequency does not imply an increased torsional
stability margin.

| Specimen | Solid mass (g) | Dry clamped first (Hz) | Clamped divergence, strips (m/s) | Clamped divergence, 3-D (m/s) | Mounted mass (g) | Mounted neutral, strips (m/s) | Mounted neutral, 3-D (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 2.53673 | 53.778 | 78.48 | 108.63 | 19.30195 | 8.9222 | 11.0926 |
| Harmonic cut | 1.72223 | 66.857 | 70.55 | 98.65 | 18.48744 | 8.8798 | 11.0267 |
| Stress cut | 1.72223 | 65.154 | 71.60 | 99.14 | 18.48744 | 8.8791 | 11.0258 |

The table uses ten clamped modes, the exact harmonic strip root and
an 18 × 36 [finite-wing lattice](vortex.md) with a planar 30-chord wake
and two free tips. The strip scan found no oscillatory transition below
divergence on the clamped specimens. The finite-wing search follows the
mounted pitch and plunge branch near 11 m/s and 65 rad/s. Its 3-D
divergence speeds were 16.11, 16.08 and 16.08 m/s respectively. These
absolute values depend on the assumed attached, inviscid flow. They
are unsuitable as operating limits.

The [record](studies/design-stability.json) includes two separate
sensitivity tests.

| Aerodynamic panels | Wake (chords) | Full neutral (m/s) | Harmonic cut (m/s) | Stress cut (m/s) |
| --- | ---: | ---: | ---: | ---: |
| 4 × 8 | 15 | 11.2624 | 11.1881 | 11.1870 |
| 8 × 16 | 20 | 11.1727 | 11.1032 | 11.1022 |
| 12 × 24 | 30 | 11.1283 | 11.0608 | 11.0598 |
| 18 × 36 | 30 | 11.0926 | 11.0267 | 11.0258 |

Changing the aerodynamic discretization shifts the absolute speeds
by more than the difference between full and cut wings. The difference
within a matched pair persists. At 8 × 16 panels with 6, 10, 20 and 32
elastic modes, the full wing spans 11.1722–11.1827 m/s and the stress
cut spans 11.0982–11.1074 m/s. The two cuts are too close to rank.
Clamped divergence is more sensitive. For instance, the full wing
rises from 107.55 to 113.31 m/s between 6 and 32 modes.

Rebalancing both cuts to the original mass and moments gives 11.2007
and 11.1998 m/s at 8 × 16 with ten modes. These values exceed the
corresponding 11.1727 m/s for the full assembly. Comparing the two
fixture choices is essential when attributing a change to the wing.

### Independent checks within the model

* On the smallest grid the [full discrete state map](../tools/vortex_spectrum.py)
  keeps all bound and wake circulation histories. Solving the 572-state
  eigenproblem 1% below, at and 1% above each mounted neutral speed
  yields 0, 0 and 2 growing multipliers at a threshold of $10^{-6}$ s⁻¹.
  The leading complex pole and the reduced calculation agree within
  $10^{-10}$ s⁻¹. The 566-state clamped model has no growing multipliers
  at 25%, 50%, 75% and 99% of its divergence speed, and one real growing
  mode at 101%. These are sampled checks.
* At 8 × 16 panels, release the steady 0.005° load on each mounted
  wing and integrate for 1.2 s at 98%, 100% and 102% of neutral. Fit
  pitch in the final half without using the predicted rate. All nine
  fitted rates agree with the complex poles to within $7\times10^{-6}$ s⁻¹.
  The largest discrete energy discrepancy divided by peak stored
  energy is below $7\times10^{-15}$. The stress cut decays at 10.88 m/s
  and grows at 11.32 m/s.

These tests verify the discretized linear system. Check
[unsteady viscous responses](sweep.md), flow resolution and measured
reference data before drawing physical conclusions.

### Repeat the comparison

```sh
python -m tools.design_stability --harmonic runs/recovered-geometry/harmonic \
  --stress runs/recovered-geometry/stress --out runs/stability --plot
python -m tools.design_stability --study docs/studies/design-stability.json \
  --out runs/replot-stability --plot
```

With the [ASTRA extension](../README.md#add-astra-for-physical-time-flow)
available, run the same physical cut against the moving sharp wall.

```sh
terra run cases/wing-springs-cut.json --design runs/recovered-geometry/stress \
  --out runs/cut-les
python -m tools.cut_flight --out runs/flight-inputs
```

The last command prints the pilot, estimate and comparison commands
for all three wings at 6 and 9 m/s and at 16 and 24 cells per chord.
Each real trajectory covers one second with a finite two-cycle gust.
Only after an eligible coupling rejection, repeat the generator with
`--retries` and a new input folder to prepare bounded retries. Keep the
original history for comparison. The direct cases use the sharp wall
and exclude fictitious interior fluid. In the diffuse formulation the
simple mass correction applies only to retained cells, so it misses
the additional fictitious fluid in any sealed volume that was removed.

## Free response with a moving wall and resolved flow

At 6 m/s the three specimens pass the [decay checks](sweep.md) on
both grids. At 9 m/s only the uncut wing at 24 cells per chord passes
the growth checks. This leaves no defensible direct estimate of how far
the cuts move a flutter boundary. The runs are useful for a different
question. They show how changing the internal structure affects the
vibration of the **same** spring fixture.

![Post-gust pitch fits, their method spread and the corresponding mechanical energy](figures/cut-response.png)

Each specimen has ten elastic modes in addition to pitch and plunge.
The fixture mass is held at 16.7652 g. With the solid wing it carries
19.3019 g in total. With either cut it carries 18.4874 g. The 32.11%
reduction in wing mass removes just 4.22% of the translating assembly.
No external aerodynamic surface has been removed. These are moving-wall
LES calculations with the same [ASTRA revision](https://github.com/5njtgrv9wn-svg/ASTRA/commit/deaa2c2eb865be98a785789235a877e9922ce8a6)
on both grids. The support is linear, and the streamed forces are
treated as endpoint values.

| Cells per chord | Wing | Pitch rate at 6 m/s (s⁻¹) | Frequency at 9 m/s (Hz) | Pitch rate at 9 m/s (s⁻¹) | Energy ratio at 9 m/s | Peak pitch at 9 m/s (°) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Solid | −2.011 | 14.172 | −0.735 | 0.79 | 0.257 |
| 16 | A · Vibration | −2.142 | 14.421 | −0.904 | 0.84 | 0.252 |
| 16 | B · Stress | −2.144 | 14.420 | −0.912 | 0.83 | 0.252 |
| 24 | Solid | −1.548 | 13.975 | +0.863 | 2.26 | 0.455 |
| 24 | A · Vibration | −1.580 | 14.258 | +0.776 | 1.96 | 0.411 |
| 24 | B · Stress | −1.579 | 14.257 | +0.769 | 2.01 | 0.409 |

The rate is the single-mode pitch fit from 0.30 to 1.00 s. The ratio
divides mean mechanical energy in the last quarter of that interval by
its first-quarter mean. At 9 m/s and 16 cells per chord the pitch fits
leave normalized errors of 15.5–17.4%, above the 15% limit. At 24 cells
per chord the same fits leave only 1.9–2.1%. Yet changing estimator or
window on A gives rates from −0.044 to +0.815 s⁻¹ and on B from −0.097
to +0.807 s⁻¹. The sign is unresolved. This also illustrates why the
[large peak stress difference on the clamped wing](manifold.md#does-the-result-survive-feedback-from-the-flow)
is not enough to rank the cuts for flutter.

Eleven strict runs completed. The remaining run, A at 9 m/s and 16 cells
per chord, reproduced 4,708 accepted steps and the rejected step before
using one bounded surface retry. The [record](studies/cut-response.json)
includes the rejection, pressure-density diagnostic, individual windows,
work and force checksums. To audit after running the printed commands,
or replot directly from that record, use

```sh
python -m tools.sharp_mount --levels 16 24 --speeds 6 9 \
  --specimens full harmonic stress --out runs/mounted
python -m tools.cut_response docs/studies/cut-response.json --out runs/mounted.png
```
