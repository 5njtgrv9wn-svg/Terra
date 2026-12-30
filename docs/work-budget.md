# Where the fluid does work on a wing

**At 6 m/s the two grids disagree about growth.** On the flexible spring
wing the net energy rate changes from −0.137 to +0.231 per second between
16 and 24 cells per chord. About 92% of that change comes from work by
the moment about the reference quarter chord. The same two grids also
disagree about the sign of the power for a separate prescribed pitch
case. At 32 cells per chord the prescribed power remains positive at
$U^*=6$ but falls 31% from the 24-cell value. Neither result establishes
a flutter boundary.

![Signed power from prescribed rotation at two reduced speeds above the post-gust work contributions and net energy rates](figures/work-budget.png)

This is a diagnostic added **after** observing grid sensitivity. It keeps the
[pitch comparison](pitch.md) and [spring sweep](sweep.md) criteria intact.
The [numerical record](studies/work-budget.json) gives the windows, signed
components, consistency checks and input and data file digests. Positive
work transfers energy to the structure. The top panels use dimensionless
power and the bottom panels use rates in s⁻¹.

## A prescribed angle on a rigid wing

The NACA 0015 wing has aspect ratio 2, a fixed mid-chord pivot, nominal
incidence 15°, chord Reynolds number 1,000 and a 5° sinusoidal motion.
The [preprint by Parvathgari, Sahu and Nair](https://arxiv.org/pdf/2610.02402#page=3)
defines reduced speed $U^*=U/(fc)$ and time $\tau=tU/c$. It reports
[mean power](https://arxiv.org/pdf/2610.02402#page=7) over developed periods.
We use the last three complete periods after the rise, without assuming
the transient has decayed. In this calculation an actuator sets the angle.
A positive mean fluid power can indicate excitation at that angle history.
It does not measure the amplitude attained by a free wing.

Let $q=\rho U^2/2$, $S=c\,s$ for full span $s$, $p$ the pivot fraction
and $i$ the total incidence. The aerodynamic resultant is $(D,F_y,L)$
in flow, span and upward directions. Positive pitch raises the nose.
The vector from pivot to the moving quarter chord is
$(p-1/4)c(-\cos i,0,\sin i)$. Taking the span component of its cross
product with the resultant gives

$$
\frac{M_p}{qSc} =
\underbrace{(p-1/4)\cos i\,C_L}_{\text{lift arm}}+
\underbrace{(p-1/4)\sin i\,C_D}_{\text{drag arm}}+
\underbrace{\frac{M_{1/4}}{qSc}}_{\text{quarter chord}}.
$$

Multiply each term by $d\theta/d\tau$ in radians per chord transit and
take its time average. The SI moment scale is 0.03456 N m in these runs.
Terra uses planform area times chord for moment normalization. The
preprint leaves that area implicit. Each diffuse calculation also reports
the estimated torque of co-rotating interior fluid, $I_f\ddot\theta$.
Its integral against the angular rate vanishes over a complete sinusoid.
The lift and drag terms use the raw reactions throughout.

| $U^*$ | Cells/c | Lift arm | Drag arm | Quarter chord | Total | Paper |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | +8.240 | +0.812 | −14.054 | −5.001 | −0.700 |
| 2 | 24 | +7.745 | +0.819 | −13.349 | −4.785 | −0.700 |
| 2 | 32 | +8.365 | +0.891 | −14.328 | −5.072 | −0.700 |
| 4.5 | 16 | +1.326 | +0.129 | −2.085 | −0.629 | +0.0962 |
| 6 | 16 | +0.989 | +0.070 | −1.161 | −0.102 | +1.100 |
| 6 | 24 | +1.256 | +0.039 | −0.695 | +0.600 | +1.100 |
| 6 | 32 | +1.290 | +0.057 | −0.931 | +0.416 | +1.100 |
| 10 | 16 | +0.735 | +0.030 | −0.474 | +0.292 | +0.600 |

All entries are **mean power × 1,000** for the sharp wall. Totals use
unrounded values. At $U^*=6$, changing the grid from 16 to 24 cells per
chord increases the quarter-chord contribution by 0.466 and the lift
term by 0.266. The smaller drag term changes by −0.030. From 24 to
32 cells the quarter-chord contribution becomes more negative again,
changing by −0.236. The lift and drag terms change by +0.035 and +0.017. The
last three complete periods ($42\le\tau\le60$) on the 32-cell
grid give +0.41685, +0.41607 and +0.41640. Their small spread does
not resolve the grid dependence. The mean is 38% of the target.

At $U^*=2$ all three grids predict much more damping than the
reference. At 32 cells per chord the last three complete periods
($46\le\tau\le52$) give −4.872, −4.929 and −5.415. The cycle-to-cycle
variation here exceeds the spread in the three grid means. Extending
this record would help separate residual transients from grid effects.

At $U^*=6$ and 16 cells per chord the same total is −0.080 with half the
time step, −0.100 with a larger box and **+0.226 after shifting the grid
by half a cell vertically**. The diffuse Roma and linear kernels give
+0.612 and +0.214. The Roma result ranges from +0.532 to +0.678 across
those three cycles. Agreement of adjacent periods on one grid can coexist
with large sensitivity to the wall treatment. At 16 cells per chord
the sharp wall still gives the wrong sign at $U^*=4.5$ and less than
half the reference excitation at $U^*=10$.

Two checks probe the observed change of sign at $U^*=6$.

* Shifting only the rate in the product by ±½ time step changes the
  sharp 16-, 24- and 32-cell means by at most 0.0055 in the table units.
  Direct integration of the moment against the angular increments gives
  a second quadrature check. Neither check changes the flow evolution.
* The sharp boundary removes a net interpolation mass imbalance at every
  step via the rest populations of the fluid sites cut by the wall.
  The signed pre-correction average divided by $\rho US\Delta t$ is
  +0.792%, +0.0877% and −0.0533% at 16, 24 and 32 cells per chord.
  The mean absolute fractions are 0.817%, 0.356% and 0.203%.
  All three post-correction residuals are
  below $3\times10^{-18}$ of that mass. These are boundary bookkeeping
  residuals. Whole-domain mass also changes through the open ends.
  Changing the rest population applies no immediate momentum, but the
  spatial distribution of the density correction can affect pressure
  gradients. [Sanjeevi, Zarghami and Padding, §V](https://repository.tudelft.nl/file/File_52afe789-aae3-4bb8-8362-caff946c89fe#page=10)
  found different tradeoffs for local and global corrections. A matched
  change of redistribution rule would test this mechanism. A separate
  [two-step hydrofoil check](hydro-skin.md#how-much-force-can-a-single-mass-correction-generate)
  isolates the next reaction at rest. Its result cannot quantify
  accumulated errors on a pitching wing.

## Releasing the pitch hinge

With the same 16-cell sharp wing, the neutral setting remains at 15°.
The spring acts on the change in angle from this setting. The gust-free
flow is already running at release. We integrate the raw SI moment against
the actual angular increments from **0.128 to 2.048 s**. The lift arm
contributes +0.92359 mJ, the drag arm +0.12017 mJ and the quarter-chord
moment −0.74384 mJ. The net +0.29992 mJ equals the gain in kinetic and
spring energy to rounding. This hinge has zero structural damping.

The three final complete crest-to-crest half-ranges are 1.824°, 1.917°
and 1.939°, averaging **1.893°**, consistent with the pitch summary.
The corresponding work increments are +13.33, −2.47 and +5.17 µJ.
The independent check uses the higher sample on either side of each
positive-to-negative angular rate change. Those four crests lie at
1.76028, 1.83432, 1.90992 and 1.98560 s. The half-range over the entire
second half of the released interval, **1.088–2.048 s**, is 1.968°.
These statistics have different windows. Neither reproduces the
[reported response of approximately 28°](https://arxiv.org/pdf/2610.02402#page=11)
or demonstrates a settled limit cycle.

## The flexible wing after a finite gust

Here the NACA 0012 wing has zero reference incidence, aspect ratio 2,
six elastic modes, linear pitch and plunge supports, and a diffuse wall.
The two-cycle, 12 Hz inlet pulse ends at 1/6 s. Flow over the wing
continues after the inlet has returned to its steady setting. We measure
the interval from 0.30 to 1.00 s and repeat from 0.475 to 1.00 s.
These responses in a mean flow can include residual wake forcing,
multiple modes, static offsets and transients.

For positive downward plunge $h$ and positive nose-up pitch $\theta$,
the [virtual displacements](../terra/mount.py) give generalized loads
$-L$ for $h$ and $Q_\theta=\sum_i[z_{i0}F_{xi}-(x_{i0}-pc)F_{zi}]$
for pitch. The coordinates in this sum are **reference** coordinates.
The pitch work separates into the lift arm $(p-1/4)cL$ and the remainder
about the reference quarter chord. Here $p=0.4$. The instantaneous
spatial moment reported as `CM` uses displaced coordinates about the
fixed quarter-chord datum. Translating it to the moving pivot does not
reproduce the virtual work of a linear support. At 6 m/s replacing the
generalized torque by that translated moment would change the rates at
16 and 24 cells per chord by +0.0067 and +0.0159 s⁻¹ respectively.

For each step we multiply endpoint-averaged loads by the corresponding
increments. We use raw reactions with the same effective mass as the
coupled structural solve. With mechanical energy $H=K+V$ and positive
dissipation $D_s$, define

$$
B = 2\int_{t_0}^{t_1} H\,dt,\qquad
g = \frac{H(t_1)-H(t_0)}{B}
  = \frac{W_h+W_\theta+W_\mathrm{elastic}-D_s}{B}.
$$

A pure motion with $H\propto e^{2\lambda t}$ gives $g=\lambda$ in
continuous time. In mixed motion this diagnostic measures total energy
change. The [modal growth tests](sweep.md) remain necessary.

| 6 m/s, 0.30–1.00 s | 16 cells/c | 24 cells/c | Difference |
| --- | ---: | ---: | ---: |
| Plunge | +0.4793 | +0.4977 | +0.0184 |
| Pitch from lift arm | +1.5024 | +1.5393 | +0.0369 |
| Pitch from quarter chord | −2.0017 | −1.6623 | +0.3394 |
| Elastic | +0.0191 | +0.0320 | +0.0129 |
| Structural damping | −0.1357 | −0.1752 | −0.0395 |
| **Net rate (s⁻¹)** | **−0.1366** | **+0.2315** | **+0.3681** |

All terms have units of s⁻¹. The later window gives −0.1404 and +0.2974
s⁻¹. At 9 m/s the full-window rates are +1.804 and +5.262 s⁻¹. Halving
the initial gust at 16 cells per chord gives +1.518 s⁻¹. Using one tenth
of the original gust at 24 gives +2.965 s⁻¹. The initial gust affects
the rates, and the largest 24-cell response reaches 10.69° pitch, where
the small-rotation model is questionable.

At 6 m/s the difference between endpoint body work and the Newmark
work divided by $B$ is under $1.5\times10^{-5}$ s⁻¹ on either grid after
accounting for the fluid-to-solid velocity mismatch. The mismatch term
itself is under $4.1\times10^{-7}$ s⁻¹. The mechanical balance residual
is below $2\times10^{-17}$ J across the spring cases. This tests
coupling and bookkeeping. An inaccurate aerodynamic load can still close
the mechanical balance exactly.

## What the saved surface loads can tell us

At 6 m/s the 85 snapshots in the full spring window supply an independent
estimate. The negative slope of vertical velocity against chordwise
position along the clamped root gives the instantaneous pitch rate.
Summing the nodal moment about the reference quarter chord times this
rate gives −2.003 and −1.701 s⁻¹. The differences from the full-history
values are −0.0013 and −0.0384 s⁻¹. Vertical force contributes −2.075
and −1.773 s⁻¹, while streamwise force contributes +0.072 on both grids.

In the prescribed sharp $U^*=6$ records the 25 saved frames in the final
three cycles give quarter-chord terms of −1.032, −0.646 and −0.862
in the power table units at 16, 24 and 32 cells per chord. The
differences from the full histories are +0.129, +0.049 and +0.069.
The $U^*=2$ records have just 9 or 10 frames in their windows,
below the 18-frame threshold for this secondary check. The sampling
error can exceed the net signal, so all conclusions about sign use
native histories. The JSON includes a secondary split by the reference
chord station of each loaded finite-element node, in four equal chord
intervals. Sparse frames can alias the motion and projection can spread
loads across stations. Vertical force includes both pressure and shear.
This split cannot isolate vortex work as in the
[preprint's influence-potential method](https://arxiv.org/pdf/2610.02402#page=5).

A useful next check is to replay one identical measured trajectory
on both grids. Save the quarter-chord moment, its two force components
and the correction at each wall site at **every** step. This would
separate changes in the flow response from changes in the free motion.

## Reproduction

With NumPy and Matplotlib installed, redraw the figure from the
[checked-in numerical results](studies/work-budget.json) without a solver.

```sh
python -m tools.work_budget --from-json docs/studies/work-budget.json --plot work-budget.png
```

To recompute the diagnostics from completed solver directories, retain
`case.json`, `metadata.json`, `status.json`, the full `history.csv` and
`fields.npz`. The nodal audit is available when the fields file is present.
The [tool](../tools/work_budget.py) uses no summary fields. It rejects
inconsistent units, work or time steps. Automatic discovery reports and
skips missing and unfinished runs. Explicit paths must be complete.

```sh
python -m tools.work_budget --runs runs --out work-budget.json --plot work-budget.png
python -m tools.work_budget runs/rec-rad-spring-6-16 runs/rec-rad-spring-6-24 --out spring-pair.json
python -m pytest -q tests/test_work_budget.py
```

To generate the corresponding inputs for a fresh set of runs, follow
the [ASTRA setup](../README.md) first. These commands write inputs only.

```sh
python -m tools.wing_matrix --out runs/work-springs --levels 16 24 --speeds 4 5 6 7 8 9 \
    --threads 5 --boundary radiation --collision recursive --wall diffuse
python -m tools.pitch_matrix --out runs/work-pitch --levels 16 24 32 --speeds 2 4.5 6 10 \
    --threads 5 --walls sharp
python -m tools.pitch_matrix --out runs/work-one --levels 16 --speeds 2 4.5 6 10 \
    --threads 1 --walls sharp roma linear
```

The `run` values in the numerical record specify the subset. For a name
ending in `-one` use `work-one` and remove that suffix from the **input**
filename. For example, to reproduce the released hinge in a new directory,

```sh
terra run runs/work-one/pitch-sharp-free-16.json --out runs/pitch-sharp-free-16-one
```

In `history.csv` the pitch solver logs cumulative work and damping, while
the flexible spring solver logs one increment per step. The tool subtracts
the first endpoint from the last for the hinge and sums the increments
over $(t_0,t_1]$ for the flexible wing. A partial endpoint step
in the sharp-wall mass audit contributes in proportion to its duration.
The [tests](../tests/test_work_budget.py) include a known rotating pair of
forces, a manufactured exponential growth law, a free hinge, partial
intervals and a deliberately corrupted nodal geometry.
