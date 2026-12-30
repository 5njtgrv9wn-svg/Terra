# Does vertical grid alignment create lift on a symmetric wing?

**Yes.** At 24 cells per chord, shifting a stationary sharp section by
1.67 µm across a lattice row changes its mean lift coefficient by 0.0133
at 6 m/s. The diffuse response varies much more smoothly. Both methods
produce substantial artificial stiffness. Applying just their local
translation slopes to the dry support leaves all modes decaying. Applied
to the measured motions, the spurious pitching work points in the
opposite direction to the observed difference in early energy growth at
9 m/s. These slopes alone do not explain the instability.
The [wider kernel test](marker.md) repeats the diffuse measurements over a
full cell to see how much of this bias can be suppressed.

![At three resolutions the diffuse curves vary smoothly. Sharp lift changes abruptly where one more or one fewer row lies inside the section. The moment steps have different signs.](figures/grid-phase.png)

A symmetric section at zero incidence in uniform flow has a reflection plane.
The steady inlet has no vertical component and the top and bottom of the
domain are periodic. Translating the entire section vertically maps the
continuum problem, including the start from rest, onto itself. A symmetric
solution has zero lift and zero pitching moment at **every** height. An
unstable wake can break symmetry in a perturbed calculation. Reversing
an offset, measuring drift and inspecting time fluctuations help distinguish
a repeatable lattice bias from a fluctuating signal.

## Design of this diagnostic

The [free spring study](sweep.md) motivated this check. We set the offset
matrix and measurement windows before the production controls, after
inspecting the free responses and timing four short startup pilots.
The controls keep the 80 mm chord, trimmed NACA 0012 polygon, 12 chordwise
by four through-thickness elements, fluid, speed, ramp and grid scales of
that study. Air density is 1.2 kg/m³ and kinematic viscosity is
1.5 × 10⁻⁵ m²/s. Speeds of 6 and 9 m/s give chord Reynolds numbers of
32,000 and 48,000. Only one periodic span cell remains, with no end faces.
This removes the tips, structural motion and tip vortices. There is no gust.

Use the recursive D3Q19 collision operator, Smagorinsky coefficient 0.16,
radiation outlet, lattice speed 0.06, 1.5 chords upstream, 3.5 downstream
and three chords of vertical period. The inlet reaches its final value at
40 ms. Compare the Roma marker kernel with four projection passes against
the interpolated sharp surface. The **static** wall never changes occupancy
within a calculation. No release, refill or coupling iteration can cause
differences in this control.

Let $n=c/\Delta x$ and $\delta$ denote **upward** body translation in
grid cells. In Terra the body stays fixed and the lattice origin moves,
so the input is `offset_dx = -δ`. The 84 base cases cover both methods,
both speeds, $n=16,24,32$ and $\delta=0,\pm0.005,\pm0.015,\pm0.030$.
For the sharp method, sample both signs at distances 0.00025 cell before
and after each predicted row change within this range. There are 32 such
additional runs. The prediction uses straight interpolation on the actual
polygon at integer $x/\Delta x$. A row changes when the local half-thickness
in cells reaches a half-integer after translation. Exactly coincident
points are excluded.

Each run lasts 24 chord transit times. Measure the last six and repeat
on the preceding six. Check the clock, static occupancy, force units and
moment arm independently from saved nodal forces. With $q=\rho U^2/2$,
$S=c\Delta x$ in the section and $S=c\,s$ for a finite span $s$,

$$
C_L=F_z/(qS),\qquad
C_{M,a}=\sum_i [z_i F_{x,i}-(x_i-ac) F_{z,i}]/(qSc).
$$

Positive moment raises the nose. The support at $a=0.40$ requires
$C_{M,0.40}=C_{M,0.25}+0.15 C_L$. Use the odd part of the lift and moment
and the even part of drag in the paired comparisons.

## Measured changes at a sharp row crossing

The table gives the change from just below to just above each positive
threshold. The total separation is 0.0005 cell. Each entry pairs positive
and negative offsets. The figure shows the larger temporal standard
deviation of each pair. At 16 cells per chord most of the quarter-chord
moment change cancels when transferred to the support.

| Cells/chord | Speed (m/s) | Column x/c | Threshold (cells) | Change in sites | Δ lift coefficient | Δ moment at 25% | Δ moment at 40% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 6 | 0.7500 | 0.01016 | +1 | +0.011050 | −0.001650 | +0.000008 |
| 16 | 9 | 0.7500 | 0.01016 | +1 | +0.011119 | −0.001662 | +0.000006 |
| 24 | 6 | 0.8333 | 0.01143 | −1 | +0.013330 | −0.002511 | −0.000511 |
| 24 | 9 | 0.8333 | 0.01143 | −1 | +0.013477 | −0.002540 | −0.000518 |
| 32 | 6 | 0.5625 | 0.01695 | −1 | +0.003584 | −0.000163 | +0.000375 |
| 32 | 6 | 0.8750 | 0.02330 | −1 | +0.009664 | −0.002055 | −0.000605 |
| 32 | 9 | 0.5625 | 0.01695 | −1 | +0.003651 | −0.000172 | +0.000376 |
| 32 | 9 | 0.8750 | 0.02330 | −1 | +0.009811 | −0.002088 | −0.000617 |

Changing to the preceding window moves these lift changes by at most
$2.85\times10^{-5}$ and support moment changes by $4.54\times10^{-7}$.
Across all 116 controls the largest reflection defect in the mean
coefficients is $1.83\times10^{-10}$, and the centered lift and moment
remain below $7\times10^{-11}$. All 1,044 saved nodal load frames passed
the independent checks. The largest sampled lattice Mach number was
0.1412 and the largest sampled density departure was 10.06%. The symmetry
test applies to these weakly compressible equations as well. It does not
establish accurate boundary-layer resolution.

## Why a fixed offset matters

The [marker transfer](https://github.com/5njtgrv9wn-svg/ASTRA/blob/deaa2c2eb865be98a785789235a877e9922ce8a6/les/flow.cpp#L236-L269)
uses velocity interpolation $J$ and transpose spreading. At constant
density the response to a marker impulse involves $JJ^\mathsf{T}$.
Conserving total force and first moment does not make this matrix
independent of lattice position. For example, the [one-dimensional Roma
weights](https://github.com/5njtgrv9wn-svg/ASTRA/blob/deaa2c2eb865be98a785789235a877e9922ce8a6/les/flow.cpp#L52-L70)
are $(1/6,2/3,1/6)$ on a grid point and $(1/2,1/2)$ half a cell away.
Both have squared norm $1/2$. Yet two markers exactly one cell apart
have overlap $2/9$ in the first arrangement and $1/4$ in the second.
[Bao, Kaye and Peskin, equations 1.2–1.3](https://yuanxunbao.github.io/papers/IBkernels-jcp.pdf#page=2)
explain this distinction between self-coupling and pairwise translation
invariance. The example illustrates a possible source of sensitivity.
It does not predict the force after flow evolution.

For a [sharp cut](https://github.com/5njtgrv9wn-svg/ASTRA/blob/deaa2c2eb865be98a785789235a877e9922ce8a6/les/surface.h#L256-L293),
a row crossing changes the set of active fluid sites. A site close to
the wall still participates in streaming and collision. Once covered,
the adjacent fluid site receives an interpolated reflection instead.
At a steady fixed point the temporal blend of the previous reflection
and the spatial rule reduces exactly to the spatial rule. Changing
only the temporal blend cannot remove a steady offset bias. Near a
row change, compare the paired solutions on either side before inferring
a smooth slope or blaming a moving-wall impulse.

## Scale against the 3-D motion

For each force coefficient $C$ evaluate
$k_C(d)=[\overline C(+d)-\overline C(-d)]/(2d)$, in inverse cells.
Use the inner pair $d=0.005$ for a local secant, repeat on the previous
window and compare with both wider pairs. When a row changes in between,
the wider secant mixes a jump and a smooth response. A finite difference
across that jump is **not** a local derivative.

Use the actual free responses on $0.24<t\leq0.40$ s. This common early
window follows the two-cycle gust and precedes the largest rotations.
The 32-cell pair was available only at 9 m/s. Its prefix was already
complete when the analysis began, before the one-second run finished.
Define a hypothetical instantaneous force and moment from the **uniform
plunge only**. Positive $h$ is down, so $\delta=-h/\Delta x$,
$L_b=qS k_L\delta$ and $M_b=qSc k_{M,0.40}\delta$. Use the measured
trajectory and the endpoints of each interval to evaluate

$$
g_b=\frac{\sum_i[-\langle L_b\rangle_i\Delta h_i
                     +\langle M_b\rangle_i\Delta\theta_i]}
                {2\int E\,dt}.
$$

Angle is in radians, angle brackets denote the two-endpoint mean, and
$E$ is the recorded sum of kinetic and elastic energy, using the effective
inertia from each coupled solve. The lift term is a
boundary term proportional to $h_1^2-h_0^2$. Over a closed cycle only the
moment can contribute through the phase between heave and pitch. Compare
with the measured mechanical energy change divided by the same denominator.
The extrapolation assumes a 2-D coefficient across the entire span, zero
delay and unchanged motion. It omits local height changes from pitch and
bending. It is a sensitivity scale for one proposed mechanism. It cannot
correct a trajectory or establish a flutter speed.

Two additional checks quantify the limits of this projection. They were
added after early fixed-section results appeared.

* The apparent change in plunge stiffness is
  $-qS k_L/\Delta x$ in N/m. Divide by the specified physical spring
  stiffness $m(2\pi\,6.4\ \mathrm{Hz})^2$, using the **dry** fixture mass.
  For a partial orbit the moment work contains an endpoint term too.
  Using $-h\,d\theta=(\theta\,dh-h\,d\theta)/2-d(h\theta)/2$ separates
  the antisymmetric contribution. Its value equals the pitch work on
  a closed orbit.
* At each chord column $i$, predict the vertical shift in cells from
  the root coordinates alone as $-h/\Delta x-(i-0.4n)\theta$. Count the
  covered sites on the resulting vertical intervals, multiply by the
  number of span sites and compare with the measured moving occupancy.
  This approximation omits deformation and horizontal motion. A count
  comparison cannot identify which individual sites changed.

### How large is this effect on the observed motion?

The two slopes are per cell at the inner pair. All rates are in s⁻¹.
The observed column is the change of mechanical energy over this short
interval divided by $2\int E\,dt$. The next columns are hypothetical work
rates from the measured static slopes on the same orbit. The final
column removes the moment endpoint term. It is part of the moment rate.

| Speed (m/s) | Cells/chord | Wall | Lift slope | Moment slope | Observed | Lift term | Moment term | Antisymmetric part |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 16 | Diffuse | −0.1981 | +0.03756 | −0.647 | +0.058 | −0.299 | −0.212 |
| 6 | 16 | Sharp | −0.0782 | −0.03501 | −2.306 | +0.263 | +0.448 | +0.320 |
| 6 | 24 | Diffuse | −0.0935 | +0.02149 | −0.096 | +0.036 | −0.354 | −0.247 |
| 6 | 24 | Sharp | −0.1429 | −0.02453 | −0.053 | −0.107 | +0.639 | +0.445 |
| 9 | 16 | Diffuse | −0.1972 | +0.03779 | +0.931 | −0.069 | −1.012 | −1.016 |
| 9 | 16 | Sharp | −0.0791 | −0.03498 | +0.433 | −0.197 | +0.576 | +0.529 |
| 9 | 24 | Diffuse | −0.0929 | +0.02171 | +3.213 | −0.193 | −1.303 | −1.161 |
| 9 | 24 | Sharp | −0.1450 | −0.02448 | −1.067 | −0.007 | +1.325 | +1.398 |
| 9 | 32 | Diffuse | −0.0595 | +0.01105 | +3.611 | −0.033 | −0.631 | −0.689 |
| 9 | 32 | Sharp | −0.1444 | −0.01450 | −2.371 | −0.030 | +0.900 | +0.898 |

At 9 m/s and 24 cells per chord the observed diffuse minus sharp rate
is +4.28 s⁻¹. The hypothetical pitch contribution to that difference is
−2.63 s⁻¹. All three grids give this sign disagreement. Removing the
endpoint term or using the preceding static window leaves it intact.
These 0.16 s energy changes do not replace the longer
[post-gust fits](sweep.md). In particular the early sharp energy loss at
9 m/s and 24 cells per chord precedes growth later in the record.

The inner lift and moment secants move by up to 4.22% and 1.48% between
windows. With markers, changing the offset magnitude up to 0.030 cell
changes them by at most 1.69% and 1.27%. At 32 cells per chord and
6 m/s the diffuse lift standard deviation reaches 0.00083 at that
offset, nearly half its mean magnitude. Sharp results spanning a row
change cannot be treated as smooth. At 24 cells per chord and 9 m/s,
for example, the three sharp moment secants give projected rates from
+1.33 to +3.15 s⁻¹. The indicated spreads describe sensitivity, without
assuming independent samples.

The actual support spends 19–90% of this interval outside the inner
pair. At 9 m/s and 32 cells per chord even the sharp case changes its
occupied site count for 59% of the interval although pure plunge peaks
at just 0.0115 cell, below both thresholds. Including the root pitch in
the geometry count predicts the changes to a mean absolute error of
0.044 spanwise rows. For that case the static change in lift at $x/c=0.875$
is 0.00981, four times the measured 3-D RMS lift coefficient of 0.00242.
This comparison establishes a potentially important bias. It cannot
assign a 2-D static change to a particular moving 3-D force sample.

## Can the slopes destabilize the dry support by themselves?

This additional calculation was designed after observing the first fixed
results. Starting from the [saved modes and spring geometry](sweep.md),
project the physical Hex8 mass onto the six elastic modes and two rigid
fields. Here the plunge coordinate is in metres. Restore the specified
total dry inertia in the rigid block and retain all rigid–elastic cross
terms. The stored modes diagonalize elastic stiffness with entries
$(2\pi f_j)^2$ in their original normalization. For markers, this
normalization used the mass after subtracting interior air. Restoring the
physical mass then makes the elastic block of $M$ different from identity.
Check **all eight** dry frequencies against the archived values.

Add only the static force and moment induced by plunge, as resultants at
the support. In the order $(h,\theta,\ldots)$ the sole nonzero column is

$$
\Delta K_{:,1}=\frac{qS}{\Delta x}
\begin{bmatrix}-k_L&c k_{M,0.40}&0&\ldots&0\end{bmatrix}^{\mathsf T}.
$$

Compute the roots of
$\det(s^2M+sC+K+\Delta K)=0$ with and without this nonsymmetric
addition. Keep the original structural damping, including the elastic
Rayleigh term. Repeat with slopes from the previous static window. This
tests whether the local slopes alone destabilize the dry assembly.
It deliberately removes the physical aerodynamic mass, damping and
stiffness as well as distributed elastic forcing. The resulting rates do
not predict how the same perturbation interacts with unsteady lift on an
already moving wing.

All eight dry frequencies agree to within $1.1\times10^{-12}$ Hz.
The damped plunge-like and pitch-like frequencies without this addition
are 6.372 and 16.387 Hz. Across the ten cases, the local lift slopes
increase the apparent plunge stiffness by **14–115%**. The low frequencies
become 6.76–9.19 Hz and 16.24–16.66 Hz. For either static window, the
largest real part among the sixteen poles for each case remains between
−0.080 and −0.077 s⁻¹. At 6 m/s and 24 cells per chord the computed
pitch-like frequencies differ by 0.168 Hz, similar in magnitude to the
0.166 Hz separation in the free fits. The absolute frequencies differ
and this dry calculation cannot establish causation.

For a follow-up, replay one small measured pitch and plunge trajectory
at several matched lattice heights. Verify that both the static row
changes and the **phase of the moving moment** decrease under refinement
before interpreting the onset of flutter. A time filter applied to the
force alone would leave the fixed-position bias untested.

## Reproduce

The [numerical report](studies/grid-phase.json) includes all paired
measurements, input-independent solver file hashes, fixed history digests
and the exact free-history prefix digests. Rebuild the figure from that
file with NumPy and Matplotlib, without running Terra or ASTRA.

~~~sh
python -m tools.grid_phase_plot docs/studies/grid-phase.json --out grid-phase.png
~~~

The fixed controls used one frozen Terra tree at revision `98c1da3`
and one [ASTRA revision](https://github.com/5njtgrv9wn-svg/ASTRA/tree/deaa2c2eb865be98a785789235a877e9922ce8a6/les).
For this non-channel boundary, the [streaming operator](https://github.com/5njtgrv9wn-svg/ASTRA/blob/deaa2c2eb865be98a785789235a877e9922ce8a6/les/flow.cpp#L158-L179)
and the [transverse outlet stencil](https://github.com/5njtgrv9wn-svg/ASTRA/blob/deaa2c2eb865be98a785789235a877e9922ce8a6/les/radiation.h#L48-L60)
wrap in $z$. The free sharp records share this binary. The free diffuse
records use a separate, earlier ASTRA build. The static null test compares
both methods in the same executable.

Build ASTRA LES and add its `les` directory to `PYTHONPATH`.
From the Terra root with the package installed, use fresh directories for
each input batch. An optional `--batch pilot` creates four 512-step
startup inputs for timing only.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/grid-phase
for batch in main edges
do
  python -m tools.grid_phase inputs --batch "$batch" --out "$out/$batch-inputs"
  for input in "$out/$batch-inputs/"*.json
  do
    name=$(basename "$input" .json)
    python -m terra run "$input" --out "$out/results/$name"
  done
done
python -m tools.grid_phase audit --runs "$out/results" \
  --out "$out/fixed.json" --plot "$out/fixed.png"
~~~

To add the optional 3-D work scales, repeat the audit with
`--moving runs` and the [free spring records](sweep.md).
Use the original naming for 16 and 24 cells per chord. At 32 cells per
chord, generate the 9 m/s inputs with one thread and append
`-one` to both directory names. The audit reads only the prefix through
0.40 s and checks the original settings, SI force and pitch-work signs,
step sequence, convergence and energy increment. A missing or incomplete
prefix stops the comparison. The section-only audit remains available.
