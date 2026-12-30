# Separating surface geometry from grid placement on the hydrofoil

The [submerged foil study](hydrofoil.md) obtained a plausible first
displacement at 24 cells per nominal chord while the rigid wing still
generated too little lift and too much drag. This follow-up changes the
**fluid surface** and its **position relative to the grid** separately.
It keeps the structural mesh and the original comparison criteria.

**All four 24/c runs passed the motion checks and missed both rigid
load targets.** Moving the grid by a quarter cell each way gave a
range of 8.32 µm in the first peak, 20.2% of the original height. The
frequency from crest spacing changed by just 0.31% across those same
three placements. The height of the first oscillation is much more
sensitive to grid placement than its period.

![Hydrofoil lift, drag, first vertical peak and timing on four matched grids](figures/hydro-skin.png)

| Control at 24/c | First peak (µm) | Time (ms) | Frequency from crests (Hz) | Static fluid load alone (µm) |
|---|---:|---:|---:|---:|
| Original | 41.25 | 9.258 | 55.78 | 40.25 |
| Refined surface | 40.66 | 9.306 | 55.12 | 39.31 |
| −¼ cell | 34.58 | 9.305 | 55.93 | 36.65 |
| +¼ cell | 42.90 | 9.278 | 55.76 | 41.06 |

The [original bands](hydrofoil.md#protocol-set-before-the-first-solve)
were 32–48 µm, 6.4–9.6 ms and 54–66 Hz, plus a dominant Fourier
bin between 50 and 70 Hz. The four 50 ms releases all gave a 60 Hz
bin and only two complete crest intervals. The last column projects
the fluid force at release onto the dry modes with no weight.
The actual release includes submerged weight in every case.
[Detailed motion, force and verification data](studies/hydro-skin.json)

## Rigid lift and drag

Resolve the mean force along the normal to the chord and along the chord
from nose to tail. For positive lift up and positive drag downstream,

$$
C_n=C_L\cos(15^\circ)+C_D\sin(15^\circ),
\qquad
C_a=C_D\cos(15^\circ)-C_L\sin(15^\circ).
$$

| Rigid hold from 1 to 2 s | $C_L$ | $C_D$ | $C_n$ | $C_a$ | Lift/drag |
|---|---:|---:|---:|---:|---:|
| Paper, approximate | 0.45–0.50 | 0.20 | 0.486–0.535 | 0.064–0.077 | 2.25–2.50 |
| 16/c | 0.3872 | 0.2727 | 0.4446 | 0.1632 | 1.420 |
| 24/c | 0.3117 | 0.2526 | 0.3665 | 0.1633 | 1.234 |
| 24/c, refined | 0.3025 | 0.2551 | 0.3582 | 0.1681 | 1.186 |
| 24/c, −¼ cell | 0.2889 | 0.2447 | 0.3424 | 0.1616 | 1.181 |
| 24/c, +¼ cell | 0.3120 | 0.2620 | 0.3691 | 0.1723 | 1.191 |

The three grid placements span 7.4% of the original lift coefficient
and 6.9% of its drag coefficient. Every mean remains below the 0.45
lift threshold and above the 0.22 drag ceiling. The positive shift
changes lift by less than 0.1% while raising drag by 3.7%. The negative
shift reduces both. Choosing a favorable alignment cannot establish
grid convergence.

Refining the triangles alone reduces lift by 3.0% and raises drag by
1.0%. In each of the four paired quarter-second windows the lift
coefficient falls by 0.00764 to 0.01131 and the drag coefficient rises
by 0.00202 to 0.00298. The windows share a single trajectory per
surface. They reveal drift and cannot serve as independent replications.

Between 16 and 24 cells per chord almost the entire change in resultant
comes from the normal component. The chordwise coefficient stays more
than twice the reference estimate. A different reference area or speed
rescales both coefficients together and cannot repair the ratio.
The reference is the [numerical solution of Salmon and Chatellier,
Section 4.1 and Fig. 8](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=7).
It used a body-fitted delayed detached-eddy model. The [author's tutorial
geometry](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/dat2gmsh.py#L18-L116)
specifies a rounded tail starting at 89% of the nominal chord. Its
reconstructed 72.76 mm chord gives Reynolds number 72,762 in the
specified water. The comparison keeps the nominal 80 mm, Reynolds
number 80,000 and reference area 0.0112 m².

**Pressure units matter.** [Fig. 14](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=12)
labels the initial contour in Pa, with values of order one. The author's
[tutorial pressure field](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/0/p#L17)
has dimensions m²/s². [OpenFOAM's incompressible pressure convention](https://doc.openfoam.com/2306/tools/processing/solvers/algorithm-kinematic-pressure/)
uses pressure divided by reference density. The tutorial suggests a
possible unit ambiguity in the figure. It does not establish how the
authors postprocessed their production run. Terra pressure is in Pa,
and its force coefficients use dynamic loads. Submerged weight enters
the released structural equation separately. Neither density nor
buoyancy is applied again to the coefficients.

At the final rigid instant, the first quarter of the reconstructed
chord carries 0.249 of the total 0.326 lift coefficient and 0.159 of
0.256 drag coefficient at 24/c. These are reactions on structural
nodes, grouped by chord station. A finite-element node receives loads
from adjacent faces. The grouping combines pressure and shear. The
leading-edge radius from the square-root
term in the thickness law spans about 0.60 lattice spacings. The round
tail radius spans about 0.47. The solid's longest projected chord panel
spans 2.39 spacings. Representing the curved wall more accurately cannot
resolve a thin boundary layer by itself.
The [reference fluid grid, §3.2.1](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=5)
had 0.5 mm spacing near the foil, 0.25 mm at the tail and 17 wall-normal
layers targeting a first-cell $y^+$ near one. At 24/c the Cartesian
lattice pitch is 3.33 mm in all directions.

## Matched controls

This plan was selected after the original runs and before the new
comparisons. Every case uses the same 16 × 24 × 4 enhanced-strain solid,
eight modes, mirrored clamp, 181 × 138 × 69 flow grid, 1 m/s nominal
speed, 33⅓ µs time step, 80 ms inflow ramp, 2 s rigid hold, 50 ms
release including submerged weight and a 50 ms paired rigid continuation.
A sharp immersed wall excludes interior fluid. The radiation outlet and
periodic vertical direction omit tunnel-wall boundary layers.

| Input stem | Chord panels per side | Tip intervals | Vertical grid offset |
|---|---:|---:|---:|
| `moving-24` | 16 | 4 | 0 |
| `moving-24-skin` | 96 | 16 | 0 |
| `moving-24-minus` | 16 | 4 | −¼ cell |
| `moving-24-plus` | 16 | 4 | +¼ cell |
| `moving-24-skin-minus` | 96 | 16 | −¼ cell |
| `moving-24-skin-plus` | 96 | 16 | +¼ cell |

The first four cases were run. The last two are optional inputs only,
so the interaction between a finer surface and a shifted lattice
remains untested. A positive offset raises the origin of the lattice
by 0.833 mm. The physical foil and clamp stay fixed. Periodic vertical
boundaries allow this operation without changing wall clearance. The
nearest-site velocity and pressure probes can move by a grid interval.
The lateral reflection and the number of actual specimens remain fixed.
The original 16/c grid puts zero height between two planes because it
has 46 vertical sites. The 24/c grid has 69 sites and a plane at zero.
An unshifted resolution comparison therefore changes lattice alignment.

Compare both signed shifts to the unshifted case, then repeat at equal
offset with the refined surface if both runs exist. Keep the full spread
in lift, drag, the normal and chordwise coefficients, release timing and
first displacement. Compare the rigid means over $1<t\le2$ s and show
each quarter second separately to check for drift. Retain the
[original frequency and amplitude criteria](hydrofoil.md#protocol-set-before-the-first-solve).
Do not choose the offset or surface by its agreement with the target.

For the released wing compare the lift and drag histories with the
paired rigid continuation from the same checkpoint. Report the rms
difference and the median and largest absolute **changes** in that
difference at steps with and without occupancy events. An event means
that at least one fluid site becomes solid or one solid site becomes
fluid. Count a swap even when the net number of solid sites stays
constant. Include the first release step, with zero difference at the
checkpoint. This separates the time steps for inspection without
discarding samples. The motion itself affects both the events and
the forces, so a larger change during an event cannot establish its cause.

The geometric check measures the Euclidean distance of the nearest
lattice point to the undeformed straight section, including the two
short end caps. There are two points within 40 µm in each of the first
four controls. The minimum distances are 1.59, 9.66, 7.16 and 11.66 µm
in table order. Distance alone cannot predict a crossing. The surface
may move tangentially or away from a particular site.

## Release and wall checks

Let $D_i$ be the released lift coefficient minus the synchronized rigid
coefficient at time step $i$, with $D_0=0$. RMS includes the mean. The
last two columns are maxima of $|D_i-D_{i-1}|$ on steps with and
without a change of occupancy. A dash indicates no such step.

| Control | Changed steps out of 1,500 | RMS of $D$ | Max with change | Max without change |
|---|---:|---:|---:|---:|
| Original | 0 | 0.0590 | — | 0.01483 |
| Refined surface | 129 | 0.0657 | 0.00555 | 0.01409 |
| −¼ cell | 56 | 0.0488 | 0.00245 | 0.01280 |
| +¼ cell | 101 | 0.0619 | 0.00461 | 0.01677 |

In all four cases the largest lift increment occurs at step 3 or 4,
with no occupancy change on that step. There is no evidence here that
site crossings drive the largest jump. Effects on later steps remain
possible.

As a separate diagnostic, the 50–70 Hz band carries less than 0.40%
of rigid lift variance and less than 0.17% of the sampled rigid wake
velocity variance in every case. It carries 71.6–75.2% of the variance
of $D$ in the release. These are demeaned, unpadded Fourier estimates.
The one-second rigid window resolves 1 Hz bins. The short release has
one bin in the band. The strong response after freeing the structure
is consistent with a release transient. These records cannot establish
sustained synchronization or flutter.

All 6,000 coupled steps met the fixed-point tolerance with no fallback
links. The largest absolute structural energy residual was below
$1.03\times10^{-15}$ J. Across saved frames the displaced volume of
the reconstructed fluid skin matched the accepted wall record to
within $1.6\times10^{-13}$ relative. The [raw diagnostics](studies/hydro-skin.json)
include input, release, history, mode and field digests.

## How the fluid surface follows the structure

`skin_panels=0` uses the unchanged structural surface. A positive
`skin_panels` at least equal to the solid chord count creates a separate
sharp triangulation. It samples the same analytical section, trims and
tip law, retaining the span stations and at least 16 polar intervals on
the rounded end. Per foil, the 96-panel representation changes the vertex
count from 1,045 to 7,025 and triangles from 2,048 to 13,824. Enclosed
volume rises from 92.2471 to 92.9415 cm³, about 0.75%. This is a change
to the fluid geometry only. Structural inertia, weight, stiffness,
modal basis and displacement gauges keep their original geometry.

At each wall vertex start with bilinear interpolation between the two
adjacent chord stations and polar angles. This reproduces the chord
coordinate, but misses some curvature. Denote the resulting error in
the normal coordinate by $e_n$ and the two local half thicknesses in
metres by $b_0,b_1$. For station $i$, add
$e_n b_i/[2(b_0^2+b_1^2)]$ to the top weight and subtract the same
amount at the bottom. Correct the span coordinate with opposite weights
on the current and preceding span stations at equal normal coordinates.
At the clamp all contributing nodes lie on the clamp. The resulting
sparse matrix $H$ reproduces constants and the reference positions
exactly to roundoff. Some weights are negative. The largest absolute
row sum for the refined control is 1.284.

For structural positions $X+u$ and velocity $v$, the wall receives
$H(X+u)$ and $Hv$. It returns **integrated** reactions as $H^T f$.
This conserves the total force, moment on the displaced geometry and
virtual work $f^T H\delta u$. Reflected forces are first folded by the
transpose of the reflection and divided by the number of specimens.
Each archive stores the reconstructed surface for one foil and its
CSR map. The [tests](../tests/test_hydro_skin.py) check a separately
generated reference shape, arbitrary affine motion, random deformations
and forces, the mirrored clamp, oriented edges, volume and viewer sections.

## Which loads move the leading edge?

As a static diagnostic apply a unit vertical force to the leading-edge
gauge at the straight rim. Split it equally over the two gauge nodes.
If $g$ is that load vector, $\phi_j$ a mass-normalized dry mode and
$\omega_j$ its angular frequency, the resulting displacement field is

$$
b=\sum_{j=1}^{8}\phi_j\frac{\phi_j^Tg}{\omega_j^2}.
$$

Reciprocity gives the static gauge displacement from a load $F$ as
$b^TF$. Each term in the sum has a sign. Grouping by structural
chord or span coordinates shows where **an applied force** has
leverage on this displacement. The last span quarter includes the
rounded tip. A region with little surface load can still transmit
substantial stress to the clamp.

At release in the original 24/c case, the last rigid load alone gives
40.25 µm in this calculation. The first chord quarter contributes
29.55 µm. The outer span quarter contributes 24.11 µm. These are
separate partitions of the same total and overlap. Submerged weight
gives −17.75 µm, leaving a static sum of 22.50 µm. The first dynamic
peak was 41.25 µm. The static projection holds the fluid load fixed
and leaves fluid inertia out of the calculation.

On refining the skin the static fluid contribution drops by 0.94 µm.
Most of that change is associated with the second chord quarter, whose
contribution falls from 5.58 to 4.69 µm. The shift from −¼ to +¼ cell
changes the total static fluid contribution by 4.41 µm. Twice this
change is 8.82 µm, close to the observed difference of 8.32 µm in
first peaks. Doubling a static response gives the first peak
scale of an undamped single oscillator under a step load. Here the
fluid load continues to evolve and eight modes contribute.

## How much force can a single mass correction generate?

The [ASTRA build used here](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22166150cd4029fed55b7567861c482723a48e3a/les)
balances an interpolation mass error at exterior cut sites. Mass
added to the zero-velocity population carries zero momentum at that
instant. The [collision](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/lattice.h#L97-L160)
relaxes the trace at unit rate. In uniform water at rest an isolated
addition of density $\delta\rho$ changes the outgoing populations
at that site by $w_d\delta\rho$ in direction $d$, with D3Q19
weights $1/18$ and $1/36$ for axial and diagonal links.

Consider only the **next** wall reaction. The
[stationary reflection rule](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/surface.h#L249-L325)
uses [Bouzidi et al. spatial interpolation](https://doi.org/10.1063/1.1399290)
and averages the new and previous reflections, adapting
[Zhao and Yong, Eq. 13](https://arxiv.org/pdf/1712.08288#page=7).
The old reflection has no perturbation. At most cut links the
outgoing plus reflected perturbation is therefore
$1.5w_d\delta\rho$. This uniform part cancels over the closed pair
by opposite directions, including in the total moment. A short cut
with wall fraction $q_d<1/2$ and a second donor outside the corrected
sites has instead $(1+q_d)w_d\delta\rho$. No cut needs the fallback
rule here.

Write $C_p=\delta p/(500\,\mathrm{Pa})$ and $S=0.08\times0.14$ m².
Use $d$ pointing from a fluid site toward the wall, in lattice units.
For the two mirrored foils the resulting gain is

$$
\frac{(\delta C_D,\delta C_L)}{C_p}
=-\frac{3\Delta x^2}{2S}\sum_{\rm short,\ uncorrected\ donor}
 (1/2-q_d)w_d(d_x,d_z).
$$

For the pitch gain take the cross product at the intersection and
use the span axis through $(0.020,0,0)$ m, scaling moment with the
nominal chord. The [independent calculation](../tools/hydro_impulse.py)
reconstructs all directed links from triangle intersections, checks
the counts and verifies cancellation against the unreduced sum.

| Cells/c and control | All links | Short with uncorrected donor | $\delta C_D/C_p$ | $\delta C_L/C_p$ | $\delta C_{M_y}/C_p$ |
|---|---:|---:|---:|---:|---:|
| 8 | 2,416 | 882 | −0.00388 | +0.01539 | −0.00356 |
| 16 | 9,744 | 3,022 | −0.00829 | +0.02960 | +0.00495 |
| 24 | 22,396 | 5,648 | −0.00859 | −0.01441 | +0.00294 |
| 24, refined | 22,426 | 5,250 | −0.00703 | −0.01057 | +0.00309 |
| 24, −¼ cell | 22,406 | 4,684 | −0.00359 | −0.00931 | +0.00378 |
| 24, +¼ cell | 22,038 | 8,108 | −0.00579 | +0.01165 | +0.01009 |

The optional native check creates a fresh quiescent periodic box with
integer-cell cropping, preserving at least five cells of clearance.
For each sign of a 50 Pa increment it stages a **temporary** rest
population perturbation. This population does not stream, so it first
enters the collision at the correction location. The first step gave
zero reaction and velocity with maximum pressure discrepancy below
$4.2\times10^{-10}$ Pa. On the second step the maximum absolute gain
discrepancy across the six geometries and three components was below
$1.8\times10^{-10}$. Existing files are read only. The temporary copies
are deleted with their scratch directory. The
[numerical record](studies/hydro-impulse.json) includes both checks.

For perspective, the final rigid correction corresponds to −46.22 Pa
at 16/c and −82.45 Pa at 24/c. Applying each once **at rest** would
change lift coefficient by −0.00274 and +0.00238 and drag coefficient
by +0.00077 and +0.00142 respectively. These immediate terms are
small and predict the opposite direction of change in lift from the
observed grid trend. Repeated corrections in a moving flow can alter
the pressure and wake over many steps. This two-step test gives no
bound on such accumulated effects. The reported loads retain the
entire simulated response.

At 24/c the grid placement also changes how much mass needs correcting.
The table gives the combined solid-site count for the mirrored pair,
the ratio of the corresponding whole-cell volume to the triangle volume
and the pressure increment from the correction at the final rigid step.
The last column multiplies the geometric lift gain by that pressure
increment divided by 500 Pa.

| Control | Solid sites | Volume ratio | Rest increment (Pa) | One-step $\delta C_L$ at rest |
|---|---:|---:|---:|---:|
| Original | 4,982 | 1.0001 | −82.45 | +0.00238 |
| Refined surface | 5,092 | 1.0146 | −74.43 | +0.00157 |
| −¼ cell | 5,070 | 1.0178 | −84.88 | +0.00158 |
| +¼ cell | 4,738 | 0.9511 | +10.73 | +0.00025 |

Both the correction and the geometric lift gain reverse sign between
the shifted cases. Their product stays positive. The change in that
product from −¼ to +¼ cell is −0.00133, whereas the measured change
in the one-second mean lift is +0.02309. The instantaneous effect at
rest does not account for the direction or size of the observed spread.

## Generate, time and check the runs

Use the [ASTRA setup](hydrofoil.md#reproducing-the-comparison). All four
production cases here used the same [ASTRA 2216615
library](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22166150cd4029fed55b7567861c482723a48e3a/les).
The archived original used five threads. The new runs each used one.
The [generator](../tools/hydrofoil.py) sets the worker counts separately
via `--threads` and `--skin-threads`. The following example writes inputs
and runs a timing pilot for the refined surface.

```sh
python -m tools.hydrofoil generate --out runs/skin-inputs --threads 5
terra run runs/skin-inputs/pilot-moving-24-skin.json --out runs/hydro-pilot-moving-24-skin
terra estimate runs/skin-inputs/moving-24-skin.json --pilot runs/hydro-pilot-moving-24-skin
python -m tools.hydro_skin runs/hydro-pilot-moving-24-skin --out runs/pilot-check.json
```

Pilots include only 200 preparation steps with an 80-step ramp, 16
coupled steps and 16 matched rigid steps. These runs test the transfer,
coupling and cost. **They do not yield scientific comparisons.** The
full 24/c calculation requires 60,000 rigid steps, 1,500 coupled steps
and 1,500 matched rigid steps. Run the following in a clean output
directory. Skip the first line if retaining the original 24/c baseline.

```sh
terra run runs/skin-inputs/moving-24.json --out runs/hydro-moving-24
terra run runs/skin-inputs/moving-24-skin.json --out runs/hydro-moving-24-skin
terra run runs/skin-inputs/moving-24-minus.json --out runs/hydro-moving-24-minus
terra run runs/skin-inputs/moving-24-plus.json --out runs/hydro-moving-24-plus
python -m tools.hydro_skin runs/hydro-moving-24 runs/hydro-moving-24-skin \
  runs/hydro-moving-24-minus runs/hydro-moving-24-plus \
  --out runs/skin-check.json --plot runs/skin-check.png
python -m tools.hydro_impulse --out runs/impulse-geometry.json
python -m tools.hydro_impulse --check-astra --runs runs --out runs/impulse-check.json
python -m pytest -q tests/test_hydro_skin.py tests/test_hydro_impulse.py
```

The pressure test can run without any previous cases. The optional
`--runs` argument reads completed checkpoints, including 8/c and 16/c
if available, only to set the scale of the observed correction. To
redraw the comparison using the archived results alone, use

```sh
python -m tools.hydro_skin --from-json docs/studies/hydro-skin.json --plot hydro-skin.png
```

The [audit](../tools/hydro_skin.py) checks the case, physical scales,
saved surface, release geometry, force on the mirrored pair, folded
loads, reconstructed solid energies and displaced volumes. It reports
the sharp-wall mass imbalance at release relative to $2\rho US\Delta t$,
including both specimens. The rest-population correction removes the net
imbalance. The equal mass added to each exterior cut site before collision
changes its pressure by
$c_s^2\Delta m/(N_\mathrm{cut}\Delta x^3)$, where $c_s$ is the lattice
sound speed in m/s and $\Delta m$ is the signed correction for the
whole pair in kg. The audit reports this one-step pressure contribution
at the last rigid step. It has no direct momentum. It can affect later
steps, and does not measure the error of the resulting pressure.
Similarly, the volume of the sites classified as solid divided by
enclosed volume is a placement diagnostic. The wall is at intersections
with the triangles between sites.

## Pilot checks

The pilots used one low-priority worker, the same ASTRA build as the
baseline and a shared machine. Wall times here include process startup.
Time projections use the measured costs of the three phases. Values in
MB use decimal units.

| Pilot | Wall s | Peak RSS MB | Saved MB | Projected h | Fluid trials | Max residual ratio | Sites covered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Refined surface | 38.0 | 883 | 280 | 2.40 | 70 | 0.652 | 0 |
| −¼ cell | 39.1 | 936 | 279 | 2.54 | 71 | 0.572 | 48 |
| +¼ cell | 35.5 | 1061 | 279 | 2.37 | 70 | 0.709 | 0 |

All 48 moving steps met the coupling tolerance. No link needed the
fallback wall rule. In the negative shift the 48 newly covered sites
occurred in groups of 2, 18, 10, 6, 8 and 4 on steps 11 through 16.
No site became uncovered. Across the three pilots the largest relative
discrepancy between the displaced triangle volume and the solver's
record was below $2.51\times10^{-13}$ and the largest absolute solid
energy residual was below $4.3\times10^{-17}$ J. These checks concern
the transfer and the time integrator. The short ramp produces a strong
acoustic transient, so the pilots have no physical acceptance scores.

The completed one-worker runs took 7,652 s for the refined surface,
5,501 s for −¼ cell and 5,758 s for +¼ cell by the application clock.
The machine was shared and the loads changed between runs. These
timings include scheduling delays and occasional pauses for analysis.
They are examples for planning computation, with no controlled
comparison of speed.
