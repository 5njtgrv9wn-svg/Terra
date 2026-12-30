# Centered bending modes and thickness design

For a coarse, clamped wing, changing `enhanced_strain` from `true` to
`"centered"` reduced the tip-deflection shortfall against beam theory
from **52.08% to 4.21%**. The first bending frequency changed from
44.86% high to 2.74% high. The centered element also recovered the
refined ranking of two earlier profiles on the coarsest grid. The last
few updates of its own thickness search still changed order on refinement.

![Matched tip deflection, frequency, ranking of the original tapers and thickness redistribution](figures/taper-centered.png)

The top panels show positive discrepancy magnitudes on logarithmic axes.
In the lower left a positive difference means update 5 deflects less.
The lower right compares thickness multipliers on the same nine stations.

## What changed

This repeats the [original taper check](taper-check.md) with both
[small-strain Hex8 formulations](solid.md). The primary wing has an 800 mm
span, 80 mm chord and a symmetric NACA 0012 section at zero incidence.
A vertical force of 1 N is distributed uniformly over the tip. The full
root face is clamped. All profiles have the same 1.090126 kg dry mass of
nominal 6061-T6 aluminum. Chord and thickness counts stay at eight and two.
The load vector, supports, consistent mass and elastic law are identical
for paired solves of each geometry.

At natural Gauss coordinates $q_g$, let $w_g=\det J_g$ and let $J_0$
be the element-centre Jacobian. Both choices add nine internal amplitudes
and eliminate them by energy minimization. Their gradient bases are

$$
H_g^\mathrm{original}=\frac{\det J_0}{w_g}\operatorname{diag}(q_g)J_0^{-1},
\qquad
H_g^\mathrm{centered}=\operatorname{diag}\left(q_g-
\frac{\sum_k w_k q_k}{\sum_k w_k}\right)J_0^{-1}.
$$

Both have zero volume mean. On the uniform extrusion $w_g$ varies with
chord position alone. The centered span coordinate therefore remains
$\eta$. It exactly spans the parasitic shear of the interpolated
constant-curvature field. The original basis introduces a chordwise
factor into that shear correction.

The [exact pure-moment control](taper-check.md#span-refinement-and-stiffness-bias)
uses a separate synthetic law with zero Poisson ratio. Centering reduced
the extra energy in the sampled exact displacement field to roundoff.
Across the five long-wing grids the largest absolute relative error in
**solved moment compliance** was $3.92\times10^{-8}$ or less. With the
original element it fell from 57.83% to 2.11% over the same sequence.

## End-force comparison

Unlike the pure-moment test, the end-force reference uses an approximate
Euler–Bernoulli beam with the exact polygon section moments. Its uniform
tip displacement is 0.97957 mm and first frequency is 9.8868 Hz.

| Span intervals | Original tip (mm) | Centered tip (mm) | Original frequency (Hz) | Centered frequency (Hz) |
|---:|---:|---:|---:|---:|
| 8 | 0.46942 | 0.93836 | 14.322 | 10.157 |
| 16 | 0.76205 | 0.95607 | 11.240 | 10.041 |
| 32 | 0.90514 | 0.96402 | 10.307 | 9.988 |
| 48 | 0.93853 | 0.96641 | 10.119 | 9.972 |
| 64 | 0.95107 | 0.96752 | 10.050 | 9.965 |

At 64 intervals the centered values differ from beam theory by −1.23%
and +0.79%. The beam omits transverse shear, section warping, clamp
effects on lateral contraction and rotary inertia. Span refinement alone
cannot separate all 3-D effects from remaining discretization errors.

## Which profile is preferable?

The two original profiles come from the [archived search](studies/taper-check.json).
The new search uses the centered [shape gradient](shape-method.md)
and the same eight span intervals, station limits 0.7–1.3, maximum move
0.1 and adjacent jump 0.3. Every mesh retains the same profile knots.
Entries below are compliance fractions relative to the uniform wing of
the same formulation and grid. **Lower is better.**

| Profile | Original 8 | Centered 8 | Original 64 | Centered 64 | Beam |
|---|---:|---:|---:|---:|---:|
| Original 5 | 0.725476 | 0.674320 | 0.672120 | 0.671288 | 0.668805 |
| Original 12 | 0.719098 | 0.678255 | 0.676252 | 0.676063 | 0.673613 |
| Centered 12 | 0.723924 | 0.672723 | 0.670700 | 0.669941 | 0.667498 |
| Centered 21 | 0.723818 | 0.672719 | 0.670712 | 0.669958 | 0.667516 |

Centered update 21 gives 0.648197 mm and 15.443 Hz on the centered
64-interval solid. Update 12 gives 0.648180 mm and 15.439 Hz. The
difference of roughly 17 nm is too small to treat as a useful advantage
given the remaining mesh sensitivity. Frequency was measured separately
and did not drive this compliance optimization.

### Stopping check

At scales $s$ with mass sensitivities $a$, compliance $C$ and gradient
$g$, evaluate the largest relative linearized decrease

$$
G=\max_{\substack{0.7\le y_j\le1.3\\a^Ty=a^Ts}}\frac{g^T(s-y)}{C}.
$$

Starting at the lower bound, distribute the available mass in descending
order of $-g_j/a_j$ up to each upper bound. This solves the linear problem.
Dropping the jump and move constraints here only enlarges the search set.
The actual update still enforces both. We retained 12 updates for comparison
and continued until $G\le2\times10^{-4}$. Update 21 gave
$G=1.7751\times10^{-4}$. This bounds first-order gains only. The stopping
threshold was chosen after a pilot encountered roundoff in the late
line search. It cannot establish a global optimum of the 3-D solid.

For the beam, the functional is convex since its integrand is proportional
to $(1-q)^2/s^3$ at span fraction $q$. Independent constrained minimization
over the nine linear-interpolation knots gives 0.667473 of uniform
compliance. Its jumps are below 0.3, and the relative linearized gap
is $1.3\times10^{-7}$ or less. Allowing a continuous profile instead
gives the lower bound 0.667250. These two figures benchmark the beam only.

## Short-wing sensitivity

The second wing uses the `12 × 16 × 6` solid, 160 mm span, 80 mm chord,
`rohacell-31`, 0.01 N, zero incidence and no pockets. All profiles weigh
2.53673 g. The centered uniform response is 0.142888 mm and 53.727 Hz,
compared with the original 0.142178 mm and 53.860 Hz. The tip shortfall
against the beam changes from 1.93% to 1.44%. The exact synthetic
moment error changes from −0.60% to below $10^{-8}$ in relative magnitude.

Transferring centered update 21 to this short wing gives 0.095984 mm
and 83.128 Hz with centered elements. The tip range across the chord
and thickness is 6.05% of the mean. At span/chord 2 the beam is only a
scale comparison. These checks concern dry linear elasticity. They do
not verify other distortions, cavity pressure, stress peaks, fluid loads,
flutter or suitability for flight.

## Reproduce

The [script](../tools/taper_centered.py) checks the prior profiles and
repeats the original solid responses before comparing both options.
The [data](studies/taper-centered.json) include the source SHA-256,
accepted search history, terminal gradient, force and frequency checks,
modal overlap and solver residuals. Use a source checkout with Terra
installed. The plot command also needs the `plots` extra.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.taper_centered study --out taper-centered.json
python -m tools.taper_centered plot taper-centered.json --out taper-centered.png
python -m pytest -q tests/test_taper_centered.py tests/test_taper_check.py
```

Choose fresh output paths. Library and platform differences can change
the last digits and the precise stopping iteration.
