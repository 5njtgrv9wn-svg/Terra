# Bending check for spanwise thickness redistribution

**Check more than the last design on a finer mesh.** Under a 1 N tip load,
the [dry optimizer](shape-method.md) on eight span intervals preferred
update 12. Both the refined solid and an independent beam calculation
preferred update 5 in a comparison of those two profiles. The difference
between them is small relative to the improvement over uniform thickness.

| Profile | Compliance fraction, 8 intervals | 64 intervals | Beam | Tip on 64 intervals, mm | First dry bending mode on 64 intervals, Hz |
|---|---:|---:|---:|---:|---:|
| Uniform | 1.00000 | 1.00000 | 1.00000 | 0.95107 | 10.050 |
| Update 5 | 0.72548 | 0.67212 | 0.66880 | 0.63923 | 15.477 |
| Update 12 | 0.71910 | 0.67625 | 0.67361 | 0.64316 | 15.769 |

Each column uses its own uniform baseline. All three dry masses are
1.090126 kg. The search took 12 default steps on a fixed `8 × 8 × 2` mesh.
Update 5 had the lowest beam compliance among those 12. We rechecked
that profile and the final one at higher resolution. The comparison
does not identify the best refined design among all 12.

The [centered element comparison](taper-centered.md) holds these profiles
and loads fixed, repeats the same meshes with both strain bases and checks
a fresh thickness search against the beam optimum.

## Geometry and end load

The solid is a straight, untwisted [NACA 0012 wing](span-profile.md)
at zero incidence, clamped over the root face, with 80 mm chord and
800 mm span. The nominal [6061-T6 law](materials.md) uses $E=69$ GPa,
$\nu=0.33$ and $\rho=2700$ kg/m³. We keep default cosine chord spacing,
trimmed caps, two cells through the thickness and the original
`enhanced_strain=true` element with the determinant ratio. Every
span refinement retains all eight intervals of the design by linear
interpolation. The final multipliers from root to tip are approximately
`[1.3, 1.3, 1.3, 1.19587, 1.01053, 0.79360, 0.7, 0.7, 0.7]`.

The two models share the base section ordinates and material constants.
The beam calculation uses independent geometric integrals over the
actual polygon. On each chord segment of length $d$ with initial
half-heights $a,b$, the area contribution is $d(a+b)$ and the second
moment about the chord is $d(a+b)(a^2+b^2)/6$. These give
$A_0=5.04688\times10^{-4}$ m² and $I_0=2.52501\times10^{-9}$ m⁴.
At span fraction $q=y/L$, the interpolated scale $s(q)$ gives
$A=A_0 s$ and $I=I_0 s^3$.

Apply a uniform vertical traction $F/A(1)$ over the tip. For the two
chord endpoints, integrated shape functions give tributary areas
$d(2a+b)/3$ and $d(a+2b)/3$. Multiply by the normalized trapezoidal
weights through the thickness, then by $F/A_0$. The scale at the tip
cancels. Every design sees the same nodal force vector $f$, with zero
resultant moment about the tip area centroid. This is a transverse shear
traction. Its work-conjugate displacement $\bar w=f^T u/F$ is the tip
area mean. The shear centre need not coincide with the centroid. The
[records](studies/taper-check.json) include tip spread and the fitted
chord rotation about $+y$ from the negative slope of vertical displacement.

## Independent reference

Virtual work gives the Euler–Bernoulli compliance and tip displacement

$$
C=F\bar w=\frac{F^2L^3}{EI_0}\int_0^1\frac{(1-q)^2}{s(q)^3}\,dq .
$$

The 8- and 16-point Gauss rules per interval agree to roundoff on both
profiles. For the continuous beam with only equal mass and bounds,
minimizing this convex functional with $\int s\,dq=1$ gives
$s=\operatorname{clip}(k\sqrt{1-q},0.7,1.3)$ by stationarity at interior
points. Integration gives $k=1.43527$ and a minimum compliance fraction
of 0.66725. This is a bound on the beam design problem only.

For frequency, take the first six Legendre polynomials on each design
interval as independent curvatures, zero elsewhere. Integrating each twice
from the root builds displacement functions $v_i$ with continuous
displacement and slope, both zero at the root. The free end has natural
boundary conditions. Rayleigh–Ritz uses derivatives with respect to $q$,

$$
K_{ij}=\frac{EI_0}{L^3}\int s^3 v_i''v_j''\,dq,\qquad
M_{ij}=\rho A_0 L\int s v_i v_j\,dq .
$$

The first frequency is $\sqrt{\lambda_{\min}(K,M)}/(2\pi)$. Four and
six curvatures per interval agree within $10^{-9}$ Hz. For the uniform
cantilever this reproduces the first positive root of
$\cos\beta\cosh\beta=-1$ and $\bar w=FL^3/(3EI_0)$.

## Span refinement and stiffness bias

| Span intervals | Uniform tip, mm | Update 12 tip, mm | Uniform Hz | Update 12 Hz | Exact 3-D moment test, compliance error |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.46942 | 0.33756 | 14.322 | 20.833 | −57.83% |
| 16 | 0.76205 | 0.52253 | 11.240 | 17.179 | −25.57% |
| 32 | 0.90514 | 0.61350 | 10.307 | 16.075 | −7.92% |
| 48 | 0.93853 | 0.63506 | 10.119 | 15.851 | −3.68% |
| 64 | 0.95107 | 0.64316 | 10.050 | 15.769 | −2.11% |
| Beam | 0.97957 | 0.65985 | 9.887 | 15.563 | — |

The solids use Terra's full stiffness and consistent mass with a
[span-ordered band factor](../tools/mass_modes.py). In every row the first
mode has over 99.99% of its kinetic energy in vertical motion. The modal
assurance criterion exceeds 0.999 for section-mean vertical displacement
against the beam, weighted by section area and trapezoidal span weights.
These shape checks pass even with a 45% frequency error on the coarsest
uniform mesh.

The last column isolates one numerical effect. Set $\nu=0$ in a separate
synthetic law and use the uniform extrusion. A tip traction
$t_y=-E\kappa z$ gives $M_x=EI_0\kappa$ for curvature $\kappa=0.01$ m⁻¹.
The exact three-dimensional solution
$u=(0,-\kappa yz,\kappa y^2/2)$ satisfies the clamp and has only
$\sigma_{yy}=-E\kappa z$. Its compliance is $EI_0 L\kappa^2$.

Sampling this displacement on the trilinear nodes leaves spurious
engineering shear $\kappa(y_\mathrm{mid}-y)$ within a cell. The enhanced
gradient can remove the projection onto the natural span coordinate
$\eta$ times $\det J_0/\det J$, where $J_0$ is the central Jacobian.
On a chord strip the two chordwise Gauss values of $\det J/\det J_0$ are
$1\pm r$, with $r=(b-a)/[\sqrt{3}(a+b)]$. Weighted least squares projects
a constant onto $1/(1\pm r)$ with weights $1\pm r$, leaving fraction $r^2$
of the original squared norm. With $G=E/2$ and span interval $\Delta y$,
the excess interpolated energy divided by the exact energy is

$$
\frac{\Delta y^2}{24 I_0}\sum_\mathrm{strips} d(a+b)\,r^2 .
$$

Without enhancement use 1 in place of $r^2$. At eight intervals this ratio
is 1.37757 with enhancement and 83.28149 without it. Integrated element
energies match the formula. The solved compliance in the table comes
from a separate equilibrium solve. This test explains why a coarse
element can be too stiff even for an exact 3-D bending field.

The end-force beam omits shear flexibility, rotary inertia, Poisson
constraint at the root, section warping and twisting. On 64 intervals,
setting $\nu$ to zero changes the solid's uniform tip discrepancy from
−2.91% to −2.10%. This alters both shear modulus and lateral contraction.
Chord and thickness resolution are fixed in this span study, so the last
row of solids still carries spatial error.

## Short-wing control

The local geometry check uses `12 × 16 × 6`, 80 mm chord, 160 mm span,
a solid `rohacell-31` core ($E=36$ MPa, $\nu=0.2$, $\rho=31$ kg/m³),
zero incidence and 0.01 N. The 12-step taper from the slender wing is
transferred unchanged. Both dry masses are 2.53673 g.

| Shape | 3-D tip, mm | Beam tip, mm | 3-D Hz | Beam Hz | Tip range / mean |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.14218 | 0.14498 | 53.860 | 53.275 | 2.66% |
| Update 12 | 0.09637 | 0.09766 | 84.472 | 83.862 | 6.21% |

The exact moment control misses compliance by −0.60%. On the uniform
wing, changing from six to three thickness cells gives 0.14218 mm at
16 span intervals. Doubling the span count with three layers gives
0.14306 mm. The short wing has span/chord 2, outside the slender-wing
regime. The beam is a comparison of scales. The measured tip range is
the difference between maximum and minimum nodal displacements divided
by their area mean. Neither case contains cavities or fluids. These dry
checks cannot establish the response to a changing aerodynamic load.

## Reproduction

Run the [study](../tools/taper_check.py) from the repository root.
The [tests](../tests/test_taper_check.py) independently integrate tip
forces and moments, verify a closed-form linear taper and the uniform
mode shape, and cross-check the banded solve with Terra's standard solvers.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.taper_check --out taper-check.json
python -m pytest -q tests/test_taper_check.py
```

Compare with the [archived results](studies/taper-check.json). Last digits
may vary with the linear algebra library.
