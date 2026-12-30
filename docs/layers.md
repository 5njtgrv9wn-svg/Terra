# Transmission of oscillatory shear through a solid

At 24 cells per fluid channel, the inner traction error fell from
**15.37% with the default Roma interpolation to 2.71% with linear
interpolation**. Both simulations met the same interface tolerances.
The walls align with grid planes here. Shifting the wall can remove
much of the advantage, as the [mobility calculation](#why-a-converged-wall-can-still-have-load-error)
shows.

The [results](#results) cover 18 calculations with full three-dimensional
ASTRA grids and Terra bricks. Uniform motion parallel to the walls permits
two independent checks. A continuum solution supplies the physical
reference. A discrete time history tests how closely the iterated solvers
agree with a direct simultaneous solution of the linearized equations.

![Wall motion and traction errors under refinement, plus velocity profiles across the two fluids and the solid](figures/layers.png)

The lower panels show the velocity magnitudes at the actual fluid planes
and solid nodes. The wall constraint acts on the interpolated velocity,
so the adjacent plotted values may differ. The [full comparison data](studies/layers.json)
include both interpolation rules, per-run source hashes, replay errors
and the energy and power checks.

## Reproduction

Use the [ASTRA setup](wing.md) and a Terra environment with NumPy and SciPy.
Run in the Terra source tree. Each simulation creates a new directory and
keeps the case, source hashes, accepted time history and complex profiles.
The simulations use one ASTRA worker. Set the numerical libraries to one
thread as well.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/layers.py run runs --shear 16 32 64 96 128 --sandwich 8 12 16 24 32
python tools/layers.py run runs --marker-kernel linear \
    --shear 16 32 64 96 --sandwich 8 12 16 24
python tools/layers.py compare runs/layer-shear-* runs/layer-sandwich-* \
    --replay --out runs/layer-report.json --plot runs/layer-comparison.png
python -m pytest -q tests/test_layers.py
~~~

The [tool](../tools/layers.py) calls the regular Terra case runner. The
comparison command computes new reference fields from dimensional data
with NumPy and SciPy. It ignores the exact arrays bundled with the runs.
The optional replay solves the same planar initial-value problem directly.
Omit `--plot` and its file name if Matplotlib is unavailable.

If the smaller default cases in the [comparison plan](protocol.md) have
already run under `terra validate --astra`, supply
`--baseline runs/verification/comparisons.json` when comparing the finer
cases to include the existing errors in the order estimates. Only
eight-period runs enter that calculation. The tool estimates orders
separately for each problem and interpolation rule.

The default `marker_kernel` is `roma`, the three-point interpolation
used by the original benchmarks. Older ASTRA builds that predate this
option continue to run the same cases. The two-point `linear` setting
requires both an ASTRA wrapper and a native library with that option. It
can also be selected by adding `"marker_kernel": "linear"` to either
[sheet](../cases/shear.json) or [sandwich](../cases/sandwich.json)
JSON input for `terra run`. Both force spreading and velocity interpolation
use the selected weights. The setting here is local to the two planar cases.

The original [comparison plan](protocol.md) specified three grids per
case. We added two finer grids and the linear interpolation study to
investigate the observed load error. The two finest Roma runs for each
case used the ASTRA sources at
[22f6039](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22f603905aa4a3afdf877760611c65f39c2da26f/les).
The three coarser Roma grids were repeated alongside the linear runs
with [2216615](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22166150cd4029fed55b7567861c482723a48e3a/les).
The newer version supports both rules. Each run's `metadata.json` gives
the hashes of the fluid sources and native library. Across all six
original resolutions the repeated Roma errors for the solid, both walls,
fluid velocity and traction reproduced the original validation report
within $3\times10^{-17}$ in absolute error fractions.

## Inputs and measurements

Both synthetic problems use a square patch of area $A=10^{-4}$ m² and a
5 mm thick solid of density 1,000 kg/m³, shear modulus $G=10$ Pa,
Poisson ratio 0.25 and stiffness-proportional damping $\beta=0.01$ s.
Only horizontal displacement is free. The forcing is a 2 Hz cosine with a
half-cosine amplitude ramp over two periods. All fields start at rest.

- The [sheet](../terra/shear.py) has a fixed base and a massless top sheet
  driven by 0.1 Pa. One 40 mm periodic liquid column touches the moving
  sheet on both sides. Its density is 1,000 kg/m³ and kinematic viscosity
  $2\times10^{-4}$ m²/s. The structural load includes the full reaction.
- The [sandwich](../terra/sandwich.py) has a solid free to translate,
  between two independent 10 mm fluid channels. The inner liquid has
  density 850 kg/m³ and kinematic viscosity $10^{-4}$ m²/s. Its far plate
  is fixed. The outer liquid has the same properties as in the sheet test.
  Its far plate moves with velocity amplitude 0.002 m/s. Each channel is
  reflected into a periodic box. Only half of each wall load belongs to
  the physical channel. See [reflection and sign conventions](coupling.md).

Both use the regularized collision, zero subgrid viscosity, two immersed
wall projection passes, implicit motion and force iterations, and consistent
solid mass. The sheet uses $n/4\times n/4\times n$ fluid sites and
$4\times4\times n/4$ solid cells. The sandwich uses two
$n\times n\times 2n$ fluid grids and $4\times4\times n/2$ solid cells.
The steps per cycle are $80(n/16)^2$ and $4n^2$, respectively. Doubling
resolution divides the time step by four.

Both cases require at least two [coupling trials](coupling.md#how-a-step-converges)
and allow up to 40. The relative tolerance is 2 × 10⁻⁷ for the sheet
and 5 × 10⁻⁷ for the sandwich. Absolute tolerances are 10⁻¹⁵ m,
10⁻¹¹ m/s and 10⁻¹⁴ N per marker. The sandwich checks the reaction on
the physical side of each interface after the factor of one half. These
checks are separate from the two projection passes in each fluid trial.

To vary tolerances in `terra run`, put `rtol` and other control keys at
the top level of the sheet JSON or in the `controls` object of the
sandwich JSON. Keep `marker_kernel` at the top level in both. The
comparison tool expects the stated controls and accepts changes to
`n`, `periods` and `marker_kernel`.

For a real signal $a(t)=\Re\{\hat a e^{i\omega t}\}$, the tool extracts
the first harmonic over period eight using every saved step, correcting
for the first sample falling one time step after the period boundary.
It also extracts period seven for the two wall observables. Scalar complex
error is $|\hat a/\hat a_{\rm exact}-1|$ and phase error is the signed
angle of that quotient. Last-cycle change replaces the reference with
period seven. The relative Euclidean error for solid motion includes
every node. For fluid it includes the plane-mean tangential velocity at
each physical depth, including both channel endpoints or one complete
periodic sheet column without duplicating its endpoint.

## Results

The next two tables report **relative complex error in percent** at
fixed physical inputs. Solid covers every structural node. Wall denotes
the mean displacement of the wetted face. Traction is the integrated
fluid reaction per unit area. Fluid denotes the velocity profile. Here
$n$ counts planes in the full periodic sheet box or cells in each
physical channel. Each interpolation rule uses the same weights for
velocity and force.

### Periodic sheet

| Kernel | n | Solid | Wall | Traction | Fluid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Roma | 16 | 30.47 | 30.47 | 42.33 | 37.89 |
| Linear | 16 | 4.43 | 4.43 | 6.15 | 5.50 |
| Roma | 32 | 14.83 | 14.83 | 20.60 | 19.65 |
| Linear | 32 | 2.50 | 2.50 | 3.47 | 3.27 |
| Roma | 64 | 7.24 | 7.24 | 10.05 | 9.84 |
| Linear | 64 | 1.32 | 1.32 | 1.83 | 1.78 |
| Roma | 96 | 4.78 | 4.78 | 6.64 | 6.55 |
| Linear | 96 | 0.90 | 0.90 | 1.24 | 1.22 |
| Roma | 128 | 3.57 | 3.57 | 4.96 | 4.91 |

### Two channels and a moving layer

| Kernel | n | Solid | Inner wall | Inner traction | Inner fluid | Outer wall | Outer traction | Outer fluid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Roma | 8 | 17.02 | 18.26 | 48.60 | 43.31 | 15.93 | 26.93 | 12.07 |
| Linear | 8 | 12.76 | 12.56 | 7.85 | 10.00 | 13.01 | 11.48 | 5.73 |
| Roma | 12 | 11.11 | 11.90 | 31.59 | 29.39 | 10.52 | 17.49 | 8.38 |
| Linear | 12 | 8.82 | 8.66 | 5.33 | 6.46 | 9.01 | 7.86 | 4.19 |
| Roma | 16 | 8.25 | 8.83 | 23.38 | 22.23 | 7.87 | 12.94 | 6.41 |
| Linear | 16 | 6.73 | 6.61 | 4.04 | 4.73 | 6.88 | 5.98 | 3.29 |
| Roma | 24 | 5.45 | 5.82 | 15.37 | 14.95 | 5.24 | 8.51 | 4.36 |
| Linear | 24 | 4.57 | 4.48 | 2.71 | 3.05 | 4.67 | 4.04 | 2.29 |
| Roma | 32 | 4.07 | 4.34 | 11.45 | 11.26 | 3.92 | 6.34 | 3.30 |

For two consecutive levels with $n_2>n_1$, the observed order is
$\log(e_1/e_2)/\log(n_2/n_1)$. On each rule's final pair of grids the
orders range from 0.89 to 1.08 across the four observables. Both rules
show approximately first-order convergence. The inner
traction is especially sensitive to the interpolation rule. At 24 cells
per channel the error falls from 15.37% to 2.71%.
The inner velocity profile error falls from 14.95% to 3.05%.

### Phase and startup

Phase errors below are signed differences from the continuum solution.
Changes between periods seven and eight are fractions. The 96-plane
sheet and 24-cell channels compare the two interpolation rules at
matched spacing. The remaining Roma
runs check further refinement.

| Face | Kernel | n | Δ motion phase | Δ traction phase | Motion change | Traction change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sheet | Roma | 96 | −2.22° | −0.18° | 1.53e-7 | 2.29e-7 |
| Sheet | Linear | 96 | +0.42° | +0.02° | 1.37e-7 | 2.18e-7 |
| Sheet | Roma | 128 | −1.65° | −0.11° | 1.47e-7 | 2.24e-7 |
| Inner | Roma | 24 | +2.47° | +6.13° | 1.12e-4 | 3.79e-7 |
| Inner | Linear | 24 | −1.90° | −1.16° | 1.40e-4 | 5.13e-7 |
| Inner | Roma | 32 | +1.86° | +4.65° | 1.17e-4 | 3.71e-7 |
| Outer | Roma | 24 | +2.84° | +2.94° | 1.60e-4 | 3.20e-6 |
| Outer | Linear | 24 | −1.82° | −1.81° | 1.97e-4 | 3.70e-6 |
| Outer | Roma | 32 | +2.13° | +2.21° | 1.66e-4 | 3.31e-6 |

At the finer grids the motion and traction still have measurable errors
after the changes between periods have fallen well below 0.1%. The
sign of the phase error can change with the interpolation rule.

### Cross-checks

- The 213,248 accepted time steps in 18 runs required at most
  six fluid–solid trials per step. Every accepted residual ratio was at
  most one. Peak interpolated slip stayed below 6.6e-12 m/s.
- The [independent discrete replay](#independent-discrete-calculation)
  reproduced each full wall motion and force history to within
  3.1e-7 relative Euclidean error. The final-period displacement,
  traction and velocity phasors agreed within 2.4e-7. The computed
  phasors differed from the corresponding steady discrete prediction
  by at most 1.1e-4.
- At 24 cells per channel with Roma weights, the fluid velocity amplitude
  and phase at the nearest plane together differ from the wall velocity
  by 2.91% inside and 6.48% outside. After applying the interpolation
  weights the complex mismatch is below 9.5e-9 in every run. The
  comparison recovers wall velocities from the displacement history
  using the Newmark update from rest.
- For the reflected channels the peak mirror difference was below
  7.1e-17 m/s. In all runs the displacement departure from the
  corresponding plane means stayed below 4.1e-10 in the relative
  Euclidean norm.

### Stored energy and power

The first two numerical columns are cycle-mean **solid** energies.
Fluid pairs list the inner value first. Positive power flows from the
named fluid into the solid. The [energy conventions](#energy-conventions)
describe how the continuum integrals and simulated first harmonics
were evaluated.

| Model | Elastic (pJ) | Kinetic (pJ) | Fluid kinetic (pJ) | Fluid to solid (pW) | Drive (nW) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sheet reference | 250.220 | 34.606 | 111.062 | −2784.57 | 3.5748 |
| Sheet 96 Roma | 264.099 | 36.522 | 125.981 | −2940.20 | 3.7743 |
| Sheet 96 Linear | 247.663 | 34.249 | 108.434 | −2755.00 | 3.5372 |
| Sheet 128 Roma | 260.648 | 36.046 | 122.169 | −2901.15 | 3.7244 |
| Sandwich reference | 3.522 | 8.750 | 3.822 / 266.564 | −93.65 / +104.77 | 6.9200 |
| Sandwich 24 Roma | 4.098 | 9.263 | 4.641 / 281.897 | −100.15 / +113.09 | 6.9113 |
| Sandwich 24 Linear | 3.358 | 8.190 | 3.677 / 258.582 | −87.92 / +98.51 | 6.9114 |
| Sandwich 32 Roma | 3.946 | 9.130 | 4.427 / 278.059 | −98.48 / +110.93 | 6.9119 |

The outer liquid supplies power to the layer, which drives the inner
liquid and dissipates the rest through solid damping. A negative
inner value is expected. In the sheet case the imposed mechanical
traction drives both solid and fluid. Across all sandwich runs the
largest structural work defect was 1.02e-13 of the peak energy among
the 32 snapshots in the last period. The snapshot mean elastic energy
differed from the first-harmonic estimate by less than 0.000012%.

## Continuum calculation

Write $v=i\omega u$ for solid velocity and $t=\sigma_{xz}$ for the shear
stress across a plane normal to increasing $z$. With positive $z$ running
from the inner plate to the outer plate, propagate the pair using

$$
\begin{pmatrix}v\\ t\end{pmatrix}_{z+d}
=\exp\left[d\begin{pmatrix}0&b\\ i\omega\rho&0\end{pmatrix}\right]
\begin{pmatrix}v\\t\end{pmatrix}_{z},\qquad
b_f=\frac{1}{\rho\nu},\quad b_s=\frac{i\omega}{G(1+i\omega\beta)}.
$$

This follows from momentum balance and the local material law. For the
sandwich, start with zero velocity and solve for the one unknown stress
that produces the imposed outer velocity after crossing all three layers.
Velocity and shear stress are continuous. Tractions acting on the solid
are $-t$ on the inner face and $+t$ on the outer face. The archived inner
fluid profile runs from the interface toward decreasing $z$.

For the sheet, solve for the fixed-base stress and the two components of
the fluid midpoint state. Propagate half a depth in each direction.
Both endpoint velocities equal the sheet velocity. The top solid stress
is the applied 0.1 Pa plus the fluid stress at the first endpoint minus
that at the second. This computation avoids reusing Terra's impedance
expressions.

The continuum wall observables below use phase relative to the applied
cosine. Negative phase means lag. Fluid traction is positive along the
driven x direction.

| Interface | Motion amplitude (µm) | Motion phase | Traction amplitude (mPa) | Traction phase |
| --- | ---: | ---: | ---: | ---: |
| Two-sided sheet | 70.6121 | −53.682° | 88.8664 | −98.613° |
| Inner | 23.6992 | +141.660° | 9.0090 | +97.388° |
| Outer | 17.0300 | +154.528° | 23.4034 | −50.203° |

## Independent discrete calculation

For small uniform tangential motion on the periodic lattice, linearize
around rest and group the outgoing
x momentum by z travel. The three groups in velocity units are $2v/3$
for zero travel and $v/6\pm p/2$ for the two neighboring planes. Here
$p$ is the retained xz momentum flux divided by the reference density
and lattice speed. Streaming sums the three groups for the new velocity.
The signed difference of arriving groups, multiplied by
$r=1-1/(1/2+3\nu_\ell)$, gives the new $p$. The lattice viscosity is
$\nu_\ell=\nu\Delta t/\Delta z^2$. The immersed projection changes the
velocity and preserves $p$.

At integer wall locations the normal weights $J$ are $(1,4,1)/6$ for
Roma and $(0,1,0)$ for linear interpolation. In these plane-uniform
problems each fluid update first predicts $v^-$.
An impulse in velocity units of $a=(v_{\rm wall}-Jv^-)/(JJ^T)$ adds
$J^T a$ to the fluid. The load per area on the sheet is
$-\rho\Delta z\,a/\Delta t$. A reflected channel uses half this value.
The replay inserts the unknown end-step wall velocity into this expression
and solves directly for the new structural acceleration. This removes the
outer fluid–solid iteration. The solid reduces to linear intervals of
length $d$ with per-area mass and stiffness

$$
M_e=\frac{\rho_s d}{6}\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad
K_e=\frac{G}{d}\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
$$

An independent steady calculation uses the spatial Fourier symbol

$$
L(k)=\begin{pmatrix}
(2+\cos k)/3 & -i\sin k\\
-ir\sin k/3 & r\cos k
\end{pmatrix}.
$$

The first diagonal entry of
$(I-e^{-i\omega\Delta t}L(k))^{-1}$ maps the projected impulse to fluid
velocity for each spatial wave number. Spreading, solving and gathering
give a small matrix of wall velocities per unit impulse. Combine its
inverse with the solid dynamic stiffness at the Newmark frequency
$\omega_d=2\tan(\omega\Delta t/2)/\Delta t$ to obtain the periodic limit.
This calculation excludes the effects of startup. The report computes
that steady limit for both interpolation rules at every resolution,
independently of which rule produced the archive.

## Why a converged wall can still have load error

The coupling checks enforce agreement between the solid and the
**interpolated** fluid velocity. The distributed force changes the
relation between that velocity and the stress. To measure this effect,
define mobility as the wall velocity per unit applied tangential traction
on the fluid. For one forced plane in a periodic box of length $L$,
the continuum mobility is $[2\mu q\tanh(qL/2)]^{-1}$, where
$\mu=\rho\nu$ and $q=\sqrt{i\omega/\nu}$. Here $L$ is the full sheet depth
or twice a sandwich channel depth. Use the full plane load before the
factor of one half for the mirrored channels.

At fixed lattice viscosity, the leading difference between discrete and
continuum mobility is $B\Delta z/\mu$. It has units m/(Pa s). The
dimensionless coefficient follows directly from the Fourier symbol.
For a fixed nonzero spatial wave number $k$ and $\Delta t\to0$, the
impulse response approaches

$$
R(k)=\frac{1}{2\nu_\ell(1-\cos k)}+\frac{3}{2}-\frac{1}{4\nu_\ell}.
$$

The first term is the sampled continuum kernel in lattice units, since
$\sum_{m\in\mathbb Z}(k+2\pi m)^{-2}=1/[2(1-\cos k)]$.
Subtract that term from $|\hat J|^2R$ before averaging over one spatial
frequency period. The singularity cancels because the weights sum to
one. Multiplying the remaining mean by $\nu_\ell$ gives $B$. Resolving
the low-frequency modes at finite time step changes higher-order terms.
The [tests](../tests/test_layers.py) check these limits with the complete
frequency-dependent mobility on grids of 2,048 planes.

For the aligned Roma stencil $\hat J=(2+\cos k)/3$. For the linear
stencil at fractional normal offset $f$, the two weights are $1-f,f$.
Writing $C=3\nu_\ell/2-1/4$ gives

$$
B_{\rm Roma}=\tfrac12 C-\tfrac5{18},\qquad
B_{\rm linear}(f)=[1-2f(1-f)]C-f(1-f).
$$

| Fluid | Lattice viscosity | Roma aligned | Linear aligned | Linear at half a cell |
| --- | ---: | ---: | ---: | ---: |
| Sheet | 0.200 | −0.25278 | +0.05000 | −0.22500 |
| Inside | 0.125 | −0.30903 | −0.06250 | −0.28125 |
| Outside | 0.250 | −0.21528 | +0.12500 | −0.18750 |

The linear rule retains a first-order term even on an integer plane
unless $\nu_\ell=1/6$. At a half-cell shift much of its advantage can
disappear. The shifted column gives the analytical limit at fixed
physical depth. In all coupled cases the walls move tangentially only
and the normal offset stays zero. A curved or tilted wall, overlap
between marker supports, changing normal offsets and three-dimensional
flow all require separate checks.

A separate [test](../tests/test_layers.py) prescribes motion of a single
plane halfway between fluid sites on a 4 × 4 × 16 lattice with the sheet
fluid properties. The test measures the last of 40 cycles. The relative
difference between measured complex mobility and the **linearized discrete**
prediction was $1.16\times10^{-8}$ at 0.50 mm/s, then $2.91\times10^{-9}$
at 0.25 mm/s. The decrease with amplitude is consistent with a quadratic
correction to mobility. For a separate test of force error against the
**continuum** at three offsets, see
[ASTRA's marker alignment data](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/VALIDATION.md#marker-alignment).

## Energy conventions

The continuum column uses 48-point Gauss integration in each layer.
Cycle-mean kinetic energy is $A\rho\int |v|^2 dz/4$, and elastic energy
is $AG\int |u'|^2 dz/4$. The mean power absorbed by solid damping is
$2\beta\omega^2$ times the elastic energy. The signed mean power transferred
from fluid to solid is $A\Re\{\hat t_{\rm on\ solid}\hat v^*\}/2$.
The sheet's applied stress supplies power at its moving face. The sandwich
receives power from its moving outer plate.

The archive calculation uses linear interpolation between the saved
planes and $\omega_d$ to reconstruct the solid velocity. Only the first
harmonic enters. A separate check uses the 32 saved sandwich snapshots
for actual elastic energies and kinetic energies of the plane means.
The history also records the discrete work defect of the **solid alone**.
It includes damping and both interface forces.

The plate reaction is absent from the archive. The estimated driving
stress is the measured outer interface stress plus the backward time
difference of fluid momentum per area. The reconstructed viscous power
$A\rho\nu\int |v'|^2 dz/2$ uses slopes between saved planes. Near the
immersed wall these gradients are sensitive to the distribution of the
impulse. The resulting total power residual includes unresolved gradients,
projection and time-discretization effects. It cannot serve as an exact
energy balance for the lattice populations.

For example, at 24 cells per channel the estimated total power losses
from gradients and structural damping exceed the estimated drive power
by 2.01% for Roma and 4.32% for linear interpolation. These differences
are much larger than the structural work defect. The next check resolves
the numerical power terms for this particular motion.

### Power in the steady discrete model

An additional calculation uses the predicted periodic velocity on the
complete box. Recover the retained moment from the second row of the
Fourier equations, stream the three momentum groups, and call the
pre-projection velocity $v^-$. Let $p_r$ be one for the sheet and two
for a reflected box. The changes in kinetic energy and endpoint work give

$$
P_{\rm predictor}=\frac{\rho A\Delta z}{4p_r\Delta t}
  \sum_j (|v_j|^2-|v^-_j|^2),\qquad
P_{\rm projection}=\frac{\rho A\Delta z}{4p_r\Delta t}
  \sum_j |v_j-v^-_j|^2.
$$

The first expression is the cycle-mean decrease in macroscopic kinetic
energy during prediction. The second is the part of the wall work lost
by imposing velocity at the end of the step. The two add to the net
endpoint power supplied to the fluid. On the solid, averaging load and
velocity over a step multiplies their harmonic power by
$\cos^2(\omega\Delta t/2)$. The report includes this factor for damping
and the applied sheet load. It tracks the corresponding difference
between fluid endpoint and solid midpoint work at each interface.

In the steady discrete prediction at 96 sheet planes, the projection
accounts for 1.24% of total driving power with Roma and 2.27% with linear
interpolation. At 24 cells per channel in the sandwich, the values are
2.05% and 3.72%. A smaller error in wall traction can coincide with
larger projection losses. The [power checks](../tests/test_layers.py)
also independently recover wall traction from the change in fluid
momentum. The steady balance and traction checks use a relative tolerance
of $10^{-10}$.
