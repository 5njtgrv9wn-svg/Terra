# A sealed fluid driving an elastic sphere

**The time assigned to an immersed wall force changes the sign of the
measured damping.** Over four periods, the finest paired grid gained 14.45% energy
with the endpoint treatment. With the interval impulse it lost 9.88%.
The independent viscous solution lost 7.78%. Both methods predicted the
frequency to within 0.1% on this grid.

The interval treatment met all the criteria below at $n=12$ and $n=16$.
A [follow-up at $n=24$](#finer-grid-check) reduced the wall-motion
error to 0.62% and the excess loss to 0.97 percentage points.
For this test select `time_scheme="impulse"` in
[`enclosed.Options`](../terra/enclosed.py). See the
[measured results](#measured-results), [full record](studies/chamber-benchmark.json)
and [commands](#reproduce-the-comparison).

![Elastic wall displacement, combined energy, radial velocity and gauge pressure for the analytical solution and two force exchanges](figures/chamber-benchmark.png)

The profiles use the last cycle. Each point averages the sites at one
radius. Shading spans the minimum and maximum at that radius. The error
calculations use all active sites, including nonradial velocity.

## Protocol recorded before simulation

**2026-12-30 02:46 UTC.** The question is whether a freely moving elastic
membrane and ASTRA's viscous interior grid reproduce a coupled radial
pressure wave, including its attenuation. A sphere avoids a sliding seal
and permits an independent no-slip continuum calculation. No measured or
simulated output sets the input constants. These are manufactured SI
parameters for verification.

| Quantity | Value |
| --- | ---: |
| Reference radius, membrane thickness | 0.02 m, 0.0004 m |
| Membrane density, Young's modulus, Poisson ratio | 1000 kg/m³, 7 MPa, 0.30 |
| Fluid density, sound speed, kinematic viscosity | 20 kg/m³, 100 m/s, 0.01 m²/s |
| Initial excess pressure in the fluid | 10 Pa |
| Initial displacement and velocities | zero |
| External gauge pressure, structural damping | zero |

1. Retain the uniform radial displacement of a thin elastic membrane.
   Use its exact mass and biaxial membrane stiffness in Terra's
   average-acceleration Newmark integrator. Couple all moving triangles to
   one independent three-dimensional ASTRA interior by the normal Terra
   trial, residual and commit sequence. Start with the **loaded**
   acceleration. Use pressure and viscous reactions from the solver without
   a lag correction. The external environment applies no force.
2. Use a uniform grid, recursive collision, no subgrid viscosity, geometric
   mass conservation and equal bulk and shear relaxation times. Refine the
   sphere and lattice together. Let $n$ be the subdivisions along each edge
   of a cube projected to the sphere. Use $R/h=n+1/4$ and
   $\Delta t=h/(\sqrt{3}a)$. Scale all vertices by one common factor to
   match the sphere volume before motion. Test $n=6,8,12,16$ if resources
   permit. A short pilot may measure cost and identify numerical failures.
3. Predict the response independently using the linearized compressible
   viscous equations and the exact radial acoustic modes coupled to a
   membrane. Check modal truncation by doubling the mode count. Compare
   every physical step over four periods of the first coupled inviscid
   mode. Use identical times, physical units and signs. No fitted amplitude,
   phase, damping or time shift. A half-pressure check at $n=8$ tests
   small-amplitude behavior.
4. For resolution, target relative RMS errors below 5% for the wall excursion
   from equilibrium and 10% for the wall force, full pressure, pressure
   variation after removal of the spatial mean, and vector velocity on
   active sites. Use each reference signal's own RMS. Report the pressure
   work equivalent of the nodal force at the actual structural endpoints
   and also compare it to the streaming-interval midpoint reference. The
   endpoint check governs. Target a frequency error below 2% from upward
   equilibrium crossings and total four-period energy loss within 5
   percentage points of the initial compression energy. Resolve the sign
   of the decay. List misses even when another measure passes.
5. Independently check a relative mass error below $10^{-11}$, peak
   impulse defect below $10^{-8}$ of $4\pi R^2 p_i\Delta t$, and cumulative
   structural energy minus centered pressure and shear work below $10^{-8}$
   of initial compression energy. Report site switches, any mass
   intervention, maximum coupling residual ratio, numerical energy and
   damping. Accepted steps must have ratio at most one. These conservation
   checks alone do not establish accuracy.

The analytical limit has a smooth sphere, linear strain and small density
changes. The numerical solution uses a moving faceted boundary and the
isothermal lattice equations. This exercise does not establish stability
of a general shell, turbulent flow or damping of an actual material.

### Follow-up protocol, 2026-12-30 02:53 UTC

The original four grids showed energy growth, including three with no
site changes. The wall impulse belongs to a streaming interval. On the
measured histories the work of that impulse at a centered velocity was
lower than the work from averaging two consecutive force samples.
Test this explanation with new coupled histories. Keep all physical
parameters and endpoint geometries. Supply the wall velocity from its
displacement increment over the interval. Hold the returned force over
that interval in the structural balance. Retain both original load-error
metrics. Repeat the fine-grid calculation at half the initial pressure to
check the influence of changes in active sites. These checks follow the
initial result and are separate from the original acceptance test.

### Resolution follow-up, 2026-12-30 03:02 UTC

After the paired study, check one more resolution at $n=24$ with impulse
exchange only. Retain the 10 Pa initial pressure, four-period window,
same physical viscosity and all eleven acceptance tests. Report any
reversal in the trends as well as the damping error.

## Measured results

The study used [ASTRA revision 1de93dc](https://github.com/5njtgrv9wn-svg/ASTRA/tree/1de93dcddc890e87efb9ddfe0d5322fea6f550c3/les)
and Terra's production [coupler](../terra/coupling.py). Each method
completed 135, 178, 264 and 351 physical steps, respectively, plus two
half-pressure controls. The inviscid period is 622.890 µs. Each history
ends at the nearest whole time step to four such periods.

All entries except $n$ are percentages. **Loss** is the signed fraction
of initial compression energy dissipated. Negative values indicate growth.
The **frequency** column is the signed error from upward crossings of the
static equilibrium radius, interpolated linearly in each history.
Remaining columns show relative RMS errors. **Load** uses the reference
at the structural endpoint, **mid** at the streaming midpoint. **Wave**
removes the spatial mean pressure independently at each time.

| Exchange | $n$ | Loss | Frequency | Wall | Load | Mid | Pressure | Wave | Velocity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Endpoint | 6 | −69.91 | +0.104 | 32.64 | 20.79 | 20.99 | 23.64 | 42.13 | 28.75 |
| Endpoint | 8 | −42.68 | −0.058 | 22.34 | 14.18 | 13.99 | 16.63 | 30.27 | 21.34 |
| Endpoint | 12 | −22.77 | −0.043 | 14.46 | 8.88 | 8.80 | 10.70 | 17.47 | 14.03 |
| Endpoint | 16 | −14.45 | +0.042 | 11.19 | 6.59 | 6.79 | 7.98 | 11.56 | 10.31 |
| Impulse | 6 | 19.23 | +0.318 | 8.24 | 6.59 | 6.00 | 7.24 | 23.79 | 14.58 |
| Impulse | 8 | 15.66 | +0.057 | 4.73 | 5.44 | 3.79 | 4.38 | 17.45 | 10.23 |
| Impulse | 12 | 11.69 | +0.006 | 2.27 | 3.38 | 1.81 | 2.05 | 8.36 | 5.20 |
| Impulse | 16 | 9.88 | +0.068 | 1.55 | 1.78 | 0.99 | 1.23 | 2.67 | 2.57 |

The endpoint runs missed the wall-motion, wave, velocity and dissipation
targets at every resolution. Pressure also missed at $n=6,8,12$ and load
at $n=6,8$. Impulse exchange missed those first four targets at $n=6$,
then missed wave, velocity and dissipation at $n=8$. At $n=16$ the
impulse result still overestimates dissipation by **2.10 percentage points**,
about 27% of the predicted loss. The small frequency error is not a useful
measure of this discrepancy. Do not infer accurate near-neutral damping
from these four periods.

### Finer grid check

The [separate impulse run](studies/chamber-benchmark-fine.json) used
$n=24$, 6,912 triangles, 59,765 active fluid sites and 523 steps.
Energy loss fell to **8.7437%** against 7.7783% in the radial solution.
The difference is 0.9655 percentage points, still 12.4% of the expected
loss. Wall-motion RMS error fell to 0.618%, load error to 1.344% at
endpoints and 0.432% at midpoints, pressure error to 0.528%, wave error
to 1.834% and velocity error to 1.366%. All eleven checks passed.

Upward crossings gave 1604.702 Hz against 1604.425 Hz, an error of
+0.0173%. Frequency error improved from $n=16$ but remained larger than
at $n=12$. No site changed state. The largest normalized mass, impulse
and structural work defects were $1.91\times10^{-14}$,
$7.61\times10^{-14}$ and $1.04\times10^{-13}$ respectively, rounded up.
The maximum residual ratio was 0.289. This follow-up tested only
the interval treatment.

### Controls and conservation on the paired grids

* The largest mass defect across the eight 10 Pa histories was
  $1.30\times10^{-14}$ of initial mass or less. ASTRA conserves
  $V\bar\rho$ using a global correction near the boundary. Its largest
  single-step intervention was $1.25\times10^{-6}$ of mass or less.
  At $n=16$ with impulse exchange the sum of absolute corrections reached
  $3.06\times10^{-5}$ of mass. A small final defect can coexist with a
  substantial intervention relative to the initial density perturbation
  of $5\times10^{-5}$.
* The linear impulse defect was below $1.52\times10^{-13}$ on the
  prescribed scale after including the moving-domain transport term.
  The numerical momentum is $h^3\sum_{\rm active}\rho_i\mathbf u_i$.
  The defect uses this change plus total wall impulse minus transport.
  The net vector sums can nearly vanish by symmetry, so the radial
  generalized load and work are independent checks.
* Cumulative structural energy minus structural work stayed below
  $1.61\times10^{-13}$ of initial compression energy. Each step took at
  most four trials. The peak residual ratio was 0.200 or less. The
  largest difference between the fluid's committed volume and the volume
  computed from the accepted radius was below $2.2\times10^{-19}$ m³.
  The maximum Mach number was below $2.7\times10^{-5}$.
* The three coarser grids had no covered or uncovered sites. At $n=16$,
  both methods covered 96 sites and exposed 96 during motion. Starting
  at 5 Pa eliminated these changes. The fine-grid losses at 5 Pa were
  −14.460% and +9.882% for endpoint and impulse exchange respectively.
  Doubling the half-pressure wall displacement and comparing it with
  the original history gave a relative RMS difference below 0.030% for
  both methods. At $n=8$ that difference stayed below 0.0011%. These
  controls make finite amplitude and site changes unlikely explanations
  for the sign error in this test.

## What the solvers exchange

The mesh is a cube with $n^2$ quads per side. Map the vertices radially,
split each quad along its first diagonal and scale the entire polyhedron to
$V_0=4\pi R^3/3$. A vertex at $\mathbf X_i$ has displacement
$\mathbf u_i=\mathbf X_i q/R$. The generalized load is
$Q=\sum_i \mathbf F_i\cdot\mathbf X_i/R$, in newtons. Uniform internal
pressure therefore produces $Q=p\,dV/dq$ with
$V=V_0(1+q/R)^3$. The [membrane implementation](../tools/chamber_benchmark.py)
maps one coordinate to all wall vertices for the modal
[Newmark solver](../terra/solid.py). The shape has generalized mass $m$
and stiffness $K$. There are no spurious free nodal coordinates in the solve.

Both methods recompute the fluid from the same committed state at every
trial and use the proposed **endpoint** geometry. The lattice returns
integrated vertex reactions in newtons from momentum crossing the wall
during a streaming step. Let $F_j$ denote their generalized load at the
end of step $j$. The endpoint method supplies $\dot q_j$ to the fluid
and averages $F_j$ with $F_{j-1}$ in the structural work. With impulse
exchange, the fluid sees $(\dot q_j+\dot q_{j-1})/2$ and the solid holds
$F_j$ over that interval. The average-acceleration rule gives

$$
q_j-q_{j-1}=\frac{\Delta t}{2}(\dot q_j+\dot q_{j-1}),\qquad
m(\dot q_j-\dot q_{j-1})
=\Delta t\left[F_j-K\frac{q_j+q_{j-1}}2\right].
$$

Thus both the work of the streaming impulse and the increase in mechanical
energy equal $F_j(q_j-q_{j-1})$ at convergence. In the original method
pressure work can lead or lag the motion even with small iteration errors.
On the **same endpoint history** the difference between the two structural
work quadratures is

$$
-\tfrac12\sum_j(F_j-F_{j-1})(q_j-q_{j-1}).
$$

On the finest endpoint grid this is **+24.41%** of initial energy.
Replacing just the previous mean pressure with its current value at the
new wall area would instead lower the structural work by **69.37%**.
These are diagnostics on a fixed trajectory. The actual impulse solution
changes the velocity supplied to the lattice and recomputes both
the motion and all link forces. It does not modify ASTRA's populations or
its [uniform-pressure split](https://github.com/5njtgrv9wn-svg/ASTRA/blob/1de93dcddc890e87efb9ddfe0d5322fea6f550c3/les/CAVITY.md).

## Independent radial solution

Let $\rho_s$ be membrane density, $t_s$ thickness and $\nu_s$ Poisson's
ratio. Each in-plane strain is $q/R$. Plane stress gives equal biaxial
stresses $E q/[R(1-\nu_s)]$. Integrating the two strain energies and
kinetic energy gives

$$
A=4\pi R^2,\qquad m=A\rho_s t_s,\qquad K=\frac{8\pi E t_s}{1-\nu_s}.
$$

Use fluid density $\rho$, sound speed $a$, kinematic viscosity $\nu$,
bulk modulus $B=\rho a^2$ and initial gauge pressure $p_i$. Write
$s=r/R$, $\theta=at/R$, $\epsilon=p_i/B$ and let $w(s,\theta)$ be radial
fluid displacement in units of $R\epsilon$. Set

$$
\mu=\frac{m}{A\rho R}=1,\qquad \kappa=\frac{KR}{AB}=2,\qquad
\delta=\frac{\nu}{aR}=0.005,\qquad Y=w(1,\theta)=\frac{q}{R\epsilon}.
$$

Dots below denote differentiation in $\theta$, primes in $s$. Equal
isotropic and deviatoric relaxation times
$\tau_b=\tau_s=1/2+\nu/(a^2\Delta t)$ give the leading isothermal
viscous stress $\rho\nu(\nabla\mathbf v+\nabla\mathbf v^\mathsf T)$
[Dellar, equation 25](https://people.maths.ox.ac.uk/dellar/papers/BulkVisc.pdf#page=4).
This includes bulk damping. ASTRA's default $\tau_b=1$ would give a
different material at each resolution here.

By linearized mass and momentum balance, with $Dw=w'+2w/s$,

$$
P=\frac p{p_i}=1-Dw,\qquad
\ddot w=(Dw)'+2\delta(D\dot w)',\qquad
\mu\ddot Y+\kappa Y=P(1)-2\delta\dot w'(1).
$$

The field is regular at the origin. Initially $w=\dot w=0$. The last
equation is the **normal stress** balance, including viscous traction.
The tangential velocity is zero by symmetry. A uniform final dilation
has $Y_{\rm eq}=1/(\kappa+3)$, giving $q_{\rm eq}=0.2$ µm.

### Pressure and velocity modes

Use $w=\sum_i y_i f_i$, where $f_i(s)=j_1(x_i s)/j_1(x_i)$ and $j_l$
is a spherical Bessel function. Then $f_i(1)=1$ and
$Df_i=x_i j_0(x_i s)/j_1(x_i)$ by the
[derivative recurrence](https://dlmf.nist.gov/10.51.E2).
The lossless eigenproblem, including the membrane, gives

$$
(\kappa-\mu x_i^2)j_1(x_i)+x_i j_0(x_i)=0.
$$

Find the positive roots between consecutive zeros of $j_1$, starting
at the origin. The first is $2.01743106$. Integrating by parts gives the
orthogonal mass and stiffness forms, with one unit wall value for each mode,

$$
\mu+\int_0^1s^2 f_i f_j\,ds=b_i\delta_{ij},\qquad
\kappa+\int_0^1s^2 Df_i Df_j\,ds=b_i x_i^2\delta_{ij},
$$

$$
b_i=\mu+\frac12\left[1-\frac{j_0(x_i)j_2(x_i)}{j_1(x_i)^2}\right].
$$

The last integral for modal mass follows by differentiating
$s^3[j_1(x_i s)^2-j_0(x_i s)j_2(x_i s)]/2$. The viscous matrix follows
from the radial and two circumferential strain rates,

$$
C_{ij}=2\delta\int_0^1(s^2 f_i'f_j'+2 f_i f_j)\,ds
      =2\delta[b_i x_i^2\delta_{ij}-(\kappa+2)].
$$

Indeed, the difference between the two integrated strain forms before
multiplication by $2\delta$ is the endpoint contribution
$[2 s f_i f_j]_0^1=2$. A unit initial pressure performs one unit of
virtual work in every wall-normalized mode, giving

$$
b_i\ddot y_i+\sum_j C_{ij}\dot y_j+b_i x_i^2 y_i=1.
$$

The tool subtracts the equilibrium solution, scales each variable by
the square root of its energy coefficient and advances the resulting
linear system by matrix exponential. It reconstructs pressure from
$1-Dw$, velocity from $a\epsilon\dot w$, and the generalized traction
from $\mu\ddot Y+\kappa Y$. The latter converges faster than differentiating
the velocity on the boundary. At $n=16$, doubling 96 to 192 modes changed
wall-motion RMS by $5.1\times10^{-8}$ relative to the oscillatory scale,
load by $2.1\times10^{-7}$ or less, pressure by 0.025% and the
pointwise boundary stress estimate by 0.215% or less.

An independent [test](../tests/test_chamber_benchmark.py) checks the
first damped pole directly. For time dependence $\exp(z\theta)$, set
$b=1+2\delta z$ and $x=-iz/\sqrt b$. The radial PDE and membrane balance
give $\mu z^2+\kappa+b x j_0(x)/j_1(x)-4\delta z=0$.
At the root $z\approx-0.00452102+2.01743448i$, the modal dynamic matrix
approaches singularity. Other tests integrate mass, strain rate, stiffness
and energy directly by radial quadrature.

### Energy and error measures

With $E_0=V_0p_i^2/(2B)$, the mechanical and acoustic energy identity is

$$
\frac{\mathcal E}{E_0}
=1-6Y+3\sum_i b_i(\dot y_i^2+x_i^2y_i^2),\qquad
\frac{d}{d\theta}\frac{\mathcal E}{E_0}
=-6\dot{\mathbf y}^{\mathsf T} C\dot{\mathbf y}.
$$

The structural part is $3(\mu\dot Y^2+\kappa Y^2)$. For ASTRA use the
actual structural energy and add
$V\,\mathrm{mean}_{\rm active}(\rho|\mathbf v|^2+p^2/B)/2$ in joules
with reference $\rho$. This matches the small-signal continuum energy
and measures the effect of viscous and numerical losses together.
It is not an identity for nonlinear lattice energy.

For each field compare the squared error averaged over active sites and
summed over physical endpoints after release. Divide by the same sum for
the reference field and take the square root. The wall-motion denominator
uses the displacement from static equilibrium. Frequencies compare
crossings of the sampled multimode response with those of its reference
at the same times. Lattice sites outside the nominal radius, if any,
would use the analytical surface limit. None occurred in these runs.
The time step, curved surface and lattice all refine together. They cannot
be assigned separate convergence rates from this study.

## Reproduce the comparison

From the Terra source tree, use a fresh output directory. The analytical
calculation uses NumPy and SciPy. The plot uses the optional `plots` extra.

```sh
python -m tools.chamber_benchmark --dry --out runs/sphere/radial.json
python -m pytest -q tests/test_chamber_benchmark.py -m "not astra"
python -m tools.chamber_benchmark --plot-from docs/studies/chamber-benchmark.json \
  --out runs/sphere/profiles.png
```

With [ASTRA built and on the Python path](../README.md#add-astra-for-physical-time-flow),
one worker and a new report path, run

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_chamber_benchmark.py -m astra
python -m tools.chamber_benchmark --out runs/sphere/paired.json
python -m tools.chamber_benchmark --grids 24 --scheme impulse --summary-only \
  --out runs/sphere/fine.json
```

Use `--grids 6 8` for a quick check or `--scheme impulse` to run only
the interval treatment. The [driver](../tools/chamber_benchmark.py) keeps
both the failed and passing criteria in the paired report. Per-grid
summaries include mass intervention, exchange work, impulse, pressure
variation and half-pressure checks where applicable. The finest grid also
keeps every accepted wall motion, load and energy sample and both radial
profiles. The [archived report](studies/chamber-benchmark.json) records
source and binary digests. Rebuilding on another platform may change the
binary digest and the last digits of computed values.
