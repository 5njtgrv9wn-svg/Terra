# Can the flow supply the work in a measured stall oscillation?

The AGREE v2 wing sustained a pitching oscillation. Its published motion and
reconstructed moment imply **+3.418 J of fluid work per cycle**. Here the
measured angles prescribe the motion of an ASTRA section. This tests whether
the aerodynamic solver can supply the necessary energy along that path.
Neither the moment data nor the work target enters the fluid calculation.
The known motion calls the sharp-wall fluid trial and commits each step
directly. No structural iteration is needed in this prescribed test.

![The published moment loop compared with simulated cycles and independent static pressure data](figures/agree.png)

## Results

Doubling the resolution from 20 to 40 cells per chord changes the sign
of the mean work. The 40-cell calculation supplies **4.38%** of the
inferred work. Five of six cycles have positive work, but even the
largest falls well short of the mechanical loss. At 80 cells/chord
the tunnel approximation fails. In the separate static test the
finest grid captures only 25.7% of the measured low-angle lift. The
[derived summary](studies/agree.json) retains every cycle, the pressure
checks and source hashes.

| Cells/chord | Mean work (J) | Six-cycle range (J) | First moment harmonic, amplitude | RMS moment error over phase |
| ---: | ---: | ---: | ---: | ---: |
| Experiment | +3.418 | Phase average only | 0.24907 | — |
| 20 | −0.016 | −0.086 to +0.024 | 0.00090 | 0.2243 |
| 40 | +0.150 | −0.046 to +0.312 | 0.02956 | 0.2106 |
| 40, lower lattice speed | +0.062 | +0.053 to +0.078 | 0.02562 | 0.2162 |

At 40 cells/chord the aerodynamic first-harmonic torque amplitude is
1.89 N m versus the reference 15.95 N m. Its phase leads the reference
by 31.8° on the assumed clock. At 3.5 Hz the flow supplies an average
0.524 W, compared with 11.96 W inferred from the experimental loop.
Subtracting nominal mechanical damping leaves a deficit of 3.20 J per
cycle. This energy balance is conditional on the imposed path.

The tunnel symmetry checks passed at 20 and 40 cells/chord. During the six scored
cycles the RMS normal speed at the nominal walls stayed below
$9\times10^{-10} U$ and the RMS mirrored moment mismatch below
$8\times10^{-9}$. Peak sampled local lattice Mach numbers rose from
0.159 to 0.211 and maximum sampled density departures from 1.11% to
2.15%. These are sampled extremes. Neither number establishes that
compressibility errors in the unsteady loads are small.

Reducing the lattice speed at 40 cells/chord passes the same symmetry
checks and lowers the sampled peak Mach number to 0.103 and the density
excursion to 0.425%. The cycle work is more repeatable, with all six
values positive, but the mean supplies only **1.82%** of the reference
work. The moment phase error rises to 40.1°. In particular, even at the
same spatial resolution the quarter-chord work changes sign. The
change in mean work is smaller than the baseline cycle range.

### The 80-cell tunnel calculation fails its symmetry checks

The nominal slip walls in this calculation rely on a mirror-image
foil maintaining reflection symmetry. During the six
scored cycles, RMS wall-normal velocity reached **0.113 U** and
the RMS difference of elastic-axis moment coefficients reached
**0.122**, both above the 0.01 limits. The peak sampled local Mach
number was 0.296 and the maximum sampled density excursion 4.48%.
We exclude this orbit from the comparison table and the pitch panels.
The [summary](studies/agree.json) retains it with
`passes_tunnel_check: false`.

Looking back through the unscored startup, the RMS moment difference
grew from $9.5\times10^{-6}$ over the first pitching cycle to 0.0021 and
then 0.064. The failure thus predates the scoring window. For diagnosis
only, the raw six-cycle work means are +0.214 J on the original body and
+0.734 J on the mirror, obtained by adding or subtracting one half
of the recorded signed moment difference before integration. Their
average +0.474 J cannot establish a resolution trend for the tunnel.

A separate [single-foil control](agree-slip.md) enforces reflection at
both walls at every time step. At 80 cells per chord it gives +0.324 J
per cycle, with individual cycles ranging from −1.537 to +1.123 J.
The wider spread on refinement precludes a claim of convergence.

### Independent static pressure measurements

The static triples give lift, **pressure drag** and quarter-chord moment
coefficients. Each experimental point is a separate pressure measurement.
The three targets were chosen as the nearest points to 4°, 16° and 20°
on the initial increasing-angle sweep. The file contains other angles and
a second branch. The calculations use the actual recorded angles.

| Incidence | Measured | 20 cells/chord | 40 cells/chord | 80 cells/chord |
| ---: | ---: | ---: | ---: | ---: |
| 4.18185° | 0.674, 0.014, −0.068 | 0.082, 0.042, −0.002 | 0.086, 0.041, −0.003 | 0.173, 0.044, −0.022 |
| 15.84379° | 1.097, 0.069, −0.063 | 0.566, 0.224, −0.014 | 0.981, 0.305, −0.140 | — |
| 20.24546° | 0.750, 0.315, −0.134 | 0.817, 0.355, −0.073 | 1.104, 0.461, −0.174 | — |

At 4.18185°, the four consecutive lift estimates at 40 cells/chord are
0.073, 0.087, 0.091 and 0.092. At 80 cells/chord the range is
0.170 to 0.175, still far below 0.674. Using the full reaction
instead of pressure gives 0.170. The table below compares drag from the **same runs**
at both pressure offsets with extrapolated and total drag. The final
column is the difference between total and extrapolated drag.

| Cells/chord | Pressure at 1.5h | Pressure at 2.5h | Extrapolated | Total | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.0434 | 0.0444 | 0.0419 | 0.1390 | 0.0971 |
| 40 | 0.0477 | 0.0525 | 0.0406 | 0.1140 | 0.0734 |
| 80 | 0.0527 | 0.0586 | 0.0439 | 0.0913 | 0.0474 |

The total drag falls as the grid is refined, while the pressure
estimate stays around three times the measured 0.0141. A reduction
in their difference does not resolve either the drag or the missing
lift. Only this low-incidence static point was run at 80 cells/chord.
In a [matched closure comparison](agree-closure.md), WALE raises
the 40-cell static pressure lift to 0.1275. It fails a stress check
during pitch startup. The last accepted wake shows loss of spanwise
symmetry. The earlier records do not preserve spanwise velocity
separately, so they cannot exclude this failure mode retrospectively.

At 15.84° the 40-cell lift is closer to the measured value. But its
pressure drag is over four times the reference and the magnitude of
its quarter-chord moment more than twice as large. The four-block
ranges for lift, drag and moment are 0.0018, 0.0010 and 0.0012. A
stable mean lift alone would miss these errors.
At 20.25° all three absolute errors **increase** as the resolution
changes from 20 to 40 cells/chord.

## What the experiment supplies

The data, selected static points and experimental curves are adapted from
Dimitris Gkiolas and Marinos Manolesos, *Experimental Database of Gust
Induced Stall Flutter*, [AGREE v2, Zenodo (2026)](https://doi.org/10.5281/zenodo.21827701),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[authors' guide, pp. 4–8](https://zenodo.org/records/21827701/files/Experimental%20Database%20of%20Gust%20Induced%20Stall%20Flutter_v2.pdf?download=1)
gives the geometry, apparatus, reference conditions and data reduction.
The angular fit, integrations, pressure extrapolations, numerical values
and comparisons here are our calculations.

* **Dynamic.** A 0.50 m chord, 1.37 m span NACA 64-418 wing rotates
  about a spanwise axis. We take the reported coordinates $(0.35c,0.016c)$
  from the leading edge along and above the chord. At 17.9 m/s, dynamic
  pressure 187 Pa and $Re=580\,000$, the rig had a zero-flow setting of
  16.6° and equilibrium at 17.1°. The authors report 3.5 Hz after manual
  excitation. Four 7 Hz gusts induced a sustained response at this speed.
  We examine only the developed orbit. The published gust velocity record
  was measured without the wing.
* **Static.** The guide specifies $Re=500\,000$, free transition without
  trips, 10,000 pressure samples at 400 Hz per incidence and moments about
  $c/4$. The related [NTUA experiment, §§2–3.1](https://doi.org/10.3390/fluids6110394)
  reports midspan pressures, the same lift peak of 1.129 at 13.8° and
  corrections for blockage and streamline curvature. The v2 guide does
  not spell out the static wall corrections. We infer that the corrected
  pressure data are best compared in a wide domain. That earlier paper's
  1.390 m span and 5 mm tip gaps differ from v2. All dynamic work here uses
  1.37 m. Double stall and intermittent separation are discussed in the
  [author's thesis](https://phdtheses.ekt.gr/eadd/handle/10442/51200).
* **Rig.** The single rotational degree of freedom has inertia $I=0.728$
  kg m², damping $C=5.71$ N m s/rad and stiffness $K=254$ N m/rad. These
  give a dry natural frequency of 2.973 Hz. The authors infer dynamic
  aerodynamic torque from measured pitch using
  $M=I\ddot\alpha+C\dot\alpha+K(\alpha-\alpha_0)$, filter it and average
  over 360 cycles using the instantaneous Hilbert phase. The torque
  therefore depends on the structural model and measured motion. The
  separate static pressure data provide an independent aerodynamic check.

## Reconstructing the motion

Keep the 294 upstroke and 295 downstroke rows in their published order,
including small local reversals near the extrema. Join the last point to
the first. The trapezoidal sum $\oint C_{M,e}\,d\alpha$ in radians is
+0.05336408. Multiplication by $qc^2 b=64.0475$ N m gives +3.41784 J.
This geometric integral needs no clock. A constant torque or conservative
spring contributes zero around a closed path.

The files give angle and moment, without a timestamp for each row.
Assume $589$ uniform phase bins, $\phi_j=2\pi j/589$, and a constant
$\dot\phi=2\pi(3.5\,\mathrm{Hz})$. The motion **uses the angle column
alone**. Keep the mean and five Fourier harmonics, the highest integer
multiple below the 20 Hz angle-filter cutoff. Differentiate the series
analytically. The measured angle range is 11.2132° to 21.7149°. The fit
has mean 16.6554°, fundamental amplitude 5.2574°, RMS residual 0.01124°
and maximum residual 0.08369°. The reported potentiometer accuracy is
±0.178°. Fitting the angular coordinate this closely does not establish
that the inferred phase rate or angular acceleration is accurate.

**Post hoc consistency check.** At the nominal rate the prescribed motion
loses $C\int\dot\alpha^2dt=3.34956$ J per cycle to damping, about 2%
below the reconstructed work. Reapplying the rig equation with 16.6° as
the neutral angle gives RMS moment-coefficient mismatch 0.0640 and
correlation 0.969. Keeping one angle harmonic gives 3.32150 J and RMS
mismatch 0.1330. These checks use the reconstructed motion and rig
parameters, without refitting frequency, damping or moment.

## Airfoil, tunnel and numerical model

The source contour is the [UIUC NACA 64(3)-418 file](https://m-selig.web.engr.illinois.edu/ads/coord/naca643418.dat).
Its 26 paired upper and lower station/ordinate rows match the
NACA $64_3$-418 table in Abbott, von Doenhoff and Stivers,
[NACA Report 824](https://ntrs.nasa.gov/citations/19930090976)
([coordinate table](https://brlcad.org/docs/Official%20Reports/Public%20Release/99-Misc/1945-01%20Summary%20of%20Airfoil%20Data%20NACA-TR-824.pdf#page=109))
at the printed precision of 0.001% chord. The optional data regression
checks the paired table against an independent digest of those entries.
The physical machined surface was unavailable.

Use $\sqrt{(x_u+x_l)/(2c)}$ as parameter on each side. Interpolate
both coordinates by cubic splines with natural trailing end. At the nose,
the first interval uses a quintic with matching position and first two
derivatives at its other end. The leading-edge radius is $0.02208c$ and
the slope of its radius through the leading edge is 0.168. Split each
source interval into four straight panels, keep all 50 unique knots and
close the trailing edge without a cap. The resulting 200-vertex contour
has positive signed area $0.112515c^2$, maximum vertical thickness
$0.180011c$ and $x_{\min}=-0.000320c$ due to the inclined nose radius.

Use one periodic span plane with uncapped matching rings one lattice
spacing apart, a sharp exterior wall and recursive D3Q19 collision with
Smagorinsky coefficient 0.16. The duct-length direction is $x$, span is
$y$ and lift acts along $+z$. Use SI fluid density $2q/U^2=1.16725$
kg/m³ and $\nu=Uc/Re=1.54310\times10^{-5}$ m²/s. Holding those inferred
properties for the static points gives $U=15.4310$ m/s. Set $h=c/n$,
uniform inflow, characteristic outlet, and $U\Delta t/h\leq0.05$. Round
the dynamic period up to an even number of steps. The nominal lattice
Mach number is about 0.0866.

**Time and compressibility control.** From the guide's 99.5 kPa and
the inferred density, a [perfect-gas estimate](https://www.grc.nasa.gov/WWW/K-12/airplane/Images/naca1135.pdf#page=8)
$a=\sqrt{1.4p/\rho}$ gives 345.5 m/s and a tunnel Mach number of 0.0518.
In the lattice model $a=h/(\sqrt{3}\Delta t)$, about 207 m/s on the
baseline orbit. Reducing the 40-cell target lattice speed from 0.05
to 0.025 gives about 413 m/s, bracketing the physical value. This
control also changes the lattice relaxation time and time step, so
any change in the moment loop combines those effects. The grid,
physical Reynolds number, motion and scored duration stay fixed.
The reduced-speed 40-cell control and baseline 80-cell orbit have the
same physical step and exactly 16,366 steps per cycle. Their spatial
resolution, lattice Mach numbers and relaxation times differ.
We added the reduced-speed run and the 80-cell comparisons after
reviewing the first two grids. The dashed work trace shows the speed
control. The moment-loop panel uses the baseline lattice speed.

* **Dynamic tunnel estimate.** The wing was vertical in a 1.80 m wide,
  1.40 m high, 3.75 m long test section. Use $-2.5c\leq x\leq5c$
  relative to the pivot and a centered width $H=1.8$ m. Reflect the
  foil and its motion across $z=H/2$ in a periodic box of height $2H$.
  Reflection symmetry approximates slip walls at $\pm H/2$. Reverse
  the reflected triangles and transform both forces back to the original
  frame before averaging. Accept this approximation only if the scored
  RMS wall-normal velocity divided by $U$ and the RMS difference between
  reflected and original elastic-axis moment coefficients are **each
  below 0.01**. The latter uses every step. The former samples both walls
  across $x$ every $10n$ steps and at the end. These criteria, chosen
  before the production runs, test symmetry alone.
* **Static wide estimate.** Use $-4c\leq x\leq8c$ and one profile
  in a $12c$ transverse period. The lateral images and axial boundaries
  remain finite. The v2 comparison omits tunnel boundary layers,
  corner fillets, gust vanes, incoming turbulence and end leakage.

A single plane cannot resolve three-dimensional turbulent separation.
The nose radius spans 0.442, 0.883 and 1.766 lattice intervals at
20, 40 and 80 cells per chord. Neither a resolved viscous sublayer nor natural
transition is demonstrated. These section tests probe load and work
errors. They cannot establish a free flutter threshold, limit-cycle
amplitude or a three-dimensional LES prediction.

## Loads and scoring protocol

The incident velocity rises over $10c/U$ with a half-cosine. Hold the
initial profile fixed for $20c/U$ including startup. For the orbit,
start at the fitted mean, increase the angular departure from it by
$10s^3-15s^4+6s^5$ over the first period, with $s$ the elapsed fraction
of that period, and allow two more complete periods for transients.
Score all six subsequent periods. Static runs instead average a further
$20c/U$ (about 0.648 s). Show four consecutive block means to assess
variability. This averaging time is short relative to 25 s in the
experiment. Ranges here are descriptive and give no confidence limits.

For positive nose-up angle, current coordinates relative to the elastic
axis satisfy $\mathbf v=\dot\alpha(z,0,-x)$. Compute
$M_y=\sum_i(z_iF_{ix}-x_iF_{iz})$ from sharp-surface reactions and check
$M_y\dot\alpha\Delta t$ against ASTRA wall work on every accepted step.
Scale one plane from width $h$ to $b=1.37$ m once. Verify signed work
using the closed trapezoidal loop of each cycle, the continuous trapezoid
including the preceding endpoint and the sum of ASTRA endpoint work.
Raw work uses every step. Average the numerical samples nearest each of
the 589 phase centers for the plotted loop and RMS errors. Compare the
first complex harmonic on the original schedules with no phase shift.

Static pressure coefficients use only gauge pressure. At each of two
Gauss points per panel, bilinearly sample $p_1,p_2$ at outward distances
$1.5h,2.5h$. Reject stencils containing solid cells. Use $2.5p_1-1.5p_2$
for the wall estimate and keep $p_1$ separately to show sensitivity.
Even the first sample is 3.40 nose radii from the surface on the 20-cell
grid and 1.70 radii away at 40 cells/chord.
Integrate $(dF_x,dF_z)=p(-dz,dx)$ per unit span and take the moment
about the rotated quarter chord. Sample every $n/2$ steps. Report the
total reaction separately because it includes tangential forces.
The two pressure estimates come from the fluid adjacent to the wall.
No surface pressure transducer is modeled. The difference between the
total reaction and the pressure estimate also contains discretization
and extrapolation errors and cannot isolate skin friction. Dynamic
work uses the full reaction and has no pressure-only history.
The tests use an affine pressure field with an exact integral and check
the moment arm, signs and rigid-wall virtual work independently.

## Additional diagnostics after the first grid

To separate work caused by moving the moment reference, use the identity
$M_e=M_{1/4}+z_qF_x-x_qF_z$, with the **moving** quarter-chord point
relative to the pivot. The quarter-chord work changes sign and the
lift-arm work falls as resolution increases. At 20 cells/chord the
complex fundamental varies by RMS 0.00676 between cycles, larger than
the amplitude of its mean. Its phase is poorly determined.

| Cells/chord | Quarter-chord work (J) | Lift-arm work (J) | Drag-arm work (J) |
| ---: | ---: | ---: | ---: |
| 20 | −0.33367 | +0.31669 | +0.00074 |
| 40 | +0.04938 | +0.10271 | −0.00248 |
| 40, lower lattice speed | −0.04821 | +0.11238 | −0.00184 |

The first harmonic supplies almost all the published net work. For a
periodic polygon sampled at $N$ indices, write $\hat m_j$ and $\hat a_j$
for the positive-frequency complex amplitudes of moment coefficient and
angle in radians, each computed as $2/N$ times the discrete Fourier
transform. The trapezoidal work equals the sum over $0<j<N/2$ of

$$
W_j=qc^2 b\,\frac{N}{2}\sin(2\pi j/N)\,
\operatorname{Im}(\hat m_j\hat a_j^*).
$$

This follows from pairing each moment sample with half the difference
between its next and previous angles. The reference has $W_1=+3.42008$
J and only +0.00490 J in the sum above mode 5. The corresponding
20- and 40-cell fundamentals supply −0.00099 J and +0.15291 J.
Truncating the input angle
therefore loses little area **if the same source moments are held fixed**.
The unsteady aerodynamic response itself can still depend on these
higher harmonics.

The same Fourier components separate a moment in phase with
displacement from one in phase with velocity. For the convention
$a=\operatorname{Re}(\hat a_1 e^{i\omega t})$ at the fundamental,
define $Z=qc^2b\,\hat m_1/\hat a_1$. Its real part measures the
torque per radian in phase with pitch. A positive imaginary part
supplies work. The corresponding velocity coefficient is
$\operatorname{Im}(Z)/\omega$. This ratio uses a finite-amplitude
periodic motion. It is not a derivative about an equilibrium.

| Source | In phase (N m/rad) | In quadrature (N m/rad) | Velocity coefficient (N m s/rad) |
| --- | ---: | ---: | ---: |
| Nominal rig requirement | −98.07 | +125.57 | 5.710 |
| Experimental loop | −116.21 | +129.30 | 5.880 |
| 20 cells/chord | +0.63 | −0.04 | −0.002 |
| 40 cells/chord | −19.81 | +5.78 | 0.263 |
| 40, lower lattice speed | −17.71 | +2.48 | 0.113 |

The first row uses $K-I\omega^2+iC\omega$ at the nominal frequency.
For each other row take the ratio of the first nonzero Fourier
coefficients of the moment and angle sequences. For the numerical
sequences first average the six cycles at corresponding steps, before
phase binning. At 40 cells/chord both moment components are small.
The inferred and nominal rig values differ even on the measured
orbit. The assumed clock and reconstruction limit the precision of
this comparison.

For a separate timing check, consider only the update on a
[persistently cut link](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/SURFACE.md#geometry-and-time-interpolation).
For fixed spatial input $s_j$ the reflected value satisfies
$g_j=(s_j+g_{j-1})/2$. Its response to a harmonic with $N$ steps per
period is $1/(2-e^{-2\pi i/N})$. At 40 cells/chord the gain at
3.5 Hz is 0.9999994 with a lag of 0.044°. That direct lag is small
relative to the measured phase error. In the actual solver $s_j$
depends on the flow, and cuts appear and disappear. This check
cannot clear the wall treatment of errors in the evolving flow.

At 20 and 40 cells/chord, steps with at least one newly covered or
uncovered site account for 1.88% and 3.75% of the scored samples.
Their signed mean contributions to endpoint work are −0.00096 J
and +0.00986 J per cycle. This bookkeeping misses any influence of
a crossing on later steps. The largest discrepancy between the
closed and endpoint integrals on either grid was below
$1.5\times10^{-7}$ J per cycle. The reported wall mass error is the
[pre-correction drift](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/SURFACE.md)
for the modeled plane, including both images in the tunnel.

An independent sign check uses the 26 mean-line knots and
[thin-airfoil theory](https://ocw.mit.edu/courses/16-100-aerodynamics-fall-2005/ff4a132896f0cf896b9f82929a55a40a_16100lectre16_cg.pdf).
For $x/c=(1-\cos\theta)/2$, integrate
$I_j=\int_0^\pi (dz/dx)\cos(j\theta)\,d\theta$ exactly on each straight
segment. Then $\alpha_{L=0}=(I_0-I_1)/\pi$,
$C_L=2\pi(\alpha-\alpha_{L=0})$ and
$C_{M,1/4}=(I_2-I_1)/2$. At 4.18185° the thin, attached model gives
$C_L=0.800$ and $C_{M,1/4}=-0.085$, consistent in sign with the data.
At 20 cells/chord the total reaction gives $C_L=0.078$ and the near
pressure sample gives 0.065. Changing only the pressure extrapolation
cannot recover the observed lift.

Transferring the static pressure loads to the elastic axis is informative
near stall. The experimental values imply $C_{M,e}$ of +0.0484 and
−0.0534 at 15.84379° and 20.24546°. The extrapolated estimates at 20
cells/chord give +0.0458 and +0.0152. The first value is close in spite
of the lift error. The second is sensitive to the stencil, with −0.0290
from the nearer pressure alone. At 40 cells/chord the estimate at
15.84379° is already −0.0377. The mean resultant intersects the chord at
$x/c=0.386$ versus 0.308 from the experiment, using
$x/c=0.25-C_{M,1/4}/(C_L\cos\alpha+C_{Dp}\sin\alpha)$. That moves the
load to the other side of the pivot. At 20.25° the 40-cell
$C_{M,e}=-0.0549$ looks close to the reference value because errors
in resultant and moment arm compensate. These static points cannot
predict the time lag or hysteresis at the higher dynamic Reynolds number.

## Reproduce

Use [ASTRA f8b988c](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les)
and a Terra environment with test and plot extras. The first command
that contacts the data hosts requires curl. It downloads the guide,
three AGREE tables and the UIUC file into the local run directory.
It verifies SHA-256, refuses changed files and never overwrites them.
Keep the downloaded files local. To use an existing copy, omit
`--download` and store the v2 PDF as `guide.pdf`.

```sh
make -C ../ASTRA-LES les
export PYTHONPATH="$(cd ../ASTRA-LES/les && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tools.agree_data --download --summary runs/agree/reference.json
python -m pytest -q tests/test_agree.py
for n in 20 40
do
    for condition in orbit static4 static16 static20
    do
        nice -n 19 python -m tools.agree_orbit "$condition" "$n" "runs/agree/results/$condition-$n"
    done
done
python -m tools.agree_analysis runs/agree/results/*-20 runs/agree/results/*-40 \
    --summary runs/agree/first-lot.json --figure runs/agree/first-lot.png
nice -n 19 python -m tools.agree_orbit orbit 40 runs/agree/results/orbit-40-half --lattice-speed 0.025
nice -n 19 python -m tools.agree_orbit orbit 80 runs/agree/results/orbit-80
nice -n 19 python -m tools.agree_orbit static4 80 runs/agree/results/static4-80
python -m tools.agree_analysis runs/agree/results/*-20 runs/agree/results/*-40 \
    runs/agree/results/orbit-40-half runs/agree/results/*-80 \
    --summary runs/agree/summary.json --figure runs/agree/comparison.png
```

Each case requires a fresh output path. Histories, pressure samples and
field checks are in `series.npz` with column names and source
hashes in `meta.json`. The analysis rejects pilot or incomplete
results, inconsistent build signatures, bad digests and truncated schedules.
Binary hashes and individual flow histories may vary across platforms.
For timing only, add `--pilot` on a separate path. It uses a
rapid 128-step inlet ramp and 320 steps in total.
