# Which part of the section load does work?

**At 9 m/s the pitch moment leads the imposed pitch with both marker
methods and lags it with the sharp surface.** This changes the sign of
the pitch work even when the body never changes lattice occupancy.
Static lift bias alone cannot explain that result. The marker load has
a large unsteady component outside the driven frequency. The sharp
result changes abruptly when the motion crosses a lattice row. Neither
response is a converged estimate of physical aerodynamic damping.

The primary study uses 33 prescribed trajectories. Nine subsequent
checks include a [pair straddling the first site change](harmonic-orbits.md#first-change-of-interior-sites).
Work switches from +0.298 to −0.138 between 98% and 102% of the
geometric threshold. Only 0.39% of that difference accumulates on
the actual switching steps.

![Heave, pitch and combined work for three wall methods, five motions and a thin-plate comparison](figures/harmonic-section.png)

## Primary results

Positive work transfers energy to the body. Each value below is work
per cycle divided by $\pi q S c A^2$. Heave and pitch come from separate
prescribed motions. Mixed work combines their complex gains on an orbit
where heave leads pitch by a quarter cycle. The static column estimates
just the part of that mixed work caused by translation across the grid
at fixed incidence. A real translation law contributes **zero** pure
heave work and **zero** pure pitch work.

| Speed | Cells/chord | Wall | Heave | Pitch | Mixed | Static part of mixed |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 6 | 24 | Roma | −0.787 | −0.033 | +0.702 | −0.129 |
| 6 | 24 | Sharp | −0.602 | −0.165 | +0.562 | +0.147 |
| 6 | 24 | Bao 5 | −1.335 | −0.070 | +0.475 | +0.030 |
| 6 | – | Thin plate | −1.134 | −0.580 | +0.172 | 0 |
| 9 | 24 | Roma | −0.520 | +0.031 | +1.025 | −0.130 |
| 9 | 24 | Sharp | −0.231 | −0.109 | +0.829 | +0.147 |
| 9 | 24 | Bao 5 | −0.823 | +0.111 | +0.970 | +0.036 |
| 9 | 32 | Roma | −0.925 | +0.049 | +0.949 | −0.088 |
| 9 | 32 | Sharp | −0.029 | −0.147 | +0.749 | +0.116 |
| 9 | 32 | Bao 5 | −0.926 | +0.081 | +0.861 | +0.014 |
| 9 | – | Thin plate | −0.771 | −0.425 | +0.471 | 0 |

At 9 m/s and 24 cells per chord the real part of the lift gain from
heave is +0.567 for Roma, +0.665 for sharp and −0.633 for Bao 5.
The corresponding [static](grid-phase.md) and [marker](marker.md)
estimates are +1.114, +1.741 and −0.008. The differing magnitudes make
a correction based on static lift alone hazardous. At that operating point, the
Roma minus sharp static mixed work is −0.277 while the full mixed
difference is +0.196.

![Real and imaginary parts of the complex gains at 9 m/s, compared with a thin plate and the static translation response](figures/harmonic-section-complex.png)

### Can two independent motions predict the combined load?

At 9 m/s and 24 cells per chord, use independent combined-motion
histories at the nominal amplitude. The load error is the Euclidean
norm of the complex prediction error for the two force coefficients
divided by the norm measured in the combined run.

| Wall | Predicted work | Measured work | Relative load error |
| :--- | ---: | ---: | ---: |
| Roma | +1.0252 | +1.0237 | 0.970% |
| Sharp | +0.8291 | +0.8291 | 0.00093% |
| Bao 5 | +0.9698 | +0.8965 | 5.59% |

The apparent agreement in total work hides substantial sensitivity.
At four times the amplitude the **predicted** sharp mixed work is
−0.490. In each of the large pure-motion runs, 12 sites change status
over the three measured periods, counting repeat changes of the same
site. At nominal amplitude there are none. In pure heave the peak
translation increases from 0.006 to 0.024 cell across the first
threshold at 0.01143 cell, and sharp heave work changes from −0.231
to −2.130. The static estimate of the mixed contribution is still
positive, +0.289, with a bracket of +0.288 to +0.290. At nominal
amplitude and a mean offset of +0.030 cell, with no row changes, sharp
heave work is −0.086. The corresponding centered Roma values at
nominal and fourfold amplitude are −0.520 and −0.534.

### How repeatable is the pitch work?

The residual is measured after removing the mean and the fitted
fundamental from the three late periods. Express its RMS as a fraction
of the RMS about the mean. The table shows pitch work for 9 m/s, its
range across the last three individual periods, and the fraction for
the pitch **moment**. The spectral bins below are exploratory.

| Cells/chord | Wall | Previous two | Last three | Individual range | Residual |
| ---: | :--- | ---: | ---: | :--- | ---: |
| 24 | Roma | +0.027 | +0.031 | +0.025 to +0.042 | 92.8% |
| 24 | Sharp | −0.109 | −0.109 | −0.109 to −0.109 | <0.01% |
| 24 | Bao 5 | +0.133 | +0.111 | +0.026 to +0.205 | 98.8% |
| 32 | Roma | +0.052 | +0.049 | +0.039 to +0.061 | 95.3% |
| 32 | Sharp | −0.147 | −0.147 | −0.147 to −0.147 | 0.04% |
| 32 | Bao 5 | +0.057 | +0.081 | +0.006 to +0.159 | 96.5% |

With a Hann window on these residuals, the largest Roma moment bins
move from 499 to 611 Hz with refinement, and Bao 5 from 98 to 121 Hz.
Bin spacing is 4.67 Hz. The Roma peak remains near 0.01 cycles per
step. At 24 cells per chord its residual RMS grows roughly 64-fold
between the first and third late pitch periods. The fundamental
projection still measures the actual work on a prescribed harmonic.
These short runs cannot distinguish a physical wake mode from a grid or
boundary effect. At 6 m/s, Bao 5 pitch work even changes sign between
individual periods. At 9 m/s, shifting its center by +0.030 cell leaves
a late mean of −0.0003 with individual periods from −0.036 to +0.070.
The [smoother static response](marker.md) therefore gives no guarantee
of improved dynamic loads.

For all 33 histories the largest absolute change in the normalized
work under a half-step phase shift is 0.00156 or less. Switching to
trapezoidal force–displacement work changes it by less than 0.00090.
Neither operation accounts for the main pitch discrepancy. The nine
field samples per run reach Mach 0.1403, fractional density departure
0.0397 and a peak subgrid to molecular viscosity ratio of 68.9.
Peak values between frames are unknown. This one-span-cell calculation
cannot resolve 3-D turbulence.

## Additional test after inspecting the amplitude effect

The sharp prediction at fourfold amplitude changed sign. We therefore
ran **one extra** combined case at that amplitude, keeping the same
frequency, phase and component ratio. The [direct test](studies/harmonic-crossing.json)
gives −0.408, against −0.490 from superposition. The normalized complex
load error rises to 14.7%, compared with 0.00093% at nominal amplitude.
There were 12 site changes in the three late periods. The measured sign
reversal survives the direct check. The precise two-column prediction
does not transfer across this change in wall occupancy.

The [wing-orbit comparison](harmonic-orbits.md) examines this amplitude
limitation on the actual spring trajectories. It also reports how much
of the Roma–sharp difference comes from pitch, heave and cross terms.

## Measurement plan

The [static translation test](grid-phase.md) found substantial lift at
small lattice offsets. A static force depending only on heave cannot do
net work on a closed heave cycle. A moment depending on heave can do work
on a pitch cycle if pitch and heave have different phases. This study
measures the **complex** response to each motion, then checks a combined
motion that did not enter the identification.

We chose the following matrix after the static tests and before inspecting
production harmonics. The body follows a prescribed path. No springs or
force feedback enter these runs. Use exactly the same trimmed, symmetric
80 mm chord NACA 0012 polygon as the static test, with twelve chord panels per side,
one periodic span cell and no end faces. Compare the three-point Roma
markers, the five-point Bao markers and the sharp cut surface. Both marker
methods use four projection passes. ASTRA uses recursive D3Q19 collision,
Smagorinsky coefficient 0.16, lattice speed 0.06, periodic vertical extent
of three chords, 1.5 chords upstream and a radiation outlet 3.5 chords
downstream of the trailing edge. The air density is 1.2 kg/m³ and
kinematic viscosity is 1.5 × 10⁻⁵ m²/s. Reynolds numbers are 32,000
and 48,000.

Let $c$ be the chord, $b=c/2$, $n=c/\Delta x$, $U$ the inlet speed,
$H=h/b$ positive down and $\theta$ positive nose up in radians. The
moving pivot is at $x/c=0.40$. The table gives the dimensionless amplitude
$A$ applied separately to $H$ and $\theta$ for all three methods.
A positive mean height moves the body up, opposite to positive plunge.

| Label | Speed (m/s) | Cells/chord | Steps/period | Target frequency (Hz) | Amplitude | Mean height (cells) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| base6 | 6 | 24 | 2,000 | 15 | 0.0005 | 0 |
| base9 | 9 | 24 | 3,214 | 14 | 0.0005 | 0 |
| fine9 | 9 | 32 | 4,286 | 14 | 0.0005 | 0 |
| large9 | 9 | 24 | 3,214 | 14 | 0.0020 | 0 |
| shift9 | 9 | 24 | 3,214 | 14 | 0.0005 | +0.030 |

The frequencies represent the pitch-dominated response in the
[free spring study](sweep.md). Round the period to an integer number $N$
of time steps and use $f=1/(N\Delta t)$ in all calculations. Each actual
frequency is within 0.01% of target. The nominal amplitude is 20 µm
of heave or 0.02865° of pitch. Its peak translation is 0.006 cell at
24 cells per chord. The larger test crosses the first sharp row
threshold. The shifted small motion stays on the other side of that
threshold. Three additional base9 runs prescribe $H=(A/2)\cos\phi$
and $\theta=A\sin\phi$ together, giving **33 trajectories**.

Start from rest, use the 40 ms inlet ramp, hold the body still through
12 chord transit times, then turn on the prescribed motion over one period
with the quintic $10r^3-15r^4+6r^5$ for $0\le r\le1$. Differentiate the
entire motion, including the ramp. After the ramp use the last three
complete periods for the main measurement and the preceding two for a
repeat. Track the signed work in all five periods, the sensitivity to a
half-step load shift, the direct work on wall points, non-harmonic
residuals and changed site counts.

As an independent geometry check, transform the lattice sites back
through the **inverse** rigid motion. At each transformed chordwise
position, compare the site height with the interpolated upper and lower
polygon ordinates. Check both the number inside and the number of
changed classifications at every step. Two simultaneous changes can
cancel in the count alone.

## Transfer and work conventions

Let $q=\rho U^2/2$, $S=c\Delta x$, $C_L=L/(qS)$ and $C_M=M/(qSc)$.
Positive $L$ points upward and positive $M$ raises the nose. Sum moments
about the **moving** pivot. For coordinates $(X,Z)$ measured from this
pivot, a surface force contributes $Z F_x-X F_z$. Rigid motion gives
$(v_x,v_z)=(\dot\theta Z,-b\dot H-\dot\theta X)$, so the power delivered
to the body is $-bL\dot H+M\dot\theta$.

Use the phase $\phi=2\pi f t$ measured from the start of motion. Write the
inputs as $A\operatorname{Im}(u e^{i\phi})$ and their first-harmonic
outputs as $A\operatorname{Im}(T u e^{i\phi})$. The two independent
sine runs identify the columns of $T$ with
$2\langle[C_L,C_M]^\mathsf{T}(\sin\phi+i\cos\phi)\rangle/A$.
A positive imaginary part leads the displacement. For
$G=\operatorname{diag}(-1/2,1)T$ the work per period is

$$
\frac{W}{\pi q S c A^2}=\operatorname{Im}(u^\dagger G u).
$$

Positive work excites the body and negative work damps it. Pure heave
measures $-\operatorname{Im}(T_{11})/2$ and pure pitch measures
$\operatorname{Im}(T_{22})$. The combined motion uses
$u=(i/2,1)^\mathsf{T}$. In addition to one quarter of the heave work and
the full pitch work, its cross term is
$\operatorname{Re}(T_{12})/4+\operatorname{Re}(T_{21})/2$.
Check the resulting prediction against the separately measured combined
cycle. The eigenvalues of $(G-G^\dagger)/(2i)$ bound this normalized
work at unit input norm in a **linear** model. Neither a positive bound
nor positive power on a forced path establishes free flutter.

The [driver](../tools/harmonic_section.py) records reaction work from
ASTRA at every time step. It also integrates mean endpoint forces against
exact displacements of the wall points. The [audit](../tools/harmonic_transfer.py)
compares the harmonic work with direct endpoint power, recovers SI loads
from nine nodal snapshots per case, and recomputes work after rotating
the gain by $\pm\pi/N$ to assess the time convention.
For a measure of repeatability, pair the three late heave periods with
the three late pitch periods in all nine ways and record the range of
predicted mixed work. This is a sensitivity check with the available
cycles. It does not establish statistical convergence.

### Interior inertia

The markers include fluid in the body. Under the co-moving approximation,
add the integral of interior fluid acceleration times density to the raw
marker reaction. Let $m$ be the displaced mass, $J$ its polar inertia
about the pivot and $X_m,Z_m$ the rotating first mass moments, evaluated
with consistent Hex8 quadrature. Rigid acceleration gives

$$
\Delta L=-mb\ddot H-X_m\ddot\theta-Z_m\dot\theta^2,\qquad
\Delta M=J\ddot\theta+bX_m\ddot H .
$$

This changes the reactive load. Its closed-cycle work is zero because
the velocity and pose repeat. The archive includes the complex change
in the gain and checks the power with and without it. Co-motion is an
approximation for a diffuse interface. The sharp wall excludes the
interior and uses no correction.

### Static translation contribution

For centered pure heave evaluate the measured static odd lift and
moment curves at $\delta=-nH/2$ and extract their sine coefficients.
Use piecewise linear interpolation between sampled heights. In a sharp
row bracket take the corresponding stationary value on each side.
Place the change at either end of the bracket to gauge sensitivity.
For the shifted case the available sharp samples do not span both sides
of the orbit, so no extrapolated static estimate is used.

This instantaneous contribution is real. It produces zero pure heave
work, but contributes half the estimated real moment gain to the mixed
work. This estimate isolates **only** translation of the zero-incidence
section. It cannot isolate bias due to rotation, wake history, viscous
stress, interior slip or a phase error. Subtracting this term does not
yield a validated physical damping coefficient.

## Independent thin-plate comparison

Use [Theodorsen's incompressible model](https://ntrs.nasa.gov/citations/19800006788)
in the form of [Bundas and Dugundji, NASA CR-173555, equations 2-43 and 2-44](https://ntrs.nasa.gov/api/citations/19840016518/downloads/19840016518.pdf?attachment=true#page=36).
Their heave sign is reversed here. Set $a=2x_{\rm pivot}/c-1=-0.2$,
$k=\omega b/U$, $d=ik$, and

$$
C(k)=\frac{H^{(2)}_1(k)}{H^{(2)}_1(k)+iH^{(2)}_0(k)},\qquad
D=dH+[1+(1/2-a)d]\theta .
$$

Substituting the harmonic derivatives in the added-mass and
circulatory loads and dividing by the reference force and moment yields

$$
C_L=\pi[d^2H+(d-ad^2)\theta+2C(k)D],
$$

$$
C_M=\frac{\pi}{2}\left[
ad^2H-\{(1/2-a)d+(1/8+a^2)d^2\}\theta
+2(a+1/2)C(k)D\right].
$$

Use ordinary Bessel functions to form $H^{(2)}=J-iY$ and take $C(0)=1$.
At zero frequency pure heave gives zero load, the lift slope is $2\pi$
and the moment arm is $0.15c$. The tests also compare the entire complex
matrix with Terra's independent Galerkin assembly. This reference is an
unbounded, inviscid, attached, infinitesimal flat-plate limit. The numerical
section has thickness, finite Reynolds number, a coarse near-wall mesh,
subgrid viscosity, periodic images and a finite open domain. Differences
from this limit combine model and discretization effects.

## Reproduce

The [transfer archive](studies/harmonic-section.json) includes signed work,
complex gains, individual periods, both measurement windows, source and
history hashes. Recreate both figures with NumPy and Matplotlib alone.

~~~sh
python -m tools.harmonic_transfer_plot docs/studies/harmonic-section.json \
  --out runs/harmonic-section.png
~~~

The study ran with Terra b59f46d, the linked driver and one frozen
ASTRA development build 8949839. Its library digest starts with
a0236cd53fd2ef16. For independent reproduction use
[the public ASTRA build](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les),
which includes both kernels. Follow the
[installation instructions](../README.md#add-astra-for-physical-time-flow).
Use the Smagorinsky default throughout. The implementation and build
hashes can differ on rerun. The audit requires consistent hashes across
all measured motions within a run.

From the Terra root, choose a fresh output directory. The full run
advances 799,260 fluid steps across 33 initial conditions. The optional
--pilot switch on both driver commands selects four short timing cases.
Those runs do not enter the audit. The two independent stationary
references default to the archived [sharp](studies/grid-phase.json)
and [diffuse](studies/marker.json) studies.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/harmonic-reproduction
mkdir -p "$out"
python -m tools.harmonic_section > "$out/names"
while read -r name
do
  python -m tools.harmonic_section --run "$name" --out "$out/results"
done < "$out/names"
python -m tools.harmonic_transfer --runs "$out/results" \
  --out "$out/transfer.json" --plot "$out/work.png"
python -m pytest -q tests/test_harmonic_section.py
~~~

To repeat only the additional sharp crossing control against the
reproduced primary study, use the same build and source tree.

~~~sh
python -m tools.harmonic_followup --run "$out/large9-sharp-both"
python -m tools.harmonic_followup --audit "$out/large9-sharp-both" \
  --primary "$out/transfer.json" --out "$out/crossing.json"
~~~

The [offline comparison](harmonic-orbits.md) applies these gains to fitted
motions from independent 3-D spring runs. It is optional and uses no new
flow steps.
