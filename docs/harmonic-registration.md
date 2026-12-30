# Does shifting the grid change the sign of the work?

**Yes. The original sharp wall damps the prescribed motion at the
center and supplies energy at four of the eight shifted positions.**
Its two four-point means have opposite signs. A centered calculation
alone cannot establish whether this orbit gains energy from the flow.
Both diffuse methods supply energy at every tested position. Averaged
over the eight shifts they supply more work than the sharp wall, but
the ranking reverses at the two largest shifts.

![Signed work by lattice offset and variations between matched methods](figures/harmonic-registration.png)

## One common fitted orbit

Use a vertical body shift of $d$ lattice intervals. Report the centered
result separately from four mirror-pair means. All columns give signed
work per cycle, normalized as defined below. These offsets were chosen
before running the shifted cases.

| Wall | Center | ±1/16 | ±3/16 | ±5/16 | ±7/16 | Mean of eight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Roma | +.34958 | +.35047 | +.28113 | +.24130 | +.16049 | +.25835 |
| Bao 5 | +.30136 | +.29747 | +.29610 | +.28637 | +.30026 | +.29505 |
| Sharp | −.04555 | −.13921 | −.17185 | +.00515 | +.37261 | +.01668 |

At $d=+7/16$ the sharp value is +.37261, above both Roma (+.15983)
and Bao 5 (+.29319). At $d=-7/16$ the values are +.37262, +.16116
and +.30733, respectively. In contrast, at $d=\pm3/16$ the sharp
wall removes energy while both diffuse walls supply it. The ordered
differences use the **same** offsets and trajectories in each subtraction.

| Signed work | Four shifts at ±1, ±5 | Four shifts at ±3, ±7 | RMS spread across eight | Largest mirror difference |
| --- | ---: | ---: | ---: | ---: |
| Roma | +.29588 | +.22081 | .06869 | .00133 |
| Bao 5 | +.29192 | +.29818 | .00735 | .01414 |
| Sharp | −.06703 | +.10038 | .21602 | .000014 |
| Roma − sharp | +.36291 | +.12043 | .27934 | .00132 |
| Bao 5 − sharp | +.35895 | +.19780 | .21455 | .01414 |
| Roma − Bao 5 | +.00396 | −.07737 | .06948 | .01281 |

The headers use sixteenths of a cell. Sharp work remains negative
on the first four-point mean (−.06717 to −.06689) and positive on
the second (+.09986 to +.10091) under the independent timing and
period checks below. The individual reversals at ±5/16 and ±7/16
also survive those checks. Sharp work at the center splits into
−.07126 from plunge and +.02570 from pitch. Its eight-shift mean
has +.04607 from plunge and −.02939 from pitch. Both components
change sign.

Bao 5 has the smallest work spread, but the largest mismatch in
its mirrored pairs. Its maximum mirrored RMS defects are .00699
in lift coefficient and .00221 in moment coefficient, compared with
.00261 and .00047 for Roma and .000017 and .0000019 for sharp.
The largest separation of individual late-period work values at a
shift is .02277 for Roma, .01799 for Bao 5 and .000024 for sharp.
Even the highly repeatable sharp histories depend on initial height.
The three repeated center histories and nodal sample files match the
[earlier runs](studies/harmonic-replay.json) byte for byte.

The average along a single trajectory can be formed before or after
computing work, since instantaneous power is linear in force for
prescribed motion. Independent free-motion runs would follow different
paths. Their average would answer a different question.

## Small motions and a second type of crossing

At the larger of the two bracket amplitudes, **all eight shifted
values are positive** while the centered value is negative. Both
four-point means remain positive at both amplitudes. Their magnitudes
differ by about a factor of five.

| Pitch amplitude | Center, archived | ±1/16 | ±3/16 | ±5/16 | ±7/16 | Mean of eight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.04679° | +.29831 | +.30210 | +.27490 | +.24131 | +2.46786 | +.82154 |
| 0.04870° | −.13781 | +.30202 | +.27490 | +.24137 | +2.39045 | +.80218 |

**Additional geometry check after inspecting the results.** None
of these 16 shifted cases change which lattice sites lie inside the
section in the three measured periods. A diagonal connecting two
fluid sites can still start or stop cutting through the thin trailing
corner. The polygon is convex. Projecting its vertices onto the
normals of the four families of in-plane lattice lines identifies when
an entire line begins or ceases to intersect it. Only the four cases
at ±7/16 have such events.

At +7/16 the lower trailing corner in cell units is initially at
$(23.928,\,7/16-0.010196)$. Its $x-z$ coordinate is about 23.500696.
At 0.04679° the maximum over the moving polygon spans 23.48628 to
23.51510. The diagonal $x-z=23.5$ crosses that bound at steps 1560
and 3117 of each 3,214-step period. The two largest changes in
phase-averaged drag occur two steps later, at 1562 and 3119. The
peak lift increment is 48 times the median absolute increment.
At −7/16 the corresponding diagonal is $x+z=23.5$, with the events
shifted by half a period. The same two-step lag occurs at the other
amplitude and both offsets.

At +7/16 the two steps of geometric change contribute only +.00467
to +2.46788. Across the fitted motions the steps changing interior
sites contribute less than 0.5% of total absolute work for sharp.
The timing exposes a potential source of grid dependence. It cannot
attribute the work during the rest of the orbit to a specific event.
Counting only newly covered or uncovered sites misses this second
type of crossing.

## What is held fixed

The [centered replays](harmonic-orbits.md#direct-replays-after-the-offline-comparison)
showed opposite work signs for two wall treatments at the same prescribed
motion. This follow-up changes only the vertical phase of the lattice.
The section is periodic in height and span. In the continuous equations
a vertical translation maps the whole problem onto itself.

Use the fitted harmonic from the 24-cell, 9 m/s **Roma** spring-wing
trajectory for all three walls. Its amplitude was fixed before these
shifted controls. Downward plunge in semi-chords is $H$, nose-up pitch
in radians is $\theta$, and $\phi=2\pi f t$. The orbit is

$$
\theta=A\sin\phi, \qquad H=A(0.262303\sin\phi+0.207309\cos\phi).
$$

Here $A=0.00760206$ rad (0.43557°), peak plunge is 101.67 µm and
$f=14.0012446$ Hz. The pitch axis is 40% chord. The reference section
has 80 mm chord, the trimmed 12-panel-per-side NACA 0012 geometry,
one periodic span cell and no end caps. Re = 48,000. ASTRA uses
145 × 1 × 72 sites, lattice speed 0.06, recursive collision, Smagorinsky
coefficient 0.16 and a radiation outlet. The diffuse walls use four
direct-forcing iterations. Neither the motion nor its phase is fitted
to a force calculated here.

All histories begin at rest. Ramp the inlet for 1,800 steps, hold
the section fixed for 4,800 steps including that ramp, then ramp the
motion over one period and collect five subsequent periods. A period
is 3,214 steps. Average the last three complete periods. Each record
contains 24,084 steps.

Use the [same work convention](harmonic-section.md) on each run,

$$
w = \frac{\int(-L\dot h+M\dot\theta)\,dt}
          {\pi(\rho U^2/2)ScA^2},
\qquad h=\tfrac12 cH,\quad S=c\Delta x .
$$

Here $L$ is upward lift and $M$ is the nose-up moment about the
instantaneous moving axis. Positive work supplies energy to the motion.
The diffuse-wall rigid interior inertia is included in the separate
plunge and pitch terms. Its net work over a full period vanishes.
These are imposed section motions. A three-dimensional flutter boundary
also depends on spanwise flow, elasticity, support dynamics and damping.

## Registration and checks

Before launching the shifted controls, specify the eight cell midpoints
$d=\pm\{1,3,5,7\}/16$. A positive $d$ means the body moves upward relative
to the grid. Implement it by lowering the lattice origin by $d\,\Delta x$
once at initialization. Each shifted simulation retains its own flow
history. The centered run receives **zero** weight in the spatial mean.
Compare the two four-point means using $\pm\{1,5\}/16$ and
$\pm\{3,7\}/16$ separately. Each group samples both halves of the
positive half-cell and the corresponding negative offsets.

The RMS spread, min–max and split means describe a deterministic
quadrature. They are not confidence intervals. Even identical split
means can miss a high spatial harmonic. For example
$\cos(16\pi d)$ is −1 at all eight midpoints, +1 at the center and
averages to zero over a whole cell. A narrow row crossing can also
fall between all sampled offsets.

The fitted study has 27 fresh controls. In addition, apply all eight
shifts to **sharp** at the two amplitudes that bracketed the first
[centered site crossing](harmonic-orbits.md#first-change-of-interior-sites).
These 16 records keep the same 98% and 102% of the centered threshold
of 0.0477493°. They do not re-estimate a threshold at each new height.
For these smaller motions, the two center references come from the
earlier archive. The eight-point and four-point means use only new runs.

The audit requires every named case and compares source and binary
hashes, case definitions and sample digests. It reconstructs the orbit and the sharp-site count
from geometry at every step. It verifies forces and moments against
saved nodal snapshots, and integrates work independently from forces,
motion and the native wall energy. A second integration uses the
trapezoidal mean of consecutive nodal loads times the nodal increment.

As a sensitivity check, take the minimum and maximum over each of
the three late periods, the two half-step phase shifts and the nodal
increment calculation. Allow independent choices on every grid and
every method. Report a reversal that survives this check only when
both four-point ranges have the opposite sign from the entire center
range. This is a finite numerical comparison. It cannot bound a
continuum-limit error. Earlier two-period averages, Fourier residuals,
switch counts and mirror checks are available in the
[numerical archive](studies/harmonic-registration.json).

For a time-periodic solution the orbit after a half-cycle is its
vertical reflection. The loads at $d$ and $-d$ should then have the
same work and opposite lift and moment a half-cycle apart. The check
uses the RMS of this signed sum after averaging the last three periods
at identical phases. A transient or loss of flow symmetry can make
this check fail independently of discretization error.

## Reproduction

Use Terra's Python environment with the [ASTRA LES build](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les)
on the module search path. These 43 runs used the same Terra b59f46d
solver snapshot as the original study. The new library digest begins
with e3ea92e0ca214681. The two archived center references used the
[development build](harmonic-section.md#reproduce). All repeated
histories should use the same source and library within a run.

Run serially after higher-priority solver
tasks. Use a fresh output directory. The following commands include
the separate smaller-amplitude controls, giving 1,035,612 total steps.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=runs/harmonic-registration
bracket=docs/studies/harmonic-bracket.json
mkdir -p "$out"
python -m tools.harmonic_registration --bracket "$bracket" > "$out/queue"
while read -r tag
do
    nice -n 19 python -m tools.harmonic_registration \
        --bracket "$bracket" --run "$tag" --out "$out/results" || exit 1
done < "$out/queue"
python -m tools.harmonic_registration --bracket "$bracket" \
    --audit "$out/results" --replay docs/studies/harmonic-replay.json \
    --out "$out/report.json" --figure "$out/registration.png"
~~~

Redraw the archived figure without a flow solve.

~~~sh
python -m tools.harmonic_registration_plot \
    docs/studies/harmonic-registration.json runs/registration.png
~~~
