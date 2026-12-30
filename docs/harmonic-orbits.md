# Offline comparison on the same wing trajectory

**On all six fitted orbits the small-motion Roma transfer supplies
more work than the sharp transfer.** The static translation term alone
predicts the opposite ordering on every orbit. Pitch in quadrature
accounts for much of the difference. The projection requires a major
extrapolation in amplitude. Fitted pitch ranges from 2.7 to 16.7 times
the nominal test amplitude. In the [direct replays](#direct-replays-after-the-offline-comparison)
below, that extrapolation predicts the **wrong sign** of sharp work on
one of the two tested orbits. A further
[crossing test](#first-change-of-interior-sites) reverses the sign of
sharp work with a 4% change around the geometric threshold. The change
persists well beyond the individual steps where the wall crosses a site.

## Offline results

The trajectory label gives the wall in the **3-D** history. Each row
uses the same ratio $r=\widehat H/\widehat\theta$ for all three **2-D**
section models. The final column is the fitted 3-D support work on that
one history. No aerodynamic or structural integration enters this table.

| m/s | Cells/chord | Trajectory | Pitch (°) | $r$ | Roma | Sharp | Bao 5 | 3-D |
| ---: | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 6 | 24 | Roma | 0.145 | +0.021 + 0.061i | +0.080 | −0.059 | +0.026 | +0.054 |
| 6 | 24 | Sharp | 0.077 | −0.109 + 0.106i | +0.132 | −0.002 | +0.113 | −0.089 |
| 9 | 24 | Roma | 0.436 | +0.262 + 0.207i | +0.364 | +0.298 | +0.324 | +0.186 |
| 9 | 24 | Sharp | 0.257 | −0.052 + 0.215i | +0.504 | +0.304 | +0.556 | +0.030 |
| 9 | 32 | Roma | 0.479 | +0.255 + 0.194i | +0.396 | +0.280 | +0.323 | +0.186 |
| 9 | 32 | Sharp | 0.143 | −0.054 + 0.173i | +0.409 | +0.147 | +0.412 | −0.044 |

Take **Roma minus sharp** within each row. The four middle terms sum
to the full difference before rounding. The static column estimates
the translation contribution to the in-phase response separately. The
last column repeats the full projection with the 6.4 Hz term omitted.

| m/s | Cells/chord | Trajectory | Static | Heave | Pitch | Cross quadrature | Cross in phase | Full | Omit low term |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 24 | Roma | −0.034 | −0.001 | +0.133 | +0.001 | +0.006 | +0.140 | +0.143 |
| 6 | 24 | Sharp | −0.058 | −0.004 | +0.133 | −0.006 | +0.011 | +0.134 | +0.134 |
| 9 | 24 | Roma | −0.115 | −0.032 | +0.140 | −0.096 | +0.053 | +0.066 | +0.064 |
| 9 | 24 | Sharp | −0.119 | −0.014 | +0.140 | +0.019 | +0.055 | +0.200 | +0.191 |
| 9 | 32 | Roma | −0.079 | −0.092 | +0.196 | −0.077 | +0.089 | +0.115 | +0.118 |
| 9 | 32 | Sharp | −0.070 | −0.029 | +0.196 | +0.016 | +0.079 | +0.261 | +0.261 |

The comparison with the preceding two forced periods changes the full
difference by at most 0.009. At 9 m/s the ordering agrees with the
[early 3-D energy-rate ordering](grid-phase.md). At 6 m/s the early
energy-rate difference is slightly negative even though both section
projections here give a positive difference. The sharp section at
9 m/s and 32 cells per chord even predicts the opposite work sign
from the measured 3-D sharp force on its own trajectory.

### Regression residuals

Each entry is a percentage of the demeaned RMS, with and without the
6.4 Hz term, respectively. The condition number of the full design
matrix is 3.26 to 3.32. Large force residuals persist despite the
modest condition number. In particular, matching a pitch history does
not suffice to reproduce its load.

| m/s | Cells/chord | Trajectory | Heave | Pitch | Lift | Moment |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 6 | 24 | Roma | 4.9 / 79.9 | 1.7 / 3.2 | 7.2 / 13.7 | 7.0 / 28.2 |
| 6 | 24 | Sharp | 3.0 / 40.1 | 8.1 / 8.2 | 46.2 / 49.4 | 29.8 / 31.7 |
| 9 | 24 | Roma | 12.1 / 23.7 | 14.9 / 17.8 | 13.5 / 18.6 | 14.2 / 27.9 |
| 9 | 24 | Sharp | 3.6 / 50.1 | 2.2 / 7.8 | 18.6 / 21.1 | 12.1 / 22.0 |
| 9 | 32 | Roma | 13.1 / 37.2 | 7.6 / 17.4 | 9.8 / 16.7 | 16.4 / 21.3 |
| 9 | 32 | Sharp | 8.4 / 45.8 | 10.4 / 11.0 | 33.8 / 34.2 | 20.5 / 20.9 |

## Direct replays after the offline comparison

The fitted motions exceed the nominal amplitude and the
[fourfold sharp test](harmonic-section.md#additional-test-after-inspecting-the-amplitude-effect)
already changes the sign of the work. To check the extrapolation, run
the two 24-cell, 9 m/s fits as imposed motions at **their fitted
amplitudes**. Use the same load measurement, start and five cycles
after the ramp as the primary study. Each orbit imposes only its
14.0012 Hz harmonic, with phase shifted so that pitch is a sine.
This preserves relative phase. The slowly varying terms, low mode,
elastic deformation and spanwise structure are absent.

The Roma orbit has 101.67 µm heave and 0.43557° pitch. The sharp orbit
has 39.77 µm heave and 0.25736° pitch. Apply each to all three walls
without changing the orbit. The last column gives the range of signed
work in the last three individual periods.

| Orbit from | Section wall | Projected | Direct | Direct range |
| :--- | :--- | ---: | ---: | :--- |
| Roma | Roma | +0.3638 | +0.3496 | +0.3426 to +0.3533 |
| Roma | Sharp | +0.2983 | **−0.0456** | −0.0456 to −0.0455 |
| Roma | Bao 5 | +0.3242 | +0.3014 | +0.2948 to +0.3079 |
| Sharp | Roma | +0.5043 | +0.4976 | +0.4964 to +0.4987 |
| Sharp | Sharp | +0.3040 | +0.0997 | +0.0997 to +0.0997 |
| Sharp | Bao 5 | +0.5558 | +0.5281 | +0.5251 to +0.5336 |

The [replays](studies/harmonic-replay.json) preserve the ranking of
Roma above sharp on both trajectories. The difference grows to +0.3951
and +0.3979, respectively. On the Roma orbit the two surfaces even
give opposite signs at identical motion. The sharp wall has 24 and
12 site changes, respectively, in the three measured cycles. Shifting
loads by half a step changes the direct work by less than 0.00051.
Moment residuals range from 24% to 62% of the demeaned RMS. These
measurements demonstrate sensitivity of a prescribed section. They
do not validate a free-response rate.

### First change of interior sites

For a sharper test of amplitude sensitivity, keep the ratio and relative
phase from the Roma trajectory. Find the first pitch amplitude at which
any lattice site changes sides during a period. Use only the inverse
rigid rotation, polygon ordinates and the 3,214 discrete phases. Bisect
28 times between 0.0005 and 0.002 rad. The threshold is **0.047749°**.
Before running two more sharp cases, choose 98% and 102% of this value.
The selection uses no force data from those two amplitudes.

![Sharp work changes sign at the first crossing, with most of the difference accumulating as heave work after the wall has moved back](figures/harmonic-bracket.png)

| Pitch amplitude | Site changes per period | Signed work | Lift gain in quadrature | Moment gain in quadrature |
| ---: | ---: | ---: | ---: | ---: |
| 0.04679° | 0 | +0.298313 | +0.6390 | +0.0286 |
| 0.04870° | 4 | −0.137805 | +2.1446 | +0.0217 |

The lower result agrees with the projected +0.298291. The change
across the pair is −0.436118, of which −0.429202 comes from heave
and −0.006916 from pitch. The individual late periods differ by less
than 0.00003 at either amplitude. A half-step shift of the force changes
the work by less than 0.00026. The residual fraction of lift rises
from 0.0012% to 96.0%.

The [paired audit](studies/harmonic-bracket.json) subtracts the two
normalized work increments at the same phase, then averages the three
periods. Each history uses its own squared pitch amplitude. The table
assigns every step to one mutually exclusive group. The geometric
classification repeats exactly across the three periods.

| Phase group | Steps per period | Work change | Share of signed change |
| :--- | ---: | ---: | ---: |
| A site changes sides | 4 | −0.001681 | 0.39% |
| Changed count, excluding switches | 404 | −0.035848 | 8.22% |
| Original count, excluding switches | 2,806 | −0.398589 | 91.39% |

Thus the work difference is associated with a sustained load transient.
Discarding only the impulses at steps 609, 812, 2,216 and 2,419 leaves
almost the entire discrepancy. This partition cannot determine whether
a switch *caused* the subsequent force. The evolving link intersections,
fluid state and wave propagation all enter it. The signal repeats even
on that part of each orbit before the first crossing of the current cycle.
The figure thins the phase samples for display. All sums use every step.

## What is held fixed

The [prescribed section](harmonic-section.md) measures two columns of a
complex transfer matrix. That experiment includes a check at one combined
heave and pitch orbit. Here we try a second question after identifying
the section loads. If we keep the measured pitch and heave phasors of a
**free finite wing** fixed, how much does the projected work change when
we swap only the section transfer matrix?

Take the six matching early releases in the
[static alignment study](grid-phase.md). These are the Roma and sharp
3-D wings at 6 and 9 m/s with 24 cells per chord and at 9 m/s with 32.
Use the accepted steps in $(0.24,0.40]$ s of each archived prefix.
The inlet gust has ended. The prefix digests, clocks, loads and linear
mount are checked before fitting.

Use the same measurement frequency $f$ as the centered small-amplitude
section at the same grid and speed. Fit $H=h/b$, pitch $\theta$ in
radians, $C_L$ and $C_{M,\rm EA}$ separately with the common basis

$$
1,\quad \frac{2(t-\bar t)}{t_{\max}-t_{\min}},\quad
\sin(2\pi f t),\quad\cos(2\pi f t),\quad
\sin(2\pi f_h t),\quad\cos(2\pi f_h t).
$$

The free response also contains low-frequency plunge. Choose
$f_h=6.4$ Hz from the [specified plunge spring](../cases/wing-springs.json)
before computing the work differences. This is an uncoupled dry
frequency. It allows the low mode to enter the regression without
searching for a frequency that improves agreement. The 0.16 s window
covers only 1.024 cycles of that term, and about 2.2 to 2.4 cycles of
pitch. Repeat the fit without the last two columns to test sensitivity.
The residual fraction is the RMS of the fit residual divided by the RMS
after removing only the mean from the original signal.

Combine sine and cosine coefficients as $\widehat x=a_{\sin}+i a_{\cos}$.
Use $u=(\widehat H/\widehat\theta,1)^\mathsf T$ with every centered
small-amplitude section transfer $T$ at the selected speed and grid.
The work coefficient is

$$
w(T,u)=\operatorname{Im}\left[
u^\dagger\operatorname{diag}(-1/2,1)T u
\right].
$$

It is work per cycle divided by $\pi q S c |\widehat\theta|^2$,
positive into the body. Writing $r=u_1$, the four terms saved for
each wall model are

$$
-\tfrac12 |r|^2\operatorname{Im} T_{11}
+\operatorname{Im} T_{22}
+\operatorname{Re}(r)\operatorname{Im}(T_{21}-T_{12}/2)
+\operatorname{Im}(r)\operatorname{Re}(T_{21}+T_{12}/2).
$$

They separate heave, pitch, quadrature cross loads and in-phase cross
loads. A purely real static translation response
contributes $\operatorname{Im}(u_1)\,T^{\rm static}_{21}$.
Use the [section estimate](harmonic-section.md#static-translation-contribution)
at the nominal amplitude in that expression. No unmeasured amplitude
or frequency is interpolated. Also evaluate the section transfer from
its earlier two periods. These variations test sensitivity and have
no statistical confidence level.

For a separate 3-D diagnostic replace $Tu$ by the fitted wing forces
$(\widehat C_L,\widehat C_{M,\rm EA})^\mathsf T/\widehat\theta$.
Use the **actual generalized pitch load** of the linear support, with
the moment normalized by $q S c$. The reported quarter-chord moment
on the deformed wing is a different quantity. The raw support forces
are conjugate to the archived degrees of freedom. The diffuse case
includes interior fluid in that convention. A rigid, exactly co-moving
interior mass has zero net work on a closed harmonic trajectory.
Elastic accelerations and slip need not satisfy that approximation.

## Scope

The fitted harmonic work differs from the integral of work over the
short, evolving 3-D record. It omits the contribution of other fitted
terms, the residual and the elastic degrees of freedom. The section
transfer treats motion as rigid and the span as periodic. Tip flow,
differing force distributions, the actual vibration amplitude, other
frequencies and the shape of the feedback mode all affect the free wing.
The estimated work is dimensionless. The measured energy rate in the
archive has units of inverse seconds and includes damping. They are
different observables. This projection cannot predict a flutter speed.

## Reproduce

The [offline report](studies/harmonic-orbits.json) includes both regression
fits, residuals, all coefficients, SHA-256 digests of the histories and
the two input reports. To recompute it, provide the six original wing
histories named in the [grid study](studies/grid-phase.json) and their
case files under the chosen run directory. No flow solver is needed.

~~~sh
python -m tools.harmonic_orbits --runs runs --out runs/harmonic-orbits.json
~~~

For newly computed histories, regenerate the [grid report](grid-phase.md#reproduce)
with the moving comparison enabled and pass that file to both the
[transfer audit](harmonic-section.md#reproduce) and this tool with
--grid. Supply the resulting transfer report with --transfer.

### Reproduce the additional flow checks

Use the same build and source tree as the
[primary runs](harmonic-section.md#reproduce). Recompute the offline
projection against the new transfer study, retaining the archived 3-D
fits. This avoids needing the original 3-D histories for the replays.
The follow-up audit requires the same solver hashes as the primary
study within a reproduction. Use a fresh directory for the flow runs.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/harmonic-reproduction
python -m tools.harmonic_orbits --use-fits docs/studies/harmonic-orbits.json \
  --transfer "$out/transfer.json" --out "$out/fits.json"
python -m tools.harmonic_replay --orbits "$out/fits.json" > "$out/orbits"
while read -r name
do
  python -m tools.harmonic_replay --orbits "$out/fits.json" \
    --run "$name" --out "$out/replay"
done < "$out/orbits"
python -m tools.harmonic_replay --audit "$out/replay" --out "$out/replay.json" \
  --primary "$out/transfer.json" --orbits "$out/fits.json"
for side in below above
do
  python -m tools.harmonic_followup --run-pair "$side" --out "$out/pair" \
    --orbits "$out/fits.json"
done
python -m tools.harmonic_followup --audit-pair "$out/pair" --out "$out/bracket.json" \
  --primary "$out/transfer.json" --orbits "$out/fits.json"
~~~

To redraw only the crossing figure from the archive, run

~~~sh
python -m tools.harmonic_transfer_plot docs/studies/harmonic-bracket.json \
  --out runs/harmonic-bracket.png
~~~

## What if the airfoil lies between grid planes?

[Repeat the comparison on eight shifted grids](harmonic-registration.md).
The separate wall models see exactly the same prescribed motion. The
work changes sign with position for the sharp surface. A near-tangency
at the trailing edge can also change which lattice links hit the wall
while the list of solid sites stays the same.
