# A finite wing on a pitch spring

## Comparison plan

This test was added after observing a grid-dependent change of sign in the
post-gust growth rate of the elastic [spring wing](sweep.md). It separates
the aerodynamic work at a known motion from the response of a free hinge.
The lower Reynolds number allows a laminar test of the three-dimensional
flow solver. The reference is a [computational preprint by Parvathgari, Sahu
and Nair](https://arxiv.org/pdf/2610.02402), with no experimental uncertainty
estimate. Table entries and decision criteria below precede the Terra
calculations for this airfoil.

Use a rectangular NACA 0015 wing with two exposed tips, aspect ratio 2,
incidence 15°, pivot at mid-chord and chord Reynolds number 1,000.
Take $\tau=tU/c$ and positive angle for nose up. For prescribed pitch use
$\theta=5°\sin(2\pi\tau/U^*)$ relative to the mean, with a smooth start.
The [published energy transfer](https://arxiv.org/pdf/2610.02402#page=7)
is mean power over complete periods, $E=\langle C_M d\theta/d\tau\rangle$.
A positive sign means that the air does work on the wing. Use radians in
the power calculation. Reversing the angle convention changes both the
angular velocity and moment signs together.

| Reduced speed $U^*$ | Reference mean power | Interpretation for the prescribed amplitude |
| ---: | ---: | --- |
| 2 | −0.00070 | Damped |
| 4 | −0.00030 | Damped |
| 4.25 | Approximately 0 | Near neutral |
| 4.5 | +0.0000962 | Weak excitation |
| 6 | +0.00110 | Excitation |
| 10 | +0.00060 | Excitation |

First compare 2 and 6. For 6 compare mean lift coefficients with 0.3287
and 0.3373 from the [two reference meshes](https://arxiv.org/pdf/2610.02402#page=4).
Then examine the region near the sign change. Require the same signs at 2
and 6 across at least two spatial resolutions, and agreement of the final
three cycles before using these controls to interpret any crossing. Keep
the numerical power and per-cycle variation, including cases with the
wrong sign. Calculate work from both the raw force and an estimate corrected
for rotation of fluid in the immersed interior where applicable.

The reported flow grid has about 23 million cells with near-wing spacing
0.00025 chord and much larger clearances than our uniform grids. The paper
does not spell out the reference area for $C_M$ in equation (2).
Use dynamic pressure times planform area times chord. Treat differences
in magnitude as conditional on this convention. Avoid scaling forces to
match power.

## Releasing the wing

After a stationary run at 15° hold the support neutral angle fixed there.
Release the rotation with zero initial velocity. Use a single exact rotation
and the equation $1.55\,\theta''+1.686\,\theta=C_M$ with no structural
damping, primes denoting derivatives with respect to $\tau$. Interpret
$\theta$ here as a change from the mounting incidence. Report the initial
stationary load, work, kinetic and spring energies, frequency, extinction
or growth and the late half-range in degrees. Check the variation of this
half-range and the net work over recent complete cycles. The [reported free
response](https://arxiv.org/pdf/2610.02402#page=11) approaches about 28°.
A transient reaching this amplitude once is insufficient evidence of a
limit cycle. A rigid hinge can test nonlinear motion and aerodynamic energy.
It cannot check the internal stresses of the elastic [wing model](wing.md).

## Running and interpreting a case

```sh
python tools/pitch_matrix.py --out runs/hinges --levels 16 24 --speeds 2 6 --walls sharp roma
terra estimate cases/pitch-forced.json
terra run runs/hinges/pilot-pitch-sharp-u6-16.json --out runs/pitch-cost
terra estimate cases/pitch-forced.json --pilot runs/pitch-cost
terra run cases/pitch-forced.json --out runs/driven
terra run cases/pitch-free.json --out runs/released
terra view runs/driven runs/released --out runs/hinge.html
```

The [prescribed case](../cases/pitch-forced.json) uses a 12-chord hold
and a quintic increase in amplitude over one period. Speed, acceleration
and angle all join continuously to the unmodified sinusoid. The short pilot
moves the wing sooner. Only use it to estimate time and memory.

For the [free case](../cases/pitch-free.json), the moment scale is
$M_0=\rho U^2 S c/2$ and the time scale is $t_c=c/U$. The dry rotary
inertia, spring and damping in SI are $I^*M_0t_c^2$, $k^*M_0$ and
$d^*M_0t_c$. The last load on the stationary wing sets the initial angular
acceleration at release. With $x,z$ relative to the pivot **in the current
pose**, angle variation gives $(z,0,-x)\,\delta\theta$. The resulting
torque is $\sum_i(z_i F_{ix}-x_i F_{iz})$. Each structural trial iterates
the current arm in a scalar Newton solve and returns a full rigid motion
including centripetal acceleration. Each fluid trial uses the same physical
endpoint as the hinge. The [coupling controller](coupling.md) accepts the
step only when the force, displacement and velocity satisfy their tolerances.

* `CM` and `raw_power` use the actual nodal reactions in the solve. For
  diffuse forcing subtract the enclosed co-rotating inertia (integrated
  over the solid mesh) from the hinge inertia. The exterior moment estimate
  adds its angular inertia load to the measured moment. The sharp interface
  uses the entire dry inertia. It needs no such correction.
* `power` uses `CM_exterior_estimate` and is dimensionless. `work_J`
  accumulates the average of endpoint raw moments times the actual angular
  increment. The discrete energy check in free motion uses the effective
  rotational kinetic energy, spring energy and dissipated work.
* `summary.json` lists cycles, including startup. Prescribed cycles use
  exact period boundaries interpolated between physical time steps. Free
  cycles use consecutive positive-direction crests with quadratic timing.
  The late summaries require at least three full cycles beyond the rise
  for a driver and three crest intervals after release for free motion.
  They do not establish periodicity. Check previous cycles and angular
  drift. Means called `mean_CL` and `mean_CD` without a cycle qualifier
  are for the second half of the entire run.

## What the air actually does to the hinge

![Power and phase at reduced speeds 2 and 6, with reference text and independent trace estimates](figures/pitch.png)

The [archived results](studies/pitch.json) preserve all full post-ramp
periods, the mean of the final three, force checks and file digests. In
the main comparisons the sharp wall uses true rotation about the
half-chord. A phase gap below 90° makes the mean power positive.

| $U^*$ | Grid per chord | Power × 1,000 | Fundamental phase gap | Mean lift |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | −5.0014 | 112.37° | 0.34459 |
| 2 | 24 | −4.7851 | 109.47° | 0.26486 |
| 2 | 32 | −5.0719 | 113.23° | 0.33483 |
| 6 | 16 | −0.1019 | 92.09° | 0.30366 |
| 6 | 24 | +0.5998 | 76.19° | 0.30941 |
| 6 | 32 | +0.4164 | 80.49° | 0.29332 |

The 16-site calculation at 6 gives the wrong sign. Halving the time step
and enlarging the domain give −0.0805 and −0.0998 in these units.
Shifting the flow lattice by half a spacing gives **+0.2257**.
The linear and Roma marker methods give +0.2141 and +0.6123, respectively,
with different mean lift and a diffuse wall. At 24 and 32 sites the
sharp-wall power has the reported sign at both speeds. At reduced
speed 6 it remains 45% and 62% below the value in the text, respectively.
The final three cycles on the finest grid give +0.41685, +0.41607 and
+0.41640 in the table units. At reduced speed 2 the three values are
−4.872, −4.929 and −5.415. Their span is about 11% of the absolute mean.
A repeated sign does not establish a converged magnitude or even a
repeatable last cycle at both speeds. The sign of weak growth is
sensitive to how the wall is represented.
The [work partition](work-budget.md) compares lift and drag arms with the
moving quarter-chord moment. [Grid transfer](refinement.md) isolates the
effect of changing the exterior resolution.

At 16 sites the freely rotating wing reaches **1.893°** mean half-range
over the last three complete cycles. The [reported free response](https://arxiv.org/pdf/2610.02402v1#page=11)
of about 28° is far larger. The latest three cycles include both signs
of aerodynamic work. The computation has not established a saturated
oscillation or a critical speed.

The [wall mass controls](wall-controls.md) keep the grid and pitch fixed.
At 16 cells per chord the four treatments retain a negative sign at both
speeds, with a large change in the magnitude of the work at reduced speed 6.

### An ambiguity in the reference

The dark diamonds retain the [values reported in the text](https://arxiv.org/pdf/2610.02402v1#page=7).
The crosses use the visible moment and rate curves in [Fig. 3](https://arxiv.org/pdf/2610.02402v1#page=8).
For a sinusoidal pitch rate write the coefficients of its fundamental
as $r=(r_c,r_s)$ and those of moment as $m=(m_c,m_s)$ in the same
time convention. Only the shared fundamental contributes to the
cycle mean, which is $(m_c r_c + m_s r_s)/2$. This also provides an
independent check of the work from the moment-angle loop.

Estimating these coefficients from the printed curves gives approximately
−0.00570 at 2 and +0.000724 at 6. Those estimates differ from the prose.
The plotted period, the normalization or a different time average may
matter. A single rasterized cycle cannot settle the cause. The script
checks the panel dimensions and prescribed rate, and records the spread
from varying extraction settings. That spread measures reading sensitivity
only. The primary targets and pass conditions above are unchanged.

### Recalculate or redraw

With complete output folders under `runs`, reconstruct the time and torque
from SI data, verify the prescribed motion and project the cycle power.

```sh
python tools/pitch_audit.py runs/pitch-sharp-u2-16 runs/pitch-sharp-u2-24 \
    runs/pitch-sharp-u6-16 runs/pitch-sharp-u6-24 \
    runs/pitch-sharp-u2-32 runs/pitch-sharp-u6-32 \
    --traces docs/studies/pitch.json --out runs/hinge-audit.json --plot runs/hinge.png
python tools/pitch_audit.py --redraw docs/studies/pitch.json --plot runs/hinge-copy.png
```

To check the figure extraction independently, supply the original version-one
paper locally with `--paper /path/to/paper.pdf` in place of `--traces`.
The optional extraction requires pypdf and Pillow. The repository contains
derived measurements only. Plotting requires Matplotlib.
