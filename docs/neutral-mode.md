# Prescribing the neutral cantilever motion

The [aft-mass cantilever](molyneux.md) has a neutral oscillation at
**26.99221453 m/s and 7.12053883 Hz** in the reference vortex lattice.
At 0.05° peak tip twist, its aerodynamic work per cycle is +14.4571 μJ
in bending and −14.4571 μJ in torsion. The sum vanishes to roundoff.
The [direct three-dimensional comparison](beam-orbit.md) imposes
this motion on the finite-thickness wing.
On the same motion, a finer 24 × 48 lattice supplies **+1.4683 μJ**.
Use this sensitivity when comparing a prescribed ASTRA motion to the
linear result. Work on a prescribed path alone cannot establish flutter
onset in a freely responding wing.

## Get the motion

From the Terra repository root, the first command prints the six reference
fields. The second writes those fields together with the case digest,
power checks, grid and wake sensitivities. Both run without ASTRA.

```sh
python -m tools.neutral_mode
python -m tools.neutral_mode --out runs/neutral-mode.json
python -m pytest -q tests/test_neutral_mode.py
```

The [reference function](../tools/neutral_mode.py) reads the dimensions,
properties, air density and four bending plus four twist functions of
[beam-wing.json](../cases/beam-wing.json). It solves for speed and
frequency. The 27.7368 m/s in that case represents the measured onset.
This motion uses the computed neutral speed. The two speeds serve separate
comparisons.

```python
import numpy as np
from tools.neutral_mode import reference

r = reference()
speed = r["speed_m_s"]
omega = 2 * np.pi * r["frequency_Hz"]
q = np.array(r["q_real"]) + 1j * np.array(r["q_imag"])
Q = np.array(r["Q_real"]) + 1j * np.array(r["Q_imag"])
A = np.deg2rad(0.05)

def prescribed(t):
    z = A * np.exp(1j * omega * np.asarray(t)[..., None])
    return (z * q).real, (1j * omega * z * q).real, (z * Q).real
```

The outputs are coordinates, physical velocities and reference generalized
fluid loads. During startup multiply the motion by a smooth ramp and apply
the product rule to its velocity. The reference loads assume steady periodic
motion and a fully developed periodic wake. Compare after startup.

The eight entries use [Beam.strips](../terra/cantilever_flutter.py) order.
Positive bending is down, scaled by semichord. Positive twist is nose up.
The generalized loads are conjugate to these dimensionless coordinates,
in joules per unit coordinate. Normalize the complex tip twist to $1+0i$
and apply the real peak amplitude $A$ in radians to both vectors. With
$\phi=\omega t$, $x=A(q_r\cos\phi-q_i\sin\phi)$. The tip elastic-axis
downward displacement per radian is $0.110452885+0.092068412i$ m.
The [beam-wing recorder](beam-wing.md) uses positive vertical position up.

| Phase (°) | Tip twist (°) | Tip down (μm) | Fluid power (μW) | Work from phase zero (μJ) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.05000 | 96.388 | 460.161 | 0 |
| 45 | 0.03536 | 11.344 | −19.129 | 4.929 |
| 90 | 0 | −80.345 | −460.161 | −0.428 |
| 135 | −0.03536 | −124.969 | 19.129 | −5.356 |

## Check motion, load and work together

Use the [linear unsteady vortex lattice](vortex.md) with 12 chord panels,
24 span panels, 20 chords of planar wake and no reflection at the root.
Follow the branch found in the [reduced-frequency scan](molyneux.md).
At 99% and 101% of the computed speed its growth rates are −0.6800 and
+0.6861 s⁻¹. The static divergence speed is 47.002 m/s.

Solve for a right null vector of the scaled dynamic stiffness and return
to physical coordinates. Use the **dry** structural mass. With
$\Delta t=\Delta x/U$, $\delta=\omega\Delta t$, the Newmark derivative
is $i\Omega_N$ with $\Omega_N=2\tan(\delta/2)/\Delta t$. The discrete
equilibrium and the pressure derivative for circulation are

$$
(K-\Omega_N^2 M+i\Omega_N C)q
=Q=\operatorname{aero}(U,i\omega)q,\qquad
D_\Gamma=\frac{3-4e^{-i\delta}+e^{-2i\delta}}{2\Delta t}.
$$

Here $C=0$, $\omega=44.739665$ rad/s, $\Omega_N=44.746274$ rad/s and
$\Delta t=0.941012$ ms. A separate solve assembles the full complex bound
circulation system, adds delayed wake influences directly to its last
chord row of unknowns and projects the circulation jump and pressure-rate
terms by virtual work. Across all grids, its relative load difference from
the condensed wake operator stayed below $3\times10^{-15}$ in this run.
The [tests](../tests/test_neutral_mode.py) also advance a wake from a
steady initial state and compare its late loads with the harmonic solution.

Physical power uses $i\omega q$ in the continuous interpolation of the
motion. For fluid-on-wing loads, positive work adds structural energy.
Writing $H$ for conjugate transpose and $T$ for ordinary transpose gives

$$
W=\pi A^2\operatorname{Im}(q^H Q),\qquad
P(t)=\frac{\omega W}{2\pi}+
\operatorname{Re}\left[\frac{i\omega A^2}{2}q^T Q\,e^{2i\phi}\right].
$$

The total power ranges from −460.558 to +460.558 μW. At 128 starting
phases the real displacement, Newmark velocity and generalized loads
satisfy the step kinematics and dry energy balance. The endpoint work
$\tfrac12(F_{j+1}+F_j)^T(x_{j+1}-x_j)$ equals the change in dry energy
computed with Newmark velocity. There are 149.2423 steps per cycle.
Average over starting phase to avoid a partial cycle. The corresponding
endpoint work per cycle on each coordinate equals its continuous integral
times $\sin\delta/\delta$, giving ±14.4528 μJ in the two families.
The net endpoint work still vanishes. For a diffuse immersed wall, a
symmetric co-moving inertia correction also does zero net work on this
closed path. It can change individual force components and instantaneous
power. See the [load convention](beam-replay.md).

## Hold the path fixed while changing resolution

Every row keeps $q,U,\omega,A$ unchanged. The table integrates continuous
power with the discrete load phasor at each resolution. The last column
uses $i\omega$ for both prescribed velocity and pressure differentiation
while retaining the same panel geometry and wake delays. All work is in
μJ per cycle. Increasing the chord count also reduces the time step.

| Chord × span | Bending | Torsion | Net | Net with analytic derivatives |
| --- | ---: | ---: | ---: | ---: |
| 6 × 12 | 14.1229 | −17.0812 | −2.9583 | −2.8639 |
| 6 × 24 | 13.6166 | −16.7563 | −3.1397 | −3.0479 |
| 12 × 12 | 14.9952 | −14.7220 | 0.2732 | 0.2960 |
| 12 × 24 | 14.4571 | −14.4571 | 0.0000 | 0.0222 |
| 12 × 48 | 14.2031 | −14.3105 | −0.1075 | −0.0856 |
| 24 × 24 | 14.8722 | −13.2729 | 1.5993 | 1.6047 |
| 18 × 36 | 14.5600 | −13.5805 | 0.9795 | 0.9891 |
| 24 × 48 | 14.6101 | −13.1418 | 1.4683 | 1.4737 |

Changing only the imposed velocity at 12 × 24 gives +0.00293 μJ. Using
the original derivatives but changing wake length alone to 10 or 40 chords
gives −0.01147 or −0.00096 μJ. Chordwise refinement dominates these changes.

For $n=2m$ and 20 wake chords the 6, 12 and 24 chord sequence has apparent
order 1.011. Assuming $W(m)=W_\infty+a/m$ gives intercepts of +2.937 μJ
from 12 and 24 and +2.935 μJ from 18 and 24. This joint grid and clock
trend depends on the chosen extrapolation and finite wake length. The
model assumes attached, inviscid, incompressible flow and a thin sheet.
Use the tabulated sensitivity alongside any comparison to a resolved
viscous flow with thickness, finite boundaries and a moving wall.
