# Strong partitioned coupling

A solid owns its nodal displacement, velocity and acceleration. Each fluid region owns its conservation variables and its clock. All participants cover the **same** physical interval. Coupling iterations do not advance time. The accepted structural state uses the sum of the forces at the new time level.

## Motion, force and work

A marker follows a fixed pair of local coordinates $(a,b)$ on an outward-wound quadrilateral face. Row $H_j$ of the motion map contains $(1-a)(1-b),a(1-b),ab,(1-a)b$ on its four nodes. At each trial,

$$
X_f=H(X_s+u),\qquad v_f=Hv,\qquad f_s=H^T F.
$$

Here $F$ is integrated force **on the solid** in newtons per marker. For a surface traction, evaluate $F_j=(-p_j n_j+t_j)A_j$ with normal pointing out of the solid. Positive bore pressure pushes the inner wall outward. Positive annular pressure pushes the outer wall inward. A solver that already integrates force must omit the extra area factor. The partition of unity and common coordinates preserve total force and moment. For arbitrary virtual motion $\delta u$,

$$
\delta u^T f_s=(H\delta u)^T F.
$$

This identity is algebraic even for nonmatching meshes. `Interface.balance` checks force, moment and power at the same geometry. Differences between a trial velocity and the accepted velocity create a separate, finite power defect. Power-conjugate transfer follows [Farhat, Lesoinne and Le Tallec](https://doi.org/10.1016/S0045-7825(97)00216-8). It does not remove numerical viscosity or guarantee a converged coupled step.

## How a step converges

1. Check all clocks. By default the initial velocity guess is $v^n+\Delta t\,a^n$ and the displacement guess is $u^n+\Delta t(v^n+v^*)/2$. Supplying `predictor_force` at construction instead uses a structural trial with the last total load. Restore that load when restarting with this option.
2. For each region evaluate wall positions, velocities and face areas at the current guess. Call the fluid's reversible `trial` from its **committed** state. Sum all mapped reactions and any prescribed endpoint nodal load.
3. Solve the structural virtual-work equations from the original structural state, using average-acceleration Newmark integration. Evaluate the mismatch between proposed and guessed wall motion. Compare each fluid's marker force to its previous trial independently. Opposing forces on the two sides cannot hide nonconvergence.
4. After at least two trials, accept only if every scaled displacement, velocity and force mismatch is at most one. Otherwise blend the structural guess toward the proposal and repeat. The relaxation factor changes convergence speed within a physical step. The controller never accepts a single lagged exchange.
5. A failure discards every candidate and leaves the accepted time unchanged. A successful `commit` must be a no-fail state swap. Perform all numerical checks and allocations in `trial`. A third-party participant with a fallible commit requires its own recovery protocol.

For each region and variable use $\|a-b\|_\infty/(\epsilon_{abs}+\epsilon_{rel}\max(\|a\|_\infty,\|b\|_\infty))$. Displacement scales use increments from $u^n$, velocity scales use endpoint values and load scales use integrated marker forces. Force absolute tolerances are in N **per marker**. Retest tolerances after changing quadrature density. The printed ratio is the maximum across these independent tests.

The combined residual $r_k$ concatenates $2H\Delta u/\Delta t$ and $H\Delta v$ in m/s over all regions. With $d=r_k-r_{k-1}$ the next update uses $\omega_k=-\omega_{k-1}r_{k-1}^T d/(d^T d)$ clipped between `omega_min` and `omega_max`. Degenerate differences keep the previous factor. This is [Aitken dynamic relaxation](https://doi.org/10.1007/s00466-008-0255-5). If a light structure in a heavy fluid is hard to converge, inspect the residual history, reduce the starting weight, tighten the fluid projection or reduce the physical time step. Never treat a rejected step as a sample.

## Connect a solver

```python
from terra.coupling import Coupled, Controls, Region
from terra.solid import Newmark


def attach(solid, first_surface, second_surface, inner_flow, outer_flow):
    dt = inner_flow.dt
    dynamics = Newmark(solid, dt)
    regions = [
        Region("bore", inner_flow, first_surface),
        Region("jacket", outer_flow, second_surface),
    ]
    controls = Controls(rtol=1.0e-7, max_iter=60)
    return Coupled(dynamics, dynamics.initial(), regions, controls=controls)
```

The snippet assumes zero initial loading. For nonzero initial loads pass the sum of the mapped initial reactions and external nodal forces to `dynamics.initial(force=...)`. For a `Duct` or `Cavity`, pass the fluid's own `surface` to `Region`. A separately constructed surface must have identical marker positions, areas, normals and nodal interpolation in the same order. These solvers store wall data at construction, so keep the mapping unchanged.

If the solid starts displaced by `u0`, initialize each acoustic fluid with `d0=surface.H @ u0` (metres) and its actual gauge pressure `p0` (Pa) at that displacement. `d0` sets the starting swept volume relative to the fixed reference mesh. The first step compresses the fluid only through the subsequent change in swept volume. The default `d0=None` means zero starting sweep. A nonzero pressure on an initially undeformed structure may deliberately launch a transient.

At step zero Terra compares the projected swept volumes at every duct cell or cavity pressure node, allowing roundoff in volume strain. Tangential slip is allowed. For later steps preserve the exact accepted fluid state on restart. Its last wall iterate can differ slightly from the solid endpoint within the coupling tolerance. The [preloaded piston tests](../tests/test_acoustic_start.py) cover equilibrium, pressure release and restart.

Each region needs its own transaction with constant positive `dt` in seconds, integer `step` and three methods. Terra checks both the fluid and structural clocks before starting and again before committing. Its wall adapters identify the underlying solver even when nested. A third-party adapter that shares a solver must expose a `terra_transaction_owner` property returning the same underlying object for every wrapper, stable over the simulation. Terra compares object identity. Each distinct solver can advance only once per step.

| Method | Contract |
| --- | --- |
| `trial(positions, velocities, areas)` | Shapes $(N,3),(N,3),(N,)$ in m, m/s, m². Replace the pending state. Return $(N,3)$ integrated reactions in N. |
| `commit()` | Swap in the pending state and increase the physical step by one. |
| `rollback()` | Discard a trial with or without an existing pending state. Keep accepted data and clock unchanged. |

Both `commit` and `rollback` must be infallible. Perform all numerical checks and fallible work during `trial`. Terra can discard pending trials on a failed step. It cannot undo a participant that has already committed.

Structural `trial(state, force)` must leave its inputs untouched. It can return reusable scratch storage. Terra copies the predictor before relaxation and saves a separate structural time station on acceptance. Keep custom states small and copyable, including any additional coordinates needed to restart a trial. Keep solver resources on the dynamics or solid. Treat both the initial state and accepted states as immutable. To edit an accepted field independently, use e.g. `u = answer.state.u.copy()`. The arrays on the accepted state are read-only.

An optional `trial_displacement(displacement, velocities, areas)` accepts marker displacement from the reference surface directly, with the same transaction rules. This avoids cancellation for the small motions in the acoustic models. All patches belonging to one connected fluid state belong in one `Interface`, so the solver advances once. Call `answer = system.advance(external)` with an optional nodal force at $t_{n+1}$. The result contains state, marker forces keyed by region, total nodal force, coupling history and power mismatch. See [source](../terra/coupling.py) and [rollback tests](../tests/test_coupling.py). The library checks shape, finiteness, clock alignment and region uniqueness. The caller owns the physical validity of the chosen surfaces and boundary conditions.

## Two independent pressure fields

The [duct model](../terra/acoustics.py) resolves axial acoustics with reference area $A$, density $\rho$, sound speed $c$, bulk modulus $B=\rho c^2$, pressure $p$ at cell centers and axial velocity $w$ on faces. The linear wall term is the volume swept **into** a fluid during the step. For length $\ell$ per cell, with $D$ the signed face flux operator and $s$ the cumulative swept volume,

$$
(A\ell/B)\dot p=-Dw+\dot s,\qquad M_w\dot w=D^T p+b-\gamma M_w w .
$$

End faces have half the mass of interior faces. Prescribed pressure enters through $b$. A sealed end has zero velocity. Trapezoidal integration uses the actual trial change in swept volume. Pressure force uses the reference normal and area, consistent with this linearization. The discrete fluid energy change equals end work plus midpoint pressure times swept volume minus drag loss. The wall contribution cancels the structural midpoint work at a converged step. The combined energy history includes structural damping, both fluid energies and all end work.

The [tube](../terra/tube.py) has independent bore and annular pressures. Polygonal areas agree with the inscribed structural mesh. End nodes cannot translate axially, and four meridians suppress tangential motion. This models a straight conduit with small pressure perturbations, a fixed outer jacket, no resolved radial fluid inertia and no convective mean flow. It cannot predict turbulent mixing or a local jet. See the [elastic-pipe wave model](https://www.jstage.jst.go.jp/article/ast1980/15/4/15_4_269/_pdf#page=2) for related linear wave physics.

For an axially uniform sealed ring of radii $a,b$ inside a fixed jacket of radius $R$, the continuum tractions satisfy
$\sigma_{rr}(a)=2B_i u(a)/a$ and $\sigma_{rr}(b)=-2B_o b\,u(b)/(R^2-b^2)$.
A plane-strain radial mode is a combination of $J_1(kr)$ and $Y_1(kr)$ where $k=\omega\sqrt{\rho_s/(\lambda+2\mu)}$. Apply both tractions to determine $\omega$. This is the continuum reference for the **specified** two fluid models. The [benchmark](../terra/benchmark.py) also eliminates each uniform pressure analytically to add one rank-one stiffness to an independent monolithic FE eigenproblem. For monolithic frequency $\omega_h$, trapezoidal integration predicts $2\arctan(\omega_h\Delta t/2)/\Delta t$. These three comparisons isolate spatial, temporal and coupling errors.

## Two viscous fluids outside and inside

The [sandwich case](../terra/sandwich.py) uses two independent three-dimensional ASTRA lattices on opposite sides of a solid, with different viscosities and densities. The outside plate drives a cosine velocity after a smooth start. The inside plate is stationary. The kinetic and elastic response of the middle layer determines **both** interface velocities. In-plane uniform tangential motion and periodicity in $x,y$ permit a reflected copy of each channel in $z$. Consequently each immersed wall receives two identical contributions, and only half its reaction belongs to the physical channel. The run records the mirror mismatch. The factor of one half is specific to these symmetries. Applying it to a general curved wall would be incorrect.

For frequency $\omega$, use $G^*=G(1+i\omega\beta)$ and $k=\omega\sqrt{\rho_s/G^*}$. Let $U$ contain displacements of the two faces, $h$ the layer thickness and $V$ the two plate velocity phasors. With $q_j=\sqrt{i\omega/\nu_j}$ and channel depth $H$ define
$Z_j=\rho_j\nu_j q_j\coth(q_jH)$ and $B_j=\rho_j\nu_j q_j/\sinh(q_jH)$. Continuity of shear traction gives

$$
\left[
\frac{G^* k}{\sin(kh)}
\begin{pmatrix}\cos(kh)&-1\\-1&\cos(kh)\end{pmatrix}
+i\omega\,\mathrm{diag}(Z)
\right]U=\mathrm{diag}(B)V .
$$

The closed-form displacement interpolates with sine functions through the solid. Velocity interpolates with hyperbolic sine from $i\omega U_j$ to $V_j$ through each fluid. The benchmark measures both transmitted tractions and both profiles, plus amplitude, phase and cycle-to-cycle change. The optional [single sheet](../terra/shear.py) has two fluid sides in a single periodic box. It uses the full reaction and an independent expression with $Z=2\rho\nu q\tanh(qH/2)$. These laminar comparisons disable subgrid viscosity. They test load transmission in a tractable motion class. Arbitrary moving boundaries between two three-dimensional fluids need domain-specific boundary treatments.

The [measured layer comparisons](layers.md) report wall motion, shear traction, full velocity profiles and sensitivity to marker interpolation on aligned grids.

## Gas crossflow outside a liquid-filled pipe

The following equations describe the original axial duct. For a volumetric liquid use the [3-D pressure and velocity potential equations](cavity.md) and the [matched crossflow example](bore.md). Its pressure already supplies the transverse liquid inertia.

One industrial motivation is vibration of tube heat exchangers with different flows on either side of the tube wall. An example in the literature investigates [natural-frequency drift under internal and cross flow](https://www.journal.shu.edu.cn/EN/10.12066/j.issn.1007-2861.2322). The [crossflow example](../cases/crossflow.json) is a separate demonstration problem, with no attempt to match the apparatus or predict a service limit.

Two independent fluids advance at a common physical time step. The gas uses ASTRA's 3-D moving-wall projection with freestream along $x$ and a periodic repeating length $L$ along the pipe axis $z$. Its immersed surface is the outer circumference only. Both end rings are mechanically clamped. The repeating span must contain an integer number of lattice spacings. The three clearances are inlet distance, outlet distance and transverse half-width in **diameters measured from the pipe axis**. Outer drag and lift use the projected area $2R_oL$.

The bore uses independent acoustic pressure and axial velocity with a pressure pulse at one end. A second contribution accounts for transverse inertia of liquid translating with the sections. For $T$ mapping nodal motion onto mean inner-ring translation, the mass added to the structure in $x,y$ is the consistent line mass $T^T M_{line} T$. A segment of length $l$ contributes the two-node matrix

$$
M_{line,e}=(\rho_i A_i-\rho_o A_o)\frac{l}{6}
\begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

The areas are those of the inner and outer polygons. The subtraction approximately removes the closed numerical gas translating inside the outer immersed surface. This term has no action on uniform breathing, axial motion or pure torsion. The current case requires a positive net transverse line mass. The history balances solid plus transverse-column kinetic energy, elastic energy and acoustic energy against gas traction work, liquid end work and damping. The outer gas energy is outside that control volume. The residual acoustic effect of the fictitious gas, leakage through an under-resolved wall, detailed radial liquid dynamics, liquid convection, axial through-flow instability and heat transfer remain outside this approximation.

Run `terra run cases/crossflow.json --out runs/pipe`, then `terra view runs/pipe --out runs/pipe.html`. The saved flow section shows axial vorticity, gauge pressure and subgrid viscosity of the exterior gas, and the history has bore pressure and wall translation. Inspect the pulse against the run with a zero-pressure inlet to isolate feedback. The NPZ contains both `bore_pressure` and `bore_velocity` as well as the exterior fields. The default gas resolution and short time horizon are intended to check data exchange, with no estimate of a developed shedding frequency.

## An interval impulse and an endpoint pressure in one solve

The [enclosed ASTRA model](enclosed.md) accepts `"time_scheme": "impulse"` in its `lattice` options. It returns a momentum transfer over the time interval divided by the step. Its cut geometry still uses the proposed end displacement. Its velocity boundary uses $(v_n+v_{n+1})/2$. With an average-acceleration Newmark solid, this is exactly the displacement increment divided by the step, up to the interface residual.

Write $L_n$ for the force samples from endpoint participants, $J$ for the sum of the current interval impulses per second and $J_-$ for the previous such sum. All include the solid transfer operators. The discrete equation is

$$
 M\frac{v_{n+1}-v_n}{\Delta t}
 + C\frac{v_{n+1}+v_n}{2}
 + K\frac{u_{n+1}+u_n}{2}
 = \frac{L_n+L_{n+1}}{2}+J.
$$

The stored acceleration balances $L_n+J_-$. For each structural trial, `Newmark.trial_interval` adds $M^{-1}(J-J_-)$ to a temporary starting acceleration. The endpoint force is $L_{n+1}+J$. Thus the new impulse is used at both ends of this interval, and the endpoint reaction remains available for the next solve. In a reduced basis the inverse acts in mass-normalized coordinates. Rejected trials do not alter either starting load. A trial uses only loads and motions exchanged at the current step.

`Accepted.work(old, last)` uses the right-hand side above dotted with the actual displacement increment. For an interval participant, the power defect uses half the final velocity residual. This also gives a direct consistency check between force times displacement and ASTRA's work with the imposed wall velocity. The restart includes both the actual last load and the selected time convention.

The unqualified `endpoint` convention remains available for comparison. Applying it to a streamed impulse averages two successive intervals and shifts the load in time. Even a small shift can change the work sign in a lightly damped problem.

### Sharp exterior wall

A three-dimensional sharp wing with linear kinematics can also set
`"outer_time_scheme": "impulse"`. The option uses the same centered wall
velocity and interval force for the exterior. It works with the clamped
model or a linear heave and pitch support. The optional support pulse is
still an endpoint load. Pressure work in an acoustic chamber and the force
history in each viscous chamber retain their own time conventions.

The saved lift, moment, per-vertex force and acceleration of an impulse case
use the streamed force divided by step duration at the end geometry. The
aerodynamic work uses this one load times the displacement increment. The
rigid support coordinates use the same quadrature for pitch and plunge.
The preceding raw vertex load is part of the structural checkpoint, so
restarting requires the same time convention. The exterior flow analysis
reports `interval_body_J` in place of `endpoint_body_J` for an interval wall.
The correction from the residual wall velocity uses the actual velocity
quadrature. Their sum can be compared directly to structural work from
the exterior.

The snapshot array `force` contains the total force in the discrete equilibrium equation at the end of the step. Section forces and sampled static compliance use that array. Wing runs with one or more impulse regions also write `increment_force` in newtons. Its product with the nodal displacement increment gives the structural load work. The [vibration design](vibration-design.md#timing-of-the-projected-force) uses this second array for sampled harmonic fits.

The default exterior setting is `endpoint`, as in earlier release studies.
The impulse option applies to the link boundary. Diffuse markers constrain
a predicted velocity field and use their own endpoint transfer. A large
change between the two sharp-wall solutions indicates timing sensitivity.
A positive energy balance from a particular exchange method cannot by
itself establish a physical instability.

### Paired test on a freely vibrating wing

Start from the two spring-mounted cases in the [release study](sweep.md).
Use a 6 or 9 m/s stream, identical forcing, the same physical mass and a
sharp link surface. Hold resolution, time step, collision, support,
boundary conditions and binaries fixed within a pair. Compare full-window
pitch growth, the rate inferred from mechanical energy, and peak absolute
pitch. Keep both strict attempts. When necessary repeat a rejected
coupling with `link_retry` enabled in `recovered-<name>` and
[check its prefix](replay.md). A failed attempt stays in the audit and
an incomplete pair has no rate difference.

We also sum the **absolute** difference between work on the structure and
work from the streamed impulse after correcting for the remaining coupling
velocity error. The normalization is the sum of absolute structural work
increments, starting at the first step. Positive and negative errors
cannot cancel. For impulse timing the tolerance in joules is
$10^{-20}+10^{-8}\sum_n |W_n|$. Endpoint timing is measured against
the same expression without requiring the quadratures to coincide.
Check the change with step size before interpreting an apparent change of
stability close to zero growth.

```sh
python -m tools.wing_matrix --levels 16 24 --speeds 6 9 --threads 1 \
  --collision recursive --boundary radiation --wall sharp --out runs/timing-inputs
# Run separately so a rejected strict case does not hide its partner.
for f in runs/timing-inputs/sharp-rec-rad-spring-?-{endpoint,impulse}-{16,24}.json; do
  name=$(basename "$f" .json)
  terra run "$f" --out "runs/$name" || echo "Inspect runs/$name/status.json"
done
python -m tools.impulse_wing --runs runs --levels 16 24 --speeds 6 9 --out runs/timing.json
```

The shell loop uses Bash brace expansion. For the optional time refinement
also run the inputs ending in `-endpoint-half-dt-<level>` and
`-impulse-half-dt-<level>` and add `--half` to the audit.

For a third check, keep the same source tree, binaries, single worker and
clock as in both sharp-wall runs. On the marker surface the co-moving
interior fluid is included in the computation. Subtract its mass from the
structural equation while preserving the physical dry mass of the wing and
fixture. On the sharp surface no such fluid is present. Compare these
two complete interface models, including how they treat interior mass.

```sh
python -m tools.wing_matrix --levels 16 24 --speeds 6 9 --threads 1 \
  --collision recursive --boundary radiation --wall diffuse --out runs/marker-inputs
for u in 6 9; do
  for n in 16 24; do
    tag=rec-rad-spring-$u-$n
    terra run "runs/marker-inputs/$tag.json" --out "runs/paired-$tag"
  done
done
python -m tools.impulse_wing --runs runs --levels 16 24 --speeds 6 9 \
  --paired --out runs/three-walls.json
```

The paired audit checks both physical masses, retained modal basis size,
support constants, material, exact input files, solver digests, step count,
structural work balance and convergence. This option uses the base step
for the marker controls. It keeps the two sharp timing conventions
separate. A change of sign between them raises a question about time
integration before attributing that change to the interface geometry.

### How much difference did the force timing make?

The [paired archive](studies/impulse-wing.json) includes the two
sharp-wall histories and the Roma marker control at each condition.
Rates here are pitch envelope fits in s⁻¹ from 0.30 through 1.00 s.
The last two columns give the normalized sum of absolute quadrature
differences over the whole trajectory as fractions of absolute work.

| Speed (m/s) | Sites per chord | Roma rate | Endpoint rate | Impulse rate | Endpoint difference | Impulse difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 16 | −0.043 | −2.011 | −1.995 | 0.00832 | 6.62 × 10⁻¹³ |
| 9 | 16 | +1.982 | −0.734 | −0.706 | 0.00223 | 4.85 × 10⁻¹³ |

At 6 m/s both sharp histories meet the [decay criteria](sweep.md).
Centering the impulse reduces the work discrepancy by ten orders of
magnitude while changing the fitted rate by 0.016 s⁻¹. Switching
from sharp links to markers at the same timing changes the fitted
rate by 1.97 s⁻¹. At 9 m/s the sharp fits leave 17.4–17.6% relative
residual, above the 15% limit for the direction check. Both are
classified as uncertain. The marker result passes the growth checks.
The sign of a single fitted number would conceal that distinction.

The impulse correction is valuable for energy accounting. At this
resolution it cannot explain the difference between the two treatments
of the same moving surface. See [prescribed section trajectories](harmonic-orbits.md)
for a separate test where the motion itself is identical.
