# Finite section rotations on the cantilever

The [rotating beam](../terra/beam_rotation.py) lets the spar shorten its **projected** span as it bends. Every cross-section remains rigid and perpendicular to the curved spar. The supplied section properties still determine the mass and stiffness. This is a planar, inextensible beam with twist. It omits in-plane bending, shear, axial strain, warping, material nonlinearity and contact. It cannot recover a three-dimensional stress field.

For the [Molyneux wing](molyneux.md), copy [the beam case](../cases/beam-wing.json) and set `"beam_motion": "rotating"`. Use zero incidence, endpoint fluid loads and `compression_g=0`. Keep chord, section data, mode count, damping, excitation and flow controls fixed for a comparison to the linear case. Choose a fresh output directory. In `coordinates.npz` the stored `phi`, `dry_M` and `M_displaced` are reference quantities. At finite angle the current nodal motion differs from `phi` times the coordinates. The [linear replay](beam-replay.md) excludes rotational histories.

## Configuration and virtual work

Let $s$ be the undeformed distance along the spar. The derivative of the original down-positive bending field gives the tangent angle $\beta(s)$, with its semichord scale retained. The twist basis gives the nose-up angle $\theta(s)$. Define an orthonormal triad

$$
t=(0,\cos\beta,-\sin\beta), \quad a=(0,\sin\beta,\cos\beta),
\quad d=e_x\cos\theta-a\sin\theta,\quad n=e_x\sin\theta+a\cos\theta .
$$

The spar $r(s)=r(0)+\int_0^s t(\sigma)\,d\sigma$ has unit-speed tangent. A material point at chord offset $\xi$ from the spar and height $z$ moves to $X=r+\xi d+z n$. A Legendre integration matrix evaluates the antiderivative of the tangent interpolated on 64 Gauss points. The code evaluates trigonometric differences directly to preserve tiny displacements. The local volume ratio is $1+\beta'(z\cos\theta-\xi\sin\theta)$, where a prime denotes a derivative in $s$. A nonpositive value at any geometry node rejects that trial. This check cannot exclude every inversion between nodes or distant self-contact.

For the coordinates $q$ the code differentiates the position map analytically. With $J=X_{,q}$ the nodal velocity is $J\dot q$, acceleration is $J\ddot q+\dot J\dot q$ and a spatial nodal force $f$ produces $Q=J^T f$. Thus instantaneous power is the same in the nodal and generalized variables. The velocity-quadratic acceleration includes both mixed bending and twist terms. The zero-configuration Jacobian recovers the linear cantilever fields.

The dry kinetic energy uses line mass $m$, mass offset $e$ positive aft and radius $r_G$ about the mass axis. The elastic energy assumes constant bending rigidity in the plane of flexure and constant torsional rigidity.

$$
T_\mathrm{dry}=\tfrac12\int_0^L m\big(\lvert \dot r+e\dot d\rvert^2+
r_G^2\lvert\dot d\rvert^2\big)\,ds,\qquad
V=\tfrac12\int_0^L \big(EI\,\beta'^2+GJ\,\theta'^2\big)\,ds .
$$

If displaced mass is enabled, subtract $\dot X^T M_f\dot X/2$ from $T_\mathrm{dry}$, using the same consistent reference-volume mass $M_f$ as the linear model. The map from section vectors to wet nodes has constant coefficients $1,\xi,z$. Projecting $M_f$ onto these section fields once retains all cross-node contributions. At every configuration both $J^T M_f J$ and $J^T M_f\dot J\dot q$ enter the subtraction. `displaced_load(state)` returns $J^T M_f\ddot X$ to **add** to raw $Q$ when estimating the load for the dry equation. This is a moving-volume approximation to the fictitious interior fluid. It does not independently measure exterior traction.

## Time integration and diagnostics

Each fluid iteration calls `trial(old,force)` from the same accepted state. Use trapezoidal kinematics for $q$ and $v=\dot q$. Write $M(q)\ddot q+g(q,v)$ for the generalized material inertia derived from the effective kinetic energy $T$, including its convective term. With $h=\Delta t/2$ the quasi-Newton search matrix is $M(q)+hC+h^2K$. The algorithm checks the full endpoint residual $M\ddot q+g+Cv+Kq-Q$ after updating all configuration-dependent terms. Each component must be within $10^{-13}$ N m plus $2\times10^{-12}$ times the sum of the five absolute term magnitudes. It raises an error after 16 unsuccessful evaluations. The search matrix omits derivatives of the moving inertia and force arms. Time-step refinement is important when angular rates grow.

`work_diagnostic(old,new,f0,f1)` takes endpoint nodal forces in N. All returned scalars are in joules, with positive work into the solid. An overbar denotes the arithmetic average of endpoints. Define $R=M\ddot q+g$ and $D=\Delta t\,\bar v^TC\bar v$.

| Field | Meaning |
|---|---|
| `nodal_work_J` | $W_X=\bar f^T\Delta X$ |
| `generalized_work_J` | $W_q=\bar Q^T\Delta q$ |
| `work_gap_J` | $W_q-W_X$, saved as `work_projection_error_J` |
| `inertia_gap_J` | $\Delta T-\bar R^T\Delta q$ |
| `residual_work_J` | $\bar R^T\Delta q+\Delta V+D-W_q$ |
| `energy_error_J` | $\Delta T+\Delta V+D-W_X$, the sum of the three preceding gaps |

Finite-step work and inertia gaps can persist even when the residual and instantaneous power defect are tiny. Trapezoidal integration does not conserve nonlinear energy exactly. Check cumulative drift relative to peak energy and repeat with smaller steps. The tip twist is measured about the bent tangent. `max_rotation_rad` is the greatest principal rotation angle of a section frame at the wet stations.

The [dry tests](../tests/test_beam_rotation.py) check the clamped rest limit, independent centerline quadrature, velocities and accelerations, virtual power, kinetic energy, derivatives of the inertia matrix, displaced-fluid projection, reversible trials and the work split. A free-motion test halves the time step twice. It checks second-order coordinate convergence and a reduction in peak relative energy drift by a factor above 3.7 per refinement. Run `python -m pytest -q tests/test_beam_rotation.py` without an ASTRA binary.

## One gust on the three-dimensional wing

The [paired release](studies/beam-rotation.json) changes only the beam equations. The exterior remains a three-dimensional ASTRA calculation using the Roma kernel, recursive collision and the Smagorinsky closure, 16 lattice spacings per chord and a 27.7368 m/s stream. Both wings start from rest. The 0.02 m/s vertical inlet gust ends after 0.125 s. Both histories reach 1.5 s after 36,400 accepted steps.

| Measurement | Linear | Rotating |
| --- | ---: | ---: |
| Peak quarter-chord tip motion (mm) | 47.77 | 73.59 |
| Peak twist about the spar (°) | 49.08 | 81.68 |
| Peak absolute clamp bending moment (N m) | 12.94 | 26.98 |
| Peak absolute clamp torque (N m) | 35.53 | 69.86 |
| Peak mechanical energy (J) | 14.18 | 38.26 |
| Maximum interface iterations | 3 | 4 |

**The motions differ before either reaches a large angle.** Through 0.25 s, the largest section angles are 0.00339 and 0.00371 rad. Over that interval the RMS twist difference is 34.5% of the linear RMS. Between 0.25 and 0.80 s the fitted linear twist frequency is 9.371 Hz and the rotating value is 8.788 Hz. The corresponding fitted growth rates are +4.53 and +5.01 s⁻¹. The relative residuals are 2.27% and 2.42% over fewer than six cycles. No time shift was used to align the traces.

The [saved-state check](../tools/beam_angles.py) reconstructs all accepted generalized equations and 121 snapshots of the nodal geometry and forces for each wing. For the rotating wing the largest equilibrium error is $8.33\times10^{-11}$ N m. The maximum absolute energy error, 85.98 µJ, is 2.25 parts per million of peak energy. The final error of −83.21 µJ consists mainly of −88.78 µJ from the work projection and +5.58 µJ from the inertia quadrature. The smallest sampled section Jacobian over the full history is 0.9801.

The linear model exceeds 0.05 rad at 0.8654 s. Its later deformed shape stretches the chord artificially. The rotating model maintains the sectional dimensions, but its largest motion spans 0.812 chord and the maximum sampled lattice Mach number is 0.241. This calculation omits structural effects such as in-plane bending. The coarse wall also changes the aerodynamic forces substantially. Use these large excursions as a numerical comparison of kinematics. They cannot establish a physical limit cycle or a safe flight speed.

### Does reducing the gust remove the difference?

[Repeating both releases with a 0.0002 m/s gust](studies/beam-rotation-small.json)
keeps every section below 0.000038 rad through 0.25 s. The RMS difference
in tip twist over that window is 0.000278°, still 34.5% of the linear
response. Both wings complete 36,400 steps with at most three iterations.
The peak tip twists over 1.5 s are 0.550° and 0.981°. Replaying the
rotating wing gives a maximum equilibrium error of $1.04\times10^{-13}$
N m. All 121 frame loads on each wing project back to the stored values.

![Early and late twist of both descriptions at two gust strengths](figures/beam-rotation.png)

The [force-arm check](beam-arms.md) explains why a small angle can matter.
Even the **mean** streamwise load exerts a different moment when its
lever arm turns. Its measured derivative is 9.09% of the first torsion
stiffness for both pulses. Over the first 0.25 s, multiplying the weaker
pulse's twist difference by 100 reproduces the stronger pulse's difference
to 0.29% in RMS. This close match breaks down later. Both histories include
changes to the exterior loads as the two wings move apart.

### Does the wall treatment affect this comparison?

[Repeating the 0.02 m/s pulse with the sharp wall](studies/beam-rotation-sharp.json)
gives much smaller motion in both descriptions. The 36,400-step
linear and rotating trajectories stay below 0.0114 and 0.0128 rad at
all sections. Their maximum quarter-chord tip displacements are 1.376
and 1.364 mm. Their peak twists are 0.648° and 0.728°. The similar
maximum displacements mask a difference in the histories. Over 0–0.25 s
the RMS differences are 14.8% of the linear signal in displacement and
39.6% in twist.

Here the changing kinematics also affect which sites are in the solid.
The linear wing covers 921 sites and frees 863 over the run. The
rotating wing covers 1,058 and frees 1,000. Neither uses a geometry
retry. Both runs need at most three interface iterations. A signed
difference between these trajectories combines lever arms, fluid
reaction and the discrete moving boundary. The [pulse check](beam-wing.md#measured-setting-releases)
compares two excitation levels with each wall treatment.

[The five-point Bao kernel](studies/beam-rotation-bao5.json) gives another
large response. Through 0.25 s every section angle remains below
0.0061 rad, yet the RMS differences reach 52.0% of the linear
quarter-chord motion and 42.3% of the linear twist. Between 0.25 and
0.80 s the twist fits give 9.282 and 8.593 Hz, with growth of +6.05
and +7.48 s⁻¹. These fits span 5.1 and 4.7 cycles and have relative
residuals of 1.81% and 2.91%.

Both Bao runs reach 36,400 steps. The peak twists reach 45.81° and
89.14° over 1.5 s. The respective peak clamp torques are 32.91 and
81.34 N m. All 121 frame load projections match in each run. For
the rotating wing the maximum equilibrium defect is
$1.96\times10^{-10}$ N m, and the maximum energy error of 0.419 mJ
is 8.92 parts per million of peak energy. The smallest sampled
section Jacobian is 0.9751 and the peak lattice Mach number is 0.245.
These checks establish internal consistency at the saved resolution.
The spread across the three walls leaves the physical amplitude
undetermined. The [prescribed-motion comparison](beam-orbit.md)
holds the kinematics fixed to isolate the fluid work.

### Reproduce the paired release

For the other wall comparisons, substitute `sharp` or `bao5` for `roma`
in the generator and case names and use the `one` and `rotating`
controls. Use new input and result paths for each comparison.

Generate a separate input folder for each case. Run each `pilot-` input and inspect its timing first. The large histories are independent and can be replayed without repeating ASTRA.

```sh
for rule in one rotating small rotating-small
do
    python -m tools.beam_study --generate "runs/input-$rule" \
        --levels 16 --walls roma --speeds 100 --control "$rule"
    id="cantilever-roma-100-16-$rule"
    terra run "runs/input-$rule/pilot-$id.json" --out "runs/pilot-$id"
    terra estimate "runs/input-$rule/$id.json" --pilot "runs/pilot-$id"
done
for rule in one rotating small rotating-small
do
    id="cantilever-roma-100-16-$rule"
    terra run "runs/input-$rule/$id.json" --out "runs/$id"
done
python -m tools.beam_angles runs/cantilever-roma-100-16-one \
    runs/cantilever-roma-100-16-rotating --out runs/angles.json
python -m tools.beam_angles runs/cantilever-roma-100-16-small \
    runs/cantilever-roma-100-16-rotating-small --out runs/angles-small.json
python -m tools.beam_angle_plot runs/angles-small.json runs/angles.json \
    --out runs/angles.png
terra view runs/cantilever-roma-100-16-one runs/cantilever-roma-100-16-rotating \
    --out runs/angles.html
```
