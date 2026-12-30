# Finite rotation on a heave and pitch support

The [spring-wing example](../cases/wing-springs.json) uses a linearized mount by default. Set `"support_motion": "rotating"` to rotate the body and its elastic modes through the actual support angle. It also works for a rigid airfoil with a specified mass and moment of inertia. Use zero incidence in the reference mesh. This model allows large support pitch and assumes small strains and small local elastic rotations in the moving frame. For large *elastic* rotations on a clamped support see [finite dynamics](finite-dynamics.md).

## Virtual work

Use the semi-chord $b$, a dimensionless positive-down heave $h$, nose-up pitch $\theta$ in radians and the clamped modal amplitudes $e$. Define $d=-b\,e_z$, $Gx=e_y\times x$ and $R=\exp(\theta G)$. For a point $r$ measured from the elastic axis, set $p=r+\Phi e$. The current position relative to the original axis is

$$ x=h d+R p. $$

In rotating axes, $J=[R^T d,\ Gp,\ \Phi]$ maps virtual displacements of the coordinates $q=(h,\theta,e)$ to virtual displacements of each node. Hence

$$ \delta W=\delta q^T J^T R^T F,\qquad
\dot q^T J^T R^T F=\dot x^T F. $$

The forces $F$ are returned by the interface in laboratory axes. The pitch moment uses the current arm measured from the translating elastic axis. The quarter-chord coefficient in the history has a different, fixed origin. A force perpendicular to the original surface need not be perpendicular to the rotated surface.

## Inertia and time integration

Material acceleration in the moving frame is

$$ R^T\ddot x=J\ddot q+2\dot\theta G\Phi\dot e+\dot\theta^2G^2p. $$

Project all three terms with the consistent mass. Translation, pitch and elastic motion exchange momentum, including the Coriolis term and the centripetal acceleration. Each mesh integration is over a fixed set of vector fields and their images under $G$ and $G^2$. The time loop uses only a small precomputed matrix of mass products. For a diffuse wall with the interior correction enabled, the subtracted fluid mass follows the same motion. The remaining support mass has its center on the chord line. Its off-diagonal mass entry varies with $\cos\theta$. A full rigid body uses the specified mount inertia directly.

At each fluid trial solve the nonlinear average-acceleration Newmark step from the last committed state. Iterate current arms, inertia and velocity-dependent acceleration to convergence. Failure of this inner iteration rejects the step. The stiffness, viscous damping and elastic modes are constant in the rotating frame. The low-amplitude [strip calculation](sweep.md) is a linearization at rest.

## How to check a run

* `fields.npz` contains the total displacement, velocity and acceleration in the laboratory frame. Elastic cases also contain `u_elastic`, the displacement in body axes with the support motion removed. Recover strains, stresses, cell energy and ply stresses from that field. Rigid cases have no elastic fields.
* `work_J` is the nodal force trapezoid integrated over the displacement increment. Heave, pitch and elastic work use the conjugate generalized forces at each end. Their sum plus `work_quadrature_gap_J` equals `work_J`. For nonlinear kinematics these two quadratures can differ even at a fully converged interface. Examine the accumulated energy defect and repeat with a smaller time step.
* [The sweep](sweep.md) reports `peak_rigid_arm_stretch`, the maximum fractional extension $\sqrt{1+\theta^2}-1$ introduced by the linearized rigid rotation. It is zero by construction with finite rotation. Example values for the linearized motion are 0.015% at 1° and 1.51% at 10°. This geometric diagnostic does not define an allowable or an accuracy tolerance.
* [Regression checks](../tests/test_rotating.py) differentiate the nodal motion independently, project Cartesian inertia, compare nodal and generalized power, check the rigid two-coordinate equations, halve the time step in a dry undamped run and exercise coupled restart with both types of solid.

## Effect on the gust response

These [paired runs](studies/free-wing.json) differ only in the treatment of support motion. They use the same two-cycle vertical gust and the same analysis interval as the [speed sweep](sweep.md).

| Cells per chord | Speed (m/s) | Small-angle peak (°) | Finite-turn peak (°) | Small-angle pitch rate (s⁻¹) | Finite-turn pitch rate (s⁻¹) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 9 | 1.043 | 1.540 | +1.982 | +2.312 |
| 24 | 6 | 0.181 | 0.206 | +0.340 | +0.410 |
| 24 | 9 | 10.693 | 17.396 | +5.596 | +6.105 |

All three finite-turn fits grow faster. At the largest amplitude the fitted frequency shifts from 13.89 to 13.53 Hz. The peak cumulative mechanical balance defect in that rotating case is $3.06\times10^{-8}$ of peak mechanical energy or less. Finite rotation removes the rigid-arm extension, while the flexible coordinates still use the clamped linear modes in the moving frame. Grid, wall treatment and initial amplitude dependence limit what the large-motion fit can tell us about the small-motion stability boundary.
