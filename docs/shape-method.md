# Redistributing spanwise thickness at fixed dry mass

[shape_design.step](../terra/shape_design.py) moves material between
[span stations](span-profile.md) of a clamped, small-strain 3-D wing.
It keeps the same logical cells, [layers](ply.md) and any declared
[pockets](pockets.md). All layers at the same station scale together.
Use [topology design](topology.md) for a changing cell mask.

The proposal minimizes the mean static compliance under an array of
prescribed nodal forces. It can answer *where would the same loads do
less work if I moved some of the dry mass?* Changing the surface can
change the loads. Only a new coupled run can assess those changes,
vibration, lift, peak stress or wall clearance.

The [independent taper check](taper-check.md) compares the same dry
profiles at five span resolutions and against cantilever theory. Two
profiles reverse order upon refinement. Check promising intermediate
designs on a finer solid before ranking small improvements.

## A small dry example

Run this from the repository root. The three load cases are a vertical
tip load, an axial load and opposing vertical forces along the chord.
The example uses a deliberately coarse solid for checking the algorithm.

```python
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from terra.pockets import carve
from terra.shape_design import step, validate
from terra.wing import WingCase

params = json.loads(Path("cases/wing-small.json").read_text())
params.pop("kind")
params.update(shape=(4, 5, 3), alpha_deg=8.0, cosine=0.5)
case = WingCase(**params)
validate(case)
mesh = carve(case, case.structural_geometry)
tip = mesh.nodes("tip")
force = np.zeros((3, *mesh.points.shape))
force[0, tip, 2] = 1.0 / len(tip)
force[1, tip, 1] = 0.1 / len(tip)
force[2, tip, 2] = np.sign(mesh.points[tip, 0] - 0.04) / len(tip)

result = step(case, force)
next_case = replace(case, section_thickness_scale=result["after"])
print(result["status"], result["relative_improvement"], result["mass_after_kg"])
```

Here the root multiplier increases from 1 to 1.10 and the tip decreases
to 0.94187. Compliance falls from 3.8370 to 3.5275 mJ (8.07%) at 2.32419 g
of dry mass. This is a synthetic static check with equal sample weights.

Both functions take the same optional keyword arguments. `validate`
checks the dry mesh, materials and controls without solving for motion.
It returns `None` on success. The current profile must already be feasible.

| Control | Default | Meaning |
|---|---:|---|
| `lower`, `upper` | 0.70, 1.30 | Absolute multiplier bounds. Require $0 < l < h$ and $h$ times the nominal thickness ratio below one. |
| `move` | 0.10 | Positive maximum change in each multiplier per call. |
| `max_jump` | 0.30 | Maximum absolute difference between neighboring multipliers. `None` disables it. Zero keeps a uniform wing uniform. |
| `fixed` | `()` | Unique zero-based station indices to hold at their current scales. Index 0 is the root. |

The structural root is always clamped. Add `0` to `fixed` when its
*geometry* must also stay unchanged.

## What is held fixed

Supply global Cartesian forces in N with shape `(samples, active_nodes, 3)`
in the compact order of `carve(case, case.structural_geometry)`. Combine
the simultaneous contributions from both sides of each wall and any
applied loads. Check the source geometry and node IDs before passing a
raw array. Its dimensions alone cannot establish correspondence.
An additional optimized interior cut is unsupported.

For sample $r$, solve the full dry linear statics $K(s)u_r=f_r$ with the
root displacements fixed, even if the dynamic case uses a reduced basis.
Set $C=\langle f_r^T u_r\rangle_r$ in J. This is twice the mean stored
elastic energy. Forces at constrained degrees of freedom do no work.
The same force vector follows its logical node to each new geometry.
Its moment arm can change. Pressure, tributary area and normal direction
are never reapplied in this step. Re-evaluate them in the flow solver.

For a retained element $e$ between stations $j$ and $j+1$, the Hex8
volume satisfies $V_e(s)=V_e(\mathbf 1)(s_j+s_{j+1})/2$. The spanwise
interpolant is linear and the common section rotation preserves volume.
Consequently $M(s)=a^Ts$, where each end of this element contributes
$\rho_e V_e(s)/(s_j+s_{j+1})$ to the corresponding $a_j$ in kg.
This accounts for shells, different layer densities and absent cells.
It excludes all fluids and any displaced-mass adjustment. A reshaped
chamber can have a different volume and fluid mass at the same density.

## Derivative by virtual work

On the free degrees of freedom, differentiate the symmetric static
equations with fixed $f_r$. The compliance sensitivity is

$$
g_j = \frac{\partial C}{\partial s_j}
    = -\left\langle u_r^T K_{,j} u_r \right\rangle_r .
$$

The implementation differentiates the [solid element](../terra/solid_hex.py)
at its eight Gauss points. A dot below means differentiation with respect
to a single station scale. At that station, a node on layer boundary $k$
moves with $\dot X=(k/n_t-1/2)(X_\mathrm{upper}-X_\mathrm{lower})/s_j$.
Every other station stays put. With $N'$ the natural-coordinate
derivatives, $J=X^T N'$, $w=\det J$, $G=N'J^{-1}$, $A=\dot J J^{-1}$
and $t=\mathrm{tr}(A)$, the rates are $\dot w=tw$ and $\dot G=-GA$.

Let $B$ map basis gradients to engineering strains. The default enhanced
element (`enhanced_strain=true`) uses nine internal amplitudes $\alpha$ and gradients

$$
H = \frac{w_0}{w}\operatorname{diag}(\xi,\eta,\zeta)J_0^{-1},
\qquad
\dot H = (t_0-t)H-HA_0 ,
$$

where subscript 0 denotes the element centre. At fixed nodal displacement
the internal amplitudes minimize the energy. Their equilibrium
$\sum_q w_q B(H_q)^T\sigma_q=0$ eliminates the term involving
$\dot\alpha$ from the energy derivative. The material frame and elastic
law stay fixed. Using $\epsilon=B(G)u_e+B(H)\alpha$ and
$\dot\epsilon_* = B(\dot G)u_e+B(\dot H)\alpha$, the element contribution is

$$
g_{e,j}=-\left\langle\sum_q w_q
\left(t_q\epsilon_q^T\sigma_q+2\sigma_q^T\dot\epsilon_{*,q}\right)
\right\rangle_r .
$$

For conventional Hex8 elements omit the $H$ terms. The returned
`gradient_J` sums the contributions at each station. In `stations`,
`benefit_J_per_kg` is $-g_j/a_j$. Moving a small mass from a lower benefit
to a higher one predicts less compliance. `energy_before_J` and
`energy_after_J` split each neighboring cell's mean strain energy equally
between its ends for display. High energy alone does not determine the
best transfer. `mass_change_kg` is $a_j\Delta s_j$ and `redistributed_kg`
sums the positive transfers once.

### Volume-centered enhanced strain

For `enhanced_strain="centered"`, let $r_q=(\xi_q,\eta_q,\zeta_q)^T$ be
the fixed parent coordinates of Gauss point $q$. Their mean changes when
the thickness changes because the volume weights change. With
$V=\sum_q w_q$ and $\dot w_q=w_q t_q$, the required terms are

$$
\bar r=\frac{1}{V}\sum_q w_q r_q,\qquad
\dot{\bar r}=\frac{1}{V}\sum_q w_q t_q (r_q-\bar r).
$$

Use the following gradients in the same element work derivative.

$$
H_q=\operatorname{diag}(r_q-\bar r)J_0^{-1},\qquad
\dot H_q=-\operatorname{diag}(\dot{\bar r})J_0^{-1}-H_q A_0 .
$$

Centering gives $\sum_q w_q H_q=0$ without a determinant ratio.
The equilibrium argument for omitting $\dot\alpha$ still applies.

To repeat the small dry example above, set
`case = WingCase(**params, enhanced_strain="centered")`. The default
step reduces mean compliance from 5.8572 to 5.2271 mJ (10.76%) at
2.32419 g. A deliberately large proposal with `move=1.5`, `lower=0.08`,
`upper=3.5` and `max_jump=None` raises it to 18.027 mJ. The line search
rejects that proposal and accepts the half step at 4.2992 mJ. These are
fixed-load comparisons on a coarse mesh.

Run `python -m pytest -q tests/test_centered_shape.py` to check the
condensed stiffness derivative against complex-step differentiation of
an independently assembled 33-degree-of-freedom warped brick. The
relative Frobenius error is below $10^{-12}$ for both ends. A second
check solves a tapered, four-material wing with three tip loads and
the frozen nodal forces from 100 Pa in a sealed chamber. At a central
perturbation of 0.0005 per station the gradient differs from fresh
solutions by $4.2\times10^{-7}$ in relative Euclidean norm.

## Project, then reassemble

1. Centre the benefits over movable stations using weights $a_j$, set
   fixed entries to zero, and scale the largest absolute entry to the
   smaller of `move` and `upper - lower`. This gives a target $v$.
2. Project $v$ in the squared norm $\sum_j a_j(d_j-v_j)^2$ subject to
   $a^Td=0$, fixed entries, bounds, move limits and adjacent jumps for
   $s+d$. Dykstra's iteration projects cyclically onto the mass plane,
   the box, then even and odd edge constraints. Each pair redistributes
   excess in inverse proportion to its two weights unless one end is
   fixed. Failure to reach the numerical tolerance raises an error.
   Feasibility of $d=0$ and the projection inequality give $g^T d\le 0$.
3. For trial factors $\lambda=1,1/2,\ldots,2^{-12}$ rebuild the mesh
   and stiffness and solve the same samples again. Require dry mass to
   agree within $10^{-12}$ relative and the actual drop in $C$ to reach
   $\max(10^{-10}C,-10^{-4}\lambda g^T d)$. `trials` includes rejected
   factors and `line_search_factor` gives the accepted one.
   `relative_improvement` is a fraction. `predicted_change_J` is the
   signed first-order change for the accepted movement.

An accepted proposal has status `improved`. `stationary` includes a flat
objective, no available exchange and a negligible predicted decrease.
`line_search_exhausted` means no tested factor gave a sufficient drop.
Both stops preserve the starting shape. None proves a global optimum.

Run `python -m pytest -q tests/test_shape_design.py` for independent
reassemblies on a four-material wing with a hollow region and nonzero
incidence. For central perturbations of 0.0005 per station, the relative
Euclidean differences between analytic and re-solved compliance gradients
were $3.1\times10^{-7}$ (conventional) and $6.9\times10^{-7}$ (enhanced).
The tests also check the mass formula on a separate taper, constrained
transfers, a 64-station ramp with a known solution, and a deliberately
oversized proposal whose full step worsens compliance and whose half
step improves it.
