# Finite rotations under static loads

Terra's `Finite` solver computes equilibrium on the deformed structure using virtual work in the reference geometry. It uses a St Venant–Kirchhoff elastic law, eight-node hexahedra, eight integration points per cell and a consistent Newton tangent. The [steady flag](flag.md) uses this model for each structural update. The [transient finite-strain solver](finite-dynamics.md) uses the same internal virtual work with inertia and damping. The design objective and the default vibration model use [linear elasticity](solid.md).

## Run the bending example

```sh
terra run cases/bending.json --out runs/bending
terra view runs/bending --out runs/bending.html
```

The [case](../cases/bending.json) applies a 1 N downward resultant to a 0.30 m cantilever over five increments. Setting `formulation` to `stvk` also works with the [ordinary solid NPZ format](cases.md). Forces, pressures and shear tractions are converted to nodal forces on the original configuration and held fixed in global directions during each solve. For pressure following a moving boundary, a separate outer iteration must recompute the loads.

On the supplied 100 × 2 × 4 mesh the largest nodal displacement was 78.86 mm. The upward support reaction was 1 N. The residual norm over all free components was $2.89\times10^{-10}$ N. The stored energy was 0.03749 J. Half the final force–displacement product was 0.03888 J. The two quantities differ because the loading path is nonlinear.

## Solve and check an exact extension

For uniaxial traction with free sides, let $s$ be the longitudinal stretch. The Green strain along the bar is $e=(s^2-1)/2$ and the transverse Green strains are $-\nu e$. The required nominal traction on the undeformed end is $s E_Y e$, where $E_Y$ is Young's modulus. The symmetry planes through the origin restrain their normal components.

```python
import numpy as np
from terra.finite import Finite
from terra.materials import Material
from terra.mesh import block
from terra.solid import Solid

mesh = block((0.5, 0.07, 0.11), (4, 2, 2))
material = Material.isotropic(E=1.4e6, nu=0.4, density=1000.0)
solid = Solid(mesh.points, mesh.cells, material, mesh.points == 0.0, enhanced=False)
model = Finite(solid)
s = 1.21
e = (s * s - 1.0) / 2.0
force = mesh.surface("x+").pressure(-s * material.E * e)
u = model.static(force, steps=4)
internal, K = model.tangent(u)
state = model.gauss(u)
print("Free residual, N", np.linalg.norm((internal - force)[~solid.fixed]))
print("Minimum sampled volume ratio", np.linalg.det(state.F).min())
print("Stored energy, J", model.energy(u))
lat = np.sqrt(1 - 2 * material.nu * e)
np.testing.assert_allclose(u, mesh.points * [s - 1, lat - 1, lat - 1], atol=1e-10)
```

`model.static(force, initial=None, steps=1, rtol=1e-9, atol=1e-11, max_iter=35)` returns an array of displacements in metres. A supplied initial displacement must respect the supports. Intermediate loads interpolate from the internal forces at that displacement to the requested endpoint load. This lets the solver continue from a prior equilibrium. Newton updates are checked on each increment. The accepted residual satisfies

$$
\lVert f_{\mathrm{ext}}-f_{\mathrm{int}}\rVert_2
\leq \mathrm{atol}+\mathrm{rtol}\,\lVert f_{\mathrm{ext}}\rVert_2
$$

on free components. The solver halves a trial step until the residual norm decreases sufficiently or a descent direction reduces the total potential sufficiently. It rejects invalid deformed cells using the same [Jacobian positivity bound](solid.md) as the reference mesh. Failure to converge raises an exception. A smaller load increment can help a difficult solve. Convergence alone cannot establish stability.

## Internal virtual work and tangent

Let $X$ be a material point, $x=X+u$ its current location, $F=I+\nabla_X u$ the deformation gradient and $J=\det F$. The Green–Lagrange strain $E$, second Piola–Kirchhoff stress $S$, first Piola stress $P$ and Cauchy stress $\sigma$ are

$$
E=\tfrac12(F^TF-I),\qquad S=\mathsf{D}:E,\qquad P=FS,
\qquad \sigma=J^{-1}FSF^T .
$$

For an isotropic material this gives $S=\lambda\operatorname{tr}(E)I+2\mu E$. The benchmark uses the law in [Turek and Hron, equations 5–8](https://riemann.mathematik.uni-dortmund.de/papers/TurekHron2006.pdf#page=3). Terra also accepts cell-specific material tensors and reference material directions. The original stiffness multiplier of each cell is retained. The interpolation is always compatible, even for a `Solid` constructed with `enhanced=True`. Compare the zero-displacement tangent with `Solid.K` using `enhanced=False`.

Write $G_a=\nabla_X N_a$ for the reference gradient of shape function $N_a$. A virtual displacement $v$ gives $\delta E=\operatorname{sym}(F^T\nabla_Xv)$. Equating internal and external virtual work gives the nodal forces. Differentiating with respect to the nodal translations gives both parts of the tangent.

$$
f_a=\int_{V_0}P G_a\,dV_0,\qquad
K_{ab}=\int_{V_0}\left[B_a^T D B_b+(G_a^T S G_b)I_3\right]dV_0 .
$$

Here $B_a$ maps the translation at node $a$ to the engineering components of $\delta E$. The first term is the material contribution and the second is the geometric contribution. See [Bathe's total Lagrangian formulation](https://ocw.mit.edu/courses/res-2-002-finite-element-procedures-for-solids-and-structures-spring-2010/resources/lecture-4-1/).

`model.tangent(u)` returns the full internal force array and the CSR matrix in node-major order. Use `model.internal(u)` to skip the matrix. These methods leave constraints to the caller. For a linear constraint map $u=Tq$, project the residual with $T^T$ and the tangent with $T^T K T$. For ordinary supports, `internal - force` on restrained components gives the reactions. Compute moments about the **current** positions.

`model.gauss(u)` returns full 3 × 3 tensors `F`, `E` and `S` at the eight integration points and reference weights in m³. Its `first_piola` and `cauchy` properties give stresses in Pa. The `energy` property integrates $E:S/2$ over each reference cell. The CLI stores current-volume mean Cauchy stress, reference-volume mean Green strain with engineering shear, and the second Piola stress. The reported von Mises stress uses the Cauchy tensor.

## Dry Turek–Hron beam checks

```sh
python -m pytest tests/test_finite.py
python -m terra.finite_csm
```

[CSM1 and CSM2, Tables 9–10](https://riemann.mathematik.uni-dortmund.de/papers/TurekHron2006.pdf) are structural benchmarks with gravity only. The [study](../terra/finite_csm.py) compares the two displacement components at the middle of the free end, initially $(0.6,0.2)$ m. The reference values are published numerical solutions. These checks exercise the structural model separately from flow coupling.

The beam follows the radius 0.05 m cylinder at the clamp. Root nodes lie on the circle and the faces between them approximate its arc. The in-plane axes here are the paper's $x,y$. The [FSI1 case](flag.md) uses $x,z$ for the corresponding plane. A single layer of unit depth has its out-of-plane displacement fixed throughout. Symmetric loads and supports give the same in-plane motion on both depth faces. The solver checks that agreement to $10^{-10}$ m. Gravity of 2 m/s² acts downwards through the consistent mass matrix. Both materials have density 1,000 kg/m³ and Poisson ratio 0.4. Their Young moduli are 1.4 MPa and 5.6 MPa respectively.

| Mesh | CSM1 horizontal, mm | CSM1 vertical, mm | CSM2 horizontal, mm | CSM2 vertical, mm |
| --- | ---: | ---: | ---: | ---: |
| 35 × 2 | −4.424624 | −51.97083 | −0.283953 | −13.20811 |
| 70 × 4 | −6.269055 | −61.76042 | −0.406809 | −15.80469 |
| 140 × 8 | −6.932876 | −64.92330 | −0.451686 | −16.65536 |
| 280 × 16 | −7.120357 | −65.79140 | −0.464422 | −16.88984 |
| Published reference | −7.187 | −66.10 | −0.4690 | −16.97 |
| Fine-grid magnitude below reference | 0.927% | 0.467% | 0.976% | 0.472% |
| Last change in magnitude | +2.70% | +1.34% | +2.82% | +1.41% |

Each refinement starts from the preceding solution interpolated in logical coordinates. The fine-grid displacement still changes appreciably. The two coarse meshes illustrate how a fully integrated trilinear brick can overpredict bending stiffness. Refine the thickness as well as the length before interpreting tip motion.

The distributed gravity load totals about 14 N. Its vector norm decreases as more nodes share the load. On the finest mesh the default relative stopping test required $1.56\times10^{-10}$ N and the residual stalled near $3.4\times10^{-10}$ N. The reported study uses the same absolute threshold of $10^{-9}$ N on every mesh. The two final residuals were $2.87\times10^{-10}$ and $2.90\times10^{-10}$ N. Minimum sampled $J$ values were 0.9854 and 0.9964.

## Scope

The [tests](../tests/test_finite.py) also check a rigid rotation, a warped affine patch, force and energy derivatives, a plane-strain projection and a local fold between quadrature points. The static model supports finite rotations. Large compressive strains can produce unphysical softening in this material law. The solver has no contact, plastic flow, damage or load-path continuation through limit points. Use independent material data and a mesh study for the intended loading.
