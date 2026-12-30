# Transient finite-strain elasticity

`FiniteNewmark` combines the [St Venant–Kirchhoff virtual work](finite.md) with consistent inertia, optional Rayleigh damping and an implicit endpoint solve. It accepts nodal forces from an independent load history or from the [same-step fluid coupling](coupling.md). Every trial starts from the same accepted displacement, velocity and acceleration.

## Run a trial

```python
import numpy as np
from terra.finite_dynamics import FiniteNewmark
from terra.materials import Material
from terra.mesh import block
from terra.solid import Solid

mesh = block((0.30, 0.04, 0.02), (12, 1, 2))
mat = Material.isotropic(E=1.4e6, nu=0.35, density=1000.0)
solid = Solid(mesh.points, mesh.cells, mat, mesh.nodes("x-"), enhanced=False)
dyn = FiniteNewmark(solid, dt=0.001, modes=4, enrich=1)
before = dyn.initial()
load = np.zeros_like(mesh.points)
tip = mesh.nodes("x+")
load[tip, 2] = -0.16 / len(tip)
candidate = dyn.trial(before, load)
revised = dyn.trial(before, 0.9 * load)
print("Tip motion, m", revised.u[tip].mean(axis=0))
print("Kinetic and stored energy, J", dyn.energy(revised))
print(dyn.work(before, revised, np.zeros_like(load), 0.9 * load))
```

The two candidates represent the same endpoint. To advance independently, keep the chosen candidate as the next initial state. For fluid coupling pass `dyn` and `before` into `Coupled` along with the fluid regions. The structural solve takes the sum of the current fluid and external forces. It leaves the original state untouched if a force changes or a step fails.

- Omit `modes` and `enrich` for the full set of free translations. A positive mode count selects low dry modes of the compatible tangent. A supplied `(frequencies_Hz, shapes)` pair must satisfy that same eigenproblem. Use `Solid(..., enhanced=False)` when extracting the pair yourself. `FiniteNewmark` always uses compatible interpolation.
- `enrich=k` adds independent static corrections for all pairs of the first $k$ dry modes. Inspect `dyn.basis` and `dyn.frequencies` for the resulting shapes and Ritz frequencies. When reduced, `initial(force, u, v)` projects prescribed motion by mass and forces by virtual work. It solves for the initial acceleration. Each returned state contains full nodal arrays.
- `dyn.coordinates(u)` and `dyn.expand(q)` convert between full displacements and solver coordinates. `dyn.elastic(q)` returns energy, internal force and the consistent tangent in those coordinates. Use `dyn.finite.gauss(state.u)` to recover Green strain and Cauchy stress on the full mesh. For equivalent cell fields use `terra.statics.finite_fields` on that quadrature state.
- In a [clamped wing](wing.md) case select `"mechanics": "finite"`. Its JSON `modes: 0` selects the full model. Set `enrich` only with a positive mode count. Check the time step against excited frequencies, especially when adding higher-frequency directions.

## Equilibrium at the new endpoint

In the selected space write $q$ for displacement, $v$ for velocity, $a$ for acceleration and $g(q)$ for internal force. The damping matrix uses the fixed reference stiffness $K_0$, so $C=\alpha M+\beta K_0$. Its coefficients are in s⁻¹ and s. Both default to zero. A constant reference damping matrix is a modeling choice. Check its influence on large rotations and decay rates.

With $h=\Delta t/2$, the [average-acceleration Newmark method](https://doi.org/10.1061/JMCEA3.0000098) gives

$$
v_*=v_n+h a_n,\qquad q_*=q_n+h(v_n+v_*),
\qquad v_{n+1}=v_*+h a,\qquad q_{n+1}=q_*+h^2a .
$$

For a prescribed total endpoint force $f$, Newton solves

$$
r(a)=f-Cv_*-(M+h C)a-g(q_*+h^2a)=0,
\qquad [M+h C+h^2K_t(q_*+h^2a)]\,\Delta a=r(a).
$$

The tangent includes material and geometric terms. Backtracking checks deformed cell validity and residual or effective potential decrease. The accepted residual norm must be at most `atol` plus `rtol` times the larger norm of $f-Cv_*$ and $(M+h C)a$. Defaults are `atol=1e-11`, `rtol=1e-10` and `max_iter=20`. The absolute tolerance refers to N in full coordinates and generalized force in a mass-normalized basis. Both the structural residual and the separate fluid coupling residuals must converge.

## Reducing the structural cost

For $u=\Phi q$, the engineering Green strain is quadratic in $q$. Stack all $q_i$ and all distinct products $q_iq_j$ with $i\le j$ in $z$. At each integration point a fixed matrix $B$ maps $z$ to strain. The code integrates a single matrix

$$
A=\int_{V_0} B^T D B\,dV_0,\qquad
U(q)=\tfrac12 z^TAz,\qquad g(q)=Z^TAz,\qquad Z=\partial z/\partial q .
$$

The tangent is $Z^TAZ+\sum_j(Az)_j\,\nabla^2z_j$. This gives the exact projected cubic force and its derivative, to roundoff, for the chosen span. The physical motion can still be inaccurate if important directions are absent. Above 32 directions the code evaluates the full quadrature and projects it to avoid quartic storage growth. The underlying polynomial reduction is described by [Barbič and James](https://graphics.cs.cmu.edu/projects/stvk/index.html).

In bending, a few transverse modes may omit the axial motion accompanying rotation. The resulting artificial membrane tension can make a thin structure appear much too stiff. For each selected mode pair, Terra extracts the quadratic force coefficient $b_{ij}$ from the first Piola stress and solves $K_0 d_{ij}=-b_{ij}$ on the free components. Independent corrections join the vibration basis after mass orthogonalization. Their amplitudes are dynamic unknowns. The resulting span stays linear in its generalized coordinates. See [Rutzmoser et al.](https://doi.org/10.1016/j.compstruc.2017.06.003) for static derivatives in nonlinear reduction.

For geometry checks, each element's gradient of a mode shape is a rational function of the parent coordinates. Its denominator is the reference Jacobian determinant. Each numerator is a determinant with one coordinate replaced by that shape component. All are triquadratics. Positive denominator coefficients in the [Bernstein representation](solid.md) give a convex bound on each symmetric shape gradient. If the sum of the coefficient bounds weighted by $|q_i|$ is below 0.9, then $v^T(I+t\nabla u)v>0$ for every nonzero $v$ and $0\le t\le1$. This certifies positive volume ratio throughout every cell. Other cases use the full deformed-mesh check. Neither test detects contact between separate cells.

## Work and energy

Let $\Delta u$ denote the step displacement and overbars denote endpoint averages. `dyn.work` takes **both** endpoint loads, including all fluid reactions, and returns joules. The kinetic and stored energy changes are $\Delta T$ and $\Delta U$.

| Returned quantity | Definition |
| --- | --- |
| `applied_J` | $\Delta u^T\bar f$ |
| `damping_J` | $\Delta u^T C\bar v$ |
| `equilibrium_defect_J` | $\Delta T+\Delta u^T(C\bar v+\bar g-\bar f)$ |
| `quadrature_defect_J` | $\Delta U-\Delta u^T\bar g$ |
| `energy_defect_J` | Sum of the two defects |

Endpoint equilibrium makes the first defect small. The trapezoidal work of a cubic restoring force can still differ from the energy change. The [tests](../tests/test_finite_dynamics.py) check this difference against exact integration along a straight displacement segment using Simpson's rule. Average acceleration has no general guarantee of exact nonlinear energy conservation. Reduce the step and compare the work error with the damping or growth being measured.

## Reproduce the dry comparisons

```sh
python -m pytest tests/test_finite_dynamics.py
python -m terra.finite_transient
python -m terra.finite_transient --csm3 > finite-transient.json
```

The [study](../terra/finite_transient.py) separates time integration, reduction and comparison with a published structural benchmark. No fluid dynamics or flutter threshold enters these checks.

### Exact nonlinear release

One unit cube has only its four end translations in $x$ free. Symmetry gives a single stretch $s$. With zero Poisson ratio, $E_Y=250$ Pa and $\rho=1$ kg/m³, the consistent generalized mass is $1/3$ kg. The semidiscrete equation is $\ddot s+375s(s^2-1)=0$. Release the cube from rest at $s=A=1.25$.

The exact solution is $s=A\,\mathrm{dn}(\omega t\mid m)$ where $\omega=A\sqrt{375/2}$ and $m=2-2/A^2$. It follows by substitution into [NIST DLMF equation 22.13.15](https://dlmf.nist.gov/22.13.E15). The [real period](https://dlmf.nist.gov/22.4#T1) is $2K(m)/\omega=0.246074752$ s using the [SciPy parameter convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ellipj.html). The exact solution refers to the single-brick discretization.

| Steps per period | Peak stretch error | Peak velocity error, m/s | Peak relative energy error |
| ---: | ---: | ---: | ---: |
| 24 | 0.010617 | 0.47216 | 0.014609 |
| 48 | 0.002689 | 0.11983 | 0.003685 |
| 96 | 0.000673 | 0.03007 | 0.000923 |
| 192 | 0.000168 | 0.00752 | 0.000231 |

Halving the step reduced all three errors by approximately four. A one-mode solve at 96 steps reproduced the full solution's error measures within $10^{-11}$.

### Axial motion in bending

The cantilever above receives a downward tip resultant of $0.16\sin^2(\pi t/T)$ N over one first-mode period $T=0.56084$ s, sampled in 80 steps. All models use the same 24 cells. The relative trace error is the Euclidean norm of the vertical motion difference divided by the norm of the full solution trace.

| Dry modes | Enrichment input | Coordinates | Most negative tip x, mm | Most negative tip z, mm | Vertical trace error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0 | 216 | −2.609 | −36.340 | Reference |
| 1 | 0 | 1 | 0.000 | −11.258 | 80.36% |
| 1 | 1 | 2 | −2.530 | −36.005 | 1.81% |
| 4 | 0 | 4 | 0.000 | −11.328 | 82.07% |
| 4 | 1 | 5 | −2.513 | −35.824 | 1.62% |

In this example adding several dry modes missed the axial shortening. One static correction recovered most of it. The comparison isolates basis error on this mesh. Full integration of compatible bricks can also overpredict bending stiffness, so check mesh refinement independently.

### CSM3 gravity release

The optional comparison follows [Turek and Hron, section 4.2 and Table 11](https://riemann.mathematik.uni-dortmund.de/papers/TurekHron2006.pdf). The [CSM1 beam](finite.md) starts undeformed at rest with gravity active from the first station. The undamped calculation covers ten seconds. The last complete period lies between successive downward crossings of the vertical midrange estimated over the second half of the record. Crossing times use linear interpolation. Amplitudes are half the observed ranges over that cycle.

| Mesh | Step, ms | Dry modes | Added directions | Horizontal amplitude, mm | Vertical amplitude, mm | Frequency, Hz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 35 × 2 | 5 | 4 | 3 | 9.003 | 51.839 | 1.23182 |
| 70 × 4 | 5 | 4 | 3 | 12.743 | 60.979 | 1.13176 |
| 140 × 8 | 5 | 4 | 1 | 13.790 | 62.917 | 1.09942 |
| 140 × 8 | 5 | 4 | 3 | 13.951 | 64.041 | 1.10477 |
| 140 × 8 | 5 | 8 | 3 | 13.983 | 64.065 | 1.10452 |
| 140 × 8 | 2.5 | 4 | 3 | 14.098 | 63.803 | 1.10449 |
| Published reference | | | | 14.305 | 65.160 | 1.09950 |

At 2.5 ms the horizontal and vertical amplitudes were 1.45% and 2.08% low and the frequency was 0.45% high. The midranges were −14.098 and −63.600 mm. The maximum absolute difference between mechanical energy and gravity work was $2.04\times10^{-6}$ of peak absolute gravity work. The 5 ms model with only one added direction had closer frequency agreement but an energy defect of $6.66\times10^{-3}$ by the same measure. These sensitivities matter when interpreting small damping rates. The final run includes `samples` with time in seconds and both tip components in metres over its last complete period.
