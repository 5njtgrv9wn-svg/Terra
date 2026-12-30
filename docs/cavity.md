# Three-dimensional acoustic cavities

[Cavity](../terra/cavity.py) resolves pressure waves and liquid inertia in a volume of eight-node hexahedra. The solid can enclose several liquid pockets, each with its own pressure response. A pressure pulse can enter through a port. The [crossflow example](../cases/crossflow-3d.json) couples the bore to a deforming pipe with a separate ASTRA gas domain outside. Both fluids exchange forces and motion with the same solid at each [coupling iteration](coupling.md).

Use this model for **small disturbances about rest**. It assumes constant reference density and sound speed, a fully filled volume and irrotational, inviscid motion. Tangential slip is allowed. The equations omit mean-flow convection, turbulence, wall friction, cavitation, free surfaces and finite changes of geometry. A pressure port reflects waves. Zero prescribed gauge pressure gives a pressure-release end. A sealed end enforces zero normal velocity.

See the [sealed wing](pockets.md) for a complete model with two independent interior meshes and an exterior ASTRA flow.

## Run a pressure pulse

The following example uses the structural and acoustic solvers alone. A 10 kPa pulse starts at one end of a clamped aluminum pipe. The other end is sealed. All values are in SI.

```python
import numpy as np
from terra.bore import fill_bore
from terra.cavity import Cavity, wet_surface
from terra.coupling import Coupled, Region
from terra.materials import get_material
from terra.mesh import tube
from terra.solid import Newmark, Solid

mesh = tube(0.020, 0.024, 0.040, (2, 16, 4))
solid = Solid(mesh.points, mesh.cells, get_material("al-6061-t6"), mesh.nodes("inlet", "outlet"))
wall = wet_surface(mesh.points, mesh.patches["bore"])
grid = fill_bore(mesh)


def drive(t):
    return 10000.0 * np.sin(np.pi * t / 4e-5) ** 2 if 0 < t < 4e-5 else 0.0


fluid = Cavity(
    grid.points,
    grid.cells,
    wall,
    rho=1000.0,
    speed=1480.0,
    dt=2e-7,
    pressure_bc=[(grid.stations[0], drive)],
)
dyn = Newmark(solid, fluid.dt)
state = dyn.initial(force=wall.distribute(fluid.forces()))
system = Coupled(dyn, state, [Region("inside", fluid, wall)])
for _ in range(50):
    result = system.advance()
print(result.time, fluid.pressure.max(), fluid.volume_change, fluid.energy())
```

At 10 µs this gives 5,000 Pa peak nodal pressure, $3.54\times10^{-13}$ m³ expansion and $4.80\times10^{-8}$ J acoustic energy. This short run checks the interface. Refine the mesh and time step before interpreting a pulse.

To add an exterior fluid, include another `Region` on the same solid at the same step and `dt`. Sum the initial nodal forces of both regions when initializing the dynamics. The [pipe implementation](../terra/crossflow.py) uses `bore.model = "acoustic-3d"` and the [bore mesh helper](../terra/bore.py). Pressure already supplies transverse liquid inertia. Adding the liquid line mass used with the axial duct would double count it. The correction for numerical gas carried inside an immersed wall is separate.

## Other shapes and initial states

* Supply fluid coordinates `points` in metres and conforming `cells` in VTK Hex8 order. Use one `wet_surface(solid_points, solid_faces)` for all moving walls of each fluid. Face corners run counterclockwise viewed from outside the **solid**, so the solid normal points into the liquid. The fluid and structural node numbers can differ.
* Every wet quad must coincide with a single fluid boundary quad. The code matches by vertex coordinates. For coincident but distinct nodes, provide `wet_faces` as fluid IDs in the same row and corner order as `solid_faces`. The code checks face incidence, winding and positive cell Jacobians. The mesh generator must exclude hanging nodes, cracks and overlapping cells.
* Connect adjacent liquid cells across full faces. A shared pressure node at an edge or corner contact can leak pressure through zero area. Terra rejects these pinched boundaries. Give sealed compartments distinct fluid node IDs wherever they touch, including across a coincident partition.
* Remaining faces are stationary rigid walls unless their nodes have pressure data. Pass `pressure_bc=[(node_ids, value), ...]`. Each value is a scalar, an array in node order, a deterministic function of time returning either, or `None` for a sealed end. Supply all nodes on each pressure patch exactly once. A rim can belong to both a pressure patch and a moving wall. Data at $t=0$ override `p0` there.
* `p0` in Pa and `phi0` in m²/s can be scalar or nodal. For an initial solid displacement `u0` use `d0=wall.H @ u0` (metres). The given pressure already accounts for that initial volume. [Coupled startup](coupling.md#connect-a-solver) checks the swept volume at every pressure node against the solid at step zero. A later restart uses the saved fluid sweep. Each disconnected fluid component retains its own mean pressure. For different fluid properties create separate instances.
* For a standalone rigid cavity omit the surface and call `fluid.trial()` followed by `fluid.commit()`. Every trial starts from the last accepted state and replaces the pending candidate. `rollback()` discards it. Public fields and balances always refer to accepted steps.

| Quantity | Interpretation |
| --- | --- |
| `pressure`, `potential` | Nodal gauge pressure in Pa and centered velocity potential in m²/s |
| `velocity` | Volume mean of the particle velocity in each cell, m/s |
| `volume`, `volumes` | Reference total and per-cell volumes in m³ |
| `volume_change` | Linearized swept volume since the reference configuration, m³, positive for expansion |
| `forces()` | Integrated forces on the solid in N per marker. `wall.distribute` maps them to solid nodes |
| `energy()` | Total acoustic energy in J from consistent volume integrals |
| `balance` | Last step's pressure work, changes and conservation defects, empty initially |

## Pressure work and discretization

Let $\phi$ denote velocity potential, $\mathbf v=\nabla\phi$ the fluid particle velocity, $p=-\rho\dot\phi$ gauge pressure, and $\kappa=\rho c^2$ the bulk modulus. The reference wall satisfies $\partial_n\phi=\mathbf n_f\cdot\dot{\mathbf d}$ with $\mathbf n_f$ outward from the fluid and $\mathbf d$ the wall displacement. For background see [Olson and Bathe, equations 2–4, finite fluid region](https://web.mit.edu/kjb/www/Publications_Prior_to_1998/An_Infinite_Element_for_Analysis_of_Transient_Fluid-Structure_Interactions.pdf#page=2). Terra keeps the mean pressure in the nodal pressure field. Only the gradient of $\phi$ enters the dynamics, so the stored `potential` has its volume mean removed separately on each connected component. Differencing that centered field alone would lose the mean pressure.

For trilinear shape functions $N_i$, define $M_{ij}=\int N_iN_j\,dV$ and $K_{ij}=\int\nabla N_i\cdot\nabla N_j\,dV$. The solver uses $3^3$ Gauss points per cell. This integrates the consistent mass exactly on warped trilinear cells. The gradient integral on those cells generally needs numerical quadrature. Cell-mean velocities omit within-cell variation, so kinetic energy uses $K$ directly.

At marker $j$, $B_{i,j\alpha}=N_i(X_j)n_{f,j\alpha}A_j$. The area includes the Gauss weight. Two points per face direction integrate the product of both bilinear traces and the oriented area vector, even on a warped bilinear face. With flattened marker displacements and no pressure ports,

$$
\frac{M}{c^2}\ddot\phi+K\phi=B\dot d,\qquad
F=B^T p,\qquad f_s=H^T F .
$$

Positive pressure pushes the inner pipe wall radially outwards. `B` uses the reference normals and areas throughout. The marker increment $\Delta d$ gives the time integral of wall velocity. `trial_displacement` takes endpoint displacement relative to the reference. This avoids losing small displacements when the absolute coordinates are large.

With step $h$, the midpoint update solves

$$
A\Delta p=b,\quad A=M+(hc/2)^2K,\quad
b=\kappa\left[hK\left(\phi_n-\frac{h}{2\rho}p_n\right)-B\Delta d\right],
\qquad \phi_{n+1}=\phi_n-\frac h\rho\bar p ,
$$

where $\bar p=(p_n+p_{n+1})/2$ and the potential update is understood up to its constant. A sparse factorization of the free block is reused. For prescribed pressure DOFs, impose their endpoint increments and recover the outward port volumes $q=(b-A\Delta p)/\kappa$ on the constrained rows, zero elsewhere. Including the wall term at shared rim nodes preserves both balances,

$$
E=\frac{p^TMp}{2\kappa}+\frac{\rho}{2}\phi^TK\phi,\qquad
\Delta E=-\bar p^TB\Delta d-\bar p^T q,\qquad
\mathbf 1^T\left(M\Delta p/\kappa+B\Delta d+q\right)=0.
$$

`wall_J` and `ends_J` are work **into the fluid**. `defect_J` is `change_J` minus both contributions. `drag_J` is zero. `kinetic_J` and `compression_J` are endpoint energies. `wall_volume_m3` and `end_outflow_m3` are signed increments. `mass_defect_m3` is the mass balance divided by reference density. For a sealed cavity the mean pressure change is $-\kappa\Delta V/V$. Structural midpoint work cancels wall work up to the finite coupling tolerance.

Stability of the implicit fluid update does not ensure accurate wave timing or convergence of the coupled iteration. Check the shortest important wavelength, the time step relative to its period and the interface residuals. Keep displacements small compared with local geometry and $|p|/\kappa\ll1$. The absolute volume check only catches gross failures. Sparse direct factorization can dominate memory for large 3-D meshes.

## Reproduce the checks

Run the [tests](../tests/test_cavity.py) and the [comparison script](../tools/cavity.py) from the checkout. Both work without ASTRA. The script prints JSON with the same quantities as the [archived results](studies/cavity.json).

```sh
python -m pytest -q tests/test_cavity.py
python -m tools.cavity
```

The comparisons below verify implementation against analytical solutions and independent discrete equations. They use prescribed coefficients and idealized boundary conditions. They do not establish the accuracy of a turbulent crossflow prediction.

### Closed box and traveling pulse

The box is $0.7\times0.9\times1.3$ m with $\rho=1000$ kg/m³ and $c=1500$ m/s. Its initial pressure is $250+100\prod_i\cos(\pi x_i/L_i)$ Pa, with zero initial velocity. The angular frequency is $c\pi\sqrt{\sum_i L_i^{-2}}$. On a rectangular grid of spacings $h_i$, the consistent trilinear eigenvalue is $\omega_h^2=c^2\sum_i 6(1-\cos\theta_i)/(h_i^2(2+\cos\theta_i))$ with $\theta_i=\pi h_i/L_i$. Midpoint time integration gives $\omega_d=2\arctan(\omega_h\Delta t/2)/\Delta t$.

| Cells | Steps per quarter period | Discrete frequency, Hz | Maximum pressure error at the continuum quarter period, Pa |
| --- | ---: | ---: | ---: |
| 3 × 4 × 5 | 8 | 1521.514 | 4.96565 |
| 6 × 8 × 10 | 16 | 1486.542 | 1.24302 |
| 12 × 16 × 20 | 32 | 1477.787 | 0.31055 |

The continuum frequency is 1474.871 Hz. The largest difference from the **discrete** pressure solution over the three histories was $1.4\times10^{-12}$ Pa.

The traveling pulse uses a 1.2 m column of area 0.06 m², test values $\rho=2.1$ kg/m³ and $c=10$ m/s, and $v(t)=0.01\sin^4(\pi t/0.06)$ m/s over 0.06 s, zero elsewhere. Either a moving piston or prescribed pressure $\rho c v(t)$ drives the left end. Before reflection the solution is $u(x,t)=v(t-x/c)$ and $p=\rho c u$. Compare nodal pressure and exact cell-average speed at 0.09 s with $c\Delta t/\Delta x=0.25$. The table reports relative Euclidean errors.

| Axial cells | Piston pressure | Piston velocity | Port pressure | Port velocity |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 5.477% | 5.257% | 5.332% | 5.192% |
| 64 | 1.380% | 1.352% | 1.357% | 1.348% |
| 128 | 0.3455% | 0.3403% | 0.3404% | 0.3400% |

The absolute mismatch of energy and accumulated work divided by analytical pulse energy stayed below $2\times10^{-14}$. For the piston the work comes directly from the returned marker force and displacement increments. A separate clamped elastic slab check compares 40 coupled steps to a single independently assembled system with one piston coordinate, nodal pressures and cell velocities. The largest displacement difference was $2.93\times10^{-18}$ m and the pressure difference was $1.01\times10^{-14}$ Pa.

### Radial and circumferential waves

A rigid sealed cylinder of radius $a=20$ mm and length 10 mm uses $\rho=1000$ kg/m³ and $c=1480$ m/s. With no axial variation the pressure mode is $J_m(xr/a)\cos(m\theta)$ or its sine partner, with $J_m'(x)=0$ and frequency $cx/(2\pi a)$. See the [Bessel equation](https://dlmf.nist.gov/10.2#E1) and [derivative zeros](https://dlmf.nist.gov/10.21#i). The first positive radial and circumferential frequencies are 45,127.786 Hz and 21,684.479 Hz. The script solves the full three-dimensional eigenproblem and compares the whole degenerate $m=1$ subspace to both angular functions in the mass norm.

| Sectors | Fluid cells | Radial error, $m=0$ | Circumferential error, $m=1$ |
| ---: | ---: | ---: | ---: |
| 8 | 24 | 18.181% | 7.302% |
| 16 | 96 | 4.504% | 1.808% |
| 32 | 384 | 1.115% | 0.451% |
| 64 | 1,536 | 0.278% | 0.113% |

### Liquid inside an elastic annulus

Keep the same liquid and replace the cylindrical wall by a plane-strain [6061-T6](materials.md) annulus of outer radius $b=24$ mm with a free outer surface. Use $E=69$ GPa, $\nu=0.33$, $\rho_s=2700$ kg/m³. Axial motion is restrained everywhere and tangential motion at four meridians. The inner wall moves radially. The liquid retains its full radial inertia.

For a breathing mode at angular frequency $\omega$, write $p=PJ_0(\omega r/c)$ and $u=CJ_1(kr)+DY_1(kr)$ with $k=\omega\sqrt{\rho_s/(\lambda+2\mu)}$. The solid uses Lamé constants $\lambda,\mu$ and $\sigma_{rr}=(\lambda+2\mu)u'+\lambda u/r$. Applying [Bessel derivatives](https://dlmf.nist.gov/10.6#E2) gives a three-by-three homogeneous system for $C,D,P$ from

$$
\sigma_{rr}(a)+p(a)=0,\qquad \sigma_{rr}(b)=0,\qquad p'(a)=\rho\omega^2u(a).
$$

The first positive axisymmetric root is $\omega a/c=2.8522041044$, or **33,591.736 Hz**. For a separate discrete comparison let $C_w$ map nodal pressure to nodal solid force. Integrate it independently on the polygon's rectangular facets using the exact bilinear face mass matrix. The monolithic comparison uses the same volume matrices as the two solvers,

$$
\begin{bmatrix}K_s&-C_w\\0&K\end{bmatrix}
\begin{bmatrix}u\\p\end{bmatrix}
=\omega_h^2
\begin{bmatrix}M_s&0\\\rho C_w^T&M/c^2\end{bmatrix}
\begin{bmatrix}u\\p\end{bmatrix}.
$$

Start this mode at zero pressure and displacement, mean bore-wall radial speed 0.01 m/s, with the corresponding initial velocity potential. Run 48 tight steps in one continuum period. The measured frequency uses the accepted mean radial displacement history $y$ and the single-mode identity $y_{j+1}+y_{j-1}=2\cos(\omega_d\Delta t)y_j$.

| Sectors | Solid layers | Monolithic Hz | Spatial error | Coupled Hz | Time error relative to monolithic |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 36,475.002 | +8.583% | 36,413.780 | −0.168% |
| 16 | 2 | 34,318.807 | +2.164% | 34,267.795 | −0.149% |
| 32 | 4 | 33,769.613 | +0.530% | 33,721.007 | −0.144% |
| 64 | 8 | 33,636.187 | +0.132% | 33,588.154 | −0.143% |

At 64 sectors the spatial and time errors almost cancel. Holding 16 sectors fixed and taking 24, 48 and 96 steps reduced the temporal error from 0.590% to 0.149% to 0.0372%. Across all these runs the coupled frequency agreed with the midpoint prediction within $2\times10^{-13}$ relative. The largest pressure and displacement differences divided by their respective peak amplitudes were below $3.1\times10^{-11}$ and $3.7\times10^{-12}$. Total energy drift stayed below $8\times10^{-13}$ relative over one period.

Additional tests accelerate a warped closed volume with a linear pressure field. The expected resultant is $-\rho V\mathbf a$, with moment about the volume centroid equal to zero. This check exercises all three components of added mass, pressure sign and the surface quadrature. A companion test prescribes both end pressures while the side walls accelerate, including the work at their shared rims.
