# Structural mechanics

Terra solves for the three components of displacement at every solid node. The fluid can supply pressure and shear through a surface map, or the solid can run alone under prescribed nodal forces. All quantities use SI units. In the wing examples, x points downstream, y runs from root to tip and z points upward.

Use [section forces and moments](sections.md) to see how loads pass through a wing and which layers resist bending.

## Start with a loaded beam

```python
import numpy as np
from terra.mesh import block
from terra.solid import Material, Newmark, Solid

mesh = block((0.30, 0.04, 0.02), (24, 4, 2))
mat = Material.isotropic(E=70e9, nu=0.3, density=2700.0)
beam = Solid(mesh.points, mesh.cells, mat, mesh.nodes("x-"))
f = mesh.surface("z+").pressure(1000.0)
u = beam.static(f)
fields = beam.fields(u)
print("Tip displacement, m", u[mesh.nodes("x+"), 2].mean())
print("Peak sampled equivalent stress, Pa", fields.peak_von_mises.max())
print("Support resultant, N", beam.reactions(u, f).sum(axis=0))
print("Work defect, J", (f * u).sum() - 2 * fields.energy.sum())

hz, phi = beam.modes(6)
dyn = Newmark(beam, 1 / (100 * hz[-1]), modes=(hz, phi))
state = dyn.initial(u=u)  # remove the load at release
next_state = dyn.trial(state, np.zeros_like(f))
```

The example uses nominal isotropic constants. A catalog material from `terra.materials.get_material` can replace `mat`. The last two lines compute free vibration in a six-mode subspace. Omit `modes` for a direct solve over all free degrees of freedom. For an initial state in static equilibrium under an ongoing load use `dyn.initial(force=f, u=u)`.

## Discrete virtual work

For every virtual displacement vanishing at fixed degrees of freedom, the internal virtual work plus the inertial and damping terms equals the external virtual work. If the nodal displacement is $u$ and the virtual displacement is $w$, the assembled equation is

$$
w^T (M\ddot u+C\dot u+Ku)=w^T f,\qquad
K_e=\int_{V_e}B^T D B\,dV,\qquad
M_e=\int_{V_e}\rho (N^T N)\otimes I_3\,dV.
$$

`N` contains the eight trilinear basis functions in the reference cube. `B` maps the 24 nodal translations to six small-strain components. Stiffness, stress recovery and volume use eight Gauss points with the actual Jacobian determinant as the integration weight. The consistent mass includes off-diagonal terms. The formulation follows the [MIT lectures on forming finite element matrices](https://ocw.mit.edu/courses/res-2-002-finite-element-procedures-for-solids-and-structures-spring-2010/resources/lecture-6-1/) and [numerical integration](https://ocw.mit.edu/courses/res-2-002-finite-element-procedures-for-solids-and-structures-spring-2010/resources/lecture-8/).

Use the following VTK hexahedron ordering. Local signs give the corners in the parent coordinates $\xi,\eta,\zeta$.

| Node | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Signs | −−− | +−− | ++− | −+− | −−+ | +−+ | +++ | −++ |

Connectivity is zero-based. Point arrays, nodal forces, motions and Boolean support masks have shape `(n,3)`. A list of fixed node IDs or a Boolean mask of length `n` fixes all translations at those nodes. Use a `(n,3)` mask for individual components. The flat matrix order is x, y, z at node 0 followed by x, y, z at node 1 and so on. `Solid.K` and `Solid.M` include constrained degrees of freedom.

The Jacobian determinant of a trilinear brick is triquadratic. Terra samples it on the 27-node quadratic grid, converts its values to Bernstein coefficients, and subdivides uncertain cells up to six times. Failure to establish positivity rejects a cell. This deliberately conservative floating-point check catches folds that a corner or Gauss-point test can miss. It does not detect global overlap between different cells. [Johnen, Weill and Remacle describe the underlying bound.](https://arxiv.org/abs/1706.01613)

### Consistent mass on tapered cells

With density constant in each cell, the mass entries integrate $N_i N_j \det J$. Each factor $N_i$ is linear in each parent coordinate, so the integrand can have degree four. Terra uses $3\times3\times3$ Gauss quadrature when $\det J$ has any quadratic term. The original $2\times2\times2$ rule is exact when the determinant is multiaffine, meaning at most linear in each coordinate separately. This includes straight extrusions of bilinear sections. The volume integral alone needs only two points in each direction for every trilinear cell.

For each axis, take second differences $j(-1)-2j(0)+j(1)$ of the determinant on all nine parallel lines of the geometry check. If any absolute difference exceeds $256\epsilon \max j$ for that cell, use the higher order rule. Here $\epsilon$ is double-precision machine epsilon and the maximum uses all 27 samples. The tolerance avoids switching rules due to roundoff. Solid translations, element inertia forces and rigid displaced-fluid inertia use the same mass integral.

For example, let $x=(1+0.5\zeta)\xi$, $y=(1+0.5\zeta)\eta$, $z=\zeta$ in metres at unit density. The total mass is $26/3$ kg with either rule. For $v_x=z$ in SI units the kinetic energy is $23/15$ J, compared with $13/9$ J from the eight-point rule. The [mass tests](../tests/test_solid_mass.py) also check rigid rotation, quadratic terms missed by centre lines, mixed cells, virtual work and byte-for-byte preservation of the eight-point mass on blocks, tubes and extruded wings.

### Bending accuracy

The default brick augments the compatible gradient with nine internal parameters. This reduces spurious shear stiffness in bending. Write $J$ for the physical coordinate Jacobian, $j=\det J$ and subscript 0 for the cell centre. The added gradients come from

$$
\widetilde{G}=\frac{j_0}{j}\,[a_1\xi\quad a_2\eta\quad a_3\zeta] J_0^{-1}
$$

where each $a_i$ has three components. The determinant ratio makes the added gradients integrate to zero on a warped cell. Let $H$ map their amplitudes to engineering strains. Terra eliminates these internal amplitudes by stationarity of the elastic energy within the cell. In block form, $a=-K_{aa}^{-1}K_{au}u_e$ with $K_{aa}=\int H^TDH\,dV$ and $K_{au}=\int H^TDB\,dV$. Stiffness and Gauss-point stress recovery both use the resulting $B-HK_{aa}^{-1}K_{au}$. Only nodal translations carry inertia. Set `enhanced=False` to use the conventional fully integrated compatible brick. See [Simo and Rifai](https://doi.org/10.1002/nme.1620290802) and the [linear incompatible-mode formulation](https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-incompatible.htm).

### Centering the internal modes on a distorted cell

Set `enhanced="centered"` on `Solid` or `"enhanced_strain": "centered"` in a linear elastic wing case to try a second set of nine internal modes. The [taper test](taper-check.md) exposes parasitic shear when the determinant changes across a chordwise strip. For the usual modes the strain correction in bending depends on $j_0/j$ through that strip. Even when the required correction is a pure linear function of the span coordinate, the usual modes cannot provide it exactly.

The optional variant here uses the volume mean of the parent coordinates $q=(\xi,\eta,\zeta)$ at the eight integration points. For weights $w_g=\det J_g$,

$$
\bar q=\frac{\sum_g w_g q_g}{\sum_g w_g},\qquad
\widetilde G_g=\left[a_1(\xi_g-\bar\xi)\quad
a_2(\eta_g-\bar\eta)\quad a_3(\zeta_g-\bar\zeta)\right]J_0^{-1}.
$$

The integrated gradient vanishes by construction. A constant stress therefore does no work on these internal modes, including on a warped cell. The condensation, mass, stress recovery and boundary degrees of freedom are unchanged. An affine map gives the same internal space as the default. On a straight extrusion $j$ is independent of the span coordinate, so the centered span mode can cancel a shear strain linear in that coordinate without introducing chordwise variation. The [thickness derivative](shape-method.md) includes the change in the volume mean.

In the [distortion comparison](taper-centered.md), an exact constant-curvature problem tests the stress field and compliance. Separate checks cover affine patches, proper rotations, the 24 right-handed relabellings of the eight nodes, all six rigid modes, random distorted cells, directional materials, internal work and checkpoint continuation. Passing these checks does not establish stability for every distorted mesh. Check the effect on stresses and modal frequencies under refinement. The default remains the determinant-ratio choice for linear solids. The centered option does not apply to finite-strain dynamics.

For background on distortion and locking in enhanced bricks see [Simo, Armero and Taylor (1993)](https://doi.org/10.1016/0045-7825(93)90215-J). The centered variant above defines the operator implemented here.

### Material axes and load paths

`material` accepts one `Material` or a sequence in cell order. `orientations` can be a single `(3,3)` matrix or an `(m,3,3)` array for `m` cells. Columns are the right-handed orthonormal material directions expressed in global coordinates. Strains are ordered $[\epsilon_{xx},\epsilon_{yy},\epsilon_{zz},\gamma_{xy},\gamma_{yz},\gamma_{xz}]$ with engineering shears. Stress uses the same order with physical shear stresses. If $T$ maps global strains to the material basis, $D_{global}=T^T D_{local} T$ preserves work. Lay up a laminate with separate through-thickness cells and the corresponding orientation of each layer. Adjacent cells share displacements, which assumes perfect bonding.

`fields(u)` reports cell-mean stress and strain, principal stresses in descending order, and von Mises stress from the mean tensor. `peak_von_mises` instead takes the largest of the eight integration-point values in each cell. Opposite bending stresses can cancel in a cell mean. For full detail use `strain, stress, weights = solid.gauss(u)`. The order of the eight Gauss points follows the local signs above scaled by $1/\sqrt{3}$. `energy` in J integrates $\epsilon^T\sigma/2$ before averaging. `energy_density` divides by the physical cell volume. The peak is a sampled value. It need not equal the maximum on a surface. Von Mises is a scalar diagnostic for an orthotropic material and cannot establish composite failure.

`residual` gives the complete left side minus right side of the nodal equilibrium equation. `reactions` keeps the values only on restrained components, with the sign of the support on the structure. Include any loads already applied to constrained nodes in `force`. For dynamic reactions also supply `v`, `a`, `alpha` and `beta` at the same instant.

## Time integration and modes

Terra uses [Newmark's method](https://doi.org/10.1061/JMCEA3.0000098) with average acceleration. In the API `alpha` in s⁻¹ and `beta` in s define Rayleigh damping $C=\alpha M+\beta K$. The integration constants are fixed at $\gamma=1/2$ and $\beta_N=1/4$. For $h=\Delta t/2$ the update is

$$
\begin{aligned}
v_* &=v_n+h a_n, &u_* &= u_n+h(v_n+v_*),\\
(M+h C+h^2K)a_{n+1} &= f_{n+1}-C v_*-K u_*,\\
u_{n+1} &=u_*+h^2a_{n+1}, &v_{n+1} &= v_*+h a_{n+1}.
\end{aligned}
$$

`Newmark` factors the effective sparse matrix once for fixed material, supports and time step. The initial acceleration satisfies equilibrium. Each `trial` reads the same input state until the caller accepts the returned `State`. This permits repeated coupling iterations without advancing the structural clock multiple times. `dyn.energy(state)` returns kinetic and elastic energy in J. For a direct linear solve the change of their sum over a step should equal $\Delta t\,\bar v^T(\bar f-C\bar v)$, using endpoint averages and loads consistent with the initial acceleration.

`solid.modes(k)` solves $K\phi_i=\omega_i^2 M\phi_i$ after eliminating supports. It returns frequencies in Hz and mass-normalized shapes `(k,n,3)`. A reduced step uses $q=\Phi^T M u$, $f_q=\Phi^T f$, unit modal mass and diagonal damping $\alpha+\beta\omega_i^2$. Returned displacements, velocities and accelerations are reconstructed on the full node array. In a truncated basis equilibrium holds after projection, so unresolved forces may remain on free nodes. Check convergence with more modes and a smaller time step, especially before interpreting a growth rate or support load. Rebuild the basis and integrator after changing material, topology or supports.

## Structural checks

`python -m pytest tests/test_solid.py tests/test_solid_agard.py` exercises the warped affine patch, rigid motion, consistent mass, tensile reactions, pure bending, a [slender cantilever frequency](https://ntrs.nasa.gov/api/citations/19950008509/downloads/19950008509.pdf#page=126), free-vibration phase convergence, endpoint work and rollback. A warped orthotropic laminate checks equality of internal and external work for an arbitrary virtual displacement. Rotating the entire problem verifies that principal stresses and cell energies are independent of the reference frame. A complete modal basis is also checked against direct damped integration under changing forces. The tests distinguish analytical checks, discrete identities and numerical comparisons.

### AGARD 445.6, weakened model 3

Run `python -m terra.solid_agard` for a machine-readable comparison. The target is the four measured dry frequencies of the 2.5 ft wall-mounted weakened semispan. The calculation has no aerodynamic forcing. It cannot determine flutter speed.

| Mode | Measured Hz | Published 3D model Hz | 120 cells Hz | 960 cells Hz | 7,680 cells Hz | Fine vs measured | Fine vs medium |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First bending | 9.60 | 9.54 | 10.091 | 9.541 | 9.488 | −1.16% | −0.55% |
| First torsion | 38.10 | 40.35 | 41.843 | 40.049 | 39.821 | +4.52% | −0.57% |
| Second bending | 50.70 | 50.22 | 53.741 | 49.943 | 49.403 | −2.56% | −1.08% |
| Second torsion | 98.50 | 97.67 | 104.322 | 97.025 | 96.008 | −2.53% | −1.05% |

The 120-cell and 960-cell results use the higher-order mass integral for the tapered wing. Each frequency changed by less than one part per million. The 7,680-cell column and fine-grid checks retain the earlier eight-point mass calculation.

The measurement column comes from Appendix Table I of [Yates, NASA TM-100492](https://ntrs.nasa.gov/citations/19880001820), transcribed using the matching values in [ZEUS Table 5.1](https://www.zonatech.com/Documentation/ZEUS_4.0_Applications_Full_Electronic.pdf#page=169) and the [Tohoku workshop comparison, slide 15](https://www.ifs.tohoku.ac.jp/~Boeing/ppt/201403/Workshop2014_03-002pr.pdf#page=15). The separate 3D calculation and the orthotropic constants below are from [Güner, Tables 4.1–4.2 and Figure 4.13](https://orbi.uliege.be/bitstream/2268/245578/1/Guner20.pdf#page=107). Yates' Table 4 contains calculated plate frequencies. Substituting them for the measurements would change the comparison appreciably in the higher modes.

- Geometry follows [Yates' Tables 1–2](https://ntrs.nasa.gov/api/citations/19880001820/downloads/19880001820.pdf#page=7). Root and tip chords are 21.960 and 14.496 in, semispan 30 in, quarter-chord sweep 45°. The NACA 65A004 ordinates are interpolated in the square root of chord fraction using [shape-preserving cubic interpolation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html). The nose ends at $x/c=0.00025$ to keep a positive cell volume. The tabulated finite trailing-edge thickness and flat tip remain.
- The catalog entry `agard-445-6` represents an equivalent orthotropic continuum with $E_1=3.151$ GPa, $E_2=E_3=0.4162$ GPa, three shear moduli of 0.4392 GPa, $\nu_{12}=\nu_{13}=\nu_{23}=0.31$ and density 381.98 kg/m³. It homogenizes the perforated, foam-filled laminated mahogany. No adjustment to match measured mass or frequencies is applied here.
- The primary model assumes the longitudinal material axis follows the quarter-chord. Nodes through the root thickness from 20% to 80% chord are fixed, matching the constrained plate joints 3–9 in Yates' Tables 2 and 4. This approximates the mounting tang. The medium grid also runs a full root clamp, a spanwise material axis and a midchord material axis separately. The physical grain orientation, local properties around holes, and attachment compliance are sources of uncertainty.
- The nested meshes have 10 × 12 × 1, 20 × 24 × 2 and 40 × 48 × 4 cells in chord, span and thickness. The report gives signed percent differences from the measurements and changes relative to the coarser frequencies. For each mode it checks the free-DOF residual relative to $\|\omega_i^2 M\phi_i\|$. The mass-weighted modal assurance criterion compares the coarser eigenvectors with the fine modes restricted to shared nodes. It is the squared mass inner product divided by the product of the two squared mass norms. `mac_matrix` exposes mode swaps. `tip_z_normalized` gives relative tip displacement from the leading to trailing edge for a shape check. The measured frequencies provide no measured mode vectors for an experimental shape comparison.

The largest fine-grid relative eigenpair residual is below $1.18\times10^{-7}$. All four mode assurance scores between the last two meshes exceed 0.9998. The largest measurement difference, in the first torsional mode, exceeds its last mesh change by nearly a factor of eight. Refinement alone has not accounted for this difference.

The calculated masses are 1.6941, 1.7159 and 1.7212 kg from coarse to fine. The fine model is **7.46% lighter** than the 1.86 kg experimental mass in [Yuan et al., Table 2](https://ascelibrary.com/doi/full/10.1061/%28ASCE%29AS.1943-5525.0001232). This reference agrees to its quoted precision with the 0.12764 slug panel mass in [ZEUS Table 5.1](https://www.zonatech.com/Documentation/ZEUS_4.0_Applications_Full_Electronic.pdf#page=169). [Kilimtzidis et al., ECCM18 Table 2](https://www.researchgate.net/publication/360037027_Flutter_Analysis_of_AGARD_Composite_Wing) list a different half-model mass of 1.673 kg alongside calculated frequencies. The JSON reports `mass_error_pct` against the explicitly experimental value of 1.86 kg. The discrepancy limits the interpretation of frequency agreement because stiffness and mass errors can offset each other.

In `solid_agard.model`, `grain_deg` is a sweep angle from +y toward +x. The separate NACA 0012 [wing layup](../terra/layup.py) defines its signed ply angle toward the nose. At zero incidence a swept-back 45° grain in this benchmark corresponds to a −45° ply in that convention.

On the 960-cell mesh, restraining the full root instead raises the four frequencies by 0.28%, 0.26%, 1.09% and 0.32%. The smallest mode assurance score stays above 0.999. With the original supports and the material's longitudinal axis along the span, the four frequencies in ascending order are 5.783, 26.233, 49.777 and 63.731 Hz. Modes two and three mix substantially, with cross-mode scores of 0.248 and 0.226. Similar third frequencies in these two orientations therefore do not establish matching mode shapes.

A separate orientation check follows [Yuan et al.](https://ascelibrary.com/doi/full/10.1061/%28ASCE%29AS.1943-5525.0001232) in aligning the longitudinal material direction with the midchord. On this tapered planform that direction lies 43.162° from the span axis. Keeping the 960-cell mesh, supports and elastic constants fixed gives 9.607, 39.776, 50.621 and 96.184 Hz. The shifts relative to the 45° baseline are +0.70%, −0.68%, +1.36% and −0.87%, with all four mode assurance scores above 0.9988. The comparison table retains the original 45° baseline.

## Limits

The linear solver described here assumes infinitesimal strain and rotation, geometrically linear elasticity and fixed homogeneous supports. See the [static finite-strain solver](finite.md) and [nonlinear dynamics](finite-dynamics.md) for finite rotations under the St Venant–Kirchhoff constitutive law. Contact, buckling analysis, delamination, plasticity, fatigue and damage require additional models. Slender structures, distorted cells and materials near incompressibility need independent refinement checks. Structural stability under a particular aerodynamic load also depends on the fluid discretization, boundary treatment, time integration and coupling convergence. Use the [design notes](topology.md) before turning a stress field into a change of geometry.
