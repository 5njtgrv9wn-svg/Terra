# Finite-wing experiments

When only line mass, bending stiffness, torsional stiffness and mass-axis
data are available, use the [beam-wing formulation](beam-wing.md). It
reports internal moments and torques and supports the same physical-time
exterior flow. For local stress and topology use the volume model below.

![Gust, measured upstream velocity, stationary and moving lift and vertical tip displacement](figures/gust.png)

At 32 sites per chord, an inlet command starts a wave that takes time to reach the wing. A probe measures the local velocity upstream. The middle panel compares lift on the rigid and flexible wings in separate simulations. The shaded interval marks the freestream ramp. [Download and replot the histories](archive.md) or examine the [wake probes](wake.md).

For large domains, read the [2:1 refinement study](refinement.md) before changing the outer grid. Its incoming gust can differ from the uniform calculation even at identical wall spacing.

## Reference configuration

The [default moving wing](../cases/wing.json) is a rectangular NACA 0012 with chord 80 mm and span 160 mm. The freestream is 7.5 m/s in the $+x$ direction, density 1.2 kg/m³ and kinematic viscosity $1.5\times 10^{-5}$ m²/s. This gives $Re_c=40{,}000$. The root is at $y=0$, tip at $y=s$ and lift positive in $+z$. A positive incidence rotates the nose up about a quarter-chord axis parallel to $y$. Both physical tip faces see the flow. The default root is mechanically clamped without an aerodynamic end plate.

[The scaled sharp-edge NASA section](https://tmbwg.github.io/turbmodels/naca0012_val.html) supplies the thickness. The geometry is cut at $x/c=0.0005$ and $0.997$ and closed by end quads to avoid zero-volume cells. Reference area uses the nominal chord $c$ and full span $s$. The structural mesh is independent of the lattice. Each bilinear face is subdivided into markers with spacing near `marker_dx` times the lattice pitch. Inspect clearance, slip and wall overlap after changing the grid. An immersed force is the reaction on a marker in N. It combines pressure and viscous contributions. The slice pressure serves as a flow diagnostic, never as a second structural force.

By default the structural stations use cosine spacing along the chord to resolve the nose. The `cosine` option blends linear (0) and cosine (1) spacing. Refining fluid cells or subdividing a bilinear face cannot recover missing nose curvature. Check the chordwise mesh independently. In the generated cases, `gust-wide` keeps inlet travel fixed while increasing other clearances. The `gust-large` configuration moves the inlet too. Compare phases using the measured upstream signal when inlet travel changes.

The example uses a lightweight homogeneous foam (`rohacell-31`) to make elastic motion measurable. The selected dimensions, damping, support parameters, angle and gust form an illustrative computational experiment. They do not describe a certified airframe or a measured wing test. The AGARD geometry in `terra.solid_agard` is a separate **dry** structural validation.

## Flow and time

The [ASTRA time-dependent solver](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les) has a regularized lattice Boltzmann collision and a choice of subgrid viscosity. The time step is $\Delta t= \mathrm{lattice\_speed}\,\Delta x/U$ with $\Delta x=c/N_c$. The inflow is ramped with a half cosine over `ramp_steps`. A positive `gust_amplitude_m_s` adds a transverse sinusoid of frequency `gust_frequency_Hz`. `gust_cycles=0` means continuous forcing, otherwise the inlet gust stops at the specified number of cycles measured from the initial time. The local velocity seen by the wing is different from the inlet command. Monitor the upstream probe and the wake.

The `clearance` array gives upstream distance from the nominal nose, downstream distance from the nominal trailing edge, gap at **each** tip and half-height, in chords. Velocity is prescribed at the inlet. The `radiation` boundary evolves outgoing characteristics at the exit and weakly restores ambient pressure. With `open`, the exit has fixed density. Both transverse directions are periodic. Wing images, reflected waves and finite wake length can affect measured forces. `offset_dx` shifts the grid in z by a fraction of the spacing. Use `cs=0` to turn off eddy viscosity for a laminar reference. This leaves numerical dissipation. Report local Mach number, density departure, subgrid viscosity, wall slip and resolution sensitivity together. With only $0.12N_c$ sites across the maximum thickness there may be overlap of opposite interpolation stencils. A nonzero eddy viscosity alone cannot demonstrate a resolved boundary layer or an adequate turbulent spectrum.

The small input is a quick interface exercise. The default input specifies 16 sites per chord, an 8,000-step duration of 0.32 s, a ramp of 0.032 s and 12 periods of a continuous 37.5 Hz gust. To generate explicitly matched variants, use

```sh
python tools/wing_matrix.py --levels 16 24 32 --out runs/inputs
terra estimate runs/inputs/rec-rad-gust-24.json
terra run runs/inputs/pilot-rec-rad-gust-24.json --out runs/pilot-gust-24
terra estimate runs/inputs/rec-rad-gust-24.json --pilot runs/pilot-gust-24
```

The estimate also reports relative area error of the polygonal section against the trimmed smooth reference, and the fraction of its chord thinner than three grid spacings. The latter flags possible overlap of opposing interpolation kernels. It does not test the exact site support or wall-layer resolution.

This generator writes inputs only. Larger levels may require substantial memory. `native_grid_bytes` is a lower bound for two population states plus lookup and diagnostic storage. Additional peak memory includes sparse structural factorizations, interpolation scratch, Python, snapshot copies and checkpoint buffers. Pilot times include their own mode extraction and startup. Recheck after the flow reaches speed. At fixed lattice speed doubling $N_c$ costs roughly 16 times as many lattice updates for the same physical interval. Halving the lattice speed at fixed mesh halves the time step and also changes artificial compressibility and relaxation time.

### Boundary and collision choices

The shipped wing cases explicitly select `collision="recursive"` and `boundary="radiation"`. The third-order moment recurrence addresses a short-wave shear instability we found with the second-order projection. Both the laminar 2-D check and the turbulent 3-D case retain ordinary molecular viscosity. Only the latter adds Smagorinsky viscosity. If an old input omits the keys, it selects `regularized` and `open` for compatibility. Preserve the same settings on a restart.

There are two distinct numerical issues to test.

- With `open`, pressure can resonate at about $a/(4L)$, where $L$ is the distance between end planes and $a=\Delta x/(\sqrt{3}\Delta t)$ is the artificial sound speed. The 6-chord box at 7.5 m/s with lattice speed 0.06 gives 37.59 Hz, close to the 37.5 Hz gust. `terra estimate` prints that one-dimensional scale for `open`. The characteristic boundary reduces reflections but may bias pressure during startup. Inspect `inlet_p_Pa`, `upper_p_Pa` and `downstream_p_Pa`, allow the ramp to clear, and vary the box length.
- With `regularized` at very small shear viscosity, the transverse velocity can develop a wave of about three sites in wavelength even in a periodic domain. At the nominal gust settings its frequency grew from about 400 to 606 Hz on refinement from 16 to 24 sites per chord. This signal has no structural origin. Compare an empty box and an immobilized wing. Retain an independent resolution study with the recursive method.

### Subgrid model

The exterior uses `sgs="smagorinsky"` by default. Its coefficient is
`cs`. Set `cs=0` to retain only molecular viscosity. To run the wall-adapting
local eddy-viscosity model ([WALE](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/WALE.md)), put these three entries together in the
wing input, replacing the existing `cs` entry.

```json
{"sgs": "wale", "cs": 0.0, "cw": 0.5}
```

Use a uniform exterior grid with either wall. The model uses a resolved
velocity gradient and an additional 24 bytes per lattice site. It changes
neither the interior flow models nor their coefficients. Keep the same
settings when restarting. Repeat the pilot when changing the closure or
marker kernel. Inspect `nu_sgs` in the saved fields and vary the mesh,
wall rule and time step before interpreting a computed growth rate.
Eddy viscosity alone does not establish that turbulence is resolved.

### Wing thickness and interface

The default `thickness_ratio=0.12` recovers the original geometry. Changing
it to 0.15 scales the symmetric ordinates by 1.25. Chordwise stations,
caps and planform dimensions stay fixed. The [rigid hinge study](pitch.md)
rotates about a configurable pitch axis. Elastic reference meshes use a
quarter-chord incidence rotation.

* The default `wall="diffuse"` transfers velocity to markers covering the
  skin. The transpose returns their forces to nodes. The default
  `marker_kernel="roma"` spreads over three grid intervals per direction.
  The optional `"linear"` uses the two nearest sites per direction.
  The smoother `"bao5"` uses up to five per direction. Its wider footprint
  can overlap both sides of a thin wing. `terra estimate` reports that
  footprint and the fraction of chord thinner than it at the chosen
  resolution. Compare [grid position effects](grid-phase.md) and the
  [wider kernel at the same locations](marker.md) on a fixed section.
  Aligned planes and off-grid surfaces have different transfer errors.
  Recheck sensitivity to an offset and to the number of immersed iterations.
* With `wall="sharp"` set `displaced_mass=false`. ASTRA
  [intersects lattice links with skin triangles](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/SURFACE.md)
  and returns integrated forces at the vertices. Quadratic wall normals or
  adjustable marker spacing play no role. Nodal virtual work includes all
  three components. The interior has no active fluid. In place of marker
  slip the history records intersected and fallback links, changing solid
  membership, the mass defect and its correction, and transported impulse.
  Inspect force jumps near covered and released sites before interpreting
  high-frequency excitation.

The wall method is fixed at initialization. Use the same interface and
kernel on restart. The moving sweep generator accepts `--wall sharp` and
sets displacement corrections accordingly.

### An independent airfoil mesh

By default the sharp wall follows the boundary triangles of the solid. Set `"skin_panels": 96` with `"wall": "sharp"` to use a full-chord NACA profile with 96 cosine-spaced panels on each side. The fluid mesh welds the nose and trailing edge to single lines and closes the two tips for a finite wing. Opposing sides use different triangles. An extruded periodic section omits the tips. The original **solid** retains its trimmed ends, volume, mass and stiffness. This option separates fluid geometry error from a change in elastic discretization. It does not add fluid grid cells.

Use `terra estimate` to compare `section` and `fluid_section`. The area errors refer to the respective analytical chord intervals. The [transfer](../terra/profile.py) starts with linear interpolation along the same span and thickness line. For a height mismatch $\delta z$ at an interpolated point, change the upper and lower weights at each neighboring station $i=1,2$ by

$$
\Delta w_{i,\pm}=\pm\delta z\,h_i/[2(h_1^2+h_2^2)],
$$

where $h_i$ is the half-thickness. The changes sum to zero at both stations and reproduce the new height exactly. At the two ends start from the mean upper and lower weights. All coordinates are in the material frame. The resulting real sparse matrix $H$ reproduces constant and affine fields. Thus the transfer preserves translations, rotations and total force and moment. Because nodal loads return by $H^\mathsf{T}$, it preserves virtual work for arbitrary discrete motion. The [tests](../tests/test_profile.py) exercise large rotation, a removed core, pressure loading, exact motion of the pitch support, integrated reactions and restart compatibility.

Some weights are negative. Motion outside the structural caps is a short extrapolation. Check thin tails and high deformation for folded surfaces. This construction assumes the original rectangular NACA station ordering. It does not remesh a solid after the outer surface erodes.

In `fields.npz`, `wall_points` and `wall_triangles` describe the fluid surface. The original finite-element points, quads and forces still refer to the structural domain. The following recovers a deformed fluid surface from a moving-wing record.

```python
import numpy as np
from scipy.sparse import csr_matrix

with np.load("runs/moving/fields.npz", allow_pickle=False) as a:
    x, triangles = a["wall_points"], a["wall_triangles"]
    H = csr_matrix(
        (a["wall_map_data"], a["wall_map_indices"], a["wall_map_indptr"]),
        shape=(len(x), len(a["points"])),
    )
    end_position = x + H @ a["u"][-1]
```

To measure a gust-driven load at every accepted step and optimize the tip amplitude, see [frequency-specific redesign](vibration-design.md).

## Mechanics

`modes=0` uses the full structural matrices for a clamped wing. A positive count requests mass-orthonormal modes on that particular geometry. The stiffness-proportional damping coefficient is $2\zeta_1/\omega_1$ s. Here $\omega_1$ is the first dry clamped angular frequency in rad/s. Both the screen and the coupled model use this convention. If densities differ between layers, a separate dry eigenproblem sets damping. Higher modes are more strongly damped. Check truncation with more modes or full dynamics. The [default solid formulation](solid.md) is linear and uses the reference configuration for strain. The immersed mesh follows the trial displacement, so large tip motion can invalidate the mechanics or bring the markers too close to open boundaries.

A closed diffuse immersed surface encloses numerical fluid. `displaced_mass=true` subtracts the mass of co-moving fluid in each retained physical solid cell by using effective density $\rho_s-\rho_f$ in dynamics. Elastic stiffness and reported material mass remain physical. Frequencies in `modes.npz` are those of this effective mass, prior to fluid coupling. For a sealed design, this approximation leaves physical fluid mass in any interior voids. This is a leading-order inertia correction. It neglects relative internal motion. Aerodynamic coefficients use the **raw** projected force including interior-fluid effects. There is no independent inner flow domain inside the foam wing.

For diagnostics with displaced mass enabled, columns ending in `_exterior_estimate` report the reaction plus an estimate of co-moving interior inertia. At acceleration $a$, the correction is $(M_{dry}-M_{effective})a$, excluding ballast and any voids. It is reduced to total lift, drag and moment with reference arms for this linearized correction. A uniform translation gives exactly $\rho_f V_{retained}a$. Use these values to assess sensitivity to the interior approximation. They are not a direct surface-traction integration. The design inputs and structural dynamics keep the original raw nodal reactions.

### Finite motion of the clamped wing

The [finite-deformation case](../cases/wing-finite.json) switches the solid to `mechanics="finite"`. It uses compatible, fully integrated Hex8 cells, Green strain, a St Venant–Kirchhoff material and an implicit Newton solve inside **each** fluid trial. It has no moving mount. Set `modes=0` and `enrich=0` for the full space. In modal runs, `enrich=k` adds static quadratic corrections formed from the first $k$ modes. Compare multiple values of $k$ and a refined solid. A pure transverse basis can introduce spurious membrane tension. See the [nonlinear bending example and transient beam validation](finite-dynamics.md).

The saved `frequency` and `shapes` are for the original linearization. For an enriched model the additional `ritz_frequency` and `ritz_shapes` arrays give the actual reduced space. The linear static work coverage reported by `terra loads --modes` uses this latter basis and the zero-strain tangent. It cannot measure nonlinear truncation error. The design step also uses the reference linear tangent, even when the input loads came from a finite-motion run.

The final VTK field contains Cauchy stress averaged in the current volume, second Piola stress and Green strain averaged in the reference volume. Energies are per reference volume. The time history uses endpoint-averaged load work. With a nonlinear potential the reported energy defect includes the trapezoidal error in the internal work. Check time refinement separately from coupling convergence. The supported motion is still limited by material applicability, element validity and immersed-wall resolution.

### Compliant support

[The second wing](../cases/wing-springs.json) has zero initial incidence, two free support coordinates and clamped elastic modes. Rigid plunge $h$ is positive down, positive pitch $\alpha$ rotates the nose up about the elastic axis. Coordinates are $h/b$ and $\alpha$, with semichord $b=c/2$. The basis superimposes these fields on the clamped elastic basis. Every cross inertia is retained. Projecting the complete force onto this basis satisfies virtual work. Specify the total dry mass ratio $\mu=m/(\rho_f\pi b^2s)$, elastic axis and center of gravity as chord fractions, and radius of gyration in semichords about the elastic axis. The upper-left dry inertia block is

$$
mb^2\begin{pmatrix}1 & 2(x_{cg}-x_{ea})\\ 2(x_{cg}-x_{ea}) & r_b^2\end{pmatrix}.
$$

Only the positive semidefinite difference between that block and the wing contribution is added as external ballast. An impossible choice fails. Spring stiffnesses and viscous damping use the specified **uncoupled** frequencies and diagonal dry inertias. The actual dry system frequencies are reported separately. The two support coordinates are dynamic unknowns. Neither their amplitudes nor the elastic motion are imposed.

For finite support pitch use `"support_motion": "rotating"`. [The rotating formulation](rotating.md) keeps the chord length under rigid rotation, uses current moment arms and includes velocity-dependent inertia. Its elastic displacement and stress components are in the rotating body axes. Specify `"support_motion": "linear"` or omit the key to reproduce the linearized support.

## Interpret a run

`history.csv` includes the iteration count, worst tolerance ratio, final absolute wall mismatches, tip, twist, three force components, coefficients, pressure, velocity probes, immersed slip and structural work. Use $q=\rho_f U^2/2$ and $S=cs$ to normalize lift and drag by $qS$ and moment about the fixed original quarter-chord $y$ axis by $qSc$. The reported root bending moment is the aerodynamic moment about $x$ at this reference point. It excludes the inertia contribution to the structural support reaction. Tip displacement is at the material quarter chord and twist uses the difference between nose and trailing-edge displacements, a small-angle measure. For the compliant case also inspect the elastic twist after subtracting support pitch. `generalized_plunge_J` is $-b\sum F_z$, conjugate to $h/b$. `generalized_pitch_Nm` acts about the reference elastic axis using undeformed arms. The Newmark work is split into these two support contributions and the residual elastic work, using the average drive between accepted levels. The pitching moment coefficient about the fixed quarter chord cannot replace the generalized support moment.

`work_J` is the structural work increment from the average of two successive accepted nodal forces. `energy_error_J` compares net work less damping with kinetic and strain energy change over the current run segment. `ib_fluid_J` is the kinetic energy change in ASTRA's wall projection alone, `ib_body_J` is endpoint reaction work over that step and `coupling_power_gap_W` measures the final velocity mismatch in transfer. The projection is dissipative. These diagnostics cannot substitute for a complete energy budget across open fluid boundaries.

Snapshots in `fields.npz` include displacements, velocity, acceleration, integrated nodal forces, stress and energy density. The flow arrays are near midspan, indexed [frame, x, z]. They contain spanwise vorticity $\partial_z u_x-\partial_x u_z$, gauge pressure and pre-wall subgrid viscosity. `save_volume=true` additionally saves the final 3-D fluid variables. The slip summary uses every step. Maxima of stress and whole-grid fluid diagnostics use **snapshot times only**. Local stresses in a truncated modal model or near an idealized clamp need separate refinement.

With `checkpoint_every` positive, `restart/index.json` is replaced only after matching time levels of both solvers are written and hashed. To continue, increase `steps` in a copy of the same case, point `--restart` at the previous `restart` directory, and specify a new output. If the first run used `--design`, supply it again. Only output settings, number of threads and the final step are adjustable. Stored modes maintain the same basis across a restart. Use the same implementation and build. Histories in the new run begin **after** the checkpoint with the physical time preserved. Restart data are for trusted, local inputs.

The `interface_work` record separates the effects of time integration from residual coupling error. For each accepted step it uses the ASTRA endpoint body work plus $\Delta t$ times the final transfer power gap. It subtracts this sum from the Newmark work to obtain `time_quadrature_difference_J`. This term need not vanish on convergence. Compare its signed sum with the measured structural damping over whole cycles. `projection_change_J` instead adds endpoint body work to the change of fluid kinetic energy in the immersed projection. A negative sum means the projection removed energy. It excludes convection, collision and domain boundary fluxes.

## Screen before interpreting flutter

`terra screen` uses a small-disturbance model of the **dry** clamped or spring-mounted wing at zero incidence, with each station projected onto rigid heave and pitch. The generalized conjugate loads are $(-bL,M_{ea})$. Use $a=2x_{ea}-1$, nondimensional plunge $Hq=h/b$ and pitch $Pq=\alpha$. The circulatory force is proportional to the three-quarter-chord downwash $H\dot q+(1/2-a)P\dot q+(U/b)Pq$. Noncirculatory added mass and pitch-rate terms are included. Two [Jones lag terms](https://www.mdpi.com/2226-4310/6/10/115) give a time-domain stability matrix. The screen brackets changes from oscillatory decay to growth below static divergence. In the sweep, `rightmost_oscillatory_growth_per_s` excludes nonoscillating modes. Check `below_divergence` before interpreting the growth rates. It then refines the zero-damping speed and frequency using the [Theodorsen function](https://ntrs.nasa.gov/citations/19800006788) for $e^{i\omega t}$,

$$
C(k)=\frac{H_1^{(2)}(k)}{H_1^{(2)}(k)+i H_0^{(2)}(k)},\qquad k=\omega b/U.
$$

Strip theory assumes attached incompressible flow, omits three-dimensional tip effects and has limited applicability at low aspect ratio. The rightmost oscillatory eigenvalue can switch branches. The result is a speed range to investigate. A crossing here cannot establish a direct LES flutter speed.

`terra response RUN --after SECONDS` measures the stored signal. By default it takes the last half of available samples. A forced harmonic fit includes mean and drift, and quotes phase relative to the **inlet sine** at the initial time. Frequency bins use a Hann window and linear detrending. After the inlet gust stops, a single-mode fit estimates a frequency and growth rate from a drifting mean plus an exponential sinusoid. A positive exponent indicates growth over the fitted window. Check the reported residual, the late-window fit, phase of the motion and loads, the gust travel time, the wake, and controls with altered amplitude and numerical resolution. Persistent external forcing, competing modes and fluid startup can all resemble instability. See the [comparison plan](protocol.md) for the independent reference problems.

## Layered materials

Run `terra ply RUN --step STEP` on a saved linear wing frame for signed stress and strain in the material frame, mass and elastic energy by ply. The [layer report](ply.md) gives the component conventions.

In [wing-composite.json](../cases/wing-composite.json) the lower and upper skins use woven carbon material and the core uses homogenized aramid honeycomb. This is a comparative layup with variable physical thickness along the chord. A manufactured laminate would require its own dimensional inputs. The list contains exactly one entry per through-thickness cell, progressing from lower to upper. Each layer occupies an equal share of the section depth. The model assumes perfect bonding. Refinement needs proportionately more material rows.

A single material ID or SI object places its axes in the global frame. For the layered list, the third axis is the uncambered section normal. At zero angle the first material axis points along the span and the second toward the leading edge. A positive angle turns the first axis toward the leading edge. At 90° the honeycomb W direction is chordwise, L is spanwise and T is normal. These axes follow the reference incidence and ignore local skin curvature. A custom mesh can specify arbitrary cell axes. The VTK output includes material density and the first two axes, and the saved arrays retain cell IDs and orientations after internal cutouts.

The volume constraint counts volume irrespective of material density. The projected mass and the immersed-fluid correction use actual cell densities. Compare material-axis stresses to relevant allowables outside this model. Von Mises stress alone does not predict ply failure or honeycomb collapse.

### Separate nearby support modes

The response analysis also computes a [matrix pencil](https://intra.ece.ucr.edu/~yhua/MPM.pdf) from simultaneous pitch, plunge and tip motion. This is a diagnostic for multiple damped modes. It uses uniform block averages for long records, scales each channel by its detrended norm and forms two block Hankel matrices separated by one block. For a rank-$r$ SVD of the first matrix, the eigenvalues of $U_r^T H_1 V_r S_r^{-1}$ estimate the discrete poles. Dividing their complex logarithms by the block time gives growth in inverse seconds and angular frequency. Conjugate pairs appear once. A mean and linear trend can consume two ranks.

The reported fits use several truncation ranks and two windows. They retain oscillatory poles with at least 1.5 cycles in the window and at least four averaged samples per cycle. Strongly decaying or growing components with more than 40 e-foldings in the window are omitted. Each set of modes, with mean and drift, is fitted back to every original sample. The residual and each component norm are divided by the detrended norm of the channel. Nonorthogonal component norms need not sum to one. Averaging attenuates short waves but cannot prevent all aliasing. Check the actual spectra, block sample frequency, fit errors and consistency between ranks. Rapidly changing or low-participation poles are poor evidence of an instability.

## Matched strain and support comparisons

The ordinary fully integrated Hex8 and the enhanced strain brick have different small-displacement stiffnesses on a coarse bending mesh. Linear elasticity defaults to the enhanced formulation. The finite-rotation code uses the ordinary element. To separate geometric effects, rerun the linear case with `"enhanced_strain": false` and the same mesh, masses and mode count as the finite case. The two tangent frequencies at zero displacement then agree. Compare truncation, axial enrichment, and structural mesh refinement before attributing an amplitude difference to large rotations. The comparison generator includes `gust-ordinary`, `gust-finite` and their refined versions.

For a mounted wing, `modes: 0` has a distinct meaning. The only coordinates are root plunge and pitch. Set `material: null` and `zeta_first: 0`. The support data specify the mass, inertia, centre of gravity, stiffness and damping of the entire apparatus. No elastic properties are inferred. No internal stress or strain-energy maps are reported. The integrated load, moment, displacement, velocity, support work, and spring energy remain available. Set either a common `mount.damping` or both `mount.plunge_damping` and `mount.pitch_damping`. The separate dimensionless ratios refer to each uncoupled oscillator. The rigid apparatus and the reduced flexible support both use the same linearized rotation kinematics and require small angular amplitudes.

Set `section_only: true` **only** for the two-coordinate rigid apparatus with `shape[1]=1` to suppress spanwise variation. Retain the full tested span in `span_m`. The flow uses one periodic plane and the wall has no tip faces. Terra maps the uniform motion to a one-cell-wide extrusion and multiplies the resulting forces and wall work by the physical span divided by that cell width. The inertial correction for the diffuse wall uses the actual displaced volume over the full span. The CFD section cannot resolve any three-dimensional turbulence or tip losses. Keep this diagnostic separate from the finite-wing runs. The distinct `periodic_span` flag on an *immobile* control has no apparatus and uses a reference area of one lattice pitch times chord.

For a post-pulse comparison over multiple speeds see the [sweep procedure](sweep.md). Apply a [short force or torque at the support](excitation.md) to test the response without a prescribed gust. Check the complex mode shape as well as the growth rate when a weaker mode resembles the measured one more closely.

### Repeated changes of sharp-wall classification

Sharp walls ordinarily use every new trial position and velocity when casting the lattice links. One site can switch between solid and fluid, producing a finite force jump at an arbitrarily small motion. With the default `"link_retry": false`, the coupled step can stop even when a fully implicit structural trial is inexpensive. This is the strict endpoint calculation.

For three-dimensional sharp wings only, `"link_retry": true` enables a separate numerical experiment. After a nonconverged step has rolled back, Terra looks for a return to a previous set of link, occupancy, donor fallback and status-change counts among the last twelve trials. A single crossing or an ordinary failed iteration cannot trigger this retry. The program selects the already checked surface with the smallest maximum displacement residual in that window. For one new solve of the **same** step, the ray intersections stay on that surface. Velocity, applied forces and the resulting structural motion continue to iterate under the original tolerances. The current deformation and any clearance checks still apply. At the next step the classification again uses the full current motion.

This introduces a geometric approximation on the retried step. Before commit the largest absolute coordinate difference between the selected and converged surface must be at most $10^{-5}$ lattice spacings. A failed check or second failed solve rejects the step. The per-step `retry-*.json` files record the rejected iterations, surface counts and selected trial. Review `geometry_gap_dx`, `moment_defect_Nm` and `location_work_bound_J` in the history. The last quantity sums the absolute products of component force and location error at this endpoint. It bounds the corresponding endpoint load action on that geometric difference. It does not bound the error in the flow or aerodynamic work over the trajectory. A small coordinate mismatch can change force discontinuously. Treat these calculations separately from strict results and inspect their sensitivity to registration and spatial resolution.

## Track every accepted structural endpoint

Set `"track_extrema": true` on an elastic `wing` to compute all eight stress
samples in every active solid element at every step. This is additional
postprocessing of the accepted solution. It does not change the time step,
coupling iterations or fluid snapshots. Use a new output folder. An
existing trajectory cannot supply unstored stresses between its snapshots.

```sh
python - <<'PY'
from pathlib import Path
import json
c = json.loads(Path("cases/wing-small.json").read_text())
c["track_extrema"] = True
Path("runs").mkdir(exist_ok=True)
Path("runs/tracked.json").write_text(json.dumps(c, indent=2))
PY
terra run runs/tracked.json --out runs/tracked
terra loads runs/tracked --all-steps
terra view runs/tracked --out runs/tracked.html
```

`summary.json` retains the original saved-frame `peak_stress_Pa` for
comparison. The separate `envelope` object gives the peak over all accepted
endpoints. `history.csv` adds the current largest von Mises stress in Pa,
its original cell ID and local integration point, and the sum of the cell
strain energies in J. The last of these excludes external support springs.
Ties keep the earliest step. Stress is in the linear material frame, the
rotating body frame for finite support rotation, or the current Cauchy
stress for a finite-deformation wing. The equivalent stress alone is
insufficient to judge composite failure.

`envelope.npz` follows `fields.npz` cell ordering. `cell_ids` maps to the
original solid, before any material removal. The following sets answer
different questions.

| Stored data | Physical meaning |
| --- | --- |
| `max_stress_Pa`, `step_at_max`, `gauss_at_max` | Each cell has its own peak time and integration point. These values generally occur at different times. |
| `mean_density_J_m3`, `max_density_J_m3` | Trapezoidal time average and maximum of elastic energy divided by reference cell volume. |
| `critical_u`, `critical_u_elastic`, `critical_force` | The complete displacement, elastic displacement and applied nodal force at the step with the highest stress anywhere. |
| `critical_peak_von_mises`, `critical_energy_density` | Simultaneous fields at `critical_step`, when `critical_cell_id` reaches its peak at `critical_gauss`. |
| `critical_stress_components_Pa` | Six components at that time and location in the order xx, yy, zz, xy, yz, xz. |

Cell IDs and integration points are zero-based. Step numbers refer to
physical steps. The average starts at the **first accepted endpoint in
this run**, including after a restart. For a single endpoint it is the
instantaneous value. No interpolated time, rejected iterate or pre-restart
state enters the envelope. `terra loads --all-steps` reads this interval.
For another window use `--first-step` without `--all-steps` on the saved
snapshots. Modal work coverage needs those actual load samples too.

Inspect both spatial maps in the viewer. Moving the timeline changes the
displayed shape and instantaneous fields. Maps labelled “over all steps”
and “at the critical step” retain their values. The peak stress history
uses every step before reducing it for display. To see the exact geometry
at the critical step use `points + critical_u` from the two archives.
Neither spatial nor temporal convergence is implied by sampling every step.
