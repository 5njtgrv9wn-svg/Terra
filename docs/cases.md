# Cases and scientific output

For a clamped wing with several independent internal fluids see [sealed chambers](pockets.md) and [viscous internal flow](enclosed.md). The same case can drive [structural redesign](topology.md) while protecting every interface.

## Run contract

Use `terra run CASE.json --out NEW_DIRECTORY`. Inputs are finite JSON objects, one per case, with a required `kind`. Duplicate keys, undefined model options and nonfinite numeric constants are errors. Real-valued properties use SI. Incidence, stored twist and pitch are in degrees. Frequencies in the CLI are cycles per second. Angular frequencies in the stability equations are in radians per second.

| File | Contents |
| --- | --- |
| `case.json` | The input as submitted. Paths to other runs are command arguments. Imported mesh, seed and load files are identified by hashes in metadata. |
| `metadata.json` | Runtime versions, hashes of the package and data, model properties and case-specific scales. ASTRA wing and two-channel runs also record the shared library and source hashes. |
| `history.csv` | One line per accepted physical step, solved design before each update or independent static solve. Comparison suites produce nested JSON instead. |
| `status.json` | Progress at the first and each hundredth record, wall time, sample count and final execution status. Coupling failures include the iteration trace. |
| `summary.json` | Case-specific metrics and diagnostics. `validate` writes `comparisons.json` instead. |
| `fields.npz` | Selected states and mesh connectivity when applicable. Use `np.load(path, allow_pickle=False)`. Point fields are ordered as $(x,y,z)$. |
| `last.vtu` | Final solid mesh and physical fields. Open in ParaView and optionally use Warp By Vector with `displacement_m`. The stored geometry is undeformed. |

Read full precision histories for analysis. Display arrays in `terra view` are float32, charts preserve extrema of buckets on long runs, and the flow color scale clips at the 99.5th percentile of absolute values. Selecting a location reads the field without color clipping. Deformation scaling does not change data. Use your own trusted local run folders for viewers and restart. The viewer supports `solid`, `tube`, `wing`, `rigid-wing`, `crossflow`, `sandwich` and all design examples. The shear reference cases export complex arrays for direct comparison. See the [viewer guide](viewer.md) for a comparison across design cycles and a list of display conventions.

### Which stress peak is reported?

For an elastic `wing` the headline `peak_stress_Pa` in `summary.json` is
the largest von Mises stress at any integration point over
`stress_samples` states. `stress_step` identifies the first such step,
and `stress_cell_id` is the original cell number before material removal.
The same fields follow each new part in `terra evolve`. The
`snapshot_peak_stress_Pa` value always uses just the saved `fields.npz` frames.

By default these two stress peaks coincide. Set `"track_extrema": true`
to check **every accepted step** and retain the critical displacement,
load, cell and integration point in `envelope.npz`. This also updates
the headline peak, without changing the set of static load cases used
by the [design algorithm](topology.md). After a restart, extrema cover
the segment being written. Compare both segments for a complete record.
The two sampling intervals can yield different maxima or even different
critical cells. To inspect the critical state, use
`terra view RUN --at-peak --out runs/peak.html`. In older output
without `stress_samples`, use `envelope.peak_stress_Pa` when present.
Those runs recorded the saved-frame maximum at the top level.

## Apply a known load

The [cantilever](../cases/cantilever.json) uses `kind: solid`. The geometry can be an object with one of the following types. Dimensions are in m. `shape` gives **cell counts**.

| Type | Arguments besides `type` | Patches |
| --- | --- | --- |
| `block` | `size` and `shape` in x, y, z. Optional `origin`. | `x-` `x+` `y-` `y+` `z-` `z+` |
| `tube` | `inner_radius`, `outer_radius`, `length`, `shape` in radius, angle, axial distance. Axis z. | `bore` `outer` `inlet` `outlet` |
| `wing` | `chord`, `span`, `alpha_deg`, `shape` along chord, span, thickness. | `nose` `trailing` `root` `tip` `upper` `lower` |

`supports` maps patch names to any combination of `x`, `y` and `z` restrained to zero. Each entry of `loads` applies to one `patch`. Supply `force_N` with three components for the integrated resultant, or `pressure_Pa` and/or `shear_Pa` for a scalar gauge pressure and a three-component surface traction. Pressure is positive in compression. The global shear vector is applied as supplied, without projecting away its normal component. Positive `modes` requests a dry modal analysis. A computed support reaction is the force of the support on the model.

For static and custom design cases on named geometry patches, Terra integrates uniform traction on the reference faces by 2 × 2 Gauss quadrature. This accounts for taper across a wing tip. `force_N` spreads the resultant uniformly per unit patch area. For an eccentric point load or other spatial variation, supply consistent nodal forces in the mesh archive.

The default is small-strain elasticity. The [bending case](../cases/bending.json) demonstrates an optional finite-strain static solve with `formulation` set to `stvk`. The load vector, including any prescribed pressure or shear converted on the original surface, stays fixed in the global frame. `load_steps` gives the number of equal loading increments. This compatible Hex8 solve has no dynamics, changing pressure direction or plasticity. Ask for dry modes in a separate linear solve. In finite-strain output, stress is the current-volume mean Cauchy stress, strain is reference-volume mean Green strain with engineering shear, and energy is per reference volume when expressed as a density. The NPZ archive also stores mean second Piola stress and the full deformation gradient at each quadrature point. The product of final force with displacement is a virtual-work diagnostic. Its half is generally different from the work of a nonlinear loading path.

For a custom mesh, create `custom.json` containing `{"kind":"solid","geometry":"npz","modes":3}`, then supply `--source mesh.npz`. The example below makes a two-material solid with a fiber orientation. Vectorized inputs are zero-indexed. Keep each right-handed element in [VTK Hex8 order](solid.md).

```python
import numpy as np
from terra.mesh import block

mesh = block((0.12, 0.018, 0.008), (24, 4, 4))
x = mesh.points[mesh.cells].mean(axis=1)
law = np.where(x[:, 2] < 0.004, "al-6061-t6", "t300-weave")
axes = np.tile(np.eye(3), (len(mesh.cells), 1, 1))
force = np.zeros_like(mesh.points)
tip = mesh.nodes("x+")
force[tip, 2] = -5.0 / len(tip)
np.savez(
    "mesh.npz",
    points=mesh.points,
    cells=mesh.cells,
    fixed=mesh.nodes("x-"),
    material_ids=law,
    orientations=axes,
    force_N=force,
)
```

Use an integer vector of fixed nodes to clamp all their components or a Boolean array of shape $(N,3)$ for component constraints. One `material` entry in JSON overrides `material_ids` for a homogeneous solid. For orthotropy each orientation matrix's **columns** are the local material axes in global coordinates. Translation and force have shape $(N,3)$. The solution returns one displacement per node and stress, strain, principal stresses, energy density and integrated energy for each volume element.

For an archive with several independent nodal loads of shape `(cases,N,3)`, select one using a zero-based `load_case` in the JSON. Supply exactly one of `force_N`, `force` or `loads`. See [replaying a cut geometry](custom-design.md#inspect-and-reuse-results) for a complete example.

## Apply loads on both sides of a sleeve

[`tube.json`](../cases/tube.json) describes concentric circles of increasing `inner_m`, `outer_m` and `jacket_m`. The middle volume is elastic. `shape` is radial × azimuthal × axial with the angle count divisible by four. The bore and external annulus can have different density, wave speed, linear drag in s⁻¹, initial pressure and end pressures. End conditions are `null` for sealed, a number for constant pressure in Pa, or a compact sine-squared pulse with `peak_Pa`, `start_s` and `duration_s`. `dt_s` is the common time step. `damping_s` multiplies the solid stiffness matrix in the damping term. Both ducts use the solid's axial discretization. Check the acoustic travel and structural periods against the time step. Trapezoidal integration permits under-resolved waves with large phase error.

In the NPZ file, `pressure[frame,region,cell]` and `velocity[frame,region,face]` use the order bore, annulus. The axial velocity is positive toward the outlet. The history contains center axial pressures, radial motion of a marked bore node, energy balance and separate motion and force residuals. The [coupling notes](coupling.md) give the governing equations and limits. For a viscous shear transmission reference, use `terra run cases/sandwich.json --out runs/sandwich` with ASTRA. In `amplitudes.npz` the fluid coordinate runs from each solid face toward its own far wall, and complex phasors multiply $\exp(i\omega t)$.

## Change the thickness distribution

[Reshape a clamped wing](reshape.md) with a `wing-shape` control file. The resulting `wing-reshape` directory preserves the original geometry, the full coupled trials and `final-wing.json` for reuse. A supplied external baseline stays in its original directory.

## Change the internal structure

[Custom design](custom-design.md) applies the same evolution to a user-supplied mesh or an analytical primitive. [`bracket.json`](../cases/bracket.json) defines a clamped block, a central load pad and several independent resultant loads. [`sleeve-design.json`](../cases/sleeve-design.json) samples multiple simultaneous inner and outer forces over each new pressure transient. [`wing-design.json`](../cases/wing-design.json) takes the nodal reaction snapshots from a clamped wing via `--source RUN`. It selects the last half of the requested time horizon by default. Set `first_step` to include a different window.

Each iteration uses the [filtered compliance objective](topology.md) under a volume budget including the reserved cells. `--seed PREVIOUS_DESIGN` resumes the continuous fractions after checking the original points, cells, protection mask and budget. Reusing the entire envelope lets material return in regions previously omitted from a binary solve. Use the same criterion and compare like-for-like loads when judging compliance. The updates can change the actual loads through structural feedback.

| Output | Meaning |
| --- | --- |
| `evolution.npz` | Each density field including the starting condition and final update, original mesh, physical volumes, protection mask, original and final load vectors, and final fields for the worst static load. |
| `density.vtu` | Continuous design including weak cells. |
| `binary.npz` | Retained mesh, original IDs, material IDs, custom laws and axes, protection, supports, loads, per-case energy densities and peak stresses, and displacement for the largest compliance. |
| `binary.vtu` | Reanalysis with full material on retained cells and no surrogate void stiffness. |
| `binary.obj` | All boundary quads of the compact mesh, including enclosed surfaces, in m. This mesh requires separate manufacturing checks. |

Per-load static compliance is stored for the initial fractional, final fractional, full envelope and binary models. The zero-based index of the largest compliance identifies the field shown in each VTU. A different load case may govern on the final binary geometry.

The cutoff first reserves protected cells, then takes as much high-density volume as possible under the cap, keeping ties together. If that cut disconnects attachments, a face-neighbor shortest-path search reserves connecting cells, pays for them from the same budget and recomputes the cutoff. Inspect `binary_bridge_ids` and the VTK `bridge` field for these additions. Unsupported debris is removed. An infeasible load path or a lost force is an error. The all-solid comparison uses the **final** set of loads. The initial and final design metrics labeled `under_initial_loads` use the first set. For a wet sleeve `binary_fsi` reruns the pressure pulse on the cut geometry. The external skin and end caps remain intact. For wing cases, `terra run cases/wing.json --design DESIGN_DIR --out NEW_DIR` recomputes the corrected mass, modes, response and fluid loading on the new structure. See the [wing guide](wing.md) before interpreting the result.

## Locate the cells carrying load

Run `terra loads runs/beam` or `terra loads runs/gust --first-step 4001 --modes`. The report gives three different locations in the undeformed mesh. Peak mean energy per volume identifies intense local deformation, total cell energy includes its volume, and the largest stress uses the maximum Gauss-point von Mises value across stored frames. The report also estimates the smallest volume fractions carrying 50% and 90% of time-averaged elastic energy by sorting cell densities. It takes a proportional part of the last cell. A time average integrates saved frames with the trapezoidal rule. If the structure is unloaded the concentration metrics are undefined.

For `bracket`, `solid-design`, `sleeve-design` and `wing-design`, `terra loads` reports the **cut solid** under every final sampled load, with equal weights. `case_elastic_J` lists the separate static energies. Compare twice their mean to `binary_compliance_J`. The compact and original cell IDs and zero-based peak stress case identify where to inspect. For older runs lacking the per-case arrays, Terra recomputes linear statics from the saved cut and metadata. Omit `--first-step` and `--modes` for a design.

For a wing evolution, compare `terra loads runs/growth/design-001` with `terra loads runs/growth/flow-001`. The former uses static responses to the previous flow loads. The latter uses the new coupled motion on the cut geometry. A `hydrofoil` run also supports the time-averaged report, using the saved homogeneous material ID.

For a reduced clamped wing, the optional mode check compares static work for each stored nodal force with a full stiffness solve. It divides $\sum_j (\phi_j^T f)^2/\omega_j^2$ by $f^T K^{-1} f$. This quantifies how well the selected modes represent those load patterns in the static energy norm. High static coverage alone cannot rule out a dynamic resonance or inaccurate local stress. A stress peak at an idealized clamp can depend strongly on mesh spacing. Use multiple operating conditions and preserve load paths before removing material.
