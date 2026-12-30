# Redistributing material in a loaded structure

A design step solves the solid under one or more loads, identifies where incremental stiffness matters most and moves material within a budget. The design envelope is a conforming hexahedral mesh. Cells can lose or regain material unless marked permanently solid or void. Preserve the supports, load attachments and each wetted skin if the next coupled simulation will reuse the surface maps.

To change the exterior and the internal chamber geometry as well, use the [coupled thickness update](reshape.md). This separate method rebuilds the surface maps at each change and keeps the dry structural mass fixed.

Choose one constraint in `design`. This page uses `volume_fraction`. For a dry structural mass limit, replace it with `mass_fraction` or `mass_limit_kg`. The [mass budget and worked composite wing](mass-budget.md) show how densities change the update, the physical cut and the interpretation of the result.

![Evolution of a clamped bracket over 50 design updates and reanalysis of the final binary mesh](figures/design.png)

Run the [bracket](../cases/bracket.json) to reproduce this example. The three load cases share one material distribution. The preview hides cells below a display threshold. The final calculation removes all unselected elements and solves with the remaining solid. [Compare the measured response](measured-design.md).

For a periodic load, see [designing for a vibration frequency](vibration-design.md). That objective uses the same budget and skin protection with a different gradient and an explicit test of the harmonic response.

New design cases check every edge and corner before the compact model is solved. The default `"boundary": "repair"` selects the least costly changes needed to get a closed manifold boundary within the same budget. Inspect `binary_surface` for the full edit list. The [procedure and measured differences](manifold.md) cover both a bracket and an elastic wing. The [split-node study](pinch.md) quantifies the error from keeping singular contacts in historical examples.

## Run a sequence of wing designs

```sh
terra evolve cases/wing.json cases/wing-design.json --cycles 2 --out runs/growth
terra view runs/growth --out runs/growth.html
```

Each numbered design uses the previous flow's saved endpoint loads. The first solve runs on the full wing. Pass `--source runs/gust` to reuse a completed, uninterrupted full-geometry solve of the same case instead. Each batch updates the fractional material distribution for `design.iterations` steps. The next batch starts from those fractions across the original envelope, so a previously deleted cell can grow back. The physical flow and structural motion start over from rest at the beginning of each history. The external geometry, materials, inlet, time step, sampling and horizon stay fixed. The clamped root and every exposed cell are protected. The code rejects a design that loses a load or a wetted patch.

For a clamped three-dimensional wing, `--min-separation` and `--screen-pressure-pa` enable a [clearance check](panel-audit.md#screen-each-physical-cut-before-a-coupled-solve) before each new flow solve. This check includes startup loads even if the design objective uses later samples only.

The top-level `history.csv` separates three comparisons.

- Compare `prior_under_prior_loads_J` with `new_under_prior_loads_J` to hold the previous samples fixed while changing the physical mesh. The first cycle reduces mass relative to the full envelope. Later cycles compare different binary designs with the same fractional budget.
- Compare `new_under_updated_loads_J` with `full_under_updated_loads_J` for the **new** history. These columns always use the linear tangent at zero motion. The mean gives equal weight to each selected frame. Compliance is the force dotted with displacement in joules. It is twice the strain energy in a linear static solution.
- Compare `peak_tip_m` and `peak_stress_Pa` from fresh time histories. The tip maximum uses every accepted step. The stress maximum uses every accepted step with `track_extrema` enabled and just the saved frames otherwise. Compare `stress_samples` and `snapshot_peak_stress_Pa` to check the sampling. Compare `load_change_relative`, a relative Euclidean norm using the same sampled times and original nodal numbering. A stiff design for frozen loads can vibrate more once the frequencies and actual loads change.

`removed` and `regrown` count changes in the actual binary mesh since the previous simulation. They differ from the density changes within an optimization batch. The command runs the requested number of cycles. An unchanged cut on the last cycle alone cannot establish convergence of the design. Each nested directory is a standalone input or solution for the normal `run`, `loads`, `response` and `view` commands as applicable. To replay the complete calculation in a new directory use `terra run runs/growth/case.json --out runs/replay`.

### Keep a startup peak in the design loads

A delayed sampling window can exclude the instant of maximum stress.
For a clamped wing use `"track_extrema": true` in the flow case.
Set `"include_global_peak": true` in the `wing-design` case, alongside
`first_step`. The [three-spar example](../cases/wing-global-peak.json)
uses this option with [two enclosed flows](enclosed.md#repeat-the-comparisons).

```sh
terra run cases/wing-global-peak.json --source runs/volume-impulse-long \
    --out runs/event-cut
terra loads runs/event-cut
```

The design uses every selected snapshot from `first_step` onward,
plus the single accepted state at the maximum von Mises stress
**over the whole source segment**, even if it was earlier. This is
the simultaneous equilibrium load on all nodes from all regions.
The maximum need not coincide with the largest resultant force.
Loads at individual cells' peak times cannot be assembled into a
simultaneous physical state.

Each distinct step carries equal weight. A peak already selected as
a snapshot receives no extra weight. Turning this on adds a load case
to mean compliance and its diagnostics. It does not impose a stress
constraint. If you select a harmonic objective, its frequency fit
continues to use the original time samples. Check the transient
stress and the resulting vibration in the next coupled run.

The [clearance screen](panel-audit.md) and [support search](brace.md)
also check this state. The static force is the accepted endpoint load
even when the fluid exchanges an interval impulse. In a coupled design
sequence the peak time is identified again after each fresh solve.
`load_change_relative` compares the common regular snapshots only,
and is undefined when those prior loads all vanish. `steps` in the
design metadata lists the actual static load cases. `snapshot_steps`
lists the regular samples and `global_peak` gives the event, inclusion
status, weight and file hashes. The [audit](../tools/evolution_audit.py)
checks the full and compact force arrays against the previous run.
For a restart, each segment has a separate maximum.

In a [matched three-flow comparison](peak-design.md), including one early load changed 47 cells, lowered peak stress by 43.66% and increased tip motion by 10.87% relative to the cut based on later loads.

## Run a cantilever example

```python
import numpy as np
from terra.mesh import block
from terra.solid import Material, Solid
from terra.topology import Topology

mesh = block((0.5, 0.05, 0.2), (20, 2, 8))
mat = Material.isotropic(E=70e9, nu=0.3, density=2700.0)
base = Solid(mesh.points, mesh.cells, mat, mesh.nodes("x-"))
end = mesh.nodes("x+")
# Retain the loading pad, clamp and two thin faces between them.
attachments = np.isin(mesh.cells, mesh.nodes("x-", "x+", "z-", "z+")).any(axis=1)
loads = np.zeros((2,) + mesh.points.shape)
loads[0, end, 2] = -250.0 / len(end)
loads[1, end, 1] = 100.0 / len(end)
opt = Topology(base, volume_fraction=0.45, filter_radius=0.04, solid=attachments)

for _ in range(35):
    record = opt.step(loads, weights=[0.75, 0.25])
    print(record["iteration"], record["compliance"], record["max_change"])
    if record["max_change"] < 0.01:
        break
print(opt.evaluate(loads, weights=[0.75, 0.25]))
np.save("density.npy", opt.density)
```

`iteration` is the zero-based index of the design that was just solved. `compliance`, `load_compliances`, `volume_fraction` and `mass` refer to that design. `added_volume` and `removed_volume` in m³, `max_change` and `next_volume_fraction` describe the update. `evaluate` solves the current design without changing it. `density` contains the current physical volume fractions in the original cell order. To resume with the same geometry, cell order, masks and metric settings, pass `initial_density=np.load("density.npy")` to `Topology` or call `opt.seed(array)`. Both preserve each feasible fraction and restart the iteration index at zero. A scalar seed applies only to active cells. A seed above the volume budget or in conflict with the protected cells is rejected.

## From applied forces to a design update

Let $x_e$ be the fraction of the full material assigned to cell $e$ and $V_e$ its volume. Set the objective and constraint as

$$
J(x) = \sum_i w_i f_i^T u_i,\qquad K(x)u_i=f_i,\qquad
\sum_e V_e x_e \le f_V \sum_e V_e.
$$

Each $f_i$ is a separate nodal load case in N. For simultaneous external and internal loads, sum their signed nodal forces before solving. Use separate cases for distinct operating conditions or snapshots. Weights are nonnegative and default to one per case, without any automatic normalization. A compliance term in J is twice the elastic energy at static equilibrium. Loads applied directly to a fixed component do no virtual work. A volume limit includes protected solid. With different material densities it need not imply a particular mass limit.

Terra uses solid isotropic material with penalization (SIMP) scaling on each cell's given elastic law, which can itself be orthotropic. With floor $\varepsilon$ and exponent $p$,

$$
K_e(x)=[\varepsilon+(1-\varepsilon)x_e^p]K_e^0,\qquad
M_e(x)=[\varepsilon+(1-\varepsilon)x_e]M_e^0.
$$

The defaults are $p=3$ and $\varepsilon=10^{-6}$. A small positive floor keeps the continuous model solvable. `model()` returns this interpolated `Solid`. `report["mass"]` excludes the surrogate inertia at zero density. `model().mass` includes it. The floor represents a numerical approximation. Weakly connected regions can exhibit artificial low frequencies, so check the actual cut geometry before drawing a vibration conclusion.

`gradient(loads, weights)` provides the unfiltered derivative with loads fixed, including the formal derivative for protected cells. Only active cells can change. The derivative is

$$
\frac{\partial J}{\partial x_e}
= -p(1-\varepsilon)x_e^{p-1}\sum_i w_i u_{ie}^T K_e^0 u_{ie}.
$$

The update follows a sensitivity-filtered optimality criteria method. See [Sigmund's formulation](https://www.topopt.mek.dtu.dk/-/media/cd7b0a7306234f22ac1bc710b5c7dcf4.pdf), [Andreassen et al. on filtering](https://www.topopt.mek.dtu.dk/apps-and-software/efficient-topology-optimization-in-matlab) and [Liu and Tovar on three-dimensional design](https://doi.org/10.1007/s00158-014-1107-x).

1. Compute the cell quadratic forms at the current design. For the update only, evaluate the prefactor at $s_e=\max(x_e,0.001)$. This small probe lets the optimizer reconsider a zero fraction when the load changes. The actual equilibrium and the public `gradient` use the given design.
2. Divide the positive benefit by cell volume. Average neighboring benefits after multiplication by $s_j$, then divide by $s_e$. Weights are proportional to $V_j\max(0,1-d_{ej}/r)$ for active neighbors only. Distances use the mean of the eight corner coordinates of each cell. Filter radius $r$ is in metres. A very small radius gives a local update and may permit mesh-scale patterns. The Euclidean filter may couple nearby parts across an empty gap.
3. Multiply $s_e$ by the square root of filtered benefit over a common multiplier. Clip each result to $[0,1]$ and a per-step change of at most `move`. Bisection finds the multiplier for the available volume. When all useful additions are move-limited, some budget can remain unused. An update that requires redistribution with no positive active sensitivity raises an error.

The probe and filter modify the search direction. They do not guarantee monotonic improvement or a global optimum. Track compliance on the same loading, connectivity, mesh sensitivity and changes to the actual cut shape.

## Reanalyse the solid with real openings

```python
cut = opt.binary(threshold=0.5)
compact_forces = cut.restrict(loads)
for f in compact_forces:
    u = cut.solid.static(f)
    print("Binary compliance, J", (f * u).sum())
    print("Tip motion, m", cut.expand(u)[end].mean(axis=0))
print("Retained volume, m³", cut.solid.volumes.sum())
print("Removed unsupported cells", cut.dropped)
```

`binary` retains full material in cells at or above the threshold. It removes unsupported fragments, treating a shared face as a connection and requiring constraints that suppress all six rigid motions per retained component. Edge-only or corner-only contact cannot hold an otherwise free part. It raises if a protected region loses support, if no supported cells remain, or if the mesh is non-manifold at a face. `cut.restrict` refuses to discard any nonzero force on a removed node. A failed connectivity check is important information about the design. A lower threshold, a wider protected load attachment or a revised optimization problem may be needed.

`cut.cells` and `cut.nodes` map the compact mesh back to the original indices. `cut.expand` pads removed nodes with zeros for plotting. Those zeros do not represent calculated displacements. `cut.solid` uses the original material tensors and densities on the retained cells, with no surrogate stiffness in the removed regions. Check compliance, peak stresses, modal frequencies and the actual retained volume. Thresholding can change the volume fraction and need not preserve the specified budget. The discretization assumes a common displacement at any coincident retained node. Inspect point and edge contacts even between otherwise supported parts.

In this example the stopping criterion is met after 13 updates. The continuous design has a 45% volume fraction and weighted compliance of 0.00919 J. The cut at 0.5 retains only 32.5% of the envelope. Its two load cases give a weighted compliance of 0.05335 J, about 5.8 times the continuous value. No unsupported cells were dropped. Connectivity alone does not guarantee a stiff load path.

For a custom selection, `face_graph(base.cells)` in `terra.topology` gives the symmetric unit-weight adjacency matrix of cells sharing complete faces. `opt.cut(kept)` accepts a Boolean mask over the original cells. It rejects any selection that omits protected solid or includes permanent void. A custom mask receives the same component checks as `binary`. These low-level methods retain the requested cells. Call `from terra.manifold import project` and then `cut, report = project(opt, cut)` to repair an explicit cut before its final solve. For a read-only check use `boundary="audit"`.

See [Connecting retained attachments](#connecting-retained-attachments) for the case runner's volume-limited selection.

## Design checks

`python -m pytest tests/test_topology.py` compares gradients against centred finite differences for two loads on a nonuniform two-material bar. It also swaps the load between two independent bars, checking that material regrows from zero on each bar in turn. An eight-layer cantilever in pure bending gives an analytical check on the first redistribution. With an initially uniform material, the unfiltered optimality update makes each layer's volume fraction proportional to the square root of its integral of $z^2$ about the neutral plane.

The 80-cell cantilever with a protected opening illustrates the risk of direct thresholding. Fifteen updates kept the volume fraction at 0.50 and cut compliance by 36.2%. Near the support, material moved from the neutral region toward the outer fibres. The active densities spanned only about 0.20–0.65. A cut at 0.50 disconnected the end attachment, which `binary` correctly refused. The checks on this case therefore test load redistribution and loss of connectivity. The separate eight-layer analytical case checks sharp through-thickness variation.

## Check material restoration after a load change

Run this small [three-arm check](../tools/restoration.py) from the source tree with a fresh output directory.

```sh
python -m tools.restoration runs/restoration
terra loads runs/restoration/design-2
terra view runs/restoration/design-2 --out runs/restoration/switch.html
```

The example builds a single conforming support directly from integer coordinates and shuffles both node and cell numbering. A fully fixed root plate carries three parallel arms. Each arm is $5h$ long with a rectangular cross-section $A=2h^2$, where $h=0.01$ m. A manufactured isotropic law uses $E=70$ GPa and zero Poisson ratio so uniform axial traction gives exact uniaxial stress even at the clamp. The plate, first arm segments and all three tip pads account for 22 protected cells. The volume cap is 37 of 40 equal cells. The filter radius is $h/2$, so this check isolates local updates.

For each six-update design, one outer arm carries a load and the other stays idle. First load the low-y arm, then the high-y arm, then return to the low-y arm. Each switch seeds the full original mesh with the previous fractional solution. The centre arm provides a second independent load path.

| Independent load | Active outer arm | Centre arm | Full-material compliance | Largest stress |
| --- | ---: | ---: | ---: | ---: |
| 0 | +120 N | 0 N | 51.42857 µJ | 0.600 MPa |
| 1 | −95 N | +100 N | 67.94643 µJ | 0.500 MPa |

The reference compliance sums $F_a^2 L/(EA)$ over the loaded arms $a$. The starting fractional design has two full segments and three segments with fraction $x_a$ per arm. Replace $L$ by $h[2+3/(\varepsilon+(1-\varepsilon)x_a^3)]$ for that comparison, with $\varepsilon=0.001$. Initially $x_a=15/18$. At each switch the newly loaded arm starts at zero and the centre arm starts at one. The floor keeps the fractional problem solvable. The large initial compliance of a surrogate void has no physical interpretation.

All three cut solutions reproduce the table and mean stored energy of 29.84375 µJ. Each load change restores six fractional cells from zero to one. Three cells on each idle arm were already present as a bridge to the reserved tip, so each new physical cut adds three cells and removes three others, exchanging 3 cm³ each way. The final switch restores the original cut. The maximum stress occurs in case 0 while the maximum compliance occurs in case 1.

The [tests](../tests/test_restoration.py) verify the energy concentration, original IDs, material, constraints, replay and protection mask. In `summary.json`, `regrown_cells` counts cells whose fraction falls below 0.2 and later exceeds 0.5 within the batch, including its starting field. When a seed includes a physical cut, `binary_change_from_seed` lists the actual added and removed envelope cell IDs and their volumes. The top-level `added_m3` and `removed_m3` instead accumulate all fractional moves across updates.

## Updating loads between simulations

For an evolving FSI design, keep the design mesh and the surfaces that receive loads in a common reference frame. After each coupled simulation, collect **total** nodal loads from accepted time stations in the original order. Feed one or several representative loads to `step`. Rebuild the structural model, modal basis and coupled initial conditions for the next simulation. Recompute the flow at the changed design. If a wetted shape changes, regenerate the interface, its area weights and the fluid geometry. A compact binary model has a new node order, so its loads must be expanded before use on the original mesh.

Terra checks the original node and cell IDs, element connectivity, skin, pocket walls and face connectivity before lifting a compact wing load. In `fields.npz` each frame must supply a finite three-component force at **each** compact node. Duplicate and out-of-order steps are rejected. Solver histories must also match the snapshot schedule of the accepted steps, including after a restart. An older cut with edge-only contact may supply historical loads for repair and issues a warning. Check the new connected geometry independently before running it.

Static comparisons use the discrete end-equilibrium force at each selected step. For a wall that delivers an impulse this includes impulse divided by the physical step duration. See [which force drives the vibration design](vibration-design.md#timing-of-the-projected-force) when several regions have different time conventions.

This is a sequence of frozen-load static compliance updates. The derivative omits changes in the fluid loads, inertia and damping with respect to design. It supplies no constraint on flutter speed, fatigue life, buckling or manufacturability. Use the [structural field diagnostics](solid.md) and repeat the coupled assessment on candidate geometries.

## Connecting retained attachments

The [case runner](../terra/design.py) first reserves the protected regions and retains as many whole density groups as fit the remaining volume budget. It checks connectivity before calling `cut(kept)`.

A scalar cutoff meeting the volume cap can separate a loading pad from its support. The higher-level case runner uses a second, explicit selection in this situation. It starts at the largest protected component and repeatedly connects it to the nearest other required component in the face graph. The cost of entering a cell is its relative volume times $0.03+(1-x_e)^2$. The small floor limits detours in nearly full material. Permanent void cannot be traversed. The runner reserves each connecting cell at full volume and refills the remaining allowance in descending density order, preserving ties. It fails if no path exists or the reserved material exceeds the budget. This is a connectivity heuristic. It can break geometric symmetry and it offers no minimum feature-size or strength guarantee.

Inspect `binary_volume_fraction` and `binary_bridge_ids` in the summary for the retained volume fraction and original indices of the reserved path. The cut VTU marks those cells with `bridge`. `binary_cutoff` applies only to remaining unprotected, nonreserved cells. The continuous density fields and their objective history are untouched. A fresh physical stiffness solve on the retained cells quantifies any cost of the selection.
