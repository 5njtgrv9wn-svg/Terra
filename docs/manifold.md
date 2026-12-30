# Keeping the cut connected without edge contacts

Two bricks can be in the same load-bearing part yet meet on a single
edge somewhere else. If they share both edge nodes in the finite element
model, the common displacement transmits force through a zero-width
contact. Inspect the [split-node experiment](pinch.md) for the effect on
stress, compliance and vibration. A closed volume exported from such a cut
can have four surface faces meeting on one edge.

## Controls

| `design.boundary` | Behaviour after density thresholding and support checks |
| --- | --- |
| `"repair"` (default) | Find a nearby admissible cut under the prescribed volume limit. Reassemble and solve on the new physical mesh. |
| `"require"` | Stop if the selected cut has a singular edge or vertex. |
| `"audit"` | Keep the selected cut and report singular contacts. Use the [historical inputs](../cases/audit/bracket.json) for comparisons with the original design studies. |

A high-level design stores `binary_surface` in `summary.json`. Inspect
`before` and `after` for singular edges and point contacts in original
node numbering. The repair records the original cell IDs added and
removed relative to the supported threshold cut. In contrast,
`binary_change_from_seed` compares two physical designs from successive
simulations. The [viewer](viewer.md) checks the boundary against the
reported result before display. For older archives it recomputes the check.
An audit-only OBJ with singular contacts includes a warning comment.

Use the low-level calls below to inspect an explicit selection. The
original `Topology.cut` and `Topology.binary` methods preserve the requested
selection after pruning unsupported components. A simple density threshold
can exceed the volume cap even if its surface is closed. In that case
`project` removes material under `repair` or raises an error under `require`.
Supply a protected attachment when a repair is needed. The read-only
`audit` policy checks the boundary alone and leaves the volume unchanged.

```python
from terra.manifold import inspect, project

cut = opt.binary(threshold=0.5)
print(inspect(opt.base.cells[cut.cells]))
cut, changes = project(opt, cut)
force = cut.restrict(original_load)
u = cut.solid.static(force)
```

## Reusing a wing cut

Before a wing run, dry screen or vortex calculation uses `--design`,
Terra reconstructs the retained cells from the original logical mesh.
The integer node and cell IDs in `binary.npz` must be strictly increasing.
The compact connectivity and coordinates must agree exactly. A new
incidence is allowed when the coordinates match the original incidence
in `metadata.json`. The target case supplies the material and supports.

The outer skin, declared spars and ribs, and every chamber wall must
remain intact. Empty chambers still require the same voids and walls.
Every retained cell must connect to the skin by whole faces. Even four
separate corner attachments can constrain an isolated cell enough to
produce plausible frequencies while transmitting loads through points.
The [import tests](../tests/test_wing_cut.py) reproduce this case.

A geometry-only folder can contain just `binary.npz`. Keep the design
folder together to preserve the additional checks. If present,
`status.json` must indicate completion and `case.json` must describe a
`wing-design`. Terra checks the declared volume limit using physical
cell volumes over the full envelope, including permanent voids in the
denominator. It also checks protected and void masks in `evolution.npz`
when available. Missing design constraints cannot be inferred from
geometry alone.

Import never changes the saved cells. The default, `require` and
`repair` all reject a singular boundary at this stage. For a historical
comparison, use an [audit design](../cases/audit/wing-harmonic-design.json).
For a design saved before this option existed, copy the folder and set
`"boundary": "audit"` inside the copy's `design` object in `case.json`.
Leave the original and the binary file unchanged. A face-connected cut
with singular edges or vertices then emits a warning. **No policy admits
a disconnected body.** Use a newly repaired design for physical studies.

## Checks and repair

For a conforming, consistently oriented Hex8 envelope, cancel all shared
faces. Every remaining oriented edge must occur twice with opposite
directions. At each boundary point, walk the incident faces using their
shared edges. They must form a single ring. Two otherwise valid surface
sheets touching at one point fail the ring test even when all their edges
pass. The [independent check](../tests/test_manifold.py) builds a separate
face adjacency graph at each vertex for all 255 nonempty occupancy
patterns of a 2 × 2 × 2 block. A sealed cavity is allowed.

Let $b_e$ denote the initial physical cut, $x_e$ the new Boolean choice,
$V_e$ the cell volume and $d_e$ the last fractional density. The solver
minimizes the following weighted cost of changes.

$$
\sum_{b_e=1} V_e(0.25+d_e)(1-x_e)
+\sum_{b_e=0} V_e(1.25-d_e)x_e.
$$

Both weights are positive. It costs more to remove a dense cell and to
add one selected against a low density. The 0.25 floor is a numerical
design choice. The cost does not evaluate compliance or stress. Each
solution must respect the original physical volume cap, protected cells,
mandatory support paths and permanent voids.

At a failing edge or vertex let $S$ be all incident envelope cells and
$a$ the current binary design. No cell outside $S$ can repair that
contact. Add the valid inequality

$$
\sum_{e\in S,\ a_e=1} (1-x_e)+\sum_{e\in S,\ a_e=0}x_e \ge 1 .
$$

For any face-connected component separated from the protected anchor,
keeping even one of its elements requires adding a neighbour across its
boundary. Add that constraint and repeat the mixed-integer solve with
SciPy and HiGHS. The [implementation](../terra/manifold.py) rechecks every
candidate, including support and volume. Infeasibility or exhausting the
iteration limit stops the design. A successful result is a topological
check on the indexed mesh. It cannot establish minimum thickness, tool
access, fatigue life, self-contact during motion or the absence of
geometric overlaps in an arbitrary user mesh.

## Clamped bracket

The three-load [example](../cases/bracket.json) uses 50 density updates
and a 35% volume cap. The initial 400 elements have four singular edges.
One binary solve removes cells 830, 837, 842 and 849. The remaining 396
take 34.375% of the volume and weigh 1.0692 kg. Mean compliance rises from
21.147 to 21.931 mJ. Removing the original contacts has a measurable cost.

The [reported maximum displacement](studies/bracket.json) is 63.035 µm
at original node 1580 in load case 1, indexed from zero. This is the
largest nodal norm across all three loads. The single field shown in the
VTU file comes from the highest-compliance load, case 0, whose largest
displacement is only 38.437 µm. The two numbers appear separately as
`binary_max_displacement_m` and `binary_field_max_displacement_m`.

```sh
terra run cases/bracket.json --out runs/bracket-safe
terra view runs/bracket-safe --out runs/bracket-safe.html
```

## Wing with movable internal supports

The first two [harmonic cuts](vibration-design.md) already pass the
boundary test. Starting with the second cut and its computed fluid loads,
repeat the 20 updates of the third design. The [repaired harmonic
cut](studies/manifold-harmonic.json) adds cell 525 and removes 530
relative to its threshold mask. Four singular edges disappear. Relative
to the previous coupled design the net change is instead the addition
of cells 548 and 549 and the removal of 524 and 530.

The [stress search](stress-design.md) now admits only exchanges with
regular boundaries. It checks donors in increasing order of late
energy density until it finds a connected, regular exchange. This keeps
the number of bricks at each chord station and through-thickness layer
unchanged throughout the search.

![Where the four posts move and how the stress under the original loads changes](figures/manifold-screen.png)

Under the same 81 recorded sets of forces the search evaluates 24 candidate
exchanges and accepts four. Sixteen cells move, with four cells per post.
The peak over those loads falls from 124.844 to 19.440 kPa. The mass
remains 1.72223 g. At 37.5 Hz the predicted harmonic tip amplitude rises
from 0.37676 to 0.39089 mm. The [report](studies/manifold-screen.json)
includes the computed response to the original loads and independent
linear solves. These tests hold loads fixed. Recover the response to a
moving wall by rerunning the coupled flow on both cuts.

```sh
# After the first two cycles in the harmonic design study
terra run cases/wing-harmonic-design.json \
  --source runs/web-harmonic-design/flow-002 \
  --seed runs/web-harmonic-design/design-002 --out runs/manifold-harmonic
# The two extra checks use histories from the earlier three-cycle comparison.
python -m tools.stress_design --case cases/wing-stress.json \
  --source runs/wing-sharp --seed runs/manifold-harmonic \
  --check runs/web-harmonic-design/flow-003 --check runs/web-braced-design/flow-003 \
  --out runs/manifold-stress --report runs/manifold-screen.json \
  --figure runs/manifold-screen.png
terra view runs/manifold-harmonic runs/manifold-stress --out runs/manifold.html
```

To prepare full-space, coupled histories on the same two flow grids,
use the [strict run, recovery and all-step monitoring protocol](replay.md).
Use the design IDs `clean-harmonic` and `clean-stress` throughout.

```sh
python -m tools.wing_replay --levels 16 24 --modes 0 \
  --designs clean-harmonic clean-stress --out runs/clean-inputs
```

To reproduce the two **meshes** alone in seconds, use the
[reconstruction and stability comparison](design-stability.md).
It also compares the same cuts clamped, mounted on the original
springs and mounted with the original mass and inertia restored.

## Does the result survive feedback from the flow?

Yes for the stress ranking, at a cost in vibration. We put each cut back
in the 37.5 Hz gust with an independently evolving sharp wall, solving
all free structural degrees of freedom. **A** is the repaired vibration
cut and **B** moves four internal posts to limit stress. Each weighs
1.72223 g. With 24 fluid cells per chord, B reduces the largest equivalent
stress by **85.0%** and increases the late harmonic tip amplitude by
**4.58%** relative to A. The peak is during startup in both runs.

| Cells per chord | Wing | Late tip (mm) | Peak over 81 frames (kPa) | All steps (kPa) | Peak time (ms) | Parent cell (i, j, k) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 16 | A | 0.35676 | 123.958 | 124.949 | 29.52 | 0, 17, 0 |
| 16 | B | 0.37338 | 19.409 | 19.725 | 53.76 | 4, 0, 0 |
| 24 | A | 0.31571 | 124.963 | 126.567 | 30.19 | 0, 17, 5 |
| 24 | B | 0.33016 | 18.906 | 18.942 | 31.57 | 11, 9, 5 |

![Load paths, maximum stress and peak times of repaired wings on the finer fluid grid](figures/manifold-24.png)

Compare [the coarser grid](figures/manifold-16.png). The hot spot in B
changes location. The tip amplitudes change by about 12% as the grid and
time step change together. Even at 24 cells per chord, peak density
perturbations reach roughly 10%. These calculations test the design
decision in this model. Local failure loads and a converged flutter
margin require separate evidence.

The [coupled histories audit](studies/manifold-replay.json) records
two strict completions at 16 cells per chord. Each finer run used three
bounded sharp-wall retries. The first 1,919 and 2,328 steps respectively
were checked against the strict attempts. The [stress audit](studies/manifold-envelope.json)
compares all 40,000 accepted steps, 324 saved frames and six retry
records with and without the monitor. The peak relative difference
between element-integrated and stiffness-based energies was below
3.1 × 10⁻¹⁰.

Run the commands printed by each generator before its audit. Keep the
failed strict directories when retries are needed. To replot only, use
the final loop with the archived data.

```sh
python -m tools.wing_replay --retries --runs runs --levels 16 24 --modes 0 \
  --designs clean-harmonic clean-stress --out runs/clean-retries
python -m tools.wing_replay --audit runs --levels 16 24 --modes 0 \
  --designs clean-harmonic clean-stress --retries --out runs/clean-replay.json
python -m tools.envelope_audit --runs runs --levels 16 24 \
  --designs clean-harmonic clean-stress --generate --out runs/clean-envelope-inputs
python -m tools.envelope_audit --runs runs --levels 16 24 \
  --designs clean-harmonic clean-stress --out runs/clean-envelope.json
for n in 16 24; do
  python -m tools.envelope_plot docs/studies/manifold-envelope.json --level "$n" \
    --out "runs/manifold-$n.png"
done
```
