# A wing with fluid on both sides of its walls

[Run the example](../cases/wing-pockets.json) with a clamped 3-D NACA 0012,
external ASTRA LES and two independent pressure fields. The outside fluid
sees the deforming skin. Each enclosed fluid exchanges pressure work with
the surrounding solid at every iteration of the same physical step. A
pressure wave can load another chamber through the elastic structure.
There is no fluid passage between chambers.

For [viscous internal flow](enclosed.md), place a `lattice` specification in each chamber that should solve its own ASTRA velocity and pressure field. Viscous and acoustic chambers can coexist in a run.

The chambers on this page use [small-amplitude acoustics](cavity.md). They
resolve sound propagation, compressibility and particle velocity on
conforming 3-D fluid elements. They omit viscosity, heat transfer, bulk
circulation, sloshing and changes in the reference wall normals. Use
small motion, small pressure departures relative to bulk modulus and a
time and space resolution study for the acoustics of interest. A short
LES run can demonstrate coupling even when the rapid acoustic modes are
poorly resolved.

## Set up a sealed wing

Build [ASTRA](../README.md) and install Terra. The example requests a full
structural solve, a time step of 40 µs, 16 fluid sites per chord, a
37.5 Hz gust and three gust periods including the ramp. The foam starts
undeformed. The first chamber has +60 Pa of initial gauge pressure and the
second has −30 Pa. Releasing these loads at the start excites a transient.
For a neutral initial state set both to zero. For the same holes with no
fluid forces also set `filled` to `false` in each.

```sh
terra estimate cases/wing-pockets.json
terra run cases/wing-pockets.json --out runs/wing-pockets
terra loads runs/wing-pockets --all-steps
terra evolve cases/wing-pockets.json cases/wing-pockets-design.json \
  --source runs/wing-pockets --cycles 2 --out runs/pocket-growth
terra view runs/wing-pockets runs/pocket-growth --out runs/chambers.html
```

Each member of `pockets` specifies a box in the **original structural
mesh**, independent of the external flow grid. For example

```json
{
  "name": "front",
  "cells": [[2, 3, 2], [5, 10, 4]],
  "rho_kg_m3": 1.2,
  "sound_m_s": 343,
  "initial_Pa": 60,
  "filled": true
}
```

* The bounds are zero-based, start inclusive and stop exclusive in
  chord, span and thickness order. This chamber replaces 3 × 7 × 2 solid
  elements with fluid elements. Its walls follow the local wing profile.
* Leave at least one solid cell to every outer face and at least one
  cell between chambers. Use distinct lowercase alphanumeric names
  beginning with a letter and reserve `outer` for ASTRA.
* Density and speed of sound define the bulk modulus $B=\rho c^2$.
  Pressure starts uniform, potential starts at zero. The reference volume
  times the reference density gives the fluid mass listed separately from
  structural mass. Pressure coupling supplies the fluid inertia.
* Use a linear elastic clamped wing, `wall="sharp"` and
  `displaced_mass=false`. This keeps the outer lattice fluid out of the
  wing. Modal reduction is available. Resolve local pressure loading with
  the complete basis (`modes=0`) before assessing a smaller basis.
  Empty pockets remain holes even in the absence of filled pockets.
* During [redesign](topology.md) the optimizer reserves the outside skin,
  a one-cell shell around every chamber including edges and corners, and
  any requested ribs or spars. Chamber cells remain permanent voids in the
  structural model. The requested volume fraction uses the geometric
  envelope before subtracting chambers. The reference mass and compliance
  use the initial hollow wing. The example budget is 76% of envelope
  volume. About 68.01% is protected and 90.70% is initially solid.
* Each optimization batch uses the combined sampled load, including
  chamber reactions, as prescribed loads. The next coupled analysis
  restarts all fluids at their specified initial conditions and recomputes
  the pressure histories. The optimizer does not differentiate the
  changing flow through its iterations.

## Inspect the transfer

Every internal boundary quadrilateral has four pressure integration
points. The displacement trace $H_i$ and its transpose transfer motion
and force. With $D_i$ mapping nodal displacement to fluid volume and
$G_i$ mapping displacement to wall motion, the pressure load is
$D_i^T p_i$. In the code $G_i=H_i\otimes I_3$ and $D_i=B_i G_i$,
where `Cavity.B` is the signed area integral on the fluid side.

The accepted state carries the **sum** of the nodal forces. The first
acceleration includes the initial pressure load. A structural trial at
the last accepted load predicts the wall for the next iteration. This
keeps a stiff mode excited by a pressure jump from being extrapolated at
constant acceleration. Aitken relaxation and all three displacement,
velocity and force residual checks still apply independently at each
interface. A failed trial rolls back all regions. If enabled, a bounded
[sharp-wall retry](wing.md#repeated-changes-of-sharp-wall-classification)
fixes only the exterior ray casting for that step.

| File | What to inspect |
| --- | --- |
| `history.csv` | `CL`, `CD`, `CM` and root moment use external forces alone. `work_J` uses the total force. `outer_work_J` uses only ASTRA. Each chamber has its own pressure, swept volume, work, energy, residual ratio and conservation errors. |
| `fields.npz` | `force` is the combined structural load. `force_outer` retains the exterior contribution whenever a chamber is filled. Both use the same compact structural node order. |
| `pocket-front.npz`, `pocket-aft.npz` | Fluid nodes, cells, integrated volumes, corresponding wet quads, nodal pressure and potential, cell velocity and force on the solid. Snapshots use the same steps as the wing. |
| `pocket-<name>.vtu` | Last pressure and particle velocities on each fluid reference mesh. Overlay with `last.vtu` for the surrounding solid. |
| `restart/` | For `checkpoint_every > 0` the hashed solid archive includes chamber clocks, pressure, potential and the wall volume from the last fluid trial. This preserves the actual accepted volume even with a nonzero coupling tolerance. |

The transferred work on the solid is
$W_i = (F_i^{n+1}+F_i^n)^T (u^{n+1}-u^n)/2$.
The fluid reports the opposite wall work using its final wall iterate.
Their sum is `<name>_transfer_defect_J`. For sealed chambers,
`joint_defect_J` is the change in structural and acoustic energy plus
accumulated structural damping minus external work since the start of
the current segment. This balance includes the work supplied by the
outer flow. It does not include the energy budget of the exterior
lattice or its far-field boundaries.

## Check the implicit equations independently

```sh
python -m tools.pocket_check --steps 20 --out runs/pocket-reference.json
```

The [direct reference](studies/pocket-reference.json) has no exterior
fluid. A 6 × 6 × 4 wing with two sealed volumes has 621 free structural
translations and 63 pressure values. The chambers start at +100 and
−50 Pa and have different densities and sound speeds. One sparse
linear system advances displacement and both pressure increments
together. It shares the spatial matrices with Terra and uses its own
trapezoidal update. The matrix diagonal is normalized before pivoting to
reduce roundoff from combining N/m and m³/Pa.

| Check over 20 steps at 66.667 µs | Result |
| --- | ---: |
| Relative displacement L2 difference | 1.45 × 10⁻¹⁰ |
| Relative velocity L2 difference | 2.25 × 10⁻¹⁰ |
| Relative pressure L2 difference | 3.26 × 10⁻¹² |
| Largest scaled simultaneous equation residual | 3.62 × 10⁻¹⁴ |
| Largest joint energy error / initial energy | 4.90 × 10⁻¹³ |
| Largest single-step volume balance error | 3.80 × 10⁻²⁴ m³ |

The first two chamber means after release are 73.14 and −48.80 Pa.
The [tests](../tests/test_pockets.py) also check uniform pressure work
under dilation, zero resultant and torque, rejection and rollback,
restart equality with ASTRA active, and physical removal of material with
both interfaces intact. This verifies the discrete exchange. Experimental
validation of a pressurized flexible wing remains open.

## What changes when material moves?

This example uses the [default surface repair](manifold.md). All five
[time histories and checks](studies/closed-wing.json) cover the same
80 ms, with 2,000 accepted steps and 41 saved load fields each. The
three initial controls isolate the effects of the enclosed air and its
initial pressure. Both subsequent wings start with the same +60 and
−30 Pa pressure departures as the loaded control. Each design gets
a new fully coupled transient, starting from rest.

![Pressure and tip histories, material changes and peak stress in the two-chamber wing](figures/closed-wing.png)

| Specimen | Solid cells | Mass (g) | First dry mode (Hz) | Peak tip (mm) | Peak stress (kPa) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial pressures | 1,086 | 2.30071 | 54.374 | 1.03467 | 22.182 |
| Air at rest, zero gauge | 1,086 | 2.30071 | 54.374 | 1.03469 | 22.189 |
| Empty chambers | 1,086 | 2.30071 | 54.374 | 1.03325 | 22.159 |
| First redesign | 907 | 1.92273 | 63.928 | 0.99815 | 21.552 |
| Second redesign | 900 | 1.92354 | 63.880 | 0.99871 | 21.564 |

Each surface repair removed cells 883 through 886 relative to its
unrepaired selection. Relative to the first **physical** cut, the
second design removed eight thin cells and restored a thicker one,
cell 268. The added 78.33 mm³ outweighs the removed 52.16 mm³. Thus
the final wing is 16.39% lighter than the original but marginally heavier
than the first cut. The exterior skin and all chamber walls remain intact.

Relative to the loaded initial wing, the final peak tip displacement
fell 3.48% and the peak Gauss-point stress fell 2.79%. Cell 384 still
carried the peak. Its peak shifted from 78.80 ms to 52.88 ms. The
relative L2 change of the full tip trace was 39.8%. Static compliance
under the final updated loads was 4.83% higher than that of the full
wing under the same loads. Less mass, a smaller transient peak and
a stiffer structure are different objectives.

The maximum relative joint energy error was $6.55 \times 10^{-9}$ or
less, and the largest sampled free-node force residual was below
$1.12 \times 10^{-11}$. One step on the last design needed a
[bounded sharp-wall retry](studies/closed-wing-retry.json). An independent
strict run reproduced all 505 accepted rows before rejecting 60 trials
at step 506. The retry held the wall location for four iterations with
a final displacement mismatch of 7.07 nm. The largest bound on the
resulting work discrepancy was $9.45 \times 10^{-10}$ J. This case uses
the retry explicitly. A strict failure advances neither fluid nor solid.

Use the [section forces](sections.md) to compare the contributions to
bending from the two internal fluids, the exterior flow and each solid
layer. The default demonstration has an attached, sealed skin and
linear acoustics on the inside. The [liquid-filled pipe](bore.md) accepts pressure
waves at open ends. Neither acoustic model resolves convective mean flow.

## Coupled example with exterior flow

The following archived results use the [audit input](../cases/audit/wing-pockets-design.json).
It keeps zero-width edge contacts. See the [separate contact check](pinch.md)
and [repair procedure](manifold.md). The example at the top of this page
uses the default repair and can produce different cell IDs and histories.

The [archived histories and checks](studies/sealed-wing.json) cover three
controls followed by two physical redesigns. All five trajectories have
2,000 accepted steps over 80 ms, with identical commands to the outer
flow. The initial wing contains 1,086 structural, 42 front fluid and 24 aft
fluid elements. The chambers hold 4.923 and 2.690 cm³ respectively. With
the chosen reference density their total fluid mass is about 9.14 mg.

![Chamber positions, material changes, pressures, displacement and stress for a three-fluid wing](figures/sealed-wing.png)

| Run | Structural cells | Solid mass (g) | First dry mode (Hz) | Peak tip motion (mm) | Peak stress (kPa) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both chambers empty | 1,086 | 2.3007 | 54.37 | 1.03325 | 22.159 |
| Air starting at zero gauge pressure | 1,086 | 2.3007 | 54.37 | 1.03469 | 22.189 |
| Air starting at +60 and −30 Pa | 1,086 | 2.3007 | 54.37 | 1.03467 | 22.182 |
| First cut, same initial pressures | 911 | 1.9257 | 63.94 | 0.99789 | 21.548 |
| Second cut, same initial pressures | 904 | 1.9266 | 63.89 | 0.99840 | 21.559 |

The time histories answer three different questions.

1. **Do the chamber pressures respond to the external flow?** With
   initially neutral air, the peak volume-mean pressures reach 247.18 and
   154.15 Pa. Against the otherwise identical empty wing, the change in
   the tip history is 0.20% in relative L2, with a maximum difference of
   2.75 µm. The corresponding difference in the history of the highest
   stress is 9.08%. Much of this difference occurs during startup.
2. **What does the initial pressure change?** Relative to neutral air,
   the maximum tip difference is only 34.7 nm. Initial pressure changes
   the mean pressure histories by 31% and 33% in relative L2 and the
   stress history by 1.88%. Neither the tip peak nor the stress peak
   alone captures those differences.
3. **What survives the redesign?** The first cut removes 175 cells. The
   second restores original cell 268 at zero-based index (2, 12, 4) and
   removes two four-layer stacks near the trailing edge. The restored
   cell has more volume than those eight thin cells combined, so the
   second design is slightly heavier. Its missing cells had carried
   2.09% of the initial elastic energy averaged over the 41 sampled load
   states. Every wet wall, clamp and enclosed volume remains intact.

Relative to the pressurized initial wing the final mass is **16.26% lower**,
the tip peak is 3.51% lower and peak stress is 2.81% lower. Both designs
increase static compliance under their respective updated loads by about
4.7% compared with the uncut hollow wing. Compared with the first cut,
the second lowers compliance very slightly while increasing peak stress.
The new dry frequencies shift the timing of the response. Comparing the
final and initial tip histories at the same instants gives a 39.9%
relative L2 difference despite a small change of peak value. Recheck the
gust duration, flow and structural meshes, transient and load cases before
interpreting this as a design improvement.

Across the five runs, every step converged in at most five iterations.
No bounded wall retry occurred. The maximum joint energy error relative
to the largest stored energy or accumulated exterior work was below
6.49 × 10⁻⁹. The largest absolute value of
$(\bar p-\bar p_0)/B+\Delta V/V$ was 1.14 × 10⁻¹⁷. Reconstructing every
sampled force from the pressure traces, then adding the ASTRA load and
checking the equations on free structural nodes, gave an equilibrium
residual below 1.12 × 10⁻¹¹ relative to the norm of the applied loads.

[Section forces](sections.md) separate the exterior and interior contributions to bending and show how much moment each layer carries at the root.

## Rebuild or replot the five-run study

Use the last command to regenerate the figure from the archived
default study. To reproduce the older control, substitute
[the audit input](../cases/audit/wing-pockets-design.json) for
the design file and `sealed-wing.json` for `closed-wing.json`. For new computations, the input generator includes
short timing pilots. Use the same build for the three controls and
both redesigns.

```sh
python -m tools.pocket_study --generate --out runs/pocket-inputs
for id in loaded passive empty
do
  terra run "runs/pocket-inputs/pockets-$id.json" --out "runs/pockets-$id" || break
done
terra evolve cases/wing-pockets.json cases/wing-pockets-design.json --cycles 2 \
  --source runs/pockets-loaded --out runs/pocket-growth
terra view --section-forces runs/pockets-loaded runs/pocket-growth runs/pockets-passive \
  runs/pockets-empty --out runs/chambers.html
python -m tools.pocket_study --runs runs --growth runs/pocket-growth --out runs/study.json
python -m tools.pocket_plot docs/studies/closed-wing.json --out runs/closed-wing.png
```

## Air left in an optimized interior

`terra fill` identifies each face-connected group of empty elements in a
physical cut after subtracting the declared chambers. It leaves explicit
`filled: false` regions dry. It writes a **new, shape-specific wing JSON**
with an independent acoustic pressure and potential in every extra void.
For example, with the completed cut from [the repair study](sealed-repair.md)

```sh
terra fill runs/automatic/case.json --design runs/repair \
  --rho 1.2 --sound 343 --pressure 0 --out runs/filled.json
terra estimate runs/filled.json
terra run runs/filled.json --design runs/repair --out runs/filled
terra view runs/filled --section-forces --out runs/filled.html
```

Use the original physical wing input for the first argument, and the cut
directory containing `binary.npz` for `--design`. `--rho` is in kg/m³,
`--sound` in m/s and `--pressure` is initial gauge pressure in Pa. These
values are the defaults. Check the gas, equilibrium and operating conditions
for the application. A cut with no unassigned space is rejected. The case
covers the entire complement of the solid, so it can also reconstruct that
mesh without `--design`. Keeping the argument records the cut file digest.

Each new chamber is named `gas` followed by its lowest original cell ID.
`cell_ids` lists the original, strictly increasing element numbers, with
thickness varying fastest. `cells` gives their exact half-open bounding box.
Only listed cells contain fluid. Nonrectangular regions may have overlapping
bounding boxes provided a full layer of solid separates them. Edge or point
connections, non-manifold boundaries and loss of a wall are rejected.
The archive records the selection, pressure, potential, velocity, wet faces
and solid nodal forces for each region. The [acoustic model](cavity.md)
uses reference geometry, small motions and inviscid linear compression.
It omits leakage, diffusion, heat transfer and viscous losses. Time-step
convergence still matters when walls excite short wavelengths.

The [eight-region example](sealed-feedback.md) uses this workflow to check a mass-limited repair with five new enclosed volumes. Its highest stress shifts to a different cell when the gas presses on the new walls.

Run `fill` again on the **original** input for every new cut. A filled case
protects the new chamber walls during design. The older dry cut's design
mask only protected its original walls. Audit the filled flow itself when
checking equilibrium. Pairing its new walls with that earlier design mask
would misrepresent which cells were protected during optimization.
