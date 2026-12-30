# Inspect a changing structure

`terra view` turns one or more completed runs into a standalone HTML file. Open the file in a modern browser. It embeds the numerical display data and needs no server. Choose a new destination for each export.

## Follow a load path

The [three-arm check](topology.md#check-material-restoration-after-a-load-change) takes only small, static solid solves. It switches the loading from one outer arm to the other and back.

```sh
python -m tools.restoration runs/restoration
terra view runs/restoration --out runs/restoration.html
```

1. Select `design-2`. The **Material changes** view shows three restored cells in green and three removed cells in orange. The other 34 retained cells appear in muted blue. Select a region button below the model to hide or show that group. Counts refer to the full mesh before section clipping.
2. Click a green cell. **Next** keeps the camera and follows its original ID to `design-3`. That cell has been removed again. The probe can still give its previous mean energy. A missing cell has no current stress or energy.
3. Select **Peak von Mises** on `design-2`. The default shows the maximum stress over all independent static loads for each cut cell. The peak is 600 kPa under case 0. Switch to case 1 to see the centre arm carrying load too. Case 1 gives the largest compliance and a lower peak stress of 500 kPa.
4. Choose **Strain energy density** for J/m³ or **Cell strain energy** for integrated J. Both default to the arithmetic mean of the independent load responses. The load menu selects any single case by zero-based index. The last value on the chart belongs to the fractional design. Use `terra loads runs/restoration/design-2` for the integrated cut-solid report.

**Cut geometry** shows every retained element at full material. **Material fraction** and the chart track optimization updates inside a single design batch. The threshold slider hides low fractions for display. It cannot reproduce connectivity repairs or removal of unsupported parts. A continuous cell may regrow without changing the physical cut. In this example six fractions regrow from zero while three physical cells return.

## Inspect the instant of maximum stress

To compare [two internal layouts](manifold.md#does-the-result-survive-feedback-from-the-flow)
without running either solver, use the records shipped with the project.

```sh
python -m tools.peak_example --out runs/load-paths.html
```

The viewer opens at the largest von Mises stress anywhere on each wing,
including steps between normal snapshots. The ring marks the probed cell.
Use **Find** with original cell 107 on A and B to inspect the same
leading-edge location. If a cell was removed, the viewer tells you and
keeps the old selection. **Peak** restores the point of maximum stress
and the original view. For B this is cell 1379 at the trailing edge.
The color scale follows each wing. Read the probe and legend when comparing
magnitudes.

The wings reach their maxima at different times. The first five fields
describe the single accepted step selected for each wing. The following
three summarize all accepted steps. Section fields show elastic forces
and moments at the selected step. A mean nodal force at the eight corners
is a visualization aid. Neighboring cells share corners. To sum across
a section use [signed section actions](sections.md). Motion is magnified
only for display.

The [compact example](studies/wing-peaks.json) retains original vertex
and cell ordering, four downsampled histories with their extrema and
the exact time cursor, and single-precision display arrays. It omits
the outer flow slice because the solver stores the structural peak
independently of fluid snapshots. The [generator](../tools/peak_example.py)
checks source digests when packing and verifies cell ID, position, time,
stress and Gauss point against the [audit](studies/manifold-envelope.json)
when reading. Use the double-precision source arrays for further analysis.

The [five-wing example](sealed-example.md) follows two mass-limited repairs and a final run with trapped air. Run `python -m tools.sealed_example --out runs/sealed-peaks.html` to open the same controls on a different set of recorded fields.

For your own wing, enable `track_extrema` in its input. Include
`--section-forces` for clamped linear wings. The command accepts
multiple completed wing directories.

```sh
terra view --at-peak --section-forces runs/envelope-clean-harmonic-n24-full \
  runs/envelope-clean-stress-n24-full --out runs/my-peak.html
```

## Compare wing generations

For a completed [wing evolution](topology.md#run-a-sequence-of-wing-designs), supply its parent directory. You can also give several independent design folders on the same command line.

```sh
terra view runs/growth --out runs/growth.html
terra loads runs/growth/design-002
terra loads runs/growth/flow-002
```

In the three-cycle `runs/growth` example, cycle 2 restores original cell 320 and removes cell 574. Both changes are inside the skin. Enter either ID in **Jump to** and choose **Find**. The probe reports reference coordinates in mm. Changed cells and the pink selection are drawn through surrounding material for visibility. Rotate by dragging, scroll to zoom, or use the section cut to expose the neighbourhood. **Fit view** resets the camera and selection. The next cut has the same retained IDs.

**Coupled run** follows a surviving cell into the matching rerun. **Design** follows it back. A cut-solid stress map uses static responses to the loads that drove the design. The coupled result includes motion under newly computed fluid forces. Both the loads and their timing may change across generations. A change in energy alone cannot separate these effects. For a spring-mounted wing the history includes the available plunge, pitch and elastic twist channels. A rigid pitch–plunge model has no elastic stress field.

## Sealed chambers

Build the [three-fluid study](pockets.md#rebuild-or-replot-the-five-run-study).
The timeline menu for the initial wing includes the front and aft volume-mean
pressure, volume change, pressure work and coupling residuals. Select
`design-002` in the case list and inspect **Material changes**. Selecting
cell 268 shows the restored element. **Coupled run** follows it to the new
3-D analysis. Use **Flow** to inspect the exterior flow at physical scale.

For a wing with filled chambers, the same **Flow** menu offers gauge pressure,
speed and signed vertical velocity for each chamber. The **Span station** slider
moves the section in millimetres from the root. The frame stays fixed when you
change quantities. Blank space outside the coloured cells carries no sample.
Click a cell to read its value and centre coordinates.

- A viscous chamber uses the ASTRA lattice at the saved instant. Each square
  represents one active lattice site. A site can leave or enter the gas as the
  wall moves. The subgrid kinematic viscosity is available in m²/s.
- An acoustic chamber uses the original mesh. Colours show the average of eight
  nodal pressures or the cell velocity. The drawn quadrilateral cuts through
  the middle of the cell. The section does not follow the moving wall.
- Empty chambers have no internal fluid field. In both fluid models the display
  uses the 99.5th percentile of absolute occupied samples over all stations and
  saved times for each quantity. The probe retains unclipped values.

```sh
terra run cases/wing-enclosed.json --out runs/enclosed
terra view runs/enclosed --section-forces --out runs/enclosed.html
```

The final volumes are `pocket-front.vtu` and `pocket-aft.vtu`. The corresponding
`.npz` files hold all archived frames. The viewer checks that their physical
step numbers agree with the structural archive.

To see the load carried through each [spanwise cut](sections.md), export the
wing fields with the extra `--section-forces` switch. This reassembles
elastic forces from the archived materials and displacement at every saved
instant. It supports clamped, small-strain wings including compact designs.

```sh
terra view --section-forces runs/pockets-loaded runs/pocket-growth \
  runs/pockets-passive runs/pockets-empty --out runs/sections.html
```

Select **Bending contribution** and slide **Cut from root**. Blue and
orange distinguish opposite signs. The isolated row uses its own maximum
absolute contribution at the current time. **Whole wing** uses one scale
over all frames and all stations. Click a cell to keep its section history
selected during playback. Without a selection the probe follows the most
heavily loaded visible cell in the chosen field. **Look along span** resets
the view onto the probed section. Section histories use the saved 3-D
frames, which can be much sparser than the lift history.

## Interpretation and checks

- The viewer verifies compact node and element maps against the original geometry. Cross-run links require matching archive digests and mesh data. A design with saved change IDs can show a comparison to its seed even if the seed was omitted. Without either source, **In cut** and **Outside cut** refer only to the full envelope. The viewer does not infer restoration from folder order or density thresholds.
- A shared scale compares the same quantity across linked designs. The aggregate and individual-load views use separate ranges. Changing designs returns the load selector to the aggregate because case numbers can represent different loads. Stress and energy colours use a square-root scale. Values in the probe retain physical units.
- For older cuts with sufficient archived inputs, export includes a static solve per load and checks the energy against the recorded compliance. The original run stays untouched. With only a saved stress field, the viewer labels that field separately and omits per-load controls.
- The flow view uses the physical motion. When saved fluid triangles and their sparse transfer are available, **Untrimmed fluid wall** intersects the displaced wall with the recorded slice plane. Clear the box to compare the structural section. The displayed flow samples stay unchanged. Motion magnification applies only to the structural display.
- Display arrays use single precision. Use the original NPZ files and [load report](cases.md#locate-the-cells-carrying-load) for quantitative work. A low-energy cell under the sampled loads may still carry other loads or protect a fluid boundary.

## Inspect a bending plate

`terra view runs/square runs/blade --out runs/plates.html` accepts a completed [square flag](square-flag.md) and [cantilever blade](blade.md) in either order or individually. The flow view draws the current centre line of the flag as an open curve over the midspan pressure or vorticity. The blade view draws its solid section at the sampled span station over the speed or pressure. The flow view always uses physical displacements. Inside the blade the raster masks solid sites with zeros.

On the flag, select **Bending energy** and **Finite turn contribution** to see where sharp folds affect the discrete bending law. The larger of the two face stresses is computed from the membrane and curvature fields. The added finite-turn energy does not define an additional continuum face stress. On the blade, **Mean end curvature** is the average of the signed values at the two ends of each segment, and the energy integrates bending over that segment. The chart follows the recorded samples, including the startup ramp. An unmet reference comparison remains visible even if the animation looks smooth.
