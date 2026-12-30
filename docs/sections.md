# What carries the bending load?

An elastic energy map shows where the structure deforms under load. A section cut answers a second question. Which forces and moments do the cells actually transmit through a given plane? Terra recovers three forces and three moments from the same element matrices used to solve for displacement. The calculation includes acceleration, damping, external pressure and each interior fluid separately.

![Two wings and their signed bending moments, layer contributions and inertial balance](figures/span-cuts.png)

## Read the sealed wing example

The [three-fluid study](pockets.md#what-changes-when-material-moves) saves 41 states per wing. Both wings have a 160 mm span, six solid layers at the root and the same imposed gust. The final wing is 16.39% lighter. At 78 ms, the largest **saved** absolute elastic root bending moment of the initial wing, the signed root resultants are as follows. Bending is about x, referenced to the quarter chord.

| Contribution | Initial force z (N) | Initial moment x (mN m) | Redesigned force z (N) | Redesigned moment x (mN m) |
| --- | ---: | ---: | ---: | ---: |
| Exterior flow, outboard nodes | +0.097938 | +8.46918 | +0.086656 | +7.22261 |
| Front chamber | +0.000071 | +0.00544 | +0.000004 | +0.00031 |
| Aft chamber | +0.000053 | +0.00460 | +0.000006 | +0.00059 |
| Outboard inertia | −0.044268 | −5.26181 | −0.004493 | −0.56068 |
| **Action at cut** | **−0.142332** | **−13.74103** | **−0.091159** | **−7.78419** |
| Elastic part of cut | −0.142073 | −13.71068 | −0.091523 | −7.81165 |

At that instant, the lowest and highest layers account for 69.0% of the initial root elastic moment and 69.6% after redesign. Use signed sums. Contributions in opposite directions can cancel and the ratio can be undefined near zero. The force transmitted by a particular cell also depends on the reference axis for its moment. A high moment contribution need not coincide with a high local stress.

Timing matters. The redesigned wing reaches its own largest saved absolute bending moment at 52 ms, with −13.033 mN m and 69.3% through the two skins. Comparing the peaks gives a 4.94% decrease. Comparing both wings at 78 ms alone would suggest a 43.0% decrease. The [all-step stress check](replay.md#check-for-peaks-between-the-saved-instants) illustrates why sparse samples can also miss extrema.

[Initial at 78 ms](studies/span-cuts.json) · [Redesign at 78 ms](studies/span-cuts-redesign.json) · [Redesign at 52 ms](studies/span-cuts-redesign-peak.json)

## Recover a cut

Run the [sealed wing study](pockets.md#rebuild-or-replot-the-five-run-study) or use a completed linear clamped wing. Without `--step` Terra selects the maximum saved magnitude of root elastic bending about x. Each report includes the span distribution, root history and detailed contributions at one station, indexed from the root using the **original** mesh before removal. The final plane at the free tip has no outboard cells.

```sh
terra view --section-forces runs/pockets-loaded runs/pocket-growth --out runs/inspect-cuts.html
terra sections runs/pockets-loaded --out runs/base-cut.json
terra sections runs/pocket-growth/flow-002 --step 1950 --out runs/new-cut.json
terra sections runs/pocket-growth/flow-002 --out runs/new-peak.json
terra sections runs/pocket-growth/flow-002 --station 8 --out runs/midspan.json
python -m tools.section_plot docs/studies/span-cuts.json docs/studies/span-cuts-redesign.json \
  --out runs/span-cuts.png
```

In the [offline viewer](viewer.md#sealed-chambers), select **Bending contribution**, **Torsion contribution** or **Vertical shear contribution**. At 78 ms, the initial wing transmits −13.71 mN m in bending at the root and −3.94 mN m at station 8, 80 mm out. The probe gives the selected cell, its layer total and the section total, all at the inboard face of the displayed bricks. Drag the history cursor to compare the signs at other saved instants. For the complete balance including inertia and damping, use the JSON reports.

The four quantities `station.elastic`, `station.by_chord`, `station.by_layer` and `elastic[station.index]` give the same six-component resultant after summation over their respective sets. The `ijk` field and original cell IDs identify each contributing brick. At a given time they follow the unsigned geometric indexing of the mesh even when some neighbors have been removed.

## Force and moment balance

For each section take the substructure lying beyond it. Cells starting at the section are included. Nodal loads exactly on the section are assigned to the inboard side. The cut action is the sum of the element residuals before applied loads on the lower-span faces of the first outboard cells. All wrenches use reference positions and the local origin $(c/4,y_j,0)$. The virtual displacements for a rigid translation or rotation do no elastic work within the outboard substructure. For stiffness-proportional damping the same statement holds for damping. Hence

$$
\underbrace{(K u)_j + (\beta K v)_j + (M a)_j}_{\text{action at cut}}
=
\underbrace{\sum_{\rm outboard\ cells} M_e a_e}_{\text{all eight nodes of each cell}}
-
\underbrace{\sum_{\rm nodes\ beyond\ cut} f}_{\text{each fluid counted once}} .
$$

Read each term as a force and its moment. Consistent mass assigns some inertia to the cut nodes themselves. Leaving the cut term out double-counts that inertia in the inferred elastic force. The clamp reaction additionally subtracts external loads applied directly at the root. The `root_bending_Nm` column in a wing history measures the exterior aerodynamic moment on the moving wing. It uses a different position and set of loads from this elastic section result.

Over both runs and all sections the largest norm of the defect was below 9.26 × 10⁻¹¹ N for force and 1.27 × 10⁻¹¹ N m for moment. These are checks on the discrete equations. For a modal solution the unsolved components of the full equations remain visible in `defect`. Check their size before interpreting the cut. The report does not support spring mounts or finite strain.

[Tests](../tests/test_sections.py) use analytical cantilever resultants under a tip load, a pure applied couple, an intermediate force and a force at the support. They also check a time-dependent manufactured solution with nonuniform stiffness and mass, both strain formulations and an independent assembly of the total residual. For a custom structured mesh with global y as the span direction, `SpanSections` accepts compact node and cell IDs. The lower-level `Solid.element_forces` returns the three local nodal arrays for any supported linear solid, including rotated orthotropic materials.
