# Redistribute material around two sealed chambers

The [automatic three-spar wing](brace.md) saved 16.21% of the initial hollow wing's mass, with a smaller tip displacement and a larger startup stress. Exchanging whole posts reduced the peak static stress under the three-spar wing's archived loads from 74.83 to 40.99 kPa. A [more local exchange](#local-layer-exchanges-on-the-same-wing) **removed nine cells and restored fifteen**. It reached 37.04 kPa on the same forces, with a 3.05% increase in predicted transient tip motion. The [archived comparison](studies/sealed-repair.json) covers dry structural screening. A new three-fluid solution is needed to measure the actual response.

The [new coupled runs](sealed-feedback.md) check both selected cuts from rest. The same solid was also run with trapped air in the extra volumes.

## Reproduce the dry search

Follow [the sealed wing study](enclosed.md#repeat-the-comparisons) through the baseline, two manual cycles, automatic support search and the resulting flow replay. Use the winning trial from `runs/brace/report.json`. The original winner was `trial-003`. These commands use existing archives and new output paths. They do not require an ASTRA build.

```sh
python -m tools.sealed_repair search runs/volume-impulse-long \
  runs/brace/trial-003 runs/automatic \
  --check runs/sealed-growth/flow-001 --check runs/sealed-growth/flow-002 \
  --out runs/sealed-repair
python -m tools.sealed_repair motion runs/brace/trial-003 runs/automatic \
  runs/sealed-repair --out runs/sealed-repair.json
terra view runs/sealed-repair --out runs/sealed-repair.html
```

The first command checks the SHA-256 links from baseline forces to design and from design geometry to replay. It requires a clamped linear wing with full structural degrees of freedom, filled viscous chambers and complete histories including the cell stress envelopes. Original node IDs transfer all loads. Each snapshot must reconstruct the total force from the exterior and each chamber, with the prescribed wall connectivity and no forces on dry interior nodes.

## Physical changes

The search starts from the 927-cell cut on the 12 × 16 × 6 envelope. It locks the outer skin, all three spars (5, 8, 10), both one-cell chamber shells and any extra protected cells. There are 902 mandatory solid cells and 66 permanent chamber cells. Candidate mass and volume cannot exceed those of the seed. Each candidate must be one face-connected body with a [manifold boundary](manifold.md). Each trial assembles the physical full-stiffness solid on the remaining cells. The fractional history in the viewer only shows how the original design reached the starting cut.

1. For each of the two primary histories, select the simultaneous force at the worst measured stress, its two nearest saved times and four evenly spaced entries from the saved post-ramp loads. Also test 2,100 Pa uniform inward exterior pressure as a separate load case.
2. Remove movable material in one column or two chordwise neighbors. Regrow a complete through-thickness post within half the chord index range and two span cells of the highest computed stress under the selected flow loads. Reject any loss of wall, connectivity, mass or volume compliance.
3. Require lower peak stress under the selected flow loads, no increase over the seed's pressure-test stress, a minimum projected spacing ratio of 0.95 and at most 3% increase in sampled post-ramp compliance. Rank by peak stress, preferring lower compliance within 1% of the current minimum. Use pressure stress and mass to break further ties. At up to eight top cuts repeat the growth search around the new stress maximum, spending only unused material budget.
4. Recheck up to eight finalists in rank order against all saved loads from both histories. Require lower peak stress on each, the same gap threshold, and at most 3% increase in both peak absolute static tip and mean post-ramp compliance on each. Apply those checks once more to the two manual histories after selection. A failed independent check stops export without choosing a replacement.

The [implementation](../terra/sealed_repair.py) solved 80 first-stage and 13 second-stage trials. Trial 64 exchanged core cells at (chord 4, span 1) for the post at (7, 14). Trial 86 grew the post at (1, 14). All three changes cover layers 1 through 4 in zero-based indexing. Cell widths and section thickness vary, so removing 601.56 mm³ funded 507.51 mm³ of regrowth. The resulting 931 cells weigh 1.92488 g versus 1.92780 g and occupy 75.8805% of the complete envelope.

## Dry results

Each history has 81 saved force fields and an extra force vector from the worst accepted stress over 40,000 steps. The simultaneous state is independently checked against its Gauss-point stress. Different cells can peak at different times. The archive does not contain all 40,000 load vectors. For the static solves each vector combines the outer endpoint force and the two chamber impulses per second as recorded at that step. Compliance is mean nodal force dotted with static displacement over the 64 saved post-ramp frames.

| Prescribed load history | Peak stress, seed → cut (kPa) | Minimum gap ratio, cut | Compliance, seed → cut (µJ) | Peak static tip, seed → cut (mm) |
| --- | ---: | ---: | ---: | ---: |
| Original hollow wing | 73.96 → 40.94 | 0.9895 | 13.67 → 13.95 | 0.772 → 0.786 |
| Automatic supports | 74.83 → 40.99 | 0.9896 | 14.28 → 14.58 | 0.709 → 0.722 |
| Manual cycle 1 | 74.77 → 41.00 | 0.9896 | 14.38 → 14.67 | 0.743 → 0.757 |
| Manual cycle 2 | 74.77 → 41.00 | 0.9896 | 14.34 → 14.64 | 0.742 → 0.756 |

With the automatic wing's forces, the highest stress moved from the trailing skin (11, 12, 0) at step 4,709 to a forward post (2, 12, 2) at step 4,500. The separate uniform pressure check fell from 73.79 to 55.19 kPa with essentially unchanged minimum spacing ratio (0.98169). The pressure experiment does not bound local fluid pressures.

### Prescribed transient forces

The second command rebuilds each physical mesh with the normal wing reader. It takes the **same 81 automatic-wing snapshots** for both wings, holds the first load back to time zero, interpolates linearly in time and integrates full-space average-acceleration Newmark from rest. For this coarse resampling the total force acts as an endpoint value. Chamber impulses originally centered half a 2 µs step earlier share the exterior timestamp. The extra critical state is excluded to keep a uniform snapshot comparison. Stiffness-proportional damping gives 1% at each first dry mode, 62.54 Hz before and 61.15 Hz after the exchange.

| Structural step | Peak tip, seed → cut (mm) | Stress, seed → cut (kPa) | Minimum gap ratio, cut |
| --- | ---: | ---: | ---: |
| 0.50 ms | 1.01867 → 1.09707 | 74.65 → 40.87 | 0.98961 |
| 0.25 ms | 1.01400 → 1.09107 | 74.62 → 40.94 | 0.98960 |

The finer replay's relative tip-history error at stored times is 1.85% for the seed, measured by the ratio of Euclidean norms against its actual coupled motion. The largest work-balance error across both meshes and steps is below 2 × 10⁻¹¹ of summed absolute external work. Neither time refinement nor energy balance resolves missing force samples. The 3% limits apply to static screening. Transient tip motion increases more.

## Local layer exchanges on the same wing

The whole-post cut moves material away from the clamped root and raises the predicted transient tip response. We also tested individual layer changes around the low-stress middle layers of the root and the two new stress concentrations. The families below came from exploratory dry solves on this example. They are restricted to this 12 × 16 × 6 geometry, the two specified chambers and the original automatic seed. Both start from the three-spar cut.

| Dry comparison | Whole posts | Six forward cells | Seven forward cells |
| --- | ---: | ---: | ---: |
| Physical trials | 93 | 54 | 82 |
| Solid cells | 931 | 933 | 933 |
| Dry mass (g) | 1.924882 | 1.927495 | 1.927495 |
| Peak static stress range on the four histories (kPa) | 40.945–41.001 | 37.025–37.057 | 37.301–37.345 |
| Mean post-ramp compliance change on automatic loads | +2.04% | +0.52% | +0.65% |
| Static tip change on automatic loads | +1.82% | +0.26% | +0.32% |
| Nominal exterior pressure peak stress (kPa) | 55.186 | 54.363 | 54.190 |
| Dry first frequency (Hz) | 61.152 | 61.774 | 61.795 |
| Forced peak tip at 0.25 ms (mm) | 1.091070 | 1.044952 | 1.044366 |
| Change from seed's 1.014005 mm | +7.60% | +3.05% | +2.99% |
| Forced stress at 0.25 ms (kPa) | 40.937 | 37.000 | 37.297 |
| Forced minimum gap ratio at 0.25 ms | 0.98960 | 0.98965 | 0.98926 |

We chose **six forward cells** for coupled reanalysis because its peak stress was lower under all four sets of loads. The difference in predicted peak tip between the two options is 0.59 µm. Changing the step from 0.50 to 0.25 ms changed that quantity by about 5.4 µm for either one. Both are near the exploratory +3% transient target. The differences from the original hollow wing's coupled 37.40 kPa peak are too small to imply a physical improvement. These checks use different load histories and one structural mesh, with no demonstrated grid uncertainty bound.

### Candidate construction

Both variants clear layers 2 and 3 of columns (1–4, 1), free layer 4 at (1, 1), and redistribute the original single movable cell at (1, 12). The seven-cell family also frees layer 1 at (1, 1). A skin reinforcement goes at (6, 3, 1) and a complete post at (7, 12). These choices preserve the outer load paths at the root. Every other protected skin, spar and chamber wall stays intact.

* At chord 1, enumerate a full post and a skin-adjacent pair (layers 1 and 4) at distinct span stations 11–14. For seven cells, also try each remaining one-cell addition. Score the forward maximum over cells ahead of spar 5. The six-cell family minimizes this maximum. The seven-cell family limits it to the original coupled peak, then minimizes the sum of each cell mass times the cube of its normalized centroid span. This penalizes outboard mass. Actual motion comes from the separate time integration.
* Locate the aft maximum behind spar 5. In the narrow bay between spars 8 and 10, try five cells at chord 9. In increasing span order these are a skin-adjacent pair, a middle pair (layers 2 and 3) and a single cell in any layer. The respective station offsets from the aft maximum are −3 to −1, −1 to +1 and +1 to +3, with all stations distinct. Rank by aft maximum. The winning aft additions in both cases were at stations 7, 9 and 11, with the last cell in layer 2.
* This search also includes the third-nearest snapshot to each primary critical instant, which adds step 4,000. Apply the same compliance, manifold, chamber, mass, gap and pressure tests as above, then check the entire archived histories. The six-cell option removes 802.15 mm³ and restores 792.40 mm³. Seven removes 835.09 mm³ and restores 825.34 mm³. Both occupy 75.9835% of the envelope. Original cell IDs, force provenance and signed pressure cases are in the [dry report](studies/sealed-repair.json).

```sh
for n in 6 7
do
    python -m tools.sealed_repair search runs/volume-impulse-long \
      runs/brace/trial-003 runs/automatic --layers "$n" \
      --check runs/sealed-growth/flow-001 --check runs/sealed-growth/flow-002 \
      --out "runs/repair-$n"
    python -m tools.sealed_repair motion runs/brace/trial-003 runs/automatic \
      "runs/repair-$n" --out "runs/repair-$n.json"
done
python -m tools.sealed_repair compare runs/brace/trial-003 runs/automatic \
  --pair runs/sealed-repair runs/sealed-repair.json \
  --pair runs/repair-6 runs/repair-6.json --pair runs/repair-7 runs/repair-7.json \
  --out runs/sealed-comparison.json
```

## Independent pressures and unassigned voids

The three-fluid calculations apply no tractions inside newly opened cells away from the two original chambers. The six-cell repair creates a fifth connected unassigned void near the root. Its nine cells form an enclosed space. A real part may require a vent, a specified trapped gas state or a different fabrication sequence. Neither geometric connectivity nor an OBJ export guarantees accessibility or minimum feature size.

As a separate sensitivity check, apply all independent signs of 2.1 kPa on the exterior, front and aft walls. Then repeat with the same pressure range on every unassigned enclosed region. Positive pressure pushes inward at the exterior and outward from each cavity. Uniform pressure is integrated on reference triangles. The linear displacement and stress components superpose before the von Mises norm is computed. The projected gaps are affine and the stress norm is convex in the pressure amplitudes, so the worst values over this box occur at corners. The two maxima need not occur at the same pressure combination. These deliberately severe signed pressures are prescribed independently. They do not model a sealed gas equation of state or fluid feedback.

| Dry geometry | Unassigned regions | Three wall groups, worst stress (kPa) | Including unassigned regions (kPa) | Minimum gap including unassigned regions |
| --- | ---: | ---: | ---: | ---: |
| Original hollow | 0 | 110.33 | 110.33 | 0.96370 |
| Three-spar seed | 4 | 115.09 | 192.00 | 0.96338 |
| Whole posts | 5 | 110.13 | 136.09 | 0.96338 |
| Six forward cells | 5 | 106.74 | 129.54 | 0.96356 |
| Seven forward cells | 5 | 106.78 | 129.18 | 0.96356 |

## Scope of the screening

The local exchange need not be globally optimal. The spacing test checks through-section ordering. It does not model contact, buckling, fatigue, material failure, tooling access or fabrication limits. The critical stress is a linear Hex8 Gauss-point estimate on one mesh during a severe inlet startup. Use a new coupled run from rest to evaluate the changed feedback with all three fluids. These two optional commands start CFD.

```sh
terra run runs/automatic/case.json --design runs/sealed-repair --out runs/sealed-repair-flow
terra run runs/automatic/case.json --design runs/repair-6 --out runs/repair-6-flow
```
