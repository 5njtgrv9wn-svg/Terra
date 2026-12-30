# Moving wing supports to reduce startup stress

The results here retain the original shared-node convention. A [sensitivity check](pinch.md) separates the touching parts. The [new support search](manifold.md#wing-with-movable-internal-supports) removes zero-width contacts and repeats the comparison at the same mass.

The [harmonic design](vibration-design.md) reduced vibration in a 37.5 Hz gust. Its largest sampled stress came during the inlet ramp, before the periodic design window. Can we support the thin panels through that load without putting mass back into the wing?

Four changes to the **physical cut** reduced peak static von Mises stress from **124.84 to 19.50 kPa** at the same **1.7222 g** mass. Both solids saw the same 81 sets of surface forces recorded on the original full wing. The improvement of 84.38% applies to this static screen. The tradeoff was a 4.00% increase in the predicted harmonic tip response relative to the vibration design.

![A core layer with four posts moved away from the root, followed by the static stress at each saved time. The largest difference is during inlet acceleration.](figures/stress-design.png)

The plan views show layer 2 of six, counting from zero. The chord spacing follows the actual cosine mesh. Each highlighted location changes all four interior layers. The time axis identifies when the fluid loads were recorded. Each point is a separate static equilibrium, so the plotted curves contain no structural inertia.

## What the physical search changes

Use a linear, clamped 3-D wing on the same envelope as the archived forces. The [controls](../cases/wing-stress.json) specify eight primary steps, 600, 700, 800, 900, 1,300, 2,000, 4,600 and 7,300. They cover the ramp, later pressure loads and periodic motion. Exploratory runs informed the choice of windows and the 20 kPa stopping target. The target is a design objective with no implied material strength or safety margin.

1. Start from the actual retained cells of the third harmonic design. Preserve the full outer layer, root clamp, load attachment cells, spars at chord indices 7, 9 and 10, ribs at span indices 6 and 13, and any other protected cells. This fixes 992 out of 1,440 cells on the 12 × 20 × 6 envelope.
2. Solve every training load on the current full-material cut. Search the open bays between complete protected ribs and the end caps. A bay qualifies when its largest Gauss-point stress is at least 75% of the global training peak.
3. Propose a support at each available chord station in the middle of that bay. Test both central span cells for an even-width bay. At the same chord choose a movable full column with the lowest mean strain energy density in its interior cells over the late training loads. An exact tie favors the larger span index. Swap the complete occupancy patterns. A partially filled destination gives its former stack to the donor. Leave new supports in place during subsequent exchanges.
4. Require a face-connected cut, full clamp and load paths, the original physical volume, and positive [local separation](panel-audit.md) under all training loads. Accept only strict decreases in peak stress. Among proposals within 2% of the best feasible peak, use the smallest mean training compliance. Stop at the target, after six moves, or when no proposed exchange improves the peak.
5. Reapply every saved primary load to the physical seed and each selected cut. Reject a final spacing loss, a mass change or a moved design with no peak decrease on the complete sample. The separate `target_met` flag reports whether the final all-sample peak meets the requested target. Run additional `--check` histories only after selection.

The solver evaluated 29 trial structures. It moved 16 Hex8 cells and regrew 16, exchanging the same 1.476 cm³ in each direction. The chord and layer of each cell stay fixed. Spanwise extrusion makes their volumes and material laws identical at the new station. Both cuts retain 1,090 cells and 67.892% of the full volume within the 68% budget. The posts at chord indices 2 and 5 are about 6.33 and 10.32 mm wide, respectively, with an 8 mm spanwise extent. They reach both skins.

| Accepted move | Chord index | Span donor → destination | Peak over all 81 loads (kPa) | Cell at peak | Step |
| --- | ---: | --- | ---: | ---: | ---: |
| Harmonic seed | — | — | 124.843 | 102 | 700 |
| 1 | 2 | 2 → 16 | 62.237 | 66 | 700 |
| 2 | 2 | 1 → 10 | 60.045 | 1,427 | 800 |
| 3 | 5 | 7 → 16 | 34.554 | 1,373 | 800 |
| 4 | 5 | 5 → 10 | 19.504 | 12 | 700 |

The largest stress migrates between panels as new supports carry load. After the fourth move, the peak is in the lower nose cell at indices (0, 2, 0) near the root. The pressure forces at step 700 were recorded at 28 ms, four milliseconds before the inlet ramp ended.

## Static verification and the cost in vibration

The primary source is the [sharp-wall wing](../cases/wing-sharp.json), 80 mm chord and 160 mm span at 5° incidence. ASTRA supplied the forces in a 7.5 m/s flow with a 0.3 m/s gust, 16 fluid cells per chord and ten structural modes. The source contributed 81 accepted snapshots from step 1 to 8,000 at 40 µs per step.

For each geometry Terra restricts the nodal forces by original ID and solves $K u=f$ with every free structural degree of freedom. It checks equilibrium and $2U=f^\mathsf{T}u$. Compliance is the equally weighted mean of $f^\mathsf{T}u$ across the indicated snapshots. Stress is the largest von Mises value over the eight integration points of every retained Hex8 cell. A value of one for the separation ratio means unchanged spacing. Zero means local closure.

| Under the original loads | Solid | Harmonic seed | New cut |
| --- | ---: | ---: | ---: |
| Mass (g) | 2.5367 | 1.7222 | 1.7222 |
| Peak static stress (kPa) | 14.240 | 124.843 | 19.504 |
| Minimum signed spacing ratio | 0.999887 | 0.936076 | 0.997510 |
| Mean compliance, 81 frames (µJ) | 9.655 | 23.738 | 11.336 |
| Mean compliance, last 40 frames (µJ) | 8.778 | 9.632 | 9.684 |
| First dry frequency (Hz) | 53.778 | 66.863 | 65.077 |
| Predicted tip amplitude at 37.5 Hz (mm) | 0.4598 | 0.3766 | 0.3917 |

The mean compliance fell by 52.25% over all frames. Over the last 40 snapshots it rose by 0.54%, and their peak stress rose from 12.85 to 13.17 kPa. Compared with the original solid, the new cut still has a 36.97% higher static peak and a 14.81% lower predicted harmonic tip amplitude.

The harmonic estimate uses a **separate** frequency-domain solve with the full mass and stiffness, the Newmark time step and stiffness-proportional damping adjusted to 1% at each first dry frequency. The vertical observation is at the quarter-chord tip, averaged through the thickness. The original load fit uses all 4,000 accepted endpoints in the second half, including mean and drift. The residual is 59.5% of the varying force norm. A single frequency omits substantial load variation.

### Checks beyond the selected steps

| Frozen loads on the same two cuts | Seed peak (kPa) | New peak (kPa) |
| --- | ---: | ---: |
| Other 73 snapshots of the primary run | 96.362 | 14.938 |
| Third harmonic flow, 81 snapshots | 124.009 | 19.500 |
| Third compliance flow, 81 snapshots | 124.008 | 19.499 |
| Uniform 640 Pa inward on the closed exterior | 139.578 | 16.573 |

The additional flow archives use the same gust and numerical resolution. They test sensitivity to the wing on which the forces were obtained. They share the startup conditions, and cannot establish robustness to different speeds, incidences or gusts. The uniform pressure is a separate diagnostic. It leaves minimum local spacing ratios of 0.92680 and 0.99709.

The search reorders unknowns span-first and factors the symmetric band by Cholesky once per geometry, falling back to sparse solves for bands larger than 64 MiB. Across the five accepted primary geometries the largest relative static residual was below $7.6\times10^{-10}$. A [sparse LU replay](panel-audit.md) on the same finite elements repeated the seed and cut screens. The largest absolute difference between the two solvers' per-frame peaks on the new cut was $4.83\times10^{-6}$ Pa or less. The [machine-readable study](studies/stress-design.json) contains the force and design digests, controls, retained cell IDs in addition to the protected set, accepted exchanges, stress traces and harmonic estimates.

## Reproduce and reopen the design

Generate `runs/wing-sharp` and the two three-cycle histories using the [vibration comparison](vibration-design.md#comparison-plan). The original third cut requires the explicit `audit` policy. For older designs [set that policy on a copy](manifold.md#reusing-a-wing-cut) before rerunning the search or importing the cut. For a regular boundary use the [repaired comparison](manifold.md#wing-with-movable-internal-supports). From the repository root run the search with a new output directory. The optional figure needs Matplotlib.

```sh
python -m tools.stress_design --case cases/wing-stress.json \
  --source runs/wing-sharp --seed runs/web-harmonic-design/design-003 \
  --check runs/web-harmonic-design/flow-003 \
  --check runs/web-braced-design/flow-003 \
  --out runs/stress-design --report runs/stress-screen.json \
  --figure runs/stress-screen.png
terra view runs/web-harmonic-design/design-003 runs/stress-design \
  --out runs/stress-evolution.html
```

Add `--existing` to the same search command to verify the saved design and regenerate the report without rerunning the search. The input controls and ordered checks must match. Each additional check takes a completed wing history on the same geometry and with the same forcing, allowing a different structural mode count or thread count.

`search.json` records all tested exchanges. The viewer history starts from the previous fractional state, shows the original physical seed and then each successive 0/1 cut. Only the physical states enter the stress search. The compact `binary.npz` carries the original node and cell IDs, every primary force and per-cell stress by snapshot. `binary.vtu` displays the final cut at the largest sampled static peak. `binary.obj` carries the surface geometry.

A new coupled calculation can load this exact design. Compare that run against the [modal and full transient replays](replay.md) before drawing conclusions about startup stress, vibration or flutter.

```sh
terra run cases/wing-sharp.json --design runs/stress-design \
  --out runs/stress-flow
terra view runs/stress-design runs/stress-flow --out runs/stress-flow.html
```

The static search neglects inertia and changes in aerodynamic pressure after each exchange. It samples a finite mesh and discrete times. The local spacing check does not resolve contact, buckling or internal cavity pressure. The selected exchange is a local result within the proposed family. This study leaves strength, fatigue, joint design and fabrication constraints open.
