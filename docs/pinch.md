# Load transfer through zero-width contacts

A cut can be connected by ordinary faces and still contain a corner or edge where two local pieces meet without any intervening material. Using a single node there enforces equal displacements in all three directions. The resulting constraint can transmit force. In the historical bracket it transmitted **104 N at a single node** under a 1,000 N load.

This [offline sensitivity check](../tools/pinch_audit.py) measures the effect of releasing those constraints on five earlier designs. It preserves every cell, support, material orientation, mass and load. It makes no new cuts and does not run a fluid solver. See the [topology controls](topology.md) for creating new physical designs.

## Static loads and dry modes

For each specimen compare the original shared nodes (**tied**) with the same mesh after duplicating nodes at locally disconnected parts (**released**). Compliance means $f^\mathsf{T}u$ averaged equally over the stated load cases. Peak stress is the maximum von Mises value over every sampled load, cell and integration point. A change in stress can have either sign.

| Specimen | Load cases | Edges with four incident boundary faces | Extra nodes | Change in mean compliance | Peak stress, tied → released (kPa) | First dry frequency, tied → released (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| Bracket | 3 | 4 | 2 | +0.560% | 6514.23 → 6513.89 | 610.778 → 609.508 |
| [Growth, cycle 3](measured-design.md) | 40 | 16 | 12 | +0.101% | 18.051 → 18.053 | 71.737 → 71.706 |
| [Two chambers, cycle 2](pockets.md) | 41 | 4 | 3 | +0.00846% | 16.894 → 17.062 | 63.88933 → 63.88916 |
| [Harmonic design, cycle 3](vibration-design.md) | 81 | 4 | 2 | +0.00134% | 124.8428 → 124.8426 | 66.86338 → 66.86337 |
| [Stress design](stress-design.md) | 81 | 10 | 7 | +0.116% | 19.504 → 19.513 | 65.077 → 65.043 |

The first three rows use the static forces saved by their own design runs. Different rows can have different load histories. The chamber case combines the inner and outer nodal loads. The last two rows share the same 81 full-wing load samples. Both use the same 1.7222 g of foam. Their peak is at step 700 in both versions. The relative stress reduction changes from 84.377% to 84.370%. This ranking survives the test. It remains a comparison of static load snapshots.

The peak displacement and largest compliance can occur in different load cases. The tied bracket reaches **57.755 µm** in case 1 compared with **37.842 µm** in case 0, which has the largest compliance. For the tied chamber design the corresponding values are 0.6975 mm in case 26 and 0.6539 mm in case 8. The [archive](studies/pinch.json) gives both measurements separately. Case indices start at zero.

### Transfer at the joins

For each released group evaluate the residual of the **original** displacement, copied onto the expanded set of degrees of freedom. Denote this copying map by $T$. Each local residual at a newly separated node is the force that held that piece to the others,
$$
r=K_{\mathrm{released}}\,T u_{\mathrm{tied}}-f_{\mathrm{released}}.
$$

Assemble the groups back into the original node. Their signed forces must cancel because no direct load or support is permitted at a split node. Across these histories the largest norm of the sum was below $9\times10^{-12}$ N. Solving again without the ties gives the relative motion of the copies. Force and displacement maxima may occur at different times or nodes.

| Specimen | Peak force on one piece | Original node | Largest relative motion (µm) |
|---|---:|---:|---:|
| Bracket | 103.96 N | 1199 | 1.160 |
| Growth | 15.17 mN | 1096 | 0.491 |
| Two chambers | 12.65 mN | 1102 | 0.193 |
| Harmonic design | 7.88 mN | 794 | 0.211 |
| Stress design | 30.02 mN | 816 | 1.139 |

The contact has no resolved area on which to turn this force into a stress. These numbers measure sensitivity to a particular mesh constraint. They give no strength or fatigue margin. For directional materials inspect [material-axis components](ply.md) before using an isotropic stress measure to guide a design.

### Harmonic response

Apply the same 37.5 Hz gust-load phasor to the last two rows. The force fit includes mean and drift and uses all 4,000 accepted steps in the second half of the full-wing run. The residual is 59.5% of the varying force norm. Recompute stiffness-proportional damping for 1% at each first dry frequency. Use the [Newmark harmonic response](vibration-design.md) at the source time step, 40 µs. The observation is vertical motion at the quarter-chord tip, averaged over the thickness.

| Design | Tied tip amplitude (mm) | Released tip amplitude (mm) |
|---|---:|---:|
| Harmonic | 0.376594 | 0.376595 |
| Stress | 0.391670 | 0.392319 |

The vibration penalty of the stress design rises from 4.00% to 4.18%. These results hold the forcing fixed. The frequencies in the first table use dry structural mass throughout, including for the two-chamber wing. Changes of pressure and flow with motion, damping in the fluids and any contact during vibration require separate models.

## What the audit changes

1. Check the compact mesh against its original coordinates and cell IDs. Require a globally face-connected body. Check the recorded local constitutive matrices and densities against the material laws.
2. For each vertex, restrict the full-face adjacency graph to the cells incident to that vertex. Give every disconnected group a separate node at exactly the original coordinates. Reject a split where a force, support or displacement probe would require choosing a side.
3. Check that the physical element matrices, volumes and original full-face adjacency are unchanged. For the five specimens, every exterior mesh edge has two incident faces after splitting. The audit lists any exceptions.
4. Solve both models with all unconstrained coordinates. Check the equilibrium residual, $2U=f^\mathsf{T}u$ and the first three dry eigenpairs. Releasing constraints at fixed geometry enlarges the displacement space. Hence the static compliance cannot decrease for any case and the sorted eigenfrequencies cannot increase. Across these checks the largest relative static residual was below $10^{-9}$ and the largest relative eigenpair residual was below $1.1\times10^{-8}$.

The released model has coincident points that move independently. It has no contact law and allows opposing pieces to overlap. A single-edge contact can also have an ordinary local path at each endpoint. A trilinear element has no independent degree of freedom in the middle of the edge. Conversely, a corner connection can occur without any abnormal edge count. The [tests](../tests/test_pinch_audit.py) cover these cases and a pair of clamped legs where releasing the shared edge brings the unloaded leg exactly to rest. A small change in average compliance cannot certify a watertight or manufacturable part.

## Reproduce the historical sensitivity

For this comparison use the inputs in `cases/audit/` with `"boundary": "audit"` inside `design`. This preserves the historical zero-width contacts for inspection. The ordinary designs use `"repair"` by default and can select different cells.

* Run the [bracket input](../cases/audit/bracket.json) as below.
* Use the [growth input](../cases/audit/wing-design.json) for three cycles in the [growth example](measured-design.md).
* Use the [chamber input](../cases/audit/wing-pockets-design.json) for two cycles in the [pocket example](pockets.md).
* Use the [harmonic input](../cases/audit/wing-harmonic-design.json) and [braced input](../cases/audit/wing-braced-design.json) in the [vibration comparison](vibration-design.md) and generate the [stress cut](stress-design.md) from its harmonic seed.

The second command below assumes the named example outputs exist. It reads those files and writes a new report.

```sh
terra run cases/audit/bracket.json --out runs/bracket
python -m tools.pinch_audit runs/bracket runs/growth/design-003 \
  runs/pocket-growth/design-002 --compare runs/wing-sharp \
  runs/web-harmonic-design/design-003 runs/stress-design \
  --out runs/pinch.json
```

The positional designs appear in the same order under `designs`. The optional `--compare` takes a full clamped linear wing and two compatible cuts, producing `comparison.seed` and `comparison.cut`. Each result includes the original binary digest, load count, physical mass, original contact IDs, static compliance and stress per case, and the first three dry frequencies. For a personal design omit `--compare` to check only the saved loads. Keep the original design histories with the compact solids so the audit can verify the mappings.
