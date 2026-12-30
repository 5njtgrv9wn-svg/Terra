# What the redesigned parts carry

The [optimizer](topology.md) redistributes material inside a fixed design
envelope. A fractional variable controls stiffness and mass during design.
We then rebuild the solid with only retained elements, reapply the loads
and solve the new model. The comparisons below distinguish that binary
model from the continuous optimization problem.

## A wing that changes with the simulated load

This section retains the first [audit-only cut](../cases/audit/wing-design.json).
Several cells touched only on an edge. The [split-node comparison](pinch.md)
isolates the force that passed through those shared nodes. New designs
[repair these junctions](manifold.md) before reanalysis.

![Initial strain energy, final thickness and matched tip histories](figures/evolution.png)

Read both maps from the clamped root toward the tip. LE and TE mark the
leading and trailing edges. Each column in the second map shows how much
of the thickness remains, including both protected skins. A plus marks a
cell returned after the first cut. A cross marks a cell removed after the
first cut. Both are inside the wing.

The [initial foam wing](../cases/wing.json) is a continuous body with
1,440 hexahedra. It sees a 37.5 Hz gust at 7.5 m/s. The optimizer uses
40 snapshots of the accepted distributed forces at steps 4,100 through
8,000, with equal weights. Each of three cycles starts with 30 density
updates, a cap of 68% of original volume and a filter radius of 6 mm.
All 720 cells adjacent to the physical boundary remain solid. A fresh
modal analysis and 8,000 coupled steps follow every cut.

| Solid used in coupled run | Removed from previous | Added back | Mass (g) | First dry mode (Hz) | Peak tip travel (mm) | Peak von Mises (kPa) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 0 | 0 | 2.53673 | 53.778 | 1.12804 | 24.735 |
| Cycle 1 | 376 | 0 | 1.72328 | 71.601 | 1.01969 | 20.726 |
| Cycle 2 | 1 | 1 | 1.72149 | 71.737 | 1.01881 | 20.756 |
| Cycle 3 | 0 | 0 | 1.72149 | 71.737 | 1.01881 | 20.756 |

The last two coupled histories are byte-identical. The physical mesh
stopped changing, although the final continuous density change was still
$2.55\times10^{-5}$. On the baseline trajectory the cells that ended up
absent contained **3.13% of the sampled strain energy** and **32.14% of
the mass**. Integrate element energy density over volume, then average
over the same 40 states. This measurement alone would not justify
removal. It says nothing about an untested load or a local stress limit.

### Comparing stiffness without changing the force

For the first set of loads the full wing's compliance was 5.920 µJ. The
initial fractional design at the smaller budget gave 8.223 µJ, the
optimized fractional design gave 6.330 µJ and the rebuilt binary wing gave
6.632 µJ. With the final set of loads the full and cut wings gave 4.924
and 5.568 µJ. At common loads, removing mass increased compliance. In the
unsteady reruns the peak motion fell 9.68%. Both the dry frequency and the
applied forces changed. The first cut changed the sampled loading by 2.19%
in relative Euclidean norm. The next change was 0.0195%.

A [connectivity and file audit](studies/wing-design.json) checks the
initial fields, each subsequent load source, seed and binary design,
reference node positions, connectivity and retained skin. It finds one
face-connected solid and three enclosed cavities of 364, 8 and 4 cells.
Cavities are treated as empty. Manufacturing access, trapped gas or water,
buckling, fatigue and failure are outside this optimization. The grid is
coarse and these numbers are specific to this discretization.

```sh
terra run cases/wing.json --out runs/gust
terra evolve cases/wing.json cases/audit/wing-design.json --cycles 3 --source runs/gust --out runs/growth
python tools/evolution_audit.py runs/growth --source runs/gust --out runs/audit --plot
terra view runs/gust runs/growth --out runs/wing.html
```

The optional `--plot` needs the plots extra. Without `--source` the
evolution command runs the initial wing in `flow-000`. Omit `--source`
from the audit in that case, too.

## Bracket and two-fluid sleeve

These checks use the [bracket](../cases/audit/bracket.json) and
[wet sleeve](../cases/sleeve-design.json). Compare compliance in the same
row under the original set of forces. Smaller values indicate a stiffer
response for those loads.

| Case and budget | Full | Initial fractional | Optimized fractional | Binary | Mass, full to binary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bracket, 35% | 7.270 mJ | 198.108 mJ | 34.749 mJ | 21.931 mJ | 3.1104 to 1.0692 kg |
| Sleeve, 80% | 9.104 µJ | 13.758 µJ | 10.938 µJ | 10.938 µJ | 0.26827 to 0.21462 kg |

The bracket's fractional compliance fell by 82.46%. The last density
change after 50 updates was 0.0061. The [396-cell physical model](studies/bracket.json) occupies
34.375% of the full volume after removing four edge contacts.
The [initial 400-cell cut](pinch.md) gave 21.147 mJ.
Twenty-four cells met the optimizer's regrowth
criterion during the search. A fractional cell has penalized stiffness,
so binary and fractional compliance can differ in either direction.

For the sleeve both duct pressures and the deformation were recomputed at
each of the 120 updates. Under the initial forces the continuous objective
fell 20.50%. Recomputing the transient on the binary mesh gave a compliance
of 11.456 µJ under the new loads. A 50-update run followed by 70 seeded
updates recovered exactly the same final densities. This sleeve used
the acoustic [duct model](coupling.md). It does not resolve transverse
viscous flow in the liquid.
