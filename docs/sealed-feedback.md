# When a lighter wing traps air

The [first design](enclosed.md#how-the-rebuilt-wings-performed) reduced both mass and tip motion but doubled maximum stress. We moved some material to the stressed bays and ran the whole startup again from rest. The best of the two repairs tested with live flow **saved 16.22% of the solid mass, reduced peak tip motion by 17.55% and brought peak stress back to within 1% of the original**. Filling the new enclosed spaces with air changed **which cell** carried the largest stress.

![Five releases, showing startup stress, tip motion, front and aft pressure and mean pressure in the five trapped regions](figures/sealed-feedback.png)

| Layout | Mass (g) | Peak stress (kPa) | Time (ms) | Cell | Peak tip (mm) | Least spacing ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original hollow wing | 2.300714 | 37.404 | 9.240 | 1092 | 1.2447 | 0.989594 |
| Automatic supports | 1.927798 | 74.833 | 9.418 | 1128 | 1.0149 | 0.987363 |
| Whole posts | 1.924882 | 41.012 | 9.208 | 266 | 1.0443 | 0.989578 |
| Six forward cells | 1.927495 | 37.061 | 9.188 | 266 | 1.0262 | 0.989599 |
| Six cells with trapped air | 1.927495 | 34.837 | 9.378 | 1115 | 1.0305 | 0.989599 |

Each row uses 40,000 accepted steps of 2 µs. The peak time and original element ID refer to the largest von Mises stress over all eight integration points in every retained element at **every** step. The absolute tip maximum and least spacing can occur at different times. Spacing is the minimum projected interval through the thickness divided by its original length. The imposed limit was 0.95. Displacements use the physical scale. Mass in the table counts the solid only.

[Inspect these five states offline](sealed-example.md) at the actual peak time. The viewer identifies each original cell and its contribution to the section bending moment, torque and shear.

## Which comparison answers which question?

1. **Remove material.** In a 12 × 16 × 6 design grid the hollow reference occupies 1,086 cells. The [automatic search](brace.md) keeps 927, including three spars. Its critical point moves to the trailing skin. Using only mean compliance under the 64 post-ramp loads left the early pressure surge out of the objective. [Including that one earlier load](peak-design.md) in a separate run reduces the 74.83 kPa peak to 42.16 kPa.
2. **Rebuild the load path.** Two [searches on saved loads](sealed-repair.md) preserve the original skin, chamber walls and spars. Moving whole posts restores four net cells. Its live peak remains 9.65% above the hollow wing's. The other repair removes 9 cells and restores 15, with less total volume. Its six forward cells give the design its name. This cut lowers peak stress by 50.47% relative to automatic supports. Its peak tip motion rises 1.12%, and its tip standard deviation in the final 40 ms rises 3.23%. These are tradeoffs at the same fixture and inlet.
3. **Change only the fluid in the new spaces.** In the first four releases any unassigned internal surfaces see zero traction. The last release repeats the fourth solid with an independent air state in each of its five extra cavities. Peak stress falls 6.00%, peak tip motion rises 0.416% and the late tip standard deviation rises 1.44%. At 9.378 ms the maximum is in cell 1115, integration point 6. Without the air it was cell 266, point 6 at 9.188 ms. This step changes the pressure boundary conditions. Counting that further stress reduction as a benefit of the topology alone would conflate the two effects.

## Eight fluid regions and one solid

An 80 mm chord, 160 mm span foam wing is clamped at its root. The sharp-wall exterior uses ASTRA at 7.5 m/s, 5° incidence, Reynolds number 40,000, 16 cells per chord, a 16 ms inlet ramp and a 0.3 m/s gust at 37.5 Hz. Two independent viscous chambers start at +60 and −30 Pa gauge. For each trial the exterior supplies an endpoint load, the two enclosed grids supply their [step impulses](enclosed.md), and each extra [acoustic chamber](pockets.md) supplies its own wall force. One full linear solid responds to the assembled loads. All regions have to converge at the same physical step before their states advance.

The five extra volumes contain 14.45 mg of gas at 1.2 kg/m³. They start at zero gauge pressure with sound speed 343 m/s. A flood fill on the parent mesh defines each irregular volume. Together they add 153 fluid elements and 413 pressure nodes. The names use the lowest original cell index in each volume.

| Region | Elements | Volume (cm³) | Highest mean gauge pressure (Pa) | First rigid-wall acoustic frequency (kHz) | Modes above Nyquist |
| --- | ---: | ---: | ---: | ---: | ---: |
| gas104 | 9 | 0.802 | 19.92 | 6.40 | 2 |
| gas163 | 54 | 5.643 | 324.94 | 4.09 | 4 |
| gas589 | 19 | 2.039 | 182.44 | 6.30 | 0 |
| gas649 | 20 | 2.315 | 209.30 | 6.11 | 0 |
| gas871 | 51 | 1.241 | 17.89 | 1.09 | 75 |

All five releases converged with at most five subiterations in an accepted step. The automatic supports required one geometry retry. The other four releases required none. In the last release, across the full 80 ms, the eight work increments summed to the solid increment to within 9.8 × 10⁻²³ J per step. The maximum relative structural energy imbalance was 1.21 × 10⁻¹⁰. These checks address transfer and the mechanical energy balance. They do not establish the accuracy of the pressure distribution.

At 2 µs the Nyquist frequency is 250 kHz. Although the lowest acoustic modes have at least 78 samples per cycle, 81 higher rigid-wall modes lie above Nyquist. The linear acoustic model assumes a sealed reference surface and omits heat exchange, viscosity and leakage in the five new spaces. Stiffness-proportional structural damping is 1% at 61.77 Hz. Its suppression of rapid motion matters when interpreting stress peaks. The large early peak also depends on the inlet startup. The spacing check cannot exclude buckling or general self-contact. Treat the five histories as a coupled **numerical comparison** on this mesh, with no allowable-stress or fatigue conclusion.

[Halving the time step and the interior lattice spacing](trapped-resolution.md) changes the peak stress reduction from 6.00% to 5.66%. The largest stress with trapped air shifts between opposite skins in the same column.

An [independent replay](trapped-replay.md) assembles the acoustic and solid matrices together. With a common set of prescribed outer and chamber loads it recovers the change in critical cell and a 6.17% stress reduction. The pressure fluctuations within individual cavities are more sensitive to how often the loads were saved.

## Read or reproduce

The [archived comparison](studies/sealed-feedback.json) includes full-step extrema, forces and energy checks, a reduced time trace retaining critical steps, input hashes and the comparison with each preceding geometry. It can reproduce the figure and table without ASTRA.

```sh
python -m tools.repair_report --study docs/studies/sealed-feedback.json \
    --plot runs/feedback.png
```

For a new simulation, first follow [the three-grid study](enclosed.md#repeat-the-comparisons) and [the repair searches](sealed-repair.md) including both coupled runs at the end of that page. Use the new `runs/sealed-comparison.json` throughout so the binary designs and loads match. Generate the filled case and two short prefixes. The prefixes check that the first 120 history rows of both full runs agree byte for byte with the current build. The archived dry runs predate the addition of irregular cavities and new force timing labels. This startup check only covers the common prefix.

```sh
terra fill runs/automatic/case.json --design runs/repair-6 --out runs/air.json
python - <<'PY'
import json
from pathlib import Path
for name, src in [("dry", "automatic/case.json"), ("air", "air.json")]:
    case = json.loads((Path("runs") / src).read_text())
    case.update(steps=120, snapshots=2)
    Path("runs/prefix-" + name + ".json").write_text(json.dumps(case))
PY
for id in prefix-dry prefix-air air
do
    terra run "runs/$id.json" --design runs/repair-6 --out "runs/$id"
done
terra view --section-forces runs/air --out runs/air.html
for cut in sealed-repair repair-6
do
    python -m tools.repair_feedback runs/volume-impulse-long runs/brace runs/automatic \
        "runs/$cut" "runs/$cut-flow" --dry runs/sealed-comparison.json \
        --out "runs/$cut-pair.json"
done
python -m tools.trapped_feedback runs/repair-6-flow runs/air runs/repair-6 \
    runs/prefix-dry runs/prefix-air --out runs/air-pair.json
python -m tools.repair_report --pairs runs/sealed-repair-pair.json \
    runs/repair-6-pair.json runs/air-pair.json --dry runs/sealed-comparison.json \
    --out runs/feedback.json --plot runs/feedback.png
```

The [join](../tools/repair_report.py) requires identical shared trajectories and an exact design match between each dry screen and its corresponding moving wing. A re-run on a different machine or build should use its own reports end to end.
