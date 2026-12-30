# One extra load changes the supports

**Including the early pressure surge in the optimization lowered peak stress by 43.66% in a fresh three-flow simulation.** It also increased peak tip motion by 10.87%. The two cuts differed in mass by just 0.029%.

![Startup stress and 80 ms of tip motion, affected columns through the wing thickness and compliance by load set](figures/peak-design.png)

## What changed

The [hollow wing](enclosed.md) reached its largest stress at 9.240 ms, on step 4,620. The ordinary selection starts after the 16 ms ramp. All 64 later load cases miss this event. For the second optimization we supplied the exact simultaneous nodal load saved at the critical step, including all three regions. This one case has a weight of 1/65 and accounts for 14.18% of summed compliance on the first cut.

Both cuts use the same protected skin, two chambers, three spars, 6 mm filter, 16 design iterations and 76% volume ceiling. The second removes 24 cells and restores 23 relative to the first. Each design is reassembled as a new solid. Static compliance is $F^T K^{-1} F$ on that physical solid under each **unchanged source load**, before any rerun.

| Design loads | Mass (g) | Early load (µJ) | Mean of later 64 (µJ) | Mean of all 65 (µJ) | Largest static stress (kPa) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Later loads | 1.927798 | 144.501 | 13.670 | 15.683 | 73.956 |
| Include early peak | 1.927239 | 85.164 | 14.528 | 15.614 | 41.827 |

Mean compliance over the same 65 loads falls just 0.44%. Compliance on the later loads **increases by 6.27%**. Both static stress screens use all 81 saved states plus the early peak. The separate 2,100 Pa uniform-pressure check gives 73.791 and 57.885 kPa respectively. Both designs pass the 0.95 local spacing screen. These tests do not constrain dynamic stress.

## Return each cut to the flow

The [exterior and both enclosed grids](sealed-feedback.md#eight-fluid-regions-and-one-solid) start again from rest. Unassigned cavities in the two cuts carry zero traction. The outside and both viscous chambers exchange loads and motion with the solid at each of 40,000 steps of 2 µs.

| Layout | First dry mode (Hz) | Peak stress (kPa) | Time (ms) | Cell | Peak tip (mm) | Tip SD over last 40 ms (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hollow source | 54.374 | 37.404 | 9.240 | 1092 | 1.2447 | 0.5425 |
| Later loads | 62.537 | 74.833 | 9.418 | 1128 | 1.0149 | 0.4566 |
| Include early peak | 59.677 | 42.158 | 10.172 | 1092 | 1.1252 | 0.5268 |

Peak stress uses all integration points and accepted steps. The second cut shifts the maximum back toward midspan on the trailing skin. Its peak occurs 0.932 ms later than on the source. Its late tip standard deviation rises 15.38% relative to the first cut as its first dry frequency falls 4.57%. This is a short gust response. It cannot locate flutter or establish a fatigue limit.

The additional state targets a real weakness but still leaves the highest stress 12.71% above the original hollow wing. A [local repair with a separate static screen](sealed-feedback.md) did better at similar mass. That design was selected using additional information about highly stressed cells.

## Inspect or repeat

The [archive](studies/peak-design.json) contains the selected cells and steps, applied-load identifiers, both screens, peak records, reduced traces and full-history comparisons. Regenerate the figure with the plots extra.

```sh
python -m tools.wing_screen_plots event docs/studies/peak-design.json --out runs/peak-design.png
```

Start with `runs/volume-impulse-long` from the [three-flow setup](enclosed.md#repeat-the-comparisons). Make the two cuts against that exact source. Inspect the static clearance check before each coupled release.

```sh
python - <<'PY'
from pathlib import Path
import json
case = json.loads(Path("cases/wing-global-peak.json").read_text())
del case["include_global_peak"]
Path("runs/later.json").write_text(json.dumps(case))
PY
terra run runs/later.json --source runs/volume-impulse-long --out runs/late-cut
terra run cases/wing-global-peak.json --source runs/volume-impulse-long --out runs/peak-cut
python -m tools.peak_design runs/volume-impulse-long runs/late-cut runs/peak-cut \
    --out runs/design-screen.json
for id in late peak
do
    terra run runs/sealed-inputs/volume-impulse-long.json --design "runs/$id-cut" \
        --out "runs/$id-release"
done
python -m tools.peak_design runs/volume-impulse-long runs/late-cut runs/peak-cut \
    --flows runs/late-release runs/peak-release --out runs/peak-design.json
terra view --at-peak --section-forces runs/volume-impulse-long runs/late-release \
    runs/peak-release --out runs/peak-comparison.html
```

The [audit](../tools/peak_design.py) checks identical design controls, exact force arrays before and after node compaction, recomputed compliance, peak inclusion, spacing, binary mesh identity and the coupled histories. See [load selection](topology.md#keep-a-startup-peak-in-the-design-loads) for duplicate events and restart segments.
