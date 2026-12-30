# How sensitive is the trapped-air result?

The air-filled wing had **6.00% lower peak stress** than the same solid with its five newly cut spaces unfilled. Halving both the time step and the two viscous chambers’ cell size gives **5.66% lower stress**. On both grids, filling the cavities moves the critical point from the forward interior to the same aft column. Which skin leads depends on the resolution.

![Four releases over 16 ms with simultaneous stresses on both skins and differences at common times](figures/trapped-resolution.png)

| Time step | Extra spaces | Peak (kPa) | Time (ms) | Cell | Peak tip (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 µs | Unfilled | 37.061 | 9.188 | 266 | 0.75071 |
| 2 µs | Air | 34.837 | 9.378 | 1115 | 0.75240 |
| 1 µs | Unfilled | 37.427 | 8.651 | 266 | 0.79332 |
| 1 µs | Air | 35.309 | 8.125 | 1110 | 0.79483 |

Only the first **16 ms** are common. The [80 ms study](sealed-feedback.md) includes larger tip excursions later. Each table maximum uses every accepted step on its own clock. The plotted history differences use 8,000 coincident times, with the norm of each difference divided by the norm of the 2 µs series. No phase alignment was applied.

## The two sides of a web

The forward interior element is at index (2, 12, 2) in chord, span and thickness order, starting at zero. Cells 1110 and 1115 are at (11, 9, 0) and (11, 9, 5). At the first filled maximum the two skins carry 34.561 and 34.837 kPa. At the refined maximum they carry 35.309 and 34.614 kPa. These simultaneous values differ by 0.79% and 1.97% of the larger stress. Comparing each element’s own maximum makes the difference even smaller, since their peaks occur at different times. Both skins warrant inspection.

The largest mean gauge pressure in gas163 changes from 324.94 to 328.20 Pa. The tip difference between clocks is 6.11% in the filled case. This exceeds the small effect of filling on the absolute tip maximum, +0.224% and +0.190% respectively. Avoid using the latter change to rank the designs.

## What changed between the pairs

Both calculations start from rest on the same [repaired wing](sealed-repair.md) with 933 active elements. Both have the exterior and two sealed viscous regions. The filled versions add five acoustic volumes. The number of active fluid sites initially changes from 3,127 and 1,632 to 24,072 and 12,827 as chamber spacing decreases from 1.1882 to 0.5941 mm. The exterior stays at 16 cells per chord. Halving its lattice speed halves the physical time step and changes its numerical compressibility. Ramp duration and physical fluid properties stay fixed. The solid and acoustic meshes stay fixed.

This paired change cannot separate time discretization, exterior compressibility and interior refinement. With the 1 µs clock the number of rigid-wall modes above Nyquist drops from 81 to 28, all remaining in gas871. The [prescribed-load replay](trapped-replay.md) separately tests the acoustic and solid equations at shorter steps. None of these comparisons gives a mesh-independent stress bound.

## Repeat the comparison

The [archive](studies/trapped-resolution.json) includes grid sizes, source hashes, peak rankings, matched-time errors and reduced display traces. With the plots extra, regenerate the figure directly.

```sh
python -m tools.wing_screen_plots resolution docs/studies/trapped-resolution.json \
    --out runs/resolution.png
```

For new flow results, first generate `runs/air-pair.json` in the [80 ms comparison](sealed-feedback.md#read-or-reproduce). Keep the same source checkout, binaries and cut throughout. Generate two short prefixes and inspect them before the full 16,000 steps.

```sh
python - <<'PY'
import json
from pathlib import Path
from tools.trapped_resolution import refined
for key, file in [("dry", "automatic/case.json"), ("gas", "air.json")]:
    cfg = refined(json.loads((Path("runs") / file).read_text()))
    for prefix in ["", "pilot-"]:
        out = Path("runs") / f"{prefix}{key}-s6-half.json"
        out.write_text(json.dumps(dict(cfg, steps=120, snapshots=2) if prefix else cfg))
PY
for id in pilot-dry-s6-half pilot-gas-s6-half dry-s6-half gas-s6-half
do
    terra run "runs/$id.json" --design runs/repair-6 --out "runs/$id"
done
python -m tools.trapped_feedback runs/dry-s6-half runs/gas-s6-half runs/repair-6 \
    runs/pilot-dry-s6-half runs/pilot-gas-s6-half --out runs/gas-fine.json
python -m tools.trapped_resolution runs/air-pair.json runs/gas-fine.json \
    --dry repair-6-flow dry-s6-half --filled air gas-s6-half --out runs/gas-steps.json
```

The [comparison](../tools/trapped_resolution.py) checks the design, software, fluid definitions, clocks, geometry and binary envelope identities. It refuses a whole-run critical state or a reported leading cell maximum outside the common interval. A new case with a larger peak later will need a fresh envelope over the common interval.
