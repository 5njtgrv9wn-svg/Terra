# Find internal supports after a wing cut loses clearance

`python -m terra.brace` searches for spars and ribs using loads from a **completed clamped 3-D wing**. It runs structural optimizations and full linear static checks only. It needs no ASTRA installation. Use a new output directory.

```sh
python -m terra.brace runs/volume-impulse-long cases/wing-enclosed-design.json \
  --replace-webs --trials 7 --min-separation 0.95 --pressure-pa 2100 \
  --out runs/brace
```

The [input](../cases/wing-enclosed-design.json) specifies 16 iterations, a 6 mm filter, 76% of the **whole envelope volume** and design loads from step 8,001. `--replace-webs` discards its manual spar and rib lists. Omit the flag to preserve supplied supports throughout the search. The skin, pocket walls and permanent voids always remain locked. Indices are zero-based cell indices. A spar spans the wing at one chord index. A rib crosses the chord at one span index. Both extend through the depth.

## What a trial means

1. Run the ordinary [wing design](topology.md) from the same initial conditions with these supports. Charge their actual volumes, including overlaps only once. Produce a physical Hex8 cut and require a [manifold boundary](manifold.md). The default boundary policy is `repair`.
2. Apply [all archived nodal force snapshots](panel-audit.md), **including startup**, to that physical cut. Reuse original node IDs, including the internal wetted faces. Also apply a separate uniform inward pressure over the exterior. Its default is the freestream dynamic pressure. A specified pressure is a test load in Pa. It neither bounds local pressure nor gets added to the saved force vectors.
3. Require positive projected gaps in both tests and a minimum ratio at least `--min-separation`, default 0.95. One means the rest spacing. A negative result is a linear extrapolation through closure. The screen includes profile pairs for untrimmed skins. Stress peaks are diagnostics, with no material failure criterion.
4. When the cut fails, take the largest shortfall at each chord/span node column under the limiting archived load and the uniform pressure. For a profile pair, allocate the shortfall by the absolute displacement-map weights. Try lines of new material touching those columns. Reject chamber conflicts and over-budget webs before running the optimizer. Prefer lines covering a high share of squared shortfall per unit of additional protected volume. Multiply this score by one plus the fraction of mean strain energy already carried on that line, including the face sheets. The score ranks proposals only. It weights columns equally, so nonuniform spacing can influence the search.
5. Expand layouts closest to passing first. After a pass, try releasing added webs that leave little uncovered shortfall across earlier trials. Each change gets a fresh optimization and both checks. Choose the passing physical cut with the lowest mean compliance. With `response_Hz` the objective is the [harmonic cut tip amplitude](vibration-design.md). The same static gap tests still apply.

## Seven layouts on the sealed wing

The [three-fluid source](enclosed.md#repeat-the-comparisons) contributed 64 post-ramp loads for design and 81 snapshots for the static screen. With the command above, the first four trials added one spar at a time, starting without manual supports. The next two tested whether individual spars could be removed. The last proposal recovered the earlier manual layout. Only trials 3 and 6 passed. Stress is the larger peak over both static tests.

| Trial | Spars | Rib | Solid volume | Snapshot minimum | Pressure minimum | Peak stress (kPa) | Compliance (µJ) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | None | — | 75.83% | −0.1472 | −0.2372 | 1,751.5 | 13.595 |
| 1 | 10 | — | 75.85% | 0.6140 | 0.5841 | 494.5 | 13.504 |
| 2 | 8, 10 | — | 75.91% | 0.9274 | 0.9220 | 124.6 | 13.439 |
| **3** | **5, 8, 10** | **—** | **75.995%** | **0.9874** | **0.9817** | **73.8** | **13.670** |
| 4 | 5, 10 | — | 75.97% | 0.7527 | 0.7306 | 446.0 | 13.654 |
| 5 | 5, 8 | — | 75.95% | 0.6583 | 0.6326 | 1,144.4 | 13.710 |
| 6 | 8, 10 | 13 | 75.82% | 0.9895 | 0.9817 | 116.1 | 13.992 |

Trial 3 used 0.23% more mass than trial 6 (1.9278 vs 1.9234 g) and had 2.30% lower compliance. Compared with trial 0 it **restored 74 cells** (2.405 cm³) and removed 24 (2.267 cm³). The restored cells accounted for just 0.103% of the mean design-load strain energy. Their share rose to 3.30% at startup step 4,500 and 2.46% under the pressure test. Both tests placed the largest restored-cell energy at original cell 553, index (5, 12, 1). These are strain-energy shares under prescribed loads. They do not measure a fraction of total force.

We ran [a fresh coupled simulation of trial 3](enclosed.md#how-the-rebuilt-wings-performed). Its 40,000 steps gave 74.83 kPa peak stress, 27.29% below the 102.92 kPa measured for trial 6 under its own changing fluid loads. Both peak during the inlet ramp. Both exceed the initial hollow wing's 37.40 kPa.

For a tracked source, [including the global peak](topology.md#keep-a-startup-peak-in-the-design-loads)
adds its simultaneous nodal force to the proposed layouts' static design
and clearance checks. The recorded minimum can then come from an event
between two saved frames. The seven-layout comparison above kept the
original snapshot selection.

See [redistribution around the hot spots](sealed-repair.md) and the [subsequent coupled runs](sealed-feedback.md) for a repair that preserves the three spars and the mass budget.

## Using the result

`report.json` lists all trials, their parent layouts, proposals and exclusions. Each successful `trial-NNN/` contains a normal `wing-design` run and `screen.json` with per-snapshot stress and separation. `change` compares each cut to its parent, or to the source for the first cut. `selected.change_from_first` compares the winner with the first cut. Original cell IDs identify actual regrowth and removal. `restored_energy_share` compares volume-integrated strain energies summed over the selected static design loads. `selected.under_initial_critical_loads` checks the winner again at the first cut's worst snapshot and under the uniform pressure.

On success, `selected.json` is a normal case. The selected folder printed by the command can be passed directly to `terra run ... --design`. To use the case in [coupled evolution](enclosed.md#repeat-the-comparisons), start from the original full envelope, including any permanent chambers. The following command **starts new flow simulations** and repeats the clearance screen before each replay.

```sh
terra evolve runs/volume-impulse-long/case.json runs/brace/selected.json \
  --source runs/volume-impulse-long --cycles 2 --out runs/brace-growth \
  --min-separation 0.95 --screen-pressure-pa 2100
```

`--trials` caps optimization attempts, including the initial layout. A failed manifold projection rejects that trial. If no cut passes, the command exits with code 1 and writes `no_feasible_cut_found` without a selected case. `trial_limit` means untested proposals remain. `no_more_proposals` means the heuristic generated no further candidates. Neither proves mathematical infeasibility. Invalid inputs or failed solves are errors. A compact source can guide another cut, but `terra evolve --source` requires a complete initial run from the full envelope.

The [search](../terra/brace.py) is limited to whole webs. It can miss useful combinations or localized supports. It tests independent static equilibria under frozen loads, including for a finite-strain source. Only a new coupled simulation can reveal changed unsteady loads, dynamic amplification and behavior between snapshots. The screen does not check general contact, buckling, fatigue or manufacturing constraints.
