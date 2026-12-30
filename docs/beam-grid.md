# Does the free wing respond differently with a coarser exterior?

Use a single 8 Hz gust of amplitude 0.0002 m/s and release the [cantilever](beam-wing.md) at 24.96312 m/s. This is 90% of the measured speed, where the full 16/c run shows decaying twist with an uncertain combined direction. The growing early amplitudes in the uniform 24/c calculation motivated this follow-up.

The [matched-time comparison](beam-clock.md) changes lattice speed to isolate the step-size sensitivity of the uniform releases.

## Controls set before the box runs

- Retain the same structural mass, stiffness, shape functions, surface mesh, sharp wall, inlet, gust, time step and physical duration within each pair. Compare the uniform lattice to a fine box around the wing with a 2:1 coarser exterior. Keep the physical outer boundaries fixed.
- At 16 and 24 cells per chord compare the [three time windows](beam-growth.md) unchanged. Also run a 32/c box as a sensitivity test. Across levels, both the physical time step and spatial resolution change, as do the box margins. The structure is held fixed. Report the change without extrapolating an order of convergence.
- Compare the upstream velocity, tip displacement, twist, lift coefficient and clamp torque over the initial 0.25 s, from there through 0.8 s and then to 1.5 s. Measure differences on the original physical clock without any phase adjustment. Retain the RMS of each trace as well as the relative difference to avoid confusing an almost absent upstream signal with a large absolute error.
- Check the [two-grid diagnostics](refinement.md) at every synchronization, including signed momentum and mass transfer. Check common source files and identical pilot histories including all eight coordinates, their derivatives and loads. No prefix can establish a growth rate for a failed calculation.

## Repeat

The [generator](../tools/beam_grid.py) writes each pilot and its full case. The 16/c prefix is 128 steps and the other prefixes are 80 steps. Use a single solver build for all of them. Run the pilots first, inspect time and memory, then run the longer cases. The shell loop assumes a clean input and result directory.

```sh
python -m tools.beam_grid --generate runs/grids --levels 16 24
python -m tools.beam_grid --generate runs/grids32 --levels 32 --variants box
for src in runs/grids*/pilot-*.json
do
    id=$(basename "$src" .json)
    terra run "$src" --out "runs/$id"
done
for src in runs/grids*/cantilever-*.json runs/grids*/grid-beam-*.json
do
    test -f "$src" || continue
    id=$(basename "$src" .json)
    terra run "$src" --out "runs/$id"
done
python -m tools.beam_grid --runs runs --levels 16 24 --out runs/beam-grid.json
python -m tools.beam_grid --runs runs --levels 16 24 32 --variants box \
    --out runs/beam-box.json
```

Use `--speeds` to change the test speed in whole percentages and `--variants uniform shift` to repeat a matched pair with a half-cell shift in height. The first selected variant is the reference. These comparisons test numerical sensitivity of a free release. Changes in the flow can alter the motion itself, in contrast with a [prescribed orbit](beam-orbit.md).
