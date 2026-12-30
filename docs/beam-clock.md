# Same wing, same step size, different grids

The [90% release](beam-tracking.md#matching-grids-at-the-same-speed) at 24.96312 m/s has a decaying twist at 16 cells per chord and a growing twist at 24. Neither sharp-wall run changes which lattice sites lie inside the structure. Both the time step and the spatial grid changed. This experiment fixes one at a time. The comparison plan below was set after seeing the sign reversal and before measuring the new full releases.

## Controls

Each identifier specifies a grid followed by the resolution whose time step to use. The unshifted uniform grids are `u`, the uniform grids with a half-cell vertical shift are `z`, and locally refined grids are `b`. For example, `u16-24` uses 16 cells per chord and the clock from the 24-cell case. All runs have the same clamped structural basis, dry inertia and stiffness, 0.0002 m/s gust, physical viscosity and speed. A letter change alone alters the near-wall placement or outer grid. None changes the motion by prescribing it.

| Comparison | Quantity held fixed | What changes |
| --- | --- | --- |
| `u16-16` to `u16-24` to `u16-32` | Interior and exterior grid, wall placement | Step size, lattice velocity and collision scaling |
| `u16-24` to `u24-24` | Physical time step, every sample in the inlet ramp and gust | Cells per chord, lattice velocity, location of the wall relative to nearby sites |
| `u16-16` to `z16-16` and `u16-24` to `z16-24` | Step size, spatial resolution and prescribed inflow | Half-cell vertical shift of the initial wall |
| `z16-16` to `z16-24` | Shift and spatial grid | Time step and lattice scaling for the same shifted geometry |

For each grid of spacing $\Delta x$ choose the lattice velocity $u_\ell=U\Delta t/\Delta x$. The clocks for labels 16, 24 and 32 have 32,760, 49,140 and 65,520 steps in 1.5 s. Shortening the time step also changes lattice Mach number and the dimensionless molecular viscosity $\nu\Delta t/\Delta x^2$. The numerical collision and subgrid treatment can respond to these changes. This is a sensitivity test, without an assumed convergence order.

## Checks fixed before comparison

1. Match a 128-step pilot for each 16-cell case or an 80-step pilot for each finer case. Require exact equality of the early CSV records, modal positions, velocities, accelerations, generalized forces and initial operators. Check common solver sources and dry frequencies.
2. Retain the [same three windows](beam-growth.md#one-rule-for-all-speeds), single-channel and joint fits, crest rates, energy check, angle limit and direction rules. Count covered and released sites, retries and fallback links.
3. At equal time steps require identical physical times, inlet speed and gust at every step. Compare the unshifted waveforms for 0–0.25 s, 0.25–0.8 s and 0.8–1.5 s. For equal grids under different clocks, sample only their common instants. The shared sample count is the greatest common divisor of the two step counts. Report the change in the prescribed inlet at those instants because the discrete ramp length is rounded. Do not interpolate, time-shift or infer frequencies from the reduced records.
4. Report disagreements regardless of sign. An uncertain station stays uncertain. Even an unchanged sign at matched time step would leave wall resolution and lattice scaling coupled.

## Reproduction

Use the [ASTRA installation](../README.md#add-astra-for-physical-time-flow). The [generator](../tools/beam_clock.py) writes new and baseline cases together. The two baseline inputs coincide with the uniform [grid experiment](beam-grid.md). Reuse completed baseline runs only with the same solver build and pilot. Otherwise run all in fresh folders.

```sh
set -- u16-16 u16-24 u24-24 u16-32 z16-16 z16-24
python -m tools.beam_clock --generate runs/clock-inputs --controls "$@"
for input in runs/clock-inputs/pilot-*.json
do
    key=$(basename "$input" .json)
    terra run "$input" --out "runs/$key"
done
```

Inspect the pilots before proceeding. To test just the first matched-clock comparison, supply the first three codes to both commands.

```sh
for input in runs/clock-inputs/*.json
do
    key=$(basename "$input" .json)
    case "$key" in pilot-*) continue ;; esac
    terra run "$input" --out "runs/$key"
done
python -m tools.beam_clock --runs runs --controls "$@" --out runs/clock.json
python -m tools.beam_clock --study runs/clock.json
```
