# Does moving the grid change the aerodynamic work?

Move the lattice by one quarter or one half of a cell. Keep the wing, its
prescribed [bending and twisting path](beam-orbit.md), the dry stiffness
and inertia, the fluid time step and the inlet exactly the same. At
16 cells per chord a quarter-cell translation is 4.7625 mm. Positive offsets
raise the grid origin in $z$. All displacements stay in physical space.

For the sharp wall, a positive shift gives a negative mean lift while
the wing is still. A negative shift gives a positive mean lift. Yet the
two displaced grids both add about **50% more energy per period** than
the centred grid. Averaging the mirrored lift biases can hide a large
change in work. These data cannot say which grid gives the correct
energy exchange.

![Work delivered to the same motion and lift with a stationary or moving wing](figures/orbit-registration.png)

The [record](studies/orbit-registration.json) includes the matched
inputs, individual cycles and the reflection checks. The fixed-geometry
lift coefficient is averaged over the second half of the first period,
after the inlet ramp but before motion. That short interval includes
the developing wake. For motion, the table uses periods 4–7. Work is
in µJ per cycle, positive into the structure. The change is relative
to the centred placement of each wall. The nonharmonic fraction is
the cycle mean of the RMS generalized load remaining after removing
the mean and the fundamental, relative to the fluctuating load.

<!-- registrations -->
| Wall | Offset (cell) | Fixed mean lift coefficient | Bending (µJ) | Torsion (µJ) | Net (µJ) | Change (µJ) | Nonharmonic | Site-change steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bao 5 | +0.00 | -0.00000 | -7.084 | -3.282 | -10.366 | +0.000 | 92.97% | — |
| Bao 5 | +0.25 | -0.00335 | -3.053 | -0.632 | -3.685 | +6.681 | 97.08% | — |
| Roma | +0.00 | -0.00000 | +15.601 | -7.002 | +8.599 | +0.000 | 59.50% | — |
| Roma | +0.25 | +0.01849 | -9.152 | -2.058 | -11.210 | -19.809 | 95.02% | — |
| Sharp | -0.25 | +0.03934 | +6.275 | +5.966 | +12.241 | +4.077 | 26.34% | 48 |
| Sharp | +0.00 | -0.00000 | +4.965 | +3.199 | +8.164 | +0.000 | 0.15% | 0 |
| Sharp | +0.25 | -0.03934 | +6.306 | +5.919 | +12.224 | +4.060 | 26.35% | 48 |
| Sharp | +0.50 | -0.00000 | +24.342 | -2.377 | +21.964 | +13.800 | 0.08% | 0 |
<!-- /registrations -->

### What changed at the sharp wall?

For the sharp wall, **a half-cell shift has almost no static lift bias**
and no changes in the set of solid sites. It still gives 21.964 µJ,
2.69 times the centred estimate. The number of sites inside the wing is
now 960 instead of 1,408. Neither a nearly symmetric lift curve nor
a constant number of solid sites guarantees an accurate pitching moment.

A positive quarter-cell shift reverses the mean sign for Roma, from
+8.599 to −11.210 µJ. It weakens the mean energy loss for Bao 5.
Individual diffuse cycles vary appreciably, and only one direction
of translation is available for each diffuse wall. The individual
cycle markers in the figure show how these means were obtained.

The centred placement of the sharp wall holds 1,408 sites inside the wing throughout
the scored interval. For each quarter-cell shift the count fluctuates
between 1,402 and 1,408. In four periods each wing covers 24 sites
and releases 24. Exactly 48 time steps have a change. The body motion
is tiny relative to one spacing. Moving the lattice changes the
intersections even at times when the set of solid sites is constant.
The study does not attribute the whole work difference to the 48 events.

The mean of the two quarter-cell sharp work estimates is 12.233 µJ, against
8.164 µJ at the centre. The negative shift gives 12.248 down to
12.236 µJ over the four cycles. The positive shift rises from 12.217
to 12.230 µJ. The fixed-geometry lift bias is roughly 45 times the
RMS lift variation on the moving centred wing. For the longer
centred records see the [directional work check](orbit-dense.md).

## Match reflected phases

For a periodic, reflection-symmetric state the lift on one placement
at phase $\phi$ should cancel the lift at $-\Delta z$ half a turn
later. Drag has the same sign. With the mode basis and the geometry
used here, the eight generalized loads change sign. These relations
test the response of the whole flow. Ongoing startup transients or a
wake with broken symmetry can spoil the match even with an exact wall.

Compare the two samples **within each period**, wrapping at the period
boundary. There are 3,316 native samples per cycle. The rows at zero
offset use the same run as its own partner. The +0.25 sharp row uses
the −0.25 run. The reflection check requires an even sample count
and both physical placements. The plotted moving means do not enter
the phase matching.

<!-- reflections -->
| Wall and offset | Lift RMS difference | Relative to lift variation | Repeating higher harmonics | Between cycles | Drag RMS difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Roma      0.00 | 0.002837 | 129.5876% | 25.02% | 74.98% | 0.0009011 |
| Sharp      0.00 | 1.673e-08 | 0.0019% | 30.66% | 67.84% | 3.92e-07 |
| Sharp    +0.25 | 1.622e-06 | 0.1654% | 12.59% | 35.13% | 2.973e-07 |
| Bao 5      0.00 | 0.003127 | 89.8773% | 2.14% | 97.86% | 0.0009991 |
<!-- /reflections -->

The two RMS differences are in lift and drag coefficient units. Divide
the lift difference by the square root of the mean of the two lift
variances for the relative column. This quantity can exceed 100%.
The last two percentages describe shares of the **squared** lift
difference. To compute them, let $d_{jp}$ be the signed difference
in cycle $j$ at sample $p$. Average $d$ at fixed phase. Split this
average into a constant, a first harmonic and the remaining harmonics.
The last component $d_{jp}-\bar d_p$ varies between cycles. These four
orthogonal pieces close the mean square without a fit. The archived
record retains each piece. On a centred placement the lift difference
is the sum of two opposite phases, which cancels the first harmonic
algebraically.

For Roma, 75.0% of the squared discrepancy comes from differences
between cycles. For Bao 5 this rises to 97.9%. The mean contributes
less than 0.01% of either discrepancy. On the sharp wall the reflected
lift discrepancy is very small in absolute terms. Its percentage
breakdown therefore has little physical significance.

## Reproduce

Use a single [ASTRA build](../README.md#add-astra-for-physical-time-flow)
and preserve the path and time settings. Run every command first
with `--pilot` and a different output directory to measure cost.
The full comparisons below run serially.

```sh
set --
for wall in roma sharp bao5
do
    name=runs/orbit-$wall-16
    python -m tools.beam_orbit --wall "$wall" --level 16 --out "$name"
    set -- "$@" "$name"
done
for offset in -0.25 0.25 0.50
do
    name=runs/orbit-sharp-16-z$offset
    python -m tools.beam_orbit --wall sharp --level 16 --offset "$offset" --out "$name"
    set -- "$@" "$name"
done
for wall in roma bao5
do
    name=runs/orbit-$wall-16-z0.25
    python -m tools.beam_orbit --wall "$wall" --level 16 --offset 0.25 --out "$name"
    set -- "$@" "$name"
done
python -m tools.orbit_registration "$@" --out runs/registration.json
python -m tools.orbit_registration_plot runs/registration.json --plot runs/registration.png
python -m pytest -q tests/test_orbit_registration*.py
```

The [collector](../tools/orbit_registration.py) rejects mixed clocks,
different dry operators, changed trajectories and missing centred
controls. To check the published data and regenerate both tables
without running ASTRA, use `python -m tools.orbit_registration_plot docs/studies/orbit-registration.json`.
