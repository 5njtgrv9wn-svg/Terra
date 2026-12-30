# Follow the wall position through a change of grid

The [paired grid test](beam-grid.md) at 24.96312 m/s gives different motion when the outer grid is coarsened. Even in the first quarter second, the refined-box twist RMS at 24 cells per chord is over 40 times the uniform value. With a small prescribed gust, a small uncommanded load can change the subsequent motion. These comparisons precede any claim about physical damping.

## Geometry of the discrepancy

The uniform grid has an even number $N_z$ of vertical sites. With zero shift the mid-plane lies at fine index $(N_z-1)/2$. The coarser grid coincides with every second fine site. Its coincident fine indices are even, as are the inclusive ends of the fine box. The box can then be slightly off center in the vertical direction even for a symmetric airfoil and a centered uniform lattice.

| Cells per chord | Uniform mid-plane index | Fine-box vertical bounds | Center of box | Box offset in fine spacings |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 23.5 | 10 through 36 | 23 | −0.5 |
| 24 | 35.5 | 22 through 50 | 36 | +0.5 |
| 32 | 47.5 | 30 through 66 | 48 | +0.5 |

With `offset_dx = 0.5` the same wing lies at index 23, 35 or 47. This changes the relative placement of the sharp surface and the sites while keeping the physical wall and loading unchanged. The 16-cell box is now centered vertically. The other two are displaced by a whole fine interval. Changing the sign to −0.5 places those two boxes at the mid-plane. The vertical boundary is periodic. An exact reflection test must check the refinement layout and the physical surface together.

## Additional controls

The 16-cell shifted uniform releases were planned in the [physical-clock experiment](beam-clock.md). After observing the 24-cell box response, extend the comparisons as follows.

- Compare the same gust at 24 cells per chord with a half-cell shift. Preserve the physical timing of the command, angular limit, windows and direction rules. Track site crossings and any failed steps.
- Compare 24 and 32 cells per chord over the same 65,520 time steps. Include the 24-cell box on this clock. Report lattice Mach and density excursions. The spatial spacing and lattice speed are still linked.
- For a refinement check compare the centered vertical box and a deliberately displaced box. Inspect the force histories from the initial ramp as well as after the pulse. Use zero-gust controls to test whether a load develops without prescribed vertical forcing.
- Do not fit two incomplete histories or form a speed bracket from a shift in grid position. Compare shared histories at identical sample instants. The acceleration, tip, lift, torque and twist data at different grid positions come from independent closed-loop simulations.


## Test the first quarter second

With the same [ASTRA build](../README.md#add-astra-for-physical-time-flow) used throughout, generate a half-cell-shifted pair for each box at 16 and 24 cells per chord, two unshifted controls with a streamwise inlet ramp and zero vertical gust, and the corresponding gust cases. Here `still` denotes zero commanded transverse velocity. The structure can move freely in every case.

```sh
python -m tools.beam_placement --generate runs/position-input
for src in runs/position-input/pilot-*.json
do
    id=$(basename "$src" .json)
    terra run "$src" --out "runs/$id"
done
```

Inspect the cost of these short runs before continuing.

```sh
for src in runs/position-input/position-*.json
do
    id=$(basename "$src" .json)
    terra run "$src" --out "runs/$id"
done
python -m tools.beam_placement --runs runs --out runs/position-study.json
```

The [audit](../tools/beam_placement.py) checks the entire recorded endpoint and work history, dry operator, fluid settings and pilot prefix. If an unshifted gust case is absent, it can reuse the first 0.25 s of the original [uniform and box runs](beam-grid.md). The underlying case must be identical except for total steps and number of saved fields. Recording checks then cover the full source and reported displacement, torque, lift, twist, probe, site counts and residuals use the first 0.25 s. Differences use the two actual waveforms on the same physical clock. They do not assume linear superposition.
