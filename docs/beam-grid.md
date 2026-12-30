# Does the free wing respond differently with a coarser exterior?

Use a single 8 Hz gust of amplitude 0.0002 m/s and release the [cantilever](beam-wing.md) at 24.96312 m/s. This is 90% of the measured speed, where the full 16/c run shows decaying twist with an uncertain combined direction. The growing early amplitudes in the uniform 24/c calculation motivated this follow-up.

**The coarser exterior changes the free response from the first quarter second.** At 16 cells per chord the box and uniform grids give very similar tracked decay rates, yet the box gives 15 times the initial RMS twist. At 24 cells per chord only the uniform grid passes the combined growth check. A fine near-wall box alone does not reproduce the uniform-grid result here.

The [matched-time comparison](beam-clock.md) changes lattice speed to test the step-size sensitivity of the uniform releases.

## Controls set before the box runs

- Retain the same structural mass, stiffness, shape functions, surface mesh, sharp wall, inlet, gust, time step and physical duration within each pair. Compare the uniform lattice to a fine box around the wing with a 2:1 coarser exterior. Keep the physical outer boundaries fixed.
- At 16 and 24 cells per chord compare the [three time windows](beam-growth.md) unchanged. Also run a 32/c box as a sensitivity test. Across levels, both the physical time step and spatial resolution change, as do the box margins. The structure is held fixed. Report the change without extrapolating an order of convergence.
- Compare the upstream velocity, tip displacement, twist, lift coefficient and clamp torque over the initial 0.25 s, from there through 0.8 s and then to 1.5 s. Measure differences on the original physical clock without any phase adjustment. Retain the RMS of each trace as well as the relative difference to avoid confusing an almost absent upstream signal with a large absolute error.
- Check the [two-grid diagnostics](refinement.md) at every synchronization, including signed momentum and mass transfer. Check common source files and identical pilot histories including all eight coordinates, their derivatives and loads. No prefix can establish a growth rate for a failed calculation.

## Four matched releases

The [grid archive](studies/beam-grid.json) contains two pairs, each with identical inlet and gust samples. U denotes a uniform grid and B a fine box with a coarser exterior. The numbers give the cells per chord at the wing. Frequencies and rates use 0.75–1.50 s. Energy is net exterior work divided by twice the time integral of dry mechanical energy. The [combined screen](beam-growth.md#one-rule-for-all-speeds) uses **all three** starts at 0.35, 0.55 and 0.75 s.

| Grid | Cells/chord | Speed (m/s) | Twist (Hz) | Twist (1/s) | Tip (1/s) | Energy (1/s) | Sites covered | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Uniform | 16 | 24.963 | 9.953 | -0.226 | -0.198 | -0.181 | 0 | uncertain |
| Box | 16 | 24.963 | 9.931 | -0.207 | -0.294 | -0.104 | 0 | uncertain |
| Uniform | 24 | 24.963 | 9.407 | 2.169 | 2.185 | 2.100 | 0 | growth |
| Box | 24 | 24.963 | 9.759 | 2.467 | 2.686 | 1.936 | 1370 | uncertain |

![At equal time steps U16-24 decays while U24 grows. B24 has a wide spread in tracked growth and fails the tip fit in all three windows.](figures/beam-sensitivity.png)

The shaded rows are uniform releases sharing a 30.525 µs step. **A** shows all 18 [matched mode fits](beam-tracking.md#matching-grids-at-the-same-speed) per release. Diamonds mark rank 6 over 0.55–1.50 s. The lines span the fits. **B** shows the separate quarter-chord tip fit errors, each ending at 1.50 s. The dashed line is the 20% limit. The right column includes the other checks as well.

- **16 cells per chord.** The tracked shapes match closely, with a dry-mass modal assurance criterion (MAC) above 0.99994. Both reference rates are near −0.22 s⁻¹. U16 misses the early tip criterion at 24.65%. B16 misses the first two tip checks at 48.06% and 20.008%, and its first joint motion and load fit fails.
- **24 cells per chord.** Every joint check fails on B24 and its tip residuals are 33.3%, 29.1% and 27.4%. The [competing modes](beam-tracking.md#b24-has-competing-modes) give rates from −0.800 to +2.858 s⁻¹. In two fits even the signs of growth and [fitted work](beam-tracking.md#where-the-power-changes) disagree. A positive last-window twist rate alone cannot establish growth.

### Response amplitudes

Peaks are the absolute maxima over 1.5 s. The three RMS values use the full histories over 0–0.25, 0.25–0.8 and 0.8–1.5 s, in that order, without shifting, centring or tapering. Tip is vertical displacement at the tip quarter chord. A millidegree (mdeg) is 0.001°. U16-24 adds the [shorter-step control](beam-clock.md) for comparison.

| Run | Peak tip (µm) | Tip RMS (µm) | Peak twist (mdeg) | Twist RMS (mdeg) |
| --- | ---: | ---: | ---: | ---: |
| U16 | 2.176 | 0.9544 / 0.7588 / 0.5431 | 1.062 | 0.5361 / 0.5624 / 0.4962 |
| U16-24 | 2.295 | 0.9964 / 0.8157 / 0.5824 | 1.152 | 0.5798 / 0.6107 / 0.5104 |
| U24 | 15.35 | 1.715 / 1.878 / 6.451 | 25.19 | 0.9713 / 2.578 / 10.74 |
| B16 | 81.16 | 47 / 46.88 / 48.29 | 19.73 | 8.145 / 8.073 / 7.582 |
| B24 | 1401 | 295.6 / 622.6 / 600.6 | 802.6 | 41.47 / 112.9 / 333.3 |

The free wing enters the fit intervals with different motion despite the identical commanded gust within each pair. In the first interval the box-to-uniform RMS twist ratios are 15.2 at 16 cells and 42.7 at 24. They reach 15.3 and 31.0 respectively in the last interval. B24 reaches 0.803° of twist. Its tip displacement RMS falls between the middle and last intervals while its twist RMS nearly triples.

The late upstream vertical velocity RMS changes from 0.156 to 0.166 m/s at 16 cells and from 0.0729 to 0.0131 m/s at 24. This probe also sees the flow around a moving wing. The corresponding relative waveform differences for lift coefficient are 28.3 and 23.9 times the respective uniform norms. For clamp torque they are 15.7 and 32.7 times. These comparisons cannot isolate a cause for the discrepancy.

The archived waveform windows use `start < t <= end + 1e-12` in seconds. On the 49,140-step clock, rounding puts both shared endpoints just above 0.25 and 0.8 s. Each contributes to both adjacent windows. [Removing the duplicate contribution](../tests/test_beam_sensitivity.py) changes the tabulated tip and twist RMS values by less than 0.003%. The fits and screens use separate windows.

### Wall and grid checks

Each release reproduces its own pilot exactly. The common solver sources and dry frequencies match across releases. All steps converged without retries. Only B24 changed wall occupancy, with **1,370 covering and 1,439 uncovering events** and nine fallback links. Each site can contribute more than once. The peak combined section rotation was 0.01404 rad, within the 0.05 rad screen.

B16 and B24 have 16,380 and 24,570 grid synchronizations. Before reconciliation, peak interface mismatches reached 215.4 and 235.2 Pa in pressure and 0.563 and 0.697 m/s in velocity. Signed mass corrections totalled +0.700 and +0.0268 g. Signed impulse corrections in (x, y, z) totalled (−0.2157, +0.000074, −0.2233) and (−0.0749, +0.000532, +0.0956) N·s. These [grid transfer diagnostics](refinement.md) describe exchanges between the two grids. The waveform errors above compare against separate uniform calculations.

A [separate launch comparison](beam-placement.md) varies vertical alignment and removes the transverse gust on each layout to check for motion without a commanded perturbation.

## Repeat

To print both published rate tables and the amplitudes directly from the archives, run the [comparison script](../tools/beam_sensitivity.py). Its optional figure needs Matplotlib. It checks source, trajectory digests, display peaks and full-rate window metadata against the [tracking studies](beam-tracking.md#matching-grids-at-the-same-speed).

~~~sh
python -m tools.beam_grid --study docs/studies/beam-grid.json
python -m tools.beam_sensitivity --out runs/beam-sensitivity.png
python -m pytest -q tests/test_beam_sensitivity.py
~~~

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

Use `--speeds` to change the test speed in whole percentages and `--variants uniform shift` to repeat a matched pair with a half-cell shift in height. The first selected variant is the reference. These comparisons test numerical sensitivity of a free release. Changes in the flow can alter the motion itself. A [prescribed orbit](beam-orbit.md) holds the motion fixed.
