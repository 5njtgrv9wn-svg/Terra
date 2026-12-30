# Can a free response identify the measured flutter mode?

[The measured rigs](sodja.md) set the mass, stiffness, damping and comparison targets before the flow runs. Here ASTRA cuts the moving wall into lattice links. The computational section repeats one plane in the span direction. One cycle of a 10 Hz vertical gust of amplitude 0.03 m/s ends at 0.10 s. Measurements start at 0.30 s and end at 1.80 s. The calculations use atmospheric properties from the standard atmosphere, an open domain and two moving support coordinates. They omit end gaps, tunnel walls, nonuniform spanwise flow and wing elasticity.

![Frequency, phase and growth of the leading common mode in three rigs](figures/rig-controls.png)

## Gjerek quarter-chord rig

[The experiment](sodja.md#the-gjerek-quarter-chord-case) shows decay, approximate neutrality and growth at 8.6, 9.0 and 9.6 m/s respectively. A single positive rate at 9.6 m/s cannot establish the transition. The table reports growth in s⁻¹. The last column spans both windows and all three model orders at 9 m/s. A dash means the comparison is unavailable.

| Cells per chord | 8.6 m/s | 9 m/s | 9.6 m/s | Frequency at 9 m/s (Hz) | Rate range at 9 m/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | −0.763 | −0.704 | −0.598 | 4.212 | −0.724 to −0.703 |
| 32 | −1.121 | −1.105 | −1.078 | 4.020 | −1.266 to −1.102 |
| 64 | +0.377 | +0.575 | +0.577 | 3.779 | +0.401 to +0.577 |
| 96 | — | +0.233 | — | 4.133 | +0.170 to +0.241 |
| 128 | +0.177 | +0.227 | +0.911 | 4.301 | +0.124 to +0.280 |

At 64 cells the reference speed gives +0.575 s⁻¹ again at half the time step, +0.414 with a quarter-cell shift and +1.286 at one tenth the gust amplitude. The shorter step has a different growth sign in at least one other fit. The joint response includes competing modes. The last two grid levels approach each other in the principal growth estimate, but the frequency still changes by 4.1% and neither fit gives a stationary oscillation.

The 128-cell runs do not reproduce the experimental transition. At 8.6 m/s the main fit gives positive growth and the energy rate is +0.060 s⁻¹, while the measured oscillation decays. At 9.6 m/s both the main fit and the energy trend give growth. The two off-centre runs have competing modes and large fit residuals. These signs are insufficient for locating flutter.

At 128 cells and 9 m/s peak post-pulse pitch is 0.100° and peak plunge is 50.8 µm. Plunge receives 5.744 µJ while pitch returns 3.777 µJ. The net 1.967 µJ from the fluid exceeds the 1.690 µJ structural dissipation. Mean mechanical energy increases from 0.922 to 1.252 µJ between the first and final quarters of the interval. This gives an independent amplitude growth estimate of +0.136 s⁻¹. Phase and frequency refer to the computed mode. The reference paper supplies only the envelope trend at these speeds.

## Sodja rigs

Measured pitch lags downward plunge by about 20°. For configuration 1 at 15.3 m/s the 16-cell frequency, 4.59 Hz, is near the measured 4.54 Hz but the phase is −155.4° and the ratio of pitch to normalized plunge is 0.944 instead of 0.420. The rank-6 rate is near zero while the full set of fits disagrees in sign. The 32-cell and 64-cell modes also fail the phase comparison. For configuration 2, a frequency of 5.07 Hz on the first grid is close to 5.08 Hz in the tunnel. The computed phase is −83.6° and the amplitude grows at +0.992 s⁻¹. Both configurations change dominant mode with refinement. The 64-cell 1.29 Hz and 1.88 Hz fits contain fewer than four cycles. Neither configuration reproduces the experimental flutter mode.

## Reproduce and inspect the controls

The [archive](studies/rig-controls.json) retains the rank-4, 6 and 8 joint fits of pitch and plunge divided by semichord, two windows, energy trends, diagnostics and input and history checksums. The table below uses rank 6 in the longer window with the largest common participation. The energy column is half the logarithm of the ratio of mean mechanical energies divided by the elapsed time between window centers. It is sensitive to all modes and residual forcing. The relative mechanical energy imbalance was below 5.5 × 10⁻¹⁴ over these runs. This tests the time integration and transfer of work. It places no bound on the aerodynamic error.

```sh
python -m tools.rig_plot docs/studies/rig-controls.json --out runs/rig-controls.png
python -m tools.rig_report --study docs/studies/rig-controls.json --out runs/rig-table
python -m tools.rig_controls --out runs/inputs-rig
# Run any of the table's case IDs. Use the same name for its results.
name=link-sodjagjerek-s9-16
terra run "runs/inputs-rig/$name.json" --out "runs/$name"
python -m tools.rig_report --runs runs --out runs/rig-recalculated
```

Here `tiny` uses 0.003 m/s, `half-dt` halves the physical step while preserving duration, and `shift` moves the wall by 0.25 lattice spacings relative to the grid. A dash in the diagnostics means the reported numerical checks did not flag a fit. Compare the measured frequency, phase and trend separately.

| Input | Frequency (Hz) | Rate (s⁻¹) | Pitch / (h/b) | Phase (°) | Energy rate (s⁻¹) | Diagnostics |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `link-sodja1-s15.3-16` | 4.590 | -0.016 | 0.944 | -155.375 | 0.064 | competing modes, fewer than four cycles, large residual, weak or missing common mode, frequency depends on fit, total energy trend differs |
| `link-sodja1-s15.3-32` | 3.968 | 1.140 | 0.889 | -128.878 | 1.380 | competing modes, large residual |
| `link-sodja1-s15.3-tiny-32` | 3.177 | 2.866 | 1.515 | -80.597 | 2.683 | competing modes, fewer than four cycles, large residual, frequency depends on fit |
| `link-sodja1-s15.3-half-dt-32` | 3.955 | 1.094 | 0.926 | -130.981 | 1.473 | competing modes, large residual |
| `link-sodja1-s15.3-shift-32` | 4.277 | 0.241 | 0.214 | -76.707 | 0.055 | competing modes, large residual, growth sign depends on fit |
| `link-sodja1-s15.3-64` | 1.286 | 0.280 | 2.503 | 161.076 | 0.242 | competing modes, fewer than four cycles, large residual, weak or missing common mode, frequency depends on fit, growth sign depends on fit |
| `link-sodja2-s22.7-16` | 5.071 | 0.992 | 2.854 | -83.552 | 0.593 | competing modes, large residual |
| `link-sodja2-s22.7-32` | 4.559 | 1.439 | 0.555 | -71.494 | 2.379 | competing modes, large residual |
| `link-sodja2-s22.7-tiny-32` | 4.218 | 1.233 | 0.425 | -116.286 | 3.186 | competing modes, large residual, frequency depends on fit |
| `link-sodja2-s22.7-half-dt-32` | 4.560 | 1.374 | 0.581 | -69.243 | 2.345 | competing modes, large residual |
| `link-sodja2-s22.7-shift-32` | 4.582 | 1.565 | 0.494 | -67.190 | 1.725 | — |
| `link-sodja2-s22.7-64` | 1.881 | 0.760 | 0.717 | 169.887 | 0.417 | competing modes, fewer than four cycles, large residual, frequency depends on fit |
| `link-sodjagjerek-s8.6-16` | 4.241 | -0.763 | 2.000 | -169.195 | -0.831 | — |
| `link-sodjagjerek-s9-16` | 4.212 | -0.704 | 2.011 | -168.603 | -0.778 | — |
| `link-sodjagjerek-s9.6-16` | 4.165 | -0.598 | 2.028 | -167.637 | -0.678 | — |
| `link-sodjagjerek-s8.6-32` | 4.092 | -1.121 | 2.345 | -172.068 | -0.799 | competing modes |
| `link-sodjagjerek-s9-32` | 4.020 | -1.105 | 2.466 | -171.742 | -0.993 | competing modes |
| `link-sodjagjerek-s9.6-32` | 3.864 | -1.078 | 2.794 | -171.198 | -0.544 | competing modes |
| `link-sodjagjerek-s9-tiny-32` | 4.021 | -1.104 | 2.465 | -171.739 | -0.992 | competing modes |
| `link-sodjagjerek-s9-shift-32` | 3.963 | 0.293 | 2.208 | -152.428 | 0.204 | competing modes |
| `link-sodjagjerek-s8.6-64` | 3.809 | 0.377 | 1.939 | -158.004 | 0.562 | competing modes |
| `link-sodjagjerek-s9-64` | 3.779 | 0.575 | 1.862 | -157.274 | 0.675 | competing modes, large residual |
| `link-sodjagjerek-s9.6-64` | 3.746 | 0.577 | 1.759 | -157.452 | 0.787 | competing modes, large residual |
| `link-sodjagjerek-s9-tiny-64` | 3.734 | 1.286 | 2.187 | -154.021 | 1.996 | competing modes, large residual |
| `link-sodjagjerek-s9-half-dt-64` | 3.789 | 0.575 | 1.736 | -159.644 | 0.688 | competing modes, large residual, growth sign depends on fit |
| `link-sodjagjerek-s9-shift-64` | 4.208 | 0.414 | 1.711 | -157.442 | 0.320 | competing modes, large residual |
| `link-sodjagjerek-s9-96` | 4.133 | 0.233 | 2.317 | -151.982 | 0.190 | competing modes |
| `link-sodjagjerek-s8.6-128` | 4.168 | 0.177 | 2.008 | -154.790 | 0.060 | competing modes, large residual |
| `link-sodjagjerek-s9-128` | 4.301 | 0.227 | 1.617 | -150.845 | 0.136 | — |
| `link-sodjagjerek-s9.6-128` | 4.159 | 0.911 | 1.632 | -144.719 | 1.005 | competing modes, large residual |
