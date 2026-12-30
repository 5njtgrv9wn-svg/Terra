# Can the free wing sustain a growing oscillation?

For the [three-dimensional cantilever](beam-wing.md), the small gust ends before the first analysis window. At the measured speed of 27.737 m/s, both the centred sharp grid and the Roma kernel at 16 cells per chord give **growth** by several independent measures. They disagree strongly on its rate. At lower speeds the sharp grid gives twist decay in some releases, but a clean change of sign in that motion alone cannot locate flutter.

## Compare two releases offline

From a checkout with Terra installed, build the [standalone comparison](../tools/beam_explorer.py) using the [accepted histories](studies/beam-wing.json).

```sh
python -m tools.beam_explorer --out runs/wing-comparison.html
```

Open the HTML file locally. It contains the display samples and calculated metrics, and works without a server. Choose **Refine the grid** to compare the two sharp-wall releases at 24.963 m/s. Switch from tip twist to clamp torque and select **Divide by each peak** to compare timing at different amplitudes. The readouts keep the physical units. Each follows the nearest saved sample on its own clock. For another example, **Compare nearby speeds** shows why the tip fit can change the combined decision.

The time interval selector changes the displayed rates and the shaded region. Only the three-window screen can change a direction. **Fit interval only** rescales the chart to show that part of the history. Its time axis never follows the phase of either signal. The normalized option divides by the largest magnitude across the complete stored release. The chart retains about 600 samples per signal with all global extrema. Use the original time histories to examine high-frequency content.

Use `--study` for an alternative [study archive](../tools/beam_study.py) with at least two completed small-gust releases. The generator checks the grid clock, sample order, peaks and fit intervals and applies the same screen as the table below. A failed acquisition cannot establish an intervening speed. The file records the source digest. For experiments on custom beams and prescribed damping, use the [installed sweep](beam-sweep.md).

## One rule for all speeds

The [test](../tools/beam_growth.py) applies to a 0.0002 m/s gust. It uses three windows ending at 1.5 s, beginning at 0.35, 0.55 and 0.75 s. These checks were developed while examining the coarse responses. Treat them as diagnostics for this study.

- Apply the [spring direction screen](sweep.md) to tip twist in each window. It compares a damped sinusoid with trend, paired extrema and joint poles. Require at least four cycles in the sinusoid, four extrema pairs, and fit errors within 0.15. Require a dominant pole in twist and consistent frequencies and signs.
- Also require a descriptive fit to vertical motion at the tip quarter chord. Require at least four cycles, a relative residual within 20% and an interior fit.
- Look for the same oscillatory mode in vertical motion at the tip elastic axis, tip twist, clamp flexure and clamp torsion. For at least one rank per window the pole dominant in twist must carry at least half the signal norm in each channel. All four residuals must be at most 15%, with at least four cycles of that pole in the record.
- Divide net exterior work by twice the integrated dry mechanical energy over each window. For energy proportional to $\exp(2gt)$ this gives $g$ in s⁻¹. Require consistency with the dry energy change to within a relative balance error of 10⁻⁸.
- Require one sign across the estimates. The ratio of the largest to smallest frequency from the fits to tip, twist and accepted joint modes must be at most 1.10. Reject a peak rotation over 0.05 rad anywhere in the simulation.

Each numeric column below is a rate in s⁻¹ on the **last** window only. Joint gives the median of qualifying ranks. A dash means no qualifying estimate. Both classifications use **all three** windows. An inconclusive result at an intervening speed blocks a bracket across it.

<!-- beam-growth -->
| Wall | Cells/chord | Speed (m/s) | Twist | Crests | Joint | Tip | Work | Twist check | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| roma | 16 | 19.416 | +0.915 | +0.680 | — | -0.364 | +0.436 | uncertain | uncertain |
| roma | 16 | 22.189 | +0.633 | +0.757 | — | +0.687 | +0.742 | uncertain | uncertain |
| roma | 16 | 24.963 | +3.274 | +2.517 | — | +3.232 | +2.271 | uncertain | uncertain |
| roma | 16 | 27.737 | +4.520 | +4.395 | +4.483 | +4.489 | +4.155 | growth | growth |
| roma | 16 | 30.510 | +5.648 | +5.437 | +5.294 | +5.151 | +5.927 | growth | growth |
| sharp | 16 | 19.416 | -1.590 | -1.481 | — | -0.976 | -1.623 | uncertain | uncertain |
| sharp | 16 | 22.189 | -1.061 | -1.107 | -1.090 | -1.300 | -1.127 | decay | uncertain |
| sharp | 16 | 24.963 | -0.226 | -0.216 | -0.208 | -0.198 | -0.181 | decay | uncertain |
| sharp | 16 | 25.240 | -0.100 | -0.091 | -0.080 | -0.073 | -0.018 | decay | uncertain |
| sharp | 16 | 25.518 | +0.036 | +0.043 | +0.054 | +0.057 | +0.109 | growth | growth |
| sharp | 16 | 26.350 | +0.509 | +0.509 | +0.510 | +0.508 | +0.275 | growth | growth |
| sharp | 16 | 26.905 | +0.883 | +0.884 | +0.881 | +0.879 | +0.897 | growth | growth |
| sharp | 16 | 27.737 | +1.552 | +1.552 | +1.552 | +1.551 | +1.567 | growth | growth |
| bao5 | 16 | 19.416 | -0.323 | -0.248 | — | -0.318 | +0.103 | uncertain | uncertain |
| bao5 | 16 | 22.189 | +2.474 | +1.883 | — | +2.470 | +0.040 | uncertain | uncertain |
| bao5 | 16 | 24.963 | +1.473 | +1.761 | — | +1.261 | +1.516 | uncertain | uncertain |
| bao5 | 16 | 27.737 | +5.723 | +5.554 | +5.790 | +5.744 | +4.588 | growth | uncertain |
| roma | 24 | 27.737 | +8.529 | +7.822 | +8.387 | +8.641 | +9.033 | uncertain | uncertain |
| sharp | 24 | 24.963 | +2.169 | +2.156 | +2.172 | +2.185 | +2.100 | growth | growth |
<!-- /beam-growth -->

**Refinement reverses the twist direction at 24.963 m/s.** The 24/c sharp run passes the combined growth test across all windows and remains below 0.000440 rad. The 16/c sharp run gives twist decay and an uncertain combined direction. Both keep the same set of solid sites throughout their own histories. Do not transfer a speed bracket from one resolution to the other.

At 16/c, the sharp runs at 24.963 and 25.240 m/s have earliest tip residuals of 24.65% and 21.11%. At the latter speed the last-window twist rate is −0.100 s⁻¹, but the energy rate is only −0.018 s⁻¹. At 25.518, 26.350 and 26.905 m/s the combined test finds growth, with last-window twist rates +0.036, +0.509 and +0.883 s⁻¹. There is no adjacent pair with both **combined** directions established. Keeping the original thresholds protects against accepting a weak decay by choosing a convenient portion of the motion. The small 16/c Bao 5 release at 27.737 m/s exceeds the rotation limit. No interpolation through these responses is a measured flutter boundary.

[Follow the fitted mode across speeds](beam-tracking.md) to check whether a change of sign accompanies a change of shape. The [grid study](beam-grid.md) tests the same free response with a coarser exterior.

## Reproduce the table

For new histories use the installed [cantilever sweep](beam-sweep.md) with `--starts 0.35 0.55 0.75`. To work directly with the archived fits use the command below.

```sh
python -m tools.beam_growth docs/studies/beam-wing.json --out runs/beam-growth.json
```

The [archived checks](studies/beam-growth.json) contain the window estimates, reasons for withholding a direction, adjacent sign changes and SHA-256 identifiers for the [source study](studies/beam-wing.json) and analysis. The study also records controls without a gust and the effect of a 100-fold change in gust amplitude. A fitted growth rate on one LES grid has no independent uncertainty interval here.
