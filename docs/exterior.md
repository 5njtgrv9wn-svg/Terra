# Comparing wall treatments and subgrid models on the same support

The [spring-mounted wing](sweep.md) responds to a two-cycle pulse. Each
wall and closure combination starts from rest and drives its own freely
moving structure. The pulse ends at 0.167 s. Between 0.30 and 1.00 s,
a rising pitch envelope can coexist with decreasing total energy.
The flow can also alternate rapidly from one step to the next. Check
the mechanical energy, the fitted motion and the time series of forces
together before interpreting growth.

![Post-pulse pitch rate and near-Nyquist drag fluctuations on matched grids](figures/exterior.png)

The [local stress-blending comparison](moving-stress.md) checks what happens to the pitch, drag and lift when the optional ASTRA blend suppresses high-frequency fluctuations. It uses a single 6 m/s control speed on two grids.

## Six models

All six use the same recursive collision scheme, radiation outlet,
spring and six retained elastic modes. [Smagorinsky and WALE](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/WALE.md)
use coefficients 0.16 and 0.5 respectively. The two diffuse surfaces
use the [Roma and Bao five-point kernels](marker.md) with a
displaced-fluid correction. The moving [sharp surface](wing.md)
excludes the interior and uses endpoint forces. Pressure, shear,
effective thickness and the numerical representation of the boundary
can all change across this comparison.

<!-- exterior-models -->
| Cells/chord | Speed (m/s) | Wall and closure | Pitch (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) | Mean drag coefficient | High band of drag variance | Result |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 6 | Roma · Smag. | 14.91 | −0.043 | −0.111 | 0.2083 | 0.00044% | decay |
| 16 | 6 | Bao 5 · Smag. | 14.85 | −0.234 | −0.191 | 0.2241 | 0.001% | decay |
| 16 | 6 | Sharp · Smag. | 15.28 | −2.011 | −0.448 | 0.1562 | 0.012% | decay |
| 16 | 6 | Roma · WALE | 14.70 | +2.789 | +2.592 | 0.2066 | 91.483% | uncertain |
| 16 | 6 | Bao 5 · WALE | — | — | — | — | — | fluid guard at 8,892 steps |
| 16 | 6 | Sharp · WALE | 16.20 | +2.667 | +0.823 | 0.1211 | 0.003% | uncertain |
| 16 | 9 | Roma · Smag. | 14.04 | +1.982 | +1.752 | 0.2078 | 0.004% | growth |
| 16 | 9 | Bao 5 · Smag. | 13.87 | +2.713 | +2.586 | 0.2251 | 0.003% | growth |
| 16 | 9 | Sharp · Smag. | 14.17 | −0.734 | −0.228 | 0.1550 | 0.202% | uncertain |
| 16 | 9 | Roma · WALE | 14.65 | +4.937 | +4.139 | 0.2349 | 12.462% | growth |
| 16 | 9 | Bao 5 · WALE | — | — | — | — | — | fluid guard at 5,060 steps |
| 16 | 9 | Sharp · WALE | 13.23 | +0.731 | +0.554 | 0.1291 | 0.023% | uncertain |
<!-- /exterior-models -->

Read **Result** as the [post-release fit check](sweep.md). A completed
integration may still leave the trend uncertain or contain unreliable
loads. The high band covers 80–100% of Nyquist. The percentage is
the share of mean-removed drag variance in that band. The figure shows
the absolute RMS in the band. A percentage alone can exaggerate a
small fluctuation. Both use an untapered transform of every accepted
sample and a real-signal Parseval check. The [full records](studies/exterior.json)
also retain the dominant frequency with and without a Hann window.

At 6 m/s with 16 cells per chord, Smagorinsky gives decay for all
three wall representations, with considerable differences in rate.
The two completed WALE cases give positive pitch fits, but the
relative residuals are 21.6% (Roma) and 53.8% (sharp). Both exceed
the 15% limit. Roma with WALE concentrates 91.48% of the drag
variance above 8 kHz. The band RMS is 0.0400, compared with
2.19 × 10⁻⁷ using Smagorinsky on the same immersed surface. The
Bao 5 run with WALE reaches the fluid guard after 8,892 accepted
steps. These data cannot establish a physical change from decay to
growth on changing the closure. The [fixed-wing and half-step
controls](force-noise.md) reproduce the rapid alternation with no
structural motion and show a strong sensitivity to the fluid time step.

At 9 m/s on the same grid the two diffuse Smagorinsky models give
growing pitch and energy. Their pitch residuals are 1.53% and 0.64%.
The sharp pitch fit changes sign and misses the residual threshold
at 17.4%. The sharp WALE fit has 61.3% residual. Neither sharp result
gives a dependable sign here. The Roma WALE case has a positive
pitch rate, but its high-band drag RMS of 0.00719 remains over three
orders of magnitude above the corresponding Smagorinsky value.
Bao 5 with WALE again trips the guard, this time at step 5,060 of
30,000. These combinations do not give a common flutter bracket.

## Do several grid positions give the same loads?

[The offset driver](../tools/phase_wing.py) samples a vertical lattice
interval at the midpoints of equal subdivisions. With two subdivisions
the origins are −0.25 and +0.25 cell. Each independent ASTRA volume
receives the **same** trial position and velocity. Their arithmetic
mean reaction drives one structure. All participants roll back or
commit together. This is a sensitivity study of the discretization.
Each domain models the same air. The [sealed-wing
calculation](enclosed.md) sums physical loads from distinct fluids.

The audit checks the averaged lift and generalized forces against the
per-grid columns, verifies virtual work at the saved frames and
reintegrates the pitch and plunge work of every grid over the shared
trajectory. Different numbers of grids produce different free
trajectories. Compare individual terms within one row.
[Prescribing a common orbit](harmonic-orbits.md) holds the trajectory
fixed even across separate runs. [Moving that orbit relative to the grid](harmonic-registration.md)
can reverse the ordering of the three wall treatments.

At 6 m/s on the 16-cell grid, two shifted Roma volumes predict a
growing pitch envelope while a single centered volume predicts decay.
The grids exert pitch work of opposite signs on the same trajectory.
The average pitch work is negative. Positive plunge work of +0.418 µJ
and elastic work of +0.016 µJ more than compensate that loss and the
0.074 µJ damping loss. The final structural energy rises by 0.032 µJ.

| Wall | Grids | Pitch rate (s⁻¹) | Individual pitch work (µJ) | Mean pitch work (µJ) |
| --- | ---: | ---: | --- | ---: |
| Roma | 1 | −0.043 | −0.189 | −0.189 |
| Roma | 2 | +0.192 | +0.188, −0.845 | −0.328 |
| Roma | 4 | +0.205 | +0.138, +0.056, −0.726, −0.634 | −0.291 |
| Sharp | 1 | −2.011 | −0.043 | −0.043 |
| Sharp | 2 | −2.070 | −0.249, +0.085 | −0.082 |
| Sharp | 4 | −1.120 | −0.171, −0.256, −0.313, −0.212 | −0.238 |

Four grids sample −0.375, −0.125, +0.125 and +0.375 cell in that order.
The two negative offsets with Roma supply pitch work, while both positive
offsets remove it. The four-grid structural energy rises by 0.033 µJ.
The pitch fit has 0.83% relative error. All four sharp grids remove pitch
work, and the structural energy falls by 0.095 µJ. A single exponential
fits the latter pitch trace poorly (35.8% relative error), so its fitted
rate is uncertain. The integrated work balances close to within
1.2 × 10⁻¹⁴ of the accumulated absolute work for both four-grid cases.
Offset averaging alone has not resolved the dependence on wall treatment.

## Reproduce the comparison

Use the [build instructions](../README.md#add-astra-for-physical-time-flow)
with the study plotting dependencies. The generator makes full inputs
and short timing cases. Run the pilots and inspect `terra estimate`
before starting the longer jobs. Use new directories. The recorded
runs use the C++ solver in [ASTRA f8b988c](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les).
The local shared library and the one rebuilt from that commit have
identical SHA-256 digests on the test machine. The runs began with an
earlier Python wrapper. Its differences are in the field documentation
and checks when loading WALE restarts. All these releases start from rest.

```sh
python -m tools.exterior_plot docs/studies/exterior.json --plot runs/exterior.png
python -m tools.exterior_study --generate runs/exterior-inputs \
    --levels 16 --speeds 6 9 --members 2 4 --phase-at 16 6
id=wallmix-6-16-roma
terra run "runs/exterior-inputs/pilot-$id.json" --out "runs/pilot-$id"
terra estimate "runs/exterior-inputs/$id.json" --pilot "runs/pilot-$id"
terra run "runs/exterior-inputs/$id.json" --out "runs/$id"
python -m tools.phase_wing runs/exterior-inputs/phase-flex-6-16-roma-2.json \
    --members 2 --out runs/phase-flex-6-16-roma-2
```

The generator prints the other commands. Once the six models at each speed
and all four shifted-grid controls at 6 m/s have completed or recorded a recognized
failure, use the following commands. The audit requires consistent
inputs, solver hashes, clocks and physical supports. Failed cases
supply no fitted rates. A guard failure preserves the accepted prefix
and its checksum.

```sh
python -m tools.exterior_study --runs runs --levels 16 --speeds 6 9 --members 2 4 --phase-at 16 6 \
    --out runs/exterior.json
python -m tools.exterior_plot runs/exterior.json --plot runs/new-exterior.png
```
