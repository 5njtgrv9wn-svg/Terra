# Alternating drag with the structure held still

**A stationary wing can produce the same rapid drag alternation as
a vibrating one.** The fixed-wall calculation still shows it when
the gust is removed. No structural integrator, coupling tolerance or
applied transverse pulse is required for the effect in this example.

The control uses the [spring wing](exterior.md) with its Roma surface
at 16 cells per chord, a 6 m/s stream and recursive collision. The
two-cycle inlet gust, where present, ends at 1/6 s. All runs start
from rest, ramp the stream over 0.04 s and reach 1 s. The fixed case
uses the same undeformed exterior. It advances only ASTRA.

![Drag variation in short intervals and adjacent odd and even samples of the two largest standard pulses](figures/force-noise.png)

In both fixed WALE runs at the baseline step, the first 20 ms block
with high-band RMS above 0.01 starts at 0.18 s. The strongest block
with the gust starts at 0.38 s. Here the drag coefficient ranges from
0.033 to 0.318 and the adjacent-sample correlation is −0.990.
On the free support with a gust the first such block starts much
later, at 0.56 s. Its strongest block starts at 0.70 s. Removing
the gust on the free support suppresses this large alternation in the
one-second record. The onset need not be identical across controls.

## How much is near the sampling limit?

The [eight records](studies/force-noise.json) retain the input settings,
source and output digests, statistics, the last 128 accepted points
and the most energetic block. The table uses samples from 0.30 to
1.00 s inclusive except for the final column. In each run, **high RMS**
is the drag coefficient RMS in the upper fifth of the sampled frequency
range. Lag 1 measures correlation between successive samples after
removing the mean. Peak 20 ms is the largest high RMS over all 50 blocks
including startup. The step is 50 μs unless halved.

<!-- noise -->
| Wing | Treatment | Mean drag | High RMS | Variance in band | Lag 1 | Peak 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stationary wall | WALE | 0.20824 | 0.0358 | 81.89% | -0.63779 | 0.102 |
| Stationary wall | WALE, no gust | 0.20665 | 0.0229 | 68.42% | -0.36850 | 0.102 |
| Stationary wall | WALE, half step | 0.25545 | 1.83e-05 | 0.000425% | +1.00000 | 0.00348 |
| Stationary wall | Smagorinsky | 0.20830 | 2.79e-07 | 0.0006221% | +0.99987 | 0.00457 |
| Free support | WALE | 0.20663 | 0.04 | 91.48% | -0.83008 | 0.0984 |
| Free support | WALE, no gust | 0.20716 | 4.85e-06 | 1.675e-05% | +0.99994 | 0.0044 |
| Free support | WALE, half step | 0.25341 | 1.42e-05 | 0.001023% | +0.99999 | 0.00348 |
| Free support | Smagorinsky | 0.20831 | 2.19e-07 | 0.0004404% | +0.99988 | 0.00457 |
<!-- /noise -->

A large fraction near the time-step limit can occur even when the
largest individual bin is at low frequency. For example, fixed WALE
with a gust has a dominant bin at 14.28 Hz and still puts 81.9% of
its drag variance above 8 kHz. A single Fourier peak or mean drag
would miss this problem. The 20 ms plots use an untapered spectrum.
Startup, drift or unequal block endpoints can leak power into high
bins. Look for alternation in the unfiltered history as well.

## Check the same frequencies after halving the step

The sampling limit doubles from 10 to 20 kHz when the step halves.
For a fixed physical band, use the final 0.70 s, excluding the
0.30 s endpoint so both transforms use the same frequency bins.
The [analysis](../tools/wing_noise.py) removes the mean, keeps the
8 and 10 kHz edges, and counts the Nyquist component only once.

| Wall motion with gust | 8–10 kHz at 50 μs | 8–10 kHz at 25 μs | Above 10 kHz at 25 μs |
| --- | ---: | ---: | ---: |
| Fixed | 0.035812 | 0.0000196 | 0.0000319 |
| Free | 0.040034 | 0.0000153 | 0.0000249 |

Repeating the transform on either alternating subset of the 25 μs data
gives 0.0000257–0.0000258 fixed and 0.0000201 free in the coarse
8–10 kHz band. This check includes aliasing from above 10 kHz.
It cannot explain the much larger levels in the actual coarse run.

Smaller high-frequency fluctuations do **not** settle the mean or
low-frequency loads. With the gust, the half-step WALE mean drag rises
22.7% fixed and 22.6% free. The grid stays fixed. Halving the step
also changes lattice Mach number and the relaxation parameters. A
fixed-body control can identify numerical sensitivity, but these
results cannot isolate every mechanism or validate a flutter speed.

## Reproduce the controls

Use the [same ASTRA build](exterior.md#reproduce-the-comparison) for
all eight runs. The generator includes both shared baseline cases.
Use a new folder if repeating them. To reuse the two existing baselines,
write only missing cases into their original parent directory after
verifying their settings and source versions. The [pilot and estimate
instructions](../README.md#add-astra-for-physical-time-flow) apply to
each new grid and clock.

```sh
python -m tools.wing_noise --generate runs/noise-inputs
for src in runs/noise-inputs/*.json
do
    terra run "$src" --out "runs/noise/$(basename "$src" .json)"
done
python -m tools.wing_noise --runs runs/noise --out runs/force-noise.json
python -m tools.noise_plot runs/force-noise.json --plot runs/force-noise.png
python -m pytest -q tests/test_wing_noise.py tests/test_exterior_study.py
```

The [spectrum calculation](../tools/load_spectrum.py) verifies
Parseval's identity for even and odd series lengths. The plot checks the
inputs, the strongest recorded block on each clock and its variance in
the high band. Use the native columns of `history.csv` for quantitative
analysis. Sparse field outputs can alias alternating loads to a much
slower signal.
