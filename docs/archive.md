# Inspect a result before running a solver

The [results directory](results) contains the exact inputs, numerical
summaries, execution status and file digests for ten calculations. The
[trace index](traces/index.json) links the compressed time series below to
the full-precision histories. The solver, restart files and a plotting
service are unnecessary for inspecting those time series.

| Calculation | Record | Accepted steps | Interval |
| --- | --- | ---: | ---: |
| Flexible wing in a gust, 32 sites per chord | [Results](results/rec-rad-gust-wake-32.json) · [CSV, gzip](traces/rec-rad-gust-wake-32.csv.gz) | 16,000 | 20 µs |
| Matched rigid wing | [Results](results/rec-rad-rigid-gust-wake-32.json) · [CSV, gzip](traces/rec-rad-rigid-gust-wake-32.csv.gz) | 16,000 | 20 µs |
| Flexible wing on springs, 24 sites per chord | [Results](results/rec-rad-spring-9-24.json) · [CSV, gzip](traces/rec-rad-spring-9-24.csv.gz) | 45,000 | 22.22 µs |

Each file includes **every accepted step** for the recorded channels.
The step number and original time string are preserved. The remaining
columns are rounded to eight significant digits. Use full-precision
output for residuals, near-cancellation and restarts. The [wing guide](wing.md)
explains sign and force conventions. The [comparison report](validation.md)
explains which measurements test the physical model.

## Read and replot

Install Terra from the repository root as in the [run guide](../README.md#run-the-solid-and-two-fluid-examples).
To reproduce the [validation](figures/verification.png), [gust](figures/gust.png)
and [spring](figures/springs.png) plots without ASTRA, run

```sh
python -m pip install -c constraints-study.txt -e '.[plots]'
python -m tools.replot --out runs/redrawn
```

The reader verifies the compressed digest, the full-history digest
recorded with the run, the channel names and the accepted-step sequence.
For a direct check of the driven motion, fit a sinusoid over the final
six gust periods. Convert the amplitude to millimetres.

```python
import numpy as np
from tools.traces import load_trace

record, table = load_trace("docs", "rec-rad-gust-wake-32")
f = record["case"]["gust_frequency_Hz"]
t = table["time_s"]
late = t > t[-1] / 2
phase = 2 * np.pi * f * t[late]
basis = np.column_stack((np.ones_like(phase), np.cos(phase), np.sin(phase)))
_, a, b = np.linalg.lstsq(basis, table["tip_z_m"][late], rcond=None)[0]
print(f"{1000 * np.hypot(a, b):.4f} mm")
```

This gives about **0.4312 mm**. The library's response analysis can also
fit trends and compare adjacent time windows. The value at 16 sites per
chord is about 0.61 mm. This difference is appreciable even with tight
convergence inside each physical step.

## Recover and rerun

```sh
(cd docs/results && shasum -a 256 -c sha256.txt)
python tools/inputs.py --out runs/recovered docs/results/*.json
terra run runs/recovered/bracket.json --out runs/rebuilt-bracket
terra estimate runs/recovered/rec-rad-gust-wake-32.json
```

The extractor prints the corresponding command for
[the validation suite](results/verification.json). The two sleeve entries
contain separate designs. Check each case for required external inputs
before running. Follow the [flow build instructions](../README.md#add-astra-for-physical-time-flow)
before starting an ASTRA case, and time a short pilot. For the
three-dimensional fields and bracket figures, pass your own completed
outputs to the plotting script.

```sh
python tools/figures.py --out runs/plots \
    --wing runs/rec-rad-gust-wake-32 --rigid runs/rec-rad-rigid-gust-wake-32 \
    --springs runs/rec-rad-spring-9-24 --bracket runs/rebuilt-bracket \
    --validation runs/verification
```

## Archive another comparison

```sh
python tools/collect.py --out runs/report/results runs/rec-rad-gust-wake-32
python tools/traces.py --out runs/report/traces runs/rec-rad-gust-wake-32
```

Each input directory must have a distinct final name. The collection
includes the case itself and selected metadata. Use inputs that can be
shared before publishing an archive. The source digests describe the
implementation **at execution time**. The solver and diagnostics evolved
during the studies. See [the source manifests](results/sources.json) for
per-file fingerprints. Changes of architecture, compiler, numerical
libraries and reduction order can change the last digits of a result.
A history digest identifies one artifact. Physical comparisons use the
quantities and tolerances of the [study plan](protocol.md).
