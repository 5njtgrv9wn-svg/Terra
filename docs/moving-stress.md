# How the local stress blend changes a freely moving wing

The [fixed-body test in ASTRA](https://github.com/5njtgrv9wn-svg/ASTRA/blob/a031e2460022bfcf866af9556c03c6285343062f/les/WALE_MODES.md) found a near-alternating drag component. Here the [spring mount](sweep.md) can move and the wing has six elastic modes. Each run starts from rest with the same two-cycle pulse at 6 m/s. Within each pair only the optional stress blend changes. The [original wall comparison](exterior.md) describes the displaced-fluid correction and force spectra.

**All four blended runs reach one second. Two of the four unblended runs stop early.** With the three-point Roma kernel, the high-frequency drag drops dramatically on both grids. Mean drag also falls, lift fluctuations change and the 24-cell pitch classification changes. Completion and reduced noise alone cannot validate aerodynamic damping.

## Post-pulse motion and forces

The interval is 0.3 to 1 s. The rate is the exponential pitch fit over that interval. The classification uses both windows, crests and the joint motion and force checks. The drag RMS column covers the top fifth of the sampled frequency range, from 80% of Nyquist to Nyquist. `C_D` and `C_L` use the same reference area for all cases.

| Cells/chord | Marker | Blend | Mean $C_D$ | High-band $C_D$ RMS | $C_L$ RMS | Pitch rate (s⁻¹) | Result |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 16 | Roma | Off | 0.20663 | 0.04003 | 0.06264 | +2.789 | Uncertain |
| 16 | Roma | On | 0.19607 | 0.00002265 | 0.08149 | +2.759 | Uncertain |
| 16 | Bao five-point | Off | — | — | — | — | Stopped after 8,892 of 20,000 steps |
| 16 | Bao five-point | On | 0.21398 | 0.00000417 | 0.06590 | +3.153 | Growth |
| 24 | Roma | Off | 0.14381 | 0.03589 | 0.02847 | +2.174 | Uncertain |
| 24 | Roma | On | 0.13012 | 0.00000305 | 0.09294 | +2.261 | Growth |
| 24 | Bao five-point | Off | — | — | — | — | Stopped after 5,310 of 30,000 steps |
| 24 | Bao five-point | On | 0.13818 | 0.00000117 | 0.08395 | +2.120 | Growth |

In the two Roma pairs the high-band RMS is smaller by factors of about 1,768 and 11,751. Mean drag falls by 5.11% and 9.52%. On the finer grid, lift RMS increases by a factor of 3.26. Even a small local weight can change the load that feeds the next structural step. The maximum recorded blend weight is below 1% in all four runs.

The two unblended Bao cases both fail the WALE predictor guard. A partial trace does not provide a post-pulse growth estimate. With the blend enabled, the 16-cell Roma case fails the crest check, while both 24-cell runs pass the growth checks. The corresponding [sharp-wall case](sweep.md) at 24 cells per chord has a negative pitch rate at 6 m/s. The marker choice, grid, closure and stress treatment matter to the engineering conclusion. These are numerical comparisons on a spring-supported specimen. They do not determine the measured cantilever’s flutter speed.

## Reproduce

Install Terra with [the pinned ASTRA build](../README.md#add-astra-for-physical-time-flow). Both pairs use recursive collision, the radiation boundary and WALE with $C_w=0.5$. Generate inputs, run the 100-step pilots and inspect time and memory first. Inspect each solver failure separately. The report rejects missing or unexpected cases.

```sh
python -m tools.hrr_wing --generate runs/blend-input --levels 16 24 --walls bao5 roma
for input in runs/blend-input/pilot-*.json
do
    id=$(basename "$input" .json)
    terra run "$input" --out "runs/$id"
done
for input in runs/blend-input/stressblend-*.json
do
    id=$(basename "$input" .json)
    terra run "$input" --out "runs/$id" || cat "runs/$id/status.json"
done
python -m tools.hrr_wing --runs runs --levels 16 24 --walls bao5 roma --out runs/moving-stress.json
```

The [stored report](studies/moving-stress.json) preserves both failed prefixes, per-run hashes, sampled stress weights, fits, mechanical work and absolute spectra. The [pair analysis](../tools/hrr_wing.py) computes ratios only when both histories are complete.
