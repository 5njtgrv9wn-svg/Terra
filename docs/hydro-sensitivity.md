# Sensitivity of the submerged hydrofoil

At 16 fluid cells per nominal chord, **every still-water control falls below
54 Hz**. Resolving the foil boundary with sharp links gives 53.19 Hz. A
diffuse wall gives 45.99 Hz. The sharp 24/c and 32/c cases meet both
still-water checks, reaching 54.68 and 55.73 Hz respectively.
In 1 m/s water, the instantaneous load at release
helps explain why the simulated first peak exceeds the published displacement.

This extends the [original comparison and its fixed acceptance bands](hydrofoil.md#protocol-set-before-the-first-solve).
The sharp 16/c case remains primary. The comparison uses the numerical study
of a cantilevered NACA 0015 at 15° and \(Re=80{,}000\). The authors used an
isotropic solid with \(E=3.5\) GPa, \(\nu=0.3\), \(\rho_s=2170\) kg/m³.
Terra assumes water density 1000 kg/m³ and kinematic viscosity \(10^{-6}\)
m²/s. The reconstructed 72.76 mm chord follows the author's rounded-tail
tutorial. The nominal control retains 79.72 mm. Both use a nominal 80 mm
chord and 140 mm straight span for force coefficients.
[Salmon & Chatellier (2022)](https://doi.org/10.1016/j.jfluidstructs.2022.103573)
[Specimen, §3.1](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=4)
[Author's section construction](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/dat2gmsh.py#L18-L116)

![Still-water frequency and the moving foil's first peak against release-load estimates](figures/hydro-sensitivity.png)

## Completed controls

### Still water

<!-- hydro begin -->

| Case | Step (µs) | Dry (Hz) | Immersed (Hz) | Error vs 60 | Crossing (Hz) | Inertia ratio |
|---|---:|---:|---:|---:|---:|---:|
| 8/c | 100.00 | 101.82 | 49.29 | -17.9% | 49.32 | 3.268 |
| 16/c primary | 50.00 | 101.82 | 53.19 | -11.3% | 53.29 | 2.664 |
| 24/c | 33.33 | 101.82 | 54.68 | -8.9% | 54.78 | 2.467 |
| 32/c | 25.00 | 101.82 | 55.73 | -7.1% | 55.76 | 2.338 |
| 16/c half step | 25.00 | 101.82 | 52.95 | -11.7% | 52.93 | 2.697 |
| 24/c half step | 16.67 | 101.82 | 54.62 | -9.0% | 54.61 | 2.475 |
| 32/c half step | 12.50 | 101.82 | 55.73 | -7.1% | 55.72 | 2.338 |
| 16/c 10 µs | 10.00 | 101.82 | 52.08 | -13.2% | 52.06 | 2.822 |
| 16/c open | 50.00 | 101.82 | 53.15 | -11.4% | 53.26 | 2.669 |
| 16/c channel | 50.00 | 101.82 | 52.20 | -13.0% | 52.20 | 2.805 |
| 16/c mirror | 50.00 | 101.82 | 52.24 | -12.9% | 52.25 | 2.800 |
| 16/c nominal | 50.00 | 100.01 | 50.07 | -16.6% | 50.23 | 2.990 |
| 16/c diffuse | 50.00 | 101.82 | 45.99 | -23.3% | 46.01 | 3.901 |

### Flow at 1 m/s

| Case | Step (µs) | Rigid lift | Rigid drag | First peak (µm) | Time (ms) | Peak spacing (Hz) | DFT (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8/c | 100.00 | 0.5123 | 0.4342 | 80.42 | 10.207 | 50.30 | 60 |
| 16/c primary | 50.00 | 0.3872 | 0.2727 | 53.27 | 9.547 | 54.46 | 60 |
| 24/c | 33.33 | 0.3117 | 0.2526 | 41.25 | 9.258 | 55.78 | 60 |
| 32/c | 25.00 | 0.3026 | 0.2322 | 38.32 | 9.094 | 56.41 | 60 |
| 16/c half step | 25.00 | 0.4035 | 0.2936 | 58.88 | 9.507 | 53.39 | 60 |
| 16/c mirror | 50.00 | 0.4046 | 0.2820 | 55.98 | 9.673 | 52.90 | 60 |
| 16/c nominal | 50.00 | 0.2292 | 0.3037 | 29.60 | 10.777 | 51.62 | 60 |
| 16/c no weight | 50.00 | 0.3872 | 0.2727 | 86.62 | 9.487 | 54.19 | 60 |

### Load at release

| Case | Static from water (µm) | Static from weight (µm) | Twice sum (µm) | Max edge gap (µm) | Peak lift change |
|---|---:|---:|---:|---:|---:|
| 8/c | 63.96 | -17.75 | 92.43 | 17.10 | 0.2291 |
| 16/c primary | 47.34 | -17.75 | 59.18 | 13.42 | 0.1585 |
| 24/c | 40.25 | -17.75 | 45.00 | 10.50 | 0.1209 |
| 32/c | 38.06 | -17.75 | 40.63 | 9.10 | 0.1093 |
| 16/c half step | 49.54 | -17.75 | 63.58 | 14.54 | 0.1912 |
| 16/c mirror | 48.63 | -17.75 | 61.76 | 13.31 | 0.1707 |
| 16/c nominal | 35.03 | -18.35 | 33.36 | 9.79 | 0.1051 |
| 16/c no weight | 47.34 | 0.00 | 94.67 | 13.90 | 0.2499 |

<!-- hydro end -->

Still water uses a stationary 20 µm first-mode deflection and 100 ms of
free motion. Frequencies use mean spacing of vertical leading-edge crests
at the straight tip. Interpolated upward zeros provide a second estimate.
Lines in the figure span individual period estimates. A dash denotes an
unavailable estimate, for example with fewer than two crests. The apparent inertia
ratio is \((f_\mathrm{dry}/f_\mathrm{wet})^2-1\). Damping, numerical sound
speed and changes of mode shape affect this estimate.

Moving water uses a 2 s rigid hold followed by 50 ms of release. Rigid lift
and drag are mean coefficients over \(1<t\le2\) s. Peak lift change is
\(\max|C_L^\mathrm{moving}-C_L^\mathrm{rigid}|\) against the synchronized
continuation. Edge gap is the largest absolute difference in vertical motion
between leading and trailing gauges. The original approximate targets are
60 Hz, a first peak near 40 µm at 8 ms, rigid lift 0.45–0.50 and drag near
0.20. [Paper, §§4.1–4.2](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=7)

## What changed at 24 cells per chord?

The first peak was 41.25 µm at 9.258 ms. The peak-to-peak timing gives
55.78 Hz. These differ from the approximate published displacement, timing
and frequency by +3.1%, +15.7% and −7.0%. All three meet the original
criteria for a moving foil. The rigid lift of 0.3117 is below 0.45 and the
drag of 0.2526 is 26% above 0.20. No tested moving case meets both rigid
criteria. A motion can agree with its target despite an inaccurate load.

The finer rigid solution supplied a smaller release load. Its projection
into static tip motion dropped from 47.34 to 40.25 µm. Twice the combined
water and weight response then decreased by 14.18 µm while the actual
first peak decreased by 12.02 µm. This makes the apparent improvement
sensitive to the state of the wake at release. The maximum normal flow
at the vertical periodic seam increased to 0.298 m/s. The
[surface and placement controls](hydro-skin.md) examine how the wetted
geometry and its alignment with the grid affect this evidence.

In still water the wet frequency rose to 54.68 Hz, 8.9% below 60 Hz.
Halving the time step at 24/c gives 54.62 Hz, a −0.109% shift. This pair
meets both original still-water checks. The two records each contain
only four crest intervals. Over 100 ms the largest Fourier bin changes
from 60 to 50 Hz. The 10 Hz bin spacing makes it hard to distinguish
frequencies near 55 Hz. Sites changed between solid and fluid on 443 of
3,000 and 522 of 6,000 steps respectively. The timing agreement alone
cannot demonstrate accurate instantaneous wall loads.

## What changed at 32 cells per chord?

The moving-water peak decreased another 2.94 µm, to 38.32 µm, while
the release frequency increased to 56.41 Hz. The motion still meets
the comparison bands. The first rise crosses the approximate 40 µm
target between 24 and 32 cells per chord. The spread from shifting the
grid by a fraction of a cell at 24/c was 8.32 µm, larger than this
change from refinement alone.

Rigid drag improved to 0.2322. Rigid lift fell farther below the
target range, to 0.3026. There were six release steps in which sites
changed between fluid and solid. The largest absolute step in lift
coefficient was 0.01245, compared with 0.00209 on those six steps.
This case gives no indication that these six transitions explain
the mean lift discrepancy during the rigid hold.

## Does finer time resolution explain the remaining frequency error?

At 32/c the 25 µs and 12.5 µs steps give 55.7323 and 55.7272 Hz,
a −0.0093% change. Both records have a 60 Hz Fourier maximum, four
crest intervals and zero occupancy changes. The estimate at 25 µs
is 1.92% above the 24/c result and still 7.1% below the reference.
For this pair the small time-step change cannot account for that gap.
The two grids also differ in how the foil lies between lattice planes.

The dry solid remains 16 × 24 × 4 cells with eight retained modes.
Its 101.82 Hz first frequency implies an apparent inertia ratio
of 2.338 from either 32/c run. The interval estimates range from
55.44 to 56.04 Hz at 25 µs and from 55.70 to 55.74 Hz at 12.5 µs.
This scatter within each short record exceeds the shift between means.
The extra digits above show the measured change under step refinement.

## Which effects matter at 16/c?

- **Time and compressibility.** Halving the step shifts still-water frequency
  by −0.45%, within the 5% change limit. A 10 µs step shifts it by −2.09%.
  The lattice sound speeds at 50, 25 and 10 µs are 57.7, 115.5 and 288.7 m/s.
  The 60 Hz acoustic phase over one nominal chord falls from 0.522 to 0.104
  rad. Time refinement also changes compressibility and lattice relaxation.
  The grid sequence instead holds sound speed fixed by reducing the step
  with cell size. Even 40/c places just six cells across maximum thickness.
- **Confinement.** With matched pressure outlets, replacing periodic z with
  no-slip walls changes 53.15 Hz to 52.20 Hz. Reflecting in z at the
  radiation outlet gives 52.24 Hz. The reflected planes approximate slip
  walls. All cases retain a span mirror and omit span-wall boundary layers.
  The primary moving case admits 0.164 m/s normal flow at the periodic z seam.
  In the reflected moving case, lift rose to 0.4046, drag rose to 0.2820,
  and the first peak reached 55.98 µm at 9.673 ms. Its 52.90 Hz frequency
  from peak spacing misses the band even though the strongest Fourier
  bin is again 60 Hz. The same happens on halving the primary time step.
- **Geometry and fluid inertia.** The longer chord lowers dry bending from
  101.82 to 100.01 Hz and wet bending by 3.12 Hz. Its four steps with changes
  in lattice occupancy warrant caution. The diffuse control retains interior
  fluid and reduces structural inertia by the estimated entrained mass.
  Its larger frequency error persists after that correction.
- **Release state.** For each fixed load \(F\) project a static tip response
  \(u_G=\sum_i(G\phi_i)(\phi_i^\mathsf{T} F)/\omega_i^2\) onto the eight
  dry mass-normalized modes. \(G\) samples the leading-edge vertical gauge.
  Twice the sum is a scale suggested by an undamped single oscillator under
  a step load. The last rigid load gives +47.34 µm static. Submerged weight
  of −1.058 N gives −17.75 µm. Removing it therefore suggests a 35.50 µm
  peak increase. The coupled increase is 33.35 µm. The paper mentions
  weight without fixing its preload. A pre-equilibrated release and a
  separate change of wake age would test sensitivity to that initial state.
- **Excitation.** In the last rigid second, 50–70 Hz accounts for 0.13% of
  lift variance and 0.24% of wake-velocity variance. Both spectra peak at
  1 Hz. In the release, the same band contains 66.7% of the variance of the
  paired lift difference. Only the 60 Hz bin fits in that band at 20 Hz
  resolution. These signals support a release transient. They cannot
  establish the reported shear-layer synchronization or exclude localized
  shedding elsewhere. [Paper, §4.2.1.2](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=12)

## Independent checks and regeneration

The [analysis](../tools/hydro_sensitivity.py) reads SI histories and saved
fields directly. It reconstructs consistent mass and modal stiffness from
eight-point brick quadrature, minimizing isotropic strain energy over nine
internal gradients per cell. Across the controls above, the maximum
entry errors in \(\Phi^\mathsf{T}M\Phi=I\) and
\(\Omega^{-1}\Phi^\mathsf{T}K\Phi\Omega^{-1}=I\) were below
\(2\times10^{-15}\) and \(4\times10^{-11}\). It also checks modal force
balance, work, energy, displacement, integrated one-foil reactions, root
moment and the fixed 5.6 N coefficient denominator. These are consistency
checks on the retained modes and stored frames. The [study data](studies/hydro-sensitivity.json)
include per-case residuals, source digests, occupancy changes and spectra.

Use the [original run commands](hydrofoil.md#reproducing-the-comparison)
with the desired generated cases. The tool recognizes `hydro-still`,
`hydro-moving`, their control suffixes and an optional final `-one`. It
reports missing or in-progress runs and rejects inconsistent completed
records. Regenerating from runs replaces the tables with available cases.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hydro_sensitivity.py
python tools/hydro_sensitivity.py --runs runs --out docs --update
~~~

The checked-in data can also redraw the figure and tables without a solver.

~~~sh
python tools/hydro_sensitivity.py --redraw docs/studies/hydro-sensitivity.json --out docs --update
~~~
