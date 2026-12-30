# Three-dimensional pressure waves in a pipe exposed to crossflow

Choose `"model": "acoustic-3d"` in the `bore` of a crossflow case to solve a 3-D liquid pressure and velocity potential problem at the same time as the 3-D elastic pipe and the external ASTRA gas. [The example](../cases/crossflow-3d.json) uses the same pressure pulse as [the column model](../cases/crossflow.json). Omitting the key retains the axial duct and transverse column inertia.

## Test plan

1. Fill the actual inside polygon with a Cartesian core and annular bands. Check incidence and volume, shared coordinates and the integral of a constant and linear pressure on each cross section. Excite the first closed axial pressure mode in a rigid pipe. At fixed angular resolution compare its frequency with $c/(2L)$ on at least three axial grids. Require a decreasing error below 1% on the finest grid. An arbitrary axisymmetric field must stay axisymmetric up to discretization error.
2. A uniform transverse acceleration with its corresponding pressure gradient should exert the reaction of the enclosed liquid mass. The structural correction should subtract only the displaced numerical gas. Check the sign and verify that the corrected mass remains positive. Follow actual residuals on both fluid surfaces.
3. Compare an internal pulse and a zero-pulse control with identical incoming gas. Before the pulse arrives the accepted histories should match. After the pulse, measure the central plane's mean pressure, the two diametral pressure differences, wall displacement and the change of external gas load. Use absolute differences for near-zero observables. Compare the coupled energy residual with maximum stored energy and cumulative work. The target relative residual is below $10^{-4}$. This is an energy check on solid and liquid with measured exterior work. It excludes gas kinetic energy and its open boundary fluxes.
4. Compare the volume solution with the axial model and halve the common time step. Report pressure and displacement sensitivities. Keep geometry, dimensional end loads, ramp and observation time fixed. These comparisons test the models. They do not supply experimental validation of turbulent loading, end reflections or the general three-dimensional fluid domain.

## Model and outputs

Use small perturbations about a liquid at rest. Both prescribed end pressures (a number in Pa or a sine-squared pulse) and sealed ends (`null`) are available. A pressure end permits flow. The pipe wall is clamped on both end rings. The liquid transmits normal pressure and has no tangential viscous traction or mean-flow advection. Its [consistent acoustic discretization](cavity.md) already includes transverse liquid inertia. Adding the original transverse liquid line mass here would double count it. As for the duct, the negative line mass represents co-moving gas in the numerical interior of the immersed outside surface. That correction only addresses mean transverse translation. The indicated exterior loads are the raw immersed-wall reactions.

The angular count must be divisible by eight. By default, use one annular band per eight sectors. Override this with `bore.radial_layers`. Four Gauss points per solid wall face carry displacements and integrated pressure loads on the reference surface. `acoustic_Courant` in the metadata uses the axial spacing. `acoustic_Courant_min_edge` uses the shortest liquid grid edge. An implicit solve can be stable while short acoustic waves remain under-resolved. Check doubling the number of time samples even if all steps converge.

`bore.vtu` contains final pressure, potential and cell-averaged velocity in the liquid. `last.vtu` contains the solid. `fields.npz` includes `bore_points`, `bore_cells`, `bore_pressure`, `bore_velocity` and geometry for sectional averaging. `inside_p_Pa` is the area-weighted pressure at axial station $\lfloor n_z/2\rfloor$. `diametral_x_Pa` and `diametral_y_Pa` subtract the negative-axis wall pressure from the positive-axis value on that plane. `peak_bore_pressure_Pa` includes prescribed end nodes. Use `peak_axial_probe_Pa` to distinguish the transmitted signal from the imposed pressure. Peaks of velocity and stress are over stored frames.

```sh
terra estimate cases/crossflow-3d.json
terra run cases/crossflow-3d.json --out runs/wet-pipe
terra view runs/wet-pipe --out runs/wet-pipe.html
```

## Measured pressure, wall motion and feedback

A closed 80 mm liquid column at 1480 m/s has first axial resonance
$c/(2L)=9250$ Hz. On 4, 8, 16 and 32 axial elements the [standing-wave
check](studies/bore-modes.json) gave 9474.95, 9306.18, 9264.04 and
9253.51 Hz. The error fell by a factor of four on each refinement, to
0.0379%. The time step also halves on each refinement.

The separate [coupled study](studies/pipe.json) comprises eleven runs
and 86,400 accepted steps. The clamped epoxy wall has 8 and 10 mm inner
and outer radii. The axial end load is a 30 kPa sine-squared pulse lasting
0.6 ms, starting at 18 ms. Exterior gas flows at 15 m/s. In each matched
pair only the inlet pressure differs. The recorded response is identical
through pulse onset. Subtracting each quiescent-inlet control isolates
the change caused by the pulse under that numerical setup.

![Mid-length liquid pressure and radial displacement followed by changes in the exterior flow reaction](figures/pipe.png)

| Gas sites per diameter | Gas sound speed (m/s) | Step (µs) | Paired mid-length pressure (kPa) | Paired expansion (nm) | Largest signed drag change (µN) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 173.21 | 5.556 | 18.1279 | 122.818 | −94.32 |
| 18 | 173.21 | 3.704 | 18.1248 | 122.792 | −99.17 |
| 12 | 346.41 | 2.778 | 18.1234 | 122.783 | +203.58 |
| 18 | 346.41 | 1.852 | 18.1220 | 122.777 | +193.28 |

Peaks use the largest absolute paired difference over the entire run,
retaining its sign. The figure shows the interval from 0.2 ms before to
3 ms after onset. The drag oscillates in both directions. A sign change
at the largest peak does not imply a change in mean drag.

* At fixed gas sound speed, refining from 12 to 18 sites and maintaining
  the same lattice speed changes both spacing and time step. On common
  instants over the plotted window, relative L2 differences in pressure,
  radial displacement and gas drag are 1.08%, 1.16% and 12.17% at 173 m/s,
  then 0.26%, 0.28% and 6.88% at 346 m/s. The finer waveform is the
  denominator. Doubling the gas sound speed at fixed grid halves the time
  step. This comparison cannot isolate a pure time-discretization error.
* Without subtracting the control, the baseline mid-length peak is
  18,127.85 Pa, versus 0.373 Pa without the pulse. The 3-D liquid's
  largest diametral pressure differences are 1.826 Pa along the gas flow
  and 5.46 × 10⁻⁸ Pa across it. The streamwise difference already appears
  in the no-pulse control. Reducing the circumference from 32 to 24 sectors
  gives 18,127.36 Pa. Doubling the axial mesh from 12 to 24 gives
  18,152.07 Pa. The axial duct model gives 18,112.19 Pa and 122.76 nm
  versus 122.83 nm for the baseline 3-D liquid.
* The worst joint energy defect was 8.65 × 10⁻¹⁰ relative to the larger of
  peak stored energy and the maximum magnitudes of accumulated exterior
  and end work. Every interface passed the coupling tolerances within
  12 iterations. The raw change in gas load is evidence of feedback.
  Its magnitude still depends on acoustic scaling and resolution.

## Reproduce the comparison

The generation command writes eleven one-worker inputs and shorter pilots.
The pilots start the pulse early. Use a fresh run directory for every
case. Check the resource estimate for each grid and run all production
cases from the same Terra and ASTRA builds.

```sh
python -m tools.pipe modes --out runs/pipe-modes
python -m tools.pipe generate --feedback --out runs/pipe-inputs
terra run runs/pipe-inputs/pilot-pipe-pulse.json --out runs/pilot-pipe-pulse
terra estimate runs/pipe-inputs/pipe-pulse.json --pilot runs/pilot-pipe-pulse
mkdir -p runs/crossflow
for input in runs/pipe-inputs/pipe-*.json
do
    name=$(basename "$input" .json)
    terra run "$input" --out "runs/crossflow/$name" || break
done
python -m tools.pipe_feedback --runs runs/crossflow --out runs/pipe-results --plot
```

To redraw the figure from the archive alone, run
`python -m tools.pipe_feedback --redraw docs/studies/pipe.json --out runs/pipe-plot --plot`.
