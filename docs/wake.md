# What the 3-D flow grid resolves

A Smagorinsky coefficient selects a closure. It says little on its own about the scales represented by a particular Cartesian grid. For example, the independent [Jones, Sandberg & Sandham section study, section 2.4 and Table 3](https://eprints.soton.ac.uk/55698/1/JonesSandbergSandhamJFM2008.pdf#page=10) examined wall units, skin friction and spanwise spectra in a body-fitted direct simulation. Its conditions and discretization differ from the Terra wing. In particular, a Cartesian spacing of a few sites across the entire maximum airfoil thickness cannot establish boundary-layer resolution.

## Collect a time history of the wake

```sh
terra estimate cases/wing-wake.json
terra run cases/wing-wake.json --out runs/wake
terra wake runs/wake --out runs/wake-summary.json
```

Set `wake_interval` to the number of physical steps per sample, or omit it for no extra probes. Both fixed and moving three-dimensional wings support these measurements. The monitor reads only the committed fluid state. Probing during a coupling trial would count some time steps multiple times. Rejected steps contribute no samples. Each run folder covers only the part of the trajectory computed in that run, including after a restart. The monitor changes no equations or restart state.

The [wing study generator](../tools/wing_matrix.py) includes driven, fixed, separated, subgrid-off, half-step and larger-box controls. For the regular spacing and `lattice_speed=0.06`, one sample every `cells_per_chord` steps gives one observation every 0.06 chord transits. The half-step wake variant doubles the step interval to retain this physical cadence. A full velocity, density and viscosity copy of the entire lattice is unnecessary.

`wake.npz` contains `step`, `x_m`, `y_m`, `z_m`, and `samples[time,x,y,z,field]`. Fields are x, y and z velocity in m/s, density in kg/m³, and subgrid kinematic viscosity in m²/s, all saved as 32-bit values. Use the step numbers and `metadata.json` for physical time. Reference x stations are 1.25, 1.75 and 2.50 chord lengths from the nominal leading edge. Seven fixed horizontal lines cover z/c from −0.375 through +0.375 with nominal spacing 0.125. The actual nearest lattice coordinates are recorded. Each line covers the **full periodic span**, including the clearance outside both tips. Compare different boxes at equal physical spanwise wavelengths, as the integer mode frequencies change.

## Remove the imposed harmonic and test the energy accounting

For one x station write $\mathbf v=\mathbf u/U$. Subtract the time mean at each point to obtain the fluctuation. Use equal weights in time, across y sites and between sampled z lines. Report

$$
K^*=\tfrac12\langle\|\mathbf v-\overline{\mathbf v}\|^2\rangle_{t,y,z}.
$$

Project the centred signal onto a linear time trend. For a continuous sinusoidal gust, then project onto sine and cosine at the imposed frequency after making that pair orthogonal to the constant and linear terms. QR factorization makes the projections additive even on partial cycles. A post-pulse interval uses only the constant and trend. The default is the last half of the available record. Choose `--after` in seconds to change the interval. A mixed forced and free interval is rejected.

Take a one-sided discrete Fourier transform of the residual along the periodic y direction, with coefficients divided by the site count. The energy at each positive mode includes its conjugate, counting the even-length Nyquist mode once. Sum over the three velocity components and average over t and z. The sum of the drift, the harmonic contribution after drift and all remaining modes must match $K^*$ to numerical precision. A synthetic check exercises even and odd lengths, the zero mode and the Nyquist limit.

- `span_varying_fraction` is the fraction of residual energy in nonzero spanwise modes. A value near zero can indicate close to two-dimensional motion in the sampled window.
- `short_wave_fraction` is the fraction of residual energy at wavelengths of **four sites or fewer**. It is a warning about content near the grid limit. A small value could also result from excessive numerical diffusion.
- `sgs_to_molecular` reports the mean, 95th percentile and maximum of the ratio of eddy viscosity to molecular viscosity. Neither viscosity nor its ratio is the fraction of turbulent energy that has been resolved.
- `max_abs_relative_density_change` is measured at the wake samples. The run summary instead reports the largest instantaneous departure across the grid at stored frames. This can include startup.

The residual can include coherent vortex shedding, higher gust harmonics, transients, numerical modes and turbulence. These diagnostics cannot partition those sources or measure missing scales. Check the force, displacement, pressure and frequency changes with refinement, wall treatment and box size. Periodic one-plane controls cannot be interpreted as three-dimensional LES.

## Driven 3-D NACA 0012 at 37.5 Hz

The 80 mm chord, 160 mm span wing is clamped at one end, inclined
5° and exposed to a 7.5 m/s stream at Re = 40,000. A transverse gust
of amplitude 0.3 m/s continues throughout the record. Use the final
six cycles of the 0.32 s trajectory. The fit uses every structural
endpoint. Separate three-cycle fits give the vertical bars below.
The [steady inlet study](steady-inlet.md) removes the gust and changes
the incidence. A harmonic response here does not diagnose flutter.

![Tip and lift amplitudes on the driven wing and spatial spectra in the wake](figures/wake.png)

The [data](studies/wake.json) include the rigid references, response
fits, control inputs, failure records and spatial mode energies. The
table uses the estimated exterior load for the diffuse wing and the
actual integrated reaction for the sharp wing. The last three columns
use a station 1.75 chords downstream from the leading edge. The
residual fraction is relative to the fluctuation energy. The short-wave
fraction is relative to residual energy alone.

| Wall | Cells per chord | Tip (mm) | Lift amplitude | Rigid lift amplitude | Residual | Short waves | Mean $\nu_t/\nu$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diffuse | 16 | 0.6112 | 0.11956 | 0.09771 | 48.21% | 0.207% | 7.11 |
| Diffuse | 24 | 0.5177 | 0.11170 | 0.09980 | 70.81% | 0.298% | 3.68 |
| Diffuse | 32 | 0.4315 | 0.09264 | 0.07677 | 75.77% | 0.237% | 2.09 |
| Sharp | 16 | 0.4650 | 0.09558 | 0.08317 | 4.11% | 0.419% | 5.13 |
| Sharp | 24 | 0.3991 | 0.08656 | 0.07778 | 20.10% | 0.103% | 2.32 |
| Sharp | 32 | 0.4109 | 0.08725 | 0.07924 | 47.77% | 0.038% | 1.45 |

Changing the grid from 24 to 32 cells per chord lowers the diffuse tip
amplitude by 16.6% and raises the sharp tip amplitude by 3.0%. The gap
between the two values narrows to 0.0206 mm. The residual fractions
still differ by 28 percentage points. At the same two 32-cell runs the
relative discrete energy errors are below $5\times10^{-10}$. This
checks the mechanical work calculation under each computed load. It
places no comparable bound on the aerodynamic error.

At 16 cells per chord enlarging the domain changes the diffuse and sharp
amplitudes to 0.5200 and 0.4566 mm. Halving the time step instead gives
0.6484 and 0.4791 mm. Turning off the subgrid model stops both runs at
the low-Mach guard, after 2,102 accepted steps with the diffuse wall
and 5,141 with the sharp wall. These runs cannot supply a late-time
response. The dependence on the closure, step, domain and wall still
requires a resolution study for any application.

### Reproduce the comparison

```sh
python -m tools.wake_study --study docs/studies/wake.json --out runs/replot-wake --plot
# To repeat the driven pairs, create inputs with the original names.
python - <<'PY'
from pathlib import Path
from terra.output import save_json
from tools.wing_matrix import matrix
root = Path("runs/wake-inputs")
root.mkdir(parents=True)
for wall in ["diffuse", "sharp"]:
    for name, cfg in matrix([16, 24, 32], [], 5, wall=wall, boundary="radiation", collision="recursive").items():
        if "gust-wake" in name:
            save_json(root / (name + ".json"), cfg)
PY
name=sharp-rec-rad-gust-wake-32
terra run "runs/wake-inputs/pilot-$name.json" --out "runs/pilot-$name"
terra estimate "runs/wake-inputs/$name.json" --pilot "runs/pilot-$name"
terra run "runs/wake-inputs/$name.json" --out "runs/$name"
# Repeat for each chosen control and rigid reference, keeping the same root.
python -m tools.wake_study --runs runs --out runs/repeated-wake --plot
```

The aggregate tool records incomplete comparisons separately. The
[steady inlet analysis](steady-inlet.md) handles the bounded wall
retries in that study.
