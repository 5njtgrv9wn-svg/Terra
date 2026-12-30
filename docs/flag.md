# Steady channel comparison

We use the [Turek–Hron geometry and material definitions](https://www.mathematik.tu-dortmund.de/papers/TurekHron2006.pdf) and the refined [2010 comparison, Table 2](https://riemann.mathematik.uni-dortmund.de/papers/TurekHronMadlikRazzaqWobkerAcker2010.pdf#page=16). This is an additional, independently specified benchmark following the [original plan](protocol.md). The reference is a continuum numerical result from a different, boundary-fitted method.

| Quantity | Rigid CFD1 | Coupled FSI1 |
| --- | ---: | ---: |
| Streamwise tip motion in µm | 0 | 22.7 |
| Upward tip motion in µm | 0 | 820.9 |
| Total drag per metre in N/m | 14.2929 | 14.294 |
| Total lift per metre in N/m | 1.11905 | 0.7637 |

Rigid targets use the last refined row of the [original CFD1 test, Table 5](https://www.mathematik.tu-dortmund.de/papers/TurekHron2006.pdf#page=9). The small vertical offset of the cylinder determines the sign of the net lift. Compare drag, lift, both displacements and the change from the rigid control individually.

## Configuration

The channel is 2.50 m by 0.41 m. The circular cylinder of radius 0.05 m has centre (0.20, 0.20) m. The 0.02 m thick beam joins the curved back face of the cylinder and extends to (0.60, 0.20) m at its tip centre. In Terra the paper's vertical direction is z. The y axis is out of plane. The wall-normal spacing divides the channel height exactly and there is one periodic y cell. Integrated force is divided by the y pitch for the per-metre load. Beam cross-sections are extruded by the same pitch, with zero spanwise displacement throughout, symmetric loading and a clamped circular attachment.

The inlet is parabolic with mean speed 0.2 m/s. The outlet fixes gauge pressure at zero, and the channel walls use halfway bounce-back. The fluid has density 1000 kg/m³ and kinematic viscosity 0.001 m²/s, so the diameter Reynolds number is 20. Eddy viscosity is off. The beam has shear modulus 0.5 MPa, Poisson ratio 0.4, Young modulus 1.4 MPa and density 1000 kg/m³. A finite-strain St Venant–Kirchhoff solve accounts for axial motion due to bending. Linearized mechanics is available for sensitivity studies.

## Decision rules

This example solves for a **steady** fixed point. The lattice advances in blocks, with the current surface held at rest within each block. At the end of a block, the mean loads give a new elastic equilibrium. Under-relaxation updates the surface for the next block. The transient history is a record of convergence to equilibrium. It has no interpretation as a physical vibration. The dynamic wing, sandwich and tube examples use the common physical time controller instead.

An immersed wall sees a pressure jump. To estimate the external beam load we remove the fictitious fluid's interior pressure contribution using the mean gauge pressure on a line inside the beam. We apply this correction to the open beam surface only. The integrated force on the **whole** closed obstacle uses the original reaction because a uniform interior pressure integrates to zero on a closed surface. Report the sampled interior pressure variation and repeat without the correction. Interior shear and nonuniform pressure can remain a source of error. Check the sensitivity of the small horizontal displacement especially.

Before comparing to the reference, inspect the last four blocks. Report the range of each quantity, remaining change in wall displacement, bulk flux difference and RMS slip. For a settled solution aim for a relative lift and drag range below 1%, a maximum equilibrium displacement correction smaller than 1 µm, and relative flux imbalance below 0.5%. Compare resolutions with at least two different numbers of fluid cells per diameter and compare rigid to coupled cases. Record misses. These criteria check stationarity separately from agreement with the published row. Large-deflection periodic FSI2 and FSI3 are outside this comparison.

## Measurements

The test uses six immersed wall iterations, a compatible 112 × 6 beam mesh and relaxation 0.5. The short runs used 30 s of fluid iteration at a lattice inlet speed of 0.04. The long runs use 80 s, one-second blocks, a 15 s ramp and 25 s before the first deformation update. The half-step setting changes the lattice speed to 0.02. That doubles the artificial sound speed, reducing the density variation needed to sustain a given pressure gradient. It leaves the physical speed and Reynolds number fixed.

The following means are over the last four blocks. Parentheses give signed errors relative to the corresponding row at the top of this page.

| Model | Sites per diameter | Drag N/m | Lift N/m | Downstream µm | Up µm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rigid | 20 | 15.1584 (+6.06%) | 1.16876 (+4.44%) | 0 | 0 |
| Rigid | 40 | 14.6958 (+2.82%) | 1.13047 (+1.02%) | 0 | 0 |
| Flexible | 20 | 15.1640 (+6.09%) | 0.79599 (+4.23%) | 24.862 (+9.52%) | 839.303 (+2.24%) |
| Flexible | 40 | 14.7036 (+2.87%) | 0.77607 (+1.62%) | 23.455 (+3.33%) | 813.426 (−0.91%) |

The reduction in total lift from rigid to flexible was 0.37277 and 0.35439 N/m compared with the difference 0.35535 N/m between the two reference values. The drag *increase* of 0.00776 N/m on the 40-site grid exceeds the very small difference of 0.0011 N/m between the references. The remaining error in total drag is much larger than either increment.

| Sites per diameter | Model | Largest relative force range | Correction µm | Volume flux difference | Mass flux difference | RMS slip / mean speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 20 | Rigid | 5.66 × 10⁻⁷ | 0 | 0.2693% | 0.00291% | 0.0647% |
| 40 | Rigid | 5.49 × 10⁻⁷ | 0 | 0.2656% | 0.00171% | 0.0310% |
| 20 | Flexible | 5.71 × 10⁻⁷ | 0.000198 | 0.2694% | 0.00291% | 0.0611% |
| 40 | Flexible | 5.55 × 10⁻⁷ | 0.000205 | 0.2657% | 0.00170% | 0.0309% |

All four met the original settling criteria. For each block the solver averages slip over the steps, and samples mass and volume flux at its end. The table uses the largest absolute value across the four blocks. Volume flux is normalized by the nominal mean inlet speed times the channel cross-section. The analogous mass calculation integrates signed $\rho u_x$ and divides by the reference density times that same volume rate. These are section diagnostics. Reducing compressibility helps the volume check even though the observed mass mismatch is already much smaller.

### Misses and sensitivities

The short 20-site rigid and flexible cases had volume imbalance near 8.63%. The finite beam still required 11.59 µm of displacement correction. For the longer 20-site case at lattice speed 0.04 the flexible result looked stationary, with beam correction 0.0104 µm and upward displacement 839.61 µm, but 1.100% volume imbalance failed the 0.5% limit. These cases remain in the record. They motivated the half-step comparison above.

For the latter unsettled calculation the pressure correction reduced downstream motion from 27.670 to 24.750 µm. Upward motion changed by only 0.032 µm. Even in the settled 40-site run, the mean internal pressure was 39.33 Pa and the interior line spanned as much as 18.84 Pa. Subtracting a uniform contribution cannot reproduce that variation. The signed vertical error changes sign on refinement, so the two values alone do not establish an asymptotic rate.

### Reproduce

```sh
terra run cases/flag.json --out runs/flag-default
python tools/flag_matrix.py --out runs/flag-inputs --levels 20 40
terra run runs/flag-inputs/flag-rigid-half-dt-40-long.json --out runs/cfd1
terra run runs/flag-inputs/flag-finite-half-dt-40-long.json --out runs/fsi1
```

The [input generator](../tools/flag_matrix.py) also writes the short, extended, uncorrected, linear, wall-iteration and solid mesh variants. The [default case](../cases/flag.json) is the 20-site long half-step run. On the study machine it took around one minute, compared to about six minutes for 40 sites. The CSV contains both the equilibrium defect and each block's pressure range. `fields.npz` contains the final beam displacement, nodal reactions and the channel fields.
