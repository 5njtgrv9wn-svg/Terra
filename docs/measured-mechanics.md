# Structural and two-fluid comparisons

These measurements use the [comparison plan](protocol.md), SI units, double precision and fixed input properties. Use `terra validate --agard --out runs/mechanics` for the calculations here. The reported norms, input values and full-precision data can be checked in [the comparison file](results/verification.json). For flow and wing experiments see the [validation overview](validation.md).

## Force, displacement and vibration

A 10 N force acts uniformly on the end of the 300 × 20 × 10 mm 6061-T6 cantilever. In the Euler–Bernoulli limit the end deflection is −0.782609 mm and the first frequency is 90.7362 Hz. The FE deflection is the work-conjugate average over the loaded face. Finite thickness, Poisson constraint near the clamp and the 3-D treatment can produce a residual difference even on a refined mesh.

| Hex8 cells | End motion (mm) | Difference in magnitude | First mode (Hz) | Difference |
| --- | ---: | ---: | ---: | ---: |
| 15 × 2 × 2 | −0.76802 | −1.864% | 91.823 | +1.198% |
| 30 × 4 × 4 | −0.77398 | −1.102% | 91.371 | +0.700% |
| 60 × 6 × 6 | −0.77699 | −0.717% | 91.140 | +0.445% |
| 120 × 8 × 8 | −0.77828 | −0.553% | 91.041 | +0.336% |

The fine model returned +9.99999996 N on the clamp. Twice the integrated strain energy differed from final force times displacement by 2.6 × 10⁻⁹ relative. The first mode accounts for 97.06% of static compliance for this load. That fraction is specific to the load. It cannot be transferred to an airfoil.

The [AGARD 445.6 comparison](solid.md) checks a different geometry and anisotropic stiffness. The four dry frequencies were 9.4885, 39.8211, 49.4032 and 96.0084 Hz, against 9.60, 38.10, 50.70 and 98.50 Hz. The maximum absolute relative difference was 4.52%. The fine model was 7.46% lighter than the 1.86 kg experimental mass reported in [Table 2](https://ascelibrary.com/doi/full/10.1061/%28ASCE%29AS.1943-5525.0001232). The different inputs reported by other sources and orientation and support sensitivity are discussed in the structural notes. No stiffness or density was fitted to the measured frequencies.

## Fluid on each side of an elastic wall

The Lamé problem applies 2.5 MPa inside a thick cylinder, 0.3 MPa outside, with axial strain fixed to zero. The analytical bore displacement is 0.593810 µm. The radial displacement error uses all the nodes and the hoop stress error uses element means compared to reference values at radial midpoints. Both use the Euclidean norm of the difference divided by the norm of the reference.

| Radial × circumferential cells | Bore motion (µm) | Radial displacement error | Hoop stress error |
| --- | ---: | ---: | ---: |
| 2 × 12 | 0.57460 | 3.078% | 0.990% |
| 4 × 24 | 0.58852 | 0.835% | 0.348% |
| 8 × 48 | 0.59245 | 0.213% | 0.096% |
| 16 × 96 | 0.59347 | 0.053% | 0.025% |

In the independent rigid, sealed duct test, halving both the acoustic cell size and the time step reduced relative pressure error from 0.005639 through 0.001417 and 0.0003547 to 0.0000887. The last observed order was 1.9995. At 64 cells the energy changed by 1.2 × 10⁻¹⁴ relative.

Next we replace the two prescribed pressures by independent compressible, sealed columns. The [continuum radial mode](coupling.md) is 46,301.40 Hz. The assembled monolithic eigenproblem includes both fluid stiffnesses. Its shift from the continuum isolates spatial discretization. The last column uses a separately iterated physical-time simulation with 64 steps per continuum period.

| Radial × angular | Monolithic frequency (Hz) | Spatial difference | Coupled frequency (Hz) |
| --- | ---: | ---: | ---: |
| 1 × 12 | 47,348.71 | +2.262% | 47,309.03 |
| 2 × 24 | 46,561.25 | +0.561% | 46,523.46 |
| 4 × 48 | 46,366.24 | +0.140% | 46,328.98 |

On 2 × 24 cells, going from 32 to 64 to 128 steps per period reduced the frequency discrepancy from the spatially discrete mode from 0.3224% to 0.0812% to 0.0203%. The spatial and temporal errors have opposite signs here. Their partial cancellation at coarse resolution can make error against the continuum misleading.

At the planned 48-step condition the displacement history differed from the analytical **time-discrete** solution by 1.73 × 10⁻¹³ relative. The maximum relative energy error was 3.14 × 10⁻¹³ or less and the largest ratio of residual to tolerance over accepted steps was 0.984. Up to six trials were needed. The frequency error against the **continuum** was 0.416%. These results distinguish coupling consistency from accuracy on a finite grid.

In [the pulse example](../cases/tube.json), the outer duct reached 17.98 kPa peak magnitude through wall motion. Maximum displacement was 0.2214 µm. The maximum energy defect was 8.89 × 10⁻¹⁵ J against 7.50 × 10⁻⁵ J supplied by the pulse. Both fluids use small-amplitude one-dimensional acoustics with cross-section averaging. This test does not model a 3-D turbulent liquid.

## Independent flutter checks

The same [linear formulation](wing.md) uses two lag states for screening and an exact frequency-domain lift function to refine neutral oscillations. These calculations are independent of the immersed flow model.

| Case | Neutral speed (m/s) | Reference (m/s) | Frequency (rad/s) | Reference (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| [NACA Wing II experiment, Table X](https://ntrs.nasa.gov/api/citations/19930083408/downloads/19930083408.pdf#page=52) | 35.0554 | 34.8691 | 82.1518 | 77.2 |
| [Goland published strip model, Tables 1–2](https://www.mdpi.com/2226-4310/9/9/483) | 136.9504 | 137.4 | 70.0183 | 69.351 |

For Wing II the differences are +0.53% and +6.41%. The original classical calculation predicted 78.5 mph and 81.8 rad/s. The measured point was at −1.36° with an assumed gyration radius in the analysis. The speed agreement gives limited information about general stall flutter.

For Goland the differences are −0.33% and +0.96%. Increasing the number of bending and torsion functions per family from one, to two, to six changed neutral speed from 136.8065 to 136.9496 to 136.9504 m/s. The predicted divergence speed was 252.278 m/s versus 252.31 m/s. The smallest normalized dynamic-stiffness residual at neutral was below 10⁻¹² in each problem. The reference for this case is a published model calculation.
