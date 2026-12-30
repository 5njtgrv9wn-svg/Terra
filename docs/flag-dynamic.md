# Unsteady Turek–Hron FSI2

The [20-site half-step case](../cases/flag-dynamic-half-dt.json) and the 30-site refinement both reached a periodic vibration and met the comparison targets below. The [initial 20-site case](../cases/flag-dynamic.json) overpredicted drag amplitude by 22.9%. The 20-site half-step agreement is sensitive to numerical choices. Increasing either the structural basis or the immersed-wall sweeps moved the horizontal midrange outside its target. The comparison tests a two-dimensional laminar wake and a flexible beam. It cannot establish accuracy for a turbulent three-dimensional wing.

## Comparison plan set before the first pilot

The aim is to reproduce the coupled vibration of an elastic beam behind a fixed cylinder. This case advances both the flow and the beam in physical time. The [steady flag](flag.md) has a different speed, density ratio and coupling scheme.

Use the geometry, initial condition and FSI2 parameters of [Turek and Hron, sections 2 and 4.3](https://www.mathematik.tu-dortmund.de/papers/TurekHron2006.pdf). The primary comparison uses the [revised values from Turek, Razzaq and Hron, slide 11](https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/TurekRazzaqHron2010.pdf#page=11). The [original reference row, Table 14](https://www.mathematik.tu-dortmund.de/papers/TurekHron2006.pdf#page=13) is a separate comparison. Both are numerical references. Each entry below gives the midrange ± half-range, then the frequency.

| Observable | Revised reference | Original reference |
| --- | ---: | ---: |
| Tip x, mm | −14.85 ± 12.70, 3.86 Hz | −14.58 ± 12.44, 3.8 Hz |
| Tip z, mm | 1.30 ± 81.70, 1.93 Hz | 1.23 ± 80.60, 2.0 Hz |
| Drag, N/m | 215.06 ± 77.65, 3.86 Hz | 208.83 ± 73.75, 3.8 Hz |
| Lift, N/m | 0.61 ± 237.80, 1.93 Hz | 0.88 ± 234.20, 2.0 Hz |

The inlet profile is a parabola with mean 1 m/s, raised over two seconds by the specified half cosine. The 2.50 m by 0.41 m channel starts at rest. The cylinder has radius 0.05 m, centered at (0.20, 0.20) m. A 0.02 m thick beam is clamped on the aft arc. Point A starts at (0.60, 0.20) m. Positive x points downstream and positive z points up. The fluid has density 1,000 kg/m³ and kinematic viscosity 0.001 m²/s, giving Reynolds number 100 on the diameter. No subgrid model, imposed gust, initial perturbation, gravity or mechanical damping is used. The displaced center relative to the channel midheight breaks symmetry.

The solid has density 10,000 kg/m³, Young modulus 1.4 MPa and Poisson ratio 0.4. Use [finite-strain dynamics](finite-dynamics.md), plane strain and the physical motion of both beam surfaces and the tip. Use the same endpoint time for every [implicit coupling trial](coupling.md). The default has eight vibration modes and static corrections from the first three modes. The coupled response frequency is an output. No material, force scale or frequency is fitted.

### Force convention

Report the force **on the complete obstacle**, integrated over cylinder and beam, divided by the periodic depth. Save the raw immersed reaction as well. The computation includes fictitious fluid inside the object. The primary estimate adds the mass of the displaced beam fluid times its local acceleration, integrated with the consistent mass matrix. The corresponding co-moving approximation in the beam equation reduces the mass density by 1,000 kg/m³. These are two uses of the same balance, one for reporting and the other for dynamics. The fixed cylinder has zero structural acceleration.

[Uhlmann’s rigid-body momentum balance, equation 13a and Appendix B](https://arxiv.org/pdf/1809.08170) gives a useful reference for the interior mass term. Applying this idea locally to a deforming solid is an approximation. The deforming beam has an open attachment cross-section. Remove the approximately uniform interior pressure from the beam load on its three exposed sides. Use the mean pressure inside the stationary cylinder as the pressure at the cut, extrapolated from accepted samples. Update the area vectors at every trial. On the whole closed object the uniform correction cancels. The raw force plus displaced inertia is the primary total. Pressure variation, interior flow relative to the solid, finite wall slip and spatial smoothing remain sources of error.

### Measurement and decisions

1. Start from the [default case](../cases/flag-dynamic.json). Use 35 s as the target horizon. Compare at least two fluid grids and two lattice speeds if resources allow. The initial plan is 10 and 20 sites per diameter at bulk lattice speed 0.04 and a half-step comparison at 0.02. At 10 sites the 0.02 m beam spans only two lattice intervals. Opposing wall kernels overlap. Treat that grid as a coarse sensitivity check. Higher resolution, an additional basis and more wall iterations are useful follow-ups. Keep the physical setup fixed.
2. Save unfiltered accepted loads and tip motion at every step. Find the last six complete vertical cycles after the ramp using downward crossings of the vertical midrange of the last eight seconds. Interpolate crossing times. Report peak-to-peak ranges from the samples of the last complete cycle, with crossing values included. Compute midranges and amplitudes from the extrema following [section 3 of the original paper](https://www.mathematik.tu-dortmund.de/papers/TurekHron2006.pdf). Find each channel's dominant frequency independently from the Hann-windowed spectrum over the six cycles. Also report the inverse mean vertical period. Keep raw force comparisons alongside corrected values.
3. Report periodicity separately from agreement. For a settled comparison require the last six periods and vertical amplitudes to vary by at most 5% of their respective means. The corresponding ranges of horizontal motion and both force amplitudes must stay within 10% of their means. Require mean wall slip below 1% of the nominal bulk speed, absolute mean signed mass-flow discrepancy below 1%, and convergence on every accepted step. A short run or an unresolved response does not establish benchmark agreement.
4. For each observable, compare the amplitude within 10% and the frequency within 5% of the revised value. Compare the large horizontal and drag midranges within 10% of their magnitudes. For the small vertical and lift midranges use an absolute tolerance of 5% of the corresponding reference amplitude. These are Terra reporting targets. Preserve failed checks, grid and step sensitivity and original signed errors. A pass also requires a settled result at the requested 35 s horizon. The [steady comparison](flag.md) and the transient benchmark remain independent.

## How it advances

The [authors’ mesh and time-step comparison](https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/TurekHronMadlikRazzaqWobkerAcker2010.pdf#page=14) also shows the force convention and the signal shapes. The channel in ASTRA uses the pinned regularized D3Q19 collision model with periodic y, fixed halfway no-slip z walls and zero gauge pressure at the outlet. Set $h = 0.1/n$ m for $n$ sites across the cylinder. There are $(25n+1)\times 1\times(4.1n)$ sites, beginning at $(0,0,h/2)$. The slice depth is $h$. Set $\Delta t=h U_\mathrm{lattice}/U_\mathrm{bulk}$. Halving the step at fixed geometry doubles the numerical sound speed. This sensitivity includes weak compressibility and wall forcing, along with time discretization.

The beam uses compatible trilinear bricks with one cell in the spanwise direction. Both spanwise faces have zero y displacement and symmetric motion under symmetric loading. The curved root is fixed. Each time step uses average-acceleration Newmark with a Newton solve for the total Lagrangian St Venant–Kirchhoff force. The default approximation includes eight modes and up to six static modal derivatives from the first three. Dry frequencies use the physical mass. For the coupled solve, a constant reduction of the moving mass by 10% approximates co-moving interior fluid. The external added mass develops through the fluid trial. There is no prescribed added-mass coefficient for the exterior.

In each Aitken iteration ASTRA starts from the same committed populations and receives both the moving beam and the stationary cylinder. Bilinear face interpolation gives the position and velocity of each moving marker. The transpose transfers the integrated force to the same solid nodes. Motion, velocity and force on the beam must satisfy their respective tolerances at the same step. On failure neither solver advances. Iterations in the inner immersed-wall projection are independent of those coupling checks. Interpolation over three lattice sites per axis spreads the boundary across a finite distance. Residual slip, overlap between the two sides and imperfect pressure recovery can bias both the force and the onset of vibration.

For the pressure estimate use sites within 20 mm of the cylinder center. For each endpoint iterate use the same extrapolation $2p_n-p_{n-1}$, starting from zero gauge pressure. Only this auxiliary correction uses the previous samples. The fluid reaction, moving surface vectors and structural response are evaluated at the candidate endpoint. If $A_j$ and $n_j$ are a marker's current area and outward unit normal, subtract $(2p_n-p_{n-1}) A_j n_j$ from the raw beam reaction. For the total force per unit depth add $\sum_i m_i^f a_i/h$ to the raw closed-obstacle reaction per unit depth, with $m_i^f=\int_{V_0}\rho_f N_i\,dV$. Setting `displaced_mass` to false disables this reporting correction as well as the beam mass reduction. Setting `correct_pressure` to false disables the pressure estimate in the structural solve.

### Geometry checks at large deflection

The general finite solver uses a sufficient bound on the symmetric displacement gradient and falls back to full geometry checks. For this extruded layer a second sufficient test reduces the cost of large rotations. Because both span planes stay at fixed y, the Jacobian on a unit reference brick is the positive depth times a two-dimensional determinant in x and z. Each tangent in the section is a convex combination of the four corresponding directed edges. The determinant is consequently a convex combination of sixteen pair determinants. Checking all sixteen gives a lower bound throughout the element.

Let the smallest pair determinant be $A>0$ and the largest edge norm be $L$. If all edge changes are bounded by $d$, each determinant changes by at most $2Ld+d^2$. For $d<A/(4L)$ more than $7A/16$ remains positive, since $A\le L^2$. Terra bounds $d$ using the sum of absolute modal increments times the corresponding maximum edge lengths of the shape fields. Reusing this bound avoids changing the equations or skipping checks. When neither sufficient test holds, the general element geometry check runs.

## Reproduction

Follow the [project build instructions](../README.md) for ASTRA LES and Terra. The five grid and time-step runs used [ASTRA 22f6039](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22f603905aa4a3afdf877760611c65f39c2da26f/les). The two additional sensitivities and a repeat of the 20-site half-step case used [ASTRA 2216615](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22166150cd4029fed55b7567861c482723a48e3a/les). Put the chosen build’s `les` directory on `PYTHONPATH`. Each simulation needs a new output directory.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
terra run cases/flag-dynamic-half-dt.json --out runs/dyn-n20-u020-e112x6-m8q3-i6
python tools/dynamic_flag.py --out runs/dyn-inputs --levels 10 20 30 --sensitivities
terra run cases/flag-dynamic.json --out runs/dyn-n20-u040-e112x6-m8q3-i6
terra run runs/dyn-inputs/dyn-n10-u040-e112x6-m8q3-i6.json --out runs/dyn-n10-u040-e112x6-m8q3-i6
terra run runs/dyn-inputs/dyn-n10-u020-e112x6-m8q3-i6.json --out runs/dyn-n10-u020-e112x6-m8q3-i6
terra run runs/dyn-inputs/dyn-n30-u020-e112x6-m8q3-i6.json --out runs/dyn-n30-u020-e112x6-m8q3-i6
python tools/dynamic_flag.py --summarize runs/dyn-n10-u040-e112x6-m8q3-i6 runs/dyn-n20-u040-e112x6-m8q3-i6
python tools/dynamic_flag.py --check runs/dyn-n20-u020-e112x6-m8q3-i6
```

The file names encode the fluid resolution, bulk lattice speed multiplied by 1,000, structural mesh, number of modes, number of modes used for quadratic enrichment and immersed-wall iteration count. For instance `n20-u020-e112x6-m8q3-i6` uses a 0.1 ms step. All reported comparisons start from rest.

The [plotting script](../tools/plot_dynamic_flag.py) uses Terra’s optional `plots` dependencies. It selects the finest baseline grid, takes the final two complete vertical cycles directly from the accepted history and places the published range and midrange behind each trace. It also shows the signed amplitude errors across the supplied cases. The figures can be redrawn from the compact `plot-data.json` and `cycles.npz` pair without restarting the solvers.

```sh
python tools/plot_dynamic_flag.py --out runs/dyn-plots runs/dyn-n??-u0??-e112x6-m8q3-i6
python tools/plot_dynamic_flag.py --from-data runs/dyn-plots --out runs/dyn-redraw
```

Each run saves the following files.

- `history.csv` records each newly accepted step. The ratio is the largest normalized coupling residual. The fluid flux diagnostics are outlet minus inlet, divided by the nominal bulk volume or mass flow. Kinetic energy uses the effective mass. Work is the cumulative trapezoidal nodal force integrated against the displacement increment. The difference between kinetic plus elastic energy and work checks the structural time integration. It does not measure total energy conservation in the open fluid domain.
- `trace.npz` contains the signals needed for the six-cycle comparison. It includes all prior accepted samples after a restart. `summary.json` contains separate settling, duration and agreement checks, per-cycle statistics and signed errors against both references.
- `fields.npz` saves frames over the last `snapshot_window_s` seconds covered by this run. The reference mesh, tip node IDs, cylinder marker positions, spacing, step and time accompany nodal displacement, velocity, acceleration and applied force, moving surface markers and the complete x–z fluid fields. Pressure is gauge pressure in Pa. The reported peak lattice speed and density departure cover the saved frames only.
- `restart/index.json` identifies a matching pair of ASTRA populations and beam data by SHA-256. Use `--restart runs/PREVIOUS/restart` with a new absolute `duration_s` greater than the saved time. The physical configuration, numerical basis and coupling tolerances must match. The wall pressure estimates, previous force, cumulative work and comparison signals continue from the checkpoint. Use `checkpoint_s` of zero to disable checkpointing.

The `--check` command independently integrates the full Hex8 quadrature on each saved frame. It recomputes elastic and kinetic energies, the minimum and maximum deformation determinant, volume change, clamp and plane constraints, and the virtual-work residual. The reported residual is projected onto the retained basis and normalized by the peak projected norm of the applied, inertial or internal load. A small value verifies that the equations in this basis were solved. Basis convergence requires a separate comparison. The command also interpolates pressure and velocity at the central 80% of the moving beam centerline. Relative interior velocity and pressure variation indicate how well the co-moving and uniform-pressure assumptions hold. The centerline includes fluid cells within the regularized wall layer on coarse grids.

## Implementation checks

The restart regression compares the uninterrupted and resumed fluid fields, structural state and complete comparison trace. Synthetic signals with independent horizontal and vertical frequencies test the extrema, spectral estimate, short-run decision and missed criteria. The geometry regression includes a brick whose two end faces have positive orientation while the interior collapses.

A separate check used the first 80,055 accepted steps of the 20-site case at bulk lattice speed 0.04. Through 16.011 s the histories with and without the layer-specific determinant certificate matched byte for byte. The comparison includes the initial ramp, instability growth and large-amplitude motion. Both runs started from rest.

### Outlet pressure diagnostic

The drag oscillates at approximately twice the vertical frequency. The lattice fluid is weakly compressible. As a separate diagnostic after the first two 35 s runs, compare the second harmonic of the pressure field with the wave sustained by the observed outlet velocity in an idealized channel. This check has no effect on the fluid, force correction or pass criteria.

Use the vertical crossing frequency $f$ from the complete cycles. On the saved frames extract the mean and first four sine and cosine harmonics by least squares, using the actual sampling times. At $2f$ take the complex amplitude of the section-averaged outlet velocity $U_L$ and the section-averaged pressure $P(x)$, using the convention $e^{i\omega t}$. The numerical sound speed is $c=h/(\sqrt{3}\Delta t)$ from the ASTRA lattice equation of state. Neglecting viscosity and convection, linear acoustics gives $P''+(\omega/c)^2P=0$ with $P(L)=0$ and $P'(L)=-i\omega\rho U_L$. Thus

$$
P_{\mathrm{wave}}(x)=i\rho c U_L\sin[\omega(L-x)/c],\qquad \omega=4\pi f,\quad L=2.50\,\mathrm{m}.
$$

Use all sections $1\le x<L$ m. The relative error is the norm of the complex pressure difference divided by the norm of measured pressure, so both amplitude and phase matter. No pressure coefficient or phase is fitted. The check is omitted for short, unsettled or sparsely sampled runs. It can identify an acoustic contribution to the channel pressure. It cannot determine how much of the force on the obstacle comes from that contribution.

## Measurements

![Two cycles of tip motion and forces, compared with published extrema](figures/flag-cycles.png)

The [observables](studies/flag/dyn-observables.csv) include all seven
cases, each reference residual and the decision on each observable.
[Independent field checks](studies/flag/dyn-check-all.json) report
quadrature on the saved states. Redraw the two figures from the archived
[cycle data](studies/flag/cycles.npz) and [case summaries](studies/flag/plot-data.json).

```sh
python tools/plot_dynamic_flag.py --from-data docs/studies/flag --out runs/flag-figures
```

These 35 s calculations used ASTRA LES revision `22f6039`, a 112 × 1 × 6 beam, eight modes with the quadratic corrections of the first three, six immersed-wall sweeps and one CPU worker. The primary values use the interior mass correction. All force and displacement entries give the last complete cycle’s midrange ± half-range. The two frequency columns give the independently measured peaks of motion and load in each direction.

| Sites per diameter | Lattice speed | Step, ms | Tip x, mm | Tip z, mm | Drag, N/m | Lift, N/m | x / drag, Hz | z / lift, Hz |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.04 | 0.400 | −11.799 ± 10.631 | 1.290 ± 74.069 | 232.32 ± 103.37 | 1.06 ± 210.46 | 3.886 / 3.886 | 1.943 / 1.943 |
| 10 | 0.02 | 0.200 | −11.060 ± 10.139 | 1.291 ± 70.231 | 233.58 ± 79.77 | 1.30 ± 203.04 | 3.901 / 3.901 | 1.951 / 1.950 |
| 20 | 0.04 | 0.200 | −13.715 ± 11.955 | 1.304 ± 79.389 | 226.81 ± 95.46 | 0.62 ± 240.42 | 3.908 / 3.908 | 1.954 / 1.954 |
| 20 | 0.02 | 0.100 | −13.412 ± 11.787 | 1.342 ± 77.183 | 225.54 ± 80.59 | 0.23 ± 222.71 | 3.908 / 3.908 | 1.954 / 1.954 |
| 30 | 0.02 | 0.0667 | −14.552 ± 12.542 | 1.296 ± 80.580 | 227.76 ± 84.91 | 1.32 ± 241.52 | 3.900 / 3.900 | 1.950 / 1.950 |

All five runs converged on every step and reached the settling thresholds. Both 10-site cases missed the horizontal midrange and amplitude, and the lift amplitude. At lattice speed 0.04 this grid also missed the drag amplitude. At 0.02 it missed the vertical amplitude. On the 20-site grid at 0.04, drag amplitude was the only miss.

The 20-site half-step run converged in two or three trials at each of 350,000 steps. Its vertical vibration frequency was 1.25% high. The errors in x, z, drag and lift amplitude were −7.19%, −5.53%, +3.78% and −6.34%. The horizontal midrange passed by only 0.047 mm. A change of basis or mesh could change that decision. The first two dry frequencies were 0.344 and 2.119 Hz. These computations do not identify an equivalent added mass from frequency alone.

The 30-site run with the same lattice speed advanced 525,000 steps. The vertical frequency was 1.05% high. The amplitude errors were −1.24%, −1.37%, +9.36% and +1.56% in the same order. Both tip amplitudes moved toward the reference, but the drag amplitude moved away from it. The 20-to-30-site change in lift amplitude was 8.44%. Two passing cases alone do not establish grid convergence.

### Force convention and flow quality

The raw columns are the untouched immersed reactions for the **same motion** as the corrected columns above. They do not come from separate simulations with the physical mass restored. The signed and peak mass differences are the time mean and largest absolute value over the six cycles, normalized by nominal mass flow. The density column uses only the saved frames.

| Sites | Speed | Raw drag, N/m | Raw lift, N/m | RMS slip / bulk | Signed mass difference | Peak mass difference | Peak density change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.04 | 231.48 ± 110.08 | 0.09 ± 185.34 | 0.242% | +0.00234% | 4.674% | 1.425% |
| 10 | 0.02 | 234.30 ± 87.53 | 1.47 ± 177.19 | 0.184% | +0.00310% | 0.469% | 0.301% |
| 20 | 0.04 | 226.07 ± 103.01 | 1.02 ± 217.52 | 0.162% | +0.00120% | 3.985% | 1.372% |
| 20 | 0.02 | 226.52 ± 90.04 | 0.11 ± 195.11 | 0.125% | −0.00034% | 0.669% | 0.292% |
| 30 | 0.02 | 229.26 ± 94.34 | 1.68 ± 213.05 | 0.088% | −0.00024% | 0.741% | 0.292% |

On the 20-site half-step case the raw drag amplitude was 15.96% high and the raw lift amplitude 17.95% low. On the 30-site case the corresponding errors were +21.50% and −10.41%. All four would fail. The co-moving estimate improves the comparison, but its assumptions are imperfect. In the 20-site half-step run the interior centerline fluid differed from the beam by 0.0122 m/s RMS and the instantaneous pressure range along the line reached 490 Pa. The largest error in predicting the cylinder pressure used in the correction was 0.0075 Pa. The small temporal extrapolation error gives no bound on spatial pressure errors.

The 20-site grid also showed a strong pressure response to the step change. The downstream second harmonic peaked at 548 Pa with lattice speed 0.04 and 208 Pa at 0.02. The ideal duct estimates were 512 and 108 Pa, with relative complex errors of 18% and 75%. The higher lattice speed shows a pronounced acoustic component. The ideal duct captures much less of the remaining signal at the smaller step. The changing peak mass imbalance and almost constant frequency indicate why examining only the vibration frequency can miss substantial force errors.

### Full quadrature on saved frames

On the 20-site half-step run, the minimum and maximum Gauss-point deformation determinants were 0.9548 and 1.0343. The largest relative change in total beam volume was 0.183%. The root remained exactly fixed. The two span planes differed by at most 1.81 × 10⁻¹⁶ m. Reconstructed kinetic and stored energy differed from the integrated values by at most 8.79 × 10⁻¹⁶ J combined. The maximum work defect was 1.92 × 10⁻⁵ of peak energy. The maximum normalized projected residual was 6.97 × 10⁻¹³. These checks cover the 41 saved frames.

## Sensitivity to the structural basis and immersed wall

![Signed differences, including uncorrected force amplitudes](figures/flag-amplitudes.png)

Use the 20-site grid, 0.1 ms step and the same 35 s protocol for these checks. The eight-mode case adds six static corrections from the first three shapes, giving 14 basis vectors. The larger case adds fifteen from the first five shapes to twelve modes, giving 27 vectors. The additional sensitivity runs used ASTRA LES `2216615` with the same regularized collision and three-point Roma wall kernel.

| Basis vectors | Wall sweeps | Tip x, mm | Tip z, mm | Vertical frequency, Hz | Drag, N/m | Lift, N/m | Raw drag, N/m | Raw lift, N/m |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 6 | −13.412 ± 11.787 | 1.342 ± 77.183 | 1.9541 | 225.54 ± 80.59 | 0.23 ± 222.71 | 226.52 ± 90.04 | 0.11 ± 195.11 |
| 27 | 6 | −13.337 ± 11.832 | 1.338 ± 77.094 | 1.9531 | 224.52 ± 80.26 | 1.10 ± 220.04 | 225.54 ± 88.99 | 1.10 ± 193.91 |
| 14 | 16 | −12.970 ± 11.440 | 1.308 ± 75.928 | 1.9580 | 224.67 ± 79.30 | 2.44 ± 219.92 | 225.16 ± 87.64 | 2.28 ± 192.94 |

With 27 vectors the vertical amplitude changed by −0.115% and the frequency by −0.051%. The four primary amplitudes changed by at most 1.21%. The horizontal midrange moved by 0.075 mm toward zero. Its magnitude of 13.337 mm fell 0.028 mm below the 13.365 mm lower limit. **This run failed the horizontal midrange check** with 10.19% error. It settled and passed the other eleven reference checks. The sensitivity is small in displacement units and large enough to change the overall decision.

Increasing the wall projection from six to sixteen sweeps reduced the mean RMS slip from 0.125% to 0.0774% of bulk speed. The horizontal midrange moved by 0.442 mm toward zero, giving 12.66% error against the reference. This run also settled and missed only that check. Its vertical frequency changed by +0.20%, and the largest change in amplitude was −2.94% for the horizontal motion. The comparisons show that reducing one residual does not by itself establish displacement accuracy.

Generate the optional inputs with the `--sensitivities` command under Reproduction. Each additional case starts at rest.

```sh
terra run runs/dyn-inputs/dyn-n20-u020-e112x6-m12q5-i6.json --out runs/dyn-n20-u020-e112x6-m12q5-i6
terra run runs/dyn-inputs/dyn-n20-u020-e112x6-m8q3-i16.json --out runs/dyn-n20-u020-e112x6-m8q3-i16
python tools/plot_dynamic_flag.py --out runs/dyn-plots-all runs/dyn-n??-u0??-e112x6-m8q3-i6 runs/dyn-n20-u020-e112x6-m12q5-i6 runs/dyn-n20-u020-e112x6-m8q3-i16
```

### ASTRA version check

The [file comparison](studies/flag/dyn-regression-2216615.json) includes hashes for all eight paired outputs.

To isolate the change in ASTRA, run the identical 20-site half-step case from rest with two separately built checkouts. The following assumes `../ASTRA-old` contains `22f6039` and `../ASTRA-new` contains `2216615`. Use a single worker and the same Python environment for both.

```sh
PYTHONPATH=../ASTRA-old/les terra run cases/flag-dynamic-half-dt.json --out runs/dyn-before
PYTHONPATH=../ASTRA-new/les terra run cases/flag-dynamic-half-dt.json --out runs/dyn-after
python tools/dynamic_flag.py --compare runs/dyn-before runs/dyn-after
```

The comparison records the source and compiled library digests for both ASTRA builds. It checks the input, accepted history, trace, fields, summary, restart index and both solver checkpoints by SHA-256. Execution time and software manifests are excluded from the equality test.

All eight files matched byte for byte on the study machine, including every one of the 350,000 accepted steps, the 41 saved frames and the final states of both solvers. This repeat tests the regularized collision and default Roma marker transfer in this channel case. It does not exercise the optional sharp surface or linear kernel.
