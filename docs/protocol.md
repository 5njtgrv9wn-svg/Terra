# Comparison plan

These are the reference problems and decision rules chosen before running the examples. Numerical regression tolerances in `tests/` check specific equations and conventions. They do not certify a component or make an experimental comparison pass. Keep errors, changes of resolution and numerical failures visible. Report any later changes to this plan with the results.

## Mechanics and time coupling

| Problem | Independent quantity | Checks |
| --- | --- | --- |
| Affine solid patch, pressure, rotated orthotropy | Constant strain and constitutive stress, work, resultants | Check against exact fields and static energy. Check all rigid motions and warped elements. |
| Cantilever | Elementary beam limit and full vs reduced mechanics | Refine and compare first frequencies and displacement. Check work and reactions on supported nodes. |
| AGARD 445.6 | Four measured dry frequencies of the weakened model 3 | Retain the selected elastic constants. Track modes on common nodes, quantify mesh, support and orientation sensitivity. |
| Thick cylinder | Plane strain Lamé solution under unequal inside and outside pressure | Refine both radius and angle. Differences in radial displacement and hoop stress should decrease below 1% in the reported norm on the fine mesh. |
| Closed duct | Standing cosine pressure wave | Second order in space and time at fixed acoustic Courant number. Check discrete acoustic energy. |
| Two sealed fluids and an elastic ring | Continuum Bessel mode and independent monolithic elimination | Separate spatial, temporal and fixed-point errors. At 2 × 24 and 48 steps per period require below 2% spatial error, relative drift and displacement error against the time-discrete reference below 10⁻⁶. |
| Dynamic pressure pulse | Discrete work-energy budget and transmission across a physical sleeve | Track both independent pressure histories and both load residuals. Compare peak energy imbalance to supplied work. |
| Interface iteration | Work, force and moment identities and a manufactured added-mass problem | A converged step meets all three tolerances in every domain. Deliberately fail iterations, reject mismatched clocks and compare retries. |

The structural [AGARD reference and idealizations](solid.md) are fixed independently of the measured frequencies. Dynamic tests use the same motion map and convergence controller as the aeroelastic examples.

## Physical-time flow

1. Run ASTRA's constant and wave tests, decaying vortices and a fixed cylinder. For the three-dimensional Taylor–Green calculation compare the time-dependent energy with the independently tabulated reference, including changes in grid spacing and subgrid viscosity. Report the cylinder's lift frequency and mean drag. Keep ASTRA's own results with its implementation.
2. Remove the eddy viscosity for laminar solutions. At 16, 32, 64 planes compare the full complex amplitude of a fluid-loaded shear sheet to a closed-form Stokes solution. Repeat with two separate 3-D fluid grids and an elastic layer between them at 8, 12 and 16 sites per channel depth. Use the last cycle after a smooth start. Inspect changes between the last two periods so that startup bias is visible.
3. Hold the NACA 0012 wing rigid. At chord Reynolds number 1,000, incidence 5° and full aspect ratio 2.5, target $C_L=0.153$ and $C_D=0.123$ from the finer row of [JFM 958 A10, table 4](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/89532D26BB6472B4C5AAC43E0B9B75CD/S0022112023000800a.pdf/div-class-title-streamwise-vortices-cellular-shedding-and-force-coefficients-on-finite-wing-at-low-reynolds-number-div.pdf#page=35). Their other mesh gave 0.154 and 0.122. They simulated a half span with symmetry. Terra models both tips. The reference uses a larger domain and different far-field conditions. Use the last quarter of 24 chord transits, compare to the previous quarter, vary resolution and test boundary sensitivity. Report both signed and relative differences. A coarse-grid failure to approach these numbers limits conclusions about quantitative loading.
4. Compare clamped and fixed wings in a gust at $Re=40{,}000$. Resolve the full time history of the imposed velocity and measured upstream velocity, integrated reaction, tip at quarter chord and twist. Compare amplitudes, phases, mean coefficients, slip, coupling residuals, energy balance and load fluctuations. Compare the deformed configuration against an otherwise identical fixed control. Use at least two fluid resolutions, a smaller time step at fixed grid, and a larger domain when feasible. Check retained modes and the immersed projection separately. Each comparison states which parameters changed. The `wing-small` case is for integration testing only.

For wall-clock and memory estimates run `terra estimate` and time a short pilot before starting a long job. A finished job alone establishes neither physical accuracy nor time convergence. Record the selected sizes, sample windows, pilot estimates and measured throughput. Use fresh run directories and retain diagnostics for unsuccessful runs. Local resources determine the highest affordable resolution.

## Stability

The two analytical aeroelastic checks and the moving-wall simulations answer different questions.

- For the experimental low-incidence condition use [NACA TN 2533, Table X](https://ntrs.nasa.gov/api/citations/19930083408/downloads/19930083408.pdf#page=52), Wing II. Target 78 mph and 77.2 rad/s at −1.36°. Also compare with the historical classical calculation of 78.5 mph and 81.8 rad/s. The experiment's radius of gyration was assumed in the calculation. The high-angle stall-flutter measurements are outside attached-flow theory.
- For the Goland cantilever use the strip-model reference 137.4 m/s and 69.351 rad/s and divergence at 252.31 m/s in [Aerospace 9, 483, tables 1–2](https://www.mdpi.com/2226-4310/9/9/483). Vary the number of bending and torsion functions. Require a sign change of the oscillatory growth rate and a small singular value for the refined harmonic solution. Report experimental and model differences separately.
- For the clamped wing under a continuous gust, fit a sine, cosine, mean and linear drift over the latter half. Report residual RMS, variation between halves and the dominant spectral bin. This measures forced vibration. Excitation at the inlet continues throughout.
- For the moving two-spring support, use a finite gust. Study motion after the imposed gust has stopped and propagated downstream. Monitor upstream velocity, pitch, plunge, elastic twist and wake velocity. Test a single-mode exponential fit, its residual, cycles covered and sensitivity to shifting the window. Check for real divergence and oscillatory instability separately. Vary speed to bracket a possible change from decay to growth. A credible direct flutter boundary would require a robust sign change, repeated at increased resolution with adequate flow and mode resolution and small perturbations. A positive short fit, a frequency peak or a driven resonance is insufficient.

## Design

Hold the design envelope fixed. Protect supports, loaded attachments and wetted skins. Compare compliance under the **same** original loads on the initial and final fractional designs. Also report mass, connectivity, material removed and added, the last change and a fresh solve on a binary mesh. Compliance minimization describes stiffness and carries no strength, lifetime or flutter guarantee. Repeat the coupled sleeve simulation on every update, including the binary geometry. For the wing use multiple late snapshots of the coupled load, then rerun the binary design with the same flow input. Check that the mesh and preserved outer skin still match the reference.
