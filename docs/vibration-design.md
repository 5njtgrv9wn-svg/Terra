# Designing the wing for a vibration frequency

The archived inputs below explicitly retain edge-only contacts to reproduce the original study. Use the [boundary repair and support search](manifold.md#wing-with-movable-internal-supports) to test the design without those contacts.

The [standard design](topology.md) redistributes material to reduce mean static compliance. For a particular periodic excitation the same material can move the bending frequency as well as supporting load. Use `"response_Hz": 37.5` in a [wing design input](../cases/audit/wing-harmonic-design.json) to reduce the **squared amplitude of vertical motion at the quarter-chord tip** at 37.5 Hz. All frequencies, masses and loads have dimensional SI values. This objective alone puts no bound on mean bending, stress, fatigue life, motion at other frequencies, or flutter speed.

## Comparison plan

Use the [sharp-wall wing](../cases/wing-sharp.json) for two redesigns. The web constraints below were added after a failed, unbraced trial. The load comes from ASTRA and the elastic motion is an output of the same-step coupled calculation. Both designs start from the same 8,000 steps, 5° incidence, 7.5 m/s stream, sinusoidal gust, 16 cells per chord and ten elastic modes. Keep the original mesh of 12 × 20 × 6 solid cells as the envelope. Preserve the entire skin and use the same 68% volume budget, 6 mm filter and 0.2 maximum move. Use 20 updates for the harmonic calculation and a [matched 30-update design](../cases/audit/wing-braced-design.json) for static compliance. They are different algorithms. Compare the masses and performance of the actual final cuts. The iteration counts do not measure relative computational efficiency.

1. Record the initial wing's measured tip amplitude and peak excursion. Fit vertical position, lift and inlet histories using a constant, linear drift and two quadrature components. Retain both signs of the oscillating load through its complex phase.
2. Optimize with the current loads fixed. Remove material according to the [binary selection and connectivity checks](topology.md#reanalyse-the-solid-with-real-openings), restore full material properties in every retained cell and solve the new solid independently. Use the same sampled statics to report compliance for both objectives.
3. Start the gas and the cut specimen from rest again. Redetermine the dry-mode basis and damping for this design. Require convergence at each accepted fluid and structural endpoint. Measure the new dynamic response, loads, peak stress over saved frames and changes in cell identity.
4. Repeat until each design has three fresh flow histories. Report unfavorable changes too. A smaller fractional objective can be lost in thresholding or when the load changes. A repeated cut can be stationary for that discretization without being globally optimal.

```sh
terra run cases/wing-sharp.json --out runs/wing-sharp
terra evolve cases/wing-sharp.json cases/audit/wing-harmonic-design.json \
  --source runs/wing-sharp --cycles 3 --out runs/web-harmonic-design
terra evolve cases/wing-sharp.json cases/audit/wing-braced-design.json \
  --source runs/wing-sharp --cycles 3 --out runs/web-braced-design
terra view runs/wing-sharp runs/web-harmonic-design runs/web-braced-design \
  --out runs/two-designs.html
```

## Why the webs are protected

The [first trial](../cases/audit/wing-unsupported.json) preserved the outside layer but left most of the trailing panel unsupported. The optimizer saw a periodic load during steps 4,001–8,000. Before that window, the fluid's finite-speed pressure transient squeezed the panel. The half-cosine startup produced a peak gauge pressure near 573 Pa above the airfoil. At step 800 the reference gap between interior skins was 1.011 mm at the critical column. Its signed ratio fell to −2.98. The two surfaces had already passed through each other. The diagnostic at that time survived positive element Jacobians because each skin bent separately.

We stopped that sequence and **excluded its predicted vibration benefit**. Reapplying the original full wing's loads to the cut in a [separate structural screen](panel-audit.md) also showed closure. The check retains the full linear stiffness and uses every saved load, including startup. In a linear extrapolation, a uniform inward pressure of just 143 Pa closes the critical opening. This is a kinematic test, with no model of pressure inside the voids or contact between surfaces.

The [new check](../terra/wing_clearance.py) projects relative displacement on each column's original thickness direction. It checks adjacent retained vertices, including gaps across removed cells. With an independent airfoil grid, it also checks the separation of the two exterior surfaces at each paired chord and span station. A nonpositive ratio rejects the proposed wall or structural endpoint before either solver commits. This local test assumes rotations under 90° from the original normal. It does not detect general self-contact between different columns. The unsupported design now [stops on step 313](studies/panel/rejection.json) with 312 accepted steps.

Both new designs keep chordwise cell indices 7, 9 and 10 across the full span as spars and spanwise indices 6 and 13 across the full chord as ribs. The lists are zero-based. These are engineering choices for this mesh. Include the corresponding full-density cells and all wetted cells in the same volume budget. Together they occupy 54.8% of the starting volume. The optional `spars` and `ribs` lists may be omitted to protect just the outer layer. The optimizer cannot remove the webs or make the budget larger. A change to the protected set requires a new design seed.

```sh
# Inspect the rejected candidate without advancing a fluid through a closed gap.
terra run cases/audit/wing-unsupported.json --source runs/wing-sharp --out runs/unsupported
python -m tools.panel_audit runs/wing-sharp --design runs/unsupported \
  --pressure-pa 640 --out runs/check-unsupported.json
# Compare actual physical geometries, pressure work and structural mode sensitivity.
python -m tools.vibration_study --source runs/wing-sharp \
  --harmonic runs/web-harmonic-design --static runs/web-braced-design \
  --out runs/design-study --plot
```

The [replay method](replay.md) uses exactly the same cuts at higher modal order or with all structural displacements. The full transient audit distinguishes truncation of local deformation from changes in the aerodynamic forcing.

## What changed when the fluid was solved again

![Gust amplitude and maximum sampled stress after each new cut, with final thickness maps](figures/vibration.png)

The third vibration design used **32.11% less mass** and reduced fitted amplitude by **23.31%**. Its peak tip travel over the entire history decreased by 9.87%. At the same time, **peak sampled stress increased by a factor of 4.75**. The highest sampled stress moved from cell 480 at step 2,000 in the original to cell 102 at the end of the ramp, step 800. That early load lies outside the periodic design window.

| Specimen | Mass (g) | Dry (Hz) | Fitted tip (mm) | Peak tip (mm) | Sampled peak stress (kPa) | Compliance / full | Removed / restored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2.5367 | 53.778 | 0.4650 | 1.0046 | 22.144 | 1.0000 | — |
| Harmonic 1 | 1.7222 | 66.413 | 0.3667 | 0.9269 | 109.243 | 1.1176 | 350 / 0 |
| Harmonic 2 | 1.7222 | 66.413 | 0.3667 | 0.9269 | 109.243 | 1.1176 | 0 / 0 |
| Harmonic 3 | 1.7222 | 66.863 | 0.3566 | 0.9054 | 105.156 | 1.0977 | 2 / 2 |
| Static 1 | 1.7225 | 66.536 | 0.3616 | 0.9124 | 106.085 | 1.0961 | 328 / 0 |
| Static 2 | 1.7225 | 66.536 | 0.3616 | 0.9124 | 106.085 | 1.0961 | 0 / 0 |
| Static 3 | 1.7225 | 66.536 | 0.3616 | 0.9124 | 106.085 | 1.0961 | 0 / 0 |

Each row uses a fresh gas and solid history. The stress column uses the saved physical frames. Compliance compares each rebuilt solid with the full solid under the same newly computed load snapshots. The peak fitted motion uses all 4,000 endpoints in the second half. The two half-window estimates for vibration design 3 are 0.3587 and 0.3544 mm. The [measurements, cell IDs and input checksums](studies/vibration.json) include the fit residuals and phase.

The harmonic design changed again after a stationary physical cut in cycle two. Two cells were removed and two returned on the third pass. The frozen-load prediction of 0.3581 mm then became 0.3566 mm when the gas and structure were solved together. The smallest signed column spacing in that run was 93.32% of its starting value. The cells absent at the end carried 5.26% of the full wing's mean elastic energy over the design snapshots. They still resisted the startup pressure. Check both the load history and the displacement field before deciding a region is dispensable.

The final cuts differ at 70 cell positions but the vibration design improved the fitted amplitude by only 1.41% over the static design. This difference is comparable to the variation between half windows. Do not rank the two methods on that margin without checking the [modal and flow resolution](replay.md). The sampling and ten-mode basis can miss local stress peaks. No strength, buckling, fatigue or fabrication limits were imposed.

## Measuring a distributed load

In linear clamped-wing calculations with a continuous gust, Terra accumulates the projection onto four time functions by QR factorization over the last half of the requested interval. No coupling trial enters the accumulator until its physical step is accepted. Writing $F=a+ib$, the force at each nodal component is fitted as

$$
f(t) = f_0 + f_1(t-\bar t) + a\sin(2\pi f t) + b\cos(2\pi f t) + e(t).
$$

The frequency is in hertz. `harmonic-load.npz` retains `load_N` in the current compact mesh, physical step numbers, the sample count and squared sums for the fit residual and fluctuations. The fit requires at least eight accepted times covering two periods, all below the Nyquist limit. A restarted trajectory beginning after the fit window opens omits this file. Use a complete initial history for design.

Read the record only when the numerical clock, window and frequency match. For a different `first_step` or `response_Hz`, or earlier simulation outputs, Terra fits the saved `fields.npz` force snapshots instead. These can alias higher frequencies. Check the sampling gap, source and fit quality in `metadata.json` under `harmonic_fit`. The program rejects under-sampling of the requested frequency. A high force residual means this single harmonic does not represent a substantial part of the variation in the nodal force field. Local cancellation can make its effect on the tip quite different. Inspect the full motion history before changing a design.

### Timing of the projected force

For endpoint loads the fitted harmonic drives the Newmark equations directly.
If any wall supplies an [interval impulse](coupling.md#an-interval-impulse-and-an-endpoint-pressure-in-one-solve), let $p_n$ denote the sum of endpoint loads and $I_n$ the sum of impulses divided by the step duration. The force performing work over step $n$ is

$$
g_n=(p_n+p_{n-1})/2+I_n.
$$

Terra fits $g_n$ at the accepted times $n\Delta t$ and saves its complex coefficient $G$ in `increment_load_N`. The equivalent endpoint force in `load_N` is

$$
F=\frac{G}{(1+\exp(-2\pi i f\Delta t))/2}.
$$

The denominator comes from averaging successive endpoints in the displacement and velocity equations. At four steps per period, using $G$ directly for a pure impulse would give only 70.7% of the required amplitude and a 45° lag. Close to Nyquist the inversion is ill-conditioned. The code rejects a near-zero denominator. Check convergence under time-step refinement.

These projections have `load_rule = "newmark-increment-v1"`. Residuals assess the fit to the increment force. The snapshot fallback fits `increment_force` and uses the **physical** step duration in the conversion, even if the saved steps are further apart. A legacy pure-impulse record can supply the same increment from the raw force. Rerun mixed histories that only contain the raw total, since the endpoint and impulse contributions cannot be separated from it. The [regression tests](../tests/test_harmonic_design.py) cover pure and mixed sinusoidal forcing and both archive routes.

## Frequency-domain equations

Use the same cell stiffness scales $k_e=\epsilon+(1-\epsilon)x_e^p$ and mass scales $m_e=\epsilon+(1-\epsilon)x_e$ as the [static design](../terra/topology.py). The amplitude calculation retains all free structural degrees of freedom, even when the source flow used modal integration. With $s$ the real weights that recover `tip_z_m`, define

$$
\Omega=\frac{2}{\Delta t}\tan(\pi f\Delta t),\qquad
D=(1+i\Omega\beta)K-\Omega^2M,\qquad
D u=F,\quad r=s^Tu,\quad J=|r|^2.
$$

$\Omega$ is the exact harmonic symbol of the trapezoidal displacement and velocity equations. The damping coefficient $\beta$ in seconds is fixed to the source specimen's stiffness-proportional damping for each inner optimization. For a diffuse surface, apply the source convention for displaced fluid to every mass matrix and its derivative. For the sharp surface there is no displaced-fluid subtraction. The cut retains no surrogate void. Very small fractional cells can have artificial local modes because mass and stiffness use different powers. Check the actual cut and coupled history separately.

The [adjoint](../terra/harmonic_design.py) solves $D^\mathrm{H}\lambda=s\,r$ using the same factorization. Its full, signed derivative is

$$
\frac{\partial J}{\partial x_e} =
-2\,\mathrm{Re}\left\{\lambda_e^\mathrm{H}
\left[(1+i\Omega\beta) k_e' K_e-\Omega^2 m_e' M_e\right]u_e\right\}.
$$

$K_e,M_e$ are the physical element matrices before density interpolation. This derivative holds $F$, $s$ and $\beta$ fixed. It does not differentiate the fluid solver. Excitation changes feed back through the next outer solve. The [tests](../tests/test_harmonic_design.py) compare this derivative against centered finite differences with both mass conventions, check the signed phase and amplitude of an axial bar, and reproduce a periodic Newmark trajectory at eight steps per period.

Divide the gradient by cell volume, apply the same spatial filter and project a bounded step onto the **current material volume** by solving for a scalar shift. Backtrack until the objective has sufficient decrease using the true directional derivative. If smoothing fails to give descent, try the unfiltered direction. A rejected search leaves the distribution unchanged. The optimization respects protected cells and two-sided move limits. All steps, including unchanged steps, are visible in `history.csv`.

The design writes `harmonic-input.npz` with complex forces, real probe weights, time step, frequency, mass correction and damping in original node order. The `harmonic` object in `summary.json` separates the full specimen, initial and final fractional responses, and the actual cut under the same fixed forcing. The outer `history.csv` compares the prior measured tip amplitude, the predicted response of the new cut, and the response when the fluid and solid run again.
