# Estimating change in oscillation amplitude after a short gust

For free bending and twisting of a clamped `beam-wing`, use the [cantilever sweep](beam-sweep.md). This page covers spring-mounted wings.

The initial 9 m/s run at 16 cells per chord showed increasing pitch amplitude. The following additional diagnostic and checks were chosen **after** seeing that result, before running other speeds in the direct sweep. Keep the [original rules](protocol.md) for physical interpretation.

```sh
python tools/wing_matrix.py --out runs/study --levels 16 --speeds 6 7 8 9
for u in 6 7 8 9
do
    terra run runs/study/rec-rad-spring-$u-16.json --out runs/speed-$u
done
terra sweep runs/speed-* --after 0.30 --out runs/rates.json
```

One sweep compares the **same** mechanical support, structure, perturbation, resolution, domain, time-step convention and fluid model. A [reconstructed wing](design-stability.md) is accepted when all runs use the same `binary.npz` digest. The grid spacing stays fixed and the physical time step changes inversely with speed. Inputs must specify the same physical duration and ramp to within one time step. Use separate sweeps for refinement, a change to the strength of excitation, computational box or a model parameter. For all cases require a finite inlet pulse. Analyze no earlier than the end of the pulse plus two chord transits. This is a minimum delay, with no guarantee that the flow is settled.

![Applied pulse, local upstream velocity, lift, motion and pitch for the 9 m/s spring run](figures/springs.png)

In the [24-site run at 9 m/s](results/rec-rad-spring-9-24.json), the inlet pulse ends at 1/6 s. The flow upstream of the wing continues to oscillate as the wing moves. Most of the angular response comes from the support. The linearized mounting assumption becomes questionable as the pitch reaches 10.69°. The [archived records](archive.md) include all 45,000 accepted steps.

## Measurements

1. Fit root pitch to an exponential times a sinusoid with linear drift over the selected interval. Use a positive rate for growth. Repeat with the first quarter of that interval discarded. The exponential rate is in 1/s. The damping ratio is $-\lambda/\sqrt{\lambda^2+(2\pi f)^2}$. Large residuals imply a poor description by one mode.
2. As a check, use the dominant spectral bin to estimate a period. Smooth pitch with a quadratic Savitzky–Golay filter of width about 1/8 period, then find successive troughs and crests at least 0.65 periods apart from peaks of the same sign. For each interior crest use half the distance to the line between the two adjacent troughs. This removes a linear offset. Fit the logarithm of these amplitudes against crest time. Report the frequency from mean crest separation, scatter in the log amplitude, and the first and last amplitudes. Repeat on the shorter interval. This diagnostic uses no exponential in locating the extrema.
3. Independently extract oscillatory poles from a matrix pencil of pitch, plunge and tip motion at multiple ranks. For each interval keep the pitch-dominant pole per rank and report both its modal weight and the fit error. Other modes can contribute to plunge or tip deflection. See [the multi-signal method](wing.md).
4. Report the minimum and maximum growth rates across these diagnostics. These limits measure method and window sensitivity and have no statistical confidence interpretation. Record coupling residuals, energy error, and separate work contributions in the same interval. Inspect $\Delta E = W-D$ and the actual inlet and upstream signals.

## Reading a bracket

Each time window lists the joint pole with the largest reconstructed norm separately for pitch (`joint`), plunge (`plunge_joint`) and tip displacement (`tip_joint`) at every fitted rank. They can be different poles. Read `channel_norms` for the share of each normalized signal represented by that oscillation. The norms need not add to one because the fitted components are not orthogonal. The direction screen below uses the pitch selection only.

The automatic scan marks a direction only if both windows have at least four fitted cycles, clean sinusoidal fits (normalized residual ≤ 0.15, no fit at a bound), four complete peak amplitudes with log-amplitude residual ≤ 0.15, and at least one joint pole with pitch weight ≥ 0.5 and pitch fit residual ≤ 0.15 per window. All included frequencies must agree within 10% of the full pitch fit and all rates must have the same nonzero sign. A bracket joins adjacent qualified speeds only if the two frequencies also differ by at most 10% relative to the lower-speed frequency. A change in dominant branch, short or mixed signals or an ambiguous intermediate row leaves the interval open for further work. These are screening choices for this example, not accuracy tolerances for the flow solver.

A secant estimate inside a bracket uses the full-window exponential pitch rates only. It indicates a speed to test again. Check for consistent changes across grid, time step, domain, excitation, structural basis and treatment of the moving wall. Also inspect mean drift, subgrid activity, flow resolution and whether a stationary incident flow already drives a large oscillation. The code does not declare a validated flutter speed.

## Three-dimensional wing under a finite gust

The [spring case](../cases/wing-springs.json) uses an 80 mm chord, 160 mm span, NACA 0012 profile, two support coordinates and six elastic modes of the foam wing. The elastic axis lies at 40% chord, with the center of mass at 45%. The nominal plunge and pitch frequencies are 6.4 and 16 Hz. The flow uses ASTRA's recursive collision, radiation boundaries, diffuse immersed force and Smagorinsky coefficient 0.16. These are numerical inputs to a small wing example. The [measured rigs](rig-controls.md) have different mass and stiffness.

A vertical inlet pulse of amplitude 0.018 m/s lasts two cycles at 12 Hz. It ends at 0.167 s. The inlet remains steady from then on. The analysis interval 0.30–1.00 s starts more than six chord transit times after the pulse even at 4 m/s. The upstream probe continues to feel the wing. A steady inlet alone cannot rule out forcing from the wake, reflected waves or numerical error.

![Wing growth rates, energy, work components and perturbation tests](figures/free-wing.png)

The first comparison uses immersed markers and the displaced-fluid mass correction. The [full fit record](studies/free-wing.json) includes individual estimates and the signs of the energy changes. Here the two rates are the longer pitch fit and an independent estimate from the mechanical energy. For the latter, average the sum of kinetic and elastic energies over the first and last quarters of the same interval. Take half the log of their ratio divided by the separation of their time centers. This equals an amplitude growth rate only when one mode with a nearly constant rate dominates the energy.

The peak pitch column uses the same post-gust interval. The energy change sums work less damping from the preceding accepted endpoint through the final step. This difference is sensitive to endpoint phase. It can differ in sign from the rate based on window averages. The pitch check uses the multiple estimates above.

<!-- diffuse-baseline -->
| Cells per chord | Speed (m/s) | Frequency (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) | Post-pulse peak pitch (°) | Energy change (µJ) | Pitch check |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 4 | 15.453 | −0.662 | −0.640 | 0.071 | −0.0548 | decay |
| 16 | 6 | 14.915 | −0.043 | −0.111 | 0.136 | −0.0515 | decay |
| 16 | 7 | 14.617 | +0.538 | +0.384 | 0.255 | +0.3760 | growth |
| 16 | 8 | 14.326 | +1.254 | +1.053 | 0.520 | +3.0173 | growth |
| 16 | 9 | 14.040 | +1.982 | +1.752 | 1.043 | +14.3334 | growth |
| 24 | 4 | 15.534 | −0.922 | −0.973 | 0.070 | −0.0653 | decay |
| 24 | 5 | 15.271 | −0.418 | −0.493 | 0.100 | −0.0819 | decay |
| 24 | 5.5 | 15.134 | −0.068 | −0.151 | 0.123 | −0.0475 | decay |
| 24 | 6 | 15.001 | +0.340 | +0.230 | 0.181 | +0.1121 | growth |
| 24 | 9 | 13.891 | +5.596 | +4.842 | 10.693 | +1723.7699 | growth |
| 32 | 9 | 13.602 | +5.136 | +4.536 | 9.650 | +1533.6129 | growth |
<!-- /diffuse-baseline -->

The first grid brackets a numerical change of sign between 6 and 7 m/s, with a secant at 6.073 m/s. On the second grid a new run at 5.5 m/s has pitch rates from −0.090 to −0.057 s⁻¹. This narrows the earlier 5–6 m/s interval to 5.5–6 m/s. The corresponding secant moves from 5.552 to 5.583 m/s. The two grids predict **opposite signs at 6 m/s**. The pitch fits, peak pairs and joint poles span −0.153 to −0.032 s⁻¹ on the first grid and +0.295 to +0.344 s⁻¹ on the second. A single fit choice does not explain this reversal. The two secants are candidate test speeds. Neither is a measured or converged flutter speed.

At 9 m/s the 32-cell diffuse wall gives a pitch fit of +5.136 s⁻¹,
with 5.78% residual. The different estimators span +4.495 to +5.539 s⁻¹.
This agrees in direction with both coarser diffuse runs. The peak pitch
reaches 9.65° and a rigid support arm lengthens artificially by 1.41%
under the linear rotation map. The [sharp-wall check](#sharp-moving-wall)
on the same grid shows decreasing energy with an uncertain pitch fit.
A positive trend under one wall treatment cannot resolve this discrepancy.

### Why does the energy change sign?

At 6 m/s the air supplies +0.1814 µJ through plunge and removes 0.1888 µJ through pitch on the first grid. The flexible modes take up +0.0072 µJ. Together these give almost zero fluid work. Damping removes a further 0.0513 µJ. On the second grid the corresponding three aerodynamic contributions are +0.2409, −0.0595 and +0.0155 µJ. Net fluid work now exceeds the 0.0848 µJ dissipated by the structure. Pitch can grow even as the fluid removes energy through the pitch coordinate because the moving system couples the coordinates.

The [audit](../tools/free_wing.py) integrates the actual generalized loads against signed increments in pitch angle and plunge divided by semichord. It checks their histories, the total work including flexible modes and, for finite support rotations, the difference between nodal and generalized work quadrature. It independently sums work minus dissipation from rest and checks the entire mechanical energy history. For the eleven initial runs the largest energy discrepancy relative to peak mechanical energy is below 2.3 × 10⁻¹⁴. Each plot interval groups approximately 10 ms, using mean energy and the largest absolute pitch in that interval. All rate and work estimates use every accepted step.

### Does the response scale with the disturbance?

At 9 m/s on the coarser grid, halving the pulse gives +1.984 s⁻¹. The peak falls from 1.043° to 0.522° before normalization. After normalization the pitch RMS ratio in the last quarter is 0.998. The waveform L2 difference there is 9.27%.

On the finer grid, reducing the pulse by a factor of ten gives +3.730 s⁻¹ and a peak of 0.507°. In the first quarter the normalized pitch RMS ratio is 0.979. In the last quarter it is 0.507 and the relative L2 difference reaches 97.1%. At its largest pitch the standard linearized support map artificially lengthens a rigid arm by 1.73%. This response is too large to interpret its fit as a small-disturbance rate. A [moving-wall validation](pitch.md) and changes to the support mapping matter even if the discrete energy balance closes.

### Which changes matter at 6 m/s?

The following 24-site controls hold the wing, fixture and analysis window fixed. The pitch column fits only the pitch signal. The energy rate combines all retained structural motion.

<!-- diffuse-controls -->
| Change from the 24-site baseline | Pitch frequency (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) |
| --- | ---: | ---: | ---: |
| None | 15.001 | +0.340 | +0.230 |
| Tenfold smaller gust | 14.996 | +0.351 | +0.046 |
| [Mechanical torque pulse](excitation.md) instead of inlet pulse | 15.000 | +0.343 | +0.248 |
| Vertical force pulse instead of inlet pulse | 15.000 | +0.291 | −0.185 |
| Retain twelve elastic modes | 15.000 | +0.340 | +0.231 |
| Shift the lattice by half a cell | 14.968 | +0.042 | +0.007 |
| Halve the time step | 14.934 | +0.518 | +0.428 |
| [Finite support rotation](rotating.md) | 14.789 | +0.410 | +0.307 |
| Disable subgrid viscosity | failed | — | — |
| Refine the solid mesh | 14.932 | +0.642 | +0.532 |
| Increase the domain | 14.986 | +0.162 | +0.054 |
<!-- /diffuse-controls -->

Increasing the upstream, downstream, lateral and vertical gaps from
1.5/3.5/1/1.5 to 2.5/5.5/1.75/2.5 chords changes the pitch frequency
by 0.1% but reduces the fitted pitch growth by 52% at 6 m/s. Boundary
sensitivity remains important when the growth is this small.

Grid placement and the structural mesh have the largest effects among the completed 6 m/s comparisons. Halving the step at fixed spatial resolution also doubles the lattice sound speed. The half-cell shift leaves a small positive pitch rate even though the mechanical energy at the final instant is 0.0245 µJ below the initial value of the fit window. Averaging energy over windows and subtracting endpoint values can give different signs near a crossing. The live pressure and force history, wall treatment and multiple structural modes all matter to interpreting that sign.

Refining the solid from 12 × 18 × 4 to 24 × 24 × 6 elements raises
the 6 m/s pitch rate from +0.340 to +0.642 s⁻¹ with six retained modes.
This change also affects the marker positions. Without a gust the
post-pulse maximum pitch stays below 1.2 × 10⁻¹³ degrees and the tip
displacement below 1.2 × 10⁻¹⁵ m. This quiet control checks numerical
drift from the symmetric state. A separate run with zero subgrid
viscosity stops at the low-Mach guard after 2,637 accepted samples,
before the fitting interval. It supplies no growth rate.

The [six-model comparison](exterior.md) repeats the experiment with
two immersed kernels, a moving sharp wall and two subgrid closures.
It checks high-frequency force content and also solves one structure
against loads averaged over several shifted fluid grids.

### Sharp moving wall

With the sharp link surface, fluid occupies only the outside of the wing.
The solid keeps its full physical inertia. At 6 m/s the fitted pitch decays
on both grids. At 9 m/s the 16-cell pitch fit leaves a 17.4% residual,
above the 15% limit, and the 24-cell response passes the growth tests.
At 32 cells per chord and 6 m/s the pitch rate remains negative in both windows.
The single-frequency residuals of 22.4% and 30.9% keep the result uncertain.
At 9 m/s the sign of the fitted rate reverses relative to the 24-cell grid.
The residuals are 18.7% over the full post-pulse window and 23.8%
over the later window. The energy falls and both pitch fits are
uncertain. At 24 cells per chord a straight line between the 7 and 9 m/s pitch rates
crosses zero at 8.184 m/s. The wide spacing, grid sensitivity and different
interface predictions preclude quoting this as a flutter speed.

<!-- sharp-baseline -->
| Cells per chord | Speed (m/s) | Frequency (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) | Post-pulse peak pitch (°) | Energy change (µJ) | Pitch check |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 4 | 15.784 | −1.828 | −0.740 | 0.036 | −0.0177 | decay |
| 16 | 5 | 15.570 | −2.018 | −0.658 | 0.048 | −0.0355 | decay |
| 16 | 6 | 15.284 | −2.011 | −0.448 | 0.053 | −0.0364 | decay |
| 16 | 7 | 14.989 | −1.906 | −0.219 | 0.101 | −0.0159 | decay |
| 16 | 9 | 14.172 | −0.734 | −0.228 | 0.223 | +0.0117 | uncertain |
| 24 | 4 | 15.779 | −1.463 | −0.929 | 0.046 | −0.0284 | decay |
| 24 | 5 | 15.552 | −1.478 | −0.904 | 0.062 | −0.0446 | decay |
| 24 | 6 | 15.167 | −1.548 | −1.007 | 0.084 | −0.0661 | decay |
| 24 | 7 | 14.804 | −1.253 | −0.144 | 0.136 | −0.1683 | decay |
| 24 | 9 | 13.975 | +0.864 | +0.778 | 0.456 | +1.7266 | growth |
| 32 | 6 | 15.411 | −2.191 | −0.435 | 0.069 | −0.0437 | uncertain |
| 32 | 9 | 13.807 | −1.798 | −0.685 | 0.141 | −0.1643 | uncertain |
<!-- /sharp-baseline -->

In the [sharp-wall record](studies/sharp-mount.json) ten of eleven
trajectories finish on the strict path. At 5 m/s and 16 cells per chord
the bounded retry reproduces the 2,093 preceding steps and the first
rejected trial sequence. Peak lattice Mach number reaches 0.135 and peak
density departure 11.25% across the series. This study uses a later
[ASTRA build](https://github.com/5njtgrv9wn-svg/ASTRA/commit/deaa2c2eb865be98a785789235a877e9922ce8a6)
than the original marker series. The [matched wall test](coupling.md#paired-test-on-a-freely-vibrating-wing)
requires identical binaries to isolate that change. The
[redesign comparison](design-stability.md#free-response-with-a-moving-wall-and-resolved-flow)
uses ten elastic modes and holds the original fixture fixed.

To repeat the sharp baseline, generate inputs and retain all strict runs.
For a coupling rejection, make a second input with `link_retry` set to
`true` and use `runs/recovered-<id>` for its output. The audit verifies
the original prefix before accepting this second history.

```sh
python -m tools.wing_matrix --levels 16 24 --speeds 4 5 6 7 9 --threads 1 \
  --collision recursive --boundary radiation --wall sharp --out runs/sharp-spring-inputs
for n in 16 24; do
  for u in 4 5 6 7 9; do
    id=sharp-rec-rad-spring-$u-$n
    terra run "runs/sharp-spring-inputs/$id.json" --out "runs/$id" || echo "Check $id"
  done
done
python -m tools.wing_matrix --levels 32 --speeds 6 9 --threads 1 \
  --collision recursive --boundary radiation --wall sharp --out runs/sharp-fine-inputs
for u in 6 9; do
  id=sharp-rec-rad-spring-$u-32
  terra run "runs/sharp-fine-inputs/$id.json" --out "runs/$id"
done
python -m tools.sharp_mount --runs runs --levels 16 24 --speeds 4 5 6 7 9 \
  --also 32 6 --also 32 9 --out runs/sharp-sweep
# Compare the tables above with the checked records shipped in docs/studies.
python -m tools.sweep_tables
```

### Recalculate the two coarser grids

These commands use the labels expected by the audit, which checks the input against the generator and recomputes work from the CSV histories. Use one ASTRA build per matched sweep. Inspect the pilot timing and storage before starting a production case.

```sh
python -m tools.wing_matrix --out runs/free-inputs --levels 16 24 --speeds 4 5 5.5 6 7 8 9
set --
for tag in 4-16 6-16 7-16 8-16 9-16 9-small-16 4-24 5-24 5.5-24 6-24 9-24 9-tiny-24
do
    id=rec-rad-spring-$tag
    set -- "$@" "$id"
    terra run "runs/free-inputs/$id.json" --out "runs/$id"
done
python -m tools.free_wing --runs runs --out runs/free-wing.json "$@"
python -m tools.free_wing_plot docs/studies/free-wing.json --out runs/free-wing.png
```

To reproduce the entire set of diffuse-wall controls, restore the saved inputs in a new directory. Each input is checked against the generator and the archived case digest. The calculations in this record used [ASTRA 22f6039](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22f603905aa4a3afdf877760611c65f39c2da26f/les). Filenames ending in `-one` select a recorded single-thread case. These runs require substantially more time than a short pilot.

```sh
python -m tools.free_wing --restore docs/studies/free-wing.json --out runs/sweep-inputs
set --
for src in runs/sweep-inputs/*.json
do
    id=$(basename "$src" .json)
    terra run "$src" --out "runs/sweep/$id" || echo "Check runs/sweep/$id/status.json"
    set -- "$@" "$id"
done
python -m tools.free_wing --runs runs/sweep --out runs/sweep.json "$@"
```
