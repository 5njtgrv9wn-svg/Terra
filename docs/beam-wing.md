# A cantilever in three-dimensional unsteady flow

This experiment uses the same eight structural coordinates with two different
flow models. The [finite-wing vortex lattice](molyneux.md) predicts onset
at 26.99 m/s. Here [ASTRA](../README.md#add-astra-for-physical-time-flow)
supplies distributed forces on a moving, finite-thickness wing at every
physical step. The structure can bend and twist freely after the inlet pulse.

## What is known about the model

The [input](../cases/beam-wing.json) uses the 0.50 chord mass setting of
the straight, untapered wing from [Molyneux, ARC R&M 2796, Tables 1–4](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=7).
The measured speed at zero sweep is 91 ft/s, or 27.7368 m/s. The two
transcriptions of the mass radius agree here. The reported 7.8 Hz is pooled
across settings. Do not treat it as a point measurement at this speed.
The still-air frequency comparison used modified tips and the computed
torsional frequency is about 13% low. See the [dry checks](molyneux.md#dimensions-and-independent-dry-checks).

| Quantity | Value or interpretation |
| --- | --- |
| Span and chord | 1.2192 m and 0.3048 m |
| Axis from leading edge | 0.10668 m |
| Mass centre aft of axis | 0.04572 m |
| Radius about mass centre | 0.071628 m |
| Line mass | 1.785797 kg/m |
| Equivalent bending and torsional rigidity | 160.84 and 32.17 N m² |
| Structural damping | Zero by assumption. Use `modal_damping` for the same damping ratio in each dry mode. |
| Profile | Symmetric NACA 0012 surrogate. The report describes symmetric ribs without enough ordinates to reconstruct the profile. |
| Flow boundaries | Exposed ends, periodic images across and above the wing, radiation outlet. No model of the tunnel jet, mount or end wall. |
| Air | Assumed 1.225 kg/m³ and kinematic viscosity 1.5 × 10⁻⁵ m²/s. The reference Reynolds number is about 564,000. |

## Virtual displacements and work

The beam uses a Galerkin discretization with `beam_shapes` functions per
family, from one to six. The [implementation](../terra/beam_wing.py)
projects normal and tangential reactions through the same nodal motion
used to move the wall. Take $y$ along the span, $x$ aft from the leading
edge, $z$ up, spar displacement $w$ down, pitch $\theta$ nose up and
elastic axis $x_e$. To first order,

$$
u_x=z\theta,\qquad u_y=z\,\partial_y w,\qquad
u_z=-w-(x-x_e)\theta,\qquad u=\Phi q.
$$

Zero translation, slope and twist at the root implement the clamp.
For nodal reactions $f$, $Q=\Phi^T f$ gives $Q^T\delta q=f^T\delta u$.
The dry inertia includes the moment of the mass offset and follows the
same Euler–Bernoulli approximation as the vortex model. It omits rotary
inertia of bending. The hexahedra represent the wetted geometry and
support the volume integral for the diffuse interior correction. **No
three-dimensional material stress can be inferred from these hexahedra.**
Use the solid [wing model](wing.md) for stresses and material removal.

A diffuse wall normally uses $M=M_{dry}-M_{displaced}$ to allow for
numerical fluid inside the closed skin. The correction assumes that this
fluid follows the skin. For a sharp wall set `displaced_mass` to `false`.
The coupled system uses $M\ddot q+C\dot q+Kq=Q$. ASTRA supplies all
aerodynamic terms, including added inertia. The analytical aerodynamic
matrix of the strip model is excluded. Verify the distinction with
[the independent Hermite calculation and restart checks](../tests/test_beam_wing.py).

Use endpoint force averaging for the default update. The optional
sharp `outer_time_scheme` of `impulse` uses the current interval load.
Each accepted increment includes separate flexure and torsion work,
their sum checked against nodal work. The structural energy balance
uses the same inertia as the time integration. With the diffuse correction,
add $M_{displaced}\ddot q$ to $Q$ for a corresponding dry-system estimate.

For an independent comparison, [prescribe the resulting trajectory in the
vortex model](beam-replay.md). That replay separates changes in work at a
given motion from different trajectories produced by each solver.

## Measurement plan

We set the following windows before inspecting the late history of the
first release. This is an exploratory sensitivity study.

1. Start at rest. Ramp the inlet over approximately 40 ms. Apply one
   ramped cycle at 8 Hz with 0.02 m/s peak commanded transverse speed.
   The inlet gust stops at 0.125 s. This choice excites a frequency range
   of interest and supplies no measured mode shape.
2. Compare the Roma, sharp and five-site Bao boundaries at the measured
   speed. Start at 16 sites per chord. Compare finer grids and speeds
   on both sides as stability and run time permit. Retain rejected runs
   and report every geometry retry. Check slip, density excursion,
   lattice Mach number and cell changes.
3. Use every accepted sample from 0.35 to 1.5 s. Repeat from 0.55 and
   0.75 s. Fit an exponential sinusoid with trend independently to
   quarter-chord tip displacement and twist. Cross-check frequency
   and growth with a joint matrix pencil using twist, elastic-axis
   motion, bending moment and torque at the clamp. Record residuals,
   time-window sensitivity, kinetic and strain energy, work and
   dissipation. A higher-amplitude final window can include wake forcing.
4. Treat a single-tone fit as descriptive only when it spans at least
   four cycles, hits no bound and has a relative residual below 0.2.
   With multiple tones or inconsistent fits retain the histories and
   measurements. A neutral-speed claim needs repeatable paired growth
   and decay on either side, agreement among modes and windows, sensitivity
   to excitation amplitude, and convergence in wall treatment, grid,
   domain, time step and structural resolution. A crossing between two
   fitted rates on one coarse grid is insufficient.

At 16 sites per chord the profile is only 1.9 cells thick at its maximum.
Even at 24 sites the peak thickness is below three cells. The LES closure
does not establish boundary-layer resolution. These computations probe
fluid–structure feedback and the sensitivity of the calculated response.
They cannot set a flight envelope.

## Run and inspect

Use a short pilot on the same lattice before committing to a long run.
An initial ramp can take fewer coupling iterations than developed flow.
From the repository root with the [ASTRA extension](../README.md#add-astra-for-physical-time-flow)
available, run

```sh
mkdir -p runs
python - <<'PY'
import json
from pathlib import Path
case = json.loads(Path("cases/beam-wing.json").read_text())
case.update(steps=128, snapshots=2)
Path("runs/beam-pilot.json").write_text(json.dumps(case))
PY
terra run runs/beam-pilot.json --out runs/beam-pilot
terra estimate cases/beam-wing.json --pilot runs/beam-pilot
terra run cases/beam-wing.json --out runs/beam-wing
terra response runs/beam-wing --after 0.35 --out runs/beam-response.json
terra view runs/beam-wing --out runs/beam-wing.html
```

Set `checkpoint_every` to a positive step interval and use
`terra run longer.json --restart runs/beam-wing/restart --out runs/continued`
to continue from the last saved fluid and structural pair. Keep the
same physical inputs, including the pulse, damping and beam. The new
folder holds only the continuation. The restart state appears at the
start of the coordinate archive and the first new step starts the CSV.

- `history.csv` includes the quarter-chord tip height, elastic-axis height,
  nose-up twist, root section bending and torsion, maximum section rotation,
  and work for each family. `root_bending_Nm` is the moment of the applied
  fluid forces. `clamp_flexure_Nm` is $EI\,w''(0)$ and `clamp_torsion_Nm`
  is $GJ\,\theta'(0)$. Inertia contributes to their dynamic balance.
- `coordinates.npz` holds `t`, `q`, `qv`, `qa` and the raw generalized
  reaction `Q` including the initial state, in SI units. Flexure
  coefficients multiply semichord-scaled shapes, torsion coefficients
  multiply angular shapes in radians. The shape array `phi` has axes
  coordinate, node and Cartesian component. The matrices are `dry_M`,
  `M_displaced`, `K` and `C`. Section moment and torque use `step` and `y`.
- `fields.npz` contains the corresponding displacements, forces and
  midspan fluid slices at the requested snapshots. The viewer maps
  section resultants to the spanwise midpoint of each geometric cell.
  `modes.npz` contains mass-normalized dry eigenvectors in physical
  space. The eight analytical shape functions in `phi` form a different basis.


See [how twist, bending, support loads and work agree](beam-growth.md)
for the common decision rule applied to all the small pulses, including
inconclusive runs.

## Measured-setting releases

**The smaller pulse gives sustained growth near 9.44 Hz on the coarse
Roma grid.** Its peak section rotation is 0.00963 rad. The larger
disturbance exceeds the small-angle check at 0.8654 s. Its ultimate
49° twist is an extrapolation of the linear equations beyond their
kinematic range. Use the [finite-rotation comparison](beam-rotation.md)
to check this approximation.

![Matched pulses, magnified early displacement, rotation and energy on the coarse grid](figures/beam-wing.png)

The table shows the command amplitude, peak absolute quarter-chord
displacement and twist over 1.5 s, the first rotation warning, and a
single-tone twist fit starting at 0.35 s. A dash under the rotation
heading means the check was never exceeded in a completed run.
A dagger flags a fit outside the descriptive criteria above. For an
unforced control the table reports only the extrema. A good fit alone
does not extend the small-angle range or establish a physical instability.

<!-- beam-study -->
| Wall | Cells/chord | Speed (m/s) | Pulse (m/s) | Peak tip (mm) | Peak twist (°) | First >0.05 rad (s) | Twist (Hz) | Rate (s⁻¹) | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bao 5 | 16 | 19.416 | 0.0002 | 0.03728 | 0.0124 | — | 35.306 | +1.001 | 55.8% † |
| Roma | 16 | 19.416 | 0.0002 | 0.006131 | 0.004478 | — | 10.367 | +0.906 | 56.9% † |
| Sharp | 16 | 19.416 | 0.0002 | 0.001513 | 0.0006133 | — | 10.813 | −1.466 | 19.2% |
| Bao 5 | 16 | 22.189 | 0.0002 | 0.04127 | 0.0376 | — | 9.946 | +2.465 | 34.3% † |
| Roma | 16 | 22.189 | 0.0002 | 0.01895 | 0.02186 | — | 45.651 | +1.688 | 80.4% † |
| Sharp | 16 | 22.189 | 0.0002 | 0.001803 | 0.0008035 | — | 10.426 | −1.132 | 12.5% |
| Bao 5 | 16 | 24.963 | 0.0002 | 0.5032 | 0.5202 | — | 47.933 | +1.984 | 73.4% † |
| Roma | 16 | 24.963 | 0.0002 | 0.08527 | 0.09448 | — | 9.711 | +3.271 | 19.7% |
| Sharp | 16 | 24.963 | 0.0002 | 0.002176 | 0.001062 | — | 9.951 | −0.246 | 5.0% |
| Sharp | 16 | 25.240 | 0.0002 | 0.002236 | 0.001105 | — | 9.898 | −0.116 | 4.3% |
| Sharp | 16 | 25.518 | 0.0002 | 0.002296 | 0.001162 | — | 9.845 | +0.023 | 3.6% |
| Sharp | 16 | 26.350 | 0.0002 | 0.002484 | 0.002064 | — | 9.680 | +0.502 | 2.0% |
| Sharp | 16 | 26.905 | 0.0002 | 0.003727 | 0.003707 | — | 9.566 | +0.879 | 1.2% |
| Bao 5 | 16 | 27.737 | 0.02 | 48.62 | 45.81 | 0.657 | 9.275 | +2.077 | 26.5% † |
| Roma | 16 | 27.737 | 0.02 | 47.77 | 49.08 | 0.865 | 9.468 | +3.857 | 14.6% |
| Sharp | 16 | 27.737 | 0.02 | 1.376 | 0.6477 | — | 9.893 | +1.037 | 26.4% † |
| Bao 5 | 16 | 27.737 | 0.0002 | 5.303 | 3.181 | 1.463 | 9.299 | +5.723 | 1.0% |
| Roma | 16 | 27.737 | 0.0002 | 0.6479 | 0.5503 | — | 9.442 | +4.520 | 1.5% |
| Sharp | 16 | 27.737 | 0.0002 | 0.009783 | 0.009793 | — | 9.390 | +1.552 | 0.5% |
| Bao 5 | 16 | 27.737 | 0 | 0.008263 | 0.01228 | — | — | — | — |
| Roma | 16 | 27.737 | 0 | 0.001856 | 0.003455 | — | — | — | — |
| Sharp | 16 | 27.737 | 0 | 2.069e−08 | 1.396e−08 | — | — | — | — |
| Roma | 16 | 30.510 | 0.0002 | 2.998 | 2.013 | — | 9.151 | +5.648 | 3.0% |
| Sharp | 24 | 24.963 | 0.0002 | 0.01535 | 0.02519 | — | 9.407 | +2.178 | 1.6% |
| Roma | 24 | 27.737 | 0.02 | 44.24 | 55.57 | 0.553 | 9.466 | +1.513 | 30.0% † |
| Roma | 24 | 27.737 | 0.0002 | 35.71 | 30.11 | 1.228 | 9.491 | +6.957 | 10.8% † |
<!-- /beam-study -->

With the 0.02 m/s pulse at 27.7368 m/s, the wider Bao 5 kernel crosses
0.05 rad 0.208 s earlier than Roma and also produces an extreme
late twist. Its 26.5% fit residual precludes describing that entire
history by a single growing sinusoid.

Refining the Roma case to 24 cells per chord moves the large-pulse
warning from 0.8654 to 0.5531 s. During 57.4% of that finer run at
least one section exceeds 0.05 rad. The peak quarter-chord motion
decreases from 47.77 to 44.24 mm while the peak twist increases from
49.08° to 55.57°. Over the last three fitting windows the estimated
twist growth ranges from +0.686 to +1.513 s⁻¹. All three windows
include motion outside the linear approximation.

At 27.7368 m/s and the smaller pulse, all three 16/c frequencies are within
0.15 Hz. The fitted growth rates differ by a factor of 3.7 between Bao 5
and sharp, and by 2.9 between Roma and sharp. Even this pulse takes
Bao 5 above the angular check in the final 37 ms. At 19.416 m/s,
both diffuse fits have over 55% residual. A positive fitted number at
that speed cannot support a growth claim.

The Bao 5 pulse comparison has the smallest early differences. After
multiplying the small response by 100 the discrepancies through 0.25 s
are 0.035% in twist and 0.042% in tip displacement. Between 0.25 and
0.80 s those discrepancies rise to 26.3% and 15.1%.

With the small pulse and a centred sharp wall at 16/c, the three twist
fits at 24.963 m/s give 9.951–9.953 Hz and −0.246 to −0.226 s⁻¹.
At 27.737 m/s they give 9.390 Hz and +1.552 to +1.553 s⁻¹. The tip
translation fits also switch sign. The earliest fit at the lower speed
has 24.7% residual in translation, falling to 3.5% for the latest fit.
Neither run changes any site's solid classification and both stay
below 0.000171 rad. This sign change concerns the specific numerical
wall, flow and structural model. Between those runs the last-window twist
rate passes from −0.100 s⁻¹ at 25.240 m/s to +0.036 s⁻¹ at 25.518 m/s.
The earlier translation fit at 25.240 m/s misses the combined test.

At 24.963 m/s a uniform 24/c grid gives **growth** in all three
windows, +2.169 to +2.178 s⁻¹ at about 9.407 Hz. Peak twist changes
from 0.001062° at 16/c to 0.02519° at 24/c. Neither calculation has
a single site transition or fallback link. The crossing of grid sites
seen in [larger imposed motion](orbit-refinement.md) cannot account for
this change of sign. Resolution changes wall geometry, streaming,
time step and numerical dissipation together. The [grid checks](beam-grid.md)
control the exterior resolution separately.

With Roma at 24/c, even the 0.0002 m/s pulse at 27.737 m/s reaches
30.11° and crosses 0.05 rad at 1.228 s. A strong vibration alone cannot
qualify a run for the [linear growth screen](beam-growth.md).

The 16/c sharp run at 27.737 m/s has zero changes of solid sites for the smaller amplitude. With a 100-fold larger gust the sharp wing covers 921 sites and releases 863 over the trajectory. Its single-tone fit from 0.35 s misses the residual criterion. The wall treatment and excitation amplitude both matter.

For the 0.0002 m/s pulse with the Roma kernel at 27.7368 m/s the three start times give twist frequencies
of 9.4421–9.4424 Hz and rates of +4.5200 to +4.5203 s⁻¹. Tip
displacement gives 9.4514–9.4518 Hz and +4.4878 to +4.4892 s⁻¹.
The peak energy balance defect is 7.92 × 10⁻¹⁸ J. A [separate
frequency and work check](beam-frequency.md) finds faster motion
early in the record, especially in higher dry modes. The low-frequency
oscillation dominates later. [Replaying these same motions](beam-replay.md)
gives substantially less work from the vortex lattice. A second
comparison prescribes an [identical periodic path](beam-orbit.md) in
both flow models so that their loads can be compared cycle by cycle.

### What happens without a gust?

For the no-gust Roma control at 27.7368 m/s and 16 cells per chord,
the inlet still ramps to the mean speed. The wing is free to move.
Its peak tip translation and twist reach 1.856 μm and 0.003455°.
Compare it with the 0.0002 m/s pulse from 0.35 to 1.5 s. The RMS
norms of unforced tip motion and twist are 0.219% and 0.499% of their
pulsed values. The uncorrected force coefficients give larger ratios,
11.3% for lift and 29.8% for moment. In the last 0.35 s the moment
ratio reaches 38.8%.

The [paired analysis](../tools/beam_baseline.py) subtracts the
synchronous displacements, velocities, accelerations and generalized
forces before computing work. It retains the actual fluid responses
on both paths. For a linear structure, the difference trajectory
satisfies the same structural equations under the difference of
the loads. Its energy includes cross terms. The peak residual in
the dry energy balance is 5.2 × 10⁻¹⁵ of peak difference energy here.
Fitting the twist difference gives +4.519 s⁻¹, close to the pulsed
fit of +4.520 s⁻¹. This comparison cannot distinguish physical wake
instability from numerical symmetry breaking. The [study](studies/beam-wing.json)
retains each matched pair in `unforced_comparisons`.

For the matching 16/c sharp wall the unforced tip motion and twist
have RMS norms of only 2.55 and 1.40 parts per million of their
pulsed values. After subtraction the fitted growth of twist is still
+1.5521 s⁻¹ to four decimals. The centred arrangement is important.
A displaced lattice need not give the same unforced load.

For Bao 5 at 16/c, the unforced tip and twist RMS amplitudes are 0.195%
and 0.424% of the corresponding small-pulse response over the fitted
interval. The moment coefficient ratio reaches 23.3%. Subtracting the
unforced response changes the twist fit from +5.723 to +5.724 s⁻¹. The
raw trajectory still exceeds the angular check, so the combined
assessment withholds a growth classification.

### How does pulse amplitude affect the motion?

To test linearity for the Roma pair, multiply the small response by 100 and compare
all simultaneous samples, without shifting them in time. Through
0.25 s the RMS difference relative to the larger trajectory is 0.22%
in twist and 0.42% in tip displacement. From 0.25 to 0.80 s this
grows to 23.3% and 12.0%. The amplitude ratio alone hides these
time-dependent differences. In that second interval the scaled twist
has nearly the same RMS as the larger run, with a ratio of 1.007.

For the sharp pair at 16 cells per chord, the larger pulse first covers
a lattice site on step 3,432 (0.14143 s). Through step 3,431 the scaled
differences are 0.92% in tip motion and 1.44% in twist. Through 0.25 s
the tip difference reaches 99.0%. Across all 36,400 steps, the 1,664
steps with a site change account for 4.57% of the steps and 16.97% of
the sum of squared successive lift-coefficient changes. The largest lift
and moment jumps both occur on step 24,967, during a site change. This
timing motivates a grid sensitivity check. It does not isolate how much
of the later motion came from individual crossings. For a related test
with a prescribed orbit see [the two-dimensional section](harmonic-orbits.md#first-change-of-interior-sites).

The [audit](studies/beam-wing.json) contains every time window and
the source, input and result digests. It integrates all accepted time
steps. The shorter traces retain extrema and are used only for plotting.

### Play the recorded smaller pulse

From a checkout with Terra installed, create a standalone HTML file
using the [archived display data](studies/beam-motion.json). No fluid
library or network connection is needed. The archive contains 121
frames, all 1,024 geometry cells and the sampled vorticity plane.

```sh
python -m tools.beam_example --out runs/cantilever-flight.html
python -m tools.beam_plot docs/studies/beam-wing.json --plot runs/beam-wing.png
```

Select **Structure** and **Bending moment** or **Torque** to follow
the signed internal loads. Inspect the colored section and its span
coordinate. Select **Flow** at the same time to see the resolved
wake. The structural view magnifies displacements by default. The flow
view always uses the physical geometry. The dry modes describe
section motion, so the colors represent resultants over whole sections.

## Matched speeds and walls

[Generate the release matrix](../tools/beam_study.py) with speeds expressed
as integer percentages of 27.7368 m/s. Levels set the number of fluid
spacings per chord. The generator preserves the physical ramp and duration
to the nearest time step. Generate inputs in a new directory, then run the
chosen pilots and inspect cost before launching their full cases.

```sh
python -m tools.beam_study --generate runs/beam-inputs \
    --levels 16 24 --walls roma sharp bao5 --speeds 70 80 90 91 92 95 97 100 110
id=cantilever-roma-100-16-one
terra run "runs/beam-inputs/pilot-$id.json" --out "runs/pilot-$id"
terra estimate "runs/beam-inputs/$id.json" --pilot "runs/pilot-$id"
terra run "runs/beam-inputs/$id.json" --out "runs/$id"
python -m tools.beam_study --runs "runs/$id" --out runs/beam-study.json
```

Pass more folders after `--runs` to compare runs on the same build.
The audit repeats the dry-system, clock, structural equilibrium and
energy checks. It projects each saved nodal reaction back onto the
analytical fields, compares all recorded section moments, and checks
tip and root histories at every time. For sharp cases the generator
enables the [bounded geometry retry](wing.md#repeated-changes-of-sharp-wall-classification)
and the audit requires an event record for each use. The summary
retains unsuccessful runs as such. A short pilot cannot stand in for
the 1.5 s record.

To change one assumption, provide `--control` with the requested name.
Use new input and output paths for each variant.

| Control | Change relative to `one` |
| --- | --- |
| `rotating`, `rotating-small` | Use [finite section rotations](beam-rotation.md) with the `one` or `small` pulse. |
| `small`, `tenth` | Reduce the gust amplitude to 0.0002 or 0.002 m/s. |
| `half-gust`, `double-gust`, `zero` | Command 0.01, 0.04 or 0 m/s. |
| `offset` | Move the vertical lattice origin by a quarter spacing. |
| `large` | Use clearances 2.5, 5.5, 1.5 and 2.5 chords. |
| `halfdt` | Halve the time step at the same speed and spacing. The acoustic speed also changes. |
| `damped` | Set every dry modal damping ratio to 1%. |
| `fine` | Increase the skin grid from 16 × 32 × 2 to 24 × 48 × 2. |
| `impulse` | Use centered wall velocity and the interval force on sharp links. |
| `wale` | Switch from Smagorinsky 0.16 to WALE 0.5. |

### Checking small angles

After observing the first 0.8 s on the coarse Roma case, we added the
`small` amplitude check and the 0.25–0.80 s early window. The first
trajectory had already reached 2° of tip twist. For every run record
the first time when the maximum section rotation exceeds 0.05 rad
(2.86°) and the fraction of steps above that diagnostic level.
At 0.05 rad, neglecting $1-\cos\theta$ drops a term of about 0.00125
in the projected length. This scale flags a limitation of the linear
kinematics. It is neither a stability criterion nor a structural allowable.
The original windows stay in the output, including motion beyond the
diagnostic level. Check the low-amplitude trajectory independently and
avoid using a large-angle response to infer linear growth.
