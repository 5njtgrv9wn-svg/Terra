# How much motion comes from loads on a fixed wing?

This is a diagnostic for the [steady inlet](steady-inlet.md). Its
motivation is the difference between the fixed and moving spectra at 16,
24 and 32 cells per chord. We defined this test **after** inspecting those
spectra. The production solver continues to converge fluid and structure
together at each physical step.

## Controlled comparison

Run ASTRA again with the wing clamped and its wall stationary. Keep the
original inlet ramp, flow clock, boundary conditions, structural grid,
markers or sharp skin, wake probes, viscosity and collision settings.
Sample the vector reaction on **every node at every step**. A passive
elastic receiver uses the same restraints, Young's modulus, damping,
mode count, shape and structural time step as the moving calculation.
The flow never sees its motion. This is the one-way prediction for
loads measured with the wing held still. Sampling only the usual 81
stored frames would give 8 ms between frames, little more than two
samples per cycle at 60 Hz.

Use the physical dry mass of the receiver. With no simulated wall motion
there is no acceleration of a fictitious fluid core to subtract. For a
uniform wing in the diffuse model, also compute a sensitivity case with
the inertia factor $1-\rho_f/\rho_s$ that is used in the two-way code.
Keep stiffness and damping in physical units. The sharp boundary
excludes the interior fluid.

The dry basis $\Phi$ satisfies $\Phi^T M\Phi=I$. For each retained mode
$i$ project the full nodal forces $F$ as $Q_i=\phi_i^T F$. The modal
equation for mass multiplier $r$ is

$$
r\ddot q_i + \beta\omega_i^2\dot q_i + \omega_i^2 q_i = Q_i,
\qquad \beta = 2\zeta_1 / \omega_1 .
$$

Start at rest with zero initial force. Use the same endpoint-averaged
Newmark rule as the original two-way study. A separate derivation
eliminates acceleration by summing two endpoint equilibria. Check
the change in each mode's energy against the trapezoidal force times
the coordinate increment less damping at the mean velocity. Reject
a discrepancy greater than $10^{-9}$ of the larger of accumulated
absolute modal work and peak modal energy, with a $10^{-25}$ J scale
floor. The [unit tests](../tests/test_one_way.py) compare the receiver
against the structural Newmark implementation under distributed loads
and check that observation leaves both fixed-wall histories unchanged.

## Interpretation specified before the comparison

- First match the rigid input, library fingerprints, clock, all shared
  history samples and archived nodal forces. Check the projection at
  every stored frame against the recorded modal loads. A changed rigid
  trajectory cannot isolate the effect of motion in the earlier study.
- Compare the tip RMS about its mean over the second half of the 0.64 s
  history. Give the two quarter-window values as a check on transients.
  Project both tip responses onto the same moving-wing lift frequency if
  it was resolved. Do not select the largest response to set this frequency.
- Report the response for each wall and resolution separately. The
  moving-to-passive ratio describes the effect of allowing motion in
  these runs. Identical starting conditions can still give different
  wake phases. Neither an amplitude ratio nor a change in the apparent
  resonant frequency establishes a flutter boundary or measures damping.

## What changed when the flow could respond?

![Matched tip histories and late vibration levels with and without the feedback of motion](figures/feedback.png)

All six controls reproduced the original fixed-wall histories exactly,
including all 81 stored nodal reactions per case. The [archive](studies/feedback.json)
links each control to its source, hashes and the independent modal check.
The largest relative projection discrepancy was 3.2 × 10⁻¹⁵. The
accumulated modal work balances closed within 3.2 × 10⁻¹⁶ on their stated
scales.

The table gives late RMS in µm about the mean, followed by the two
half-window RMS values in parentheses. Ratios compare the actual
two-way motion with the prediction for dry mass and fixed-wall loads.

| Wall and sites per chord | Moving | Fixed, dry mass | Fixed, inertia reduced | Moving / fixed dry |
|---|---:|---:|---:|---:|
| Diffuse 16 | 435.99 (432.68, 439.26) | 118.55 (144.16, 85.59) | 103.62 (116.23, 89.24) | 3.678 |
| Diffuse 24 | 741.33 (618.16, 846.51) | 221.11 (173.61, 259.05) | 247.33 (239.85, 252.89) | 3.353 |
| Diffuse 32 | 584.06 (607.39, 559.45) | 133.64 (133.80, 132.96) | 208.58 (248.84, 158.03) | 4.370 |
| Sharp 16 | 7.87 (9.48, 5.83) | 53.57 (63.37, 41.50) | — | 0.147 |
| Sharp 24 | 60.21 (51.49, 67.76) | 390.21 (400.42, 379.72) | — | 0.154 |
| Sharp 32 | 38.02 (38.41, 37.51) | 79.69 (81.71, 77.14) | — | 0.477 |

The diffuse wall amplifies the response relative to the fixed-load
prediction. The adjusted-inertia comparison gives the same direction.
The sharp wall reduces RMS motion. On each grid this difference in
direction survives both half-window comparisons. The size of the
response and the sign of the feedback effect depend strongly on the
fluid boundary.

Projecting the time series onto the same frequency gives more detail.
These are sinusoidal **amplitudes** in µm, with a fitted mean and trend.

| Wall and sites per chord | Moving lift frequency (Hz) | Moving | Fixed, dry mass | Fixed, inertia reduced |
|---|---:|---:|---:|---:|
| Diffuse 16 | 43.36 | 616.86 | 107.68 | 96.89 |
| Diffuse 24 | 46.02 | 1,014.10 | 54.36 | 15.58 |
| Diffuse 32 | 47.96 | 809.06 | 74.11 | 40.23 |
| Sharp 16 | — | — | — | — |
| Sharp 24 | 59.79 | 48.45 | 21.82 | — |
| Sharp 32 | 64.29 | 47.78 | 72.53 | — |

At 24 sites the sharp wall gives lower overall RMS when moving, yet
the particular component at 59.79 Hz increases. The fixed wing's lift
has a different dominant frequency near 56.63 Hz, close to the first
dry structural resonance at 53.78 Hz. Picking only a single spectral
component would change the interpretation.

At 32 sites, the sharp case has a strong 64.29 Hz lift component even
when rigid. Motion reduces the tip amplitude at that frequency by
34.1%. The diffuse case amplifies the 47.96 Hz tip amplitude by a
factor of 10.9 with physical dry inertia. Neither wall gives a monotone
sequence of RMS motion as the grid is refined.

## Run an independent control

Use the moving, clamped modal input with `tools.one_way`. The command
writes a fixed-case result, the original moving input in `receiver.json`
and a `response.npz` containing every generalized load, modal coordinate,
velocity, work term, tip displacement and twist. This command is for a
solid wing in an exterior flow with endpoint forcing. It deliberately
rejects spring supports, internal chambers and nonlinear mechanics.

```sh
python -m tools.wing_matrix --out runs/passive-inputs --levels 16 --threads 1 \
    --wall diffuse --boundary radiation --collision recursive
name=rec-rad-separated-wake-16
python -m tools.one_way "runs/passive-inputs/pilot-$name.json" --out "runs/pilot-passive-$name"
terra estimate runs/passive-inputs/rec-rad-separated-wake-rigid-16.json \
    --pilot "runs/pilot-passive-$name"
python -m tools.one_way "runs/passive-inputs/$name.json" --out "runs/passive-$name"
```

ASTRA is needed for the fixed flow. The modal response check uses the
stored arrays and can be repeated independently of the flow computation.

For a comparison against the matched rigid and elastic runs, keep their
original output names. Name the new run `passive-` followed by the
elastic case ID, including `-one` for the original single-thread records.
If needed, re-create the [steady-inlet audit](steady-inlet.md#reproduce)
first. Use `--study runs/steady-results/steady-inlet.json` when working
with your own histories.

```sh
python -m tools.feedback --runs runs --cases diffuse-16 sharp-16 diffuse-24 sharp-24 diffuse-32 sharp-32 --out runs/feedback.json
python -m tools.feedback_plot runs/feedback.json --out runs/feedback.png
```

The [comparison script](../tools/feedback.py) requires all original
rigid-wall history fields to match exactly. It reprojects the saved
nodal reactions onto the dry modes through a separate matrix product
and independently repeats time integration from the stored loads.
A different platform may change the resulting histories. Use new matched
histories for all three calculations in that case.
