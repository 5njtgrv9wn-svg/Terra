# Does a modal wing reproduce a fully coupled transient?

The following measurements use the [original cuts](pinch.md) for a controlled comparison across grids and modal bases. See [repaired designs](manifold.md) for calculations that disallow edge and corner contacts.

Use the same physical cut, flow, damping law, step size and coupling tolerances
with 10 modes, 32 modes and all free structural translations. Each production
case starts its own unsteady ASTRA flow from rest. Each structural trial
receives forces computed within the same coupling step. This comparison lets
the flow react to changes in structural response.

The [static panel screen](panel-audit.md) serves a different purpose. It
applies archived forces directly to a linear stiffness matrix, which can
expose a fragile skin before another flow solve. The difference between
static stress and a modal transient includes inertia, damping and basis
truncation. Rerunning the coupled equations with `modes=0` gives a reference
for the last of those effects on this particular FE mesh.

## Prepare matched cases

First prepare the [two three-cycle histories](vibration-design.md#comparison-plan)
and the [stress cut](stress-design.md#reproduce-and-reopen-the-design).
The historical comparison uses the explicit `audit` design inputs. For
older archives follow [the import instructions](manifold.md#reusing-a-wing-cut)
on a copy before relaunching. For the two repaired cuts use the
[separate replay selection](manifold.md#does-the-result-survive-feedback-from-the-flow).

Run the generator from the repository root. It writes inputs in a new
directory and prints commands. Run the printed strict cases first,
retaining any failed histories for the [retry checks](#stress-aware-cut-and-explicitly-reported-retries).

```sh
python -m tools.wing_replay --out runs/replay-inputs --levels 16 24 \
  --designs solid harmonic harmonic-final compliance stress
```

The [template](../cases/wing-sharp.json) specifies the clamped foam wing,
12 × 20 × 6 initial Hex8 cells, sharp links, 7.5 m/s freestream and a
37.5 Hz vertical gust. The physical design is selected by `terra run --design`.
Use the same input file for each geometry at a given resolution and basis.

| Selection | Physical cut under the run root | Existing 16/c, 10-mode reference |
| --- | --- | --- |
| `solid` | Full density, omit `--design` | `wing-sharp` |
| `harmonic` | `web-harmonic-design/design-001` | `web-harmonic-design/flow-001` |
| `harmonic-final` | `web-harmonic-design/design-003` | `web-harmonic-design/flow-003` |
| `compliance` | `web-braced-design/design-003` | `web-braced-design/flow-003` |
| `stress` | `stress-design` | Run a new 10-mode case |

For example, a timing pilot, a cost estimate and a production command for
the first braced harmonic cut are

```sh
terra run runs/replay-inputs/pilot-n16-full.json \
  --design runs/web-harmonic-design/design-001 \
  --out runs/pilot-replay-harmonic-n16-full

terra estimate runs/replay-inputs/n16-full.json \
  --pilot runs/pilot-replay-harmonic-n16-full

terra run runs/replay-inputs/n16-full.json \
  --design runs/web-harmonic-design/design-001 \
  --out runs/replay-harmonic-n16-full
```

Keep the timing pilot separate. It spans 0.00384 s of the ramp and cannot
measure startup peaks or periodic response. A cost extrapolation includes
initialization and may miss changes in coupling iterations. Run production
jobs under the same CPU and memory controls as the [wing study](wing.md).

| Sites per chord | Step size (µs) | Steps | Ramp steps | Wake interval (steps) | Pilot steps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 40 | 8000 | 800 | 16 | 96 |
| 24 | 26.667 | 12000 | 1200 | 24 | 144 |

Both production clocks cover 0.32 s, with a 0.032 s ramp and 81 saved solid
frames. The 24/c comparison changes both lattice spacing and time step.
The structural mesh stays fixed. The input suffixes `m10`, `m32` and
`full` select 10, 32 and 0 in the `modes` field. A full run still stores one
dry eigenpair to set the stiffness-proportional damping coefficient.

## Audit only completed runs

These examples use subsets that completed under the strict controls.
They reject a failed strict trajectory even when a recovery exists.
The full archived comparison needs [verified retries](#stress-aware-cut-and-explicitly-reported-retries)
on both grids.

```sh
python -m tools.wing_replay --audit runs --levels 16 \
  --designs solid harmonic --out runs/replay-strict-16.json
python -m tools.wing_replay --audit runs --levels 16 24 --modes 10 \
  --designs solid compliance --out runs/replay-strict-grid.json
```

The [two-grid audit](studies/replay-grid.json) includes all the [earlier 16/c results](studies/replay-16.json) unchanged.
The defaults select 16/c, the first four geometries and all three basis choices.
`--levels`, `--modes` and `--designs` restrict the Cartesian product for
either generation or audit. `--runs` changes the root in generated commands.
`--audit` takes the actual run root. Use a new output path for each report.
The audit first looks for `replay-<selection>-n<level>-<basis>`. For the
16/c, 10-mode cases only, the table lists fallback directories. All requested
runs must exist and pass the checks. A pilot or a restart cannot substitute
for a full history.

* **Identity and convergence.** The audit checks exact case settings, flow
  configuration, ASTRA source and library hashes across runs, SHA-256 of
  each supplied binary design, retained original node and cell IDs, coordinates,
  clamp and mandatory webs. Every layout must form one face-connected
  body. Even a disconnected island can have a regular closed surface.
  The historical audit warns on local edge and corner contacts. The
  repaired `clean-*` selections reject such contacts.
  `identical_cell_ids` lists pairs with the same
  physical cells. Repeated geometry is not independent design evidence. The
  accepted step numbers, physical clock, iteration counts, residual ratios,
  work error and stored maxima must agree. Every cut requires a positive
  separation check on every accepted step. For the solid, only the 81 sampled
  separations are available.
* **Local response.** The auditor recovers nodal tip motion, sums lift,
  recomputes separation and rebuilds all eight Gauss stresses per cell from
  each archived displacement. `peak_stress_Pa`, `stress_cell_id`,
  `stress_cell_ijk` and `stress_step` identify the sampled maximum over
  the complete record. `ramp` and `late` give separate maxima through the
  end of the ramp and over the second half. Cell IDs refer to the original
  mesh and start at zero. A maximum between frames could be higher.
* **Dynamic equilibrium.** For every saved frame form
  $R=Ma+K(u+\beta v)-F$ using the physical solid, with
  $\beta=\zeta_1/(\pi f_1)$. The free-DOF residual is
  $\|R_f\|_F/\|F_f\|_F$ over all frames. For mass-normalized modes in
  columns of $\Phi$, the solved-space residual is
  $\|\Phi^T R\|_F/\|\Phi^T F\|_F$. The modal states must lie in the
  saved subspace. For a full run the solved space comprises every free
  translation. A solved-space ratio above $10^{-5}$ rejects the record.
  A small projected residual can coexist with a large unbalanced nodal
  component outside the basis. Neither ratio measures stress error directly.
* **Forced response.** The [motion audit](../tools/vibration_study.py) fits
  mean, drift, sine and cosine at 37.5 Hz to the last six gust cycles using
  every accepted step. It cross-checks the stored nodal load projection
  against the lift history. `tip_m` is the coherent amplitude of the
  thickness-averaged quarter-chord vertical tip displacement. `peak_tip_m`
  is the largest absolute tip excursion over the whole run. `mean_CL` is
  the second-half mean and `amplitude_CL` is the fitted amplitude, both
  using $C_L=L/(\rho U^2 c s /2)$ with span $s$. The force scale here is
  0.432 N. `tip_per_CL_m` and the wrapped tip-minus-lift phase describe
  response to the measured lift at this single frequency.

`modal_vs_full` compares each selected modal run with its full run on the
same grid and cut. `n24_vs_n16` compares matching 24/c and 16/c runs.
Percentage differences use $100(x/x_{ref}-1)$. Phase differences wrap to
$[-180,180)$ degrees. The mean lift and separation changes are signed
absolute differences. A comparison is omitted when its reference is outside
the requested set. Inspect the `runs` records for peak location changes,
residuals, half-window amplitudes and pressure excursions.

## Reference observations

At 16/c the first three archived 10-mode cases give these independent
checks of the reduction procedure.

| Geometry | Tip amplitude (mm) | Lift coefficient amplitude | Ramp peak (kPa) | Late peak (kPa) | Whole-run peak (kPa) | Cell, step |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Solid | 0.46496 | 0.09558 | 13.90 | 17.24 | 22.14 | 480, 2000 |
| First harmonic cut | 0.36669 | 0.09254 | 109.24 | 14.50 | 109.24 | 102, 800 |
| Third harmonic cut | 0.35656 | 0.09219 | 105.16 | 14.43 | 105.16 | 102, 800 |

A lower coherent tip amplitude can coincide with a larger local startup
stress. Resolve the gap and stress comparisons separately from the fit at
the imposed frequency. Even agreement with full-space results leaves
uncertainty from structural discretization, temporal sampling, flow
resolution, startup pressure and linear material assumptions. This forced
response study cannot establish a flutter boundary.

## Stress-aware cut and explicitly reported retries

The [stress-aware design](stress-design.md) has the same amount of material as the third harmonic cut. The five-design selection matches the strict commands above. The retry generator flags missing strict trajectories in comments. Run those cases first so that their status can be assessed.

In some full-space runs a sharp-wall classification switched repeatedly during a coupling iteration. Always retain the strict output. After a failed coupling step, a separate experiment can use the [bounded ray-casting retry](wing.md#repeated-changes-of-sharp-wall-classification). The commands below generate inputs and print commands only for failed cases. Use the same selection for generation and audit. Run the printed commands in between.

~~~sh
python -m tools.wing_replay --retries --runs runs --levels 16 24 \
  --designs solid harmonic harmonic-final compliance stress --out runs/retry-inputs
python -m tools.wing_replay --retries --audit runs --levels 16 24 \
  --designs solid harmonic harmonic-final compliance stress --out runs/replay.json
~~~

The audit prioritizes a complete strict answer. When the strict run rejected a step, the optional `--retries` audit checks every recorded value at every previously accepted endpoint against the rerun. It requires the original failed iteration history to match the first rejected attempt. It also verifies each selected surface, trial count, residual, geometric discrepancy, work and moment records, and preserves the event and failed history checksums. Each affected row has a `recovery` entry. Without this option an incomplete strict run always stops the audit.

## Five wings at 16 fluid cells per chord

![Tip amplitude, mass, peak stress across three structural resolutions and late stress](figures/replay-16.png)

[The archived comparison](studies/replay-16.json) covers 15 coupled trajectories at 7.5 m/s with a sustained 37.5 Hz gust. The table uses the complete structural space. Tip amplitude is from a fit to all 4,000 time samples in the last six periods. Stress in this table is the highest of eight integration points per cell **at 81 saved instants** across 8,000 accepted steps. The late column uses only the 40 saved states after step 4,000.

| Geometry | Mass (g) | Free translations | Dry first mode (Hz) | Tip (mm) | Largest sampled (kPa) | Late (kPa) | Cell at peak | Step at peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Solid | 2.5367 | 5,460 | 53.78 | 0.46495 | 22.22 | 17.27 | 480 | 2000 |
| First vibration cut | 1.7222 | 5,133 | 66.41 | 0.36669 | 126.74 | 14.61 | 90 | 700 |
| Third vibration cut | 1.7222 | 5,145 | 66.86 | 0.35654 | 123.96 | 14.49 | 102 | 700 |
| Compliance cut | 1.7225 | 5,154 | 66.54 | 0.36164 | 123.23 | 14.60 | 102 | 700 |
| Stress-aware cut | 1.7222 | 5,244 | 65.08 | 0.37419 | 19.47 | 15.12 | 12 | 700 |

The [four support exchanges](stress-design.md) reduce the highest sampled stress by 84.3% relative to the third vibration cut at equal mass. They increase the tip amplitude by 4.95% and the largest late stress by 4.34%. Relative to the solid the new cut saves 32.1% of mass, reduces tip amplitude by 19.5% and reduces sampled peak stress by 12.4%. The important event is near the end of the inlet ramp, at 28 ms. A steady harmonic objective misses it. Its sensitivity to startup and to the pressure signal should therefore be investigated before selecting a design.

The 10- and 32-mode tip amplitudes differ from the corresponding full-space values by at most 0.0073%. On the third vibration cut, however, the 10-mode estimate of the largest sampled stress is 15.2% low. The 32-mode estimate is 17.8% low and its peak occurs in a different cell. A better global displacement approximation need not monotonically improve the largest local stress. Identifying a support reaction or local material limit also requires appropriate clamp geometry, constitutive data, load cases and mesh refinement.

Four trajectories required a total of six accepted wall-event retries. The largest position discrepancy was 2.91 nm. These were the 32-mode and full solves of the third vibration cut, the full compliance solve and the full stress-aware solve. The audit compares each strict prefix and the complete first rejected iteration history. The largest normalized structural equilibrium residual on the sampled full solves was below 2.1 × 10⁻¹¹. This checks the algebra under the computed loads.

## Five wings at 24 fluid cells per chord

The second flow grid uses **the same physical cut** for each design.
The [30-run comparison](studies/replay-grid.json) verifies the retained
cell IDs and uses a common flow library. Here the tip fit covers 6,000
steps in the last six cycles. The full-space stress columns still sample
81 instants overall and 40 in the last six cycles.

| Geometry | Tip (mm) | Tip change from 16/c | Largest sampled (kPa) | Late (kPa) | Cell at peak | Step at peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Solid | 0.39910 | −14.16% | 18.30 | 14.70 | 480 | 2100 |
| First vibration cut | 0.32376 | −11.71% | 127.19 | 12.31 | 107 | 1200 |
| Third vibration cut | 0.31553 | −11.50% | 124.96 | 12.29 | 107 | 1200 |
| Compliance cut | 0.31927 | −11.72% | 124.29 | 12.35 | 107 | 1200 |
| Stress-aware cut | 0.33090 | −11.57% | 18.40 | 12.70 | 480 | 1950 |

![Mass, tip displacement and sampled stress at 24 cells per chord](figures/replay-24.png)

The four support exchanges again cost about 5% in tip amplitude versus the
third vibration cut and reduce the sampled peak by 85.3% at equal mass.
For the first three light cuts, the largest sampled stress has moved to
cell 107 at the end of the 32 ms ramp. The modal estimates of this peak
are 14–17% low even though the worst tip amplitude error across all five
designs and both bases is just 0.012%. In the reinforced cut the sampled
maximum moves to the root. The accuracy of a sensor at the tip tells us
very little about the stress under one unsupported panel.

Eleven of the fifteen trajectories on the second grid needed a total of 29
accepted retries. The largest position discrepancy was 19.51 nm. The largest
sampled full-space equilibrium residual was below 1.7 × 10⁻¹¹.

```sh
python -m tools.wing_replay --audit runs --levels 16 24 --modes 10 32 0 \
  --designs solid harmonic harmonic-final compliance stress --retries \
  --out runs/replay-all.json
python -m tools.replay_plot docs/studies/replay-grid.json --level 24 --out runs/replay-24.png
```

## Check for peaks between the saved instants

Use the [per-step monitor](wing.md#track-every-accepted-structural-endpoint) to repeat a full solve. This addition came after the sampled stresses were known. The monitor keeps a per-cell maximum, its time and Gauss point, the instantaneous critical displacement and load, and an integrated elastic energy map. The following commands prepare the monitored inputs and check their results. First execute the printed solver commands in fresh directories.

```sh
python -m tools.envelope_audit --runs runs --out runs/envelope-inputs --generate
python -m tools.envelope_audit --runs runs --out runs/envelope-16.json
terra loads runs/envelope-stress-n16-full --all-steps
terra view runs/envelope-solid-n16-full runs/envelope-stress-n16-full --out runs/peaks.html
python -m tools.replay_plot docs/studies/replay-16.json --out runs/replay-16.png
```

This audit checks equality of all shared physical history values, all saved array entries and all retry records. It reconstructs the stress tensor from the archived critical displacement, evaluates the deviatoric invariant directly, checks the location of its maximum and compares volume-integrated energy with stiffness energy at each endpoint. A different processor or library can change roundoff enough to fail the exact replay check. Generate both trajectories on the same build and inspect any differences.

### What changed at 16 cells per chord?

All 32,000 shared history rows, 324 snapshots and five accepted retry records matched the earlier trajectories exactly. The largest relative energy discrepancy between integration over the elements and the stiffness quadratic form was 3.0 × 10⁻¹⁰. The [stepwise results](studies/envelope-16.json) associate each maximum with the original zero-based chord, span and thickness cell indices.

| Geometry | Sampled peak (kPa) | All steps (kPa) | Time (ms) | Cell (i, j, k) | Missed (%) |
| --- | ---: | ---: | ---: | --- | ---: |
| Solid | 22.219 | 22.406 | 79.32 | 4, 0, 0 | 0.833 |
| Third vibration cut | 123.959 | 124.949 | 29.52 | 0, 17, 0 | 0.793 |
| Compliance cut | 123.225 | 124.226 | 29.68 | 0, 17, 0 | 0.806 |
| Stress-aware cut | 19.475 | 19.632 | 29.76 | 0, 2, 0 | 0.799 |

![Material, elastic energy, maximum stress and critical times for the solid and three cuts](figures/envelope-16.png)

The left column counts retained cells through the thickness. The second integrates strain energy over **physical volume and time** before normalizing by the whole wing. The third takes the maximum over all layers, quadrature points and steps in that column. Solid material near the root still stores most of the solid wing's elastic energy. The unreinforced cuts concentrate stress near the tip during startup even though that region contributes little to total energy. Using only low energy to decide what to remove can damage a load path.

The stress-aware cut reduces the maximum by 84.3% relative to the equal-mass vibration cut on this grid. The small differences between the two unreinforced cuts are of the same order as temporal sampling error. Neither checking every time step nor integrating energy accurately addresses spatial convergence, local constitutive failure or errors in the aerodynamic load. Replot without a solver using

```sh
python -m tools.envelope_plot docs/studies/envelope-16.json --out runs/envelope-16.png
```

### Does the ranking survive a finer flow grid?

The solid and reinforced wings were repeated with 24 fluid cells per chord on the same two structural meshes. The time step fell from 40 to 26.67 µs. All 24,000 accepted steps, 162 frames and five retry records matched their respective unmonitored histories. The largest relative energy discrepancy was below 3.0 × 10⁻¹⁰. [See the complete comparison](studies/envelope-24.json).

| Geometry | Sampled peak (kPa) | All steps (kPa) | Time (ms) | Cell (i, j, k) | Missed (%) | Late tip (mm) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Solid | 18.295 | 18.873 | 54.67 | (4, 0, 0) | 3.06 | 0.3991 |
| Reinforced | 18.397 | 18.553 | 52.67 | (4, 0, 0) | 0.84 | 0.3309 |

![Material, integrated energy, maximum stress and peak times for the two 24-cell trajectories](figures/envelope-24.png)

Sparse frames reverse the order of the two peaks. They suggest a 0.56% increase while the complete histories show a 1.70% decrease. Even the latter is small compared with the change in the solid peak between flow grids. The reinforced peak moves from the leading edge at startup on the coarser grid to the root here. The mass saving of 32.1% follows directly from the cut. The late tip amplitude falls by 17.1% at 24 cells per chord and 19.5% at 16. No mesh-independent stress advantage follows from this pair.

Generate the separate 24/c monitor inputs and run the printed commands
before the audit. The final plot uses the archived study directly.

```sh
python -m tools.envelope_audit --runs runs --levels 24 --designs solid stress \
  --generate --out runs/envelope-inputs-24
python -m tools.envelope_audit --runs runs --levels 24 --designs solid stress --out runs/envelope-24.json
python -m tools.envelope_plot docs/studies/envelope-24.json --level 24 --out runs/envelope-24.png
```

The [boundary-repaired pair](manifold.md#does-the-result-survive-feedback-from-the-flow)
adds 40,000 steps on the same grids. It tests whether the stress reduction
survives a change to the discrete internal surfaces and the coupled loads.
