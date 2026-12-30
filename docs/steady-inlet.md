# Can a steady inlet excite a clamped wing?

The inlet rises smoothly to 7.5 m/s in 32 ms and then stays constant.
The transverse inlet component is zero throughout. The [wing](wing.md)
has a NACA 0012 section, 80 mm chord, 160 mm exposed span and 14° incidence.
Air at density 1.2 kg/m³ and kinematic viscosity 1.5 × 10⁻⁵ m²/s gives
Re = 40,000. The dry first mode is 53.78 Hz with 1% damping. The standard
solid has 12 × 20 × 6 hexahedra and the ten lowest modes. The root is
clamped. The ASTRA flow uses the recursive collision operator, the
Smagorinsky closure with coefficient 0.16 and a radiation outlet. Lateral
and vertical images repeat periodically. This is a small computational
domain with coarse near-wall resolution.

## Measurement plan

We first saw an oscillation in a diffuse-wall run at 16 cells per chord.
The following analysis is exploratory at that resolution. For the finer
grids and both wall treatments keep the same physical duration, late window,
wake probes, phase convention and diagnostics. Compare a fixed wing at the
same incidence and grid to the moving wing. Change time step, clearance
and surface tessellation separately. Changing the step at fixed physical
velocity also changes the lattice Mach number. See [wake sampling](wake.md)
for the distributed velocity probes and [coupling](coupling.md) for the
work convention.

* Use all steps in the last 0.32 s of the 0.64 s run. Repeat the measurements
  in each 0.16 s half. Plot a shorter display trace only after analysis.
  Report RMS about the window mean even when no single tone dominates.
* Find the highest nonzero Hann bin of each detrended signal. Resolve
  frequency within 0.77 bin of the peak by minimizing the least-squares
  residual of mean, linear drift, sine and cosine. Skip refinement for
  fewer than three cycles or fewer than eight samples per period. The bin
  spacing is 3.125 Hz in the long window. A fit has more digits than the
  bin centre and carries no independent uncertainty estimate.
* Project each signal onto the frequency of the raw lift delivered to the
  structure. Report the signed phase relative to lift and the fraction
  of detrended variance explained. Only interpret a shared tone when the
  independent peaks agree within one bin, at least four periods fit,
  and at least 80% of both the lift and tip variance is explained.
  Check the two half-windows separately for drift. Record the exterior
  lift estimate separately when the diffuse solver includes interior
  air inertia. The energy check uses the force applied to the solid.
* Count complete fitted periods backwards from the final state. Interpolate
  cumulative work, dissipation and endpoint energy at the same phase.
  Positive work can balance damping in a bounded response. A small defect
  checks the discrete energy exchange. It does not imply that the force
  model, convergence with grid size or flutter onset has been verified.
* Keep strict failures in the summary. A separate [wall-event replay](wing.md)
  may be included only after matching the complete accepted prefix and the
  originally rejected iterations. Recheck the tolerances and wall position
  at every replayed event.

## First comparison

At 16 cells per chord the diffuse-wall wing vibrates with 0.436 mm late
RMS, with 0.433 and 0.439 mm in the two halves. Independent frequency
fits give 43.36 Hz for lift, 43.37 Hz for vertical velocity in the wake,
43.36 Hz for upper-surface pressure and 43.36 Hz for the tip. Projected tip
amplitude is 0.617 mm and the tip lags lift by 10.8°. Over 13 complete
periods the air delivered 18.97 µJ, damping removed 19.92 µJ and stored
energy fell by about 0.95 µJ. The fixed wing shows a lift peak at 42.94 Hz.
The near coincidence supports a response to unsteady separated flow.
This observation cannot distinguish wake synchronization from a structural
instability, and this first comparison alone cannot establish resolution independence.

## Sensitivity to wall treatment and grid

![Late histories, spectra, displacement and fitted frequencies](figures/steady-inlet.png)

[The archived data](studies/steady-inlet.json) include the force and
motion peaks, both half-windows, detailed work records and velocity
projections at each wake station. A dash means the dominant spectral bin
did not qualify for the refinement above. In particular it does not mean
the signal was identically zero.

| Wall and cells per chord | Lift RMS, $C_L$ | Lift peak (Hz) | Wake peak (Hz) | Tip peak (Hz) | Tip RMS (mm) | Tip RMS in successive halves (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Diffuse 16 | 0.05327 | 43.36 | 43.37 | 43.36 | 0.4360 | 0.433, 0.439 |
| Diffuse 24 | 0.0781 | 46.02 | 45.67 | 46.13 | 0.7413 | 0.618, 0.847 |
| Diffuse 32 | 0.04365 | 47.96 | 48.31 | 48.13 | 0.5841 | 0.607, 0.559 |
| Sharp 16 | 0.0053 | — | 44.77 | — | 0.0079 | 0.0095, 0.0058 |
| Sharp 24 | 0.00891 | 59.79 | 59.52 | 47.25 | 0.0602 | 0.0515, 0.0678 |
| Sharp 32 | 0.00948 | 64.29 | 64.31 | 64.41 | 0.0380 | 0.0384, 0.0375 |

On the second diffuse grid the lift frequency accounts for 89.8% of the
detrended lift variance, 94.3% of tip variance and 63.2% of the wake
velocity variance. The tip lags the lift by 19.2°. Across the final 14
fitted periods the air adds 100.03 µJ, damping removes 67.17 µJ and
mechanical energy rises by 32.86 µJ. The scaled balance error is below
1.5 × 10⁻¹⁰. The motion is still changing. With the same wing held fixed
the largest lift peak is too slow to refine. The wake has a 50.10 Hz peak.
Moving the wing increases lift RMS by a factor of 4.53.

At 32 sites per chord the moving wing has a 47.96 Hz lift oscillation.
A harmonic fit at **that frequency** gives 0.8091 mm tip amplitude,
23.3° behind lift. It captures 96.5% of the detrended tip variance but
only 71.9% of lift and 40.7% of wake velocity variance. Over 15 periods
the air does +37.21 µJ of work, damping consumes 45.51 µJ and the
wing loses 8.30 µJ of mechanical energy. The scaled energy defect
is below 1.6 × 10⁻¹⁰. A large tip motion and positive aerodynamic
work can therefore coexist with decreasing total mechanical energy.

The n = 32 response has a smaller RMS than at 24. Peak lattice Mach number
reaches 0.193 and density departure reaches 10.1%. The fixed wing's first
lift bin (3.125 Hz) does not qualify as a fitted oscillation. The lift
RMS increases by a factor of 3.80 when motion is enabled. A comparison at
the same frequency below checks whether a weaker component is already
present on the fixed wing.

The sharp wall gives a different answer. At 24 cells per chord the lift
peak explains only 56% of its own variance and 33% of the tip variance.
The vertical velocity peak in the wake follows the lift, but the response
of the structure has a separate peak near 47 Hz. Holding the wing fixed
gives 56.63 Hz for lift and 56.57 Hz in the wake. Allowing it to move
reduces lift RMS from 0.01924 to 0.00891. At 16 cells per chord the
fixed wing's lift peak is 47.54 Hz. The moving case has little late motion.

At 32 cells with sharp links, the tip, lift and wake peaks are all
within 0.13 Hz. The fitted tip amplitude at the lift frequency is 47.78 µm,
lagging lift by 168.7°. The fit captures 85.2% of the lift variance and
81.6% in the wake, but **79.2% at the tip** falls just below the planned
80% criterion. Independent half-window tip fits give 64.29 and 64.69 Hz.
Across 20 periods the flow does +0.826 µJ of work, damping removes
0.293 µJ and mechanical energy rises by 0.533 µJ. The scaled balance
defect is 7.2 × 10⁻¹⁰. The elastic wing reduces lift RMS by 22.1%
compared with the fixed wing, whose lift and wake peaks are 64.56
and 64.50 Hz. Peak Mach number is 0.171 and density departure reaches
10.1%. The two walls differ by a factor of **15.4** in late tip RMS
on this grid.

### How much of the moving frequency remains on the fixed wing?

After seeing the diffuse 32-cell record, we added a comparison at the
flexible wing's lift frequency. We fit a trend and a sinusoid at that
frequency to **every** sample in each late history, including the fixed
wing. The ratios below divide the amplitude with fixed geometry by the
amplitude with moving geometry. A smaller number indicates a weaker
component on the fixed wing. The raw applied lift includes any inertial
contribution from fluid within a diffuse surface.

| Surface and sites per chord | Frequency (Hz) | Lift amplitude ratio | Wake velocity amplitude ratio | Fraction of fixed lift variance at this frequency |
| --- | ---: | ---: | ---: | ---: |
| Diffuse 16 | 43.36 | 0.236 | 0.865 | 89.6% |
| Diffuse 24 | 46.02 | 0.025 | 0.030 | 1.35% |
| Diffuse 32 | 47.96 | 0.098 | 0.156 | 11.2% |
| Sharp 16 | — | — | — | — |
| Sharp 24 | 59.79 | 0.094 | 0.088 | 0.092% |
| Sharp 32 | 64.29 | 1.324 | 0.908 | 88.6% |

With sharp links at 32 cells, the rigid wing already has a strong
component at the moving wing's frequency. The [passive receiver
comparison](feedback.md) checks what happens when only fixed-wall
forces drive an elastic wing.

In the 32-cell diffuse case the fixed lift amplitude at 47.96 Hz is 0.00509,
compared with 0.05222 on the moving wing. Splitting the fixed record
in half gives 0.00296 and 0.00774, another indication of variability.
The archived `at_moving_frequency` entries contain both half-windows
for every matched pair with a qualifying lift peak. A prescribed-motion
experiment or a small-perturbation stability analysis is needed to
separate aerodynamic damping from external excitation.

The [passive receiver](feedback.md) uses a second fixed-wall calculation
to drive the elastic equations at the full time resolution. It provides
a direct comparison with motion feedback switched off. At 32 cells
per chord letting the wall move increases the diffuse tip RMS from
133.64 to 584.06 µm and decreases the sharp tip RMS from 79.69 to
38.02 µm, using the same dry structure in each passive test.

### Step, clearance and surface controls

The additional controls below change one input at a time on the 16-cell
moving wing. Enlarging the domain increases the four clearances in chords
from [1.5, 3.5, 1, 1.5] to [2.5, 5.5, 1.75, 2.5].

| Change | Diffuse tip RMS (mm) | Diffuse tip peak (Hz) | Sharp tip RMS (mm) |
| --- | ---: | ---: | ---: |
| None | 0.4360 | 43.36 | 0.0079 |
| Halve the step | 0.3786 | 42.50 | 0.0104 |
| Larger domain | 0.3070 | 41.97 | 0.0204 |
| 96 skin panels | — | — | 0.0094 |

There is evidence of computed wake-driven vibration under a steady inlet.
The size of the motion, the frequency and even the effect of motion on
the flow depend on the wall model and resolution. The gust ends before
measurement in the separate [support stability study](sweep.md). A
sustained wake forcing at nonzero incidence can drive a stable structure,
so this clamped-wing test cannot identify a flutter speed.

### Moving-wall failures and accepted retries

At 16 cells per chord the sharp baseline, shorter step and retessellated
wall each encountered three discontinuous changes in link classification
that needed the bounded retry. The first strict rejections were at steps
11,820, 7,485 and 4,258 respectively. The maximum accepted position gaps
were 0.62, 0.19 and 1.45 nm. The measurements retain those cases and mark
their failed initial attempts. At 32 cells the initial sharp run rejected
step 3,344. The replay matched all 3,343 earlier steps and required two
bounded retries, at steps 3,344 and 28,139. The largest accepted
geometry gap was 0.080 nm. This tests the solver's consistency at the
discrete change. It does not control the [effect of a site change on
aerodynamic work](harmonic-orbits.md#first-change-of-interior-sites).

The shorter step also uncovered a separate defect in an earlier ASTRA
build. A raster tie left a newly exposed site a tiny distance inside the
nominal skin. The outward interpolation stencil was being sought inward.
The [refill correction](https://github.com/5njtgrv9wn-svg/ASTRA/commit/638d492)
uses the face normal only within the accepted tie distance. A fresh strict
run still rejected step 7,485. The second run with the retry enabled
matched all 13,035 accepted steps and previous events before the old
failure, then completed all 32,000 steps. The [prefix comparison](../tools/refill_check.py)
checks the case, the changes of build, the rows of both histories and the
accepted event records. No history is spliced across builds.

## Reproduce

Run from the source tree after [building ASTRA](../README.md#add-astra-for-physical-time-flow).
Use one thread with the `-one` directory suffix or five threads without it.
The study requires a matching input and a new output path for each result.

```sh
python - <<'PY'
from pathlib import Path
from terra.output import save_json
from tools.wing_matrix import matrix
out = Path("runs/steady-inputs")
out.mkdir(parents=True)
for wall in ["diffuse", "sharp"]:
    for name,c in matrix([16,24,32],[],1,wall=wall,boundary="radiation",collision="recursive").items():
        if "separated-wake" in name:
            save_json(out/(name+"-one.json"),c)
PY
case=rec-rad-separated-wake-16-one
terra run "runs/steady-inputs/pilot-$case.json" --out "runs/pilot-$case"
terra estimate "runs/steady-inputs/$case.json" --pilot "runs/pilot-$case"
terra run "runs/steady-inputs/$case.json" --out "runs/$case"
case=rec-rad-separated-wake-rigid-16-one
terra run "runs/steady-inputs/$case.json" --out "runs/$case"
python -m tools.steady_inlet --runs runs --out runs/steady-results --plot --retries
```

For a failed sharp run, copy its `case.json` and add `"link_retry": true`.
Save the new output under `runs/recovered-` followed by the original run
name, including any `-one` suffix. Only `--retries` includes the extra run.

A new run with the pinned solver requires only the ordinary strict case
and `--retries` if a rejection occurs. To verify the historical change,
use [ASTRA before the fix](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22166150cd4029fed55b7567861c482723a48e3a)
for the first two trajectories of
`sharp-rec-rad-separated-wake-half-dt-16-one`. Rebuild with the pinned solver
and start both runs from rest under `fixed-` and `recovered-fixed-` prefixes.
Run the analysis with both `--retries` and `--refill`. Every accepted history
row leading up to each earlier failure must match byte for byte on the
comparison platform. Another platform may trigger events at different
steps. Treat those as new cases.
