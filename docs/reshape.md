# Move a wing’s wetted skin while keeping its dry mass

`terra reshape` takes material from some span stations and adds it to others. It changes the thickness distribution of a clamped wing. The exterior flow and every filled chamber see new walls. Each candidate starts at time zero and repeats the prescribed excitation. A candidate must improve the selected objective **under its new coupled loads** and meet every specified limit.

Use [topology design](topology.md) for holes and internal supports with a protected skin. This thickness update works on the full solid envelope with any declared pockets. The chord, mean line, span, incidence, material descriptions, layer count and logical locations of the pockets stay fixed. The geometric thickness, interior volumes, elastic modes, wall normals, pressures and wet loads can change. The mass constraint covers dry structural material. It does not hold the mass of enclosed gas fixed when the chamber volume changes.

## Eight periods with a new skin at each update

The [archived comparison](studies/shape-flight.json) covers a clamped 80 mm chord, 160 mm span Rohacell 31 wing at 5° incidence and 7.5 m/s. The front and aft chambers start at +60 and −30 Pa relative pressure. One sharp-interface ASTRA domain and two sealed acoustic domains exchange loads with a full 1,086-element solid. All four simulations include 5,334 tightly coupled steps of 40 µs each.

| Accepted changes | Moved this time (mg) | Compliance (µJ) | Peak tip (mm) | Peak von Mises (kPa) | Mean lift (mN) | First dry mode (Hz) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | — | 8.9112 | 1.0347 | 22.182 | 48.391 | 54.37 |
| 1 | 31.207 | 8.1059 | 0.9227 | 19.128 | 49.959 | 57.70 |
| 2 | 35.964 | 7.2180 | 0.8472 | 17.082 | 49.803 | 61.41 |
| 3 | 41.105 | 6.4858 | 0.7413 | 14.603 | 50.352 | 65.60 |

At **2.300714 g** the root thickened by 24.0% and the tip thinned by 9.7%. The first dry frequency rose by 20.7% while the gust stayed at 37.5 Hz. The new histories give 27.2% less compliance, 28.4% less peak motion and 34.2% less peak stress. The peak stayed in original cell 384 but moved from 78.80 to 51.32 ms. Peak twist decreased from 0.0420° to 0.0357°, mean lift rose 4.05% and mean drag rose 0.15%. The aft chamber contracted from 2.690 to 2.588 cm³ and its peak pressure magnitude rose from 128.9 to 142.5 Pa.

![Changes in thickness, compliance, deflection and loads across three updates](figures/shape-flight.png)

All three full proposals passed on their first coupled trial. The load stack changed by 10.5%, 9.9% and 7.6% relative to the preceding design. The first proposal scored 8.0109 µJ with the initial forces and 8.1059 µJ after reanalysis. The second scored 7.2778 µJ with the preceding forces and 7.2180 µJ after reanalysis. Reusing the forces can bias the comparison in either direction.

Compliance uses the same 40 regular snapshots in the second half of each simulation. Lift and drag use every step from 2,668 through 5,334. Peak stress and motion include the startup transient. The largest relative discrepancy between the external and internal static virtual work was 9.76 × 10⁻¹⁰ or less. A [separate geometric check](../tests/test_shape_flight.py) integrates the two end areas of each cell to reconstruct dry mass, the material transferred between stations and both chamber volumes.

**Resolution limits.** At 16 cells per chord, the initial section has only 1.89 cells across its thickest part. The final sections range from 1.70 at the tip to 2.34 near the root. Sites change between solid and fluid on all four histories. Two steps required a [retry](../terra/link_retry.py) with fixed ray geometry, iterated velocity and a separate geometry bound. Peak lattice Mach is 0.146 or less, peak density departure reaches 12.0% and the largest subgrid to molecular viscosity ratio exceeds 177. These measurements demonstrate the design loop and its limits. The aerodynamic gains, stress concentrations and optimum shape remain unverified at higher resolution.

## Reproduce a comparison

Install [Terra and ASTRA](../README.md#add-astra-for-physical-time-flow). The [flight](../cases/wing-shape-flight.json) uses a sharp wall, two sealed acoustic chambers and eight 37.5 Hz gust periods, including the inlet ramp. The [controls](../cases/wing-shape.json) request a compliance decrease, allow a 5% increase in peak stress and tip excursion relative to the original design, and require at least 95% of its mean lift.

```sh
terra estimate cases/wing-shape-flight.json
terra reshape cases/wing-shape-flight.json cases/wing-shape.json --cycles 3 --out runs/reshape
terra view runs/reshape --at-peak --section-forces --out runs/reshape.html
terra estimate runs/reshape/final-wing.json
python -m tools.shape_study runs/reshape --out runs/shape-report.json --plot runs/shape-report.png
```

The baseline and at most six full trial simulations can run with these controls. The estimation command describes one flow history. For a short check use [the shorter chamber case](../cases/wing-pockets.json). `--source runs/baseline` reuses a completed history of the identical initial wing with the same ASTRA sources and binary. Supply that directory before `runs/reshape` when viewing an external baseline. The original history stays in place.

The saved `case.json` is also a `terra run` input with `kind` set to `wing-reshape` and fields `wing`, `design` and `cycles`. `final-wing.json` is a standalone physical wing input. Use a fresh output directory for every run.

## What makes a design pass?

1. Rebuild the full linear elastic solid and the [chamber walls](pockets.md). Use all nodal end forces, including exterior, interior and any prescribed pulse, on the same accepted step. Cross-check the material, mass, mesh, time grid, convergence history, wall forces, tip motion and stress peaks. The objective uses the dry stiffness even if the motion used a modal basis or a displaced-fluid mass correction.
2. For each sampled load, solve `K u = f` and compute `fᵀu` in joules. This compliance is twice the stored elastic energy in a static linear solve. It measures flexibility under the sampled loads. It is distinct from aerodynamic work integrated over a cycle.
3. The [virtual-work gradient](shape-method.md) proposes a redistribution under the old loads. Each [station scale](span-profile.md) multiplies the reference thickness. The line search checks the average over the proposal loads before any new flow simulation. The method does not differentiate the moving flow, damping or time integrator.
4. Build a fresh wing and all its fluids. Repeat the entire prescribed time history with tight coupling. The comparison uses the same regular snapshot indices in each history. If the selected objective decreases by more than one part in `10¹⁰` relative to the last accepted value and all optional limits hold relative to the **initial** wing, retain the candidate. Otherwise halve the proposed change and repeat up to `backtracks` times. There is no additional veto on a subset of the old loads.
5. The next proposal uses only an accepted shape and its new forces. Exhausted trials leave the last accepted wing in place. A failed solver or invalid archive stops the run and records failure. No failed history is treated as an objective value.

| Field of `wing-shape` | Meaning and default |
| --- | --- |
| `objective` | Minimize `compliance_J` by default. Other choices are `peak_tip_m` and `peak_stress_Pa`. All three use the same static stiffness proposal. |
| `first_step` | First eligible regular snapshot for compliance and first accepted step for mean exterior lift and drag. Defaults to `steps // 2 + 1`. |
| `include_global_peak` | Add the critical stress step to the proposal loads if absent, even during startup. Defaults to false. This changes the proposal, never the comparison clock. |
| `max_stress_ratio`, `max_tip_ratio` | Optional positive upper limits relative to the initial peak over the **entire** history. |
| `min_lift_ratio` | Optional positive lower limit relative to positive initial mean lift. The mean uses every accepted step in the selected window. |
| `redistribution` | Optional `lower`, `upper`, `move`, `max_jump` and `fixed` in the [dry method](shape-method.md). Each fixed index denotes a span station, starting at zero at the root. |
| `backtracks` | Number of additional coupled trials after the first rejection in a cycle, from 0 through 12. Defaults to 0. |

`track_extrema: true` is required to optimize or constrain peak stress or to include the global peak. Without it the output reports stress peaks only on saved snapshots. The tip metric is the largest absolute vertical displacement of the quarter-chord point at the tip over all accepted steps. The stress metric is the maximum von Mises value at any integration point. For composites, evaluate directional stresses with [ply recovery](ply.md) before interpreting strength.

## Inspect changes and rejected trials

- `flow-000/` holds the baseline unless supplied separately. `flow-001-00/` holds the first full trial. `flow-001-01/` would hold a half step. The normal viewer expands accepted trials in order. Pass an individual trial directory to inspect a rejection.
- `proposal-001.json` gives the station sensitivities, energy contributions, dry mass changes, merit under the proposal loads, optional peak record and hashes of the prior fields. The full dry update can differ from the accepted fraction.
- `decision-001-00.json` gives the **actual** section scales, station mass changes, reloaded objective, checks that failed and source hashes. `history.csv` contains one row per coupled trial. `moved_kg` sums positive station mass changes with each element shared between its end stations. This allocation conserves total mass. It does not track individual particles.
- `prior_compliance_J`, `frozen_compliance_J` and `compliance_J` use, respectively, the prior shape with prior loads, the candidate with prior loads, and the candidate with its own loads. They use equal weights at the regular snapshot steps. `load_change_relative` is the Euclidean norm of the change in the stack of nodal forces divided by the norm of the prior stack, undefined for zero norm.
- `summary.json` gives the initial and retained values, every trial, the number of accepted updates and the stop reason. If an external baseline wins, `final_flow` is null and `final-wing.json` copies that baseline input.

The [audit](../tools/shape_study.py) reads the field archives separately. For each regular load it integrates stress times strain over the elements and compares the result with the applied virtual work. The tolerance is `10⁻⁸` relative plus `10⁻¹⁶` J absolute for thin cells. The report gives the largest absolute and relative discrepancies, including the trials with frozen loads. It also checks the dry mass, station transfers, parent history, simultaneous wall forces, accepted state sequence and final wing file. The optional plot needs Matplotlib.

A compliance decrease can result from shedding aerodynamic load. Inspect lift, drag, twist, stress, motion and chamber pressures together. A fixed number of cells can also change the quality of the moving-wall approximation when thickness changes. Check wall resolution, time step, fluid mass balance and grid sensitivity before using a computed trend in a design decision.
