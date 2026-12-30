# Exterior flow and two viscous fluids inside a flexible wing

The same wing has three independent ASTRA states. External air flows past the skin. Inside it, two closed gas volumes start at different pressures. They share no particles, lattice populations or fluid boundary values. Their only mechanical connection is through a common three-dimensional elastic solid.

Each step starts from the last accepted state. Both interior solvers and the exterior solver evaluate trial loads on the moving boundaries. The solid sees the **sum** of all three nodal force fields. Terra iterates until displacement, velocity and force meet the interface criteria on every region. A rejected trial cannot advance the clock of a single chamber. The [tests](../tests/test_enclosed.py) exercise rejection, mixed acoustic and viscous chambers, the exact restart of all participating grids, pressure transfer and momentum reconstruction.

## Select the model

[Install ASTRA](../README.md#add-astra-for-physical-time-flow) before running the [three-grid example with centered chamber impulses](../cases/wing-enclosed-impulse.json). The [original example](../cases/wing-enclosed.json) retains endpoint forcing for the initial sensitivity study.

```sh
terra estimate cases/wing-enclosed-impulse.json
terra run cases/wing-enclosed-impulse.json --out runs/enclosed
terra response runs/enclosed --after 0 --out runs/enclosed-response.json
terra view --section-forces runs/enclosed --out runs/enclosed.html
```

Use [the chamber definitions](pockets.md) to reserve cells and set density, sound speed and initial gauge pressure. A filled pocket without `lattice` uses a linear acoustic potential on the reference mesh. Add a `lattice` object to use viscous flow on a moving sharp boundary in that chamber.

```json
{
  "name": "front",
  "cells": [[2, 3, 2], [5, 10, 4]],
  "rho_kg_m3": 1.2,
  "sound_m_s": 343.0,
  "initial_Pa": 60.0,
  "lattice": {
    "nu_m2_s": 0.000015,
    "cs": 0.16,
    "padding": 4,
    "time_scheme": "impulse",
    "mass_rule": "volume",
    "bulk_tau": 1.0
  }
}
```

- Use `time_scheme: "impulse"` to impose the midpoint velocity and apply the whole streamed impulse to the current step. The [mixed time integration](coupling.md#an-interval-impulse-and-an-endpoint-pressure-in-one-solve) lets acoustic pressures use endpoint values in that same solve. Omitting the field keeps the original `endpoint` convention for reproduction. It can create artificial growth for a breathing wall. The [sphere comparison](chamber-benchmark.md) isolates this issue.
- Use the molecular kinematic viscosity for `nu_m2_s`. The optional Smagorinsky coefficient `cs` defaults to zero. Set it separately in each region.
- A common step $\Delta t$ fixes the interior spacing $h=\sqrt{3}\,a\,\Delta t$ for the requested sound speed $a$. A coarse step may leave a thin chamber without enough sites. Halving the step roughly doubles the interior linear resolution and changes memory and run time considerably.
- `padding` adds inactive cells on **each side** of the initial bounding box. The default is six and the minimum is three. Reserve additional clearance for motion. Only active sites inside the closed oriented surface participate. Different chambers can have overlapping bounding boxes. Their physical volumes and solver states remain disjoint.
- `bulk_tau` in $(0.5,1]$ controls relaxation of the compressional stress in the interior collision operator. The default 1 damps pressure oscillations. A value closer to 0.5 can reduce that damping. Check stability and attenuation for the intended frequency. `mass_rule: "reference"` selects the earlier whole-cell fluctuation weights and needs `bulk_tau: 1`.

The [ASTRA method and tests](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/CAVITY.md) include an acoustic sphere, a spinning liquid cylinder and compression. Here the fluid solver recomputes a triangle volume from a solid displacement on every trial. The fluid normal points out of the gas and the reaction acts on the solid. The initial uniform gauge pressure acts even at time zero.

## Check conservation separately from accuracy

For `mass_rule: "volume"`, the target mass is $M=V\overline{\rho}$ with the arithmetic mean over active sites and the geometric volume $V$. The implied mean gauge pressure is

$$
\bar p = a^2 (M_0/V - \rho_0).
$$

The comparison with this expression tests the mass update. It cannot establish the accuracy of a local pressure gradient, viscous loss or vibration amplitude. The correction to the rest populations carries no impulse. For each axis the [independent audit](../tools/chamber_audit.py) also recomputes the momentum increment plus wall impulse minus the transport correction. This uses ASTRA's $h^3$ weighting. Reapplying the transport impulse to the structure would double count it.

At each accepted time `history.csv` records the pressure mean and peak, peak speed, Mach number, eddy viscosity, active count, cut links, covered and exposed cells, mass correction, impulse components, work and coupling residuals for each viscous chamber. A positive chamber work term adds energy to the solid. The structural energy check uses the actual displacement increment with either an endpoint-averaged force or the current impulse per second. The work with the actual imposed wall velocity is reported separately as `endpoint_work_J` or `stream_work_J`, respectively. There is no total-energy identity for a dissipative LES plus an open exterior domain.

In `fields.npz`, `force` adds all nodal forces at end equilibrium. With impulse timing, `increment_force` also stores the force that does work on each accepted displacement increment. The two arrays have distinct uses in [static and vibration design](vibration-design.md#timing-of-the-projected-force).

A `pocket-<name>.npz` archive holds the sampled pressure, velocity, eddy viscosity, active mask, grid coordinates, wall connectivity and complete nodal reaction. Use the mask when averaging. Each `.vtu` holds the final occupied cells. The [offline viewer](viewer.md#sealed-chambers) offers a span slider and a common time cursor for the structural, external and internal fields.

## Startup and grid sensitivity

This initial comparison keeps the original endpoint convention in every case. It uses a 0.08 m chord, 0.16 m span, 5° incidence and 7.5 m/s stream. It has 1,086 active solid hexahedra in a 12 × 16 × 6 grid, no modal truncation, and a 37.5 Hz transverse inlet disturbance. The front and aft volumes are 4.923 and 2.690 cm³. The initial gauge pressures are +60 and −30 Pa. At 2 µs the chamber spacing is 1.188 mm and the active counts during the first 4 ms are 3,023–3,127 and 1,590–1,675. Only a few sites fit across their thickness. The purpose of this short history is to test transfer, motion and sensitivity.

The most important load in those 4 ms is the **pressure pulse from accelerating the exterior flow** during a 1.6 ms ramp. At 16 cells per chord and a 2 µs time step the upper pressure probe reaches 11.06 kPa. For comparison, the free-stream dynamic pressure is 33.75 Pa. The compressible startup and gas confinement make this an especially severe test. Do not use the largest startup stress as a periodic flight load.

| Inner model or control | Peak tip (µm) | Peak von Mises (kPa) | Interpretation |
| --- | ---: | ---: | --- |
| Viscous, geometric volume | 951.066 | 204.476 | Three independent ASTRA grids |
| Earlier mass weights | 951.007 | 205.709 | Same clock, geometry and collision |
| Bulk relaxation time 0.51 | 951.066 | 204.477 | Changed compressional damping |
| Acoustic | 948.82 | 205.484 | Potential flow inside both chambers |
| Viscous, zero initial gauge pressure | 951.056 | 203.964 | Both chambers still filled |
| Both volumes empty | 949.203 | 273.587 | Same solid with unloaded internal walls |

The earlier mass weights give a maximum difference of 262.3 Pa from the geometric volume relation in the front chamber. The volume update reduces this to $1.05\times 10^{-8}$ Pa or less in either chamber. The largest single-step mass correction in the front chamber is $1.35\times10^{-5}$ of its initial gas mass after weighting the raw correction by $V/(Nh^3)$ for $N$ active sites. The sum of absolute corrections reaches 1.14% over 2,000 steps. The resulting small residual alone does not measure the size of this intervention. Emptying both chambers changes the peak stress much more than the tip motion. The exterior pressure pulse compresses both gases, which load the interior walls in return.

At fixed exterior grid pitch, reducing the common time step from 2 to 1 µs changes the upper probe peak to 15.55 kPa and the structural peak to 286.67 kPa. This also doubles the exterior numerical sound speed $h_\mathrm{out}/(\sqrt3\,\Delta t)$ while the internal sound speeds remain fixed. A useful control holds the exterior sound speed fixed by halving both exterior spacing and step. A complementary control retains the step and therefore the entire internal grid.

The following controls vary the exterior grid count and physical time
step separately while leaving the inlet schedule fixed. The exterior
lattice sound speed scales as the exterior spacing divided by the step.
Changing the step also changes the spacing inside each viscous chamber.
The acoustic calculation uses the same solid mesh at both time steps. Pressure peaks are the largest absolute gauge pressure at any active site and time.

| Exterior cells per chord | Step (µs) | Viscous tip (µm) | Viscous stress (kPa) | Front chamber pressure peak (Pa) | Aft chamber pressure peak (Pa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2 | 951.07 | 204.48 | 4,248 | 2,521 |
| 32 | 2 | 866.48 | 151.70 | 2,493 | 1,569 |
| 16 | 1 | 1,011.89 | 286.67 | 6,007 | 3,552 |
| 32 | 1 | 891.33 | 256.16 | 4,280 | 2,704 |

For example, refining both grids with the exterior sound speed held
fixed reduces peak tip travel by 6.3% and raises peak stress by 25.3%.
At the same 32-cell, 1 µs setting the acoustic model gives 888.99 µm
and 257.22 kPa. Here the differences between the two chamber models are
smaller than the changes under grid and time refinement. These peaks
are sensitive to the unusually fast startup.

![Upper pressure, sealed gas loading, exterior stress and motion over the first 4 ms](figures/enclosed-startup.png)

## What changes when the chamber forces are centered?

Only the **two interior time integrators** change in this control. We keep the same sharp exterior, its original endpoint rule, the gas grids and the structure. Before switching to the centered reactions we repeated the 2,000-step endpoint case on the updated build. The history, structural samples and both archived chamber fields matched byte for byte. The [comparison script](../tools/enclosed_study.py) checks this repeat.

| Exterior grid | Step (µs) | Ramp (ms) | Total (ms) | Largest tip difference (nm) | Largest difference in peak stress history (Pa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2 | 1.6 | 4 | 2.47 | 57.2 |
| 32 | 1 | 1.6 | 4 | 1.16 | 30.3 |
| 16 | 2 | 16 | 80 | 1.04 | 2.44 |

Over 80 ms, the sum of absolute differences between the chamber wall work and the load work entering the structural step fell from 15.61 to 0.00475 nJ in front and from 3.36 to 0.00336 nJ aft. This reduction matters if the question concerns **net energy transfer**. The front chamber delivers just 44.95 nJ net with centered loads despite 20,978 nJ of unsigned work. Tiny differences in timing accumulate against an almost canceling balance. Both methods give 1.245 mm peak tip motion and 37.40 kPa peak stress. All 40,000 steps with centered internal loads converged in at most five iterations each without a retry.

With a 16 ms ramp the peak pressure at the upper exterior probe falls to 1.975 kPa. Using acoustic chambers instead of viscous ones changes the tip history by 0.350% in relative L2 and at most 4.35 µm in absolute value. The corresponding largest differences in mean pressure are 5.48 Pa in front and 8.47 Pa aft. This comparison covers three gust periods including startup. It does not establish a periodic steady state or the accuracy of the fluid losses.

## Why the first cut failed

Optimizing only the mean compliance under **64 post-ramp snapshots** removed a load path during startup. The [first cut](../cases/audit/wing-enclosed-unsupported.json) kept 877 solid cells. It weighed 1.924 g and its external surface was closed. Nevertheless, at step 3,312 (6.624 ms) the smallest local projected separation was only 0.017% of its initial value. A trial in the next step reversed the order of the two sides at node (10, 14, 1). The solver stopped at the last accepted state. This small-displacement model cannot follow wall contact or predict the physical collapse load.

![Unsupported and braced interiors, clearance at startup and effect of reinforcement on compliance](figures/enclosed-layouts.png)

The [support comparison](studies/enclosed-layouts.json) repeats the first optimization with nine alternative layouts. We chose these after seeing the rejection. For each resulting physical mesh we applied all 81 saved sets of nodal loads from the initial hollow wing, including startup and both chamber reactions. We also applied a separate exterior pressure of 2,100 Pa, slightly above the largest upper probe reading of 1,975 Pa. That pressure is a test load, not a bound on local pressure. The following gaps come from independent static solves. They are fractions of the distance between each pair at rest. The stress column is the larger peak over both static checks.

| Protected webs, zero-based indices | Cells | Saved loads, minimum gap | Uniform load, minimum gap | Peak stress (kPa) | Design compliance (µJ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Only skin and chamber walls | 877 | −0.147 | −0.237 | 1,752 | 13.595 |
| Spar 10 | 921 | 0.614 | 0.584 | 494 | 13.504 |
| Spars 9 and 10, rib 13 | 966 | 0.930 | 0.924 | 181 | 14.155 |
| **Spars 8 and 10, rib 13** | **931** | **0.990** | **0.982** | **116** | **13.992** |
| Spars 8, 9 and 10, rib 13 | 973 | 0.990 | 0.982 | 111 | 14.749 |

The static screen places the first closure in the same column as the interrupted simulation. Its first nonpositive sample occurs at step 3,500. Negative test values and stresses beyond that point are linear extrapolations. Among layouts retaining at least 95% of the rest gap in both checks we chose the one with lower mean compliance. It has nearly the same mass as the rejected cut, 1.9234 versus 1.9235 g. The reallocation increases the post-ramp compliance by 2.92% while protecting the trailing edge. Simply protecting more cells can exhaust the budget. Spar 10 with ribs 12 and 14 already requires 76.68% of the envelope.

## How the rebuilt wings performed

The outside flow, two sealed chambers and full solid were restarted from rest for each geometry. All four runs accepted 40,000 steps of 2 µs with at most five interface iterations per step. Each peak below uses **all 40,000 steps**, including the initial ramp. The [audit and plot data](studies/enclosed.json) include the exact critical step, cell and Gauss point, plus a reduced history for plotting. The gap is the smallest local separation divided by its value at rest.

| Interior | Cells | Mass (g) | First dry mode (Hz) | Peak tip (mm) | Peak stress (kPa) | Minimum gap | Critical cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial hollow wing | 1,086 | 2.3007 | 54.37 | 1.245 | 37.40 | 0.9896 | 1092 |
| Manual supports, cycle 1 | 931 | 1.9234 | 60.47 | 1.052 | 102.92 | 0.9896 | 1056 |
| Manual supports, cycle 2 | 935 | 1.9275 | 60.51 | 1.051 | 102.96 | 0.9896 | 1056 |
| Automatic supports | 927 | 1.9278 | 62.54 | 1.015 | 74.83 | 0.9874 | 1128 |

![Tip displacement, peak stress and pressures in each sealed chamber during four coupled simulations](figures/enclosed-response.png)

The second manual cycle restored four cells after the changed flow and displacement field were fed back into design. The [automatic search](brace.md#seven-layouts-on-the-sealed-wing) instead started from the same initial loads and selected spars at indices 5, 8 and 10. It restored 74 cells and removed 24 compared with the cut that lost clearance. The search used static screening before this independent coupled run.

The automatic wing was **16.21% lighter** than the initial wing. Peak tip displacement fell by 18.46% and peak stress doubled. At nearly equal mass, the automatic wing had 27.32% lower peak stress than manual cycle 2. The critical point moved from original cell 1056 to 1128. At 9.418 ms the latter reached 74.83 kPa. The 81 saved frames alone give 74.56 kPa. Use `--at-peak` for the actual critical structural state and the ordinary time viewer to inspect the fluid snapshots. Neither stress nor clearance is a strength or fatigue qualification.

In the automatic run the largest normalized interface residual was 0.999988 when rounded up (acceptance requires at most one). The largest absolute structural energy error was $5.59\times10^{-15}$ J. These checks address iteration and integration errors. The sparse grids, material model and short excitation remain sources of uncertainty.

Two [repairs at the same mass budget](sealed-feedback.md) brought the peak down to 41.01 and 37.06 kPa. A further run on the second cut placed acoustic air in five extra closed regions, with all eight fluids responding to the same solid.

## Repeat the comparisons

Generate the inputs in a new directory. `--controls` adds the matched grid and step changes. `--extended` adds a tenfold longer ramp and continues to 80 ms. `--impulse` also reproduces the endpoint control, then changes how the interior impulse is exchanged with the solid. In that comparison the design uses centered impulses and the long run plot compares this baseline with the acoustic model and both support choices. Inspect timing and memory on the target machine before launching the longer set.

```sh
python -m tools.enclosed_study --generate runs/sealed-inputs --controls --extended --impulse
for src in runs/sealed-inputs/*.json
do
    id=$(basename "$src" .json)
    terra estimate "$src"
    terra run "$src" --out "runs/$id"
done
terra evolve runs/sealed-inputs/volume-impulse-long.json cases/wing-enclosed-design.json \
    --cycles 2 --source runs/volume-impulse-long --out runs/sealed-growth
python -m terra.brace runs/volume-impulse-long cases/wing-enclosed-design.json \
    --replace-webs --trials 7 --min-separation 0.95 --pressure-pa 2100 --out runs/brace
# The archived selection is trial 003. Check the winner in report.json for a new run.
terra run runs/sealed-inputs/volume-impulse-long.json \
    --design runs/brace/trial-003 --out runs/automatic
python -m tools.enclosed_study --runs runs --controls --extended --impulse \
    --growth runs/sealed-growth --automatic runs/brace runs/automatic --out runs/sealed.json
python -m tools.enclosed_plot runs/sealed.json \
    --startup runs/sealed-startup.png --response runs/sealed-response.png
terra view --at-peak --section-forces runs/volume-impulse-long \
    runs/sealed-growth/flow-001 runs/sealed-growth/flow-002 runs/automatic \
    --out runs/sealed-wing.html
terra view --section-forces runs/automatic --out runs/sealed-flow.html
```

The [design input](../cases/wing-enclosed-design.json) selects all stored loads after step 8,000, past the 16 ms inlet ramp. Each cycle limits solid volume to 76% of the complete geometric envelope, uses a 6 mm filter and runs 16 continuous design iterations. The initial hollow solid occupies 90.70% of that envelope. Reported mass savings use the actual hollow starting structure as the reference. The geometry must retain the outside skin and both chambers. Each cut requires fresh stiffness and mass matrices, three new fluid states and another simulation from rest. The [audit](../tools/enclosed_study.py) checks clock alignment, build consistency, archived forces, work, peak stresses and the identity of each physical mesh before comparing the results. All reported extrema and differences use the full time histories.

To repeat the selection, generate the ten input files and solve the static
designs against the **same baseline**. This step needs no additional fluid
simulation. The extra `--chosen` argument verifies the actual cut from the
successful study.

```sh
python -m tools.enclosed_layouts --generate runs/layout-inputs
for src in runs/layout-inputs/*.json
do
    id=$(basename "$src" .json)
    terra run "$src" --source runs/volume-impulse-long --out "runs/layouts/$id"
done
python -m tools.enclosed_layouts --runs runs/layouts --source runs/volume-impulse-long \
    --chosen runs/sealed-growth/design-001 --out runs/layouts.json
python -m tools.enclosed_layout_plot docs/studies/enclosed-layouts.json --out runs/layouts.png
```

The plot uses the published interruption record. To reproduce that optional
control, run the command below separately. A clearance error is expected.
Add `--failed runs/rejected` to the layout analysis to include this measured
prefix in a new report. The same failure must occur for the archive to pass.

```sh
terra run runs/sealed-inputs/volume-impulse-long.json \
    --design runs/layouts/old --out runs/rejected
```

For new designs, [enable screening inside the design loop](panel-audit.md#screen-each-physical-cut-before-a-coupled-solve) to check each updated set of loads before starting the next time integration.
