# What has been checked

The [comparison plan](protocol.md) defines the reference problems, quantities and checks. Some studies were added after a discrepancy appeared. Those additions and the results that motivated them are described in their own reports.

**The strongest evidence for Terra is in elasticity and simple coupled flows.** The 3-D wing runs demonstrate physical-time load transfer, deformation and feedback. Refinement can change even the sign of the [fitted growth rate](beam-growth.md). Use the direct aeroelastic results as numerical experiments. No flight limit, structural allowable or validated LES flutter boundary follows from these calculations.

![Pressure cylinder, two-fluid time stepping, measured dry wing frequencies and Wing II flutter](figures/verification.png)

[Replot these comparisons](archive.md) from the archived measurements and numerical results.

## Which comparison answers which question?

| Question | Evidence | Limits |
| --- | --- | --- |
| Does flutter onset persist when the moving wall is refined? | At 24.963 m/s, last-window [cantilever twist](beam-wing.md) changes from −0.226 s⁻¹ at 16 cells per chord to +2.169 s⁻¹ at 24. | The 16-cell tip fit is inconclusive. Both runs use a thin, poorly resolved section and neither has any solid-site transitions. |
| Does a lighter hollow wing retain clearance with three active fluid grids? | [The automatic three-spar wing](enclosed.md#how-the-rebuilt-wings-performed) completed 40,000 coupled steps with 16.21% less mass, 18.46% less peak tip motion and a minimum local gap ratio of 0.9874. | Peak stress rose from 37.40 to 74.83 kPa. Startup and the coarse chamber grids limit physical interpretation. |
| Can the stress increase be repaired at fixed mass budget? | [Six forward cells and redistribution elsewhere](sealed-feedback.md) cut 74.83 kPa to 37.06 kPa with three active fluids. Another run added five air volumes, shifting the maximum to a different cell at 34.84 kPa. | Tip motion increased slightly after repair. The two viscous grids remain coarse and some high acoustic modes are unresolved. |
| Does load selection affect the redesign? | [Including the largest startup stress event](peak-design.md) lowered the coupled peak by 43.66% relative to using only later loads. | Tip motion increased by 10.87%. [Chamber refinement](trapped-resolution.md) separately shifts the critical point between opposite skins. |
| Can chambers interact through a 3-D wing? | [Two sealed pressure fields](pockets.md#check-the-implicit-equations-independently) and 621 free structural translations agree with a simultaneous time step to 1.45 × 10⁻¹⁰ in displacement. | This reference shares spatial operators and omits the exterior flow. [Five coupled histories](pockets.md#what-changes-when-material-moves) include exterior LES, empty and initially neutral controls, and two redesigns. |
| Which parts of a wing carry load? | The [stepwise load maps](replay.md#what-changed-at-16-cells-per-chord) compare four geometries at 16/c. The two light cuts with no extra support reach 124–125 kPa during startup. Exchanging support material at equal mass brings this down to 19.6 kPa. | These are maximum Gauss stresses on one structural grid. Check both spatial convergence and the startup load. |
| Do displacement, stress and reactions satisfy virtual work? | [Static and vibration checks](measured-mechanics.md) give 0.55% tip deflection difference from a slender-beam idealization, 0.053% bore-motion error and 0.025% hoop-stress error in the fine pressure cylinder. | Small strain, linear elastic material. |
| Can the solver predict measured resonances? | The four [AGARD 445.6 dry wing modes](solid.md) differ from measurements by up to 4.52%. | The modeled mass is low by 7.46%. This test has no aerodynamic loading. |
| What about large bending? | [Finite deformation](finite.md) and [transient dynamics](finite-dynamics.md) check rigid rotations, tangent consistency, elastic bending and the dry CSM3 beam. | The constitutive law is St Venant–Kirchhoff. Check strains even if rotation is large. |
| Do two independent fluids advance in lockstep? | The [pressurized ring](measured-mechanics.md#fluid-on-each-side-of-an-elastic-wall) agrees with a separately assembled, time-discrete reference to a relative displacement error of 1.73 × 10⁻¹³ at the planned point. The frequency differs from the continuum by 0.416%. | These particular fluid regions are sealed acoustic columns. |
| Can a full 3-D fluid volume load the wall? | [The coupled liquid and annulus](cavity.md#liquid-inside-an-elastic-annulus) have a radial frequency error of +0.132% from spatial discretization at 64 sectors. A [pipe in crossflow](bore.md#measured-pressure-wall-motion-and-feedback) adds exterior gas. The mid-length response is 18.12–18.13 kPa and about 123 nm of expansion across four pairs. | The acoustic interior assumes small motions and zero mean flow. The 48-step time error of −0.143% almost cancels the radial spatial error. |
| Does shear pass between two viscous flows through a solid? | [Two independent ASTRA domains](layers.md) at 24 cells per channel reproduce the complex wall tractions within 2.71% on the inside and 4.04% on the outside with linear interpolation. | This control uses aligned plane walls. The default wider stencil gives 15.37% and 8.51% on this grid. |
| Does a steady channel load deflect a flexible body correctly? | In [Turek–Hron FSI1](flag.md) the 40-site half-step calculation gives 813.4 µm vertical motion against 820.9 µm. | A numerical benchmark of steady equilibrium. |
| Can a steady flow sustain a freely flapping three-dimensional sheet? | The [square flag](square-flag.md) settles to repeatable motion at 24 and 32 cells per length. | At 32 the excursion is 17.3% low and the frequency 6.9% low against Flag 1. Both exceed the specified tolerance. |
| Can unsteady flow excite a structure without a prescribed oscillatory input? | [Turek–Hron FSI2](flag-dynamic.md) compares the motion of a flexible beam in a cylinder wake, including the fluctuating loads. | The four signals have different sensitivities to grid and step. Inspect all of them. |
| Does free motion in water agree with a published simulation? | [The hydrofoil](hydrofoil.md) reproduces all three dry frequencies. The first vertical peak drops from 53.3 to 41.3 to 38.3 µm at 16, 24 and 32 cells per chord, against about 40 µm. | [Both finer grids](hydro-sensitivity.md) meet the motion checks. Rigid lift and drag fail at all three resolutions. |
| What does a direct calculation of wing loading resolve? | The fixed [section](section.md), finite-wing controls, [gust response](wing.md) and [wake spectra](wake.md) separate flow error from structural response. | Low Mach, coarse Cartesian walls and finite clearance. Refining only the solid cannot remedy a fluid load error. |
| Does an oscillation persist or grow when the gust ends? | [Post-pulse measurements](sweep.md) compare envelopes, peak pairs and joint poles. The [Sodja and Gjerek rigs](sodja.md) give an external check with prescribed mounting properties. | The [sharp-wall runs](rig-controls.md) miss the measured mode or envelope trend even where a frequency is close. |
| Does the independent linear model locate a neutral oscillation? | [NACA Wing II and Goland](measured-mechanics.md#independent-flutter-checks) give +0.53% and −0.33% differences in speed, with +6.41% and +0.96% in angular frequency. | Wing II is an experiment. Goland is a comparison with a published calculation. Both use small-disturbance theory in Terra. |
| Do wing tips and the shed wake change the prediction? | [The Goland vortex lattice](vortex.md) gives a neutral point of 175.8 m/s against 169 m/s on the comparison grid, and 172.0 m/s on the finest grid. Time histories decay at 155 and grow at 180 m/s. | This independent test assumes a thin wing, a planar wake and attached incompressible flow. |
| How well do finite-wing flutter calculations match measurements? | For [two straight cantilevers](molyneux.md), the vortex model differs by −2.68% at Molyneux’s aft setting and +7.01% on Loring. The [ASTRA cantilever](beam-wing.md) uses the same Molyneux mass, stiffness and coordinates. | The Loring model predicts decay at the measured onset. The direct flow model uses a surrogate section. No direct LES onset is established. |
| Do independent loads agree on the same cantilever motion? | At 27.74 m/s, [replaying an early segment](beam-replay.md#what-changes-on-replay) gives +37.31 mJ from ASTRA and −10.13 mJ from the 12 × 24 vortex grid. Bending agrees more closely than torsion. | The replay prescribes a growing motion. Window endpoints and panel count affect both net work and its sign. |
| Can ASTRA recover measured work in a stalled pitch cycle? | In the [AGREE airfoil test](agree.md), the 40/c calculation supplies 0.150 J per cycle compared with 3.418 J inferred from the experimental loop. | This is prescribed motion. The 80/c tunnel run fails the symmetry checks. |
| Does a prescribed neutral mode also balance the direct flow loads? | For the [same 3-D periodic motion](beam-orbit.md), the 16/c Roma and sharp walls add 8.60 and 8.16 μJ per cycle. The reference vortex lattice has zero net work. | Bao 5 removes 10.37 μJ per cycle. The wall treatments disagree on the sign. Prescribed motion cannot measure free growth. |
| Do wall treatment and closure change the free response? | In [six matched 3-D models](exterior.md), the 6 m/s, 16-cell Smagorinsky cases all show decay. At 9 m/s both diffuse Smagorinsky surfaces show growth. | At 9 m/s neither sharp fit is reliable. Bao 5 with WALE trips the guard at both speeds. Averaging shifted grids can change the trend. |
| Does the moving boundary affect aerodynamic work? | In a [prescribed 24/c trajectory](harmonic-orbits.md#first-change-of-interior-sites), the normalized work switches from +0.2983 to −0.1378 over a 4% amplitude change. At a prescribed larger motion, [shifting the grid](harmonic-registration.md) reverses the sign at four of eight offsets. See [small-amplitude response](harmonic-section.md) and [stationary kernel controls](marker.md). | These are section tests. A small change in wall position can change which sites represent the fluid. |
| What if the wing mass changes? | [Two repaired wings](design-stability.md) are each 32.11% lighter. Independent state maps and release fits check the predicted oscillatory crossing with a fixed fixture. | A small shift reverses if the assembly is rebalanced. Both predictions assume attached flow. |
| Does moving a support help after recomputing the flow? | [Four internal posts](manifold.md#does-the-result-survive-feedback-from-the-flow) cut peak stress by 85% at equal mass with 4.6% higher tip amplitude at 24 cells per chord. | The point of highest stress moves as the grid changes. The result concerns relative performance under this gust. |
| Where is material doing work? | [Ply measurements](measured-plies.md) partition mass and energy. [The redesign study](measured-design.md) compares continuous densities and a new binary mesh under identical and recomputed loads. | A low-energy cell in one load state might carry a different load. Discrete designs require reanalysis. |

## Read the verification report

`terra validate` writes the full `comparisons.json`, a compact `assessment.json` referencing that file by SHA-256 and a readable `report.md`. The [recorded report](verification.md) is based on this repository's [archived calculation](results/verification.json). To reproduce it in a terminal without rerunning the simulations, use

```sh
python -m terra.assessment docs/results/verification.json
```

The first table tests **specific numerical properties**. Both Lamé errors must decrease on successive meshes and end below 1%. For the sealed ring we check the spatial error, displacement and drift in the [plan](protocol.md) and the mode match from the [regression test](../tests/test_benchmark.py). The worst coupling residual across all tested time steps and meshes must not exceed one. With `--astra`, the same residual check also applies separately to the one-fluid and two-fluid shear studies.

These limits leave other measurements visible without giving them a pass label. For example, 16 fluid planes missed the initial 30% wall-motion target in the one-sided shear study. The last table reports the error on each grid and the change between the final two cycles. Consult [the shear study](layers.md) for the discretization and convergence limits. The linear strip models, tunnel data and dry wing comparisons cannot establish the accuracy of a moving-wall LES calculation.

By default a completed computation returns zero, including when one of the numerical checks misses its limit. Add `--strict` to return code 2 in that case. The solver retains the completed comparison and marks the missed limit explicitly. An execution error returns code 1. Check `status.json` for failed work before reading a partial directory.

## Reproduction

Install the [pinned study dependencies and ASTRA extension](../README.md#add-astra-for-physical-time-flow). Set the three numerical-library thread counts shown there. Run in a new output directory, keeping the original input and each rejected or failed case.

```sh
make check PYTHON=python
make check-les PYTHON=python
terra validate --agard --astra --out runs/checks
terra run cases/tube.json --out runs/pressure
terra loads runs/pressure
terra run cases/flag.json --out runs/steady
terra run cases/flag-dynamic.json --out runs/unsteady
terra view runs/pressure runs/steady runs/unsteady --out runs/checks.html
```

Check `status.json` before analyzing any trajectory. A completed run has a converged endpoint at every accepted time. The [coupling checks](coupling.md) compare motion, force and work in each region, and exercise rejection and rollback. A small interface residual measures agreement of the participants at the chosen discretization. Accuracy against a physical reference requires separate evidence.

Use the original solver input and software settings to compare histories. Compiler, CPU, arithmetic order, fluid threading and near-degenerate eigenvectors can affect the last digits. Wake phase in a long unsteady calculation can shift appreciably. Compare signed means, amplitudes, frequency, phase within the same oscillation and the variation across time windows.
