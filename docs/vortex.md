# Flutter of a finite cantilever

## Comparison plan

A three-dimensional pressure field can change the predicted flutter speed even at low incidence. The [independent strip test](measured-mechanics.md#independent-flutter-checks) assumes two-dimensional flow at each spanwise station. Here a **linear unsteady vortex lattice** allows the stations to influence one another through the bound vortices and the shed wake. Both models assume attached incompressible potential flow. Neither resolves turbulent separation. Keep these results separate from the [direct moving-wing calculations](wing.md).

Use the numerical Goland comparison of [Simpson and Palacios, tables 4 and 5](https://spiral.imperial.ac.uk/server/api/core/bitstreams/2ceb4adf-7083-4708-9bfe-2460a512d94f/content#page=20). The clamped half-wing has a 6.096 m semispan and 1.8288 m chord. Use bending stiffness 9.77 MN m², torsional stiffness 0.99 MN m², mass 35.71 kg/m, pitch inertia about the elastic axis 8.64 kg m per section, elastic axis at 33% chord and mass center at 43%. The air density is **1.02 kg/m³**. The independent strip benchmark in this repository uses a different density and a slightly different torsional stiffness.

| Chord panels | Reference beam elements on the semispan | Published neutral speed |
| ---: | ---: | ---: |
| 6 | 6 | 164.5 m/s |
| 12 | 6 | 164.5 m/s |
| 18 | 6 | 164.5 m/s |
| 6 | 12 | 168.0 m/s |
| 6 | 18 | 169.0 m/s |

Use the following checks before interpreting a result.

1. Verify the Biot–Savart influence independently. A uniform two-dimensional wing should recover the steady lift slope $2\pi$ and the quarter-chord center of pressure. Check convergence of the unsteady pressure force toward the [Theodorsen transfer function](https://ntrs.nasa.gov/citations/19930090935) for a long wake and large span.
2. Use a symmetric continuation across the root plane for the primary Goland test, plus a separate isolated-wing calculation to show sensitivity to the aerodynamic root condition. Use four bending and four torsion functions. Check more modes, separate spanwise and chordwise resolution and compare 15- and 30-chord wakes. The reference varies beam and aerodynamic resolutions together. Terra varies them independently.
3. Calculate the neutral oscillatory branch near 165 m/s and 69 rad/s. Require a numerical root with a small scaled equation residual, negative growth on its lower speed side and positive growth above. Check the static instability separately. Compare the 6 × 18 prediction with 169.0 m/s. Target within 5% in speed. Use the [independent 69 rad/s value, table 3](https://spiral.imperial.ac.uk/server/api/core/bitstreams/e3aaa3e0-1b46-4a6b-9736-b93a7e57897b/content#page=8) as a secondary frequency comparison, within 10%. These tolerances are choices for this study. The references are calculations, with no wind-tunnel uncertainty assigned.
4. Release the steady deflection and steady wake for an initial incidence of 0.05°. Set the ambient incidence to zero at the next step. Use $U\Delta t=c/M$ with $M$ chord panels. Check independent histories at 155 and 180 m/s and near the computed neutral point. Require growth versus decay to agree with the spectral test. Verify the assembled structural equation and trapezoidal energy balance. Retain the actual frequencies and growth rates on two different fitting intervals.
5. Use the same wake and pressure mapping with the three-dimensional finite-element modes of [Terra's spring wing](../cases/wing-springs.json). Report sensitivities to the root model and resolution separately. A close match to an inviscid benchmark cannot establish the accuracy of a viscous flutter boundary for a different wing.

## Running a release

```sh
terra run cases/goland.json --out runs/goland-180
terra view runs/goland-180 --out runs/goland-180.html
python tools/vortex_study.py --out runs/finite-wing
```

The study includes all cases above and the [machine-readable comparison](studies/vortex.json). The example starts with an elastically deformed steady wing, uniform flow incidence of 0.05° and the matching steady wake. At the next step the change in incidence excites the system. The inlet stays at zero incidence thereafter. The selected velocity can be a number in m/s or `"neutral"`. `neutral_guess` is a speed in m/s and an angular frequency in rad/s for a **local** complex root solve. Inspect the adjacent poles and time history. A root on a different branch may precede this one. Divergence is checked separately.

For a finite-element example replace `beam_modes` with `wing` containing the full input object from [the spring case](../cases/wing-springs.json). The study script does this directly. Retain the solid geometry and mass, axis and damping. The modal analysis linearizes at zero incidence and ignores the LES grid, gust, fictitious immersed mass and time-step settings. Use the finite-wing test's own `speed_m_s` and `incidence_deg`.

`trajectory.npz` retains generalized motion and forces at every time, including the trailing-edge circulation shed into each wake row. `fields.npz` contains physical-time samples of the mean sheet, the displacement at its vertices, circulation and lift per unit area. The sheet has no modeled thickness. Magnifying deflection in the viewer has no effect on pressures or measurements. The field and lift correspond to the modeled span, even with a reflected root. The pressure is a signed **jump** between the lower and upper sides. There is no viscous traction in this model.

## Load, motion and wake at one physical time

Each panel has a clockwise circulation ring. Its front filament lies a quarter of a cell back from the leading edge of the panel. Enforce the normal-velocity condition at three quarters of the cell. A unit vortex contributes the exact finite-segment Biot–Savart downwash. The interpolation $V$ gives downward displacement at these points, and $P$ gives nose-up pitch. At step $j$, with uniform perturbation $w_j$, the panel condition is

$$
 A \Gamma_j + \sum_{k=1}^{L} W_k \Gamma_{TE,j-k} = V \dot q_j + U P q_j + w_j .
$$

One wake row moves downstream one cell per step. The previous trailing-edge circulation fills the first wake row. At startup, every row contains the circulation of the equilibrium trailing edge. The lift of a panel is

$$
 \rho \Delta y \left[ U (\Gamma_{i,j}-\Gamma_{i-1,j})
  +\Delta x\frac{3\Gamma_{i,j}-4\Gamma_{i,j-1}+\Gamma_{i,j-2}}{2\Delta t} \right]
$$

where $i$ is the chordwise index and the leading upstream value is zero. Apply the first part at the front filament and the second at the ring center. Use the transpose of each point's displacement map with the sign appropriate to upward lift. Solve the resulting force and structural motion together with the average-acceleration Newmark method. The [implementation](../terra/vortex.py) eliminates the current circulation algebraically, keeps a complete wake history and reconstructs the individual panel pressures for saved frames.

For a mode proportional to $\exp(st)$, every wake row contributes a factor $\exp(-sk\Delta t)$. The velocity symbol is $2\tanh(s\Delta t/2)/\Delta t$. The circulation derivative uses the second-order backward difference above. A neutral pole has $\mathrm{Re}(s)=0$. The pole search and time histories therefore include the same time discretization. The stored structural energy check includes applied work and damping, with no claim that the open wake conserves structural energy.

## What the release showed

![Time histories of decay, neutral response and growth with a comparison across panel resolutions](figures/vortex.png)

At 6 × 18 panels, **175.819 m/s** and **66.023 rad/s** are +4.03% and −4.32% from the comparison values. Both meet the targets. The static divergence estimate is 328.82 m/s. At 99% and 101% of the neutral speed the oscillatory branch changes from −0.487 to +0.465 s⁻¹. An amplitude varying as $\exp(\sigma t)$ grows when $\sigma$ is positive.

| Speed (m/s) | Pole rate (s⁻¹) | Pitch fit, 30–80% (s⁻¹) | Pitch fit, 50–100% (s⁻¹) | Late frequency (Hz) |
| ---: | ---: | ---: | ---: | ---: |
| 155 | −6.940 | −6.841 | −6.891 | 11.245 |
| 175.819 | 0 | +0.000005 | −0.000001 | 10.508 |
| 180 | +1.075 | +1.075 | +1.075 | 10.452 |

The three vertical scales in the figure differ. At the lowest speed the signal nearly vanishes. Its late relative fit error reaches 10.2% and other modes decay more slowly. The root and time measurements agree especially closely near and above onset. Over these three calculations the maximum absolute defect in the structural energy balance was below $10^{-14}$ J. The largest equilibrium residual after scaling each coordinate by the inverse square root of its diagonal stiffness was below $4.1\times10^{-15}$.

| Chord × span | Wake in chords | Bending + torsion functions | Neutral speed (m/s) | Angular frequency (rad/s) |
| ---: | ---: | ---: | ---: | ---: |
| 6 × 6 | 15 | 4 + 4 | 171.586 | 66.440 |
| 6 × 12 | 15 | 4 + 4 | 174.624 | 66.151 |
| 6 × 18 | 15 | 4 + 4 | 175.819 | 66.023 |
| 6 × 18 | 30 | 4 + 4 | 175.799 | 66.026 |
| 6 × 18 | 15 | 6 + 6 | 175.819 | 66.022 |
| 12 × 18 | 15 | 4 + 4 | 172.564 | 67.361 |
| 18 × 18 | 15 | 4 + 4 | 171.306 | 67.878 |
| 24 × 18 | 15 | 4 + 4 | 170.635 | 68.153 |
| 18 × 36 | 30 | 6 + 6 | 172.659 | 67.719 |
| 24 × 36 | 30 | 6 + 6 | 172.000 | 67.992 |

Spanwise and chordwise refinements move the speed in opposite directions. Chord refinement also reduces the time step. Removing the reflected half on the 6 × 18 grid gives 176.292 m/s. In the long-span test with reduced frequency 0.37 and a 128-chord wake, the relative Frobenius error of the two-coordinate complex fluid load map falls from 6.68% at eight chord panels to 0.832% at 64. The steady center of pressure at 64 panels is 0.249998 chord. With 32 panels, extending the wake from 128 to 512 chords moves the lift slope from 6.259 to 6.277 per radian, toward $2\pi$.

### Independent search for additional instabilities

The [full transition matrix](../tools/vortex_spectrum.py) retains two frames of bound circulation, surviving wake rows and structural displacement, velocity and acceleration. It assembles the uneliminated boundary and momentum equations, solves for the next frame and diagonalizes the entire one-step map. For eigenvalue $\mu$, the growth rate is $\log|\mu|/\Delta t$. The [spectrum report](studies/vortex-spectrum.json) counts every eigenvalue above +0.000001 s⁻¹, including both members of a complex pair. It also gives the five leading rates with nonnegative angular frequency.

- On the primary Goland grid all 1,842 multipliers were stable at the eight speeds sampled from 40 through 175 m/s. Exactly one conjugate pair was unstable at 176, 180 and 200 m/s. The independently measured rate at 180 m/s is +1.074741 s⁻¹. A separate test checks the full state advance against the time solver.
- On Terra's spring wing, the isolated 8 × 16 grid gives **11.172 m/s**. All 2,824 multipliers were stable at the seven speeds sampled from 3 to 11.17 m/s. One pair was unstable at 11.18, 11.35 and 12 m/s. The measured late pitch rates at 11 and 11.35 m/s were −0.910 and +0.923 s⁻¹.
- The search covers all retained modes at those speeds. It cannot exclude a narrow unstable interval between sample points or modes omitted by the structural projection. On this same spring wing, reflecting the flow at the root shifts the estimate to 10.093 m/s. [Two-dimensional strips](sweep.md) give 8.923 m/s. Keep these distinct from calculations with viscous separation, a finite-thickness surface and a turbulent wake.

To regenerate the figure and check for additional unstable modes, install the `plots` extra, run the study above and use

```sh
python -m tools.vortex_plot runs/finite-wing --out runs/vortex.png
python -m tools.vortex_spectrum --out runs/vortex-spectrum.json
```
