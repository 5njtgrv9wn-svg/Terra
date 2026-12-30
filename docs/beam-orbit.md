# Work on the same three-dimensional cantilever orbit

The [free releases](beam-wing.md) follow different paths as their
aerodynamic loads diverge. Here all three moving walls follow **exactly
the same motion**. Only the fluid evolves freely. Positive work adds
energy to the wing. A positive value here cannot locate a flutter speed.

The [matched outer-grid test](orbit-refinement.md) compares identical displacements on a uniform lattice and with a coarser exterior. Both configurations reverse work sign when the wall grid changes from 16 to 24 cells per chord.

The [neutral reference](neutral-mode.md) comes from a 12 × 24 unsteady
vortex lattice with 20 chords of wake. At 26.9922 m/s and 7.12054 Hz
its bending and torsion work cancel at +14.4571 and −14.4571 μJ per
cycle. Keeping the path fixed and refining to 24 × 48 gives a net
+1.4683 μJ. ASTRA has finite thickness, viscosity, finite boundaries
and a moving wall. The inviscid value is a comparison between models,
with its own grid sensitivity. Neither model supplies measurements of
the forces in the original experiment.

## What the wing receives

![Work in bending and torsion and the net in each period](figures/beam-orbit.png)

The [record](studies/beam-orbit.json) stores the complete configuration,
cycle projections, force spectra, sampled phases and checksums.
Work is in μJ per cycle. The components, signed damping coefficient η
and relative force difference are four-period means. The range shows
the minimum and maximum net work of individual periods. Force difference
measures the distance to the complex vortex load in the compliance norm.

<!-- beam-orbit -->
| Wall | Cells/chord | Bending | Torsion | Net | Net range | η | Force difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Roma | 16 | +15.601 | -7.002 | +8.599 | +5.316 to +11.828 | +3.63% | 32.5% |
| Sharp | 16 | +4.965 | +3.199 | +8.164 | +8.164 to +8.164 | +3.44% | 35.7% |
| Bao 5 | 16 | -7.084 | -3.282 | -10.366 | -14.613 to -5.581 | -4.37% | 43.9% |
<!-- /beam-orbit -->

On the 16/c Roma grid, mean bending work is 1.14 μJ above the reference.
Torsion removes 7.46 μJ less. The net fluctuates by more than a factor of
two between periods 4 and 6, and falls again in period 7. Even after
balancing each period's work, 25–30% of the applied force remains
unbalanced in the compliance norm. The strongest lift peak is at the
imposed frequency, while the RMS force left after fitting the first
harmonic and mean rises from 4.9% of the varying force in period 4 to
86.8% in period 7. These four samples do not describe a settled
periodic fluid state.

The sharp wall gives a similar mean **net** work at 16/c, but even
the sign of the torsional work changes. Fewer than 0.0002 μJ separate
the largest and smallest net values. Just 0.15% of the varying load
remains after removing the fundamental. The motion changes interpolation
distances along lattice links without covering or uncovering a single
site in any scored period. The residual force after balancing work
still reaches 56%. A stable periodic signal does not establish the
correct spatial distribution of fluid loads.

Bao 5 removes energy in both bending and torsion on the same trajectory.
The first harmonic and mean leave 80–98% of the varying force unexplained.
This wall gives negative net work in every scored period, while Roma and
sharp give positive work throughout. The differences exceed the change
under vortex-grid refinement. The sign conflict precludes an inference
about physical stability from these three runs. The [directional load
audit](orbit-forces.md) projects the saved x, y and z reactions and
quantifies the work missed between snapshots. An [extended check](orbit-dense.md)
records each load direction at every step over 12 scored cycles.
The [grid position check](orbit-registration.md) repeats the trajectory
on shifted lattices and compares reflected lift and drag.

## The prescribed motion

Use the dimensions, mass and stiffness of the [aft-mass beam](molyneux.md)
and the same NACA 0012 surrogate as the [ASTRA cantilever](beam-wing.md).
Prescribe all four bending and four torsion coordinates. The complex
mode $q$ is scaled to a peak tip twist of 0.05°. With the positive time
convention, the real path is $x(t)=\Re(q e^{i\omega t})$. Its tip
elastic axis moves about 125 μm from rest at the extreme of bending.
The tip and the interior sections have their own phases. Velocities and
accelerations use analytic derivatives of the path.

Start the fluid at rest and ramp the stream over 0.04 s. There is no
gust. Keep the wing fixed during period 1. During period 2 multiply
the motion by $s^3(10-15s+6s^2)$ for $0\le s\le 1$ and differentiate
the product. Period 3 is a full-amplitude lead-in. Compare periods
4–7 separately. The [driver](../tools/beam_orbit.py) adjusts the
lattice speed slightly around 0.06 to fit an integer number of steps
per period. The 16/c and 24/c clocks have 3,316 and 4,975 steps per
period. Time and spatial resolution therefore change together.

For the two diffuse walls, add $M_{\rm displaced}\ddot x$ to the
recorded generalized fluid force. This removes the inertia of fluid
occupying the nominal solid. The correction has exactly zero net work
over a full harmonic cycle, though it can shift the split between
bending and torsion. The sharp model excludes the interior fluid.
Keep the same [endpoint convention](coupling.md#sharp-exterior-wall) on all three walls.

## Work and force are separate tests

For $n$ steps per period let $\theta=2\pi/n$ and let $f_j$ be the
exterior force at step $j$. Use $\bar f_j=(f_j+f_{j+1})/2$ and both
endpoint forces of each cycle. Define the force phasor for this
quadrature by

$$
F=\frac{2}{n\cos(\theta/2)}
\sum_{j=0}^{n-1} \bar f_j e^{-i(j+1/2)\theta}.
$$

The [audit](../tools/beam_orbit_audit.py) checks every component of

$$
W=\sum_j (x_{j+1}-x_j)^T \bar f_j
=\tfrac{n}{2}\sin\theta\,\Im(q^H F).
$$

The equality holds even if the fluid state has changed over the
period. The displacement is periodic by construction. A harmonic
projection isolates the work at the imposed frequency, while
unsteady loads at other frequencies can still be large. The saved
traces are for display. The sums use every accepted step.

A hypothetical damper $C=2\eta\omega M$ with the dry mass $M$ would
absorb the measured work on this orbit if

$$
\eta = \frac{\Im(q^H F)}{2\omega^2 q^H M q}.
$$

A negative value would require an energy source. This coefficient
depends on the imposed motion and is **not a measured free decay rate**.
Even with that damper, examine the vector $F-(K-\omega^2 M+i\omega C)q$.
Force errors use $\|f\|_{K^{-1}}=\sqrt{f^H K^{-1} f}$. The table uses
$\|F-F_{\rm vortex}\|_{K^{-1}}/\|F_{\rm vortex}\|_{K^{-1}}$. The
archive also gives the residual after balancing work, divided by
$\|F\|_{K^{-1}}$. The prescribed path uses analytic acceleration.
The vortex solve uses its own [discrete derivative](neutral-mode.md#check-motion-load-and-work-together).

## Reproduce the comparison

Build [ASTRA](../README.md#add-astra-for-physical-time-flow) and
install the plotting extra. Time the 120-step pilots first. Use
`elapsed_s` in each pilot's `status.json` times the full step count
divided by 120 for a rough cost. A stationary pilot may understate
the cost of a moving wall.

```sh
for level in 16 24
do
    for wall in roma sharp bao5
    do
        python -m tools.beam_orbit --wall "$wall" --level "$level" \
            --pilot --out "runs/pilot-orbit-$wall-$level"
    done
done
```

```sh
set --
for level in 16 24
do
    for wall in roma sharp bao5
    do
        dest="runs/orbit-$wall-$level"
        python -m tools.beam_orbit --wall "$wall" --level "$level" --out "$dest"
        set -- "$@" "$dest"
    done
done
python -m tools.beam_orbit_audit "$@" --out runs/beam-orbit.json
python -m tools.beam_orbit_plot runs/beam-orbit.json --plot runs/beam-orbit.png
python -m pytest -q tests/test_beam_orbit.py tests/test_beam_orbit_plot.py
```

Use a single build for a study. The audit checks the source and
native library hashes, reference mode, motion, transfer of power,
work, stored resultants and generalized forces. The plotting command
requires matched nominal clocks, amplitudes and grid positions. Keep
shifted grids and changes of amplitude in separate audits.
