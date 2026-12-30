# A clamped blade normal to a 3-D stream

The question is whether the same instantaneous loads that bend a thin plate also give the right drag and free-end position after the flow and the structure settle. This benchmark resolves a finite span, both sides, both end caps and two free side edges. It uses the [tight physical-time controller](coupling.md) throughout the motion. The published comparison is **equilibrium only**. A startup oscillation here cannot establish a flutter speed.

## How to reproduce

Build the [ASTRA physical-time solver with sharp walls](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/SURFACE.md), put its `les` folder on `PYTHONPATH` and run these commands from Terra. The dry comparison and estimate work without ASTRA.

```sh
python -m tools.blade_dry --solid
terra estimate cases/blade-switch.json
terra run cases/blade-switch.json --out runs/blade-example
terra view runs/blade-example --out runs/blade.html
```

The example opts into a [guarded retry](#what-happens-at-a-link-switch) after a repeated switch in wall intersections. The [original case](../cases/blade.json) keeps the default endpoint rule throughout and reproduces a convergence failure on the tested grid. Both inputs use a smaller box than the reference to keep the pilot affordable. In the [viewer](viewer.md), use **Bending energy** for structural load concentration and the pressure or speed slice to inspect flow around the deflected shape.

The 97 × 64 × 88 lattice needs 177 MB before structural arrays, wall state, Python and snapshots. One step is 312.5 µs. A half-cosine inflow reaches its target speed after 1,000 steps. The requested 12,000 steps total 3.75 seconds, or 60 width transits including the ramp. An explicit `threads` value controls ASTRA. Inspect a short pilot before a long job. A shorter run can use the same ramp even if it ends before full speed.

To repeat the controlled comparisons, start with the run above, then perform the following runs sequentially. The [audit](../tools/blade_audit.py) uses the signed SI observations and saved structural states. It requires no flow library. The [figure generator](../tools/blade_plot.py) requires Terra’s `plots` extra. Both tools accept a single completed benchmark as well.

```sh
terra run cases/blade-switch-plate.json --out runs/blade-plate
terra run cases/blade-switch-fine.json --out runs/blade-fine
terra run cases/blade-switch-offset.json --out runs/blade-offset
terra run cases/blade-switch-reference.json --out runs/blade-larger
python -m tools.blade_audit runs/blade-example runs/blade-plate runs/blade-fine \
    runs/blade-offset runs/blade-larger --out runs/blade-results.json
python -m tools.blade_plot runs/blade-example runs/blade-plate runs/blade-fine \
    runs/blade-offset runs/blade-larger --out runs/blade.png
```

## Equilibrium comparison at $Re_b=100$

The [archived study](studies/blade.json) contains the full inputs, solver and history hashes, signed sensor readings at six times, both comparison windows, retry summaries and independent checks on each saved frame. The inflow ramps over the first five width transits. Compare the mean of all accepted steps in $50<tU/b\le 60$ with [Tian et al., Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC3884079/). The paper gives no transient trace for this condition. **The larger-box case remains unsettled.**

All five runs share the same structural, coupling and ASTRA source hashes. The coupling module has since added an optional predictor for pressurized wings. This blade keeps the original constant-acceleration predictor. Rebuilt native binaries and updated source files can have different hashes. A nearly grazing edge makes exact trial counts especially sensitive to floating-point differences.

![Drag and signed tip histories with final blade shapes and the reference equilibrium](figures/blade.png)

| Case | $C_D$ | Drag, mN | $u_x$, mm | $u_z$, mm | Drag error | Downstream error | Drop error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tian, Table 4 | 1.0200 | 6.528 | +23.400 | −6.700 | — | — | — |
| [Beam, 8](../cases/blade-switch.json) | 1.1778 | 7.538 | +26.451 | −8.800 | +15.5% | +13.0% | +31.3% |
| [Plate, 8](../cases/blade-switch-plate.json) | 1.2403 | 7.938 | +24.606 | −7.508 | +21.6% | +5.2% | +12.1% |
| [Beam, 12](../cases/blade-switch-fine.json) | 1.1446 | 7.326 | +26.157 | −8.585 | +12.2% | +11.8% | +28.1% |
| [Beam, 8, shifted](../cases/blade-switch-offset.json) | 1.1704 | 7.490 | +26.030 | −8.476 | +14.7% | +11.2% | +26.5% |
| [Beam, 8, larger box, drifting](../cases/blade-switch-reference.json) | 1.1141 | 7.130 | +25.927 | −8.430 | +9.2% | +10.8% | +25.8% |

A positive drop error means too much downward travel. The plate and beam cases use the **same** material. Only the flexural stiffness assumption changes. Stiffening the strip by 19.05% reduces the displacement errors and increases the drag error. Raising the resolution from 8 to 12 intervals per width with the beam stiffness also reduces the physical step from 312.5 to 208.3 µs. Both runs have the same duration, ramp and strip discretization. This compares joint space and time refinement. A separate time refinement would be needed to isolate time integration.

### Window drift and grid placement

| Case | Largest window drift | $C_D$ range, peak to peak | Retried steps | Second choices | Max mismatch, $\Delta x$ | Final steps near a plane |
|---|---:|---:|---:|---:|---:|---:|
| Beam, 8 | 0.486% | 0.1014 | 1,158 / 12,000 | 23 | 0.000999 | 100% |
| Plate, 8 | 0.643% | 0.0717 | 555 / 12,000 | 0 | 0.000940 | 100% |
| Beam, 12 | 0.436% | 0.0545 | 2,210 / 18,000 | 0 | 0.000635 | 100% |
| Beam, 8, shifted | 0.712% | 0.1246 | 174 / 12,000 | 0 | 0.000935 | 100% |
| Beam, 8, larger box | 1.177% | 0.0463 | 892 / 12,000 | 0 | 0.000197 | 0% |

The final column measures how often the **structural** upstream free edge is within $0.001\Delta x$ of its nearest horizontal grid plane in the final window. It includes both endpoint and retry steps. The discrepancy column separately bounds the distance from the structural wall to the submitted geometry. An edge can coincide with a grid plane while the structural and submitted walls agree to roundoff.

For the original small-box beam and plate stiffness, the upper upstream edge aligns with $z=13.5\Delta x$ and $14.5\Delta x$, respectively. For the refined beam it remains near $20.5\Delta x$. In the final plate window all 466 unambiguous crossings with unchanged occupancy, excluding retries, changed the number of directed links by 48. The mean signed jump was 0.0245 in $C_D$. For the refined beam, all 652 qualifying crossings changed the count by 72 with a mean signed jump of 0.0301. The [crossing check](#what-happens-at-a-link-switch) explains this number.

**Grid placement.** Moving only the lattice upwards by $0.25\Delta x$ (0.3125 mm) shifts the late mean height of this edge by 0.3123 mm. The structural edge now stays near $13.75\Delta x$. The free-face centre rises by 0.3245 mm because the corner’s height also depends on rotation. The change in drop from shifting the grid exceeds the 0.2154 mm change obtained by increasing resolution to 12. This is evidence that a grazing edge can settle at a grid-dependent position. Even a run with relatively few rejected iterations can show this effect.

**Domain size.** Extending the eight-cell beam case to the published box dimensions reduces the initial frontal blockage from 5.68% to 1.84%. The mean drag falls by 5.41% relative to the smaller box. The free end moves 0.524 mm less downstream and drops 0.370 mm less. The upstream corner averages $z=13.787\Delta x$ and stays outside the $0.001\Delta x$ band in the final window. The larger domain also moves both streamwise boundaries and separates periodic images of the blade. This difference includes all of those effects. It cannot be assigned to blockage alone.

The larger domain **fails the 1% drift check**. From $tU/b=50$ to 60 the free end moves from $(26.028,-8.509)$ to $(25.452,-8.071)$ mm in signed $(u_x,u_z)$ displacement. The final window contains 192 covers or exposures. The two mean drops differ by 1.177% of the target while the drag averages change by only 0.242%. A longer observation would be needed to assess equilibrium.

**Ramp and final window.** An independent check of the signed pressure on the saved near-centre cut gives $(\rho-\rho_f)/\rho_f=p/(\rho_f c_\ell^2)$ with $c_\ell=\Delta x/(\sqrt{3}\,\Delta t)$. For the small-box eight-cell beam at $tU/b=4$ the entire fluid cut is compressed, from +4.14% to +5.81%. The maximum absolute departure on the final-window cuts is 0.38%. On the larger-box cut the corresponding maximum departure reaches 7.13% during the ramp and falls to 0.35% in the final window. The initial overshoot includes an inlet and acoustic transient. The archived `ramp_slice` and `late_slice` records separate these times. Their signed extrema and spatial mean refer to the sampled cut at the step of largest absolute density departure in each interval.

**Interpretation.** All four small-box cases satisfy the 1% drift check and overpredict all three equilibrium quantities. Among these, even the lowest drag differs by 12.2%. The larger box is an unsettled sensitivity run. The [independent checks](#independent-checks-on-a-saved-run) covered 305 frames and 66,000 accepted steps. The largest virtual work residual was $1.02\times10^{-14}$ N m. Each accumulated energy defect stayed below $2.1\times10^{-6}$ of that run’s peak structural energy. These checks support the discrete force transfer and structural balance. The external comparison still shows sensitivity to box size, structural idealization and near-edge resolution. The next useful comparisons would separate time refinement from spatial refinement and repeat the grid shift at finer resolution in the larger box.

## Reference inputs and observations

[Tian, Dai, Luo, Doyle and Rousseau (2014), §4.6, Figs. 11–13 and Tables 3–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC3884079/) specify the geometry and dimensionless properties. Their flow uses a sharp immersed boundary with a stretched grid, and their structural method includes finite-strain elasticity. The primary comparison here is to their numerical solution.

Place the undeformed centroid at the origin, clamp the full bottom cross-section, and send a uniform stream in $+x$. The length $L=5b$ is vertical along $z$, the width $b$ along $y$, and the thickness $h=0.2b$ along $x$. The reference dimension for Reynolds number is **width**. The SI values below are a choice of scale preserving the paper’s ratios.

| Quantity | Value |
|---|---:|
| $b,\ h,\ L$ | 10, 2, 50 mm |
| Speed $U$, fluid density $\rho_f$ | 0.16 m/s, 1000 kg/m³ |
| $Re_b=Ub/\nu_f$ | 100 in the default case |
| $\nu_f$ | $1.6\times10^{-5}$ m²/s at $Re_b=100$ |
| $E/(\rho_f U^2)$, Poisson ratio | 19054.9, 0.4 |
| Young modulus, dry density | 487805.44 Pa, 678 kg/m³ |
| Dry mass | 0.678 g |
| Force for unit drag coefficient | 6.4 mN |

Evaluate $C_D=F_x/(0.5\rho_f U^2 bL)$ using the total hydrodynamic reaction on the blade. The material centre of the free face starts at $(0,0,L/2)$. Its downstream movement is $D_x=u_x$ and the positive drop is $D_z=-u_z$. For the primary row the equivalent observations are a **6.528 mN drag, +23.4 mm downstream and −6.7 mm vertical displacement**.

The following dimensional targets convert the observations in Tian’s Tables 3 and 4 using this scale. Extra digits in the converted drag do not imply higher precision than the published two-decimal coefficients.

| $Re_b$ | Net buoyancy | $\nu_f$, mm²/s | Drag, mN | $u_x$, mm | $u_z$, mm |
|---:|---|---:|---:|---:|---:|
| 100 | off | 16 | 6.528 | +23.4 | −6.7 |
| 400 | off | 4 | 6.016 | +23.4 | −6.8 |
| 800 | off | 2 | 6.016 | +23.9 | −7.1 |
| 1200 | off | 4/3 | 5.952 | +24.1 | −7.3 |
| 1600 | off | 1 | 6.016 | +24.5 | −7.5 |
| 1600 | on | 1 | 6.592 | +21.2 | −5.4 |

The inputs for the [reference series](https://doi.org/10.1016/j.jcp.2013.10.047) change viscosity at fixed dimensionless stiffness and density ratio. Select a listed `reynolds` value. The optional `buoyant=true` selects only the $Re_b=1600$ water condition in Table 3. It adds $(\rho_f-\rho_s)gh/(\rho_f U^2)=0.2465$, equivalent to a net upward load of 3.1552 mN here, integrated with composite Simpson weights along the strip and shared equally between the four corners at each station. ASTRA supplies dynamic reactions without hydrostatic weight. Apply the net load once. A tensile load parallel to the straight blade does zero bending work initially and has a restoring effect on the curved blade. The data audit and figure here focus on the unbuoyed $Re_b=100$ case.

At this water condition, [Dorschner, Chikatamarla and Karlin, Table III](https://arxiv.org/pdf/1710.02375#page=9) give 1.13, 2.14, 0.55 using the same quantities. Their $Re_L=8000$ uses the longer dimension. Tian reports experimental values 1.15, 2.14, 0.59. The [original flume experiment by Luhar and Nepf, Table 1 and Fig. 4](https://doi.org/10.4319/lo.2011.56.6.2003) used foam with nominal thickness $1.9\pm0.1$ mm, modulus $500\pm60$ kPa and density difference $330\pm50$ kg/m³. Its 10% load-cell accuracy describes the drag only. Thickness enters flexural stiffness cubically. Keep the water test, measured specimen and unbuoyed numerical series separate.

## Structure and interface

The [reduced model](../terra/blade_beam.py) is an inextensible planar Kirchhoff beam. Cross-sections remain rigid and perpendicular to the centreline at finite rotation. Cross-sectional warping, lateral deflection, torsion, shear deformation, extension and material damping are absent. The fluid still sees a closed 3-D shape of thickness $h$.

Let $\xi=s/L$ be the material coordinate from the clamp. Use $p_j(\xi)=\sqrt{2j+1}P_j(2\xi-1)$ with Legendre polynomials $P_j$ and $A_j(\xi)=\int_0^\xi p_j(\eta)\,d\eta$. Set

$$
\theta=Aq,\quad \kappa=pq/L,\quad
t=(\sin\theta,0,\cos\theta),\quad n=(\cos\theta,0,-\sin\theta).
$$

For thickness coordinate $a$ and width coordinate $y$ the exact kinematic assumption is

$$
r(\xi,a,y)=r_0+L\int_0^\xi t(\eta)d\eta + a n(\xi)+y\,e_y,\qquad r_0=(0,0,-L/2).
$$

All allowed motions satisfy the clamp. The first coefficient is the angle at the free end in radians. At each trial, evaluate the tangent and its first two time derivatives at $\max(24,4\,\text{order})$ Gauss sites. Integrate the polynomial interpolants to mass points and wall stations. This captures the normal and centripetal acceleration terms. The force contribution from each spatial nodal load $F_i$ is

$$
Q_j=\sum_i F_i\cdot
\left[L\int_0^{\xi_i}n(\eta)A_j(\eta)d\eta-a_i t(\xi_i) A_j(\xi_i)\right].
$$

Thus vertical and streamwise forces both enter at the current orientation. The offset term accounts for surface couples. Lateral forces are recorded and do no work in the admissible motion space.

For $r_c=r(\xi,0,0)$, $I=bh^3/12$, the kinetic and elastic energies are

$$
T=\frac12\int_0^L(\rho_s bh|\dot r_c|^2+\rho_s I\dot\theta^2)\,ds,
\qquad V=\frac12\int_0^L D\kappa^2\,ds=\frac{D}{2L}q^\mathsf{T}q .
$$

Use `bending="beam"` for $D=EI$ or `"plate"` for the cylindrical plate stiffness $D=EI/(1-\nu_s^2)$. The latter suppresses anticlastic curvature and is 19.05% stiffer. A strip with two free edges can develop transverse curvature away from the root. Neither idealization captures its spatial variation. Keep the two results separate.

The implicit endpoint [Newmark](finite-dynamics.md) trial solves the projected balance of inertia, elasticity and external loads by Newton iteration. Its tangent differentiates the inertia and load projection at fixed spatial forces. The [same-step coupling](coupling.md) reevaluates fluid loads on every interface iterate. Displacement, velocity and successive wall reactions must meet the tolerances before commit. A failed step rolls back the fluid and leaves the structural state unchanged. The surface check rejects folded sections or an overhang in the vertical projection.

Two triangles per quad connect four corners at each station. The [sharp transfer](../terra/sharp.py) returns integrated nodal forces in newtons. The strip uses its full dry mass because there is no active interior fluid. The beam motion is a continuous field, while the wall chords incur a separate geometry error. Vary `segments` independently of the number of angle functions `order`.

## What happens at a link switch

With `geometry="endpoint"`, each trial recomputes the wall intersections at the current displacement. This is the default. The [exact endpoint case](../cases/blade.json) is a **failure reproducer** on the tested lattice. Step 1,608 failed at $tU/b=8.04$ after 80 trials. Only steps 1–1,607 were accepted. Replaying with extra diagnostics gave the same accepted history. The number of solid sites remained at 504 with zero newly covered or uncovered sites throughout that step. The number of intersected links alternated 47 times between 4,430 and 4,434. Trials 76 and 77 differed by 2.77 nm in position and 49.2 µN in maximum nodal force component. Freezing the occupancy mask alone would not stop this switch.

The optional `geometry="predict-on-switch"` attempts the same endpoint problem first. It can retry only after that solve fails the interface convergence check and the coupled solver rolls back. At least two changes of the tuple (solid sites, covered sites, uncovered sites, links, fallback links) are required over the last 12 trials. Any other convergence failure propagates. The first retry uses a single predicted geometry for sharp intersections,
$$
x_{n+1}^{p}=x_n+\Delta t\,v_n+\tfrac12\Delta t^2 a_n.
$$
The prediction has a local $O(\Delta t^3)$ error for smooth trajectories. At a link switch smoothness is uncertain. Keep this geometry fixed on that step while iterating the wall velocity and reaction together under the original tolerances. The structure still uses the current shape in its nonlinear virtual-work calculation. The nodal velocity and load maps are unchanged, so their discrete power identity holds. The location of the fluid reaction can differ from the final structural position. This is a local geometric approximation. There is no general accuracy guarantee from the Taylor expansion alone.

Before commit, a guard rejects a converged retry if the maximum absolute component difference between the final structural wall and the fixed surface exceeds $10^{-3}\Delta x$. Intermediate iterates can have larger differences. A rejection rolls back the **entire** step again. There is one further choice of fixed surface if it differs from the Taylor prediction. Take the submitted geometry with the smallest absolute displacement residual over the last 12 exact endpoint trials. Its branch was already evaluated. The same tests must pass, including the precommit guard. Any unresolved step stops the computation. Return to full endpoint iterations at the next step.

The history separates `predicted_geometry` (either retry), `refrozen_geometry` (the second choice), `discarded_trials`, `rejected_gap_dx` and `geometry_error_dx`. Each `retry-*.json` holds the rejected exact residuals, trial diagnostics, candidate selection and the status of each completed retry. A terminal convergence failure writes `failed-wall.json` for the last failed iteration history. The maximum accepted residual excludes rejected attempts. Total trial counts include them.

A 1,800-step pilot with the retry enabled reproduced all the original history columns through step 1,607 and all 80 rejected trial wall records at step 1,608. That step converged in five additional trials with a maximum position difference of $1.384\times10^{-5}\Delta x$ (17.30 nm) and a coupling power difference of $3.25\times10^{-12}$ W. Steps 1,609–1,800 all converged under the original endpoint rule. [Tests of the retry, motion order and work](../tests/test_blade_switch.py) include a double rejection and a case where only the second retry succeeds.

At step 3,520 of the eight-cell beam in the smaller box, the Taylor geometry missed by $0.001483\Delta x$. The guard rejected that solution after eight additional iterations. Reusing trial 70’s submitted surface reduced the final difference to $0.000456\Delta x$ (0.570 µm) after six more iterations. Its worst tolerance ratio was 0.571. The coupling power difference was −2.98 pW. This bounds the accepted positional mismatch and checks the transfer work. It cannot bound the drag discontinuity.

The upstream free corner is particularly sensitive when it grazes a lattice plane. Its height is

$$
z_{\rm edge}=L/2+u_z+(h/2)\sin\theta(1).
$$

Near step 3,520 it passes through $z=13.5\Delta x$. A thin sliver intercepting the horizontal lines in one plane can change a pair of directed links in each of three directions ($x$, $x+y$, $x-y$), repeated across the $N$ sites along the width. That gives **48 directed links at $N=8$**, even with unchanged fluid occupancy. There can be additional simultaneous crossings at other edges.

To check the signature independently, take consecutive exact-geometry endpoints after the ramp with unchanged site occupancy. Require the computed corner to cross the same nearest horizontal plane by more than the positional uncertainty on each side. Count how often the higher edge has $6N$ more links. Measure the signed drag difference between those two steps. This tests the predicted count and the associated force jump. It does not track individual links.

In the eight-cell beam case, **all 38** qualifying crossings had the predicted count change, with a mean $C_D$ increase of 0.0715 on the higher side. At steps 11,760 and 11,761, the edge went from 1.15 nm below the plane to 2.09 nm above it. The count rose from 4,370 to 4,418 and $C_D$ rose from 1.1734 to 1.2398. Both steps used converged endpoint geometry. A discrete change in which links reach the blade is possible even at a very small coupling residual.

For context, [Griffith and Leontini](https://doi.org/10.1016/j.jfluidstructs.2017.04.008) studied how numerical force oscillations feed back into cylinder vibrations. An [analysis of lattice momentum exchange](https://doi.org/10.1016/j.camwa.2025.01.029) separates sensitivity to wall distance from effects of refilling newly exposed sites. The present edge diagnostic is specific to the closed blade and ASTRA’s directed links. It excludes any switch that simultaneously covers or uncovers a site. These observations do not justify interpreting narrow drag peaks as physical forcing modes.

### What the covered-site count measures

Counting excluded lattice sites and multiplying by $\Delta x^3$ gives **62.5%** of the resting volume on the eight-cell grid and **125%** on the twelve-cell grid. At these resolutions a thickness of $1.6\Delta x$ or $2.4\Delta x$ includes one or three layers of sites. This count enters the active-site bookkeeping. The [ASTRA wall treatment](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/SURFACE.md#refill-mass-and-momentum) also uses the actual volume enclosed by the submitted triangles.

For an independent check, trace the polygon in the $x,z$ plane around each side of the deformed blade. The two outlines must coincide. Multiply the signed polygon area by $b$ to obtain the structural mesh volume. Compare that number to ASTRA's submitted volume on every saved frame. For $n_v$ outline vertices, perimeter $P$ and accepted maximum component mismatch $e$ in metres, the absolute difference is bounded up to roundoff by
$$
b(\sqrt{2}\,eP+n_v e^2).
$$
This follows by expanding the polygon area determinants with each vertex displaced by at most $\sqrt{2}\,e$. The [circular bend test](../tests/test_blade_audit.py) checks the implementation against the exact chordal volume $bhL\sin(\theta/m)/(\theta/m)$ for $m$ equal segments and total turning angle $\theta$.

Also trace horizontal rays in $x$ through the structural polygon at each lattice height. Compare the odd or even number of intersections with each saved exclusion mask. ASTRA builds its mask by winding along $z$. The two tests can disagree for a site near a surface if the submitted and structural shapes differ. The audit counts discrepancies and rejects any site farther than $\sqrt{2}\,e+10^{-8}\Delta x$ from the structural outline. The additional tolerance covers ASTRA’s shift for breaking exact ties. Extruding the cut mask across the width checks the count over all three dimensions. **All 4,131,652 sampled sites** in the five runs agree without invoking this distance tolerance.

In the two small-box beam runs without offsets the submitted volume always stays within 0.018% of $bhL$. The largest difference from the independently reconstructed volume on their saved frames is $6.25\times10^{-15}$ m³. Both final windows have **zero** newly covered or uncovered sites. Both still show drag jumps and wall mass corrections. At eight and twelve intervals per width the sums of the absolute corrections over the final 0.625 s were 94.7 and 194.5 mg, respectively. To give a scale, the freestream would advect 50 g through the undeformed frontal area during this interval.

On every step `wall_audit` checks that the change of occupied count equals covers minus exposures and that the correction cancels the reported provisional wall imbalance. These are internal checks on wall bookkeeping. They cannot establish a local mass balance near an edge or account for fluxes through open boundaries. A small correction or a nearly constant mesh volume alone gives no bound on force error.

## Dry verification

[The dry study](../tools/blade_dry.py) uses a uniform dead body force in $+x$ totalling **6.4 mN**. No flow is involved. It was chosen as one unit of reference force before comparing fluid results. The independent continuum check solves
$$
\theta''(\xi)=-\frac{F L^2}{D}(1-\xi)\cos\theta,\qquad
\theta(0)=0,\qquad \theta'(1)=0,
$$
together with the centreline equations, using SciPy’s boundary-value solver. The Euler–Bernoulli first frequency without rotary inertia is $1.875104^2\sqrt{EI/(mL^3)}/(2\pi)=3.46640$ Hz. Here $m$ is total dry mass.

| Model | Downstream, mm | Drop, mm | First dry Hz |
|---|---:|---:|---:|
| Continuum elastica with $D=EI$ | 24.537178 | 7.492981 | — |
| Beam, 4 angle coefficients and 40 segments | 24.537146 | 7.493034 | 3.46533 |
| Beam, 6 and 40 | 24.537174 | 7.492979 | 3.46533 |
| Beam, 8 and 80 | 24.537178 | 7.492981 | 3.46533 |
| Plate stiffness, 6 and 40 | 21.768319 | 5.780555 | 3.78098 |
| Compatible StVK, 2 × 4 × 40 | 19.634373 | 4.676053 | 4.04667 |
| Compatible StVK, 2 × 6 × 80 | 21.403107 | 5.623144 | 3.81718 |
| Compatible StVK, 4 × 8 × 120 | 22.965195 | 6.531305 | 3.63291 |

Release the beam from its first dry eigenvector scaled to a tip angle of $10^{-4}$ rad with zero velocity. The linear solution reaches zero angle at a quarter period. The full rotational model at 32, 64 and 128 steps per period retained respectively 0.005018, 0.001260 and 0.000315 of the original angle there. The nearly fourfold reductions upon halving the time step agree with second-order time integration. The largest relative change in total mechanical energy at that station was $8\times10^{-12}$.

The plate coefficient alone reduces the predicted downstream displacement by about 11%. The last three rows use [Terra’s 3-D St Venant–Kirchhoff Hex8 solver](finite.md) in thickness, width, length order. All translations at the clamp are fixed. The consistent mass matrix distributes the constant body force. The planar solution supplies a starting guess only. All three-dimensional free degrees of freedom enter the final equations. The maximum ratio of residual norm on free components to total applied force-vector norm was below $2\times10^{-9}$.

The compatible bricks still change appreciably on refinement. Coarse bending meshes can be too stiff due to parasitic shear. This is evidence of model and discretization sensitivity, so the table establishes no continuum 3-D reference. The [tests](../tests/test_blade.py) also check exact circular bending under an end couple, power transfer on a deformed shape, the nonlinear Jacobian and acceleration terms.

## Fluid, cost and interpretation

Both boxes have a velocity inlet, a radiation outlet and periodic transverse directions. Use recursive D3Q19 collision without eddy viscosity. At $N$ cells per width set $\Delta x=b/N$ and $\Delta t=u_\ell\Delta x/U$. The default $u_\ell=0.04$ corresponds to freestream lattice Mach 0.0693. Lowering it changes the step, relaxation time and artificial sound speed together. Scale `ramp_steps` and `steps` in proportion to $N/u_\ell$ to keep the physical experiment the same.

| `box` | Extents in widths $x,y,z$ | Frontal blockage | $N$ | Sites | Native grid |
|---|---|---:|---:|---:|---:|
| `small` | $[-3,9],[-4,4],[-5.5,5.5]$ | 5.68% | 8 | 546,304 | 177 MB |
| `reference` | $[-5,16],[-8,8],[-8.5,8.5]$ | 1.84% | 8 | 2,941,952 | 954 MB |
| `small` | as above | 5.68% | 12 | 1,837,440 | 596 MB |

The nominal inlet and outlet include their endpoint sites. The two transverse lattice origins sit half a cell inside the box. `offset_dx` gives optional grid shifts in $x,y,z$ up to a half-cell in each direction. The plate stays fixed in reference coordinates when shifting the lattice. Varying the offset can expose changes due to the initially occupied sites.

On one low-priority Apple Silicon worker, the small eight-cell runs took about 12–13 minutes each. The refined beam took 74 minutes and the larger box 88 minutes. These are elapsed times under varying contention. The runs occupied about 436 MiB together, including the full retry records. Allow for case-dependent retries when estimating both runtime and storage.

Tian et al. give minimum pitches $0.020b$, $0.022b$, $0.022b$ on a stretched $200\times160\times190$ grid. A uniform $N=50$ lattice with the reference extents would consume about 232 GB before overhead. The default thickness is only 1.6 lattice spacings. Inspect changes to fluid-site occupancy, force spikes, grid resolution and the domain size independently. The published box dimensions alone do not fix its far-boundary treatment.

### Files and decision criteria

- `history.csv` has a row for every accepted endpoint with signed displacements, integrated forces and moments, motion and force residuals, wall occupancy and mass corrections. `root_bending_Nm` is the elastic moment $D\kappa(0)$ and `fluid_moment_y_Nm` is the fluid moment about the root in the current geometry. Inertia and buoyancy can make these moments differ.
- `work_J` is the incremental trapezoidal work of all endpoint loads against the actual nodal displacement change, including the separately reported `buoyancy_work_J`. `energy_error_J` accumulates the change of kinetic and bending energies minus work. Endpoint forcing, nonlinear time integration, the force quadrature and finite coupling tolerances can leave a defect. The fluid wall-work diagnostic `ib_body_J` instead uses the endpoint velocity.
- `fields.npz` stores reference nodes, segment connectivity, rotation coefficients, displacement, velocity, acceleration, total force, body force, station curvature and integrated segment energies. The near-midwidth $x,z$ cut includes pressure, velocity and the mask of excluded solid sites. Use `metadata.json` for the lattice origin, pitch and actual cut coordinate. `last.vtu` contains these structural kinematics and segment energies. Its hexahedra visualize the strip geometry. They contain no reconstructed 3-D stresses.
- `summary.json` reports the largest sampled exterior Mach and density departure over the **snapshot steps only**, plus extrema of the coupling metrics and accumulated wall statistics over all steps. The comparison requires two complete post-ramp windows of ten width transits each. It returns both means, the final peak-to-peak ranges and signed relative errors. The flag `adjacent_means_stable` requires a difference of less than 1% of each published target between windows. A drifting solution needs longer observation. Stable means can coexist with systematic bias or unresolved oscillations. Assess time, domain and grid sensitivity separately.

### Independent checks on a saved run

The [audit](../tools/blade_audit.py) reads the raw files and never calls the beam, coupling or fluid solver. It checks domain size, origin, solver options and the half-cosine inlet speed history against each case. Its reconstruction uses separate polynomial primitives and integrates the current tangent and velocity along each segment with 12 Gauss points. A polynomial antiderivative of squared curvature gives the bending energy of every cell and each quarter of the span.

For each frame, the audit independently evaluates the virtual work balance for **each angle coordinate**. It integrates centreline accelerations and virtual translations from the clamp to a point with 32 Gauss sites. An outer 48-point rule through the length gives inertia forces and kinetic energy, including section rotation. Applied virtual work uses the full nodal forces at their current thickness offsets. Each generalized residual, including the elastic contribution $Dq_j/L$, must be within $2\times10^{-14}$ N m. These checks can expose incorrect indices, signs, scaling, force transfer and postprocessing. They share the assumed kinematics and are separate from the external comparison.

For each saved frame, check the resultant of the applied forces, the moment about the root and the endpoint work identity

$$
\sum_i F_i\cdot v_i =
\frac{W_{\mathrm{IB,body}}}{\Delta t}
+ \sum_i F_i\cdot(v_i-v_i^{\mathrm{sent}}).
$$

The last term is `coupling_power_gap_W`. A nonzero value is expected at a finite stopping tolerance. The audit also reconstructs cumulative structural work balance on **every** accepted step. On the saved final-window cuts, pressure and speed give independent lower bounds on the snapshot maxima of fractional density departure and lattice Mach number. These sites cover only one plane. Late maxima on a plane can miss the larger values occurring elsewhere or during startup.

The [audit tests](../tests/test_blade_audit.py) deliberately reverse a power residual and perturb a signed displacement. Other checks use an end couple with uniform curvature and the small-deflection end-force solution in which the clamped half stores seven eighths of the bending energy.

For the eight-cell beam in the smaller box, the check covered 61 frames and 12,000 accepted steps. The largest differences in the reconstructed wall displacement and velocity were $7.64\times10^{-17}$ m and $7.21\times10^{-16}$ m/s. Kinetic energy agreed to $1.28\times10^{-20}$ J. The largest error in the endpoint power identity was $2.86\times10^{-17}$ W, including the finite stopping residual. The largest accumulated mechanical energy defect was $7.65\times10^{-11}$ J, or $1.44\times10^{-6}$ of the peak mechanical energy.

At the final endpoint, successive quarters measured from the clamp stored **28.17, 6.03, 0.692 and 0.0175 µJ** of bending energy. The lower half stored 97.97%. This concentration describes the computed bending state. Size and mass changes affect both the flow and the structural dynamics. Any proposed removal in the upper half needs a new simulation and consideration of the other load cases.
