# A cantilevered hydrofoil in water

This case compares Terra and ASTRA with a published **numerical** study of a
flexible NACA 0015. It does not establish flutter onset, validate a material
grade or reproduce an experiment. Section 3.3 of the paper describes a
different experiment at a different angle and Reynolds number. The comparisons
here use the authors' own computations in §4.
[Salmon & Chatellier, J. Fluids Struct. 111, 103573 (2022)](https://doi.org/10.1016/j.jfluidstructs.2022.103573)

**The three dry modes passed the comparison.** At 16 cells per
chord the still-water frequency and the first rise in moving water
missed the targets. At 32 cells per chord the wet frequency was 55.73 Hz
against about 60 Hz and the first vertical peak was 38.32 µm against
about 40 µm. Both now meet the original motion criteria. The two
rigid load checks still fail.
[Results and interpretation](#results) · [Primary history audit](studies/hydrofoil-16.json) · [24/c histories](studies/hydrofoil-24.json) · [24/c checks](studies/hydrofoil-24-checks.json) · [32/c histories](studies/hydrofoil-32.json) · [32/c checks](studies/hydrofoil-32-checks.json)

![Still-water releases, rigid coefficients, weight sensitivity and paired lift histories](figures/hydrofoil.png)

## Protocol set before the first solve

The following checks and tolerances are choices for this replication.
The reported frequencies are approximate and the amplitudes come from short
histories. A pass on one check does not imply a pass on another.

| Observable | Reference | Check |
|---|---|---|
| Dry normal bending, torsion, chordwise bending | About 100, 440, 570 Hz | Each shape identified independently and within 10%, with less than 3% change on the final solid refinement |
| Immersed first bending, still water | About 60 Hz | Within 10% and less than 5% change on halving the time step |
| Rigid lift and drag | 0.45 to 0.50 and about 0.20 | Means from 1 to 2 s within that lift interval and 10% of that drag |
| Moving leading edge, vertical | First peak about 40 µm near 8 ms | Both within 20% |
| Moving leading edge, frequency | About 60 Hz | Dominant nonzero Fourier bin within 10 Hz and a time-domain estimate within 10% |

The frequencies and displacement markers refer to Fig. 12 and Figs. 9–11
respectively. Compare the two horizontal and vertical traces at the end of
the straight span, 140 mm from the root, and the spanwise quarter-chord
deflection at 8 ms. Use the vertical lift and positive downstream drag
integrated over one foil. Fig. 8 sets the rigid targets. Fig. 15 identifies
a midspan location, so its unsteady coefficient ranges are **not** acceptance
bands for our integrated loads.
[Paper, pp. 7–10](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=7)

1. Fix every displacement at the root. Use an isotropic elastic solid with
   E = 3.5 GPa, Poisson ratio 0.3 and density 2170 kg/m³. Use enhanced-strain
   Hex8 elements, consistent mass and no imposed damping. Refine the solid
   from 12 × 16 × 2 to 16 × 24 × 4 to 20 × 32 × 6 cells in chord, span and
   thickness. Take eight dry modes of the middle mesh for the coupled runs.
   Compare a straight-ended version and the nominal full-chord shape
   separately. Keep the primary shape even if an alternative fits better.
2. In still water, start from a stationary first-mode deflection with 20 µm
   upward displacement at the leading-edge station. Start the fluid at rest
   around this deformed shape. Release for 100 ms with no weight term and
   compare with the dry fundamental for the same mesh. Compare 50 µs and
   25 µs steps at fixed resolution, with a 10 µs extension if resources
   permit. Report the inferred first-mode inertia ratio
   \((f_{\rm dry}/f_{\rm immersed})^2-1\). Damping, acoustic radiation and
   the fluid-dependent mode shape limit its interpretation as added mass.
3. In moving water use 1 m/s, 15° incidence, assumed 1000 kg/m³ and
   \(10^{-6}\) m²/s. This gives \(Re=80000\) on the nominal 80 mm chord.
   Hold the foil rigid for 2 s including an 80 ms half-cosine inflow ramp,
   then release from zero displacement and velocity for 50 ms. Apply
   submerged weight at release using the density difference and
   \(g=9.80665\) m/s². Include the last rigid fluid load when computing
   the initial acceleration. The paper mentions weight without specifying
   the hydrostatic datum or preload. Report the static deflection due to
   submerged weight separately. Compare with an additional rigid 50 ms
   from the identical flow checkpoint to isolate the motion-induced force.
   The paper's fluid used a body-fitted delayed detached-eddy simulation
   and a 10 µs step. [Methods and physical inputs, §§2–3](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=4)
4. Use the unwindowed, demeaned spectrum of every post-release sample
   without zero padding. A 50 ms record has 20 Hz bins. Report a separate
   peak-spacing estimate, displacement and coefficient histories, wall-site
   changes, convergence and energy errors. No filtering of occupancy
   spikes or tuning to the reference. A matching short-period oscillation
   could be a release transient. It cannot identify vortex lock-in or
   self-excited flutter on its own.

## Reconstructing the specimen

The paper gives the nominal chord, a 140 mm straight span, a rounded tip
adding about 6 mm and a smoothed trailing edge. The same author's public
tutorial supplies otherwise missing geometric details. The version below
is an inference about the study, not a record of the authors' run.
[Paper, Fig. 2](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=5)
[Fluid tutorial](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/mesh_fluid#L8-L53)
[Solid tutorial](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Solid/mesh_solid#L12-L32)

The tutorial uses the conventional finite-edge four-digit thickness law
up to \(x/c=0.89\). There the local half-thickness becomes the radius of a
round tail. The resulting chord is only about 91% of nominal. Rotate nose
up around a quarter of this actual chord. At each chord station use a
semicircular span cap with radius equal to the local half-thickness. Use
the midpoint displacement of the two outer surfaces at the trimmed nose
and tail to sample the straight span end. The short trim avoids singular
bricks. The nominal sensitivity uses Terra's scaled sharp-edged section.
[Author's section and tip construction](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/dat2gmsh.py#L18-L116)

All coefficient targets use \(q S\) with \(q=\rho(1\ {\rm m/s})^2/2\)
and \(S=0.08\times0.14\) m². This fixed reference speed keeps still-water
coefficients finite. The area convention is an assumption. Also give
the conversion for the reconstructed straight planform. The rounded
span cap is excluded from both reference areas.

## Fluid boundaries and time scale

Terra uses x downstream, y root-to-tip, z upward. The physical box is
0.60 × 0.23 × 0.23 m starting at x = −0.12 m. The matching tutorial uses
a uniform inlet and four no-slip walls.
[Box geometry](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/CreateBox.py#L3-L19)
[Velocity conditions](https://github.com/FabienSalmon/pyMeshFOAM/blob/695035a0c5ad969b01def3ca3f128496229b4100/tutorials/3D/Fluid/0/U#L20-L111)

ASTRA uses a prescribed x inlet, a radiation outlet and periodic transverse
directions. Mirror the wetted surface through y = 0, omit the root face
and weld the perimeter at the clamp. The y period is twice the tunnel
width. With symmetric flow this approximates slip planes at the root
and opposite wall. The z period equals one tunnel height. It permits
cross-boundary motion. Both choices omit tunnel-wall boundary layers.
For reflected motion \(R={\rm diag}(1,-1,1)\), fold each pair of integrated
fluid reactions to \((F_+ + R^\top F_-)/2\). A shared clamp vertex receives
half its full load. Virtual work on the specimen equals half the virtual
work on the mirrored skin. The coupling solves the half specimen only.

The primary sharp link boundary excludes the solid interior. A separate
diffuse control uses the three-point Roma kernel and subtracts the
estimated comoving interior water mass from the structural mass in the
equations. Report both the raw integrated load and its exterior estimate
adding back that interior inertia. Use recursive D3Q19 with Smagorinsky
coefficient 0.16. At 16 sites per chord the largest thickness spans only
2.4 lattice pitches. Separation, near-wall shear, tip vorticity and the
higher modes are unresolved risks.

For orientation, sound in pure water near 20 °C and one atmosphere travels
at about 1482 m/s, giving a physical Mach number near 0.00067.
[NPL pure-water acoustic equations](https://resource.npl.co.uk/acoustics/techguides/soundpurewater/underlying-phys.html)
ASTRA's numerical sound speed is \(\Delta x/(\sqrt{3}\Delta t)\).
At 5 mm pitch and 50 µs this is 57.7 m/s, giving Mach 0.0173. At 25 µs
it doubles. Even with low inflow Mach, \(2\pi f c/a\) for 60 Hz equals
0.52 and 0.26 respectively, versus about 0.020 for water. Differences in
frequency on changing the time step therefore probe both compressibility
and integration error. They cannot isolate time integration order.

## Reproducing the comparison

Install Terra with its plotting and test extras. Build ASTRA's LES library
with sharp surfaces and recursive collision. From the Terra checkout use
a fresh output directory for each solve. The input generator only writes
JSON. Setting the five-worker count below is optional. The 8/c cases have
an independent worker count, one by default.

~~~sh
export PYTHONPATH="$PWD:$PWD/../ASTRA/les"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hydrofoil.py
python tools/hydrofoil.py dry --out runs/hydro-dry
python tools/hydrofoil.py generate --threads 5 --coarse-threads 1 --out runs/hydro-inputs
for arm in still still-half-dt moving
do
  python -m terra run "runs/hydro-inputs/$arm.json" --out "runs/hydro-$arm"
done
python tools/hydrofoil.py compare runs/hydro-still runs/hydro-still-half-dt runs/hydro-moving
# After running all three arms on a finer grid, use the same scoring rules.
# python tools/hydrofoil.py compare --level 24 runs/hydro-still-24 runs/hydro-still-24-half-dt runs/hydro-moving-24
python tools/hydrofoil.py release runs/hydro-moving --out runs/hydro-moving-no-weight
python tools/hydrofoil.py audit runs/hydro-still runs/hydro-still-half-dt \
  runs/hydro-moving runs/hydro-moving-no-weight --out runs/hydro-audit.json
python tools/hydrofoil.py plot runs/hydro-still runs/hydro-still-half-dt \
  runs/hydro-moving runs/hydro-moving-no-weight --out runs/hydrofoil.png
~~~

Use the same `python -m terra run` command with the other generated arms.
For the 32/c set, the still-water cases use one worker. Put them
in `runs/hydro-still-32-one` and `runs/hydro-still-32-half-dt-one`,
and run `moving-32` with the original worker count.

~~~sh
python tools/hydrofoil.py generate --threads 1 --out runs/hydro-one
for arm in still-32 still-32-half-dt
do
  python -m terra run "runs/hydro-one/$arm.json" --out "runs/hydro-$arm-one"
done
python -m terra run runs/hydro-inputs/moving-32.json --out runs/hydro-moving-32
python tools/hydrofoil.py compare --level 32 runs/hydro-still-32-one \
  runs/hydro-still-32-half-dt-one runs/hydro-moving-32
python tools/hydrofoil.py audit runs/hydro-still-32-one \
  runs/hydro-still-32-half-dt-one runs/hydro-moving-32 --out runs/hydrofoil-32.json
~~~

To reproduce the primary audit, run the two 8/c cases as well and
include them in the command in this order.

~~~sh
python tools/hydrofoil.py audit runs/hydro-still runs/hydro-still-half-dt \
  runs/hydro-moving runs/hydro-still-8 runs/hydro-moving-8 \
  runs/hydro-moving-no-weight --out runs/hydro-audit-all.json
~~~

The pilots have shortened ramps, durations or both. Use them only for
timing. At 16/c the mirrored lattice has 121 × 92 × 46 sites. One
50 µs run in moving water involves 40,000 rigid steps, 1,000 tightly
coupled steps and 1,000 continued rigid steps. The 24/c cases have
181 × 138 × 69 sites. The dry sequence used about 600 MB peak memory.
For a quick development check, `dry --skip-fine` omits the last refinement.

| Generated arm | Change from the corresponding primary case |
|---|---|
| `still-8`, `moving-8` | 10 mm pitch and 100 µs step |
| `still-24`, `moving-24` | 3.33 mm pitch and 33.33 µs step |
| `still-half-dt`, `moving-half-dt` | 25 µs at 5 mm pitch |
| `still-10us` | Match the paper's 10 µs step |
| `still-nominal`, `moving-nominal` | Retain nearly the entire nominal chord |
| `still-diffuse` | Four immersed-boundary forcing iterations, corrected interior mass |
| `still-open`, `still-channel` | Matched pressure outlets, periodic vs no-slip z boundaries |
| `still-mirror`, `moving-mirror` | Reflect in z as well as y and retain radiation at the outlet |
| `moving-no-weight` | Remove net weight, otherwise identical to the primary release |

The 8/16/24 fluid series keeps sound speed, geometry, physical durations
and structural resolution fixed. It changes both space and time increments.
The maximum section thickness spans only 1.2, 2.4 and 3.6 pitches. None
of these grids resolves the paper's boundary-layer mesh.

The matched still-water controls isolate z confinement at the same
pressure outlet. The channel inlet would be parabolic at nonzero speed,
so it cannot represent this moving-water inlet. The second mirror instead
places an oppositely inclined copy at \(z'=0.23-z\) m and doubles the z
period. Only the z velocity and z force components change sign across
that mirror. Fold loads from the four copies with weight 1/4. This
approximates four slip planes while the flow retains mirror symmetry.
The recorded seam velocity is the largest absolute average normal velocity
of neighboring rows across a plane over the stored frames. A small value
supports symmetry at those times. A significant value indicates leakage.
The z seam statistic for a periodic box measures throughflow. At a
no-slip z wall the two outer rows are not neighbors and this particular
statistic has no physical interpretation.

## Output and checks

The moving cases write `rigid.csv` from spin-up, `history.csv` from release
and `control.csv` from the rigid continuation. Release and continuation
use the same time origin. `fluid_step` counts from the start of the flow.
Each time step uses a fresh fixed-point iteration with Aitken relaxation
and endpoint Newmark trials. The forces and accepted structural motion
must both converge. A failed step remains uncommitted. Sharp occupancy
counts, integrated volume and wall mass bookkeeping describe the whole
mirrored lattice. Loads, work and the solid fields refer to one specimen.
The energy residual compares the solid's kinetic plus elastic energy
change to trapezoidal work with the applied endpoint forces. It checks
the structural update, not conservation of energy by the entire fluid.

The saved modes are dry, even when the dynamics use the diffuse mass
correction. `fields.npz` includes stress, displacement, nodal load, a
midspan flow slice and an instantaneous mean gauge pressure over lattice
sites outside the sharp solid. The slice shows only the physical tunnel
height. The full-grid extrema in the summary are sampled at output frames.
Use `last.vtu` for independent inspection of the mesh and stress field.

The release helper requires a trusted, completed paired sharp case with
the same numerical sources and ASTRA binary. It verifies the saved mesh,
flow configuration, modal basis, checkpoint and load, then reproduces the
first *weighted* step before dropping the weight. It reuses the rigid
histories. A fresh solve with `moving-no-weight.json` gives an independent
path to the same case.

The audit command reads raw histories. Its independent timing estimate in
still water interpolates upward zero crossings around the undeformed
state. The primary period measurement instead interpolates maxima with a
three-sample parabola, retaining peaks of at least 5% prominence relative
to the full range. For moving runs the audit compares the integrated
lift and drag with the synchronized rigid trace. Its Fourier phase is
positive when the load change leads vertical displacement at the dominant
displacement bin. Integrated lift and a local point displacement are
not conjugate variables, so this phase cannot measure modal damping.
The 60, 280 and 560 Hz amplitudes use actual Fourier bins when present.

## Results

Comparisons use ASTRA LES at revision
`22166150cd4029fed55b7567861c482723a48e3a`.
The saved metadata identifies the Python files, native sources and binary
for each run. Numerical values below are rounded after computing errors.
Protocol and input were recorded in Terra commit `3d0e762`.

### Dry structure

| Solid mesh and shape | Mass (g) | Normal bending (Hz) | Torsion (Hz) | Chordwise bending (Hz) |
|---|---:|---:|---:|---:|
| Paper, approximate | — | 100 | 440 | 570 |
| 12 × 16 × 2 | 197.89 | 103.21 | 464.19 | 566.24 |
| 16 × 24 × 4, coupled specimen | 200.18 | 101.82 | 461.14 | 558.31 |
| 20 × 32 × 6 | 200.83 | 101.55 | 460.52 | 556.49 |
| Middle mesh, flat tip at 140 mm | 195.37 | 106.95 | 471.36 | 583.23 |
| Middle mesh, nominal profile | 199.81 | 100.01 | 439.15 | 572.04 |

**All three dry checks passed.** The last refinement changed these
frequencies by −0.26%, −0.13% and −0.33%. The fine-mesh errors relative
to the approximate paper values are +1.55%, +4.66% and −2.37%. Mode
identification uses the chordwise average and variation of displacement
at each station in the local chord and normal axes. A sign change along
the span separates the second normal bending mode at 615.39 Hz from the
first chordwise bending mode. The criterion is independent of the
reported frequencies.

The paper's Fig. 5 concerns a separate concentrated-load mesh check.
The caption and §3.2.2 disagree about which edge is sampled. This
comparison does not use that chart as a static calibration.
[Paper, p. 6](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=6)
The computed static influence of submerged weight alone is −17.75 µm
at the leading-edge gauge under −1.058 N. This is appreciable relative
to the reported transient scale.

The primary mesh spans 145.975 mm and its straight chord after trimming
is 72.762 mm. The corresponding Reynolds number on the modeled chord
is about 72,762. Coefficients based on its straight planform would be
1.0995 times the nominal-area values. The nearly full chord gives better
dry frequencies here, especially for torsion. That observation does
not identify the shape actually used by the authors.

### Immersed, initially quiescent water

| Sites/chord | Step (µs) | Peak intervals (Hz) | Upward crossings (Hz) | Error vs 60 Hz | Inferred inertia ratio |
|---:|---:|---:|---:|---:|---:|
| 8 | 100 | 49.285 | 49.317 | −17.86% | 3.268 |
| 16 | 50 | 53.193 | 53.289 | −11.35% | 2.664 |
| 16 | 25 | 52.954 | 52.931 | −11.74% | 2.697 |
| 24 | 33.33 | 54.682 | 54.781 | −8.86% | 2.455 |
| 24 | 16.67 | 54.622 | 54.608 | −8.96% | 2.477 |
| 32 | 25 | 55.732 | 55.757 | −7.11% | 2.338 |
| 32 | 12.5 | 55.727 | 55.723 | −7.12% | 2.338 |

**The primary still-water frequency missed the 10% target.** Halving the
time step changed it by −0.45%, passing the 5% sensitivity check. Both
16/c runs required at most six coupling trials per step and had no
change of solid-site membership. Their maximum absolute structural energy
errors were below \(2.1\times10^{-16}\) J, about \(4.4\times10^{-11}\) of
peak structural energy. The raw 100 ms spectra peak in the 50 Hz bin.
The 53 Hz estimate comes from the time series.

The two 24/c frequencies fall inside the original 10% band. The change
on halving the time step is −0.109%. Both are within 0.7 Hz of the
lower acceptance limit of 54 Hz. The largest relative structural energy
error in these two trajectories is 4.42 × 10⁻¹¹. The change from 16/c
to 24/c is larger than the time-step effect. Keep the primary miss and
the successful repeat in the record.

At 32/c the two time steps give essentially the same wet frequency,
a shift of −0.0093%. The spacing between peaks and the independent
upward crossings give results within 0.025 Hz of one another. Both
histories converge in five trials or fewer. Their structural energy
discrepancies stay below 4.5 × 10⁻¹¹ of the reference energy. The
1.05 Hz increase from 24/c is much larger than the time-step effect.
The spatial error still matters at the finest setting.

A separate scale estimate uses the paper's plate-strip approximation.
With the measured polygonal root area \(A=643.07\) mm², chord \(b=72.762\)
mm and equivalent thickness \(A/b=8.838\) mm, use
\(r=(\rho_w/\rho_s)\pi b^2/(4A)\) and \(f=f_{\rm dry}/\sqrt{1+r}\).
This gives \(r=2.980\) and \(f=51.04\) Hz. It omits tip flow, viscosity and
tank confinement. It is a useful check on the scale of the added mass,
not a substitute for the stated 60 Hz target.
[Salmon & Chatellier, §4.2.1.1](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=11)

### Moving water and release

| Arm | Rigid mean \(C_L\) | Rigid mean \(C_D\) | First rise (µm) | Peak time (ms) | Oscillation (Hz) |
|---|---:|---:|---:|---:|---:|
| Paper, approximate | 0.45–0.50 | 0.20 | 40 | 8 | 60 |
| 8/c, 100 µs | 0.5123 | 0.4342 | 80.42 | 10.207 | 50.305 |
| 16/c, 50 µs, primary | 0.3872 | 0.2727 | 53.27 | 9.547 | 54.455 |
| 16/c, no weight | 0.3872 | 0.2727 | 86.62 | 9.487 | 54.186 |
| 24/c, 33.3 µs | 0.3117 | 0.2526 | 41.25 | 9.258 | 55.780 |
| 32/c, 25 µs | 0.3026 | 0.2322 | 38.32 | 9.094 | 56.411 |

**The primary run missed both rigid load bands and overpredicted the
first vertical peak by 33%.** Its time to peak (+19.3%) and oscillation
frequency (−9.2%) passed narrowly. Changing to the modeled reference
area would give 0.4258 and 0.2999, still outside both bands. The strong
8/c to 16/c changes show why one coarse result cannot establish convergence.

At 24/c the first rise (+3.13%), time to peak (+15.7%) and release
frequency (−7.03%) pass the original checks. Including both still-water
tests gives five passes out of seven. Rigid lift falls below the lower
limit by 30.7% and drag exceeds 0.20 by 26.3%. The agreement in motion
alone does not resolve these force errors. See the [sensitivity study](hydro-sensitivity.md)
for all boundary, geometry, time-step and grid controls, including those
with large discrepancies. The chart above shows the original runs.

At 32/c the same five checks pass. The first rise is 4.21% low,
time to peak is 13.7% high and the release frequency is 5.98% low.
The normalized rigid lift falls 32.75% below the lower target. Drag
remains 16.1% above 0.20. The two complete crest intervals give
56.21 and 56.62 Hz. A 60 Hz peak in the short Fourier record alone
would hide this frequency error. Holding the foil fixed for a further
50 ms instead gives a different lift history, with the maximum
synchronized difference in lift coefficient reaching 0.1093.

Omitting submerged weight from the same flow state increased the first
peak by 33.35 µm. The small frequency change in comparison is consistent
with a nearly unchanged linear oscillator under a different applied
load. A different hydrostatic preload at release could therefore change
the amplitude comparison substantially.

At 16/c the vertical maxima occurred at 9.55, 27.95 and 46.27 ms. The
largest horizontal motion was 15.13 µm. The quarter-chord deflection
at 8 ms had a cubic fit with \(R^2=0.99998\). The largest vertical edge
difference was 13.42 µm and the corresponding peak twist measure was
0.01094°. The paper reports a much smaller edge difference below
2.5 µm, so the observed bending profile does not establish torsional
accuracy. [Paper, §4.2.1](https://www.sciencedirect.com/science/article/pii/S0889974622000457/pdf#page=9)

The 1,000 release steps used 3,954 common-time trials, at most five per
step. The maximum structural energy residual was \(1.58\times10^{-15}\)
J or less. No lattice site changed membership during this release.
Sampled peak Mach number was 0.0238 and peak density departure was 0.0324%.
The maximum normal speed at the span symmetry planes was
\(1.53\times10^{-9}\) m/s or less. The periodic z seam admitted up to
0.164 m/s. This motivates the additional confinement comparison.

### Does the flow drive the observed frequency?

The integrated lift coefficient during the primary release ranged from
0.253 to 0.552, compared with 0.388 to 0.394 in the rigid continuation.
The largest absolute synchronized lift change was 0.1585, or 40.5% of
the rigid continuation mean. The maximum drag change was 0.0572. Both
the displacement and lift change peaked in the 60 Hz Fourier bin. The
phase of the lift change relative to displacement was −1.15° there.
The 8/c release also peaked in the 60 Hz bin despite its peak-spacing
estimate of only 50.30 Hz. The short record explains this ambiguity.

During the final second of the 16/c rigid precursor the strongest
nonzero Fourier bin of both lift and midspan wake velocity was 1 Hz.
The mean lift drifted from 0.3826 to 0.3919 between the halves of that
interval. The vertical wake velocity at \(x/c=1.5\) had amplitude
0.000736 m/s at 60 Hz and 0.0430 m/s at the 1 Hz bin. This probe cannot
rule out local shear-layer structures elsewhere. It provides no positive
evidence of a dominant 60 Hz rigid shedding mode.

**This result demonstrates a coupled release transient in water.** The
period is close to the computed still-water first bending period. The
presence of a 60 Hz spectral bin after release does not establish
vortex lock-in, sustained excitation or flutter. The spatial sensitivity,
tunnel approximations and unresolved boundary layer limit the predictive
value of the current loads.
