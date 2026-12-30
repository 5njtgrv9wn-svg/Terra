# A fixed NACA 0012 section at 14°

**Terra resolves periodic loading here, with substantial force errors.**
For 64 cells per chord the sharp wall in the baseline box underpredicts
mean lift by 15.1% and its RMS fluctuation by 25.4%. Enlarging the box
changes those errors to −9.0% and +4.4%, while the mean drag error grows
from +2.7% to +7.4%. A close match in one quantity does not establish
convergence of the loading. The [finite wing](rigid.md) tests a different,
steady flow with real tips.

![Grid and domain sensitivity of lift, drag and their fluctuations](figures/section.png)

## Original comparison plan

We added this check after the first 16-site finite wing tests missed the mean lift and drag at five degrees. Removing the tips makes a higher-resolution check of the wall treatment and the onset of periodic shedding much cheaper. The 3-D test remains independent and necessary.

Use the finer 2-D result in [Pandi and Mittal, JFM 958 A10, Table 1](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/89532D26BB6472B4C5AAC43E0B9B75CD/S0022112023000800a.pdf/div-class-title-streamwise-vortices-cellular-shedding-and-force-coefficients-on-finite-wing-at-low-reynolds-number-div.pdf#page=33). This is the straight NACA 0012 section at chord Reynolds number 1,000 and 14° incidence, **without** the 3-D instabilities of a finite span. Use the laminar equations with the subgrid closure disabled. The reference is numerical. The paper's middle and fine meshes give the following comparison scale.

| Mesh | Mean lift coefficient | Mean drag coefficient | RMS lift fluctuation | RMS drag fluctuation |
| --- | ---: | ---: | ---: | ---: |
| M2 | 0.6447 | 0.2427 | 0.0943 | 0.0135 |
| M3 | 0.6470 | 0.2443 | 0.0952 | 0.0134 |

Use a single periodic cell along the span. Omit both tip faces from the force transfer. Reference area is the chord times one grid spacing. Retain the sharp-edge trimming and the same numerical immersed surface as in the 3-D solver. Record the lattice resolution, wall slip, site offset, wall iterations, outlet, clearances and compressibility. Periodic images and outlet treatment differ from those of the reference.

1. Compare at least 16, 32 and 64 sites per chord. Include one sensitivity to vertical half-site shift and a domain-size change. Use the rigid-wing normalization, retain all signed deviations and report mesh changes.
2. Follow at least 48 chord transits, with the ramp complete in the first quarter. Use the final quarter for the mean and the root mean square about that mean. Also report the previous quarter, bin frequency and number of cycles. Extend if transients or too few cycles dominate. If the solution is steady or only shows a numerical wave, flag the lack of resolved wake shedding.
3. Separate a change of grid from a change of lattice speed. A smaller time step changes artificial sound speed and relaxation, even for the same physical Reynolds number. Do not select a subcell placement or tune the wall to match one set of coefficients.

These results supplement the [original comparison plan](protocol.md). The low-Re case checks laminar loading and physical-time response. It gives no estimate of the resolved turbulent stresses on the foam wing.

## What the grids represent

The [reference mesh study](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/89532D26BB6472B4C5AAC43E0B9B75CD/S0022112023000800a.pdf/div-class-title-streamwise-vortices-cellular-shedding-and-force-coefficients-on-finite-wing-at-low-reynolds-number-div.pdf#page=32)
uses 300 surface points and 150,414 triangles for M3. Its step in
convective units is 0.002. The authors also halved that step on M2,
changing mean lift by 0.14% and drag by 0.04%. Their Table 2 considers a
three-dimensional wing spanning five chords between symmetry planes. Its
spanwise structures cannot occur with a single periodic site. Only
Table 1 supplies the targets above.

The [section input](../cases/section.json) specifies an 80 mm chord,
7.5 m/s inlet speed, 1.2 kg/m³ density and 0.0006 m²/s kinematic viscosity.
The span is one spacing $c/N$, so the reference area is $c^2/N$ and the
dimensional force changes with $N$ even at the same coefficient. The
[surface](../terra/mesh.py) has 96 cosine-spaced chord intervals,
one span interval and four through the thickness. The geometry uses
the [scaled sharp-edge profile](https://tmbwg.github.io/turbmodels/naca0012_val.html).
Trimming the ends at $x/c=0.0005$ and $0.997$ gives flat caps
0.00786 and 0.00085 chord high. The leading cap is about one lattice
spacing at 128 cells per chord. Refining the flow alone retains the cap
and the polygonal surface. Their exact correspondence to the reference
airfoil is unknown.

The small domain runs from −2.5 to +6.5 chords relative to the nominal
leading edge, with a periodic height of 5 chords. The large domain runs
from −4.5 to +11.5 with height 10. The paper's [domain specification](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/89532D26BB6472B4C5AAC43E0B9B75CD/S0022112023000800a.pdf/div-class-title-streamwise-vortices-cellular-shedding-and-force-coefficients-on-finite-wing-at-low-reynolds-number-div.pdf#page=5)
puts the outlet at +15.5 chords with slip conditions above and below and
zero outlet traction. Appendix A.1 gives no separate box dimensions for
Table 1. Even the larger Terra case retains the periodic images and a
radiation exit. Repeating that case changes several clearances at once.

The baseline uses ASTRA's recursive collision, lattice speed 0.06
(freestream Mach 0.104) and a six-transit inlet ramp. The original
diffuse wall uses the three-point Roma kernel and six forcing iterations.
The sharp-wall controls were added after the first diffuse results.
They use interpolated bounce-back across links intersecting the triangulated
skin. Sharp cases do not measure marker slip. None of these cases has
subgrid viscosity.

In the tables, **tall** doubles only the baseline height and
**stretched** changes only its inlet and outlet positions to those
of the larger box. A **skin** label means the independent untrimmed
wall described in the [finite-wing study](rigid.md). The number of
panels is per side. Those controls were proposed after the 96-cell
results to separate potential causes of the discrepancies.

## Window and grid checks

The [audit](../tools/rigid_audit.py) recomputes the forces and windows
as in the [finite-wing comparison](rigid.md). The 48-transit cases compare
$(24,36]$ with $(36,48]$ in units of $c/U$. A 12-transit record gives
frequency bins 7.8125 Hz apart, or $1/12$ in $St=fc/U$.
After linear detrending, a Hann window precedes the Fourier transform.
The strongest nonzero bin in lift is compared to the one in vertical
velocity at the nearest site to $x/c=1.5$ on the midline.

As a secondary diagnostic, positive crossings of the late mean lift
are timed by linear interpolation. The audit integrates linear segments
and their squares between the first and last crossing. It flags a record
as unresolved if there are fewer than two whole periods, either signal
peaks below bin two, or the wake or crossing estimate differs from the
lift peak by more than one bin. This screens for an identifiable common
oscillation. It cannot exclude acoustic forcing or certify the frequency.
Table 1 provides no frequency target. The [study data](studies/section.json)
retain both windows, period variability and the differences in all four
quantities when partial cycles are removed.

The sharp 64-to-96 refinement in the small box moves mean lift from
0.54905 to 0.54218, RMS lift from 0.07099 to 0.05345 and drag through the
reference value. The RMS change exceeds both successive quarter changes
by more than an order of magnitude. At 32 cells per chord, shifting the
grid vertically by half a site increases RMS lift from 0.05942 to
0.06937. Halving the time step instead reduces it to 0.04560.
That test also halves the lattice speed and changes relaxation from
0.50576 to 0.50288. These sensitivities limit any inference about
continuum values. They are too large to treat the two reference meshes'
spread as an uncertainty bound on Terra.

## What changes when we alter the wall alone?

In the larger domain at 64 cells per chord, switching from the standard
faceted surface to the independently sampled profile changes mean lift
from 0.58847 to 0.58857, mean drag from 0.26240 to 0.26245 and RMS lift
from 0.09941 to 0.09950. These changes are small relative to changing
the grid or box. The 128-cell standard-box lift is 0.53701, still 17.0%
below the reference, and the RMS lift is low by 41.3%.

Two rows labelled `cut_volume` preserve a separate development experiment.
It changed wall-time interpolation and estimated the momentum between the
mid-link plane and the surface. The lift RMS changed from 0.05942 to
0.05934 on the 32-cell grid and from 0.09994 to 0.09983 on the taller
64-cell grid. This prototype did not resolve the discrepancy. It is
excluded from the default grid sequence and unavailable in the pinned
ASTRA build. Its entries document the trial and identify its binary and
output by hash. The rows marked [mass band, global or local](wall-controls.md)
use three additional experiments on where to return wall mass. Each has a
separate label based on the two changed source files.

## Does the periodic height matter?

At 128 cells per chord the larger domain raises mean lift from 0.53701 to
0.57025 and RMS lift from 0.05586 to 0.07943. These still fall short of M3
by 11.9% and 16.6%. The sensitivity to the outer boundary persists.

At 96 cells per chord, increasing the box size raises mean lift from
0.54218 to 0.57431. The larger box still misses M3 by −11.2% in mean
lift and −21.7% in RMS lift. Resolve the force relative to the airfoil
as $C_N=C_L\cos\alpha+C_D\sin\alpha$ and
$C_T=C_D\cos\alpha-C_L\sin\alpha$. These components include both
pressure and viscous stress. At 32, 64 and 96 cells per chord, increasing
the box raises $C_N$ by 0.0362, 0.0410 and 0.0329 respectively while
changing $C_T$ by at most 0.0016. In contrast, the 64-to-96 refinement
reduces $C_T$ by about 0.017 in the small box and 0.020 in the large box.
The similar reversals in both boxes suggest a separate grid effect.

As a diagnostic devised **after** observing this difference, represent
the airfoil and its vertical periodic images by a row of point vortices
at quarter chord. Use the same reference circulation magnitude
$\Gamma=0.647Uc/2$ in both boxes. Rotate the
[periodic velocity solution of Keeler and Crowdy, equation 3.2](https://doi.org/10.1017/jfm.2023.551)
and subtract the upstream limiting velocity so the oncoming stream is
horizontal. At distance $dc$ ahead of the row, with vertical spacing
$Hc$, the centerline upwash estimate is

$$
\frac{w}{U}=\frac{0.647}{4H}
\left[\coth\left(\frac{\pi d}{H}\right)-1\right].
$$

At the nominal upstream probe ($x/c=-0.5$, $d=0.75$), increasing $H$
from 5 to 10 predicts a rise of 0.01243 in $w/U$. The three measured
increments are 0.01239, 0.01337 and 0.01334. At the wing, after
excluding its own singular field, the uniform term suggests roughly
0.93° less downwash in the taller box. The prescribed incidence remains
14°. The model omits the wake, finite inlet distance, drag and the
airfoil's distributed vorticity. The probe uses the nearest lattice
site. This agreement motivates separate height and streamwise controls.
It does not justify correcting lift or attributing all of the error to
periodicity.

## Results

Percentages are signed deviations from M3. The plot shows the grid
series. The tables include the offset and time-step controls.

<!-- rigid-audit begin -->
| Wall and control | Cells/c | Mean lift | Mean drag | RMS lift | RMS drag |
| --- | ---: | ---: | ---: | ---: | ---: |
| diffuse | 16 | 0.46644 (-27.9%) | 0.42023 (+72.0%) | 0.15537 (+63.2%) | 0.01110 (-17.1%) |
| diffuse | 32 | 0.52167 (-19.4%) | 0.35855 (+46.8%) | 0.18073 (+89.8%) | 0.01400 (+4.5%) |
| diffuse | 64 | 0.55279 (-14.6%) | 0.27522 (+12.7%) | 0.09849 (+3.5%) | 0.01094 (-18.4%) |
| sharp | 16 | 0.44690 (-30.9%) | 0.25147 (+2.9%) | 0.01621 (-83.0%) | 0.00198 (-85.2%) |
| sharp | 32 | 0.49789 (-23.0%) | 0.25284 (+3.5%) | 0.05942 (-37.6%) | 0.00847 (-36.8%) |
| sharp | 64 | 0.54905 (-15.1%) | 0.25100 (+2.7%) | 0.07099 (-25.4%) | 0.00880 (-34.3%) |
| sharp | 96 | 0.54218 (-16.2%) | 0.23172 (-5.1%) | 0.05345 (-43.9%) | 0.00763 (-43.1%) |
| sharp | 128 | 0.53701 (-17.0%) | 0.23088 (-5.5%) | 0.05586 (-41.3%) | 0.00787 (-41.3%) |
| sharp Ulat 0.03 | 32 | 0.50085 (-22.6%) | 0.24946 (+2.1%) | 0.04560 (-52.1%) | 0.00647 (-51.7%) |
| sharp cut_volume | 32 | 0.49792 (-23.0%) | 0.25285 (+3.5%) | 0.05934 (-37.7%) | 0.00850 (-36.6%) |
| sharp cut_volume tall | 64 | 0.59210 (-8.5%) | 0.26508 (+8.5%) | 0.09983 (+4.9%) | 0.01238 (-7.6%) |
| sharp large | 32 | 0.53322 (-17.6%) | 0.26085 (+6.8%) | 0.07845 (-17.6%) | 0.01043 (-22.2%) |
| sharp large | 64 | 0.58847 (-9.0%) | 0.26240 (+7.4%) | 0.09941 (+4.4%) | 0.01202 (-10.3%) |
| sharp large | 96 | 0.57431 (-11.2%) | 0.23867 (-2.3%) | 0.07454 (-21.7%) | 0.01023 (-23.7%) |
| sharp large | 128 | 0.57025 (-11.9%) | 0.23863 (-2.3%) | 0.07943 (-16.6%) | 0.01081 (-19.3%) |
| sharp large skin 96 | 64 | 0.58857 (-9.0%) | 0.26245 (+7.4%) | 0.09950 (+4.5%) | 0.01203 (-10.2%) |
| sharp mass band | 32 | 0.49789 (-23.0%) | 0.25284 (+3.5%) | 0.05942 (-37.6%) | 0.00847 (-36.8%) |
| sharp mass global | 32 | 0.49134 (-24.1%) | 0.25228 (+3.3%) | 0.05988 (-37.1%) | 0.00870 (-35.1%) |
| sharp mass local | 32 | 0.49946 (-22.8%) | 0.24443 (+0.1%) | 0.04665 (-51.0%) | 0.00686 (-48.8%) |
| sharp offset 0.5 | 32 | 0.49331 (-23.8%) | 0.25237 (+3.3%) | 0.06937 (-27.1%) | 0.00805 (-39.9%) |
| sharp offset 0.5 | 64 | 0.52480 (-18.9%) | 0.23378 (-4.3%) | 0.05625 (-40.9%) | 0.00804 (-40.0%) |
| sharp offset 0.5 | 96 | 0.53158 (-17.8%) | 0.23367 (-4.4%) | 0.05659 (-40.6%) | 0.00793 (-40.8%) |
| sharp skin 96 | 64 | 0.54901 (-15.1%) | 0.25102 (+2.8%) | 0.07105 (-25.4%) | 0.00881 (-34.3%) |
| sharp skin 96 | 96 | 0.54211 (-16.2%) | 0.23176 (-5.1%) | 0.05361 (-43.7%) | 0.00765 (-42.9%) |
| sharp stretched | 64 | 0.54543 (-15.7%) | 0.24939 (+2.1%) | 0.07083 (-25.6%) | 0.00887 (-33.8%) |
| sharp tall | 64 | 0.59207 (-8.5%) | 0.26508 (+8.5%) | 0.09994 (+5.0%) | 0.01230 (-8.2%) |

### Signed differences

Each pair gives lift then drag. Grid change subtracts the preceding coarser grid with the same settings. Window change subtracts the preceding quarter.

| Wall and control | Cells/c | Mean error | Window change in mean | Grid change in mean |
| --- | ---: | ---: | ---: | ---: |
| diffuse | 16 | -0.18056 / +0.17593 | -0.01426 / -0.00100 | — |
| diffuse | 32 | -0.12533 / +0.11425 | +0.00734 / +0.00114 | +0.05523 / -0.06168 |
| diffuse | 64 | -0.09421 / +0.03092 | +0.00406 / +0.00040 | +0.03111 / -0.08333 |
| sharp | 16 | -0.20010 / +0.00717 | +0.00231 / +0.00068 | — |
| sharp | 32 | -0.14911 / +0.00854 | -0.00028 / -0.00003 | +0.05099 / +0.00137 |
| sharp | 64 | -0.09795 / +0.00670 | +0.00346 / +0.00038 | +0.05115 / -0.00184 |
| sharp | 96 | -0.10482 / -0.01258 | +0.00226 / +0.00034 | -0.00686 / -0.01928 |
| sharp | 128 | -0.10999 / -0.01342 | -0.00011 / +0.00001 | -0.00517 / -0.00084 |
| sharp Ulat 0.03 | 32 | -0.14615 / +0.00516 | -0.00050 / -0.00006 | — |
| sharp cut_volume | 32 | -0.14908 / +0.00855 | -0.00028 / -0.00003 | — |
| sharp cut_volume tall | 64 | -0.05490 / +0.02078 | +0.00103 / +0.00020 | — |
| sharp large | 32 | -0.11378 / +0.01655 | +0.00263 / -0.00018 | — |
| sharp large | 64 | -0.05853 / +0.01810 | +0.00157 / -0.00025 | +0.05525 / +0.00155 |
| sharp large | 96 | -0.07269 / -0.00563 | -0.00034 / -0.00044 | -0.01416 / -0.02373 |
| sharp large | 128 | -0.07675 / -0.00567 | -0.00030 / -0.00054 | -0.00406 / -0.00005 |
| sharp large skin 96 | 64 | -0.05843 / +0.01815 | +0.00160 / -0.00025 | — |
| sharp mass band | 32 | -0.14911 / +0.00854 | -0.00028 / -0.00003 | — |
| sharp mass global | 32 | -0.15566 / +0.00798 | -0.00002 / +0.00000 | — |
| sharp mass local | 32 | -0.14754 / +0.00013 | -0.00028 / -0.00003 | — |
| sharp offset 0.5 | 32 | -0.15369 / +0.00807 | +0.00033 / +0.00005 | — |
| sharp offset 0.5 | 64 | -0.12220 / -0.01052 | -0.00468 / -0.00066 | +0.03148 / -0.01858 |
| sharp offset 0.5 | 96 | -0.11542 / -0.01063 | -0.00508 / -0.00070 | +0.00679 / -0.00011 |
| sharp skin 96 | 64 | -0.09799 / +0.00672 | +0.00343 / +0.00038 | — |
| sharp skin 96 | 96 | -0.10489 / -0.01254 | +0.00217 / +0.00032 | -0.00690 / -0.01926 |
| sharp stretched | 64 | -0.10157 / +0.00509 | +0.00106 / -0.00035 | — |
| sharp tall | 64 | -0.05493 / +0.02078 | +0.00104 / +0.00020 | — |

### Periodic-height diagnostic

Values are for the sharp wall. The upstream columns compare vertical velocity at the recorded probe with the ideal row estimate above. Neither column is used in the coefficient calculation.

| Control | Cells/c | Height/c | Normal | Chordwise | Upstream w/U | Row estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sharp | 16 | 5 | 0.49446 | 0.13589 | 0.03732 | 0.04131 |
| sharp | 32 | 5 | 0.54427 | 0.12488 | 0.03697 | 0.04131 |
| sharp | 64 | 5 | 0.59346 | 0.11072 | 0.03939 | 0.04131 |
| sharp | 96 | 5 | 0.58214 | 0.09367 | 0.04009 | 0.04131 |
| sharp | 128 | 5 | 0.57692 | 0.09410 | 0.03942 | 0.04131 |
| sharp Ulat 0.03 | 32 | 5 | 0.54633 | 0.12089 | 0.03823 | 0.04131 |
| sharp cut_volume | 32 | 5 | 0.54430 | 0.12488 | 0.03697 | 0.04131 |
| sharp cut_volume tall | 64 | 10 | 0.63864 | 0.11397 | 0.05176 | 0.05374 |
| sharp large | 32 | 10 | 0.58049 | 0.12410 | 0.04936 | 0.05374 |
| sharp large | 64 | 10 | 0.63447 | 0.11224 | 0.05276 | 0.05374 |
| sharp large | 96 | 10 | 0.61499 | 0.09265 | 0.05343 | 0.05374 |
| sharp large | 128 | 10 | 0.61104 | 0.09358 | 0.05262 | 0.05374 |
| sharp large skin 96 | 64 | 10 | 0.63458 | 0.11227 | 0.05275 | 0.05374 |
| sharp mass band | 32 | 5 | 0.54427 | 0.12488 | 0.03697 | 0.04131 |
| sharp mass global | 32 | 5 | 0.53778 | 0.12592 | 0.03634 | 0.04131 |
| sharp mass local | 32 | 5 | 0.54375 | 0.11634 | 0.03905 | 0.04131 |
| sharp offset 0.5 | 32 | 5 | 0.53971 | 0.12553 | 0.03499 | 0.04131 |
| sharp offset 0.5 | 64 | 5 | 0.56577 | 0.09988 | 0.03841 | 0.04131 |
| sharp offset 0.5 | 96 | 5 | 0.57232 | 0.09813 | 0.03887 | 0.04131 |
| sharp skin 96 | 64 | 5 | 0.59343 | 0.11075 | 0.03938 | 0.04131 |
| sharp skin 96 | 96 | 5 | 0.58208 | 0.09373 | 0.04007 | 0.04131 |
| sharp stretched | 64 | 5 | 0.58956 | 0.11003 | 0.03934 | 0.04131 |
| sharp tall | 64 | 10 | 0.63861 | 0.11397 | 0.05176 | 0.05374 |

### Shedding and window sensitivity

Frequencies use the chord. The two bin indices count nominal cycles of lift and wake velocity in the final quarter. The crossing estimate uses complete lift periods only. The final column compares the mean lift over those periods with the full final-quarter result.

| Wall and control | Cells/c | Lift / wake bins | Lift Hz | Bin St | Whole cycles | Crossing St | Δ mean lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| diffuse | 16 | 7 / 7 | 54.69 | 0.5833 | 6 | 0.5587 | +0.00774 |
| diffuse | 32 | 8 / 8 | 62.50 | 0.6667 | 6 | 0.6337 | -0.00088 |
| diffuse | 64 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7315 | -0.00191 |
| sharp | 16 | 8 / 8 | 62.50 | 0.6667 | 7 | 0.6806 | -0.00038 |
| sharp | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7571 | +0.00056 |
| sharp | 64 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7692 | -0.00176 |
| sharp | 96 | 10 / 10 | 78.12 | 0.8333 | 9 | 0.8022 | -0.00189 |
| sharp | 128 | 10 / 10 | 78.12 | 0.8333 | 9 | 0.7984 | -0.00050 |
| sharp Ulat 0.03 | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7591 | +0.00017 |
| sharp cut_volume | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7571 | +0.00055 |
| sharp cut_volume tall | 64 | 9 / 9 | 70.31 | 0.7500 | 7 | 0.7391 | +0.00040 |
| sharp large | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7269 | -0.00274 |
| sharp large | 64 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7321 | -0.00210 |
| sharp large | 96 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7609 | +0.00090 |
| sharp large | 128 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7558 | +0.00062 |
| sharp large skin 96 | 64 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7320 | -0.00217 |
| sharp mass band | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7571 | +0.00056 |
| sharp mass global | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7444 | +0.00064 |
| sharp mass local | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7656 | +0.00119 |
| sharp offset 0.5 | 32 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7654 | +0.00137 |
| sharp offset 0.5 | 64 | 10 / 10 | 78.12 | 0.8333 | 9 | 0.7924 | +0.00235 |
| sharp offset 0.5 | 96 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7899 | +0.00269 |
| sharp skin 96 | 64 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7691 | -0.00172 |
| sharp skin 96 | 96 | 10 / 10 | 78.12 | 0.8333 | 9 | 0.8020 | -0.00185 |
| sharp stretched | 64 | 9 / 9 | 70.31 | 0.7500 | 8 | 0.7655 | -0.00141 |
| sharp tall | 64 | 9 / 9 | 70.31 | 0.7500 | 7 | 0.7390 | +0.00039 |

### Wall and pressure checks

For diffuse walls, slip is the maximum over the final quarter of the marker RMS divided by inlet speed. For sharp walls the column gives the maximum count of fallback links. The pressure probe is above quarter chord. The last column estimates the peak local density departure during the final quarter from gauge pressure.

| Wall and control | Cells/c | Slip or fallbacks | Probe RMS (Pa) | Peak density change |
| --- | ---: | ---: | ---: | ---: |
| diffuse | 16 | 0.582% | 1.470 | 0.408% |
| diffuse | 32 | 0.341% | 1.514 | 0.297% |
| diffuse | 64 | 0.171% | 0.849 | 0.248% |
| sharp | 16 | 0 | 0.195 | 0.205% |
| sharp | 32 | 0 | 0.561 | 0.235% |
| sharp | 64 | 0 | 0.650 | 0.231% |
| sharp | 96 | 0 | 0.529 | 0.228% |
| sharp | 128 | 0 | 0.544 | 0.227% |
| sharp Ulat 0.03 | 32 | 0 | 0.393 | 0.054% |
| sharp cut_volume | 32 | 0 | 0.561 | 0.235% |
| sharp cut_volume tall | 64 | 0 | 0.903 | 0.257% |
| sharp large | 32 | 0 | 0.728 | 0.247% |
| sharp large | 64 | 0 | 0.891 | 0.253% |
| sharp large | 96 | 0 | 0.752 | 0.245% |
| sharp large | 128 | 0 | 0.805 | 0.245% |
| sharp large skin 96 | 64 | 0 | 0.892 | 0.253% |
| sharp mass band | 32 | 0 | 0.561 | 0.235% |
| sharp mass global | 32 | 0 | 0.560 | 0.290% |
| sharp mass local | 32 | 0 | 0.457 | 0.228% |
| sharp offset 0.5 | 32 | 0 | 0.654 | 0.228% |
| sharp offset 0.5 | 64 | 0 | 0.543 | 0.227% |
| sharp offset 0.5 | 96 | 0 | 0.544 | 0.225% |
| sharp skin 96 | 64 | 0 | 0.650 | 0.232% |
| sharp skin 96 | 96 | 0 | 0.530 | 0.228% |
| sharp stretched | 64 | 0 | 0.670 | 0.230% |
| sharp tall | 64 | 0 | 0.903 | 0.257% |

The maximum difference between the reconstructed coefficients and the saved histories or statistics is 6.22e-15. Reintegration of 650 nodal frames gives maximum discrepancies of 1.47e-17 N in lift or drag and 2.64e-16 in pitching moment coefficient.

Across 6 paired runs from an earlier sharp-wall build, the maximum sample difference in lift or drag coefficient is 1.68e-14. Each pair counts once.
<!-- rigid-audit end -->

## Reproduction

Follow the [run and regeneration instructions](rigid.md#reproduction).
Generate the section inputs at 16, 32, 64, 96 or 128 cells per chord,
with `section` in place of `fixed-re1000`. Select `section-half-cell`,
`section-half-dt` and `section-large` for the controls.
The study JSON records the original case directory names. The historical
`link-section-` series corresponds to the generator's
`sharp-rec-rad-section-` prefix.
