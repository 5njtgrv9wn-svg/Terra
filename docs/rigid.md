# A fixed finite wing at five degrees

**The sharp wall gives a nearly steady force history, with a substantial
remaining bias.** Increasing the resolution from 16 to 24 cells per chord
moves the mean drag error from +13.0% to +10.4% and the mean lift error
from −6.2% to −10.6%. Both quantities move more than their changes between
the last two sampling windows. The original diffuse wall with radiation
outlet misses lift by 90.4% at 16 cells per chord. This control limits the
accuracy we can claim for aerodynamic loads on an [elastic wing](wing.md).

![Mean forces and residual fluctuations on the finite wing](figures/rigid.png)

## Reference and boundary conditions

The [original plan](protocol.md#physical-time-flow) specifies
a rectangular NACA 0012 wing at chord Reynolds number 1,000, with
full aspect ratio 2.5. Pandi and Mittal call this semi-aspect ratio
1.25. Their [Appendix A.2.3, Table 4](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/89532D26BB6472B4C5AAC43E0B9B75CD/S0022112023000800a.pdf/div-class-title-streamwise-vortices-cellular-shedding-and-force-coefficients-on-finite-wing-at-low-reynolds-number-div.pdf#page=35)
reports **steady** flow. Tests M6 and M7 change the number of sections
along the half wing from 59 to 116. Lift and drag change from 0.154 and
0.122 to 0.153 and 0.123. We compare with M7. Each reference change
is 0.001 in magnitude. These are numerical comparisons without a stated
experimental uncertainty.

The [reference domain and boundary conditions](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/89532D26BB6472B4C5AAC43E0B9B75CD/S0022112023000800a.pdf/div-class-title-streamwise-vortices-cellular-shedding-and-force-coefficients-on-finite-wing-at-low-reynolds-number-div.pdf#page=5)
and the [Terra inputs](../cases/wing-rigid.json) differ as follows.
Distances are in chords relative to the nominal leading edge or tip.

| Quantity | Reference | Terra baseline | Terra large option |
| --- | --- | --- | --- |
| Upstream and downstream | 4.5 and 15.5 | 2.5 and 6.5 | 4.5 and 15.5 |
| Total height | 10 | 5 | 10 |
| Distance beyond each tip | 3 | 1.75 | 3 |
| Span model | Symmetric half wing | Full wing | Full wing |
| Top, bottom and outer span | Slip / symmetry | Periodic | Periodic |
| Exit | Zero stress vector | Radiation | Radiation |

The paper uses incompressible, stabilized finite elements fitted to the
wall. Terra resolves both exposed tips on a uniform weakly compressible
lattice. The exposed end at $y=0$ has no aerodynamic end plate. The
nominal airfoil follows the [NASA scaled section](https://tmbwg.github.io/turbmodels/naca0012_val.html)
with cosine-spaced stations, small end trims and a maximum discrete
thickness of $0.11892c$. The [geometry](../terra/mesh.py) uses 32 chord,
32 span and four thickness intervals. The untrimmed nose radius inferred
from the square-root term is $0.01573c$, about a quarter lattice spacing
at 16 cells per chord. The two-dimensional [section study](section.md)
quantifies the flat caps retained on refinement. The reference does not
specify an identical cap treatment.

## Reading the controls

ASTRA uses zero subgrid viscosity here. Unless labelled otherwise,
the collision is recursive, the exit uses radiation conditions and
the lattice speed is 0.06. The diffuse wall uses the Roma kernel and
six forcing iterations. The sharp wall intersects lattice links
with the triangulated skin. Changing the wall or the exit is a
sensitivity test added after the original coarse result.

At 16 cells per chord the first diffuse, regularized run with the open
exit has RMS drag 0.29158, larger than the mean. The RMS fluctuation
of gauge pressure above quarter chord reaches 261 Pa against a dynamic
pressure of 33.75 Pa. With the same collision and a radiation exit the
fluctuation falls to 0.397 Pa. The open case fails the steady-flow
check. Changing the exit alone leaves a major mean-force error.
Moving to recursive collision with the same diffuse wall still gives
low lift and excessive drag. The sharp treatment improves both at the
tested coarse resolutions.

A finite nonzero FFT bin in a decaying history cannot establish
shedding. The nominal frequency spacing for the six-transit late
window is 15.625 Hz, or $\Delta St=1/6$. The sharp 24-cell result has
RMS lift about $3\times10^{-5}$ over this window, down from
$5\times10^{-4}$ in the preceding six transits. The lift and wake
peaks occupy different bins. The fine reference supplies no nonzero
fluctuation or frequency target. The plotted logarithmic axes make small
residuals visible.

The [mass correction controls](wall-controls.md) repeat the 16-cell case
with three changes to the return of wall mass. Their labels identify
experimental builds. They are excluded from the grid trend in the figure.

## Independent load checks

The wing has chord $c=0.08$ m and span $b=0.20$ m. At density 1.2 kg/m³
and speed 7.5 m/s the reference force $\rho U^2bc/2$ is 0.54 N.
The [audit](../tools/rigid_audit.py) reads dimensional $+z$ lift and
$+x$ drag at every physical step, checks sampling time and divides by this
force. On saved frames it separately sums nodal reactions and evaluates
the moment about quarter chord, $\sum [z F_x-(x-c/4) F_z]$. The geometry
check projects the nodes back into chord coordinates, checks their span
and counts both end faces. This tests load integration and units.
Both sums derive from the same flow, so agreement cannot establish the
accuracy of the wall stress.

For the additional `skin_panels` control, the [independent fluid
surface](../terra/profile.py) closes at the actual nose and trailing
edge of the scaled profile. The solid still uses its trimmed mesh.
The audit checks that the saved transfer preserves constant fields and
positions. It computes volume from the fluid triangles by integrating
the flux of $(x/2,0,z/2)$, whose divergence is one. The same calculation
applies to an open periodic extrusion because the omitted span faces
carry zero flux. The script compares that volume to the complete sharp
wall history. This is a sensitivity to both the cap and panel placement.

The sharp boundary also reports the net mass defect of interpolated
reflections before a rest-population correction. Its signed mean as
a fraction of $\rho Ubc$ per unit time is +2.79% at 16 cells per chord
and +1.03% at 24 for this wing. The global correction carries no
momentum. A small corrected balance cannot exclude local pressure or
wall errors. The study JSON includes both quantities.

With a three-transit ramp, we retain 24 transits in all baseline runs.
Report means and population RMS about each mean over $(18,24]$ and compare
to $(12,18]$ in $tU/c$. The pressure and wake spectra use the
[same estimator](section.md#window-and-grid-checks) as the section.
Local gauge pressure gives a density departure $|p|/(\rho c_s^2)$ with
lattice sound speed $c_s=\Delta x/(\sqrt{3}\,\Delta t)$. Freestream
Mach number is $\sqrt{3}U_\mathrm{lat}$, and the relaxation time
is $0.5+3 N U_\mathrm{lat}/Re_c$ in lattice steps.
The peak over stored volume samples includes startup and can be much
larger than the late single-probe value. For example, the sharp
24-cell case reaches 11.7% over sampled volumes and 0.12% in the late
probe history.

The [study data](studies/rigid.json) include measured duration, grid,
both averaging windows, spectral bins, load checks and file hashes.
Grid and window changes quantify distinct sensitivities. They cannot
provide an independent-sample confidence interval or justify a
Richardson extrapolation here. Percentages below use M7.

## Results

<!-- rigid-audit begin -->
| Wall and control | Cells/c | Mean lift | Mean drag | RMS lift | RMS drag |
| --- | ---: | ---: | ---: | ---: | ---: |
| diffuse | 16 | 0.01462 (-90.4%) | 0.22364 (+81.8%) | 0.00249 | 0.00030 |
| diffuse | 24 | 0.07340 (-52.0%) | 0.17905 (+45.6%) | 0.00147 | 0.00020 |
| diffuse open regularized | 16 | 0.19147 (+25.1%) | 0.24407 (+98.4%) | 0.07777 | 0.29158 |
| diffuse regularized | 16 | 0.01740 (-88.6%) | 0.22841 (+85.7%) | 0.00169 | 0.00044 |
| sharp | 16 | 0.14355 (-6.2%) | 0.13894 (+13.0%) | 0.00004 | 0.00003 |
| sharp | 24 | 0.13676 (-10.6%) | 0.13584 (+10.4%) | 0.00003 | 0.00003 |
| sharp 2:1 28,16,26 to 80,80,54 | 16 | 0.14292 (-6.6%) | 0.13877 (+12.8%) | 0.00004 | 0.00003 |
| sharp 2:1 42,24,40 to 120,120,80 | 24 | 0.13684 (-10.6%) | 0.13586 (+10.5%) | 0.00003 | 0.00003 |
| sharp mass band | 16 | 0.14355 (-6.2%) | 0.13894 (+13.0%) | 0.00004 | 0.00003 |
| sharp mass global | 16 | 0.08931 (-41.6%) | 0.13051 (+6.1%) | 0.00007 | 0.00004 |
| sharp mass local | 16 | 0.13705 (-10.4%) | 0.15926 (+29.5%) | 0.00004 | 0.00003 |

### Signed differences

Each pair gives lift then drag. Grid change subtracts the preceding coarser grid with the same settings. Window change subtracts the preceding quarter.

| Wall and control | Cells/c | Mean error | Window change in mean | Grid change in mean |
| --- | ---: | ---: | ---: | ---: |
| diffuse | 16 | -0.13838 / +0.10064 | -0.01289 / -0.00289 | — |
| diffuse | 24 | -0.07960 / +0.05605 | -0.00829 / -0.00215 | +0.05878 / -0.04458 |
| diffuse open regularized | 16 | +0.03847 / +0.12107 | +0.00705 / -0.02765 | — |
| diffuse regularized | 16 | -0.13560 / +0.10541 | -0.00742 / -0.00336 | — |
| sharp | 16 | -0.00945 / +0.01594 | -0.00063 / -0.00049 | — |
| sharp | 24 | -0.01624 / +0.01284 | -0.00053 / -0.00049 | -0.00679 / -0.00310 |
| sharp 2:1 28,16,26 to 80,80,54 | 16 | -0.01008 / +0.01577 | -0.00062 / -0.00048 | — |
| sharp 2:1 42,24,40 to 120,120,80 | 24 | -0.01616 / +0.01286 | -0.00053 / -0.00049 | — |
| sharp mass band | 16 | -0.00945 / +0.01594 | -0.00063 / -0.00049 | — |
| sharp mass global | 16 | -0.06369 / +0.00751 | -0.00098 / -0.00065 | — |
| sharp mass local | 16 | -0.01595 / +0.03626 | -0.00077 / -0.00062 | — |

### Wall and pressure checks

For diffuse walls, slip is the maximum over the final quarter of the marker RMS divided by inlet speed. For sharp walls the column gives the maximum count of fallback links. The pressure probe is above quarter chord. The last column estimates the peak local density departure during the final quarter from gauge pressure.

| Wall and control | Cells/c | Slip or fallbacks | Probe RMS (Pa) | Peak density change |
| --- | ---: | ---: | ---: | ---: |
| diffuse | 16 | 0.585% | 0.335 | 0.136% |
| diffuse | 24 | 0.398% | 0.441 | 0.101% |
| diffuse open regularized | 16 | 0.857% | 260.996 | 6.190% |
| diffuse regularized | 16 | 0.582% | 0.397 | 0.125% |
| sharp | 16 | 0 | 0.508 | 0.127% |
| sharp | 24 | 0 | 0.508 | 0.120% |
| sharp 2:1 28,16,26 to 80,80,54 | 16 | 0 | 0.506 | 0.127% |
| sharp 2:1 42,24,40 to 120,120,80 | 24 | 0 | 0.507 | 0.120% |
| sharp mass band | 16 | 0 | 0.508 | 0.127% |
| sharp mass global | 16 | 0 | 0.481 | 0.192% |
| sharp mass local | 16 | 0 | 0.505 | 0.090% |

The maximum difference between the reconstructed coefficients and the saved histories or statistics is 8.05e-16. Reintegration of 187 nodal frames gives maximum discrepancies of 1.78e-15 N in lift or drag and 8.12e-16 in pitching moment coefficient.
<!-- rigid-audit end -->

## Reproduction

Use an environment with the plot dependencies installed. To redraw
the figures and regenerate the tables from the compact data alone,
run the following from the repository root.

~~~sh
python tools/rigid_audit.py --studies docs/studies --out docs --update
~~~

To run new comparisons, follow the repository's ASTRA build instructions.
Generate inputs in new directories, then select individual cases according
to the available memory and time. The matrix also writes unrelated cases.
The following example runs only two fixed controls.

~~~sh
python tools/wing_matrix.py --levels 16 24 32 --boundary radiation --collision recursive --wall sharp --out runs/sharp-inputs
python tools/wing_matrix.py --levels 16 24 32 --boundary radiation --collision recursive --wall diffuse --out runs/diffuse-inputs
terra run runs/sharp-inputs/sharp-rec-rad-fixed-re1000-16.json --out runs/sharp-rec-rad-fixed-re1000-16
terra run runs/diffuse-inputs/rec-rad-fixed-re1000-16.json --out runs/rec-rad-fixed-re1000-16
python tools/rigid_audit.py --runs runs --study rigid
~~~

For the two early diffuse controls, use the regularized collision and
either open or radiation boundaries. Pass the names as separate
arguments to the matrix generator. The analysis recognizes completed
directories whose names contain `fixed-re1000` or `section`. It checks
the input, duration, status, histories and saved nodal fields. It skips
timing pilots and unfinished jobs. Generate the two types of control
before updating both documents from raw runs.

~~~sh
python tools/rigid_audit.py --runs runs --out docs --update
~~~

Run this in a tree containing the full set of original and new outputs.
The command replaces both study files from locally present runs. For
one comparison use `--study section` or `--study rigid`. Without `--out`
or `--update` the script writes into `runs/rigid-audit` and leaves these
documents unchanged.
