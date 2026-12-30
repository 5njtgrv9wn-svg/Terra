# How much does subgrid viscosity change the AGREE loads?

This follow-up holds the section, sharp wall, grid, flow, time step and
angle history fixed at 40 cells per chord. It compares the original
Smagorinsky calculation with a wall-adapting local eddy-viscosity model
(WALE). We chose the low-incidence static point and the developed
pitching cycle after seeing the [baseline errors](agree.md). Neither
closure coefficient was fitted to the data.

![Viscosity ratios and load estimates with matched pressure samples](figures/agree-closure.png)

## Static result

WALE reduces the median viscosity ratio at cut-link sites from 119 to
0.074. The pressure lift rises by about 48%, but still reaches only
**18.9% of the measured lift**. A large reduction in the modeled
viscosity near this section therefore leaves most of the lift deficit.

| Estimate at 4.18185° | Lift | Drag | Quarter-chord moment |
| --- | ---: | ---: | ---: |
| Measured pressure | 0.67425 | 0.01407 | −0.06806 |
| Smagorinsky, extrapolated pressure | 0.08618 | 0.04063 | −0.00345 |
| WALE, extrapolated pressure | 0.12748 | 0.03125 | −0.00905 |
| Smagorinsky, total reaction | 0.08223 | 0.11403 | +0.00269 |
| WALE, total reaction | 0.12430 | 0.07813 | −0.00140 |

The total reaction uses every step. Sampling it on the pressure
schedule changes each reported mean coefficient by at most
$2.2\times10^{-5}$. The four-block lift ranges from extrapolated
pressure are 0.01895 and 0.00414 for Smagorinsky and WALE. The
between-model change exceeds both ranges, but the models share the
same coarse representation of the nose and the boundary layer.

| Static contact sites, $\nu_t/\nu$ | Mean | Median | 90th percentile | Maximum | Fraction above 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smagorinsky | 130.54 | 119.14 | 243.97 | 298.75 | 56.0% |
| WALE | 3.96 | 0.0739 | 9.59 | 109.16 | 1.0% |

Each row pools 80,000 site samples. The first and second exterior rings
give medians of 105.36 and 49.96 for Smagorinsky, versus 0.358 and 2.71
for WALE. Even in this static case the mean WALE value at contact
greatly exceeds the median because of the upper tail.

The cut-site estimate gives pressure drag coefficients of 0.0630 and
0.0516 respectively. Switching from the cut sites to extrapolation
changes the estimated drag by 0.0224 and 0.0203, more than the
0.0094 change between the extrapolated results of the two closures.
The pressure projection matters appreciably for drag. All four
pressure projections give lift below 0.13 with either closure.

## Pitching result

The Smagorinsky replay reproduced the original reaction history bit
for bit. The mean work is +0.1496 J using every step, versus +0.1528 J
from the more sparsely sampled primary foil. The two images agree
to better than $10^{-8}$ J in mean work. Most of that small difference
therefore comes from the coarser integration schedule.

The pressure estimate is much more sensitive. The nearest cut-link
sites give +0.142 J and the 1.5h contour gives +0.146 J. Moving the
contour out to 2.5h raises the result to +0.235 J. The extrapolated
combination of the two contours gives only +0.0135 J. In three of the
six cycles that estimate is negative. The agreement of two of the
projections with total work does not establish a reliable separation
of viscous and pressure work.

### Rejected pitch history

WALE stopped during the first pitch ramp, before any scored cycle.
There is **no WALE pitch work** from this comparison. The original
command failed between its 20,000- and 25,000-step log messages.
We preserved its incomplete output and replayed the same trajectory
with [a separate recorder](../tools/agree_prefix.py) which saves every
accepted load and a standard checkpoint immediately before rejection.
The recorder checks that the attempt did not advance the step counter.
It finds the first rejected step at **22,168 of 89,659** (0.77391 s).
The scoring interval would have begun at step 40,556.

The [WALE predictor](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/flow.cpp#L259-L295)
first streams the last postcollision populations. Before reconstructing
the current wall links it checks the bulk flow. For an independent test,
shift each saved population along its own D3Q19 direction, then recompute
density, velocity and the trace-free central second moment. Exclude the
two imposed axial planes and the previous solid and contact sites.
The previous cut positions must reproduce the recorded site and link
counts. The [native bounds](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/lattice.h)
require a density ratio strictly between 0.5 and 1.5, lattice speed below
0.2 and a stress Frobenius norm below one. WALE additionally requires a
finite nonnegative eddy viscosity. The independent test checks the
first three limits. A sample from the accepted state can be within
all bounds even when the next pull fails.

The exception mentions low Mach, but the failed bound is **stress**.
The maximum lattice speed on the tested pull was 0.12331 and the
density ratio ranged from 0.97462 to 1.01018. Just one tested site
exceeded the stress bound. Its zero-based index was (241, 0, 63),
at $x/c=3.525$ downstream of the pivot, 116 grid intervals from the
nearest wall contact site.

**Post hoc spanwise symmetry check.** A single span plane can carry a
spanwise velocity even though it cannot resolve a spanwise gradient.
With the prescribed planar flow and planar motion, the solution should
retain symmetry under reversal of the span direction. Recompute the
stress $A$ directly from the local populations at the failed site.
The fraction of $A:A$ in the two components that change sign under
this reversal is $2(A_{xy}^2+A_{yz}^2)/(A:A)$.

| Local quantity, lattice units | Step 22,167 after collision | Incoming for 22,168 |
| --- | ---: | ---: |
| Spanwise velocity | −0.03665 | −0.04896 |
| $A_{xy}$ | 0.60387 | 0.71324 |
| Stress norm | 0.85591 | 1.00901 |
| Spanwise-odd fraction | 99.56% | 99.94% |
| Minimum population | −0.15129 | −0.13990 |

The nominal inflow in lattice units is 0.0500. Over the last accepted
wake, $1\le x/c<5$ relative to the pivot, 510 of 46,080 sites already
had at least one negative population. Spanwise velocity reached
$2.19U$ locally, with RMS $0.0608U$ across this wake. These departures
from planar symmetry show that the pre-stop flow is already unreliable.
The location of the failed bound cannot establish where this numerical
disturbance originated. The two reflected bodies check symmetry across
the **tunnel width**, a different symmetry.

In a separate [stress-blend comparison](agree-hrr.md), the same
unblended history and rejection recur on a newer build. Enabling
the blend allows completion but gives negative mean pitch work.

## Conditions

* At 4.18185° and $Re=500\,000$, compare the mean pressure lift,
  drag and quarter-chord moment with the independent wind-tunnel
  measurements. Use the final $20c/U$ in the wide domain.
* At $Re=580\,000$, use the measured angle history on the nominal
  3.5 Hz clock and the reflected tunnel. Compare fluid work with
  the inferred +3.418 J per cycle over 1.37 m span. The reference
  torque was reconstructed from the rig equation. As in the
  [main comparison](agree.md#loads-and-scoring-protocol), the score
  uses all committed steps of the final six cycles and the moment
  about the elastic axis.

We rerun both conditions under Smagorinsky with the diagnostic probes
enabled. The tool requires exact agreement of the floating-point bits
in all three original arrays, including the full reaction, static
pressures and field checks. WALE uses the same body positions, velocities
and sample times. Its historical cut counts and occupancy changes have
to match. The checks compare the power from the body loads with ASTRA's
wall work each step. The [summary](studies/agree-closure.json) retains
the source, case and output digests.

## Where the model acts

The viscosity is read from the committed collision field in m²/s.
Divide by the molecular kinematic viscosity
$\nu=1.54310\times10^{-5}$ m²/s. It is a constitutive coefficient.
The local stress and dissipation also depend on strain. Neither the
largest ratio nor a mean of the ratios measures the energy lost by the
moving foil.

The [Smagorinsky formulation](https://arxiv.org/abs/comp-gas/9401004)
in [ASTRA](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/METHOD.md#collision-and-sgs-closure)
uses $\nu_t=(0.16h)^2|S|$, with the local strain estimated from
nonequilibrium stress. If a resolved shear were $U/h$, this would give
$\nu_t/\nu=0.16^2 Re/40$, or 320 at the static condition. This is a
dimensional scale for that assumed shear.

For WALE we use $C_w=0.5$ as in [Nicoud & Ducros, equation 13
and §3.1](https://www.gibbs.science/teaching/les/handouts/nicoud_ducros_1999.pdf#page=13).
With $G=\nabla u$, let $S$ be its symmetric part and $D$ the traceless
symmetric part of $G^2$ formed with a matrix product. Then

$$
\nu_t=(0.5h)^2 \frac{(D:D)^{3/2}}{(S:S)^{5/2}+(D:D)^{5/4}}.
$$

Use zero if $D=0$. [The implementation](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/WALE.md)
uses spatial secants between streamed velocities or prescribed wall
velocities at axis-aligned cuts. WALE gives zero for pure shear and
can give a substantial viscosity in rotating flow. It does not impose
a measured shear stress at this wall. The one periodic span plane
forces the spanwise derivative to zero. In strictly two-dimensional
incompressible motion, the in-plane $2\times2$ gradient has trace
zero and squares to $-\det(G_{2D})I_2$. The three-dimensional deviator
therefore gives $D:D=2\det(G_{2D})^2/3$. This special limit and the
under-resolved nose preclude treating these distributions as a test of
three-dimensional near-wall scaling.

As a dimensional check, the molecular diffusion length over one
chord travel time is $\ell=\sqrt{\nu c/U}=c/\sqrt{Re}$, or 0.707 mm
at this static point. We computed the shortest distance from each
contact site to any physical surface panel at the same incidence.

| Cells/chord | $Uh/\nu$ | $\ell/h$ | Median clearance / $h$ | Sites within $\ell$ |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 25,000 | 0.0283 | 0.654 | 1 of 50 |
| 40 | 12,500 | 0.0566 | 0.627 | 5 of 100 |
| 80 | 6,250 | 0.1131 | 0.603 | 18 of 192 |

These are geometry calculations. We ran the paired closures only at
40 cells/chord. The length gives a scale for molecular diffusion,
without estimating boundary-layer thickness, transition or wall
stress. A few links with very small clearance cannot resolve a
wall-normal velocity profile.

For each snapshot, count each exterior lattice site that sends a cut
link once, even where several directions intersect the wing. The next
two rings add exterior sites one and two eight-neighbor steps from
this first set. The sets are disjoint. They have no fixed wall-normal
distance. The moving survey uses the original foil only. Each site at
each sampled time carries equal weight in the pooled statistics. The
figure gives the fraction at or above each positive histogram edge.
The summary includes zero counts and exact pooled percentiles. Each
histogram bin contains its lower edge and excludes the next edge. The
last bin includes all values above its edge.

## Reconciling pressure estimates with reaction

Four pressure projections use the same committed SI gauge pressure.
The total reaction also contains viscous, moving-boundary and numerical
contributions. Its difference from a pressure estimate cannot be
assigned exclusively to skin friction.

* **Cut** sums pressure at exterior lattice sites which send links
  to the wall. For a direction $\mathbf d$ pointing from fluid toward
  the solid, its zero-velocity isotropic equilibrium contribution to
  force per span is $6w_q h p_i\mathbf d$. This follows from a pair
  of reflected populations and $c_s^2=1/3$ in lattice units. Projecting
  D3Q19 onto the one span plane gives weight $\beta=2/3$ for an axial
  direction and $1/6$ for a diagonal. Use the exterior site's arm,
  since shifting the point along the force direction leaves the
  torque unchanged. The contact geometry is reconstructed from the
  moving two-dimensional contour, including links across a thin region
  where neither endpoint is solid. The program checks the native
  site and directed link counts at every sample. Constant gauge
  pressure must cancel in both force and torque. This construction
  uses the current pressure on both legs of an idealized reflection.
  The actual wall update streams and interpolates populations at
  distinct times. The cut estimate is therefore only a pressure
  diagnostic, without an exact split of the numerical wall impulse.
* **1.5h and 2.5h** use two Gauss points on each panel. Bilinear
  interpolation at the corresponding outward distance gives $p_1$
  and $p_2$. Integrate each with the actual panel's normal, length
  and moment arm. No solid donor is allowed.
* **Wall** uses $2.5p_1-1.5p_2$, the baseline extrapolated estimate.
* **Load** uses the complete primary-body reaction at these same
  times. The open diamonds give the main score for each closure,
  using every time step and, in the tunnel, the mirror average.

Cut-site pressure has a geometric bias even for a smooth field. For
a convex section and affine $p=p_0+\mathbf g\cdot\mathbf x$, a lattice
line crossing $m$ occupied nodes has two exterior donors separated by
$m+1$ intervals. For one of the four undirected axes, let $k_d$ count
the directed intercepted links in both senses in that projection,
with multiplicity one per donor direction. If $N$ sites are occupied,
summing the two donor pressures with their opposite directions gives

$$
\mathbf F_{\rm cut}/b=-h^2\sum_d\beta_d
\left(N+\frac{k_d}{2}\right)\mathbf d\mathbf d^T\mathbf g.
$$

The exact continuum value per span is $-A\mathbf g$ for enclosed area
$A$. The pressure tests verify the discrete identity on rectangles,
including one thinner than a cell with no occupied nodes, and check
the continuum integral separately on the panel projection. Agreement
of the cut-site formula with its own identity cannot certify the
physical wall pressure.

For the actual 40-cell static section there are 180 occupied sites.
The directed projected counts are 18, 80, 86 and 74 in the $x$, $z$,
$(1,1)$ and $(1,-1)$ families. Thus a purely axial pressure gradient
produces **10.7% excess axial force** in the cut projection. A vertical
gradient produces **22.2% excess vertical force**. These numbers refer
only to the affine test. At 20 cells/chord the corresponding excesses
are 25.2% and 48.9%, falling to 5.82% and 11.8% at 80 cells/chord.
The extrapolated panel method used for the main comparison has a
different stencil. There is no basis for applying these factors to
the separated airfoil flow or the integrated reaction.

The static cut projection uses 100 distinct exterior sites, with
454 directed D3Q19 links including spanwise multiplicities. The two
remote stencils use 201 and 208 sites. They share 114 sites, and
69 of the nearer and four of the farther sites also contribute to
Cut. All four of the latter contribute to all three methods. Their
union has 326 sites. A different pressure projection therefore
provides a sensitivity test on the same fluid field.

The static pressure and reaction comparison uses 800 equally spaced
snapshots, one per 20 steps. Blocks are consecutive groups of 200.
The dynamic survey rounds each of 256 equally spaced phase locations
per cycle to the nearest time step. Recover the primary reaction from
the two-body mean plus half the signed mirror difference. Transfer
all moments from the moving quarter chord to the elastic axis before
integrating work. The analysis checks the surveyed reaction against
the raw history and separates the effects of sparse integration and
mirror averaging. The sampled pressure histories cannot recover
variations above their sampling frequency.

## Reproduce

First follow the [baseline procedure](agree.md#reproduce) for the
reference inputs and the original static4 and orbit cases at 40
cells per chord. Keep the same ASTRA binary and driver files. From
the same Terra environment run the following on one worker.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_agree.py tests/test_agree_closure.py tests/test_agree_prefix.py
for condition in static4 orbit
do
    for model in smagorinsky wale
    do
        if [ "$condition-$model" = orbit-wale ]; then continue; fi
        nice -n 19 python -m tools.agree_closure run \
            "runs/agree/results/$condition-40" \
            "runs/agree/closure/$condition-40-$model" --model "$model"
    done
done
if nice -n 19 python -m tools.agree_closure run runs/agree/results/orbit-40 \
    runs/agree/closure/orbit-40-wale --model wale
then
    python -m tools.agree_closure_report runs/agree/results runs/agree/closure \
        --summary runs/agree/closure-summary.json --figure runs/agree/closure.png
else
    nice -n 19 python -m tools.agree_prefix runs/agree/results/orbit-40 \
        runs/agree/closure/orbit-40-wale runs/agree/trace/H-trace
    python -m tools.agree_closure_report runs/agree/results runs/agree/closure \
        --rejection runs/agree/trace/H-trace \
        --summary runs/agree/closure-summary.json --figure runs/agree/closure.png
fi
```

The survey archive stores per-snapshot counts, spatial statistics
and coefficients, without the full flow fields. The exact replay
reuses the baseline history. WALE saves its own history. For an
individual two-model check use `python -m tools.agree_closure compare`
with both output directories and `--summary FILE`. Pilot-only and
incomplete cases are rejected. The explicit `--rejection` path requires
the matching incomplete WALE directory and a confirmed WALE predictor
stop on the same build. It reports the rejection separately. The first
step outside a bound can differ on other systems.

Reference data and derived comparisons are adapted from Dimitris
Gkiolas and Marinos Manolesos, *Experimental Database of Gust Induced
Stall Flutter*, [AGREE v2, Zenodo (2026)](https://doi.org/10.5281/zenodo.21827701),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected one static incidence, integrated the reconstructed
experimental loop, prescribed the angle and calculated the numerical
differences and viscosity distributions.
