# What happens when the tunnel walls reflect every step?

The [AGREE comparison](agree.md) uses a foil and its reflection to
represent slip walls. That construction failed the prescribed symmetry
test at 80 cells per chord. This follow-up models one foil and enforces
the two reflection planes explicitly. It keeps the same nominal lattice
speed, time step, fluid properties, motion, surface, outlet, closure and
six-cycle scoring window at each resolution.

The explicit walls pass the numerical checks at both resolutions.
At 80 cells per chord the mean fluid work reaches **9.48% of the
inferred experimental work**. Individual cycles vary widely. Even
the largest positive cycle falls well short of the damping loss.

![Symmetry of the duplicated domain and independent single-foil work](figures/agree-slip.png)

## Results from one foil

| Quantity | 40 cells/chord | 80 cells/chord |
| --- | ---: | ---: |
| Mean fluid work per cycle, J | +0.1496 | +0.3241 |
| Smallest and largest cycle, J | −0.046 to +0.312 | −1.537 to +1.123 |
| Mean fluid power less nominal damping loss, W | −11.20 | −10.59 |
| Elastic-axis moment amplitude / reference, first harmonic | 0.119 | 0.318 |
| Phase error of that harmonic | +31.8° | +34.5° |
| RMS error in phase-mean moment coefficient | 0.211 | 0.198 |
| Peak sampled lattice Mach in these cycles | 0.211 | 0.308 |
| Peak sampled density change relative to ambient | 2.15% | 4.75% |

Over the 1.37 m span the inferred loop gives +3.418 J per cycle.
Nominal damping costs 3.350 J on the prescribed motion. At 80 cells
per chord the six successive fluid works in joules are +0.194,
+0.481, −1.537, +0.950, +1.123 and +0.734. The first three average
−0.288 J, the last three +0.936 J. The change in the mean between
these halves exceeds the change between grids. A positive six-cycle
mean alone gives weak evidence about the sign of the long-time work.

The [work decomposition](agree.md#additional-diagnostics-after-the-first-grid)
also changes with the grid.

| Contribution, J per cycle | 40 cells/chord | 80 cells/chord |
| --- | ---: | ---: |
| Moment about the moving quarter chord | +0.0494 | −0.1820 |
| Lift acting through its arm | +0.1027 | +0.5043 |
| Drag acting through its arm | −0.0025 | +0.0019 |

For the first harmonic, divide the complex moment by the complex
angle. The in-phase component changes from −19.81 to −53.78 N m/rad.
The component in phase with angular velocity, after dividing by
$2\pi f$, changes from +0.263 to +0.591 N m s/rad. The corresponding
value from the reconstructed torque is +5.880 N m s/rad. These
numbers apply to forced motion. They do not predict free growth.

The finer grid shows a larger sampled density excursion as well as
more variable loads. Short sampling windows, lattice compressibility,
two-dimensional separation, and insufficient wall resolution still
limit interpretation. Reflection enforces a slip boundary. It does
not include the tunnel wall boundary layers or end leakage. These
histories lack a separate spanwise-velocity diagnostic. The
[spanwise instability in a different closure](agree-closure.md#rejected-pitch-history)
shows why a tunnel symmetry check alone cannot establish planar flow.

## Diagnosing the rejected calculation

In the doubled periodic domain the two flows start from symmetric
conditions. The discrete immersed geometry and floating-point operations
do not guarantee that symmetry will survive. Once the responses diverge,
the plane between the bodies can pass fluid. Averaging the two forces
does not restore an impermeable wall.

At 80 cells/chord the discrepancy grew before the scoring interval.
The first pitching cycle brings the motion up to full amplitude.

| Interval | RMS difference of $C_{M,e}$ | RMS normal velocity / $U$ |
| --- | ---: | ---: |
| Second half of fixed hold | $7.4\times10^{-8}$ | $4.2\times10^{-9}$ |
| Pitch cycle 1 | $9.5\times10^{-6}$ | $1.0\times10^{-6}$ |
| Pitch cycle 2 | 0.0021 | 0.00034 |
| Pitch cycle 3 | 0.064 | 0.012 |
| Scored cycles 4–9 together | 0.122 | 0.113 |

The individual windows are a post hoc check. The original 0.01
limits apply to cycles 4–9 together. The two separate six-cycle mean
works are +0.214 and +0.734 J. Their difference reflects the failure of
the wall approximation. These values provide no evidence of convergence
to the inferred experimental +3.418 J.

## The single-foil control

The physical span plane is one lattice step wide. The first and
last physical rows in the thickness direction are at $z=-0.9+h/2$
and $z=0.9-h/2$ in meters, with $h=c/n$. At each end we append two
nonphysical rows. After initialization and every committed step, copy
the two adjacent physical rows in mirror order, swapping each direction
$(d_x,d_y,d_z)$ with $(d_x,d_y,-d_z)$. Reflect the scalar subgrid
viscosity as well. The station along the tunnel and the tangential
components stay fixed at the copy. Subsequent diagonal streaming still
advances along the tunnel. This extends the
[specular reflection rule of Kuo & Chen, §4](https://doi.org/10.1016/j.compfluid.2008.09.008)
to a halfway plane with D3Q19 directions.

A single layer suffices for the lattice stream. Two layers cover the
[two transverse outlet passes](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/radiation.h).
Thus cells outside the tunnel can be discarded and regenerated each
step. The scheme preserves outgoing mass and tangential momentum at the
two planes. Only the normal momentum reverses. The symmetry condition
itself sets normal velocity to zero. Passing the normal velocity check
tests the implementation alone.

This is an **experimental research driver**. It copies the committed
arrays in memory through a private interface on
[ASTRA f8b988c](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les).
It requires the exact source tree and library checksums, checks the ABI
and verifies the order of fields, directions and positions against a
nonuniform equilibrium. The operation rejects a trial in progress or
a duplicate update. It never rewrites a saved checkpoint, changes the
wall-link history or edits ASTRA. At the field checks it requires all
physical state bits to agree before and after the copy. The single-body
history retains the baseline file columns. Its three mirror-difference
columns are unused zeros.

## Conservation and comparison tests

Exclude the axial inlet and outlet planes where populations are imposed.
For this interior block with $N$ physical cells, count only gas
fluctuations above the reference density and subtract the geometric
volume of the foil once. For a single span interval,

$$
M_g = \rho_0(Nh^3-V_s)+h^3\sum_{\rm active}(\rho_i-\rho_0).
$$

At each step sum the incoming minus outgoing post-collision populations
across the two remaining axial cuts, multiplied by $\rho_0h^3$.
Include the flux entering the current step and leave the newly computed
flux for the next step. Compare the accumulated inflow with the change
in $M_g$ at every field check. This includes the [sharp-wall mass
correction](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/SURFACE.md).
It checks overall balance. Local leakage and boundary stresses can
remain inaccurate.

We set these limits before the single-foil runs.

* Peak sampled gas balance error divided by initial gas mass below
  $10^{-8}$, and relative volume and initial mass errors below
  $10^{-10}$.
* Sampled peak normal velocity divided by inflow below $10^{-12}$ and
  the discrepancy between integrated wall work and
  $M_e \dot\alpha\Delta t$ below $10^{-11}$ J per step.
* Where the mirrored case passed the original tests, check that the
  RMS difference in moment coefficient on the same time steps is
  below 0.01 and the mean work changes by less than 1% of the
  reconstructed experimental work. This tests agreement between
  numerical boundary treatments.

The checks below include startup. Only the 40-cell mirrored run
qualified for the comparison. The two treatments agree there to RMS
$1.71\times10^{-8}$ in moment coefficient and $4.62\times10^{-9}$ J
in mean work.

| Maximum error | 40 cells/chord | 80 cells/chord |
| --- | ---: | ---: |
| Sampled mass balance / initial gas mass | $3.16\times10^{-12}$ | $6.32\times10^{-12}$ |
| Sampled relative volume or initial mass | $1.10\times10^{-14}$ | $1.12\times10^{-14}$ |
| Sampled normal speed / $U$ | $1.55\times10^{-18}$ | $9.30\times10^{-18}$ |
| Work mismatch per step, J | $4.12\times10^{-18}$ | $7.37\times10^{-18}$ |

The [short tests](../tests/test_agree_slip.py) stream arbitrary
populations, propagate a nonuniform wave for 64 steps through the
radiation-outlet corners and compare with the fully mirrored domain.
They also compare a fixed profile, heave through cell crossings,
and heave with pitch. The imposed heave spans up to 0.35 grid spacing
in each direction, over 96 steps. Those short controls use the true
wall separation and a shorter axial domain.

## A small discrete torque difference

The [link impulse](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/surface.h)
subtracts equilibrium in the frame of the **area-mean velocity of
the entire surface**. The reflected pair has zero mean vertical speed.
The single foil generally does not. The subtraction affects the reported
traction while leaving the reflected populations unchanged. Net force
cancels between opposite cuts. Nodal forces and torque can still differ.

Here is the [independent calculation](../tools/agree_gauge.py). Work
in lattice units. In each of the four projected families
$\mathbf d=(1,0),(0,1),(1,1),(1,-1)$, let $\Lambda_d$ be the sum of
the chord lengths along integer lattice lines, divided by
$|\mathbf d|$. For a pair of opposite cuts the separation is parallel
to $\mathbf d$. The part of the equilibrium reaction parallel to
$\mathbf d$ therefore has zero net torque. For frame velocity
$\mathbf u$, the torque added by the remaining subtraction is

$$
\sum_d \Lambda_d (d_z u_x-d_x u_z)
    (f^{eq}_{-d}-f^{eq}_{d}).
$$

The populations here include all spanwise projections and recursive
third-order equilibrium terms. If all four $\Lambda_d$ were equal
the sum would vanish by first-moment isotropy. For pure heave it
reduces to $u_z^2(\Lambda_{1,1}-\Lambda_{1,-1})/6$. Multiply by
$\rho_0h^5/\Delta t^2$ for N m on a single span interval. The
moving-profile tests require the moment shift to match this estimate
within $10^{-10}$ N m and check heave and pitch work separately.

On the actual prescribed orbit, summing every step of a cycle gives
a single-minus-paired work contribution of $+5.91\times10^{-9}$ J
at 40 cells/chord and $-9.12\times10^{-10}$ J at 80, scaled to
1.37 m span. These values explain little of the work deficit. We
retain the complete returned loads without compensating the torque.

## Reproduce

First run the [original 40 and 80 cells/chord orbits](agree.md#reproduce).
Use the same trusted ASTRA build for all cases. The default binary
digest corresponds to the original build. For an independent local
build of the exact source, pass its own SHA-256 as shown. The new
digest must agree with that in both baseline histories. The source,
ABI and direction-order checks still apply.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
lib=../ASTRA-LES/les/build/libastra_les.so
export AGREE_SLIP_LIBRARY_SHA256=$(shasum -a 256 "$lib" | cut -d' ' -f1)
python -m pytest -q tests/test_agree_slip.py
for n in 40 80
do
    nice -n 19 python -m tools.agree_slip "runs/agree/results/orbit-$n" \
        "runs/agree/slip/orbit-$n" --library-sha256 "$AGREE_SLIP_LIBRARY_SHA256"
done
python -m tools.agree_slip_report runs/agree/results runs/agree/slip \
    --summary runs/agree/slip-summary.json --figure runs/agree/slip.png
```

Use fresh directories. A separate `--pilot` gives a 320-step timing
estimate. Only full histories can enter the [report](studies/agree-slip.json).
The reference data and loop are adapted from Dimitris Gkiolas and
Marinos Manolesos, *Experimental Database of Gust Induced Stall
Flutter*, [AGREE v2, Zenodo (2026)](https://doi.org/10.5281/zenodo.21827701)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We fitted the measured angles, integrated the published moment
loop and calculated the numerical differences.
