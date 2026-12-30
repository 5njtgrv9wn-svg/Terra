# A pinned square flag in a steady three-dimensional stream

## Comparison specified before the first run

This is a free finite-span plate. The [Turek–Hron FSI2 benchmark](flag-dynamic.md) has a cylinder upstream of the beam. The square flag instead starts in a uniform stream with no upstream bluff body. Its leading line is pinned so a rigid rotation about that line costs no elastic energy. A gravity-free free stream and a small initial transverse velocity supply the initial disturbance. There is no periodic inlet signal or prescribed hinge motion.

Use [Tian et al., Section 4.5, Figs. 8–10 and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3884079/) at $Re=200$. The transverse motion of point B at the centre of the material trailing edge is the primary measurement. Frequencies and lengths use $U/L$ and $L$. Excursion is **peak to peak**.

| Reference | Plate | Excursion | Strouhal number |
| --- | --- | ---: | ---: |
| Tian et al., Flag 1 | Midsurface | 0.812 | 0.263 |
| Tian et al., Flag 2 | Thickness 0.01 L | 0.806 | 0.266 |
| [Huang & Sung](https://doi.org/10.1017/S0022112010000248), as tabulated by Tian et al. | Thin flexible flag | 0.780 | 0.260 |

The primary comparison for a midsurface fluid interface is Flag 1. Flag 2 supplies a separate check of thickness sensitivity. Use **10% excursion and 5% frequency** as engineering comparison tolerances against Flag 1. These tolerances are choices for this study. The listed studies are independent numerical results without experimental confidence bounds. Record lift and drag with denominator $\rho U^2 L^2/2$ and report any missed or unsettled cases. A comparison at one speed cannot identify a flutter boundary.

### Conditions and controls

- Use $L=U=\rho_f=1$ in SI units, $\nu_f=0.005$ m²/s and the same plate mass ratio $\rho_s h/(\rho_f L)=1$. Thickness $h=0.01$ m, Poisson ratio $0.4$, modulus $1008$ Pa and density $100$ kg/m³ give $D/(\rho_f U^2 L^3)=10^{-4}$ with $D=Eh^3/[12(1-\nu_s^2)]$. Use no structural damping or subgrid viscosity.
- The initial plate is in the $xy$ plane. The origin is at the midpoint of the pinned edge. The stream flows along positive $x$. The other three edges are free. The main box spans $[-2,8]$, $[-4,4]$, $[-2,2]$ as in Tian et al. ASTRA uses uniform spacing and periodic span and height. The reference uses nonuniform refinement to $0.02L$. A separate [study by Dorschner et al., Section III.A.2](https://arxiv.org/pdf/1710.02375#page=7) uses a shorter periodic span and a taller box with a freestream transverse boundary.
- Start with $v_z=10^{-3}U(x/L)^2$ and the other velocities zero. Use a smooth inflow startup. The disturbance magnitude and startup are numerical choices. Check sensitivity to sign and magnitude. Verify dry rigid rotation, cylindrical bending, force derivatives and the trajectory's discrete energy balance before coupled time histories.
- Compare 16 and 24 fluid cells per length, with coarser confined runs as diagnostics. Use lattice speed 0.032 at 16 sites to reproduce the reference time interval $0.002L/U$. Preserve the physical observation period when changing the step. Test a longer record, a refined plate and a changed wake clearance if necessary. At least six complete late cycles are required. Measure periods using successive upward zero crossings. Compare mean late-cycle excursion and inverse mean period. Require each of the last six excursions and periods to be within 5% of its mean, and the first and last three-cycle averages to agree within 3%. Always show the spread, even on a passing run.

## Finite turns and what the dry tests check

The material has plane-stress elasticity. Corner Green strains penalize change of length and shear, with a second fundamental form at each vertex for bending. The structural step uses two endpoint states. The inner product of its discrete energy gradient with the displacement increment equals the potential energy change. Midpoint acceleration and endpoint-averaged load then give a direct independent comparison of mechanical energy and accumulated fluid work.

A preliminary 8-cell confined run with only the normal component of the second difference reached a 179.84° edge turn and stopped at step 9,939. That model can lose its restoring moment as a single hinge closes. The failure prompted an additional finite-angle term. For each pair of neighbouring directed segments of a material grid line, set $c=\cos\theta$. With nodal quadrature area $A_i$, grid pitch $a$ and plate rigidity $D$, add

$$
\Delta E_i = \frac{D A_i}{a^2}\,\frac{(1-c)^2}{1+c}.
$$

For equal segment lengths in cylindrical bending, this upgrades the squared interior angle measure from $4\sin^2(\theta/2)$ to $4\tan^2(\theta/2)$. The latter uses the turning measure in [Bergou et al., Discrete Elastic Rods](https://www.cs.columbia.edu/cg/rods/index.html). This extension to a gridded two-dimensional sheet is specific to Terra. It preserves infinitesimal stiffness and diverges as a pair reverses. The exact divided difference of the new term enters the same work identity. Report the ratio of summed correction energy to summed total bending energy over the accepted steps, and exclude runs with any turn of at least 90° from the cycle test. This is a deliberately permissive numerical screen. The model has no contact or plasticity.

The inextensible circular patch at curvature $1.8/L$ has relative total bending energy errors of 0.512%, 0.219%, 0.0668%, 0.0182% and 0.00475% on 8, 16, 32, 64 and 128 cells. The dry suite also checks a single hinge up to 179° with unequal segment lengths, a rotated plate, a force derivative, a free-edge frequency and work along a transient path. A marker at each cell centre misses an alternating spanwise velocity field exactly. The `markers` variant uses four markers per panel and verifies the full rank of the transfer on free nodes for the default grid.

## Three-dimensional response

The coarsest grid misses the sustained flapping motion. Both finer grids yield closely repeating late cycles in the same steady stream. Increasing grid resolution changes the result enough that **none of the three runs meets the two comparison tolerances**. The reference is another numerical model. Scope this result to an undamped sheet at Re = 200.

![Tip histories and six-cycle extrema relative to the Flag 1 comparison bands](figures/square-flag.png)

Use a 2:1 nested grid to cover the full reference box. The inner grid extends from −1 to 3 in $x/L$, approximately −1.5 to 1.5 in $y/L$ and −1.5 to 1.5 in $z/L$. The fine time step is $0.032/N$, and the grids synchronize every other step. The startup ramp lasts two convective times. Each reported cycle uses every fine step after coupling. The graph of motion samples at 0.1 s.

| Fine sites / L | Plate cells per edge | Complete cycles | Excursion (range) | Period (range) | St | Mean drag coefficient | Lift half-range |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 16 | 20 | 0 | — | — | — | — | — |
| 24 | 30 | 17 | 0.60070 (0.60004–0.60106) | 4.26593 (4.26413–4.26682) | 0.23442 | 0.47488 | 0.35691 |
| 32 | 40 | 17 | 0.67148 (0.66923–0.67310) | 4.08578 (4.08334–4.08856) | 0.24475 | 0.49943 | 0.44993 |

At 16 sites per length the largest absolute trailing-edge displacement is 0.01495 L in 40,000 steps. There is no complete post-ramp cycle, so the bottom panels have no excursion or frequency point at 16. Reporting a zero frequency would hide this failure to resolve the motion.

At 32 sites per length the excursion is 17.31% low and frequency 6.94% low. The maximum turn drops from 21.98° to 16.68° and the share of bending energy from the finite-angle correction falls from 0.466% to 0.333%. The minimum nodal area ratio stays above 0.968. The largest accumulated difference between structural energy change and work is below $1.5 \times 10^{-11}$ of peak energy in these two runs. This check covers structural work. The immersed fluid still has a finite velocity mismatch, with peak RMS slip of 0.00368 and 0.00322 m/s respectively.

### Reflecting the initial disturbance

Reverse only the sign of the initial velocity at 24 sites per length.
Lift and tip displacement should reverse signs and drag should stay the same.
Both histories contain 17 complete post-ramp cycles. The peak absolute
difference in tip position after reflection grows from 0.056 mm in the
first 20 s to 2.297 mm in the last 20 s and occurs at 79.833 s. The RMS
difference is 0.369 mm over all 60,000 accepted steps. Peak differences
in $C_L$ and $C_D$ are 0.00274 and 0.00600.

Selecting positive-going crossings on each raw history gives slightly
different intervals. Reflect the second history **before** finding
its last six complete cycles. Relative to the positive disturbance,
frequency changes by −0.00886% and excursion by −0.00900%.
These differences are small compared with the discrepancies from Flag 1.
[Reflection audit](studies/square-controls.json)

### Recheck or rerun

The [reduced records](studies/square-flag.json) contain the final six cycles, extrema, input values, ASTRA digests and checksums of each source archive. Replotting needs no simulator. Fresh runs require ASTRA with grid refinement. The table used [this revision](https://github.com/5njtgrv9wn-svg/ASTRA/commit/deaa2c2eb865be98a785789235a877e9922ce8a6).

```sh
python -m tools.square_audit --replot docs/studies/square-flag.json --plot runs/square.png
python -m tools.square_matrix --out runs/flag-inputs --levels 16 24 32 --threads 1
for n in 16 24 32
do
    id=square-local-long-$n
    terra run "runs/flag-inputs/pilot-$id.json" --out "runs/pilot-$id"
    terra estimate "runs/flag-inputs/$id.json" --pilot "runs/pilot-$id"
    terra run "runs/flag-inputs/$id.json" --out "runs/$id"
done
python -m tools.square_audit --runs runs --cases square-local-long-16 square-local-long-24 square-local-long-32 \
    --out runs/square.json --plot runs/square-direct.png
id=square-local-long-mirrored-24
terra run "runs/flag-inputs/$id.json" --out "runs/$id"
python -m tools.square_audit --runs runs --cases square-local-long-24 "$id" \
    --out runs/square-controls.json
```

The [audit](../tools/square_audit.py) checks cumulative work, residuals and the full-step measurements, then reconstructs acceleration, strain, two-face stress, energies and resultant loads at 81 stored instants from each run. The dry tests are in [the shell suite](../tests/test_shell.py).
