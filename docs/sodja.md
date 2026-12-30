# Wind-tunnel comparisons for pitch and plunge

Sodja, Roizner, De Breuker and Karpel measured flutter on a rigid NACA 0012
section supported by heave and torsion springs. This tests the moving-wall
forces and the two coupled support coordinates independently of any
assumptions about an elastic wing's internal material. **The current
calculations do not reproduce both measured flutter boundaries.** The
comparison below keeps the published dimensional inputs fixed. A third
configuration from [Gjerek and colleagues](#the-gjerek-quarter-chord-case)
offers a lower-speed check with a much larger mass offset.

See the [sharp-wall tests](rig-controls.md) for a direct comparison at neighboring speeds, including the effects of changing time step, grid placement and perturbation amplitude.

## Reference observations

The [journal article](https://doi.org/10.1016/j.ast.2018.05.014) describes the
test as a two-dimensional section. The
[TU Delft manuscript, §4.2 and Table 2](https://repository.tudelft.nl/file/File_ca0bf03a-7a6e-45d1-8e99-5ebee6d2f7a9?preview=1#page=23)
separates direct observations from a separate experiment with a stabilizing
mass. The targets here are from the **original apparatus without the added
stabilizing weight**. After a manual perturbation the researchers looked for
oscillations that stopped decaying as wind speed increased.

| Configuration | Observed response | Reported onset | Frequency | Pitch / normalized heave | Phase |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Decay at 15.2 m/s, growth at 15.4 m/s | 15.3 m/s | 4.54 Hz | 0.420 | −22.6° |
| 2 | Decay at 22.5 m/s, constant amplitude at 22.7 m/s | 22.7 m/s | 5.08 Hz | 0.415 | −20.3° |

The 15.3 m/s value is the midpoint between the two observed speeds. The
0.2 m/s spacing describes the neighboring runs and supplies no statistical
confidence interval. The paper's stabilized tests estimated 16.2 and 23.0 m/s.
Those are useful measures of method sensitivity.

## From the apparatus to Terra

The [input data in §2.1 and Table 1](https://repository.tudelft.nl/file/File_ca0bf03a-7a6e-45d1-8e99-5ebee6d2f7a9?preview=1#page=13)
include stiffness and damping identified by the experimenters. The
[earlier conference paper, Table 1](https://aerospacerepository.org/wp-content/uploads/2024/08/IFASD-2017-184.pdf#page=7)
gives the same dimensional properties. The chord is
0.16 m, semichord b = 0.08 m and span s = 0.36 m. Both the pivot at
0.064 m and wing center of gravity at 0.067 m are measured from the leading
edge. The airfoil mass is 0.622 kg. A further 0.441 kg translates only.
With dimensional coordinates h in metres downward and θ in radians nose up,
the mass matrix is

$$
M = \begin{pmatrix}
0.622 + 0.441 & 0.622(0.003) \\
0.622(0.003) & 0.00192 + 0.622(0.003)^2
\end{pmatrix}.
$$

The upper-left entry has units kg, the cross terms kg m and the lower-right
entry kg m². Only the airfoil contributes to the parallel-axis correction.
The spring and viscous damping matrices are diagonal.

| Parameter | Configuration 1 | Configuration 2 |
| --- | ---: | ---: |
| Plunge spring (N/m) | 710 | 710 |
| Pitch spring (N m/rad) | 1.65 | 3.14 |
| Plunge damping (N s/m) | 1.5 | 1.5 |
| Pitch damping (N m s/rad) | 0.0066 | 0.0035 |
| Uncoupled plunge frequency (Hz) | 4.11323 | 4.11323 |
| Uncoupled pitch frequency (Hz) | 4.65886 | 6.42691 |
| Plunge damping ratio | 0.0273002 | 0.0273002 |
| Pitch damping ratio | 0.0585449 | 0.0225056 |
| Coupled undamped dry frequencies (Hz) | 4.10123, 4.67646 | 4.11081, 6.43617 |

The frequencies and ratios in the table are derived from the dimensional
inputs. With q = (h/b, θ), Terra multiplies each matrix on both sides by
diag(b, 1). The effective center of gravity includes the translating support.
The corresponding chord fractions are 0.4 for the pivot and 0.4109713 for the
combined mass. The radius about the pivot is 0.5320178 semichords. The mass
ratio is 1.063/(ρπb²s), so changing assumed fluid density requires recomputing
this input to preserve the rig.

There is a dimensional ambiguity after Eq. (1) of the manuscript. It prints
the normalized heave damping as dₕ/(m₀b). With dₕ in N s/m as in Table 1,
substitution of h = bξ into the dimensional heave equation gives dₕ/m₀
when the force equation is divided by m₀b. The fixtures use the dimensional
damping from Table 1. The aerodynamic lift and quarter-chord moment in Eq. (3)
are integrated over the stated span before they act on the complete rig.

## The Gjerek quarter-chord case

[Gjerek, Dražumerič and Kosel](https://doi.org/10.1111/j.1747-1567.2012.00839.x)
describe the earlier apparatus. Their
[Fig. 7 and verification section](https://www.academia.edu/77037565/A_Novel_Experimental_Setup_for_Multiparameter_Aeroelastic_Wind_Tunnel_Tests)
give three responses of the same NACA 0012 rig with a 0.16 m chord and
0.36 m span. After a compressed-air impulse on the support, motion decayed
at 8.6 m/s, approached constant amplitude at 9.0 m/s and grew at 9.6 m/s.
The initial incidence was set to 0° within 1°. The comparison uses only those
trends and the reported 9.0 m/s neutral speed. The article does not tabulate
a frequency, pitch-to-heave ratio or phase for this trace.

The pivot is 0.040 m from the nose. The mass that rotates and translates is
1.207 kg with a center 0.023 m aft of the pivot. A further 0.511 kg translates
only. With the same dimensional coordinates as above, Eq. (1) gives

$$
M = \begin{pmatrix}1.718 & 0.027761 \\ 0.027761 & 0.00192\end{pmatrix},
\quad K = \mathrm{diag}(873, 0.6),
\quad C = \mathrm{diag}(0.8, 0.0038).
$$

**The inertia reference matters.** Both papers report 0.00192 kg m².
Gjerek's Eq. (1) uses the moment about the rotation axis directly. The
isolated wind-off pitch decay gives $J_0=k_\alpha/(\beta_\alpha^2+\omega_\alpha^2)$
for that pivot. Sodja §2.1 defines the value about the airfoil center of
gravity and explicitly adds the parallel-axis term. Applying that correction
to Gjerek's figure would double-count its mass offset.

The [Gjerek section](../cases/gjerek-section.json) has computed dry
frequencies of 2.53413 and 4.55004 Hz. Static thin-airfoil lift has no
moment about this quarter-chord pivot, giving no finite divergence speed
in the linear model. With the atmospheric assumption below, the analytical
neutral speed is 9.514 m/s (+5.71%) at 3.536 Hz. This is an inviscid
prediction. The fixture uses the same prescribed gust as the other cases,
so only the subsequent free response is comparable.

## Dry and analytical tests

```sh
python tools/sodja.py
python -m pytest -q tests/test_sodja.py
```

The [tests](../tests/test_sodja.py) reconstruct all three dimensional matrices
from Terra's [support](../terra/mount.py), check the dry frequencies and
verify the displaced-fluid mass subtraction separately. They also apply
an off-center force and compare 400 unforced steps to a dimensional
matrix exponential with both damping terms. For the analytical
comparison they form the dimensional lift and quarter-chord moment for unit
heave and pitch directly from Eqs. (2–3). The generalized force pair is
$(-L, M_{c/4} + 0.024 L)$ for Sodja and $(-L, M_{c/4})$ for Gjerek.
A separate complex determinant calculation reproduces
the [strip solver](../terra/flutter.py) neutral speeds, frequencies, amplitude
ratios and signed phases within a relative tolerance of 10⁻⁹.

| Configuration | Terra Theodorsen speed | Error vs observed onset | Frequency | Ratio | Phase | Paper's theoretical PFM speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.384 m/s | −32.13% | 4.191 Hz | 0.416 | −76.63° | 15.2 m/s |
| 2 | 16.772 m/s | −26.11% | 4.779 Hz | 0.450 | −26.61° | 21.2 m/s |

These independent computations agree on the stated dimensional model. They
also differ from the paper's theoretical parametric flutter margin (PFM)
results. This discrepancy is unresolved. The script never adjusts a mass,
damping, stiffness or atmospheric input to match an onset.

### Force and moment at the reported neutral mode

Run `python tools/sodja.py balance`. This is a consistency check added
after finding the discrepancy. It evaluates the complex coefficients as
printed in [Table 2](https://repository.tudelft.nl/file/File_ca0bf03a-7a6e-45d1-8e99-5ebee6d2f7a9?preview=1#page=23)
without solving for any parameters. For each reported mode, set the
normalized heave coefficient to one, use the reported complex pitch
coefficient and take $s=i2\pi f$. The applied force required for a neutral
oscillation in dimensional coordinates is

$$
(-L,M_P)^T = (s^2 M+s C+K)(b,\theta)^T .
$$

The normalization describes a linear transfer coefficient, independent
of physical oscillation amplitude. The second component is the moment
about the pivot including the moment of lift. Compare each required load
with the load from the thin-airfoil model at the **same** speed, frequency
and motion. The table gives required divided by calculated complex load.

| Configuration | Motion source | Lift | Pivot moment |
| --- | --- | ---: | ---: |
| 1 | Experiment | 0.7982 − 0.1600i | −0.1905 + 0.0816i |
| 1 | Published theoretical PFM | 0.8278 − 0.0337i | −0.1852 + 0.0600i |
| 2 | Experiment | 0.8149 + 0.0141i | 0.3753 + 0.0008i |
| 2 | Published theoretical PFM | 0.9847 − 0.0008i | 0.4206 − 0.0058i |

At Terra's own neutral modes both ratios return one. For the published
theoretical second configuration, the predicted lift is close, while
the pitch moment has over twice the required magnitude. The moment in
the first configuration has a large phase discrepancy. A common real
change of density or span rescales both aerodynamic loads together and
cannot reconcile either pair of ratios. This check does not identify the
cause. It depends on the stated inertia reference, heave normalization,
moment arm and damping convention. The measured mode is also subject
to experimental uncertainty and limitations of the aerodynamic model.
The calculation makes no adjustment to either rig and is independent of
the ASTRA simulations.

## Flow assumptions and cases

Sodja's manuscript shows an enclosed vertical model with support mechanisms
outside the test section. It identifies Gjerek's apparatus as the basis.
The earlier paper describes a 0.35 × 0.4 × 1 m open-circuit tunnel with a
maximum speed of 28 m/s and carbon sandwich endplates at both tips. It
reports an expanded velocity uncertainty of 0.2 m/s at 15.6 m/s (95.5%
confidence). The example atmospheric conditions and uncertainty in that
calculation cannot be assigned to the other speeds or later tests.
No run-specific air properties, tip clearances, wall boundary layers or
turbulence intensities are available for these comparisons.
The cases assume zero initial incidence, a uniform stream and dry sea-level
conditions from [U.S. Standard Atmosphere 1976, Table 10](https://ntrs.nasa.gov/api/citations/19770009539/downloads/19770009539.pdf#page=36).
With ρ = 1.225 kg/m³ and ν = 1.4607 × 10⁻⁵ m²/s, the chord Reynolds numbers
at the two Sodja reference speeds are about 168,000 and 249,000. At 9 m/s
the Gjerek case has a chord Reynolds number of about 98,600.

- [Section 1](../cases/sodja-1-section.json) and
  [section 2](../cases/sodja-2-section.json) impose spanwise uniformity with
  one periodic lattice plane. They integrate the reaction over 0.36 m. This
  approximates the two-dimensional intent of the rig. It suppresses all
  spanwise turbulent structures, tip leakage and end-wall boundary layers.
- [Wing 1](../cases/sodja-1-wing.json) and
  [wing 2](../cases/sodja-2-wing.json) expose both tips to the surrounding
  three-dimensional flow. They provide a sensitivity check at aspect ratio
  2.25. Neither geometry reproduces physical tunnel walls or endplates.
- The section and finite geometries use the same [trimmed airfoil](wing.md)
  and dry apparatus. The geometry grids have 64 × 1 × 2 and 64 × 24 × 2 cells,
  respectively. A null material with zero elastic modes means the support
  supplies the complete rigid-body dynamics. There are no ply stresses.

The tests used mechanical impulses. The supplied calculations use one
cycle of a vertical 10 Hz inlet gust, 0.03 m/s amplitude, during a run with
a 0.08 s startup ramp. The amplitude and startup times are held fixed in
physical units. Compare the subsequent free motion and check sensitivity to
the excitation. Absolute displacements during this pulse cannot be compared
with a hand or nozzle perturbation.

## Running and comparing

Use the [ASTRA setup](wing.md) for coupled runs. Start with a resolution and
memory estimate. A single-plane section is much cheaper than the finite wing.

```sh
python -m terra estimate cases/sodja-1-section.json
python -m terra run cases/sodja-1-section.json --out runs/sodja1-s15.3-16
python tools/sodja.py compare runs/sodja1-s15.3-16 --after 0.3
```

The [generator](../tools/sodja.py) writes new input directories only. Its
default speed lists include speeds below the analytical crossings and the
neighboring measured points. Use `--geometry wing` or `--geometry both` for
the finite-span sensitivity. `--cells` changes spatial resolution. Halving
`--lattice` at fixed resolution halves the time step. The generator adjusts
the step counts to preserve physical durations. The sharp wall excludes the
interior fluid and switches off the displaced-mass subtraction.

```sh
python tools/sodja.py generate runs/sodja-inputs --config 1 2
python tools/sodja.py generate runs/gjerek-inputs --config gjerek \
  --speeds 8.6 9.0 9.6 --cells 16 32
python tools/sodja.py generate runs/sodja-refine --config 1 --speeds 15.2 15.4 \
  --cells 16 32 --lattice 0.06 0.03 --wall sharp
```

The comparison tool checks the hardware, accepted step sequence and pulse
cutoff. Allow the forcing and ramp to finish, then allow travel from the
inlet plus two more chord transits. It examines the requested window and
the last three quarters of that window. The joint matrix pencil uses the
computed h/b and θ at ranks 4, 6 and 8 when supported by the signal.
The amplitude coefficients come from both original records using common
frequencies and growth rates. In the paper's positive-frequency convention
`exp(+iωt)`, a cosine coefficient A and sine coefficient B give A − iB.
The reported complex ratio is the pitch coefficient divided by the
normalized plunge coefficient. Negative phase denotes pitch lag.

Each mode's `relative_norm` divides its signal norm by the detrended
channel norm. Overlapping waves can cancel, so these ratios can exceed one.
The dominant index maximizes the smaller of the two channel ratios.
Contributions under 5% in either channel are marked weak. Competing modes,
a dominant contribution below 50%, fewer than four dominant cycles or a
fit residual above 15% are diagnostic warnings. The tool compares individual
mode shapes to the experimental reference only at the reported onset speed.
The other observed speeds carry the published response trend where available.
Use [sweep diagnostics](sweep.md) and check branch identity before inferring
any change of stability.

## Computed responses at the Sodja reference speeds

The following are **computed post-pulse modes** from four completed
single-plane section runs. All used the diffuse wall with displaced-mass
correction, recursive collision, radiation boundaries and lattice speed
0.06. Both the grid spacing and time step halve from 16 to 32 cells per
chord. The runs last 1.8 s. The table includes every oscillatory pole from
the rank-6 fit over 0.30–1.80 s, including weak contributions. Positive
growth means increasing amplitude. The last column gives the pitch
signal norm of that mode divided by the detrended pitch norm.

| Config. | Speed (m/s) | Cells/chord | Frequency (Hz) | Growth (1/s) | Pitch / normalized heave | Phase | Pitch norm (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.3 | 16 | 3.458 | −1.810 | 1.010 | +162.8° | 102.1 |
| 1 | 15.3 | 16 | 4.960 | −0.687 | 0.432 | −21.0° | 8.8 |
| 1 | 15.3 | 32 | 3.634 | +0.459 | 0.534 | +171.5° | 100.6 |
| 1 | 15.3 | 32 | 4.807 | −1.071 | 0.471 | −20.2° | 4.8 |
| 2 | 22.7 | 16 | 3.694 | −1.430 | 0.630 | +169.9° | 87.4 |
| 2 | 22.7 | 16 | 6.372 | −0.344 | 0.768 | −20.1° | 46.5 |
| 2 | 22.7 | 32 | 1.364 | +2.072 | 0.836 | −174.0° | 2.3 |
| 2 | 22.7 | 32 | 3.941 | +1.256 | 0.329 | +178.8° | 100.7 |
| 2 | 22.7 | 32 | 6.242 | +0.032 | 0.744 | −41.3° | 11.3 |

In both configurations the dominant oscillation decays at 16 cells/chord
and grows at 32. Its pitch and heave are nearly opposite in phase, far
from the measured lag of about 20°. A single damped-sinusoid fit to pitch
alone can follow that large response and miss a weaker mode that has a
more plausible phase. For example, configuration 1 at 32 cells/chord also
has a 4.807 Hz mode with a −20.2° phase. It carries under 5% of the pitch
norm and decays despite the larger signal growing.

For configuration 2 at 32 cells/chord the 6.242 Hz contribution has
near-zero growth at rank 6. Its growth changes to −0.076 and −0.094 1/s
at ranks 4 and 8. The weak 1.364 Hz pole disappears when the fit starts
at 0.675 s. The larger 3.941 Hz oscillation remains at 3.943 Hz and
+1.215 1/s in that later rank-6 window. Its phase remains about 179°.

The grids place just 1.92 and 3.84 cells across the maximum section
thickness. Both cases need further spatial, temporal, wall and domain checks.
These runs establish neither a converged flutter speed nor agreement with
the measured mode shapes. They also suppress the spanwise disturbances
present in a three-dimensional flow.
