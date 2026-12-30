# Which layers carry the load?

Use a completed [flexible wing](wing.md) run to inspect a single physical step. The
default is the last saved frame. The optional step number must occur in
`fields.npz`. Restart segments keep their original step numbers.

```sh
python -m terra ply runs/wing-composite
python -m terra ply runs/wing-composite --step 8000 --out runs/ply-8000.json
```

```python
from terra.ply import report

frame = report("runs/wing-composite")
for ply in frame["layers"]:
    print(ply["layer"], ply["material"], ply["energy_fraction"], ply["mass_kg"])
    print(ply["peak_stress"]["11"])  # signed local stress and its location
```

The report uses the archived displacement, material constants, axes and retained
cells. It checks the geometry, layer assignments, stiffness, dry mass, cell
volumes and recovered cell energies against the archive. A cut wing needs no
separate copy of its original design. The report supports small-strain linear
mechanics with either enhanced or compatible strains. The `enhanced_strain`
flag in the output records the formulation used for recovery. Finite-strain
runs require different stress and strain measures. A rigid spring-mounted
section has no elastic layers. Use `terra response RUN` for its motion.
See the [coupled composite example](measured-plies.md) for a complete
six-layer energy and stress comparison.

## Reading the result

- `layers` counts through the thickness from the lower skin at index 0. A group
  represents one computational layer. Several layers can discretize one core.
  `materials` combines mass, volume and elastic energy by material ID, even
  when the same material appears at several angles.
- `axes_global` lists the three local unit vectors in global coordinates, **one
  vector per row**. For a layup, local 1 points along the span at zero degrees.
  Positive angles turn it toward the nose. Local 3 points along the section
  normal. A single homogeneous specification uses global axes and a null angle.
- `components` gives the order `11, 22, 33, 12, 23, 13` for both `stress_Pa` and
  `strain`. Positive normal stress means tension. Shear stresses are physical
  components and shear strains are engineering values, twice the tensor values.
  If Q contains the local axes as **columns**, both symmetric tensors transform
  as Qᵀ T Q. The shear strain conversion takes place on either side of this
  operation. See the [material conventions](materials.md).
- `mean` and `rms` weight all eight Gauss points per retained brick by their
  reference volumes. Opposite signs can cancel in the mean. `min` and `max`
  are sampled extrema across these points. `peak_stress` locates the largest
  magnitude of each component and preserves its sign. `peak_energy_density`
  contains the full stress and strain at a single point.
- Each location gives the compact `cell`, `original_cell`, logical
  `ijk` (chord, span, thickness), `gauss` point and undeformed `xyz_m`.
  Indices start at zero. The first point wins ties. A zero peak is null.
  Gauss points lie inside the material. Free-surface stresses, interface
  tractions and unresolved stress concentrations need separate study.

Terra recovers the brick strains used in the [solid solve](solid.md)
and integrates half the stress–strain product **before** taking any averages.
The six `signed_elastic_terms_J` sum to the layer's `elastic_J`. Poisson coupling
can make a normal term negative. Only the complete elastic energy has a
nonnegative interpretation. `energy_fraction` is null at zero total energy.
Tiny residual strains from nearly rigid motion can make fractions sensitive to
roundoff. Dry mass excludes the fluid adjustment and support ballast. Elastic
energy excludes support springs, which may also contribute to `history.csv`.

## Verification

The [tests](../tests/test_ply.py) prescribe uniform span tension in an
[IM7/8552 ply](https://ntrs.nasa.gov/api/citations/20170010327/downloads/20170010327.pdf#page=10)
at 13° incidence and material angles of −30°, 0°, 5° and 30°. For span stress T
and ply angle θ, the expected local stresses are T cos²θ, T sin²θ and
−T sinθ cosθ in components 11, 22 and 12. Direct substitution in the
engineering compliance relations supplies all six strains. This checks both
the sign reversal and the factor of two in shear.

A second check flattens the [six-layer wing layup](../cases/wing-composite.json)
into an 80 × 20 × 6 mm coupon with 1 mm layers. The faces use
[T300 cloth](https://doi.org/10.3390/machines12120907) and the four core layers use
[Nomex ECA-R 4.8-48](https://cdn.techscience.cn/files/cmc/2006/v4n2/cmc.2006.004.063.pdf#page=5).
Prescribe curvature κ = 0.15 m⁻¹, zero transverse strain and zero through-thickness
stress. At height z from the midplane, the axial strain is κz. For each layer,
the axial modulus under these constraints is
`D = E_axial / (1 − ν12² E2/E1)`, with local 1 axial in the faces and local 2
axial in the core. For plan area A the exact energy is
`A D κ² (z_top³ − z_bottom³) / 6`.

| Symmetric layer pair | Energy per layer, J | Mean axial stress in lower / upper layer, MPa |
| --- | ---: | ---: |
| Faces 0 and 5 | 7.98294 × 10⁻³ | −26.260 / +26.260 |
| Core 1 and 4 | 5.32742 × 10⁻⁷ | −0.002854 / +0.002854 |
| Core 2 and 3 | 7.61060 × 10⁻⁸ | −0.000951 / +0.000951 |

The test checks each numerical layer energy against that integral to a relative
tolerance of 10⁻⁹. In this prescribed pure bending field the faces store about
99.992% of the energy. The core maintains the separation of the faces and can
carry substantial shear under other loading. Inspect multiple load cases,
snapshots and refinements before considering removal. This example verifies
elastic recovery only. It makes no strength, buckling or delamination prediction.
