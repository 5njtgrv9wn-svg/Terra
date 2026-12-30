# Spanwise thickness of an elastic wing

Set `section_thickness_scale` in a clamped, three-dimensional [wing](wing.md)
case to vary the exterior and interior together. For example, merge these
fields into [wing-small.json](../cases/wing-small.json).

```json
{
  "shape": [8, 4, 4],
  "thickness_ratio": 0.12,
  "section_thickness_scale": [1.2, 1.1, 1.0, 0.9, 0.8]
}
```

The five sections are at 0, 25, 50, 75 and 100% of the span. Nominal
thickness decreases from 14.4% of chord at the root to 9.6% at the tip.
On this full, homogeneous mesh the dry mass is 2.50325 g for both the
linear taper and the uniform section. At the original eight sites per chord
the nominal tip thickness spans only 0.768 grid intervals. Refine the solid
and fluid separately before interpreting a load, stress or vibration.

For `shape = [nc, ns, nt]`, supply exactly `ns+1` positive finite numbers
from root to tip. Each product with `thickness_ratio` must be strictly
between zero and one. Omission or `null` keeps the original uniform geometry
and checkpoint format. The Python APIs `WingCase` and `terra.mesh.wing`
accept a list or tuple. The case stores a tuple of floats, inherited when
changing incidence or other options with `dataclasses.replace`. If the span
mesh changes, provide a new station list sampled at the new locations.

## Geometry and mass

At chord station $x_i/c$, span station $j$ and layer node $k$, the local
ordinate in chord units is

$$
z_{ijk}/c = (2k/n_t - 1)\,h_{0012}(x_i/c)\,(t/c)\,s_j / 0.12 .
$$

Here $h_{0012}$ is the existing symmetric half-thickness, $t/c$ is
`thickness_ratio` and $s_j$ is the multiplier. The reference chord plane
stays fixed. Terra then rotates about the quarter chord. Chord spacing,
trimmed caps, planform reference area, logical IDs and clamp stay unchanged.
All layers scale together. The [ply axes](ply.md) retain their prescribed
angles relative to the reference chord and span, without fibre draping.

For a fixed set of Hex8 cells, each element volume is its uniform-profile
volume multiplied by $(s_j+s_{j+1})/2$. This follows from linear
interpolation along the uniform span intervals and a common scaling of all
layer heights. The dry mass is therefore affine in the multipliers for a
fixed material assignment and cut. Weight each cell by density and its
actual volume. A span average alone can misstate the mass of a hollow wing.

## Interfaces and estimates

- Linear and finite mechanics support both wall models. Diffuse markers
  follow the bilinear faces. Sharp walls require `displaced_mass=false`.
  With `skin_panels`, each untrimmed fluid vertex uses structural nodes at
  its own span station. The local multiplier cancels in the interpolation
  weights. The same map still reproduces affine motions and its transpose
  returns work-conjugate nodal loads.
- [Pockets](pockets.md) retain their linear, sharp-wall restriction. Their
  cell IDs stay fixed while the walls move with the profile. This changes
  air volume, fluid mass and possibly the [interior lattice](enclosed.md)
  dimensions. Verify wall spacing and pressure response again. Rigid,
  spring-mounted, beam, periodic-section and prescribed-pitch cases reject
  a station list.
- `terra estimate` gives nominal `thickness_cells_by_station` and their
  maximum `thickness_cells`. In `section` and, if requested, `fluid_section`,
  `station_areas_m2` and `station_max_thickness_cells` describe the sampled
  section polygons. The scalar area is the trapezoidal span mean and the
  scalar peak is the largest sampled thickness. Thin-chord fractions use
  the worst station and also appear in full under the `station_` prefix.
  The relative polygon area error is independent of the local scale.
- Varying thickness can warp a bilinear quad. The sharp wall splits it
  into two planar triangles. `triangulated_wall_volume_m3` gives their
  enclosed volume at rest, in `fluid_section` for the untrimmed wall and
  `section` otherwise. It can differ from span times the mean polygon
  area. Acoustic chambers use conforming Hex8 geometry. Interior sharp
  lattices use their own triangle volumes.

Keep the same list for restarts and timing pilots. Even explicit unit
multipliers are recorded. Cut import verifies the archived coordinates at
the original incidence before applying a new angle. Existing force archives
must match the physical mesh. For a changed profile, rebuild both solvers
and collect fresh coupled loads. A dry modal screen retains the changed
mass and stiffness but its thin-wing aerodynamics omit thickness effects.

Run `python -m pytest -q tests/test_span_profile.py` for dry checks of
geometry, volume, pressure work, transfer, archive recovery and compatibility.
These checks do not establish grid convergence or the accuracy of the
coupled response.
