# Materials for Terra solids

Choose a material by its **ID and condition**. The engineering catalog has **318 records across 43 families from 45 sources**. It includes 260 isotropic and 58 orthotropic laws, with different product forms, test methods and temperatures for some grades. For example, `al-6061-t6` is nominal CNC stock and `al-6061-t6-sheet` represents sheet from a historical aerospace reference. A polymer tested at ultrasonic frequencies can behave very differently in a slow bending test.

These records supply elastic stiffness and inertia. They include measurements, estimates and inputs to published models. Check the `basis` and `condition` in each material report. **None defines design allowables.**

Every packaged solid has a mass density and a complete linear elastic law in three dimensions. Terra uses kilograms, metres, seconds and pascals. The catalog is local and read-only. No lookup requires a network connection.

## Find and inspect a record

```sh
python -m terra materials "carbon epoxy"
python -m terra materials "honeycomb"
python -m terra materials --show im7-8552
python -m terra materials --show b4c-us
python -m terra materials --show copper
python -m terra materials "foam" --json
```

```python
from terra.materials import catalog, get_material, search

candidates = search("aluminum sheet")
for m in candidates:
    print(m.id, m.condition, m.density, m.E)

ply = get_material("im7-8552")
print(ply.properties["E1"])  # Pa along local fiber direction
print(ply.provenance("E1"))  # source, original values and units
D = ply.stiffness()  # local 6 by 6 matrix in Pa
record = ply.as_dict()  # JSON-ready values and sources
all_engineering = catalog()  # independent ID-to-Material mapping
```

A search matches all words, ignoring case, in the ID, name, family, condition or basis. A lookup by ID never substitutes a nearby grade. Use `m.E` and `m.nu` for isotropic materials. For orthotropic materials these are `None` and `m.properties` provides directional constants.

| Example ID | Representation | Important distinction |
| --- | --- | --- |
| `al-2024-t3`, `al-7075-t6`, `ti-6al-4v`, `inconel-718` | Isotropic alloy in the stated temper or condition | Tension modulus used where tension and compression differ |
| `silicone-wing` | Small-strain model wing membrane | 6.5 MPa, 0.48 and 1290 kg/m³ from [Ismail et al., Table 2](https://doi.org/10.4028/www.scientific.net/AMR.980.102) |
| `sylgard-184-22c` | Temperature-specific PDMS model | Nearly incompressible. The different temperature records are individual laws from [Mao et al., Table 2](https://doi.org/10.3390/mi12060669) |
| `im7-8552` | Unidirectional carbon epoxy | Use the local 1-axis along the fiber and the 3-axis through thickness. See [NASA ACC, Tables II and III, p. 10](https://ntrs.nasa.gov/citations/20170010327) |
| `t300-weave`, `sw100a-100a` | Bidirectional carbon and glass wing cloth | Individual ply models from [Nan et al., Table 1](https://doi.org/10.3390/machines12120907) |
| `glass-biax-sand`, `glass-triax-sand` | Equivalent glass layers | The orientation group is already homogenized as described in [Sandia, Table B-1](https://www.energy.gov/sites/prod/files/2019/12/f69/SAND2019-14173-Optimized.pdf#page=68) |
| `flax-polyester-32`, `flax-polyester-37`, `flax-polyester-38` | Unidirectional lamina estimates | The suffix is fiber volume percent. The three regions of the [Manconi et al. footbridge, Tables 3–4](https://doi.org/10.1016/j.compositesb.2024.112084) use the same nominal density |
| `agard-445-6` | Equivalent weakened wing continuum | Use the benchmark's orientation and supports in [the structural notes](solid.md) |
| `rohacell-31`, `pu-foam-12` | Lightweight polymer foams | Check strain amplitude and loading rate. The second uses [low-strain compression measurements](https://ipsl.lk/documents/TechSession/2011/ipsl11-01.pdf) |
| `nomex-eca-r-48`, `al-honeycomb` | Effective honeycomb cores | Local 3 is through thickness. `nomex-phenolic` represents the dense cell wall |
| `sitka-spruce`, `balsa`, `balsa-core` | Orthotropic wood | Respect the different axes below |
| `ptfe`, `hdpe-us`, `pla-raster` | Static, ultrasonic and printed-layer models respectively | Inspect the condition before comparing the entries |
| `epoxy` | Generic resin assumption in the crossflow cases | 4.5 GPa, 0.4 and 1200 kg/m³ from [Gay, Table 1.4](https://api.pageplace.de/preview/DT0400.9781000634563_A43140960/preview-9781000634563_A43140960.pdf#page=41). For a characterized formulation see `epoxy-mpda` |
| `copper`, `zinc`, `molybdenum` | Ambient isotropic polycrystal estimates | The first two use effective Lamé parameters. The third uses the source’s analytical average |
| `b4c-us`, `ysz-early-us`, `zeolite-pu-3-us` | Ultrasonic elastic estimates | The last has a negative dynamic Poisson ratio of −0.119 in the tested porous sample |
| `bk7-us`, `tib2`, `tib2-crystal` | Glass, polycrystal and oriented ceramic | The hexagonal crystal uses local 3 as its c-axis |
| `silicon-110` | Single-crystal wafer model | Use local 1, 2, 3 along [110], [−110], [001] respectively |
| `concrete-28` | Uncracked normal-weight concrete estimate | The grade names refer to compressive strength used for [the elastic estimate](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/05062/chapt2c.cfm) |

## Use a measured material

In a case JSON file, replace the value of `material` with a catalog ID or an object. These illustrative numbers show the input format.

```json
{
  "material": {
    "id": "coupon-8",
    "name": "Wing spar coupon",
    "condition": "Demonstration values",
    "model": "isotropic",
    "si": {"E": 7.0e10, "nu": 0.3, "density": 2700.0}
  }
}
```

Pass the inner object to `get_material(spec)`. Give it a distinct `id`. A name and condition are optional. Custom case IDs cannot override published IDs or the reserved `dft-` namespace. SI values must be numbers. Unknown properties and incomplete models raise an error. Terra cannot detect a modulus entered in GPa where Pa are expected.

| Model | Required keys inside `si` |
| --- | --- |
| `isotropic` | `E`, `nu`, `density` |
| `orthotropic` | `E1`, `E2`, `E3`, `nu12`, `nu23`, `nu13`, `G12`, `G23`, `G13`, `density` |
| `transverse` | `E1`, `E2`, `nu12`, `nu23`, `G12`, `density` |

Custom input carries the basis `custom SI`. Terra stores the SI properties, local `stiffness_Pa` matrix and strain convention in the material report. The report includes derived quantities and provenance fields, so pass the original case object when creating a second case. A transverse input expands to an orthotropic law with all nine constants.

A Python workflow can provide constants directly, including different materials and right-handed axes per cell.

```python
import numpy as np
from terra.materials import Material, get_material
from terra.solid import Solid

coupon = Material.isotropic(E=70e9, nu=0.3, density=2700.0, name="Example")
face = get_material("im7-8552")
core = get_material("nomex-eca-r-48")


def sandwich(mesh, face_mask, fixed):
    # face_mask identifies the outer layers in the given mesh.
    mats = [face if skin else core for skin in face_mask]
    q = np.tile(np.eye(3), (len(mesh.cells), 1, 1))
    # Columns are the local basis vectors in global coordinates.
    # Face fibers point along +y and the thickness direction is +z.
    q[np.asarray(face_mask, dtype=bool)] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    return Solid(mesh.points, mesh.cells, mats, fixed, orientations=q)
```

Use one or more elements across each modeled layer and check refinement. Shared nodes enforce perfect bonding. The built-in single-material cases use global axes by default. For an imported solid mesh, `material_ids` can supply a catalog ID per cell and `orientations` can specify the local axes. See [solid mechanics](solid.md).

For Python-created solids, `terra.solid_archive.material_arrays(solid)` returns the NPZ material fields. If several laws use the constructor's default `custom` ID, the writer assigns distinct IDs within the archive in order of first use. Give each law an explicit unique ID to track it across meshes. Conflicting named laws and modified catalog records carrying their original ID raise an error.

## Choose the right laminate representation

The mesh sets the layer thickness. The layup or cell axes set its orientation. Apply the angle to the **material represented by the ID**.

- For an individual `im7-8552` ply, [NASA Tables II–III](https://ntrs.nasa.gov/api/citations/20170010327/downloads/20170010327.pdf#page=10) give an axial modulus of 152.689 GPa in tension and 140.653 GPa in compression. Terra uses the tensile value for both signs of strain. To match the paper’s nominal ply thickness, model each ply as 0.183 mm thick.
- For `glass-biax-sand` and `glass-triax-sand`, [Sandia Table B-1, note 6](https://www.energy.gov/sites/prod/files/2019/12/f69/SAND2019-14173-Optimized.pdf#page=68) already combines the indicated angles by classical lamination theory. Rotate the entire group once. To resolve each ply separately, use a unidirectional law appropriate to the fiber volume fraction and assign each angle explicitly.
- A fabric with equal in-plane moduli can still have different transverse shear moduli. For `t300-weave`, [Nan et al., Table 1](https://doi.org/10.3390/machines12120907) give `G13 = 3.14` and `G23 = 1.312` GPa. In the `nomex-eca-r-48` core, the typical values are `G13 = 42.4` and `G23 = 25.0` MPa, labeled W and L respectively in [Gornet et al., Table 1](https://cdn.techscience.cn/files/cmc/2006/v4n2/cmc.2006.004.063.pdf#page=5). Check the supplier's directions before substituting another product.

For a linear wing run, [`terra ply`](ply.md) reports local stresses, mass and elastic energy per computational layer. A homogenized layer yields a group response. Its internal fibers, cell walls or constituent plies remain unresolved.

The [graphite/epoxy cantilever comparison](oh-panel.md) uses the same 3-D orthotropic law in two measured 12-ply panels. It checks bending and torsional frequencies against hammer tests and shows which mode a normal laser measurement can miss.

## Elastic conventions and checks

The matrix acts on local strains in the order `11, 22, 33, 12, 23, 13`. Shear entries are engineering strains, twice the corresponding tensor shear. The three shear stress entries are physical shear stresses in the same order. The first subscript in `nu12` gives the uniaxial loading direction. Under loading along 1, the ratio is minus the transverse strain along 2 divided by the strain along 1.

- Isotropic input requires positive density and modulus, with `-1 < nu < 0.5`. The implementation derives the shear modulus from `E / (2 (1 + nu))`.
- Orthotropic normal compliance has diagonal entries `1/Ei` and symmetric off-diagonals `-nuij/Ei`. Terra inverts this block and places `G12, G23, G13` on the shear diagonal. An orthotropic Poisson ratio may exceed 0.5. Positive definite stiffness is checked for every law.
- In a transversely isotropic input, 1 is the unique axis. Terra uses `E3 = E2`, `nu13 = nu12`, `G13 = G12` and `G23 = E2 / (2 (1 + nu23))`. Where a paper supplies all nine orthotropic constants, Terra preserves them even if two moduli happen to be equal.
- Measurements of the same nominal grade can differ by orientation, heat treatment, strain, rate, frequency and specimen geometry. Solver checks address signs, reciprocity and elastic stability. Independent material characterization is still necessary for quantitative predictions.

## Where the numbers come from

The [source index](../terra/data/sources.csv) maps each row in the [isotropic](../terra/data/isotropic.csv), [Lamé](../terra/data/lame.csv), [orthotropic](../terra/data/orthotropic.csv) and [transverse](../terra/data/transverse.csv) tables to a publication or data sheet. Each record carries a locator and units. The API returns inputs and calculation methods for every property. See [credits and terms](../terra/data/NOTICE.md) for attribution, modifications and source-specific reuse information.

- The alloy references use [DOT/FAA/AR-MMPDS-01](https://www.kitplanes.com/wp-content/uploads/2019/06/MMPDS.pdf), January 2003. Page numbers in the rows refer to this PDF. These historical elastic inputs do not confer present-day design approval. See the [publisher's edition history](https://www.mmpds.org/about-us/mmpds-history/). A named isotropic approximation may use the indicated longitudinal or primary modulus. The elastic law derives its own consistent shear modulus even if the source also reports a measured shear modulus.
- The [wood table](../terra/data/wood.csv) uses the [USDA Wood Handbook, chapter 5](https://research.fs.usda.gov/treesearch/62244), Tables 5–1, 5–2 and 5–3a. These estimates describe clear wood near 12% moisture. Axes are longitudinal, radial and tangential (L/R/T). `SG12` uses oven-dry mass and volume at 12% moisture. The wet density estimate is `1000 × 1.12 × SG12` kg/m³. The axial modulus estimate is `1.10 × E_bend` per the shear correction in note c. Table 5–1 ratios scale this modulus. Table 5–2 supplies the major Poisson ratios. The reverse ratios follow reciprocity. For coast Douglas-fir and old-growth redwood, the ratios apply to the species and the bending modulus and specific gravity to the indicated subtype.
- The separately sourced `balsa` teaching example uses L/T/R. For `balsa-core`, Terra infers grain along local axis 3 from the stiffness in [Verma et al., Table 4](https://doi.org/10.1016/j.compstruct.2018.11.001). The modulus along 3 is 2.73 GPa, compared with 0.05 GPa along 1 and 2.
- The elemental [Lamé parameters](../terra/data/lame.csv) are from [Blaschke, Tables 1–2](https://doi.org/10.3390/ma12060948). Use the reported effective polycrystal parameters, including analytical averages for Mo and Zr. Terra computes `E = μ(3λ + 2μ)/(λ + μ)` and `nu = λ/[2(λ + μ)]`. These are ambient isotropic estimates. The crystal structure in the condition describes the grains.
- IDs ending in `-us` are isotropic estimates from ultrasonic observations. [Ono 2020, Appendix A](https://doi.org/10.3390/app10155265) provides metal, polymer and nonmetal specimens. The conditions identify metal samples by Vickers hardness where available. [Ono 2022, Table 4 and Appendix A](https://doi.org/10.3390/app122413026) identifies the cobalt binder in `wc-us` and supplies further ceramic, mineral and composite tests. The test number distinguishes specimens and retests, including thinned and polished samples. Frequency dependence can matter especially for polymers. [Warfield and Barnet, Table 1](https://www.academia.edu/77017783/Elastic_constants_of_bulk_polymers) reports separate static polymer measurements at 25 °C.
- The three cold-sprayed tungsten entries use [Cizek et al., Tables 1–2](https://doi.org/10.3390/coatings9120836). Percentages describe feedstock by mass. The elastic measurements are along the spray direction, with reported method standard deviations of 0.30 g/cm³, 10 GPa and 0.020 for density, E and Poisson ratio respectively. Using these constants in other directions assumes isotropy. Particle bonding can make the coating more compliant than the bulk material.
- For `petg`, [Guessasma et al., Table 2](https://doi.org/10.3390/polym11071220) reports a filament density range. The CSV expresses it as `1.26..1.28` g/cm³. Terra uses its midpoint and retains both endpoints in the density citation.
- The carbon and glass wind turbine examples assume transverse isotropy with `nu23 = nu12`, as specified in the [COMSOL example](https://doc.comsol.com/6.3/doc/com.comsol.help.models.compmat.wind_turbine_composite_blade/wind_turbine_composite_blade.html). The corresponding in-plane parameters and density are also given by [Cox and Echtermeyer, Table 1](https://doi.org/10.1016/j.egypro.2012.06.101). The 3-D extension is a modeling choice. For `silicon-110`, [Bao et al., Eq. 1](https://doi.org/10.3390/mi10090626) gives `nu23 = 0.36` and the reverse `nu31 = 0.28`. Equivalent in-plane directions give `nu13 = nu23`. The reciprocal value `nu13 × E3/E1` rounds to 0.28.
- Unit conversion uses 0.45359237 kg per pound of mass, 0.0254 m per inch and 9.80665 m/s² for standard gravity. `Msi` means a million pounds-force per square inch. A tabular unit of 10¹⁰ dyn/cm² is 1 GPa. Both g/cm³ and Mg/m³ are 1000 kg/m³. One tonne/mm³ is 10¹² kg/m³ and one kg/mm³ is 10⁹ kg/m³.

### Checks against the source tables

The review covered all 318 engineering records, checking values, units, axis order and available grade and condition information. The 260 isotropic entries include 97 FAA selections, 87 ultrasonic estimates, 13 Lamé conversions and 63 other records. The 58 directional laws use 30 sets of orthotropic constants, five transversely isotropic models and 23 USDA wood estimates. These checks target transcription and model assembly. A manufactured part still requires its own characterization.

The [regression tests](../tests/test_materials.py) check the stiffness matrix against separately reported components for titanium diboride. For representative ultrasonic records, they recover longitudinal and transverse speeds as `sqrt(D11 / density)` and `sqrt(G / density)`, where `D11` is the first diagonal entry of the isotropic 3-D stiffness. Across all 27 selections from Ono 2022 the largest discrepancy with the wave speeds in Tables 3, 5–7 and A4 was 0.21%. This checks consistency with the underlying measurements. The negative ratio in `zeolite-pu-3-us` is consistent with the measured speed ratio. It should not be assumed for a different pore structure or a static load.

Two sources give inconsistent densities. The choices below affect mass and natural frequencies.

- `carbon-hm-epoxy-55` uses 1.7 g/cm³ from [NTNU Table 1, carbon/epoxy (b)](https://nilspv.folk.ntnu.no/TMM4175_LEGACY/material-properties.html). The worked example on the same page uses 1.8 g/cm³.
- The five `concrete-*` records use 2,286 kg/m³ from the [FHWA discussion preceding Figure 77](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/05062/chapt2c.cfm). This converts to about 142.7 lb/ft³. The parenthetical 5,040 lb/ft³ in that paragraph is inconsistent with the SI value.

## Optional crystal screening set

An independent collection contains **1,128 zero-temperature, zero-pressure density functional theory (DFT) predictions**. These are labeled `DFT-VRH` and are available only by explicit selection. Ordinary engineering searches, case IDs and validation examples exclude them.

```sh
python -m terra materials --crystals Nb4CoSi
python -m terra materials --crystals --show dft-mp-10003
```

```python
from terra.materials import crystal_catalog, search_crystals, get_crystal

phases = search_crystals("Nb4CoSi")
phase = get_crystal("dft-mp-10003")
print(phase.provenance("E").inputs)  # bulk and shear bounds in GPa
```

Each ID identifies a Materials Project phase. Formula alone may match multiple phases. The law approximates a dense, untextured **isotropic aggregate**. It discards individual crystal orientation. It does not model defects, porosity, fabrication history, finite temperature or phase transformations.

The [de Jong et al. dataset](https://doi.org/10.5061/dryad.h505v) provides a relaxed unit cell and a stiffness tensor for each phase. Terra uses the published Voigt–Reuss–Hill (VRH) estimates of bulk modulus K and shear modulus G. The Voigt and Reuss values bracket the idealized homogenization and can indicate sensitivity to grain orientation. They cannot quantify statistical uncertainty. [Tables 1–2 of the accompanying paper](https://doi.org/10.1038/sdata.2015.9) define the fields and units.

- `E = 9 K G / (3 K + G)` and `nu = (3 K − 2 G) / (6 K + 2 G)`. Both input moduli are in GPa. Terra converts E to Pa.
- The ideal density is the sum of the atomic masses in the POSCAR cell divided by its relaxed volume. The conversion uses [CODATA 2022, Table XXXII](https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf#page=44) for `1 u = 1.66053906892 × 10⁻²⁷ kg` and 10⁻³⁰ m³ per Å³. Central atomic weights are from the **Commission on Isotopic Abundances and Atomic Weights, [Abridged Standard Atomic Weights 2024](https://www.ciaaw.org/abridged-atomic-weights.htm), © CIAAW/IUPAC 2024**. See [their terms](https://www.ciaaw.org/impressum.htm) for attribution, translation and commercial use.
- The offline converter checks the cell volume, site counts, individual atom labels, mass data, tensor symmetry and elastic stability. It recomputes the Voigt and Reuss estimates from the tensor and its inverse and compares the resulting bounds, averages and Poisson ratio with the archive. These checks establish internal consistency only.

The converter excludes 53 of the 1,181 source entries. Each entry counts once, under the first condition that fails.

| Reason for exclusion | Phases |
| --- | ---: |
| Technetium has no standard atomic weight | 7 |
| Smallest stiffness eigenvalue below 1% of the largest in the reported Voigt representation | 8 |
| A Reuss modulus at or below 2 GPa | 1 |
| Recomputed properties differ from archived values beyond `1e-8 + 1e-6 × abs(archived)`, with moduli in GPa | 37 |

The eigenvalue and numerical precision cutoffs are conservative selection choices. The last group includes rounded source values, so an exclusion alone does not indicate physical instability.

### Rebuild from source

Download the [matminer 0.4.2 source archive from PyPI](https://pypi.org/project/matminer/0.4.2/#files) without installing it. The [converter](../tools/materials_crystals.py) checks the SHA-256 digest before reading the CSV member. It requires NumPy and the Python standard library. The first command compares the output byte for byte. The second deliberately replaces the packaged CSV.

```sh
python tools/materials_crystals.py /path/to/matminer-0.4.2.tar.gz
python tools/materials_crystals.py /path/to/matminer-0.4.2.tar.gz --write
```

See [material data credits](../terra/data/NOTICE.md) for attribution and reuse terms.

## Scope for optimization and flutter

A local elastic energy density identifies a load path **for the supplied load cases**. Include multiple time samples, both flow interfaces where relevant and inertial effects in the design assessment. Changing material or geometry changes the mass matrix and vibration modes. Recompute them and repeat the coupled response before drawing conclusions about stability.

The data do not define strength allowables, yielding, failure, fatigue, fracture, damping, viscoelasticity, thermal expansion or nonlinear foam and rubber behavior. A porous frame entry represents the solid skeleton only. Check mesh sensitivity for near-incompressible materials and very stiff directional cores. A flutter prediction also needs suitable structural damping, experimentally relevant boundary conditions and resolved unsteady loads.
