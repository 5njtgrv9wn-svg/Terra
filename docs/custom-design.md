# Optimize a custom solid

Use `solid-design` for a three-dimensional Hex8 structure with one or more known sets of nodal loads. Terra minimizes their **mean static compliance** under a volume budget. It retains the clamps, loading pads and any other regions you protect. You can supply a mesh, reuse an existing solid solution or describe a block, tube or wing with named patches.

## Try a curved support with a through-hole

After [installing Terra](../README.md), run these commands from the repository root. Use fresh destinations.

```sh
python tools/make_design_example.py runs/support.npz
terra run cases/custom-design.json --source runs/support.npz --out runs/support
terra loads runs/support
terra view runs/support --out runs/support.html
terra run cases/custom-design.json --source runs/support.npz --seed runs/support --out runs/continued
```

The [example generator](../tools/make_design_example.py) curves and tapers the envelope, removes a central through-hole, then numbers the remaining nodes compactly. Both ends are clamped. The first load presses down with 1,000 N at one pad. The second applies 150 N sideways and 750 N down at the other. The two jambs of the opening stay solid. The [case file](../cases/custom-design.json) allows 55% of the envelope volume, including the protected material.

In a 15-update run, 60 of 300 cells were protected. The initial selection kept 163 cells, with one edge shared by four boundary faces. The default [boundary repair](manifold.md) removed cell 164 in the original numbering. The final solid kept 162 cells and 54.695% of the envelope volume. The varying cell sizes make the volume fraction different from the fraction of cells retained.

| Geometry | Mean compliance, J |
| --- | ---: |
| All material in the envelope | 0.001364 |
| Initial fractional design | 0.009177 |
| Final fractional design | 0.003349 |
| Repaired cut, solved again | 0.002479 |

Lower compliance means greater stiffness for the same applied forces. Partial material carries a stiffness penalty in the continuous design. Cutting a shape from that design removes the penalty in retained cells and changes the load paths. Either effect can dominate. Always inspect the separate physical solution.

## Supply your own mesh

Keep `"geometry": "npz"` in the case and supply one `--source` file created with `numpy.savez` or `numpy.savez_compressed`. Use real numbers, SI units, zero-based IDs and arrays readable with `allow_pickle=False`. For `n` nodes, `m` cells and `q` independent load cases the input is

| Array | Shape | Meaning |
| --- | --- | --- |
| `points` | `(n,3)` | Reference coordinates in metres. Every node must belong to a cell. |
| `cells` | `(m,8)` | Integer connectivity in [VTK Hex8 order](solid.md). Use a single conforming envelope connected through full faces. |
| `fixed` | `(n,3)`, `(n,)` or a list of IDs | Boolean mask of restrained components, Boolean mask of fully fixed nodes, or integer IDs of fully fixed nodes. Suppress all rigid motions. |
| `force_N` | `(n,3)` or `(q,n,3)` | Global nodal force vectors in N. At least one load must act on a free component. |
| `material_ids` | `(m,)` | Unicode [catalog IDs](materials.md) or embedded custom IDs in cell order. A single `material` in the JSON case overrides this array. |
| `custom_materials_json` | scalar | Optional Unicode string containing a JSON list of [custom SI material objects](materials.md). IDs must be unique and must avoid catalog names. |
| `enhanced` | scalar | Optional Boolean selecting enhanced linear strains. Defaults to true. Compatible Hex8 uses false. |
| `orientations` | `(3,3)` or `(m,3,3)` | Optional right-handed orthonormal axes. Each column is a material direction in global coordinates. |
| `protected` | `(m,)` | Optional Boolean mask of additional cells to keep solid. |
| `protected_faces` | `(p,4)` | Optional node IDs of exterior quadrilateral faces to preserve. Each row must match a mesh boundary face. A cavity wall counts as exterior. |

Neighbouring elements must traverse a shared face in opposite directions. Terra checks local element validity, face winding and graph connectivity. Check the original geometry separately for overlaps between cells that do not share a face.

For simultaneous inner and outer pressures, first integrate the surface tractions into nodal forces. **Add the forces from both surfaces within the same case.** Stack separate operating conditions along the first axis. Opposing loads treated as independent cases generally produce a different design from their sum.

Every cell incident to a constrained node, a loaded node in **any** case or a node of a protected face remains solid. For an unloaded wetted surface, provide `protected_faces` explicitly. For individual cells, you can also add `"protected_cells": [3, 18]` to the JSON case. All these protections combine. Leave enough volume to connect separated attachments and still allow material to move. Infeasible protection or connectivity raises an error.

A completed `solid` run's `fields.npz` can serve directly as the source. Terra accepts its `force` array or a cut model's `loads` in place of `force_N`. Supply exactly one such array. New solid results and design cuts carry embedded custom laws, the linear strain option and material axes when present. New cuts also retain the protected cells, including any unloaded pads. When importing an older standalone archive, supply any missing law, strain option or protection explicitly.

Starting from `binary.npz` restricts the design to the surviving geometry, with cell IDs relative to that compact input. To allow regrowth throughout the original domain, use the **original source** with `--seed PREVIOUS_DESIGN`. Terra checks the completed status, points, connectivity, protection and remaining volume allowance. If loads will move to another attachment, reserve both attachments from the start. The [three-arm experiment](topology.md#check-material-restoration-after-a-load-change) demonstrates this sequence.

## Design with named patches

To convert a [solid case](cases.md), change its kind to `solid-design`, remove `modes`, add `design`, and run without `--source`. The existing `loads` list represents one simultaneous load. Use `load_cases` instead for independent sets of simultaneous loads. Loaded patches are protected even where individual nodal forces cancel. Use `protect_patches` to preserve other surfaces.

```json
{
  "kind": "solid-design",
  "geometry": {"type": "block", "size": [0.16, 0.04, 0.04], "shape": [8, 2, 2]},
  "material": "al-6061-t6",
  "supports": {"x-": "xyz"},
  "protect_patches": ["y-"],
  "load_cases": [
    [
      {"patch": "x+", "force_N": [5, 0, -8]},
      {"patch": "x+", "pressure_Pa": 12500, "shear_Pa": [0, 500, 0]}
    ],
    [{"patch": "x+", "force_N": [0, 0, 25]}]
  ],
  "design": {"volume_fraction": 0.84, "filter_radius_m": 0.03, "iterations": 3}
}
```

The first case integrates to `[-15, 0.8, -8]` N. The second applies `[0, 0, 25]` N. The same surface quadrature and signs apply in the independent static solver.

## Inspect and reuse results

`metadata.json` records the source digest, applied resultant and moment about the origin for every load, and the protected volume fraction. `summary.json` lists individual `full_case_compliance_J`, `initial_case_compliance_J`, `final_case_compliance_J` and `binary_case_compliance_J` values in input order. The corresponding scalar metrics average over cases. The two field indices identify which case produced each exported displacement field.

Inspect `evolution.npz` for the density history and `binary.npz` for the compact mesh, original IDs, supports and all retained forces. For each independent case and each retained cell, `energy_density_by_case` gives mean strain energy density in J/m³ and `peak_von_mises_by_case` gives the largest Gauss-point von Mises stress in Pa. Each has shape `(q,m_retained)`. Use `volume` in m³ to integrate. The one-dimensional `peak_von_mises` and the single `displacement` field correspond to the case with the largest compliance.

To inspect the **second** operating condition of the curved support separately, save this file as `replay.json`.

```json
{"kind": "solid", "geometry": "npz", "load_case": 1}
```

```sh
terra run replay.json --source runs/support/binary.npz --out runs/support-second
terra loads runs/support-second
terra view runs/support-second --out runs/support-second.html
```

The static replay requires a zero-based `load_case` when there is more than one load. The output reports both the compact cell index and the original envelope index in `terra loads`. At linear equilibrium, twice the replay's `elastic_energy_J` should agree with `binary_case_compliance_J[1]`. For the equal-weight aggregate, use `terra loads runs/support`. Check every case for stress because maximum compliance and maximum stress can occur under different loads. Von Mises stress alone cannot predict anisotropic failure.

The [design notes](topology.md) describe material interpolation, filtering, bridge selection and connectivity checks. This workflow uses frozen loads. For fluid feedback, recompute loads on each proposed structure and verify any modified wet boundaries before reuse.
