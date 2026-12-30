# A dry mass limit for a structural design

On the [six-layer wing](measured-plies.md), the protected cells occupy 40.37% of the volume but carry **94.37% of the dry mass**. Removing about a third of the volume saves only about 3% of the mass. The reason is that the cells eligible for removal are all light honeycomb.

Choose exactly one constraint inside `design` for a [custom solid](custom-design.md), a bracket or a [wing](topology.md). The same controls apply to static and [harmonic](vibration-design.md) optimization.

| Key | Quantity limited | Reference |
| --- | --- | --- |
| `volume_fraction` | Fraction in (0, 1] | Geometric volume of the supplied envelope, including cells marked permanently void |
| `mass_fraction` | Fraction in (0, 1] | Dry mass of the uncut structure, excluding permanent voids |
| `mass_limit_kg` | Positive absolute limit in kilograms | Same dry material and mask accounting, independent of the fraction |

For example, save this as `mass.json`. For an absolute 40 g limit, replace `"mass_fraction": 0.97` with `"mass_limit_kg": 0.040`.

```json
{
  "kind": "wing-design",
  "first_step": 7600,
  "design": {
    "mass_fraction": 0.97,
    "filter_radius_m": 0.006,
    "iterations": 3
  }
}
```

With a completed [composite run](measured-plies.md#conditions-and-reproduction), this performs only static structural solves.

```sh
python -m terra run mass.json --source runs/rec-rad-composite-16 --out runs/dry-cut
python -m terra view runs/dry-cut --out runs/dry-cut.html
```

## Which mass counts

For a generic solid the supplied Hex8 cells define the body. Missing cells are outside the envelope. An input made from an earlier compact mesh therefore has that compact reference. To allow deleted material to return, keep the original source mesh and supply the prior design as `--seed`. For a wing the complete structured mesh defines the envelope, even when the saved load vectors came from an earlier cut. Only the declared permanent pockets are excluded from its reference dry mass. The protected skin, chamber walls, prescribed webs and any other fixed material count against the cap.

Let $V_i$ be a brick's reference volume, $\rho_i$ its material density and $x_i$ its retained fraction. Assign $m_i=\rho_i V_i$ to available bricks and zero to permanent voids. The reference mass is $M_0=\sum_i m_i$. The constraint is

$$
\sum_i m_i x_i \le M_{\max},\qquad
M_{\max}=f M_0 \quad\text{or an absolute limit in kg}.
$$

A protected cell has $x_i=1$. The fractional model uses this linear mass estimate for the budget. The numerical floor that stabilizes nearly empty cells contributes no physical allowance. The binary check uses whole cells and independently compares their sum with the rebuilt full-material solid. Neither the fluid inside or outside the wing nor the displaced-fluid correction to dynamic inertia enters the dry budget. Filling an already removed region for a later simulation preserves the design's recorded reference and limit. A new optimization with newly declared permanent pockets defines a new reference.

The static update ranks marginal compliance improvement per kilogram. The harmonic update projects the search direction to preserve the current dry mass. Both keep the spatial filter weighted by geometric volume. A mass-constrained design charges full cell masses for density groups, connecting paths, proposed webs and [boundary repair](manifold.md). Equal density groups, removal of disconnected cells and repair can leave headroom. The physical check allows roundoff of $10^{-10}M_0$. A cap below protected mass fails before optimization. Even an affordable protected mask can require an unaffordable connecting path. The path search is heuristic, so a rejected proposal does not prove that all layouts are infeasible.

The Python equivalent is `Topology(solid, filter_radius=0.006, mass_fraction=0.97)`. The original positional volume interface remains available. Low-level `cut` and `binary` can construct arbitrary comparison meshes. Use the case runner for budgeted selection and projection. Each cell retains its assigned density, stiffness and material axes when it returns. The optimizer cannot change material grades or ply angles.

## Reading the result

- `metadata.json` and `summary.json` record `mass_budget` with the requested parameter, reference mass, cap, protected mass and protected fraction. `mass_fraction` describes the final fractional design. Compare `binary_mass_fraction`, `binary_mass_kg` and `binary_mass_headroom_kg` with the limit. Volume fractions remain geometric.
- `evolution.npz` stores `cell_mass_kg` in original cell order for mass-constrained runs. Multiply each row of `density` by that vector to recover the fractional dry mass. The history records the next mass and added and removed kg per update. A cell can move more than once, so these accumulated transfers can exceed the net change.
- `binary.npz` preserves original IDs, material assignments and orientations. A seeded design's `binary_change_from_seed` compares physical cells. During `terra evolve` the cycle history reports removed, regrown and current kilograms. The [clearance audit](panel-audit.md) can remeasure a supplied cut against its declared budget.

## Independent checks and comparison

The [tests](../tests/test_mass_budget.py) include two equal-sized cells in axial series with equal stiffness, zero Poisson ratio and full masses 1 and 4 kg. At equal initial fractions the sensitivities are equal. With no filter mixing or move clipping, the optimality-criteria step gives $x_1/x_2=\sqrt{4}=2$. A 2.5 kg limit then yields $(5/6,5/12)$ and 62.5% volume. A 50% volume limit leaves both fractions at 0.5. The tests also cover a mixed aluminum and orthotropic solid, harmonic descent with displaced inertia, support paths, remeshed IDs, sealed voids and repeated design cycles with synthetic load snapshots.

To reproduce the [paired record](studies/mass-budget.json), use the same completed source. The first command builds both cuts. The second checks existing archives without solving.

```sh
python -m tools.mass_budget runs/rec-rad-composite-16 --out runs/mass-study
python -m tools.mass_budget runs/rec-rad-composite-16 --out runs/mass-study --audit
```

The [comparison script](../tools/mass_budget.py) uses three equally weighted end-equilibrium load vectors at steps 7600, 7800 and 8000, a 6 mm filter and three updates. It remeasures cell volumes from the trapezoidal cross sections and span, checks material axes and load transfer by original ID and compares twice the integrated strain energy to the reported static compliance. The source and cut hashes identify the specific archives used here.

| Constraint | Cells | Volume retained | Dry mass | Mass retained | Mean static compliance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncut | 1,440 | 100% | 41.62417 g | 100% | 12.23922 nJ |
| 97% dry mass | 1,114 | 68.1598% | 40.37354 g | 96.9954% | 15.21656 nJ |
| 68% volume | 1,112 | 67.9762% | 40.36632 g | 96.9781% | 15.22477 nJ |

The protected 720 cells weigh 39.28209 g. Both carbon cloth faces use 1,430 kg/m³. The 720 available cells all use a homogenized 48 kg/m³ core. See the [engineering records](materials.md) for material assumptions and sources. In this example the 97% mass cap is equivalent to a 68.2083% volume cap before rounding to whole cells. The mass cut retains two extra cells, original IDs 937 and 938. Neither cut required a manifold edit.

The mass cut saves **3.0046%** of the dry mass at the cost of **24.33% higher static compliance** under those fixed loads. The [dry vibration comparison](mass-modes.md) tracks a mode that moved from fourth to sixth and measures how much the response changes under identical harmonic forcing.

These short batches illustrate the constraint. They establish neither convergence nor strength, buckling resistance, clearance or manufacturability. The homogenized core is an idealization at this mesh scale. New coupled histories would be needed to determine how either cut affects aerodynamic loads, coupled vibration or flutter.
