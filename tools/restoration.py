"""Analytical restoration check on an independently numbered three-arm support.

Run from the source tree with python -m tools.restoration runs/restoration
"""

import argparse
from pathlib import Path

import numpy as np

from terra.cli import execute
from terra.loads import load_path
from terra.output import save_json

H = 0.01
E = 70.0e9
AREA = 2 * H**2
FORCES = np.array([[120.0, 0.0], [-95.0, 100.0]])  # switched arm and centre arm
CASE = dict(
    kind="solid-design",
    geometry="npz",
    material=dict(id="axial-check", model="isotropic", si=dict(E=E, density=2700.0, nu=0.0)),
    design=dict(volume_fraction=37 / 40, filter_radius_m=H / 2, iterations=6, minimum=1.0e-3),
)


def support(active):
    """Construct VTK Hex8s without using Terra mesh generators. Arm labels are y/H."""
    if active not in (0, 4):
        raise ValueError("use outside arm 0 or 4")
    vertices, cells, blocks = {}, [], []
    ring = ((0, 0), (1, 0), (1, 1), (0, 1))
    for i in range(-1, 5):
        for j in range(5) if i < 0 else (0, 2, 4):
            for k in range(2):
                corners = [(i + x, j + y, k + z) for z in (0, 1) for x, y in ring]
                cells.append([vertices.setdefault(pt, len(vertices)) for pt in corners])
                blocks.append((i, j, k))
    # Eliminate any possible dependence on structured node or element order.
    rng = np.random.default_rng(509)
    nodes, order = rng.permutation(len(vertices)), rng.permutation(len(cells))
    ijk = np.array(list(vertices))[nodes]
    blocks = np.asarray(blocks)[order]
    i, j, k = ijk.T
    loads = np.zeros((len(FORCES), len(ijk), 3))
    for column, y in enumerate((active, 2)):
        # Consistent surface traction on the two quads of the end section.
        tip = (i == 5) & (j >= y) & (j <= y + 1)
        loads[:, tip, 0] = FORCES[:, column, None] * np.where(k[tip] == 1, 2, 1) / 8
    return dict(
        points=ijk * H,
        cells=np.argsort(nodes)[np.asarray(cells)[order]],
        fixed=i <= 0,
        protected=blocks[:, 0] == 4,
        force_N=loads,
    ), blocks


def _check_stage(folder, active, blocks, result):
    # For nu=0, the solution is uniaxial and exactly representable by Hex8.
    # Five equal segments give the loaded arm compliance sum F² h / (E_i A).
    exact = (FORCES**2).sum(axis=1) * (5 * H) / (E * AREA)
    floor = CASE["design"]["minimum"]
    seeded = "binary_change_from_seed" in result
    # 22 protected cells. The initial budget for 18 active cells is 15.
    x = np.array([0.0, 1.0]) if seeded else np.full(2, 15 / 18)
    initial = FORCES**2 @ (2 + 3 / (floor + (1 - floor) * x**3)) * H / (E * AREA)
    np.testing.assert_allclose(result["initial_case_compliance_J"], initial, rtol=1e-8)
    i, j, _ = blocks.T
    mobile = (i >= 1) & (i <= 3)
    quiet = mobile & (j == 4 - active)
    with np.load(folder / "evolution.npz") as history:
        rho = history["density"]
        np.testing.assert_array_equal(rho[-1, quiet], 0.0)
        np.testing.assert_array_equal(rho[-1, ~quiet], 1.0)
        if seeded:
            restored = mobile & (j == active)
            np.testing.assert_array_equal(rho[0, restored], 0.0)
            change = result["binary_change_from_seed"]
            added, removed = change["added_cell_ids"], change["removed_cell_ids"]
            if (
                len(added) != 3
                or len(removed) != 3
                or not restored[added].all()
                or not quiet[removed].all()
            ):
                raise AssertionError("the changed cut must exchange three cells between outer arms")
    with np.load(folder / "binary.npz") as cut:
        mask = np.zeros(len(i), dtype=bool)
        mask[cut["cell_ids"]] = True
        if mask.sum() != 37 or not mask[~quiet].all():
            raise AssertionError("expected two full loaded bars and a connected idle tip")
    report = load_path(folder)
    np.testing.assert_allclose(result["binary_case_compliance_J"], exact, rtol=1e-10)
    np.testing.assert_allclose(result["final_case_compliance_J"], exact, rtol=1e-10)
    np.testing.assert_allclose(2 * report["case_elastic_J"], exact, rtol=1e-10)
    np.testing.assert_allclose(
        report["highest_stress"]["peak_von_mises_Pa"], 120 / AREA, rtol=1e-10
    )
    return dict(
        active_arm=active,
        reference_initial_case_compliance_J=initial,
        initial_case_compliance_J=result["initial_case_compliance_J"],
        reference_case_compliance_J=exact,
        binary_case_compliance_J=result["binary_case_compliance_J"],
        binary_cells=result["binary_cells"],
        regrown_cells=result["regrown_cells"],
        binary_change_from_seed=result.get("binary_change_from_seed"),
        mean_elastic_J=report["mean_elastic_J"],
        peak_von_mises_Pa=report["highest_stress"]["peak_von_mises_Pa"],
        peak_stress_case=report["highest_stress"]["stress_peak_case_zero_based"],
        max_compliance_case=result["binary_field_case_zero_based"],
    )


def verify(destination):
    root = Path(destination)
    root.mkdir(exist_ok=False, parents=True)
    stages, previous = [], None
    for k, active in enumerate((0, 4, 0), 1):
        source, folder = root / f"source-{k}.npz", root / f"design-{k}"
        model, blocks = support(active)
        np.savez_compressed(source, **model)
        summary = execute(CASE, folder, source=source, seed=previous)
        stages.append(_check_stage(folder, active, blocks, summary))
        previous = folder
    save_json(root / "comparison.json", stages)
    return stages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    verify(args.destination)
    print((args.destination / "comparison.json").read_text(), end="")
