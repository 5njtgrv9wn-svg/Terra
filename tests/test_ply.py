"""Independent stress transformations and through-thickness energy checks."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from terra.layup import clamped_wing, material_summary
from terra.materials import get_material
from terra.mesh import block, compact_mesh, skin, wing
from terra.output import save_json
from terra.ply import _recover, report
from terra.solid import Solid


def _frame(path, material, displacement, *, cut=False, enhanced=None, thickness=None):
    """Small wing in the run_wing archive format with a prescribed displacement."""
    shape = (4, 4, len(material) if isinstance(material, list) else 2)
    cfg = dict(kind="wing", shape=shape, alpha_deg=13, material=material, chord_m=0.08, span_m=0.16)
    if enhanced is not None:
        cfg["enhanced_strain"] = enhanced
    if thickness is not None:
        cfg["thickness_ratio"] = thickness
    mesh = wing(0.08, 0.16, 13, shape, thickness_ratio=cfg.get("thickness_ratio", 0.12))
    cell_ids = np.flatnonzero(skin(shape)) if cut else np.arange(len(mesh.cells))
    node_ids = np.unique(mesh.cells[cell_ids])
    mesh = compact_mesh(mesh, node_ids, cell_ids)
    solid = clamped_wing(SimpleNamespace(**cfg), mesh)
    u = displacement(mesh.points)
    frames = np.stack((0 * u, -0.5 * u, u))
    save_json(path / "case.json", cfg)
    save_json(path / "status.json", dict(status="complete"))
    save_json(
        path / "metadata.json",
        dict(
            material=material_summary(solid),
            **({"enhanced_strain": enhanced} if enhanced is not None else {}),
            structural_mass_kg=solid.mass,
            lattice_dt_s=0.002,
            effective_mass_kg=solid.mass - 1.2 * solid.volumes.sum(),
        ),
    )
    data = dict(
        step=[17, 41, 99],
        u=frames,
        points=mesh.points,
        cells=mesh.cells,
        volume=solid.volumes,
        node_ids=node_ids,
        cell_ids=cell_ids,
        material_ids=[m.id for m in solid.materials],
        energy_density=[solid.fields(v).energy_density for v in frames],
    )
    if solid.orientations is not None:
        data.update(orientations=solid.orientations)
    np.savez(path / "fields.npz", **data)
    return data


@pytest.mark.parametrize("angle", [-30.0, 0.0, 5.0, 30.0])
def test_off_axis_span_tension(tmp_path, angle):
    # A uniform uniaxial stress T along the global span. Derive local strain
    # directly from the engineering constants, without invoking D or gauss().
    spec = [dict(material="im7-8552", angle_deg=angle)]
    p = get_material("im7-8552").properties
    t = 2.0e6
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    a, b, h = t * c * c, t * s * s, -t * s * c
    ex = (a - p["nu12"] * b) / p["E1"]
    ey = b / p["E2"] - p["nu12"] * a / p["E1"]
    ez = -p["nu13"] * a / p["E1"] - p["nu23"] * b / p["E2"]
    gamma = h / p["G12"]
    local = np.array([[ex, gamma / 2, 0], [gamma / 2, ey, 0], [0, 0, ez]])
    q = Rotation.from_euler("YZ", [13, 90 + angle], degrees=True).as_matrix()
    _frame(tmp_path, spec, lambda x: x @ (q @ local @ q.T))
    r = report(tmp_path)
    json.dumps(r, allow_nan=False)
    assert r["step"] == 99 and r["time_s"] == pytest.approx(0.198)
    assert r["components"] == ["11", "22", "33", "12", "23", "13"]
    layer = r["layers"][0]
    assert_allclose(layer["axes_global"], q.T, atol=1e-14)
    for stat in ["mean", "min", "max"]:
        assert_allclose(layer["stress_Pa"][stat], [a, b, 0, h, 0, 0], atol=1e-4)
        assert_allclose(layer["strain"][stat], [ex, ey, ez, gamma, 0, 0], atol=1e-14)
    volume = r["volume_m3"]
    terms = 0.5 * volume * np.array([a * ex, b * ey, 0, h * gamma, 0, 0])
    assert_allclose(layer["signed_elastic_terms_J"], terms, atol=1e-14)
    if angle == 5.0:
        assert layer["signed_elastic_terms_J"][1] < 0
    assert r["elastic_J"] == pytest.approx(sum(terms))
    assert r["mass_kg"] == pytest.approx(volume * p["density"])
    reverse = report(tmp_path, step=41)
    assert reverse["elastic_J"] == pytest.approx(0.25 * sum(terms))
    assert reverse["layers"][0]["peak_stress"]["11"]["signed_Pa"] == pytest.approx(-a / 2)
    zero = report(tmp_path, step=17)["layers"][0]
    assert zero["energy_fraction"] is None and zero["peak_energy_density"] is None
    assert set(zero["peak_stress"].values()) == {None}


def test_carbon_honeycomb_pure_bending():
    # Generalized plane strain in the transverse direction, traction-free
    # thickness. Six perfectly bonded layers of the example airfoil, flattened.
    layup = json.loads((Path(__file__).parents[1] / "cases/wing-composite.json").read_text())[
        "material"
    ]
    L, B, H, kappa = 0.08, 0.02, 0.006, 0.15
    n = len(layup)
    mesh = block((L, B, H), (2, 2, n), origin=(0, 0, -H / 2))
    laws = [get_material(row["material"]) for row in layup]
    angles = [row["angle_deg"] for row in layup]
    q = Rotation.from_euler("z", angles, degrees=True).as_matrix()
    original = np.arange(len(mesh.cells))
    solid = Solid(
        mesh.points, mesh.cells, [laws[i % n] for i in original], [], orientations=q[original % n]
    )
    z = np.linspace(-H / 2, H / 2, n + 1)
    stiffness, contraction = [], []
    for law, angle in zip(laws, angles):
        p = law.properties
        v, r = p["nu12"], p["E2"] / p["E1"]
        d = 1 - v * v * r
        if angle == 0:
            stiffness.append(p["E1"] / d)
            contraction.append((p["nu13"] + v * p["nu23"]) / d)
        else:
            assert angle == 90
            stiffness.append(p["E2"] / d)
            contraction.append((p["nu23"] + v * r * p["nu13"]) / d)
    # Nodal values of exact displacement. Enhanced modes must recover the
    # quadratic intra-element bending and out-of-plane contraction terms.
    x, _, height = mesh.points.T
    u = np.column_stack([kappa * x * height, np.zeros(len(x)), -kappa * x * x / 2])
    u[mesh.indices, 2] -= kappa / 2 * np.r_[0, np.cumsum(contraction * np.diff(z**2))]
    expected = np.array(stiffness) * kappa**2 * L * B * np.diff(z**3) / 6
    density = expected[original % n] / (L * B * H / n)
    r = _recover(solid, u, mesh.shape, original, density)
    assert_allclose([row["elastic_J"] for row in r["layers"]], expected, rtol=1e-9)
    assert r["elastic_J"] == pytest.approx(sum(expected))
    assert r["materials"]["t300-weave"]["energy_fraction"] == pytest.approx(
        (expected[0] + expected[-1]) / sum(expected)
    )
    for i, row in enumerate(r["layers"]):
        component = 0 if angles[i] == 0 else 1
        center = (z[i] + z[i + 1]) / 2
        far = center + np.sign(center) * H / (2 * n * np.sqrt(3))
        stress_slope = stiffness[i] * kappa
        assert row["stress_Pa"]["mean"][component] == pytest.approx(stress_slope * center)
        peak = row["peak_stress"][r["components"][component]]
        assert peak["signed_Pa"] == pytest.approx(stress_slope * far)
        assert peak["xyz_m"][2] == pytest.approx(far)
        assert row["peak_energy_density"]["J_m3"] == pytest.approx(
            stress_slope * kappa * far**2 / 2
        )


def test_cut_wing_keeps_original_layers_and_volume_weights(tmp_path):
    layup = [
        dict(material=m, angle_deg=a)
        for m, a in (
            ("t300-weave", 0),
            ("nomex-eca-r-48", 90),
            ("nomex-eca-r-48", 90),
            ("t300-weave", 0),
        )
    ]
    data = _frame(tmp_path, layup, lambda x: x[:, 1:2] ** 3 * [0, 1e-3, 0], cut=True)
    r = report(tmp_path)
    assert r["cells"] == 56 and r["materials"]["nomex-eca-r-48"]["layers"] == [1, 2]
    assert sum(row["mass_fraction"] for row in r["layers"]) == pytest.approx(1)
    assert sum(row["energy_fraction"] for row in r["layers"]) == pytest.approx(1)
    for k, row in enumerate(r["layers"]):
        sel = data["cell_ids"] % 4 == k
        assert row["cells"] == sel.sum()
        vol = data["volume"][sel]
        assert row["mass_kg"] == pytest.approx(vol.sum() * get_material(row["material"]).density)
        y = data["points"][data["cells"][sel], 1]
        # The Hex8 displacement interpolates the exact cubic at the nodes.
        # Its mean axial strain is the secant slope across the cell.
        slopes = 1e-3 * np.ptp(y**3, axis=1) / np.ptp(y, axis=1)
        i = 1 if k in (1, 2) else 0
        assert row["strain"]["mean"][i] == pytest.approx(np.average(slopes, weights=vol))
        if k in (1, 2):
            assert row["strain"]["mean"][i] != pytest.approx(slopes.mean())
        peak = row["peak_energy_density"]
        assert peak["ijk"][-1] == k
        assert peak["original_cell"] == data["cell_ids"][peak["cell"]]


def test_homogeneous_archive_and_invalid_snapshots(tmp_path):
    spec = dict(id="coupon", model="isotropic", si=dict(E=5e8, nu=0.25, density=1500))
    data = _frame(tmp_path, spec, lambda x: x[:, 2:3] * [2e-5, -3e-5, 0])
    r = report(tmp_path)
    assert r["layers"][0]["angle_deg"] is None
    assert_allclose(r["layers"][0]["stress_Pa"]["mean"], [0, 0, 0, 0, -6000, 4000], atol=1e-7)
    for step in (0, 18, 17.0, True):
        with pytest.raises(ValueError, match="saved physical step"):
            report(tmp_path, step)
    data["energy_density"][-1][1] *= 2
    np.savez(tmp_path / "fields.npz", **data)
    with pytest.raises(ValueError, match="energies"):
        report(tmp_path)
    cfg = json.loads((tmp_path / "case.json").read_text())
    save_json(tmp_path / "case.json", dict(cfg, mechanics="finite"))
    with pytest.raises(ValueError, match="linear"):
        report(tmp_path)


def test_wrong_axes_fail_even_for_unloaded_frame(tmp_path):
    spec = [dict(material="im7-8552", angle_deg=25)]
    data = _frame(tmp_path, spec, np.zeros_like)
    np.savez(tmp_path / "fields.npz", **dict(data, orientations=np.tile(np.eye(3), (16, 1, 1))))
    with pytest.raises(ValueError, match="axes"):
        report(tmp_path)


@pytest.mark.parametrize("mode", [False, "centered"])
def test_compatible_bricks_and_conflicting_metadata(tmp_path, mode):
    load = [dict(material="t300-weave", angle_deg=0.0)]
    data = _frame(tmp_path, load, lambda x: x[:, 1:2] ** 2 * [0, 0, 0.02], enhanced=mode)
    frame = report(tmp_path)
    assert frame["enhanced_strain"] == mode
    assert frame["elastic_J"] == pytest.approx(data["volume"] @ data["energy_density"][-1])
    meta_path = tmp_path / "metadata.json"
    save_json(meta_path, dict(json.loads(meta_path.read_text()), enhanced_strain=True))
    with pytest.raises(ValueError, match="enhanced_strain"):
        report(tmp_path)


def test_rigid_support_has_no_stress(tmp_path):
    save_json(tmp_path / "case.json", dict(kind="wing", mount={}, modes=0, material=None))
    save_json(tmp_path / "status.json", dict(status="complete"))
    with pytest.raises(ValueError, match="rigid support"):
        report(tmp_path)


def test_saved_nonstandard_thickness_is_used(tmp_path):
    _frame(tmp_path, "al-6061-t6", lambda x: x * 1e-5, thickness=0.18)
    with np.load(tmp_path / "fields.npz") as field:
        volume = field["volume"].sum()
    assert report(tmp_path)["volume_m3"] == pytest.approx(volume)
