"""Distortion, stability, objectivity and physical reuse of centered modes."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from terra.cli import execute, read_case
from terra.layup import clamped_wing
from terra.materials import get_material
from terra.mesh import block
from terra.solid import Solid
from terra.solid_archive import archive_solid, material_arrays
from terra.solid_hex import _SIGNS
from terra.wing import WingCase

LAW = get_material("al-6061-t6")


def build(mesh, points, mode):
    return Solid(points, mesh.cells, LAW, mesh.nodes("x-"), enhanced=mode)


def test_shuffled_warped_cells_and_rotated_axes():
    mesh = block((1, 1.5, 1.75), (1, 1, 1))
    x = mesh.points + np.random.default_rng(5).uniform(-0.22, 0.22, mesh.points.shape)
    model = build(mesh, x, "centered")
    K = model.K.toarray()
    assert np.linalg.norm(K - build(mesh, x, True).K.toarray()) > 0.001 * np.linalg.norm(K)
    local = mesh.cells[0]
    # All 24 right-handed relabellings. Internal modes must span the same space.
    count = 0
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            T = np.eye(3)[list(axes)] * np.array(signs)
            if np.linalg.det(T) < 0:
                continue
            ids = (_SIGNS @ T @ _SIGNS.T).argmax(axis=1)
            alt = Solid(x, local[ids][None], LAW, [], enhanced="centered")
            assert_allclose(alt.K.toarray(), K, rtol=2e-13, atol=4e-5)
            count += 1
    assert count == 24
    q = Rotation.from_rotvec([0.37, -0.81, 0.54]).as_matrix()
    rotated = build(mesh, x @ q.T + [3.0, 4.0, -7.0], "centered")
    R = np.kron(np.eye(8), q)
    assert_allclose(rotated.K.toarray(), R @ K @ R.T, rtol=1e-12, atol=9e-5)


def test_rank_and_ordering_on_a_warped_patch_family():
    rng = np.random.default_rng(459)
    mesh = block((1.0, 1.0, 1.0), (1, 1, 1))
    # Independent disconnected cells exercise a whole batch of operators.
    count = 151
    x = mesh.points[None] + rng.uniform(-0.18, 0.18, (count, 8, 3))
    x[:, :, 2] *= np.geomspace(0.03, 1, count)[:, None]
    ids = mesh.cells + 8 * np.arange(count)[:, None]
    models = [Solid(x.reshape(-1, 3), ids, LAW, [], enhanced=mode) for mode in (False, "centered")]
    compatible, centered = models
    eig = np.linalg.eigvalsh(centered._ke)
    assert np.all(abs(eig[:, :6]) < 1e-13 * eig[:, [-1]])
    assert np.all(eig[:, 6] > 1e-10 * eig[:, -1])
    # Condensing a local minimizer can only reduce the elastic energy.
    loss = np.linalg.eigvalsh(compatible._ke - centered._ke)
    assert np.all(loss[:, 0] > -1.0e-13 * eig[:, -1])
    assert np.array_equal(compatible._me, centered._me)


def test_affine_bricks_match_original_static_condensation():
    mesh = block((1.0, 0.44, 0.36), (3, 4, 2))
    x = mesh.points @ np.array([[1.4, 0.7, 0.21], [0, 1, -0.3], [0.02, 0, 0.8]])
    a, b = [build(mesh, x, m) for m in (True, "centered")]
    assert_allclose(a._ke, b._ke, rtol=2e-13, atol=2e-5)
    assert_allclose(a._b, b._b, rtol=1e-13, atol=1e-13)
    assert_allclose(a.modes(6)[0], b.modes(6)[0], rtol=1e-11)


def test_exact_bending_of_extruded_trapezoidal_wing():
    from tools.taper_check import moment, wing

    for shape in [(8, 8, 2), (8, 16, 2)]:
        c = wing(shape, enhanced_strain="centered")
        q = moment(c, centered=True)
        assert abs(q["extra_energy_fraction"]) < 1e-12
        assert abs(q["moment_compliance_relative_error"]) < 1e-6
        assert abs(q["tip_relative_error"]) < 1e-6


def test_solid_archive_retains_mode_and_rejects_unknown_labels(tmp_path):
    mesh = block((1, 1.5, 1.75), (2, 2, 2))
    x = mesh.points + np.random.default_rng(5).uniform(-0.05, 0.05, mesh.points.shape)
    model = build(mesh, x, "centered")
    data = dict(points=model.points, cells=model.cells, fixed=model.fixed, **material_arrays(model))
    np.savez(tmp_path / "solid.npz", **data)
    with np.load(tmp_path / "solid.npz", allow_pickle=False) as saved:
        restored = archive_solid(saved)
    assert restored.enhanced == "centered"
    assert np.array_equal(model._ke, restored._ke)
    for invalid in ("on", "false", 0, 1, ["centered"], {"mode": "centered"}):
        with pytest.raises(ValueError, match="enhanced"):
            build(mesh, x, invalid)
        with pytest.raises(ValueError, match="enhanced"):
            archive_solid(dict(data, enhanced=invalid))


@pytest.mark.astra
def test_centered_coupling_restart_and_stress_recovery(tmp_path):
    pytest.importorskip("astra_les")
    cfg = read_case(Path(__file__).parents[1] / "cases" / "wing-small.json")
    cfg.update(
        threads=1,
        shape=[6, 8, 4],
        steps=35,
        ramp_steps=15,
        snapshots=4,
        checkpoint_every=20,
        section_thickness_scale=np.linspace(1.15, 0.85, 9).tolist(),
        enhanced_strain="centered",
        modes=4,
        track_extrema=True,
    )
    path = tmp_path / "original"
    execute(cfg, path)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["enhanced_strain"] == "centered"
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    solid = clamped_wing(c, c.structural_geometry)
    assert solid.enhanced == "centered"
    with np.load(path / "fields.npz") as d:
        assert_allclose(
            solid.fields(d["u"][-1]).peak_von_mises, d["peak_von_mises"][-1], rtol=1e-10, atol=1e-8
        )
    part = tmp_path / "part"
    execute(dict(cfg, steps=20), part)
    resumed = tmp_path / "resumed"
    execute(cfg, resumed, restart=part / "restart")
    with np.load(path / "fields.npz") as a, np.load(resumed / "fields.npz") as b:
        for key in ("u", "v", "a", "force", "pressure", "nu_sgs", "peak_von_mises"):
            np.testing.assert_array_equal(a[key][-1], b[key][-1])
    with pytest.raises(ValueError, match="incompatible"):
        execute(dict(cfg, enhanced_strain=True), tmp_path / "bad", restart=part / "restart")
