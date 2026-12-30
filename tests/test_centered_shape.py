"""Independent checks of the volume-centered enhanced strain shape gradient."""

import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse.linalg import spsolve

from terra import pockets
from terra.layup import clamped_wing
from terra.materials import get_material
from terra.shape_design import _rates, step
from terra.solid import Solid
from terra.wing import WingCase

_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)


def _strain(grad):
    columns = []
    for g in grad:
        for axis in np.eye(3):
            a = np.outer(axis, g)
            shear = (a + a.T)[[0, 1, 0], [1, 2, 2]]
            columns.append(np.r_[a.diagonal(), shear])
    return np.column_stack(columns)


def _condensed(x, law):
    """Independent complex-valued 33-DOF assembly and Schur complement."""
    q = np.array(list(product((-1, 1), repeat=3))) / np.sqrt(3.0)
    deriv = np.empty((8, 8, 3))
    for j in range(3):
        others = np.delete(np.arange(3), j)
        factors = 1 + q[:, None, others] * _CORNERS[None, :, others]
        deriv[:, :, j] = _CORNERS[:, j] * factors.prod(axis=-1) / 8
    jac = x.T @ deriv
    w = np.linalg.det(jac)
    jac0 = x.T @ _CORNERS / 8
    mean = (w[:, None] * q).sum(axis=0) / w.sum()
    system = np.zeros((33, 33), dtype=x.dtype)
    for node, J, dn, weight in zip(q, jac, deriv, w):
        grad = dn @ np.linalg.inv(J)
        extra = np.diag(node - mean) @ np.linalg.inv(jac0)
        b = _strain(np.vstack([grad, extra]))
        # Use the analytic transpose, without conjugating the perturbation.
        system += weight * b.T @ law @ b
    correction = np.linalg.solve(system[24:, 24:], system[24:, :24])
    return system[:24, :24] - system[:24, 24:] @ correction


def test_centered_condensation_derivative_for_a_warped_cell():
    rng = np.random.default_rng(23)
    x = _CORNERS * [0.4, 0.7, 0.25] + 0.08 * rng.normal(size=(8, 3))
    dx = rng.normal(size=x.shape)
    solid = Solid(x, np.arange(8)[None], get_material("glass-epoxy"), [], enhanced="centered")
    d, w, b = solid._d[0], solid._weights[0], solid._b[0]
    norm = np.linalg.norm
    ke = _condensed(x, d)
    assert norm(solid._ke[0] - ke) < 1e-12 * norm(ke)
    right = _CORNERS[:, 1] > 0
    rates = _rates(x[None], dx[None], right[None], solid._d, solid._weights, solid.enhanced)
    for moving, (trace, db) in zip((~right, right), rates):
        # The reference differentiates the entire condensation, including
        # the minimizing internal amplitudes. The analytic rate holds them fixed.
        eps = 1e-24
        exact = _condensed(x + 1j * eps * dx * moving[:, None], d).imag / eps
        left = b.swapaxes(-1, -2) @ d
        change = left @ db[0]
        change = change + change.swapaxes(-1, -2) + trace[0, :, None, None] * (left @ b)
        analytic = (w[:, None, None] * change).sum(axis=0)
        assert norm(analytic - exact) < 1e-12 * norm(exact)


def _wing(**kwargs):
    data = json.loads((Path(__file__).parents[1] / "cases/wing-small.json").read_text())
    data.pop("kind")
    data.update(shape=[4, 5, 3], cosine=0.5, alpha_deg=8, threads=1, enhanced_strain="centered")
    data.update(kwargs)
    return WingCase(**data)


def _loads(c):
    mesh = pockets.carve(c, c.structural_geometry)
    tip = mesh.nodes("tip")
    f = np.zeros((3, *mesh.points.shape))
    f[0, tip, 2] = 1 / len(tip)
    f[1, tip, 1] = 0.1 / len(tip)
    f[2, tip, 2] = np.sign(mesh.points[tip, 0] - 0.5 * c.chord_m) / len(tip)
    if c.pockets:
        # Freeze the initial pressure resultant at every wet node. Neither
        # the areas nor the pressure are recomputed on perturbed shapes.
        (chamber,) = pockets.regions(c, mesh)
        f = np.concatenate((f, pockets.force(chamber)[None]))
    return f


def _resolved(case, s, loads):
    c = replace(case, section_thickness_scale=list(s))
    solid = clamped_wing(c, pockets.carve(c, c.structural_geometry))
    assert solid.enhanced == "centered"
    free = solid.free
    f = loads.reshape(len(loads), -1).T[free]
    u = spsolve(solid.K[free][:, free].tocsc(), f)
    return solid.mass, (f * u).sum(axis=0)


def _sandwich():
    return _wing(
        shape=[5, 4, 4],
        alpha_deg=-13,
        cosine=0.25,
        section_thickness_scale=[1.1, 0.91, 1.15, 1.02, 0.95],
        material=[
            {"material": "t300-weave", "angle_deg": 32},
            {"material": "nomex-eca-r-48", "angle_deg": 90},
            {"material": "glass-epoxy", "angle_deg": -17},
            {"material": "im7-8552", "angle_deg": 65},
        ],
        wall="sharp",
        displaced_mass=False,
        pockets=[
            dict(
                name="gas",
                cells=[[1, 1, 1], [4, 3, 3]],
                rho_kg_m3=1.2,
                sound_m_s=343,
                initial_Pa=100,
            )
        ],
    )


def test_frozen_load_derivative_with_pocket_and_rotated_layers():
    c = _sandwich()
    f = _loads(c)
    assert len(f) == 4 and f[-1].any() and f.shape[1] < len(c.structural_geometry.points)
    r = step(c, f, fixed=[1])
    assert r["status"] == "improved"
    assert r["before"][1] == r["after"][1]
    assert max(abs(np.diff(r["after"]))) <= 0.30 + 2e-14
    s = np.array(c.section_thickness_scale)
    h = 5e-4
    gradient, mass_derivative = [], []
    for direction in np.eye(len(s)):
        ma, ca = _resolved(c, s + h * direction, f)
        mb, cb = _resolved(c, s - h * direction, f)
        gradient.append((ca - cb).mean() / (2 * h))
        mass_derivative.append((ma - mb) / (2 * h))
    assert_allclose(mass_derivative, r["mass_gradient_kg"], rtol=1e-8, atol=0)
    norm = np.linalg.norm
    error = norm(np.subtract(gradient, r["gradient_J"])) / norm(gradient)
    assert error < 4e-6
    for when in ("before", "after"):
        mass, samples = _resolved(c, r[when], f)
        assert_allclose(samples, r[f"sample_compliance_{when}_J"], rtol=1e-7, atol=0)
        assert mass == pytest.approx(r["mass_before_kg"], rel=1e-12)


def test_reassemble_rejected_and_accepted_shapes_at_the_same_mass():
    c = _wing()
    f = _loads(c)
    r = step(c, f, move=1.5, lower=0.08, upper=3.5, max_jump=None)
    assert r["status"] == "improved"
    assert r["line_search_factor"] == 0.5
    assert [t["factor"] for t in r["trials"]] == [1.0, 0.5]
    assert r["predicted_change_J"] < 0
    initial = np.asarray(r["before"])
    direction = (np.asarray(r["after"]) - initial) / r["line_search_factor"]
    mass, before = _resolved(c, initial, f)
    for trial in r["trials"]:
        shape = initial + trial["factor"] * direction
        m, samples = _resolved(c, shape, f)
        assert m == pytest.approx(mass, rel=1e-12)
        assert samples.mean() == pytest.approx(trial["compliance_J"], rel=1e-7)
    assert r["trials"][0]["compliance_J"] > before.mean()
    assert r["compliance_after_J"] < before.mean() + 1e-4 * r["predicted_change_J"]
