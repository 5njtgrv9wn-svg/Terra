"""Independent plate and water inertia checks. No coupled CFD calculation."""

from dataclasses import replace

import numpy as np
import pytest

from terra.plunge import Plunge
from terra.plunge_added import added_mass, estimate_water, influence
from terra.plunge_plate import Motion, PlungeDynamics, Point, Ritz, Specimen
from tools.plunge_dry import base_balance, check_square, check_strip, strip


def test_short_specimen_and_strip_limit():
    case = Plunge()
    p = case.plate
    assert p.mass_kg == pytest.approx(0.033)
    assert p.EI_Nm2 == pytest.approx(0.006666666666666667)
    assert p.EI_Nm2 / (case.lift_unit_N * p.span_m**2) == pytest.approx(3.4)
    assert case.flow_options["nu"] == pytest.approx(1.07793611127e-6)
    ref = check_strip()
    assert ref["relative_static"] == pytest.approx(0, abs=1e-10)
    assert -1.0e-5 < ref["relative_rotary"] < 0
    small = strip(p, case.rho_kg_m3, 0.1)
    assert abs(small["relative_difference"]) < 1e-6
    assert 0 < small["rotated"]["span_loss_m"] < 1e-6


def test_square_plate_including_torsion():
    rows = check_square()
    np.testing.assert_allclose(rows["parameter"], rows["reference"], rtol=0.01)
    np.testing.assert_allclose(rows["free_edge_parity"], [1, -1, 1, 1, -1], atol=1.0e-9)


def test_mass_orthogonality_clamp_and_hanging_tension():
    p = Specimen()
    r = Ritz(p)
    V = r.vectors[:, :8]
    np.testing.assert_allclose(V.T @ r.mass @ V, np.eye(8), atol=1.0e-11)
    np.testing.assert_allclose(V.T @ r.stiffness @ V, np.diag(r.omega2[:8]), atol=1e-6)
    x = np.linspace(0, p.chord_m, 12)
    for dy in (0, 1):
        assert np.max(abs(r.shapes(x, np.zeros_like(x), 8, dy=dy))) < 1.0e-9
    assert r.Hz[0] > Ritz(replace(p, gravity_m_s2=0)).Hz[0]
    assert r.Hz[0] > Ritz(replace(p, root_spring_Nm_rad=1)).Hz[0]
    assert r.Hz[0] < Ritz(replace(p, grip_m=0.01)).Hz[0]


@pytest.mark.parametrize("grip,spring", [(0, None), (0.012, 1.3)])
def test_cell_quadrature_and_virtual_work(grip, spring):
    c = Plunge(specimen=dict(grip_m=grip, root_spring_Nm_rad=spring))
    d = c.dynamics()
    rng = np.random.default_rng(33)
    q = rng.normal(size=d.count) * 1.0e-5
    rate = rng.normal(size=d.count) * 1.0e-4
    s = d.initial(q=q, rate=rate)
    assert d.elastic_by_cell(s).sum() == pytest.approx(d.energy(s)[1], rel=1.0e-9)
    assert d.elastic_by_cell(s).min() >= -1.0e-18
    wall = d.surface.wall(s.u, s.v)
    f = rng.normal(size=wall.velocity.shape)
    nodal = d.surface.distribute(f)
    assert (d.generalized(nodal) @ rate) == pytest.approx(np.sum(f * wall.velocity), abs=1.0e-14)
    assert np.allclose(nodal.sum(axis=0), f.sum(axis=0))
    assert np.allclose(d.surface.normal, d.normal)
    # A frozen force at a prescribed translating endpoint also does base work.
    s = d.trial(s, nodal)
    assert np.sum(nodal * s.v) == pytest.approx(
        d.generalized(nodal) @ s.rate + nodal[:, 2].sum() * s.base.v, abs=2.0e-13
    )


def test_prescribed_root_reaction_dynamic_transfer_and_balance():
    p = Specimen()
    dt = 1.0e-3
    r = Ritz(p)
    w = 2 * np.pi * 1.35

    def cosine(t):
        z = 0.001 * np.cos(w * t)
        return Point(z, -w * 0.001 * np.sin(w * t), -w * w * z)

    d = PlungeDynamics(r, dt, cosine, cells=(4, 6))
    # Continuous base acceleration drives the discrete Newmark oscillator.
    we = 2 / dt * np.tan(w * dt / 2)
    transfer = d.cross * w * w / (d.k - we * we)
    s = d.initial(q=transfer * cosine(0).z)
    initial = sum(d.energy(s))
    total = 0.0
    for step in range(1, 401):
        old = s
        s = d.trial(old, np.zeros_like(old.u))
        np.testing.assert_allclose(s.q, transfer * cosine(step * dt).z, atol=1.0e-15)
        assert s.root_N == pytest.approx(d.mass * s.base.a + d.cross @ s.alpha)
        b = d.balance(old, s)
        total += b["root_work_J"] + b["base_quadrature_J"]
        assert abs(sum(d.energy(s)) - initial - total) < 1.0e-18
    a, b = [base_balance(Plunge(steps_per_chord=n)) for n in (360, 720)]
    assert 3.9 < a["physical_max_relative"] / b["physical_max_relative"] < 4.1
    assert b["corrected_max_relative"] < 1.0e-11


def test_rigid_and_zero_load_pulse():
    c = Plunge(rigid=True)
    d = c.dynamics()
    old = d.initial()
    force = np.full_like(old.u, 0.00001)
    s = d.trial(old, force)
    assert np.all(s.u[:, 2] == s.base.z) and np.all(s.v[:, 2] == s.base.v)
    assert s.root_N == pytest.approx(d.mass * s.base.a - force[:, 2].sum())
    assert not d.elastic_by_cell(s).any()
    assert Motion(0.001, 0.2)(0.21) == Point(0.001, 0.0, 0.0)
    with pytest.raises(ValueError):
        Specimen(grip_m=0.15)


def test_water_inertia_exact_strip_and_reciprocity():
    # As span tends to infinity, added mass per span tends to pi*rho*c**2/4.
    serial = []
    for n in [24, 48, 96]:
        B = influence(n, 1, 1 / n, 1.0e6)
        m = np.linalg.solve(B, np.ones(n)).mean()
        serial.append(abs(m / (np.pi / 4) - 1))
    assert serial[0] > serial[1] > serial[2] and serial[-1] < 0.012
    r = Ritz(Specimen())
    for mirror in (-1, 0, 1):
        A = influence(6, 9, 0.1 / 6, 0.15 / 9, mirror)
        assert np.allclose(A, A.T)
        assert np.linalg.eigvalsh(A).min() > 0
        assert np.linalg.eigvalsh(added_mass(r, 6, mirror=mirror)).min() > 0
    report = estimate_water(r, 0.10779, 12)
    assert report["water_Hz"][0] < report["dry_first_Hz"]
    assert report["first_added_over_solid"] > 1
