"""Dry beam, strong modal coupling, sign and virtual-work checks."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from terra.beam_wing import BeamDynamics, beam_case
from terra.cantilever_flutter import hermite
from terra.cli import execute
from terra.output import sha256
from terra.response import analyze
from terra.study import estimate
from terra.viewer import model
from tools.beam_example import _digest, checked, pack
from tools.molyneux_study import model as experiment

CASES = Path(__file__).parents[1] / "cases"


def _config(**kwargs):
    return {**json.loads((CASES / "beam-wing.json").read_text()), **kwargs}


def _compile(**kwargs):
    args = _config(**kwargs)
    del args["kind"]
    c, beam, count, damping = beam_case(args)
    mesh = c.structural_geometry
    return c, mesh, BeamDynamics(c, mesh, beam, count, damping)


def test_experimental_axes_dry_model_and_kinematics():
    c, mesh, d = _compile()
    e = experiment(json.loads((CASES / "molyneux.json").read_text())["input"], 0.5, 0.235)
    for key, expected in vars(e).items():
        assert getattr(d.beam, key) == pytest.approx(expected, rel=1e-14)
    m, k = hermite(e, 90)
    np.testing.assert_allclose(
        d.frequencies[:3], np.sqrt(linalg.eigvalsh(k, m)[:3]) / (2 * np.pi), rtol=3e-3
    )
    np.testing.assert_allclose(d.dry_M, e.strips(4).dry_M, atol=1e-16)
    np.testing.assert_allclose(d.phi[:, mesh.indices[:, 0]], 0, atol=1e-16)
    assert np.all(linalg.eigvalsh(d.M_displaced) > 0)
    assert np.all(linalg.eigvalsh(d.M) > 0)
    # EB section rotations eliminate yz shear. h1(L)=2 and theta1(L)=1.
    i = mesh.indices[6, -1, -1]
    x, _, z = mesh.points[i]
    np.testing.assert_allclose(d.phi[4, i], [z, 0.0, d.beam.axis - x])
    assert d.phi[0, i, 2] == pytest.approx(-c.chord_m)
    assert d.phi[0, i, 1] == pytest.approx(z * 2.75301097 * (c.chord_m / 2) / c.span_m)
    p = estimate(_config())
    assert p["structural_cells"] == 0 and p["generalized_coordinates"] == 8
    assert p["duration_s"] == pytest.approx(1.5)


def test_modal_virtual_work_and_damping():
    c, _, d = _compile(modal_damping=0.015, displaced_mass=False, wall="sharp")
    assert not np.any(d.M_displaced)
    w2, basis = linalg.eigh(d.K, d.dry_M)
    np.testing.assert_allclose(basis.T @ d.C @ basis, np.diag(0.03 * np.sqrt(w2)), atol=1e-11)
    rng = np.random.default_rng(134)
    f = rng.normal(size=d.solid.points.shape)
    previous = d.initial()
    state = d.trial(previous, f)
    np.testing.assert_allclose(d.M @ state.qa + d.C @ state.qv + d.K @ state.q, d._phi @ f.ravel())
    energy = sum(d.energy(state))
    assert 0 < d.dissipation(previous, state) < energy
    assert 0.5 * np.sum(f * state.u) == pytest.approx(energy + d.dissipation(previous, state))
    for _i in range(15):
        state = d.trial(state, np.zeros_like(f))
    assert sum(d.energy(state)) < 5 * energy
    torque = d.sections(np.eye(8)[4])[1]
    assert torque[0] == pytest.approx(d.beam.GJ * np.pi / (2 * c.span_m))
    assert abs(torque[-1]) < 1e-13


def test_invalid_beams():
    for args in (
        dict(beam_shapes=0),
        dict(shape=[8, 4, 2]),
        dict(modal_damping=-1),
        dict(alpha_deg=5),
        dict(beam_motion="linearized"),
        dict(beam_motion="rotating", beam=dict(_config()["beam"], compression_g=0.02)),
        dict(
            beam_motion="rotating", wall="sharp", displaced_mass=False, outer_time_scheme="impulse"
        ),
        dict(enhanced_strain=True),
        dict(beam=dict(_config()["beam"], radius=-1)),
        dict(beam=dict(_config()["beam"], line_mass=1e-5)),
        dict(beam=dict(_config()["beam"], compression_g=1e6)),
    ):
        with pytest.raises(ValueError):
            _compile(**args)


@pytest.mark.astra
@pytest.mark.parametrize(
    "wall,scheme", [("diffuse", "endpoint"), ("sharp", "impulse"), ("sharp", "endpoint")]
)
def test_accepted_3d_steps(tmp_path, wall, scheme):
    pytest.importorskip("astra_les")
    cfg = _config(
        steps=19,
        ramp_steps=10,
        snapshots=4,
        wall=wall,
        displaced_mass=wall == "diffuse",
        shape=[10, 12, 2],
        cells_per_chord=10,
        clearance=[1, 1, 0.8, 1],
        gust_frequency_Hz=100.0,
        gust_amplitude_m_s=0.5,
        outer_time_scheme=scheme,
        modal_damping=0.015,
    )
    path = tmp_path / "run"
    score = execute(cfg, path)
    assert score["max_ratio"] <= 1
    with np.load(path / "coordinates.npz") as r, np.load(path / "fields.npz") as a:
        assert r["q"].shape == (20, 8) and r["t"][0] == 0.0
        assert not np.any(r["Q"][0])
        assert np.max(np.abs(r["Q"])) > 0
        np.testing.assert_allclose(
            a["u"], np.einsum("ij,jkl->ikl", r["q"][a["step"]], r["phi"]), atol=1e-20
        )
        np.testing.assert_allclose(
            r["Q"][a["step"]], np.einsum("ijk,ljk->li", r["phi"], a["force"]), atol=1e-13
        )
        mass = r["dry_M"] - r["M_displaced"]
        balance = r["qa"] @ mass + r["qv"] @ r["C"] + r["q"] @ r["K"]
        np.testing.assert_allclose(balance, r["Q"], atol=2e-13)
        assert np.max(abs(r["bending_Nm"][:, -1])) < 1e-14
    view = model(path)
    assert view["kind"] == "beam-wing" and view["peakMovement"] > 0
    assert [f["label"] for f in view["fields"][:2]] == ["Bending moment", "Torque"]
    assert all(f["diverging"] for f in view["fields"][:2])
    assert view["facts"][-1][0] == "Peak rotation"
    record = dict(
        status="complete",
        case=cfg,
        summary=score,
        sha256={"fields.npz": sha256(path / "fields.npz")},
    )
    archive = pack(path, record)
    assert checked(archive, record)["times"] == view["times"]
    archive["display"]["series"][0]["y"][0] += 10
    with pytest.raises(ValueError, match="display differs"):
        checked(archive, record)
    archive["sha256"] = _digest(archive["display"])
    with pytest.raises(ValueError, match="extrema"):
        checked(archive, record)
    report = analyze(path)
    assert report["energy_peak_J"] > 0
    assert sum(report["work_by_coordinate_J"].values()) == pytest.approx(
        report["fluid_work_J"], abs=1e-18, rel=1e-11
    )
    assert score["max_energy_error_J"] < 1e-16
    assert score["peak_work_projection_error_J"] < 1e-16


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["diffuse", "sharp"])
@pytest.mark.parametrize("motion", ["linear", "rotating"])
def test_continuation_keeps_analytic_coordinates_and_load(tmp_path, wall, motion):
    pytest.importorskip("astra_les")
    cfg = _config(
        steps=12,
        ramp_steps=5,
        snapshots=12,
        wall=wall,
        displaced_mass=wall == "diffuse",
        shape=[10, 12, 2],
        cells_per_chord=10,
        clearance=[1, 1, 0.8, 1],
        gust_frequency_Hz=100.0,
        gust_amplitude_m_s=0.5,
        beam_motion=motion,
        outer_time_scheme="impulse" if wall == "sharp" and motion == "linear" else "endpoint",
    )
    whole, start, rest = [tmp_path / key for key in ("all", "start", "rest")]
    execute(cfg, whole)
    execute(dict(cfg, steps=6, checkpoint_every=6), start)
    restart = start / "restart"
    execute(cfg, rest, restart=restart)
    with np.load(whole / "coordinates.npz") as all_steps, np.load(rest / "coordinates.npz") as tail:
        for k in ("q", "qv", "qa", "Q", "t"):
            np.testing.assert_array_equal(tail[k], all_steps[k][6:])
        for k in ("bending_Nm", "torsion_Nm", "step"):
            np.testing.assert_allclose(tail[k], all_steps[k][6:], atol=1e-13)
    if motion == "rotating":
        with pytest.raises(ValueError, match="incompatible"):
            execute(dict(cfg, beam_motion="linear"), tmp_path / "linear", restart=restart)
    for changes in (
        dict(beam=dict(cfg["beam"], EI=1.1 * cfg["beam"]["EI"])),
        dict(modal_damping=0.001),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            execute(dict(cfg, **changes), tmp_path / next(iter(changes)), restart=restart)


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["diffuse", "sharp"])
def test_coupled_rotating_beam(tmp_path, wall):
    pytest.importorskip("astra_les")
    from terra.beam_rotation import RotatingBeam
    from tools.beam_replay import _record

    cfg = _config(
        beam_motion="rotating",
        steps=19,
        ramp_steps=10,
        snapshots=19,
        wall=wall,
        displaced_mass=wall == "diffuse",
        shape=[10, 12, 2],
        cells_per_chord=10,
        clearance=[1, 1, 0.8, 1],
        gust_frequency_Hz=100.0,
        gust_amplitude_m_s=0.5,
        modal_damping=0.015,
    )
    path = tmp_path / "run"
    score = execute(cfg, path)
    assert score["max_ratio"] <= 1 and score["peak_generalized_power_gap_W"] < 1e-14
    assert 0.9 < score["min_section_jacobian"] <= 1
    with pytest.raises(ValueError, match="matching"):
        estimate(dict(cfg, beam_motion="linear"), pilot=path)
    with pytest.raises(ValueError, match="metadata"):
        _record(path)
    args = dict(cfg)
    del args["kind"]
    c, beam, count, damping = beam_case(args)
    d = RotatingBeam(c, c.structural_geometry, beam, count, damping)
    hist = np.genfromtxt(path / "history.csv", delimiter=",", names=True)
    with np.load(path / "coordinates.npz") as r, np.load(path / "fields.npz") as a:
        assert np.max(np.abs(r["Q"])) > 0
        for j, i in enumerate(a["step"]):
            q, v, acc = [r[k][i] for k in ("q", "qv", "qa")]
            state = d._state(q, v, acc)
            np.testing.assert_allclose(a["u"][j], state.u, atol=1e-18)
            Q = d.generalized_load(state, a["force"][j])
            np.testing.assert_allclose(r["Q"][i], Q, atol=1e-13)
            m, g = d.inertia(q, v, dry=True)
            np.testing.assert_allclose(
                m @ acc + g + d.C @ v + d.K @ q, Q + d.displaced_load(state), atol=2e-12
            )
            if i:
                assert hist["tip_axis_z_m"][i - 1] == pytest.approx(d.axis_z(q)[-1])
                assert hist["twist_deg"][i - 1] == pytest.approx(np.rad2deg(d.theta[-1] @ q))
    error = hist["work_projection_error_J"] + hist["inertia_gap_J"] + hist["residual_work_J"]
    np.testing.assert_allclose(np.cumsum(error), hist["energy_error_J"], atol=1e-18)
    view = model(path)
    assert "Finite rotation" in view["condition"] and view["beamMotion"] == "rotating"
    report = analyze(path)
    assert report["beam_motion"] == "rotating"
    assert report["peak_generalized_power_gap_W"] == score["peak_generalized_power_gap_W"]
