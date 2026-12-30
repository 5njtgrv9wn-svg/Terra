"""Independent applied torques, aerodynamic work and release on a fixed inlet."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.cli import execute
from terra.excitation import SupportPulse
from terra.response import analyze
from terra.study import estimate
from terra.sweep import _signature
from terra.viewer import write_viewer
from terra.wing import WingCase, build_wing

CASES = Path(__file__).resolve().parents[1] / "cases"


def settings():
    cfg = json.loads((CASES / "wing-small.json").read_text())
    cfg.pop("kind")
    cfg.update(
        shape=[6, 6, 3],
        alpha_deg=0.0,
        steps=60,
        threads=1,
        modes=3,
        ramp_steps=6,
        snapshots=60,
        checkpoint_every=12,
        gust_amplitude_m_s=0.0,
        gust_frequency_Hz=0.0,
        mount=json.loads((CASES / "wing-springs.json").read_text())["mount"],
    )
    c = WingCase(**cfg)
    cfg["root_pulse"] = dict(
        start_s=6 * c.dt, duration_s=20 * c.dt, down_N=0.014, nose_up_Nm=3.0e-5
    )
    return cfg


def test_vertical_root_force_and_moment_are_work_conjugate():
    cfg = settings()
    c = WingCase(**cfg)
    mesh, _, solid = build_wing(c)
    pulse = SupportPulse(c, mesh)
    peak = pulse.load(16)
    q = c.root_pulse
    assert_allclose(peak.sum(0), [0, 0, -q["down_N"]], atol=1e-16)
    arm = mesh.points - [c.mount["x_ea"] * c.chord_m, 0, 0]
    assert_allclose(np.cross(arm, peak).sum(0), [0, q["nose_up_Nm"], 0], atol=1e-17)
    assert_allclose(peak[~solid.fixed], 0)
    virtual = np.cross([0.0, 0.35, 0.0], arm) - [0, 0, 0.003]
    assert_allclose(np.sum(virtual * peak), q["down_N"] * 0.003 + q["nose_up_Nm"] * 0.35)
    assert pulse.amplitude(6) == 0.0
    assert pulse.amplitude(27) == 0.0
    assert_allclose(sum(pulse.amplitude(i) * c.dt for i in range(c.steps)), 0.5 * q["duration_s"])
    frames = estimate(dict(cfg, kind="wing"))["snapshot_uncompressed_bytes"]
    delta = (
        frames - estimate(dict(cfg, kind="wing", root_pulse=None))["snapshot_uncompressed_bytes"]
    )
    assert delta == len(mesh.points) * 3 * 8 * c.snapshots


def test_bad_support_pulse():
    cfg = settings()
    for invalid in [
        {},
        [1, 2, 3],
        "abc",
        dict(start_s=0.2, duration_s=0.03),
        *[
            dict(cfg["root_pulse"], **item)
            for item in [
                dict(start_s=-1),
                dict(down_N=True),
                dict(down_N=np.inf),
                dict(duration_s=1e-10),
                dict(tau=0.01),
            ]
        ],
    ]:
        with pytest.raises(ValueError, match="root_pulse"):
            WingCase(**dict(cfg, root_pulse=invalid))
    with pytest.raises(ValueError, match="spring"):
        WingCase(**dict(cfg, mount=None))


@pytest.mark.astra
@pytest.mark.parametrize(
    "motion,wall,timing",
    [
        ("linear", "diffuse", "endpoint"),
        ("rotating", "sharp", "endpoint"),
        ("linear", "sharp", "impulse"),
    ],
)
def test_saved_force_work_and_mid_pulse_restart(tmp_path, motion, wall, timing):
    pytest.importorskip("astra_les")
    cfg = dict(
        settings(),
        kind="wing",
        support_motion=motion,
        wall=wall,
        displaced_mass=wall == "diffuse",
        outer_time_scheme=timing,
    )
    full, prior, tail = [tmp_path / k for k in ("all", "partial", "tail")]
    execute(cfg, full)
    execute(dict(cfg, steps=12, snapshots=12), prior)
    execute(dict(cfg, snapshots=48), tail, restart=prior / "restart")
    with pytest.raises(ValueError, match="incompatible"):
        execute(
            dict(cfg, root_pulse=dict(cfg["root_pulse"], down_N=-0.014)),
            tmp_path / "wrong",
            restart=prior / "restart",
        )

    def history(folder):
        return np.genfromtxt(folder / "history.csv", names=True, delimiter=",")

    x = history(full)
    xr = history(tail)
    for k in (
        "pulse_down_N",
        "pulse_work_J",
        "outer_work_J",
        "tip_z_m",
        "CL",
        "pitch_deg",
        "work_J",
    ):
        assert_allclose(x[k][12:], xr[k], rtol=2e-9, atol=2e-14)
    c, _ = _signature(full)
    assert c.root_pulse == cfg["root_pulse"]
    assert_allclose(x["gust_m_s"], 0)
    with np.load(full / "fields.npz") as fields:
        u = fields["u"]
        du = np.diff(u, axis=0, prepend=0.0)
        external = fields["force_pulse"]
        outer = fields["force"] - external
        assert_allclose(outer.sum(axis=1)[:, 2], x["lift_N"], atol=3e-14)
        assert_allclose(external.sum(axis=1)[:, 2], -x["pulse_down_N"], atol=1e-15)
        for name, f in [("pulse_work_J", external), ("outer_work_J", outer)]:
            if timing == "impulse" and name == "outer_work_J":
                work = (f * du).sum((1, 2))
            else:
                work = (0.5 * (f + np.concatenate((np.zeros_like(f[:1]), f[:-1]))) * du).sum((1, 2))
            assert_allclose(work, x[name], rtol=1e-9, atol=1e-20)
        assert np.max(abs(x["pulse_work_J"])) > 1e-13
        assert_allclose(x["pulse_work_J"] + x["outer_work_J"], x["work_J"], atol=1e-18)
        assert_allclose(-0.5 * c.chord_m * x["lift_N"], x["generalized_plunge_J"], atol=1e-15)
        assert_allclose(x["pulse_work_J"][27:], 0)
    from tools.free_wing import pulse_audit

    independent = pulse_audit({k: x[k] for k in x.dtype.names}, c)
    assert_allclose(independent, x["pulse_work_J"], rtol=1e-9, atol=1e-18)
    whole = analyze(full, after=0)
    if timing == "impulse":
        audit = whole["interface_work"]
        assert "interval_body_J" in audit and "endpoint_body_J" not in audit
        assert audit["sum_abs_time_quadrature_difference_J"] < 1e-15
        assert_allclose(
            x["pitch_work_J"],
            np.diff(np.deg2rad(x["pitch_deg"]), prepend=0) * x["generalized_pitch_Nm"],
            atol=1e-18,
        )
    assert whole["regime"].startswith("mechanical pulse")
    assert "pitch_fit" not in whole
    assert_allclose(whole["fluid_work_J"], x["outer_work_J"].sum())
    assert analyze(full, after=0.003)["regime"] == "gust off at inlet"
    write_viewer([full], tmp_path / "actuator.html")
    with pytest.raises(ValueError, match="clamped linear elastic wing"):
        write_viewer([full], tmp_path / "unsupported.html", section_forces=True)
