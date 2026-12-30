"""Plunge input, response extraction and reversible same-step coupling."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from terra.coupling import Controls, ConvergenceError, Coupled, Region
from terra.output import Run, save_json
from terra.plunge import Plunge, _track, estimate_plunge
from terra.plunge_response import compare, decay, driven
from tools.plunge_audit import read


class Reaction:
    """Deterministic discrete inertia on the moving surface for a dry test."""

    def __init__(self, c, mass=0.0):
        self.mass = mass
        self.dt = c.dt
        self.dx = c.dx
        self.shape = c.flow_options["shape"]
        self.step = 0
        self.velocity = 0.0
        self.pending = None

    def trial(self, positions, velocities, areas):
        self.pending = velocities.copy()
        return -(self.mass / len(areas) / self.dt) * (velocities - self.velocity)

    def commit(self):
        self.velocity = self.pending
        self.pending = None
        self.step += 1

    def rollback(self):
        self.pending = None

    def probes(self, idx):
        return dict(
            velocity=np.zeros((len(idx), 3)), pressure=np.zeros(len(idx)), nu_sgs=np.zeros(len(idx))
        )

    def diagnostics(self):
        return dict(slip_rms=0.0, slip_max=0.0, ib_body_work=0.0, ib_fluid_energy_change=0.0)


def test_stiff_coupling_and_failed_step():
    c = Plunge()
    d = c.dynamics()
    f = Reaction(c, mass=12 * d.mass)
    start = d.initial()
    regions = [Region("water", f, d.surface)]
    bad = Coupled(d, start, regions, controls=Controls(max_iter=2, rtol=1.0e-12))
    with pytest.raises(ConvergenceError):
        bad.advance()
    assert f.step == bad.step == 0 and bad.state is start and f.pending is None
    system = Coupled(d, start, regions, controls=Controls(**c.controls))
    for i in range(20):
        out = system.advance()
        assert out.history[-1]["ratio"] <= 1
        assert system.step == out.state.step == f.step == i + 1
    np.testing.assert_allclose(f.velocity, d.surface.H @ out.state.v, atol=1.0e-8, rtol=1.0e-4)
    assert np.linalg.norm(out.state.q) > 0


def test_snapshot_energy_and_pilot(tmp_path):
    c = Plunge(steps=20, snapshots=3)
    path = tmp_path / "pilot"
    config = dict(kind="plunge", **asdict(c))
    with Run(path, config) as run:
        summary = _track(c, run, c.dynamics(), Reaction(c))
        save_json(path / "summary.json", summary)
    assert summary["comparison"] is None
    assert summary["peak_abs_corrected_energy_error_J"] < 1.0e-17
    with np.load(path / "fields.npz") as f:
        assert f["u"].shape == f["v"].shape == (3, len(f["points"]), 3)
        assert f["pressure"].shape == f["vorticity_y"].shape == (3, 97, 48)
        assert f["faces"].shape == (384, 4)
        assert f["elastic_J"].shape == (3, len(f["faces"]))
        assert f["step"][-1] == 20
    report = estimate_plunge(dict(kind="plunge", steps=100), pilot=path)
    assert report["projected_wall_s"] > 0 and report["markers"] == 384
    with pytest.raises(ValueError):
        estimate_plunge(dict(kind="plunge", condition="driven"), pilot=path)
    for case in [
        dict(cells_per_chord=24),
        dict(condition="flutter"),
        dict(modes=-1),
        dict(order=[5, 0]),
        dict(snapshots=60, steps=2),
        dict(ib_iterations=0),
    ]:
        with pytest.raises(ValueError):
            Plunge(**case)


def test_complete_rigid_archive_and_inconsistent_metadata(tmp_path):
    # A prescribed motion in the zero-force stub exercises every archive
    # field and produces a known gain without a fluid calculation.
    c = Plunge(
        condition="driven",
        rigid=True,
        Sr_c=1.5,
        cells_per_chord=6,
        wall_cells=(6, 10),
        order=(2, 3),
        modes=3,
        steps_per_chord=120,
        steps=560,
        snapshots=3,
    )
    path = tmp_path / "rigid"
    with Run(path, dict(kind="plunge", **asdict(c))) as run:
        run.metadata.update(
            astra=c.flow_options,
            specimen=asdict(c.plate),
            prescribed=asdict(c.motion),
            dt_s=c.dt,
            reference_force_N=c.lift_unit_N,
            dry_Hz=[],
            astra_sha256={},
        )
        summary = _track(c, run, c.dynamics(), Reaction(c))
        save_json(path / "summary.json", summary)
    result = read(path)
    assert result["frame_check"]["frames"] == 3
    assert len(result["signals"]["cycles"]) == 2
    assert result["signals"]["cycles"][0]["gain"] == pytest.approx(1.0)
    meta = json.loads((path / "metadata.json").read_text())
    meta["astra"]["rho"] *= 1.1
    save_json(path / "metadata.json", meta)
    with pytest.raises(ValueError, match="flow parameter rho"):
        read(path)
    save_json(path / "status.json", dict(status="failed", samples=c.steps))
    with pytest.raises(ValueError, match="incomplete plunge"):
        read(path)


def test_damped_frequency_and_tip_lag():
    t = np.arange(1, 8001) / 1000
    y = np.exp(-0.38 * t) * np.cos(2 * np.pi * 1.61 * t + 0.34) + 0.125 * t - 0.05
    out = decay(t, y, 4.8)
    assert out["damped_Hz"] == pytest.approx(1.61, abs=1.0e-8)
    assert out["decay_per_s"] == pytest.approx(0.38, abs=1.0e-8)
    assert out["relative_residual"] < 1.0e-8
    assert decay(t, np.zeros_like(t), 4.8) is None
    c = Plunge(condition="driven", steps=31200)
    t = c.dt * np.arange(1, c.steps + 1)
    root = 0.015 * np.cos(2 * np.pi * c.motion.frequency_Hz * t)
    tip = 0.006 + 0.017 * np.cos(2 * np.pi * c.motion.frequency_Hz * t - 0.41)
    fit = driven(t, root, tip, c.motion.frequency_Hz)
    assert fit["gain"] == pytest.approx(17 / 15)
    assert fit["lag_deg"] == pytest.approx(np.degrees(0.41))
    history = dict(
        time_s=t,
        root_z_m=root,
        tip_z_m=tip,
        near_z_m=tip,
        CL=t * 0 + 1,
        CD=t * 0 + 0.35,
        root_force_N=-np.full_like(t, c.lift_unit_N),
    )
    report = compare(c, history, 5.0)
    assert report["reference"]["gain"] == 1.02
    assert report["reference"]["mean_CL"] == 1.09
    drive = report["windows"]
    assert drive["all"]["samples"] == 24000
    for block in drive.values():
        assert block["mean_balance_CL"] == pytest.approx(1)
        assert block["phase_24"]["lag_deg"] == pytest.approx(np.degrees(0.41))
        assert block["gain"] == pytest.approx(17 / 15)
    p = Plunge()
    t = p.dt * np.arange(1, p.steps + 1)
    y = np.exp(-0.15 * t) * np.cos(2 * np.pi * 1.25 * t)
    pulse = compare(p, dict(time_s=t, lift_N=y, root_force_N=-2 * y, relative_tip_m=y), 5.0)
    for block in pulse["windows"].values():
        assert block["balance"]["Sr_c"] == pytest.approx(1.25 * p.transit_s)
