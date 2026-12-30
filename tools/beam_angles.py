"""Compare matched linear and finite-rotation wing releases on their native clocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.beam_rotation import RotatingBeam
from terra.beam_wing import BeamDynamics
from terra.output import save_json, sha256
from tools.beam_replay import accepted_record
from tools.beam_study import _close, _fit, _test_specimen, frames, history

SIGNALS = ("tip_z_m", "tip_axis_z_m", "twist_deg", "clamp_flexure_Nm", "clamp_torsion_Nm")
BANDS = ((0.0, 0.25), (0.25, 0.8), (0.8, 1.15), (1.15, 1.5))


def _read(path):
    return json.loads(path.read_text())


def _pair(left, right):
    """Exclude accidental differences in grids, supports, inputs and forcing."""
    a, b = (dict(d) for d in (left, right))
    if a.pop("beam_motion", "linear") != "linear" or b.pop("beam_motion", None) != "rotating":
        raise ValueError("expected linear and rotating releases in that order")
    if a != b:
        raise ValueError("only beam_motion may differ")


def _delta(x, y):
    """Retain the absolute scale even where the linear signal nearly vanishes."""
    denom = np.linalg.norm(x)
    rms = np.sqrt(np.mean((y - x) ** 2))
    xx = x - x.mean()
    yy = y - y.mean()
    div = np.linalg.norm(xx) * np.linalg.norm(yy)
    return dict(
        linear_peak=max(abs(x)),
        rotating_peak=max(abs(y)),
        peak_difference=max(abs(y - x)),
        rms_difference=rms,
        relative_l2_difference=np.linalg.norm(y - x) / denom if denom else None,
        correlation=xx @ yy / div if div else None,
    )


def _rotating_frames(folder, d, rec, h):
    with np.load(folder / "fields.npz") as f, np.load(folder / "coordinates.npz") as s:
        steps = f["step"]
        if (
            len(steps) < 2
            or steps[0] != 1
            or steps[-1] != len(h["time_s"])
            or np.any(np.diff(steps) <= 0)
        ):
            raise ValueError("expected frames covering the complete run")
        _close(s["step"], steps, "section clocks", rtol=0)
        _close(f["points"], d.solid.points, "undeformed wing")
        _close(f["cells"], d.solid.cells, "mesh cells", rtol=0)
        _close(s["phi"], d.phi, "reference basis")
        _close(s["y"], d.y, "stations")
        _close(rec["M_displaced"], d.M_displaced, "reference inertia")
        bending, torsion = d.sections(rec["q"][steps])
        _close(s["bending_Nm"], bending.T, "bending")
        _close(s["torsion_Nm"], torsion.T, "torsion")
        saved = {key: f[key] for key in ("u", "v", "a", "force")}
        errors = []
        for j, i in enumerate(steps):
            s_i = d._state(*(rec[k][i] for k in ("q", "qv", "qa")))
            for key in ("u", "v", "a"):
                _close(saved[key][j], getattr(s_i, key), key, atol=2e-11)
            force = saved["force"][j]
            q_i = d.generalized_load(s_i, force)
            _close(rec["Q"][i], q_i, "rotated virtual work", atol=2e-12)
            errors.append(max(abs(rec["Q"][i] - q_i)))
            dry, bias = d.inertia(s_i.q, s_i.qv, dry=True)
            _close(
                dry @ s_i.qa + bias + d.C @ s_i.qv + d.K @ s_i.q,
                q_i + d.displaced_load(s_i),
                "dry equilibrium",
                atol=2e-10,
            )
            if rec["M_displaced"].any():
                added = (d.solid.fluid_inertia @ s_i.a.ravel()).reshape(-1, 3)
                _close(h["interior_inertia_lift_N"][i - 1], added[:, 2].sum(), "interior inertia")
        return dict(frames=len(steps), peak_generalized_load_error_Nm=max(errors))


def _nonlinear_checks(d, r, h):
    """Rebuild the time-dependent mass, bias, work and energy for every accepted state."""
    t, q, v, a, Q = (r[k] for k in ("t", "q", "qv", "qa", "Q"))
    dt = t[1] - t[0]
    _close(np.diff(v, axis=0), 0.5 * dt * (a[:-1] + a[1:]), "velocity step", atol=5e-13)
    _close(np.diff(q, axis=0), 0.5 * dt * (v[:-1] + v[1:]), "position step", atol=5e-15)
    K, C = d.K, d.C
    inertia = np.empty_like(Q)
    kinetic, axis, rotation, jac = np.empty((4, len(t)))
    for i, (x, u, w) in enumerate(zip(q, v, a)):
        M, bias = d.inertia(x, u)
        inertia[i] = M @ w + bias
        kinetic[i] = 0.5 * u @ M @ u
        axis[i] = d.axis_z(x)[-1]
        rotation[i] = d.max_rotation(x)
        jac[i] = d.min_section_jacobian(x)
    _close(h["min_section_jacobian"], jac[1:], "minimum section Jacobian")
    _close(h["max_rotation_rad"], rotation[1:], "section rotation")
    _close(h["tip_axis_z_m"], axis[1:], "spar tip")
    theta = q[1:] @ d.theta[-1]
    beta = q[1:, : d.count] @ d.slope[-1]
    arm = d.beam.chord * 0.25 - d.beam.axis
    _close(h["tip_z_m"], axis[1:] - arm * np.cos(beta) * np.sin(theta), "tip motion")
    _close(h["twist_deg"], np.rad2deg(theta), "section twist")
    bending, torque = d.sections(q[1:])
    _close(h["clamp_flexure_Nm"], bending[0], "root bending")
    _close(h["clamp_torsion_Nm"], torque[0], "root torque")
    residual = inertia + v @ C.T + q @ K.T - Q
    scale = abs(inertia) + abs(v @ C.T) + abs(q @ K.T) + abs(Q)
    if np.any(abs(residual) > 2e-11 + 2e-11 * scale):
        raise ValueError("nonlinear equilibrium mismatch")
    _close(h["kinetic_J"], kinetic[1:], "kinetic energy", atol=1e-14)
    strain = 0.5 * np.sum(q * (q @ K.T), axis=1)
    _close(h["elastic_J"], strain[1:], "strain energy", atol=1e-14)
    work = 0.5 * (Q[1:] + Q[:-1]) * np.diff(q, axis=0)
    _close(h["bending_work_J"], work[:, : d.count].sum(axis=1), "bending work", atol=1e-14)
    _close(h["torsion_work_J"], work[:, d.count :].sum(axis=1), "torsion work", atol=1e-14)
    _close(h["work_projection_error_J"], work.sum(axis=1) - h["work_J"], "work gap", atol=1e-14)
    vm = 0.5 * (v[1:] + v[:-1])
    damping = dt * np.sum(vm * (vm @ C.T), axis=1)
    _close(h["damping_J"], damping, "damping", atol=1e-14)
    inertial_work = 0.5 * np.sum((inertia[1:] + inertia[:-1]) * np.diff(q, axis=0), axis=1)
    inertia_gap = np.diff(kinetic) - inertial_work
    _close(h["inertia_gap_J"], inertia_gap, "inertia gap", atol=2e-13)
    _close(
        h["residual_work_J"],
        inertial_work + np.diff(strain) + damping - work.sum(axis=1),
        "residual work",
        atol=2e-13,
    )
    energy = kinetic + strain
    conflict = energy[1:] - energy[0] - np.cumsum(h["work_J"] - damping)
    _close(h["energy_error_J"], conflict, "energy balance", atol=1e-12)
    contributions = {
        key: h[key].sum() for key in ("work_projection_error_J", "inertia_gap_J", "residual_work_J")
    }
    _close(sum(contributions.values()), conflict[-1], "work decomposition", atol=1e-11)
    return dict(
        peak_equilibrium_error_Nm=np.max(abs(residual)),
        min_section_jacobian=jac.min(),
        peak_generalized_power_gap_W=max(abs(h["generalized_power_gap_W"])),
        peak_energy_J=energy.max(),
        peak_energy_error_J=max(abs(conflict)),
        final_energy_error_J=conflict[-1],
        components_J=contributions,
    )


def compare(linear, rotating):
    """Difference two complete 1.5 s releases without resampling or phase adjustment."""
    cfg = [_read(f / "case.json") for f in (linear, rotating)]
    _pair(*cfg)
    m1, m2 = [_read(f / "metadata.json") for f in (linear, rotating)]
    if m1["astra_sha256"] != m2["astra_sha256"]:
        raise ValueError("matched cases need one ASTRA build")
    h = {}
    runs = {}
    for folder, motion, cls, meta in (
        (linear, "linear", BeamDynamics, m1),
        (rotating, "rotating", RotatingBeam, m2),
    ):
        c, b, n, zeta, rec = accepted_record(folder, motion=motion)
        _test_specimen(c)
        dyn = cls(c, c.structural_geometry, b, n, zeta)
        _close(meta["frequencies_Hz"], dyn.frequencies, "dry frequencies")
        _close(
            np.array(meta["astra"]["shape"]), np.array(c.flow_options["shape"]), "flow grid", rtol=0
        )
        s = h[motion] = history(folder / "history.csv", c.steps)
        _close(s["time_s"], rec["t"][1:], "clock")
        _close(s["step"], np.arange(1, c.steps + 1), "step", rtol=0)
        if motion == "rotating":
            audit = _rotating_frames(folder, dyn, rec, s)
            audit.update(_nonlinear_checks(dyn, rec, s))
        else:
            audit = frames(folder, dyn, rec, s, c.dt)
        score = _read(folder / "summary.json")
        _close(score["max_rotation_rad"], max(s["max_rotation_rad"]), "peak rotation")
        _close(score["max_ratio"], max(s["ratio"]), "peak ratio")
        _close(score["max_energy_error_J"], max(abs(s["energy_error_J"])), "peak energy error")
        if motion == "rotating":
            _close(score["min_section_jacobian"], audit["min_section_jacobian"], "section geometry")
            _close(
                score["peak_generalized_power_gap_W"],
                audit["peak_generalized_power_gap_W"],
                "power gap",
            )
        runs[motion] = dict(
            run=folder.name,
            source_sha256=meta["source_sha256"],
            summary=score,
            checks=audit,
            sha256={
                k: sha256(folder / k)
                for k in (
                    "coordinates.npz",
                    "history.csv",
                    "fields.npz",
                    "metadata.json",
                    "case.json",
                    "summary.json",
                    "status.json",
                )
            },
        )
    left, right = h["linear"], h["rotating"]
    t = left["time_s"]
    for k in ("time_s", "gust_m_s", "inlet_m_s"):
        _close(right[k], left[k], k)
    intervals = []
    for lo, hi in BANDS:
        idx = (t > lo + 1e-12) & ((t <= hi + 1e-12) if hi < 1.5 else np.ones_like(t, dtype=bool))
        metrics = {key: _delta(left[key][idx], right[key][idx]) for key in SIGNALS}
        audit = {}
        for name, series in h.items():
            audit[name] = dict(
                max_rotation_rad=max(series["max_rotation_rad"][idx]),
                work_J={
                    k: sum(series[k][idx])
                    for k in ("work_J", "bending_work_J", "torsion_work_J", "damping_J")
                },
                peak_energy_J=max((series["kinetic_J"] + series["elastic_J"])[idx]),
                fits={k: _fit(t[idx], series[k][idx]) for k in ("tip_z_m", "twist_deg")}
                if lo >= 0.25
                else None,
            )
        intervals.append(
            dict(
                start_s=t[idx][0],
                end_s=t[idx][-1],
                samples=idx.sum(),
                difference=metrics,
                signals=audit,
            )
        )
    keys = (*SIGNALS, "max_rotation_rad", "kinetic_J", "elastic_J")
    show = np.unique(
        np.r_[
            np.linspace(0, len(t) - 1, 801, dtype=int),
            [i for v in h.values() for k in keys for i in (v[k].argmin(), v[k].argmax())],
        ]
    )
    trace = {k: {sig: s[sig][show] for sig in keys} for k, s in h.items()}
    return dict(
        case=cfg[1],
        astra_sha256=m1["astra_sha256"],
        analysis_sha256=sha256(Path(__file__)),
        runs=runs,
        intervals=intervals,
        trace=dict(time_s=t[show], **trace),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("linear", type=Path)
    p.add_argument("rotating", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new file")
    save_json(a.out, compare(a.linear, a.rotating))


if __name__ == "__main__":
    main()
