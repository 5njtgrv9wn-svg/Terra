"""Read, independently check and measure a recorded linear cantilever history."""

from __future__ import annotations

import json

import numpy as np
from scipy import linalg

from .beam_wing import beam_case
from .response import envelope, pencil
from .sweep import cycles


def _mean(x):
    return 0.5 * (x[1:] + x[:-1])


def _quad(x, a):
    return np.einsum("ij,ij->i", x @ a, x)


def _ratio(a, b):
    return float(a / b) if b > 0 else None


def _work(parts, dt, energy):
    values = parts.sum(axis=0)
    total = values.sum()
    return dict(
        total_J=total,
        bending_J=values[: len(values) // 2].sum(),
        torsion_J=values[len(values) // 2 :].sum(),
        by_coordinate_J=values,
        absolute_step_work_J=np.sum(abs(parts.sum(axis=1))),
        mean_power_W=total / (dt * len(parts)),
        work_over_twice_integrated_energy_per_s=_ratio(total, 2 * dt * _mean(energy).sum()),
    )


def native(t, q, v, a, force, mass, displaced, stiff, damping, impulse):
    """Endpoint/impulse virtual work and two equivalent Newmark energy balances."""
    dt = (t[-1] - t[0]) / (len(t) - 1)
    x = np.diff(q, axis=0)
    avg_v = _mean(v)
    momentum_rate = np.diff(v, axis=0) / dt
    applied = force[1:] if impulse else _mean(force)
    accel = momentum_rate if impulse else _mean(a)
    corrected = applied + accel @ displaced.T
    loss = dt * _quad(avg_v, damping)
    dry = 0.5 * (_quad(q, stiff) + _quad(v, mass))
    effective = dry - 0.5 * _quad(v, displaced)

    def balance(F, energy):
        parts = x * F
        net = np.cumsum(parts.sum(axis=1) - loss)
        residual = np.max(abs(energy[1:] - energy[0] - net))
        return dict(
            **_work(parts, dt, energy),
            energy_change_J=energy[-1] - energy[0],
            peak_energy_J=energy.max(),
            peak_balance_error_J=residual,
            relative_balance_error=_ratio(residual, energy.max()),
            **({"twice_integrated_energy_Js": 2 * dt * _mean(energy).sum()} if loss.any() else {}),
        )

    residual = (
        momentum_rate @ (mass - displaced).T + avg_v @ damping.T + _mean(q) @ stiff.T - applied
    )
    return dict(
        start_s=t[0],
        end_s=t[-1],
        steps=len(t) - 1,
        dt_s=dt,
        raw=balance(applied, effective),
        exterior_estimate=balance(corrected, dry),
        damping_J=loss.sum(),
        peak_velocity_defect_per_s=np.max(abs(x / dt - avg_v)),
        peak_momentum_defect_Nm=np.max(abs(residual)),
    )


def accepted_record(folder, *, motion):
    """Read the accepted trajectory for exactly one choice of kinematics."""
    if motion not in ("linear", "rotating"):
        raise ValueError("unsupported beam motion")
    cfg = json.loads((folder / "case.json").read_text())
    if cfg.pop("kind", None) != "beam-wing":
        raise ValueError("expected a beam-wing run")
    if "flow_m_s" in cfg and "speed_m_s" not in cfg:
        cfg["speed_m_s"] = cfg.pop("flow_m_s")
    c, beam, count, damping = beam_case(cfg)
    status = json.loads((folder / "status.json").read_text())
    metadata = json.loads((folder / "metadata.json").read_text())
    if (
        status.get("status") != "complete"
        or status.get("samples") != c.steps
        or metadata.get("restart_step") != 0
    ):
        raise ValueError("expected a completed beam-wing run from step zero without restart")
    if (
        c.beam_motion != motion
        or metadata.get("mechanics") != ("beam" if motion == "linear" else "beam-rotating")
        or metadata.get("beam_motion", "linear") != motion
        or metadata.get("beam_shapes") != count
        or metadata.get("outer_time_scheme", "endpoint") != c.outer_time_scheme
        or not np.isclose(metadata.get("lattice_dt_s", np.nan), c.dt, rtol=1e-10, atol=0)
    ):
        raise ValueError("run metadata does not match the beam case")
    keys = ("t", "q", "qv", "qa", "Q", "dry_M", "M_displaced", "K", "C")
    with np.load(folder / "coordinates.npz", allow_pickle=False) as data:
        if set(keys) - set(data):
            raise ValueError("missing coordinates or inertia matrices")
        d = {k: data[k] for k in keys}
    r = 2 * count
    for k, x in d.items():
        shape = (c.steps + 1,) if k == "t" else ((c.steps + 1, r) if k in keys[1:5] else (r, r))
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"invalid coordinates.npz field {k}")
    if not np.allclose(d["t"], c.dt * np.arange(c.steps + 1), atol=1e-8 * c.dt, rtol=0):
        raise ValueError("accepted coordinates do not match the configured clock")
    strips = beam.strips(count, c.rho_kg_m3, damping)
    for name in ("dry_M", "K", "C"):
        expected = getattr(strips, name)
        if not np.allclose(d[name], expected, rtol=1e-10, atol=1e-12 * np.max(abs(expected))):
            raise ValueError(f"{name} disagrees with the cantilever inputs")
    md = d["M_displaced"]
    if (
        not np.allclose(md, md.T)
        or linalg.eigvalsh(md)[0] < -1e-12
        or bool(md.any()) != c.displaced_mass
        or linalg.eigvalsh(d["dry_M"] - md)[0] <= 0
    ):
        raise ValueError("invalid displaced-fluid correction")
    if c.outer_time_scheme == "impulse" and np.any(d["Q"][0]):
        raise ValueError("interval force must start at zero")
    return c, beam, count, damping, d


def _close(a, b, name, *, atol=1e-13, rtol=1e-9):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=atol, rtol=rtol):
        raise ValueError(f"{name} does not match the accepted states")


def frames(folder, dyn, data, hist, dt):
    """Cross-check the recorded trajectory with the spatial motion and wet loads."""
    q, v, a, Q = (data[k] for k in ("q", "qv", "qa", "Q"))
    with (
        np.load(folder / "fields.npz", allow_pickle=False) as f,
        np.load(folder / "coordinates.npz", allow_pickle=False) as s,
    ):
        steps = f["step"]
        if (
            not len(steps)
            or steps[0] != 1
            or steps[-1] != len(q) - 1
            or np.any(np.diff(steps) <= 0)
        ):
            raise ValueError("incomplete frame clocks")
        _close(f["points"], dyn.solid.points, "wetted mesh")
        _close(f["cells"], dyn.solid.cells, "mesh cells", rtol=0)
        _close(s["step"], steps, "section clocks", rtol=0)
        _close(s["y"], dyn.y, "section stations")
        _close(s["phi"], dyn.phi, "displacement basis")
        _close(data["M_displaced"], dyn.M_displaced, "displaced inertia")
        for k, motion in (("u", q), ("v", v), ("a", a)):
            _close(f[k], np.einsum("ti,ijk->tjk", motion[steps], dyn.phi), k, atol=2e-11)
        generalized = np.einsum("tij,kij->tk", f["force"], dyn.phi)
        _close(Q[steps], generalized, "projected load", atol=1e-11)
        bending, torque = dyn.sections(q[steps])
        _close(bending.T, s["bending_Nm"], "section bending")
        _close(torque.T, s["torsion_Nm"], "section torque")
    # Scalar measurements at every physical step, independent of output decimation.
    down = q[1:] @ dyn.h[-1]
    theta = q[1:] @ dyn.theta[-1]
    _close(hist["step"], np.arange(1, len(q)), "clock", rtol=0)
    _close(hist["time_s"], dt * hist["step"], "physical time")
    _close(hist["tip_axis_z_m"], -down, "elastic axis")
    _close(hist["twist_deg"], np.degrees(theta), "tip twist")
    lever = 0.25 * dyn.beam.chord - dyn.beam.axis
    _close(hist["tip_z_m"], -down - lever * theta, "quarter chord tip")
    _close(
        hist["clamp_flexure_Nm"],
        dyn.beam.EI * (q[1:, : dyn.count] @ dyn.curvature[0]),
        "root bending",
    )
    _close(
        hist["clamp_torsion_Nm"],
        dyn.beam.GJ * (q[1:, dyn.count :] @ dyn.twist_rate[0]),
        "root torque",
    )
    equilibrium = a @ dyn.M.T + v @ dyn.C.T + q @ dyn.K.T
    _close(equilibrium, Q, "force equilibrium", atol=1e-10)
    return dict(
        frames=len(steps),
        peak_generalized_load_error_Nm=np.max(abs(generalized - Q[steps])),
        peak_equilibrium_error_Nm=np.max(abs(equilibrium - Q)),
        peak_temporal_defect_m_s=np.max(
            abs(np.diff(down) / dt - (v[1:-1] + v[2:]) @ dyn.h[-1] / 2)
        ),
    )


def history(path, steps):
    with path.open() as f:
        names = f.readline().strip().split(",")
        x = np.loadtxt(f, delimiter=",", ndmin=2)
    if len(set(names)) != len(names) or x.shape != (steps, len(names)) or not np.isfinite(x).all():
        raise ValueError("expected complete, finite, uniformly sampled history")
    d = dict(zip(names, x.T))
    if d["ratio"].max() > 1 or d["iterations"].min() < 2:
        raise ValueError("unconverged sample")
    return d


def _amplitude(y):
    return dict(
        peak=np.max(abs(y)),
        rms_about_mean=np.std(y),
        halves=[np.std(x) for x in np.array_split(y, 2)],
    )


def _fit(t, y):
    f = envelope(t, y)
    if f is not None:
        f["descriptive"] = not f["at_bound"] and f["cycles"] >= 4 and f["relative_fit_error"] < 0.2
    return f


def window(d, rec, start, impulse, *, end=np.inf):
    """Summarize the fixed physical interval, including the first increment's start."""
    i = np.searchsorted(d["time_s"], start - 1e-12)
    j = np.searchsorted(d["time_s"], end + 1e-12, side="right")
    t = d["time_s"][i:j]
    if len(t) < 80:
        raise ValueError("short cantilever history")
    fields = ("tip_axis_z_m", "twist_deg", "clamp_flexure_Nm", "clamp_torsion_Nm")
    samples = ("t", "q", "qv", "qa", "Q")
    check = native(
        *(rec[k][i : j + 1] for k in samples),
        *(rec[k] for k in ("dry_M", "M_displaced", "K", "C")),
        impulse,
    )
    return dict(
        start_s=t[0],
        end_s=t[-1],
        samples=len(t),
        signals={
            key: _amplitude(d[key][i:j])
            for key in (*fields, "tip_z_m", "CL", "CD", "upstream_z_m_s")
        },
        fits={key: _fit(t, d[key][i:j]) for key in ("tip_z_m", "twist_deg")},
        twist_crests=cycles(t, d["twist_deg"][i:j]),
        modes=pencil(t, {key: d[key][i:j] for key in fields}),
        work=check,
    )


def checked_history(folder, c, dyn, rec, score):
    """Reconcile motion, section and generalized loads, and cumulative energy."""
    count = dyn.count
    h = history(folder / "history.csv", c.steps)
    checks = frames(folder, dyn, rec, h, c.dt)
    impulse = c.outer_time_scheme == "impulse"
    force = rec["Q"][1:] if impulse else (rec["Q"][1:] + rec["Q"][:-1]) / 2
    work = np.diff(rec["q"], axis=0) * force
    _close(work.sum(axis=1), h["work_J"], "step work", atol=1e-15)
    _close(work[:, :count].sum(axis=1), h["bending_work_J"], "bending work", atol=1e-15)
    _close(work[:, count:].sum(axis=1), h["torsion_work_J"], "torsion work", atol=1e-15)
    for col, key in (("kinetic_J", "qv"), ("elastic_J", "q")):
        mat = dyn.M if key == "qv" else dyn.K
        x = rec[key][1:]
        _close(h[col], 0.5 * np.einsum("ij,ij->i", x @ mat, x), col, atol=1e-14)
    energy = h["kinetic_J"] + h["elastic_J"]
    error = abs(energy - np.cumsum(h["work_J"] - h["damping_J"]))
    _close(error, abs(h["energy_error_J"]), "cumulative energy", atol=1e-13)
    checks["max_energy_defect_J"] = error.max()
    checks["peak_energy_J"] = energy.max()
    if error.max() > 1e-15 + 1e-8 * energy.max():
        raise ValueError("inconsistent structural energy balance")
    _close(max(abs(h["tip_z_m"])), score["peak_tip_m"], "peak displacement")
    _close(max(abs(h["twist_deg"])), score["peak_twist_deg"], "peak twist")
    _close(max(h["ratio"]), score["max_ratio"], "coupling ratio")
    return h, checks, impulse, energy
