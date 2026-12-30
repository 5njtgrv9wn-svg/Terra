"""Impose one UVLM neutral mode on a 3-D ASTRA grid without feeding loads back.

This isolates the wall reaction at a common speed, frequency and trajectory.
A prescribed orbit has no free growth rate. The accepted history is analyzed
separately by tools.beam_orbit_audit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from terra import refinement
from terra.beam_wing import BeamDynamics, beam_case
from terra.output import Run, save_json, sha256
from terra.profile import sharp_skin
from terra.sharp import LinkBoundary, score_wall, wall_diagnostics
from terra.wing import _astra_sources, _clearance, _flow_slice, astra_module, wetted_surface
from tools.beam_study import WALLS, case

TAU = 2.0 * np.pi
PILOT = 120
SETTLE = 3


def setup(
    ref,
    wall,
    level,
    angle,
    *,
    cycles=4,
    offset=0.0,
    threads=1,
    pilot=False,
    lattice=0.06,
    directional=False,
    fine_box=None,
):
    """Choose an integral number of steps per period at the reference U and f."""
    if (
        type(directional) is not bool
        or not 0 < angle <= 1.0
        or not -0.5 <= offset <= 0.5
        or type(cycles) is not int
        or not 1 <= cycles <= 100
        or not 0.01 <= lattice <= 0.09
    ):
        raise ValueError("invalid imposed twist, grid offset, period count or lattice speed")
    cfg = case(wall, level=level, control="zero", threads=threads)
    if fine_box is not None:
        cfg["fine_box"] = [list(bound) for bound in refinement.bounds(fine_box)]
    cfg.pop("kind")
    cfg.pop("link_retry", None)
    dx = cfg["chord_m"] / level
    speed, rate = ref["speed_m_s"], ref["frequency_Hz"]
    n = round(speed / (dx * lattice * rate))
    if n < PILOT or not 0 < rate < 25.0:
        raise ValueError("unresolved mode")
    dt = 1 / (n * rate)
    cfg.update(
        speed_m_s=speed,
        lattice_speed=dt * speed / dx,
        offset_dx=offset,
        steps=PILOT if pilot else (SETTLE + cycles) * n,
        ramp_steps=round(0.04 / dt),
        snapshots=2 if pilot else (SETTLE + cycles) * 16 + 1,
    )
    return dict(
        kind="prescribed-beam",
        beam=cfg,
        angle_deg=angle,
        nominal_lattice_speed=lattice,
        steps_per_period=n,
        periods_scored=cycles,
        pilot=pilot,
        **({"directional": True} if directional else {}),
    )


def trajectory(ref, angle_deg, n, steps):
    """Positions, velocities and accelerations from the same continuous waveform.

    Period one is stationary, period two fades in the displacement with a
    quintic envelope and the third allows a full-amplitude cycle to settle.
    Use exact integer phases, including at every cycle boundary.
    """
    if type(n) is not int or n < 4 or type(steps) is not int or steps < 1:
        raise ValueError("invalid periodic clock")
    shape = np.asarray(ref["q_real"]) + 1j * np.asarray(ref["q_imag"])
    if shape.shape != (8,) or not np.isfinite(shape).all():
        raise ValueError("expected eight complex mode coefficients")
    k = np.arange(steps + 1)
    rate = ref["frequency_Hz"]
    omega = TAU * rate
    phase = np.exp((1j * TAU / n) * (k % n))
    amp = np.deg2rad(angle_deg) * phase[:, None] * shape
    t = np.clip((k[:, None] - n) / n, 0.0, 1.0)
    f = t**3 * (10 + t * (6 * t - 15))
    fd = rate * 30 * t**2 * (t - 1) ** 2
    fdd = rate**2 * 60 * t * (t - 1) * (2 * t - 1)
    q = f * amp.real
    v = fd * amp.real - omega * f * amp.imag
    a = (fdd - omega**2 * f) * amp.real - 2 * omega * fd * amp.imag
    return q, v, a


def box_margin(c, d, mesh, ref, angle):
    """Smallest possible nodal distance to a coarse-fine face, in fine spacings.

    The fade is bounded by one. Taking the magnitude of each complex
    coordinate after projection bounds that coordinate at every phase.
    Linear marker interpolation and the default triangle wall share the
    same envelope. Check each local face, including the stationary pilot.
    """
    options = c.flow_options
    lo, hi = np.asarray(c.fine_box)
    local = (lo != 0) | (hi != np.asarray(options["shape"]) - 1)
    if not np.any(local) or c.skin_panels:
        raise ValueError("need a local grid and the standard beam skin")
    mode = np.asarray(ref["q_real"]) + 1j * np.asarray(ref["q_imag"])
    radius = np.deg2rad(angle) * np.abs(np.einsum("k,kij->ij", mode, d.phi)) / c.dx
    x = (mesh.points - options["origin"]) / c.dx
    return float((np.minimum(x - lo, hi - x) - radius)[:, local].min())


def checked_model(config, ref):
    c, b, count, damping = beam_case(config["beam"])
    mesh = c.structural_geometry
    _clearance(c, mesh)
    d = BeamDynamics(c, mesh, b, count, damping)
    pitch = d.theta[-1] @ (np.asarray(ref["q_real"]) + 1j * np.asarray(ref["q_imag"]))
    if (
        abs(pitch - 1) > 1e-10
        or abs(config["steps_per_period"] * c.dt * ref["frequency_Hz"] - 1) > 1e-12
        or abs(c.speed_m_s - ref["speed_m_s"]) > 1e-10
        or c.gust_amplitude_m_s
        or c.outer_time_scheme != "endpoint"
        or c.displaced_mass != (c.wall != "sharp")
    ):
        raise ValueError("mode, wall or speed does not match the prescribed orbit")
    if c.fine_box is not None and box_margin(c, d, mesh, ref, config["angle_deg"]) < 10.0:
        raise ValueError("keep the entire orbit at least ten fine intervals from a grid face")
    return c, d, mesh


def wall_step(d, q, v, surface, boundary):
    """Reassemble the generalized loads from integrated wet marker forces."""
    u = (q @ d._phi).reshape(-1, 3)
    w = (v @ d._phi).reshape(-1, 3)
    wall = surface.wall(u, w)
    f = boundary.trial(wall.position, wall.velocity, wall.area)
    nodal = surface.distribute(f)
    force = d.generalized_load(None, nodal)
    defect = float(force @ v - np.einsum("ij,ij->", f, wall.velocity))
    if not np.isfinite(defect) or abs(defect) > 1e-9 * max(
        1.0, np.linalg.norm(force) * np.linalg.norm(v)
    ):
        boundary.rollback()
        raise ArithmeticError("virtual power mismatch")
    boundary.commit()
    return force, nodal, defect


def axis_load(d, nodal):
    """Per-direction generalized force from the same instantaneous nodal reaction."""
    return np.einsum("ijk,jk->ki", d.phi, nodal)


def solve(config, ref, run):
    c, d, mesh = checked_model(config, ref)
    n = config["steps_per_period"]
    q, v, a = trajectory(ref, config["angle_deg"], n, c.steps)
    surface = sharp_skin(mesh, c) if c.wall == "sharp" else wetted_surface(mesh, c.marker_dx * c.dx)
    snapshots = set(np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int))
    norm = 0.5 * c.rho_kg_m3 * c.chord_m * c.span_m * c.speed_m_s**2
    astra = astra_module()
    frames, ids = [], []
    by_axis = np.empty((c.steps, 3, 8)) if config.get("directional", False) else None
    peak = {}
    flow_class = refinement.flow_class(c, astra)
    if c.fine_box is not None:
        peak["motion_margin_dx"] = box_margin(c, d, mesh, ref, config["angle_deg"])
    with flow_class(**c.flow_options) as flow:
        boundary = LinkBoundary(flow, surface) if c.wall == "sharp" else flow
        run.metadata.update(
            astra_sha256=_astra_sources(astra, c),
            astra=flow.config,
            reference=ref,
            dt_s=c.dt,
            markers=surface.count,
            dry_Hz=d.frequencies,
            driver_sha256=sha256(Path(__file__)),
            positions="analytic orbit at accepted endpoints",
        )
        save_json(run.path / "metadata.json", run.metadata)
        old = np.zeros(q.shape[1])
        for i in range(1, c.steps + 1):
            force, nodal, defect = wall_step(d, q[i], v[i], surface, boundary)
            if by_axis is not None:
                by_axis[i - 1] = axis_load(d, nodal)
            drag, side, lift = nodal.sum(axis=0)
            work = 0.5 * (old + force) * (q[i] - q[i - 1])
            row = dict(
                step=i,
                time_s=flow.time,
                inlet_m_s=flow.inlet_velocity[0],
                lift_N=lift,
                side_N=side,
                drag_N=drag,
                CL=lift / norm,
                CD=drag / norm,
                twist_deg=np.rad2deg(d.theta[-1] @ q[i]),
                axis_z_m=-d.h[-1] @ q[i],
                bend_J=work[: d.count].sum(),
                twist_J=work[d.count :].sum(),
                power_defect_W=defect,
                **{f"Q{j}_Nm": f for j, f in enumerate(force)},
                **wall_diagnostics(flow.diagnostics()),
            )
            refinement.record(c, flow, row, peak)
            run.record(row)
            score_wall(peak, row)
            old = force
            if i in snapshots:
                _, diag = _flow_slice(flow, c)
                for key, val in diag.items():
                    peak[key] = max(peak.get(key, 0.0), val)
                ids.append(i)
                frames.append(nodal)
        if flow.step != c.steps or abs(flow.time - c.dt * c.steps) > 1e-10:
            raise ValueError("ASTRA did not reach the last accepted step")
    np.savez_compressed(
        run.path / "motion.npz",
        q=q,
        v=v,
        a=a,
        node_force_N=frames,
        step=ids,
        points=mesh.points,
        K=d.K,
        M=d.dry_M,
        M_displaced=d.M_displaced,
    )
    if by_axis is not None:
        np.savez_compressed(run.path / "direction.npz", Q_axis_Nm=by_axis)
        peak["direction_sha256"] = sha256(run.path / "direction.npz")
    peak["motion_sha256"] = sha256(run.path / "motion.npz")
    save_json(run.path / "summary.json", peak)


def main():
    from tools.neutral_mode import reference

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=int, default=16)
    p.add_argument("--angle", type=float, default=0.05, help="peak tip twist in degrees")
    p.add_argument("--wall", choices=WALLS, required=True)
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--offset", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--lattice", type=float, default=0.06)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--box",
        type=int,
        nargs=6,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="inclusive fine grid corners for local 2:1 refinement",
    )
    p.add_argument(
        "--directional", action="store_true", help="save every load split into x, y and z"
    )
    p.add_argument("--out", required=True, type=Path)
    args = vars(p.parse_args())
    box = args.pop("box")
    if box is not None:
        args["fine_box"] = [box[:3], box[3:]]
    path = args.pop("out")
    ref = reference()
    config = setup(ref, **args)
    with Run(path, config) as run:
        solve(config, ref, run)


if __name__ == "__main__":
    main()
