"""Offline dense directional work on matching manufactured orbits."""

import json

import numpy as np
import pytest

from terra.output import save_json, sha256
from tools import orbit_dense as dense
from tools import orbit_forces as sparse
from tools.beam_orbit import TAU, checked_model, setup, trajectory
from tools.neutral_mode import reference


def test_ranges_form_every_resultant_before_extrema():
    directional = np.array(
        [
            [[0, 2, 2], [1, 0, 1], [3, -1, 2]],
            [[0, -2, -2], [0, 0, 0], [5, 2, 7]],
        ]
    )
    row = dense._stats(directional)
    assert row["minimum"]["all"]["total_J"] == row["maximum"]["all"]["total_J"] == 5
    assert row["mean"]["x"]["torsion_J"] == 0
    assert row["maximum"]["z"]["total_J"] == 7


def _archives(tmp_path):
    """An ordinary harmonic and hidden, cancelling harmonic-15 force couples."""
    ref = reference()
    cfgs = [
        setup(ref, "roma", 8, 0.05, cycles=count, lattice=0.08, directional=(count == 8))
        for count in (4, 8)
    ]
    c, d, mesh = checked_model(cfgs[1], ref)
    n = cfgs[1]["steps_per_period"]
    q, v, a = trajectory(ref, cfgs[1]["angle_deg"], n, c.steps)
    steps = np.arange(1, c.steps + 1)
    x, y, z = mesh.points.T
    tip = np.flatnonzero(y == max(y))
    ids = tip[[np.argmin(x[tip]), np.argmax(x[tip]), np.argmax(z[tip]), np.argmin(z[tip])]]
    fore, aft, up, down = ids
    forces = np.zeros((c.steps, 4, 3))
    theta = TAU * steps / n
    forces[:, 0, 2] = np.sin(theta + 0.1)
    forces[:, 2, 0] = 0.1 * np.sin(theta)
    forces[:, 2, 1] = 0.01 * np.cos(theta)
    hidden = 0.3 * np.sin(15 * theta)
    forces[:, 0, 2] += hidden
    forces[:, 1, 2] -= hidden
    couple = hidden * (x[aft] - x[fore]) / (z[up] - z[down])
    forces[:, 2, 0] -= couple
    forces[:, 3, 0] += couple
    axis = sparse.project(d.phi[:, ids, :], forces)
    Q = axis.sum(axis=1)
    f = forces.sum(axis=1)
    avg = 0.5 * (Q + np.vstack((np.zeros(Q.shape[1]), Q[:-1])))
    work = avg * np.diff(q, axis=0)
    norm = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.chord_m * c.span_m
    history = dict(
        step=steps,
        time_s=steps * c.dt,
        inlet_m_s=np.full_like(theta, c.speed_m_s),
        drag_N=f[:, 0],
        side_N=f[:, 1],
        lift_N=f[:, 2],
        CD=f[:, 0] / norm,
        CL=f[:, 2] / norm,
        axis_z_m=-q[1:] @ d.h[-1],
        twist_deg=np.rad2deg(q[1:] @ d.theta[-1]),
        bend_J=work[:, :4].sum(axis=1),
        twist_J=work[:, 4:].sum(axis=1),
        power_defect_W=np.zeros_like(theta),
        **{f"Q{i}_Nm": g for i, g in enumerate(Q.T)},
    )
    folders = tmp_path / "short", tmp_path / "long"
    for path, cfg in zip(folders, cfgs):
        path.mkdir()
        nt = cfg["beam"]["steps"]
        np.savetxt(
            path / "history.csv",
            np.column_stack(list(history.values()))[:nt],
            delimiter=",",
            comments="",
            header=",".join(history),
        )
        frames = np.linspace(1, nt, cfg["beam"]["snapshots"], dtype=int)
        nodal = np.zeros((len(frames), len(x), 3))
        nodal[:, ids] = forces[frames - 1]
        np.savez(
            path / "motion.npz",
            step=frames,
            q=q[: nt + 1],
            v=v[: nt + 1],
            a=a[: nt + 1],
            K=d.K,
            M=d.dry_M,
            M_displaced=d.M_displaced,
            points=mesh.points,
            node_force_N=nodal,
        )
        summary = dict(motion_sha256=sha256(path / "motion.npz"))
        if cfg.get("directional"):
            np.savez(path / "direction.npz", Q_axis_Nm=axis)
            summary["direction_sha256"] = sha256(path / "direction.npz")
        save_json(path / "case.json", cfg)
        save_json(path / "status.json", dict(status="complete", samples=nt))
        save_json(path / "summary.json", summary)
        save_json(
            path / "metadata.json",
            dict(
                reference=ref,
                astra=checked_model(cfg, ref)[0].flow_options,
                astra_sha256="grid",
                source_sha256="same",
                driver_sha256=path.name,
            ),
        )
    return folders, ref


def test_dense_work_with_independently_rounded_frames_and_invisible_alias(tmp_path):
    (short, long), ref = _archives(tmp_path)
    report = dense.report([(short, long)])
    save_json(tmp_path / "report.json", report)
    table = dense.tables(report)
    assert "4–7" in table and "8–11" in table
    run = report["runs"]["long"]
    assert run["prefix"]["prefix_sha256"] == sha256(short / "history.csv")
    assert run["original_projection_error_Nm"] < 1e-12
    assert run["repeat_projection_error_Nm"] < 1e-12
    first = run["groups"]["first_four"]
    missed = first["missed"]["mean"]
    # The complete sampled total is accurate, yet opposite work is aliased
    # into x and z on the same orbit, revealed by every-step loads.
    assert abs(missed["all"]["total_J"]) < 1e-15
    assert abs(missed["x"]["total_J"]) > 1e-5
    assert missed["x"]["total_J"] == pytest.approx(-missed["z"]["total_J"])
    assert sum(first["projection"]["signed_projection"].values()) == pytest.approx(1)
    assert any(np.any(c["repeat_minus_sample_steps"]) for c in run["cycles"][:4])
    for i, c in enumerate(run["cycles"]):
        if i >= 4:
            assert not np.any(c["repeat_minus_sample_steps"])
        for k in ("x", "z"):
            bins = c["harmonic_contributions"][k]
            main = bins["leading_bins"]["15"]["total_J"]
            assert main == pytest.approx(c["missed"][k]["total_J"], abs=1e-13)
    # A change to one coordinate can preserve every generalized resultant
    # while violating the Cartesian sparsity of the linear beam map.
    path = long / "direction.npz"
    with np.load(path) as z:
        values = z["Q_axis_Nm"]
    values[2, 0, 1] += 1
    values[2, 2, 1] -= 1
    np.savez(path, Q_axis_Nm=values)
    summary = json.loads((long / "summary.json").read_text())
    with pytest.raises(ValueError, match="checksum"):
        dense.compare(short, long, ref)
    save_json(long / "summary.json", dict(summary, direction_sha256=sha256(path)))
    with pytest.raises(ValueError, match="x-bending"):
        dense.compare(short, long, ref)
    with (long / "history.csv").open("r+b") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="history prefix"):
        dense.compare(short, long, ref)
