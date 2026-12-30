"""Check a prescribed periodic motion directly against the accepted 3-D loads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from terra.output import save_json, sha256
from tools.beam_orbit import SETTLE, TAU, box_margin, checked_model, setup, trajectory
from tools.beam_study import _close
from tools.load_spectrum import spectrum


def _complex(d, name):
    return np.asarray(d[name + "_real"]) + 1j * np.asarray(d[name + "_imag"])


def _norm(K, x):
    return float(np.sqrt(np.real(np.vdot(x, solve(K, x, assume_a="pos")))))


def conjugate(q, force, mode):
    """Trapezoidal endpoint loads against the exact displacement increments.

    Include both cycle endpoints even when the flow is not yet periodic.
    The effective phasor uses the same pair average as the work integral.
    """
    q, force, mode = map(np.asarray, (q, force, mode))
    n = len(q) - 1
    if (
        q.ndim != 2
        or n < 8
        or q.shape != force.shape
        or q.shape[1:] != mode.shape
        or not np.isrealobj(force)
        or not np.isfinite(force).all()
    ):
        raise ValueError("need one finite period including both endpoints")
    theta = TAU / n
    _close(q, (np.exp(1j * theta * np.arange(n + 1))[:, None] * mode).real, "harmonic orbit")
    avg = 0.5 * (force[:-1] + force[1:])
    phi = np.exp(1j * theta * (np.arange(n) + 0.5))
    F = (2 / n) * (phi.conj() @ avg) / np.cos(theta / 2)
    work = np.sum(np.diff(q, axis=0) * avg, axis=0)
    identity = (n / 2) * np.sin(theta) * np.imag(mode.conj() * F)
    _close(work, identity, "virtual work harmonic projection", rtol=3e-10, atol=1e-13)
    var = avg - np.mean(avg, axis=0)
    residual = var - np.cos(theta / 2) * (phi[:, None] * F).real
    rms = np.linalg.norm(var)
    return F, work, float(np.linalg.norm(residual) / rms) if rms else None


def split(work):
    mid = len(work) // 2
    return dict(bending_J=work[:mid].sum(), torsion_J=work[mid:].sum(), total_J=work.sum())


def analyze_cycle(q, force, return_load, mode, target, K):
    R, raw_work, raw_residual = conjugate(q, force, mode)
    F, work, residual = conjugate(q, force + return_load, mode)
    _close(raw_work.sum(), work.sum(), "zero cycle work of displaced mass", atol=1e-13)
    n = len(q) - 1
    reference_work = n * 0.5 * np.sin(TAU / n) * np.imag(mode.conj() * target)
    return dict(
        raw=split(raw_work),
        exterior=split(work),
        vortex=split(reference_work),
        raw_real=R.real,
        raw_imag=R.imag,
        exterior_real=F.real,
        exterior_imag=F.imag,
        relative_error_compliance_norm=_norm(K, F - target) / _norm(K, target),
        raw_nonharmonic_fraction=raw_residual,
        exterior_nonharmonic_fraction=residual,
        work_over_abs_reference_bending=work.sum() / abs(split(reference_work)["bending_J"]),
    )


def balance(stats, mode, omega, n, M, K):
    """Scalar damping that would offset the measured work on a fixed path.

    C = 2 * eta * omega * M uses the dry mass and the imposed frequency.
    This is an equivalent work coefficient. Neither the loading orthogonal
    to the path nor its in-phase part is eliminated by this scalar.
    """
    F = _complex(stats, "exterior")
    inertia = omega**2 * (M @ mode)
    scale = np.vdot(mode, inertia).real
    if not (scale > 0 and omega > 0 and n >= 8):
        raise ValueError("invalid work scale")
    load = np.vdot(mode, F)
    eta = 0.5 * load.imag / scale
    _close(
        n * np.sin(TAU / n) * eta * scale,
        stats["exterior"]["total_J"],
        "cycle work of equivalent damper",
        atol=1e-13,
    )
    # For the prescribed analytic path, subtract the true (i omega)^2
    # acceleration. The UVLM reference uses its own Newmark derivative.
    required = K @ mode - inertia + 2j * eta * inertia
    mismatch = F - required
    _close(np.vdot(mode, mismatch).imag, 0.0, "unbalanced work", atol=1e-13)
    return dict(
        dry_inertial_scale_J=scale,
        work_balance_eta=eta,
        in_phase_excess_over_inertia=np.vdot(mode, mismatch).real / scale,
        remaining_relative_load=_norm(K, mismatch) / _norm(K, F) if F.any() else None,
    )


def _read(path):
    return json.loads(path.read_text())


def _history(folder, n):
    with (folder / "history.csv").open() as fh:
        names = fh.readline().strip().split(",")
        data = np.loadtxt(fh, delimiter=",", ndmin=2)
    if (
        data.shape != (n, len(names))
        or not np.isfinite(data).all()
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid history")
    return dict(zip(names, data.T))


def _check_axes(folder, phi, summary, force, saved, nodal):
    path = folder / "direction.npz"
    if sha256(path) != summary["direction_sha256"]:
        raise ValueError("direction archive checksum mismatch")
    with np.load(path, allow_pickle=False) as z:
        load = z["Q_axis_Nm"]
    if load.shape != (len(force), 3, phi.shape[0]) or not np.isfinite(load).all():
        raise ValueError("bad directional load history")
    _close(load.sum(axis=1), force, "axis sum", atol=1e-11)
    for k in range(3):
        _close(load[saved - 1, k], nodal[:, :, k] @ phi[:, :, k].T, "axis projection", atol=1e-11)


def common_prefix(short, long):
    """Confirm that a longer repeat changed only duration and output sampling."""
    a, b = [_read(d / "case.json") for d in (short, long)]
    n = a["steps_per_period"]
    if (
        a.get("pilot")
        or b.get("pilot")
        or not b.get("directional")
        or a["periods_scored"] >= b["periods_scored"]
    ):
        raise ValueError("expected the directional repeat to be longer")
    for d, c in ((short, a), (long, b)):
        status = _read(d / "status.json")
        count = (SETTLE + c["periods_scored"]) * n
        if (
            c["beam"]["steps"] != count
            or status["status"] != "complete"
            or status["samples"] != count
        ):
            raise ValueError("incomplete repeat")
        c.pop("directional", None)
        c.pop("periods_scored")
        c["beam"].pop("steps")
        c["beam"].pop("snapshots")
    if a != b:
        raise ValueError("changed parameters in extended comparison")
    m, r = [_read(d / "metadata.json") for d in (short, long)]
    for item in ("reference", "astra", "astra_sha256", "source_sha256"):
        if m[item] != r[item]:
            raise ValueError("changed " + item)
    with (short / "history.csv").open("rb") as left, (long / "history.csv").open("rb") as right:
        i = -1
        for i, line in enumerate(left):
            if line != right.readline():
                raise ValueError(f"history prefix differs at row {i}")
        if (
            i != _read(short / "status.json")["samples"]
            or i + sum(1 for _ in right) != _read(long / "status.json")["samples"]
        ):
            raise ValueError("invalid history lengths")
    return dict(
        prefix_steps=i,
        prefix_sha256=sha256(short / "history.csv"),
        repeat_sha256=sha256(long / "history.csv"),
    )


def completed(folder, ref):
    config = _read(folder / "case.json")
    status = _read(folder / "status.json")
    meta = _read(folder / "metadata.json")
    for key in ref:
        _close(meta["reference"][key], ref[key], "reference mode")
    # Reconstruct the exact recorded clock after the independent root check.
    # Last-bit differences in a cross-platform UVLM solve do not alter it.
    ref = meta["reference"]
    c, d, mesh = checked_model(config, ref)
    n, count = config["steps_per_period"], config["periods_scored"]
    wall = "sharp" if c.wall == "sharp" else c.marker_kernel
    expected = setup(
        ref,
        wall,
        c.cells_per_chord,
        config["angle_deg"],
        cycles=count,
        offset=c.offset_dx,
        lattice=config["nominal_lattice_speed"],
        threads=c.threads,
        directional=config.get("directional", False),
        fine_box=c.fine_box,
    )
    if config != expected or status["status"] != "complete" or status["samples"] != c.steps:
        raise ValueError("need a completed full-length release with the same model")
    if meta["astra"] != json.loads(json.dumps(c.flow_options)):
        raise ValueError("inconsistent ASTRA options")
    summary = _read(folder / "summary.json")
    if sha256(folder / "motion.npz") != summary["motion_sha256"]:
        raise ValueError("motion archive checksum mismatch")
    h = _history(folder, c.steps)
    _close(h["step"], np.arange(1, c.steps + 1), "steps")
    _close(h["time_s"], c.dt * h["step"], "time")
    extra = {}
    if c.fine_box is not None:
        from tools.refined_pair import grid_diagnostics

        _close(
            summary["motion_margin_dx"],
            box_margin(c, d, mesh, ref, config["angle_deg"]),
            "clearance",
        )
        extra["grid"] = grid_diagnostics(h, summary)
    elif any(k.startswith("grid_") for k in h):
        raise ValueError("unexpected transfer records on a uniform orbit")
    scale = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.chord_m * c.span_m
    _close(h["CL"] * scale, h["lift_N"], "lift coefficient")
    _close(h["CD"] * scale, h["drag_N"], "drag coefficient")
    _close(h["inlet_m_s"][n:], np.full(c.steps - n, c.speed_m_s), "inlet")
    q, v, a = trajectory(ref, config["angle_deg"], n, c.steps)
    force = np.vstack([np.zeros(8), np.column_stack([h[f"Q{i}_Nm"] for i in range(8)])])
    _close(h["axis_z_m"], -q[1:] @ d.h[-1], "vertical displacement")
    _close(h["twist_deg"], np.rad2deg(q[1:] @ d.theta[-1]), "tip rotation")
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        saved = np.linspace(1, c.steps, c.snapshots, dtype=int)
        for key, val in dict(
            q=q,
            v=v,
            a=a,
            step=saved,
            K=d.K,
            M=d.dry_M,
            M_displaced=d.M_displaced,
            points=mesh.points,
        ).items():
            _close(z[key], val, key)
        nodal = z["node_force_N"]
        _close(
            nodal.sum(axis=1),
            np.column_stack([h[k + "_N"][saved - 1] for k in ("drag", "side", "lift")]),
            "resultant",
            atol=1e-10,
        )
        _close(
            nodal.reshape(len(saved), -1) @ d._phi.T, force[saved], "generalized force", atol=1e-11
        )
    if config.get("directional"):
        _check_axes(folder, d.phi, summary, force[1:], saved, nodal)
    increment = 0.5 * (force[1:] + force[:-1]) * np.diff(q, axis=0)
    _close(h["bend_J"], increment[:, :4].sum(axis=1), "bending work")
    _close(h["twist_J"], increment[:, 4:].sum(axis=1), "torsion work")
    if np.max(abs(h["power_defect_W"])) > 1e-9:
        raise ValueError("failed power transfer")
    amp = np.deg2rad(config["angle_deg"])
    mode = amp * _complex(ref, "q")
    target = amp * _complex(ref, "Q")
    inertial = a @ d.M_displaced.T
    cycles = []
    for j in range(SETTLE, SETTLE + count):
        span = slice(j * n, (j + 1) * n + 1)
        stats = analyze_cycle(q[span], force[span], inertial[span], mode, target, d.K)
        omega = TAU * ref["frequency_Hz"]
        stats["balance"] = balance(stats, mode, omega, n, d.dry_M, d.K)
        active = slice(j * n, (j + 1) * n)
        for key in ("covered_sites", "uncovered_sites", "fallback_links"):
            if key in h:
                stats[key] = int(h[key][active].sum())
        stats["period"] = j + 1
        cycles.append(stats)
    work = np.asarray([r["exterior"]["total_J"] for r in cycles])
    span = slice(SETTLE * n, None)
    bins = 128
    ids = SETTLE * n + np.rint(np.arange(bins + 1) * n / bins).astype(int)
    fseries = [force[ids + k * n] + inertial[ids + k * n] for k in range(count)]
    trace = dict(
        phase_deg=(ids - SETTLE * n) * (360.0 / n),
        q=q[ids],
        exterior_Nm=np.array(fseries),
    )
    observations = {key: spectrum(h[key][span], c.dt) for key in ("CL", "CD")}
    if "covered_sites" in h:
        _close(
            np.diff(h["solid_sites"]),
            (h["covered_sites"] - h["uncovered_sites"])[1:],
            "site counts",
        )
        for name in ("covered_sites", "uncovered_sites", "fallback_links", "links"):
            _close(summary["total_" + name], h[name].sum(), name)
        _close(
            h["wall_mass_error_kg"], -h["wall_mass_correction_kg"], "mass correction", atol=1e-12
        )
    return dict(
        settings=config,
        **extra,
        summary=summary,
        cycles=cycles,
        work_mean_J=work.mean(),
        work_min_J=work.min(),
        work_max_J=work.max(),
        trace=trace,
        channels=observations,
        peak_power_error_W=max(abs(h["power_defect_W"])),
        sampled_nodal_frames=len(saved),
        sha256={
            k: sha256(folder / (k + ".json")) for k in ("summary", "case", "metadata", "status")
        }
        | {"history": sha256(folder / "history.csv")},
    ), {k: meta[k] for k in ("driver_sha256", "source_sha256", "astra_sha256")}


def report(folders):
    from tools.neutral_mode import reference

    ref = reference()
    rows = {}
    builds = {}
    for path in folders:
        row, code = completed(path, ref)
        if path.name in rows:
            raise ValueError("duplicate run name")
        if not builds:
            builds = code
        elif builds != code:
            raise ValueError("expected identical source and flow builds")
        rows[path.name] = row
    if not rows:
        raise ValueError("no orbits")
    return dict(reference=ref, runs=rows, source=builds, audit_sha256=sha256(Path(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new output")
    save_json(args.out, report(args.runs))


if __name__ == "__main__":
    main()
