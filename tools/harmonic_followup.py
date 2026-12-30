"""Post hoc test of the combined orbit across the sharp row threshold."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.grid_phase import CHORD, close, history, read_json, section
from tools.harmonic_replay import carrier, replays
from tools.harmonic_section import BASE, B, matrix, run, trajectory
from tools.harmonic_transfer import MIX, column, occupancy, work


def experiment():
    return replace(matrix()["large9-sharp-pitch"], motion="both")


def first_crossing(test):
    """Find the first change of geometric classification on the discrete time grid."""
    s = section(test.config()["section"])
    mesh = s.structural_geometry
    with carrier(test):
        q = trajectory(test, s.dt)[0][-test.period :] / test.amplitude
    return amplitude_threshold(mesh, test, q)


def amplitude_threshold(mesh, test, q):
    def changes(amplitude):
        points = np.vstack((np.zeros(2), amplitude * q))
        return occupancy(mesh, test, points)[1].any()

    lo, hi = BASE, 4 * BASE
    if changes(lo) or not changes(hi):
        raise ValueError("no site change bracketed on this orbit")
    for _ in range(28):
        mid = 0.5 * (hi + lo)
        if changes(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def bracket(source):
    test, _ = replays(read_json(source))["wing-diffuse-section-sharp"]
    amplitude = first_crossing(test)
    cases = {
        label: replace(test, amplitude=amplitude * factor)
        for label, factor in [("below", 0.98), ("above", 1.02)]
    }
    return amplitude, cases


def phase_record(path, case, record):
    """Average the three full late periods by phase, without temporal smoothing."""
    s = section(case.config()["section"])
    x, digest = history(path, case.steps, s.dt)
    if digest != record["history_sha256"]:
        raise ValueError("changed crossing history")
    with carrier(case):
        _, velocity, _ = trajectory(case, s.dt)
    late = slice(-3 * case.period, None)
    norm = 0.5 * s.rho_kg_m3 * s.speed_m_s**2 * CHORD * s.dx
    lift, moment = x["lift_N"][late], x["moment_Nm"][late]
    work_scale = np.pi * norm * CHORD * case.amplitude**2
    increments = np.column_stack([-B * lift, moment]) * velocity[late] * s.dt / work_scale
    close(increments.sum(axis=1), x["ib_body_J"][late] / work_scale, "work increments")
    by_phase = increments.reshape(3, -1, 2).mean(axis=0)
    close(by_phase.sum(), record["work"], "phase-average work")
    changes = (x["covered"] + x["uncovered"])[late].reshape(3, -1)
    occupied = x["solid_sites"][late].reshape(3, -1)
    close(changes, changes[0], "repeatable sharp changes")
    close(occupied, occupied[0], "repeatable sharp geometry")
    return dict(
        steps=by_phase,
        switches=changes[0].astype(bool),
        sites=occupied[0],
        lift=lift.reshape(3, -1).mean(axis=0) / (norm * case.amplitude),
    )


def event_budget(below, above):
    """Partition the pointwise work difference. The switch step takes precedence."""
    delta = above["steps"] - below["steps"]
    event = above["switches"]
    different = above["sites"] != below["sites"]
    masks = dict(switch=event, changed=(~event) & different, original=(~event) & (~different))
    segments = {}
    for key, take in masks.items():
        contribution = delta[take].sum(axis=0)
        segments[key] = dict(
            steps=np.count_nonzero(take),
            heave=contribution[0],
            pitch=contribution[1],
            work=contribution.sum(),
            absolute_step_sum=abs(delta[take].sum(axis=1)).sum(),
        )
    close(sum(v["work"] for v in segments.values()), delta.sum(), "work partition")
    n = len(event)
    # Retain both sides of every switch in addition to evenly sampled points.
    jumps = np.flatnonzero(event)
    ids = np.unique(np.r_[np.linspace(0, n - 1, 512, dtype=int), jumps, np.maximum(jumps - 1, 0)])
    return dict(
        steps_per_period=n,
        segments=segments,
        difference=delta.sum(),
        switch_steps=jumps + 1,
        changed_site_intervals=np.flatnonzero(np.diff(np.r_[False, different, False])).reshape(
            -1, 2
        ),
        phase_samples=dict(
            step=ids + 1,
            below_lift=below["lift"][ids],
            above_lift=above["lift"][ids],
            cumulative_heave=np.cumsum(delta[:, 0])[ids],
            cumulative_pitch=np.cumsum(delta[:, 1])[ids],
        ),
    )


def audit_pair(path, orbits, archived):
    primary = read_json(archived)
    if read_json(orbits)["transfer_sha256"] != sha256(archived):
        raise ValueError("mismatched offline input")
    amplitude, cases = bracket(orbits)
    results, trace = {}, {}
    for label, case in cases.items():
        with carrier(case):
            data, _, _, _ = column(path / label, case, primary["sources"])
        if bool(data["switched_sites"]) != (label == "above"):
            raise ValueError(f"site classification mismatch in {label}")
        results[label] = dict(pitch_rad=case.amplitude, record=data)
        trace[label] = phase_record(path / label, case, data)
    return dict(
        primary_sha256=sha256(archived),
        orbits_sha256=sha256(orbits),
        threshold_rad=amplitude,
        threshold_deg=np.rad2deg(amplitude),
        cases=results,
        budget=event_budget(trace["below"], trace["above"]),
    )


def audit(path, archived):
    primary = read_json(archived)
    test = experiment()
    report, actual, _, _ = column(path, test, primary["sources"])
    (control,) = [g for g in primary["groups"] if g["tag"] == "large9" and g["method"] == "sharp"]
    close(
        [control["amplitude"], control["speed"], control["period_steps"]],
        [test.amplitude, test.speed, test.period],
        "combined-motion experiment",
    )
    c = control["measured"]["coefficients"]
    t = np.asarray(c["real"]) + 1j * np.asarray(c["imag"])
    predicted = t @ MIX
    close(work(predicted, MIX), control["measured"]["mixed"], "original mixed work")
    return dict(
        primary_sha256=sha256(archived),
        predicted_work=work(predicted, MIX),
        measured_work=work(actual, MIX),
        measured_minus_predicted=work(actual - predicted, MIX),
        absolute_component_error=abs(actual - predicted),
        relative_load_error=np.linalg.norm(actual - predicted) / np.linalg.norm(actual),
        record=report,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="new output folder for the one extra simulation")
    mode.add_argument("--audit", type=Path, help="completed extra history")
    mode.add_argument("--run-pair", choices=("below", "above"), help="one side of the crossing")
    mode.add_argument("--audit-pair", type=Path, help="folder with the crossing pair")
    default = Path(__file__).resolve().parents[1] / "docs/studies/harmonic-section.json"
    parser.add_argument("--primary", type=Path, default=default)
    parser.add_argument("--orbits", type=Path, default=default.with_name("harmonic-orbits.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.run:
        run(experiment(), args.run)
    elif not args.out:
        parser.error("provide --out")
    elif args.run_pair:
        _, tests = bracket(args.orbits)
        test = tests[args.run_pair]
        with carrier(test):
            run(test, args.out / args.run_pair)
    elif args.audit_pair:
        save_json(args.out, audit_pair(args.audit_pair, args.orbits, args.primary))
    else:
        save_json(args.out, audit(args.audit, args.primary))


if __name__ == "__main__":
    main()
