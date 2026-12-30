"""Shift the same imposed heave and pitch orbit relative to a periodic lattice.

Every offset is fixed before initialization. Offsets represent positive upward
motion of the body measured in grid cells, realized by shifting the grid down.
The centered controls are separate from the eight-point midpoint quadrature.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.grid_phase import CHORD, PIVOT, close, history, read_json, section
from tools.harmonic_replay import carrier, replays
from tools.harmonic_section import METHODS, run
from tools.harmonic_transfer import column

POSITIONS = (0, 1, -1, 5, -5, 3, -3, 7, -7)
SPLIT = ((1, 5), (3, 7))


def matrix(orbits, bracket=None):
    """Keep all methods on the Roma-derived trajectory, including the sharp wall."""
    source = replays(read_json(orbits))
    primary = {method: source[f"wing-diffuse-section-{method}"][0] for method in METHODS}
    protocols = {"fitted": primary}
    if bracket is not None:
        source_bracket = read_json(bracket)
        if source_bracket["orbits_sha256"] != sha256(orbits):
            raise ValueError("the bracket uses different input trajectories")
        for key, factor in (("below", 0.98), ("above", 1.02)):
            amplitude = source_bracket["threshold_rad"] * factor
            close(source_bracket["cases"][key]["pitch_rad"], amplitude, "bracket pitch")
            protocols[key] = {"sharp": replace(primary["sharp"], amplitude=amplitude)}
    return {
        f"{group}-{method}-{position(i)}": (group, i, replace(test, offset=i / 16))
        for group, choices in protocols.items()
        for i in POSITIONS
        if group == "fitted" or i != 0
        for method, test in choices.items()
    }


def position(i):
    return ("up" if i > 0 else "down") + str(abs(i)) if i else "center"


def spread(values):
    """Summarize deterministic spatial variation only. No statistical intervals."""
    if set(values) != set(POSITIONS) or not np.isfinite(list(values.values())).all():
        raise ValueError("need a finite value for each offset including the separate center")
    y = np.array([values[i] for i in POSITIONS[1:]], float)
    pair = [0.5 * (values[i] + values[-i]) for i in (1, 3, 5, 7)]
    parts = [np.mean([values[sign * i] for i in idx for sign in (1, -1)]) for idx in SPLIT]
    center = values[0]
    average = y.mean()
    return dict(
        center=center,
        mean=average,
        mean_minus_center=average - center,
        minimum=y.min(),
        maximum=y.max(),
        rms_spread=y.std(),
        mean_by_abs_offset=pair,
        max_pair_difference=max(abs(values[i] - values[-i]) for i in (1, 3, 5, 7)),
        split_means=parts,
        half_split_difference=0.5 * abs(parts[0] - parts[1]),
        signs_opposing_center=np.count_nonzero(center * y < 0),
        midpoint_reverses_center=bool(center * average < 0),
        split_means_agree_in_sign=bool(parts[0] * parts[1] > 0),
    )


def temporal_range(record):
    """Finite range for a single record, with independent choices across runs."""
    samples = np.array(
        [*record["cycle_work"][-3:], *record["half_step_work"], record["direct_wall_work"]], float
    )
    if samples.shape != (6,) or not np.isfinite(samples).all():
        raise ValueError("need three late periods, two timing checks and nodal work")
    return np.asarray([samples.min(), samples.max()])


def temporal_screen(cases, other=None):
    """Sign check over a finite set of choices. No probability statement."""
    bounds = {k: temporal_range(rec) for k, rec in cases.items()}
    if other is not None:
        # Compare the smallest value of one method with the largest value
        # of the other and vice versa. No assumption of correlated drift.
        bounds = {k: v - temporal_range(other[k])[::-1] for k, v in bounds.items()}
    split = np.asarray(
        [np.mean([bounds[i * sign] for i in pair for sign in (1, -1)], axis=0) for pair in SPLIT]
    )
    center = bounds[0]
    return dict(
        center_range=center,
        split_ranges=split,
        pooled_range=split.mean(axis=0),
        opposite_offsets=[
            k / 16
            for k, interval in sorted(bounds.items())
            if (center[0] > 0 and interval[1] < 0) or (center[1] < 0 and interval[0] > 0)
        ],
        reversal_survives_screen=bool(
            (center[0] > 0 and split.max() < 0) or (center[1] < 0 and split.min() > 0)
        ),
    )


def summarize(cases):
    base = {k: record["work"] for k, record in cases.items()}
    stats = spread(base)
    cycles = np.array([cases[k]["cycle_work"] for k in POSITIONS], float)
    if cycles.shape != (9, 5) or not np.isfinite(cycles).all():
        raise ValueError("expected five finite periods for each offset")
    close(cycles[:, -3:].mean(axis=1), [base[k] for k in POSITIONS], "three late cycles")
    late = cycles[1:, -3:]
    stats.update(
        mean_periods=cycles[1:].mean(axis=0),
        max_period_range=np.max(np.ptp(late, axis=1)),
        max_previous_two_drift=max(abs(late.mean(axis=1) - cycles[1:, :2].mean(axis=1))),
        max_timing_shift=max(
            abs(v - record["work"]) for record in cases.values() for v in record["half_step_work"]
        ),
        residual_maximum=np.max([record["residual_fraction"] for record in cases.values()], axis=0),
        max_nodal_check=max(
            abs(record["work"] - record["direct_wall_work"]) for record in cases.values()
        ),
        temporal_screen=temporal_screen(cases),
    )
    if all("plunge_work" in r for r in cases.values()):
        stats["components"] = {
            key: spread({i: rec[key] for i, rec in cases.items()})
            for key in ("plunge_work", "pitch_work")
        }
        close(
            sum(s["mean"] for s in stats["components"].values()),
            stats["mean"],
            "averaged plunge and pitch work",
        )
    return stats


def line_events(s, h, theta):
    """Additional diagnostic for a convex periodic section.

    A complete lattice line intersects the polygon exactly when the line's
    normal coordinate lies between the polygon's extrema in that direction.
    A change with fixed site classifications must be a double cut on a
    fluid-fluid link. Coordinates are in cells relative to the centered grid.
    """
    h, theta = np.asarray(h), np.asarray(theta)
    mesh = s.structural_geometry
    upper = mesh.points[mesh.indices[:, 0, -1]] / s.dx
    lower = mesh.points[mesh.indices[:, 0, 0]] / s.dx
    close(upper[:, 0], lower[:, 0], "equal chordwise stations")
    close(upper[:, 2], -lower[:, 2], "symmetric section")
    slopes = np.diff(upper[:, 2]) / np.diff(upper[:, 0])
    if np.any(np.diff(slopes) > 1.0e-10):
        raise ValueError("projected-line check requires a convex polygon")
    origin = np.asarray(s.flow_options["origin"]) / s.dx
    close(origin[0], round(origin[0]), "integer x origins")
    close((origin[2] - s.offset_dx) % 1, 0.5, "half-step centered z origins")
    vertex = np.vstack([upper, lower])
    pivot = PIVOT * s.cells_per_chord
    rx, z = vertex[:, 0] - pivot, vertex[:, 2]
    cs, sn = np.cos(theta[:, None]), np.sin(theta[:, None])
    x = pivot + cs * rx + sn * z
    z = cs * z - sn * rx - h[:, None] / s.dx - s.offset_dx
    lines = []
    for axis, values, origin in (
        ("x", x, 0.0),
        ("z", z, 0.5),
        ("x+z", x + z, 0.5),
        ("x-z", x - z, 0.5),
    ):
        for side, func in (("min", np.min), ("max", np.max)):
            bound = func(values, axis=1)
            a = bound - origin
            if np.min(abs(a - np.round(a))) < 1.0e-9:
                raise ValueError("ambiguous lattice-line tangency")
            k = np.floor(a)
            old = np.roll(k, 1)
            steps = np.flatnonzero(k != old)
            if len(steps):
                if np.max(abs(k - old)) > 1:
                    raise ValueError("too many crossings per step")
                lines.append(
                    dict(
                        normal=axis,
                        bound=side,
                        levels=np.maximum(k[steps], old[steps]) + origin,
                        projection_range=[bound.min(), bound.max()],
                        steps=steps + 1,
                    )
                )
    return lines


def tangent_audit(s, x, period, w):
    """Compare geometry and load increments on three phase-aligned periods."""
    lines = line_events(s, x["h_m"][-period:], x["theta_rad"][-period:])
    events = np.zeros(period, dtype=bool)
    for rec in lines:
        events[rec["steps"] - 1] = True
    result = dict(lines=lines, work_on_line_changes=w.reshape(3, period)[:, events].sum())
    for key in ("lift_N", "drag_N", "moment_Nm", "mass_error_kg"):
        series = x[key][-3 * period :].reshape(3, period).mean(axis=0)
        jump = abs(series - np.roll(series, 1))
        ids = np.argsort(-jump)[:4]
        result[key] = dict(steps=ids + 1, peak_jumps=jump[ids], median_jump=np.median(jump))
    return result


def phase_loads(path, test, row):
    """Raw reactions at identical motion phases, with work on site changes tagged."""
    s = section(test.config()["section"])
    x, digest = history(path, test.steps, s.dt)
    if digest != row["history_sha256"]:
        raise ValueError("the force history changed during the phase audit")
    n = test.period
    f = 0.5 * s.rho_kg_m3 * s.speed_m_s**2 * CHORD * s.dx
    load = np.column_stack([x["lift_N"][-3 * n :] / f, x["moment_Nm"][-3 * n :] / (f * CHORD)])
    if test.method == "sharp":
        change = (x["covered"] + x["uncovered"])[-3 * n :] > 0
        w = x["ib_body_J"][-3 * n :] / (3 * np.pi * f * CHORD * test.amplitude**2)
        close(change.sum(), row["steps_with_switch"], "steps changing type")
        close(w.sum(), row["work"], "sharp work over three periods")
        row.update(
            work_on_switch_steps=w[change].sum(),
            work_on_regular_steps=w[~change].sum(),
            absolute_work_fraction_on_switch_steps=abs(w[change]).sum() / abs(w).sum(),
        )
        if row["group"] in ("below", "above") and not change.any():
            row["posthoc_geometry"] = tangent_audit(s, x, n, w)
    return load.reshape(3, n, 2).mean(axis=0)


def half_cycle_defect(plus, minus):
    """Reflection of a periodic response at the opposite sign of body height."""
    plus, minus = np.asarray(plus), np.asarray(minus)
    if (
        plus.shape != minus.shape
        or plus.ndim != 2
        or plus.shape[1] != 2
        or not len(plus)
        or len(plus) % 2
    ):
        raise ValueError("expected two matching even periods of lift and moment")
    # Pitch moment is an axial component along y. Reflection across z=0
    # reverses its sign, just as it does the vertical force.
    residual = plus + np.roll(minus, len(plus) // 2, axis=0)
    return np.sqrt(np.mean(residual**2, axis=0))


def mirrors(pairs, groups):
    rows = []
    for (group, method, i), wave in pairs.items():
        if i <= 0:
            continue
        box = groups[group][method]
        defect = half_cycle_defect(wave, pairs[group, method, -i])
        rows.append(
            dict(
                group=group,
                method=method,
                abs_offset=i / 16,
                CL_rms=defect[0],
                CM_rms=defect[1],
                work_difference=box[i]["work"] - box[-i]["work"],
            )
        )
    return rows


def comparison(rows):
    result = {method: summarize(cases) for method, cases in rows.items()}
    comparisons = {}
    for left, right in (("roma", "sharp"), ("bao5", "sharp"), ("roma", "bao5")):
        if left in rows and right in rows:
            delta = spread({k: rows[left][k]["work"] - rows[right][k]["work"] for k in POSITIONS})
            delta["temporal_screen"] = temporal_screen(rows[left], rows[right])
            comparisons[left + "_minus_" + right] = delta
    return dict(methods=result, paired_difference=comparisons)


def replay_parity(fitted, orbits, archive):
    """Report parity of separately rerun centers, never substitute their records."""
    replay = read_json(archive)
    if replay["orbits_sha256"] != sha256(orbits):
        raise ValueError("the replay used a different orbit archive")
    previous = {x["section"]: x["record"] for x in replay["records"] if x["orbit"] == "diffuse"}
    return {
        method: dict(
            work_change=records[0]["work"] - previous[method]["work"],
            same_history=records[0]["history_sha256"] == previous[method]["history_sha256"],
            same_samples=records[0]["samples_sha256"] == previous[method]["samples_sha256"],
        )
        for method, records in fitted.items()
    }


def audit(path, orbits, bracket=None, replay=None):
    sources, groups, records, waves = {}, {}, [], {}
    for name, (group, i, test) in matrix(orbits, bracket).items():
        with carrier(test):
            report, gain, _, _ = column(path / name, test, sources)
        r = complex(test.heave_sine, test.heave_cosine)
        heave = -0.5 * (np.conj(r) * gain[0]).imag
        pitch = gain[1].imag
        close(heave + pitch, report["work"], "plunge and pitch contributions")
        row = dict(
            group=group,
            index=i,
            height_cells=i / 16,
            method=test.method,
            amplitude_rad=test.amplitude,
            plunge_work=heave,
            pitch_work=pitch,
            gain=report["gain"],
        )
        for key in (
            "name",
            "history_sha256",
            "samples_sha256",
            "work",
            "direct_wall_work",
            "cycle_work",
            "half_step_work",
            "switched_sites",
            "steps_with_switch",
            "fallback_links",
            "mean_slip_m_s",
            "mean_CD",
            "residual_fraction",
            "residual_spectrum",
            "peak_provisional_mass_error_kg",
            "sampled",
        ):
            if key in report:
                row[key] = report[key]
        if "switched_sites" in row:
            row["changes_per_cycle"] = row["switched_sites"] / 3
        waves[group, test.method, i] = phase_loads(path / name, test, row)
        records.append(row)
        groups.setdefault(group, {}).setdefault(test.method, {})[i] = row
    if bracket is not None:
        # Centered first-crossing controls come from the original experiment.
        # Only the eight offsets enter the spatial rule on the current build.
        centered = read_json(bracket)["cases"]
        for group in ("below", "above"):
            groups[group]["sharp"][0] = centered[group]["record"]
    summaries = {label: comparison(rows) for label, rows in groups.items()}
    result = dict(
        orbits_sha256=sha256(orbits),
        audit_sha256=sha256(__file__),
        sources=sources,
        midpoints=[i / 16 for i in POSITIONS[1:]],
        split_absolute_numerators=SPLIT,
        summary=summaries,
        mirror_defects=mirrors(waves, groups),
        records=records,
    )
    if replay is not None:
        result["replay_sha256"] = sha256(replay)
        result["fitted_center_parity"] = replay_parity(groups["fitted"], orbits, replay)
    if bracket is not None:
        result["bracket_sha256"] = sha256(bracket)
        result["center_references"] = {
            group: dict(work=v["record"]["work"], history_sha256=v["record"]["history_sha256"])
            for group, v in centered.items()
        }
        result["bracket_difference"] = spread(
            {
                k: groups["above"]["sharp"][k]["work"] - groups["below"]["sharp"][k]["work"]
                for k in POSITIONS
            }
        )
        result["bracket_difference"]["temporal_screen"] = temporal_screen(
            groups["above"]["sharp"], groups["below"]["sharp"]
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--run", help="run exactly one of the named controls")
    choice.add_argument("--audit", type=Path, help="require all expected records under this folder")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--orbits",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/studies/harmonic-orbits.json",
    )
    p.add_argument("--bracket", type=Path, help="also include the sharp crossing controls")
    p.add_argument(
        "--replay",
        type=Path,
        help="check the three repeated centered cases against the original audit",
    )
    p.add_argument("--figure", type=Path, help="save the registration plot when auditing")
    args = p.parse_args()
    if (args.run or args.audit) and not args.out:
        p.error("--out is required to run or audit cases")
    if (args.figure or args.replay) and not args.audit:
        p.error("--figure and --replay are available when auditing")
    if args.audit:
        result = audit(args.audit, args.orbits, args.bracket, args.replay)
        save_json(args.out, result)
        if args.figure:
            from tools.harmonic_registration_plot import figure

            figure(result, args.figure)
        return
    cases = matrix(args.orbits, args.bracket)
    if args.run is None:
        print("\n".join(cases))
        return
    if args.run not in cases:
        p.error("unknown case")
    test = cases[args.run][2]
    with carrier(test):
        print(run(test, args.out / args.run))


if __name__ == "__main__":
    main()
