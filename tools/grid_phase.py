"""Fixed symmetric section at known sub-cell vertical offsets.

This tool generates inputs and audits outputs. It never launches a flow solve.
The independent variable is body height relative to a fixed lattice, in cells.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from itertools import islice
from pathlib import Path

import numpy as np

from terra.fixed import fixed_case
from terra.output import save_json
from tools.grid_phase_modes import support_check
from tools.wing_matrix import variant

LEVELS = (16, 24, 32)
SPEEDS = (6, 9)
WALLS = ("diffuse", "sharp")
HEIGHTS = (0.005, 0.015, 0.030)
HALF_WIDTH = 0.00025
CHORD = 0.08
PIVOT = 0.40
SPAN = 0.16
START, END = 0.24, 0.40


def case(n, speed, wall, height, *, pilot=False):
    """Extract the zero-angle, no-gust section of the spring benchmark."""
    if n not in LEVELS or speed not in SPEEDS or wall not in WALLS:
        raise ValueError("unknown grid, inflow speed or wall")
    if not np.isfinite(height) or abs(height) > 0.5:
        raise ValueError("height must be within half a cell")
    return dict(
        kind="rigid-wing",
        periodic_span=True,
        shape=[12, 1, 4],
        chord_m=CHORD,
        alpha_deg=0.0,
        speed_m_s=speed,
        rho_kg_m3=1.2,
        nu_m2_s=1.5e-5,
        clearance=[1.5, 3.5, 1.0, 1.5],
        cells_per_chord=n,
        lattice_speed=0.06,
        cs=0.16,
        collision="recursive",
        boundary="radiation",
        wall=wall,
        # WingCase adds this number to the lattice origin. A positive body
        # translation is equivalent to moving that origin *down*.
        offset_dx=-height,
        ib_iterations=4,
        threads=1,
        steps=512 if pilot else 400 * n,
        ramp_steps=round(0.040 * speed * n / (0.06 * CHORD)),
        snapshots=3 if pilot else 9,
    )


def section(config):
    return fixed_case({key: value for key, value in config.items() if key != "kind"})


def polygon(n):
    mesh = section(case(n, 6, "sharp", 0.0)).structural_geometry
    vertices = mesh.points[mesh.indices[:, 0, -1]] * (n / CHORD)
    return np.interp(np.arange(1, n), vertices[:, 0], vertices[:, 2])


def contact_lines(n):
    """Exact intersections of the static upper polygon with vertical lattice lines.

    At positive height, a half-thickness just below a half-integer gains a row
    on the upper side. Just above it the lower side loses one. Exclude ties.
    """
    thickness = polygon(n)
    gap = np.floor(thickness) + 0.5 - thickness
    return sorted(
        (abs(float(d)), int(i), int(np.sign(d)))
        for i, d in enumerate(gap, start=1)
        if abs(d) < max(HEIGHTS)
    )


def occupied_sites(n, d):
    # The polygon is trimmed at both ends. No interior sites at x=0 or x=c.
    z = np.arange(3 * n) + 0.5 - 1.5 * n
    return int(np.sum(abs(z[:, None] - d) < polygon(n)))


def matrix(batch):
    """Return deterministic names and full input objects, including reflected pairs."""
    if batch not in ("pilot", "main", "edges"):
        raise ValueError("unknown batch")
    answer = {}
    for n in LEVELS:
        for speed in SPEEDS:
            for wall in WALLS:
                if batch == "pilot":
                    if n == 16 or speed != 9:
                        continue
                    heights = [("pilot", 0.015)]
                elif batch == "main":
                    heights = [("zero", 0.0)]
                    heights += [
                        (f"{tag}{round(d * 1000):03d}", sign * d)
                        for d in HEIGHTS
                        for tag, sign in (("up", 1), ("down", -1))
                    ]
                else:
                    if wall != "sharp":
                        continue
                    heights = [
                        (f"x{i}-{side}-{tag}", sign * (contact + extra))
                        for contact, i, _ in contact_lines(n)
                        for side, extra in (("before", -HALF_WIDTH), ("after", HALF_WIDTH))
                        for tag, sign in (("up", 1), ("down", -1))
                    ]
                for tag, d in heights:
                    name = f"phase-{n}-{speed}-{wall}-{tag}"
                    answer[name] = case(n, speed, wall, d, pilot=batch == "pilot")
    return answer


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual, expected, name):
    if not np.allclose(actual, expected, rtol=1e-10, atol=2e-12):
        raise ValueError(f"inconsistent {name}")


def history(path, count, dt, *, prefix=False):
    """Pin a prefix by digest even when the original run continues writing."""
    with (path / "history.csv").open("rb") as f:
        raw = b"".join(islice(f, count + 1)) if prefix else f.read()
    f = io.BytesIO(raw)
    names = f.readline().decode().strip().split(",")
    v = np.loadtxt(f, delimiter=",", ndmin=2)
    if v.shape != (count, len(names)) or len(set(names)) != len(names) or not np.isfinite(v).all():
        raise ValueError(f"invalid or incomplete samples in {path.name}")
    x = dict(zip(names, v.T))
    close(x["step"], np.arange(1, count + 1), "step indices")
    close(x["time_s"], x["step"] * dt, "time axis")
    return x, hashlib.sha256(raw).hexdigest()


def fixed_record(path, cfg, sources):
    """Check an individual production run before taking any means."""
    c = section(cfg)
    status = read_json(path / "status.json")
    if status["status"] != "complete" or status["samples"] != c.steps:
        raise ValueError(f"incomplete fixed control {path.name}")
    if read_json(path / "case.json") != cfg:
        raise ValueError(f"input mismatch in {path.name}")
    md = read_json(path / "metadata.json")
    for k in ("source_sha256", "astra_sha256"):
        if not md[k] or sources.setdefault(k, md[k]) != md[k]:
            raise ValueError(f"inconsistent fixed solver source or binary in {path.name}")
    if not md["periodic_span"] or md["astra"] != json.loads(json.dumps(c.flow_options)):
        raise ValueError(f"incorrect periodic section in {path.name}")
    close(md["reference_area_m2"], CHORD * c.dx, "reference area")
    x, digest = history(path, c.steps, c.dt)
    close(x["time_chords"], x["time_s"] * c.speed_m_s / CHORD, "chord times")
    close(x["gust_m_s"], 0, "zero gust")
    close(x["inlet_m_s"][c.ramp_steps :], c.speed_m_s, "constant post-ramp speed")
    scale = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * CHORD * c.dx
    close(x["lift_N"] / scale, x["CL"], "lift in N")
    close(x["drag_N"] / scale, x["CD"], "drag in N")
    ea = x["CM"] + (PIVOT - 0.25) * x["CL"]
    with np.load(path / "fields.npz", allow_pickle=False) as d:
        ids = d["step"] - 1
        close(ids, np.linspace(1, c.steps, c.snapshots, dtype=int) - 1, "frame times")
        points, loads = d["points"], d["force"]
        close(points, c.structural_geometry.points, "section polygon")
        force = loads.sum(axis=1)
        moment = np.cross(points - [PIVOT * CHORD, 0, 0], loads).sum(axis=1)
        close(force[:, 2] / scale, x["CL"][ids], "nodal lift")
        close(force[:, 0] / scale, x["CD"][ids], "nodal drag")
        close(moment[:, 1] / (scale * CHORD), ea[ids], "nodal elastic-axis moment")
    sites = None
    if c.wall == "sharp":
        sites = occupied_sites(c.cells_per_chord, -c.offset_dx)
        close(x["solid_sites"], sites, "independent occupancy")
        for key in ("covered_sites", "uncovered_sites"):
            close(x[key], 0, "stationary surface")
    last = c.steps // 4
    summary = read_json(path / "summary.json")
    for key in ("CL", "CD", "CM"):
        close(x[key][-last:].mean(), summary["mean_" + key], "final quarter mean")
    values = np.array([x["CL"], ea, x["CD"]])
    return dict(
        mean=values[:, -last:].mean(axis=1),
        std=values[:, -last:].std(axis=1),
        prior=values[:, -2 * last : -last].mean(axis=1),
        sites=sites,
        digest=digest,
        max_mach=summary["max_lattice_mach"],
        max_density_departure=summary["peak_density_departure"],
    )


def pair(d, plus, minus):
    """Compare the same quantities at equal and opposite body heights."""
    if plus["sites"] != minus["sites"]:
        raise ValueError("reflected sections have different occupancy")
    parity = np.array([-1.0, -1.0, 1.0])  # lift, EA moment, drag
    avg = (plus["mean"] + parity * minus["mean"]) / 2
    prev = (plus["prior"] + parity * minus["prior"]) / 2
    return dict(
        d=d,
        CL=avg[0],
        CM_ea=avg[1],
        CD=avg[2],
        drift_CL=avg[0] - prev[0],
        drift_CM_ea=avg[1] - prev[1],
        std_CL=max(plus["std"][0], minus["std"][0]),
        std_CM_ea=max(plus["std"][1], minus["std"][1]),
        mirror_defect=np.max(abs(plus["mean"] - parity * minus["mean"])),
        solid_sites=plus["sites"],
    )


def crossings(n, pairs):
    """Changes over tightly spaced pairs that straddle each geometric crossing."""
    events = []
    for d, i, sign in contact_lines(n):
        left, right = pairs[d - HALF_WIDTH], pairs[d + HALF_WIDTH]
        if right["solid_sites"] - left["solid_sites"] != sign:
            raise ValueError("expected a single prescribed row change")
        event = dict(x_index=i, d=d, change_sites=sign)
        for label in ("CL", "CM_ea"):
            jump = right[label] - left[label]
            event["change_" + label] = jump
            event["prior_change_" + label] = jump - (
                right["drift_" + label] - left["drift_" + label]
            )
        event["change_CM_quarter"] = event["change_CM_ea"] - (PIVOT - 0.25) * event["change_CL"]
        events.append(event)
    return events


def sensitivity(h, angle, energy, dt, dx, force_scale):
    """Return rates per unit static secant on a prescribed measured trajectory.

    h points down, angle is nose up and in radians, energy is mechanical J.
    The lift contribution is exactly the difference of endpoint potentials.
    """
    d = -h / dx
    denominator = dt * np.sum(energy[1:] + energy[:-1])
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("require positive window energy")
    weight = 0.5 * (d[1:] + d[:-1]) * (force_scale / denominator)
    g_h = -weight @ np.diff(h)
    g_pitch = CHORD * (weight @ np.diff(angle))
    close(g_h, 0.5 * force_scale / dx * (h[-1] ** 2 - h[0] ** 2) / denominator, "heave work")
    # Split -h d(theta) into antisymmetric work and an exact endpoint term.
    factor = 0.5 * force_scale * CHORD / (dx * denominator)
    loop = factor * np.sum(angle[:-1] * h[1:] - h[:-1] * angle[1:])
    close(g_pitch, loop - factor * (h[-1] * angle[-1] - h[0] * angle[0]), "pitch work split")
    return dict(
        measured_energy_rate_per_s=(energy[-1] - energy[0]) / denominator,
        heave_cells_max=np.max(abs(d)),
        fraction_outside_inner_pair=np.mean(abs(d[1:]) > min(HEIGHTS)),
        fraction_outside_all_pairs=np.mean(abs(d[1:]) > max(HEIGHTS)),
        lift_factor=g_h,
        moment_factor=g_pitch,
        antisymmetric_factor=loop,
        B_Js=denominator,
    )


def occupancy_check(n, h, angle, occupied):
    """Row counts from root motion only, ignoring elasticity and rotation in x."""
    actual = occupied / (2 * n)
    baseline = occupied_sites(n, 0.0)
    predicted = np.zeros_like(h)
    for i, half in enumerate(polygon(n), start=1):
        up = -h * (n / CHORD) - (i - n * PIVOT) * angle
        predicted += np.floor(half + up + 0.5) + np.floor(half - up + 0.5)
    return dict(
        fraction_with_changed_occupancy=np.mean(actual != baseline),
        mean_change_rows=np.mean(abs(actual - baseline)),
        mean_error_rows=np.mean(abs(actual - predicted)),
    )


def moving_record(root, n, speed, wall, pairs):
    """Use the same early post-gust interval, whether a later step exists or not."""
    sharp = wall == "sharp"
    suffix = "-one" if sharp or n == 32 else ""
    name = ("sharp-" if sharp else "") + f"rec-rad-spring-{speed}-{n}{suffix}"
    path = root / name
    template = read_json(Path(__file__).resolve().parents[1] / "cases/wing-springs.json")
    expected = variant(template, n=n, speed=speed, threads=1 if suffix else 5)
    if sharp:
        expected.update(wall="sharp", displaced_mass=False)
    if read_json(path / "case.json") != expected:
        raise ValueError(f"unexpected moving benchmark in {name}")
    md = read_json(path / "metadata.json")
    dx = CHORD / n
    dt = dx * expected["lattice_speed"] / speed
    count, start = round(END / dt), round(START / dt)
    if read_json(path / "status.json")["samples"] < count:
        raise ValueError(f"missing post-gust window in {name}")
    x, digest = history(path, count, dt, prefix=True)
    if np.max(x["ratio"]) > 1:
        raise ValueError(f"unconverged coupling in {name}")
    y = {k: v[start - 1 :] for k, v in x.items()}
    close(y["gust_m_s"], 0, "release window gust")
    close(y["inlet_m_s"], speed, "release window inflow")
    force_scale = 0.5 * expected["rho_kg_m3"] * speed**2 * CHORD * SPAN
    close(y["lift_N"] / force_scale, y["CL"], "3-D lift in N")
    close(-y["generalized_plunge_J"], y["lift_N"] * (CHORD / 2), "plunge sign")
    h = y["plunge_m"]
    angle = np.deg2rad(y["pitch_deg"])
    moment = y["generalized_pitch_Nm"]
    close(
        y["pitch_work_J"][1:],
        0.5 * (moment[1:] + moment[:-1]) * np.diff(angle),
        "positive nose-up pitch work",
    )
    energy = y["elastic_J"] + y["kinetic_J"]
    record = sensitivity(h, angle, energy, dt, dx, force_scale)
    close(
        np.diff(energy) / energy.max(),
        (y["work_J"][1:] - y["damping_J"][1:]) / energy.max(),
        "mechanical energy balance",
    )
    mount = expected["mount"]
    mass = mount["mass_ratio"] * np.pi * expected["rho_kg_m3"] * (CHORD / 2) ** 2 * SPAN
    stiffness = mass * (2 * np.pi * mount["plunge_Hz"]) ** 2
    nearest = pairs[min(HEIGHTS)]
    kl, km = (nearest[k] / nearest["d"] for k in ("CL", "CM_ea"))
    km_prev = km - nearest["drift_CM_ea"] / nearest["d"]
    secants = [pairs[d]["CM_ea"] / d for d in HEIGHTS]
    record.update(
        name=name,
        history_prefix_sha256=digest,
        source_binary_sha256=md["astra_sha256"]["build/libastra_les.so"],
        steps_in_prefix=count,
        CL_rms=np.mean(y["CL"][1:] ** 2) ** 0.5,
        CM_ea_rms=np.mean((moment[1:] / (force_scale * CHORD)) ** 2) ** 0.5,
        plunge_stiffness_fraction=-force_scale * kl / (dx * stiffness),
        lift_rate_per_s=record["lift_factor"] * kl,
        moment_rate_per_s=record["moment_factor"] * km,
        previous_window_moment_rate_per_s=record["moment_factor"] * km_prev,
        spread_moment_rate_per_s=sorted(record["moment_factor"] * k for k in secants),
        antisymmetric_rate_per_s=record["antisymmetric_factor"] * km,
        dry_support=support_check(path, expected, md, nearest, force_scale / dx),
    )
    if sharp:
        record["root_motion_prediction"] = occupancy_check(
            n, h[1:], angle[1:], y["solid_sites"][1:]
        )
    return record


def audit(root, moving):
    """Require complete fixed pairs and one unchanged source and binary."""
    sources, results, digests = {}, {}, {}
    max_mach, max_density = 0, 0
    for name, cfg in {**matrix("main"), **matrix("edges")}.items():
        row = fixed_record(root / name, cfg, sources)
        k = cfg["cells_per_chord"], cfg["speed_m_s"], cfg["wall"]
        results.setdefault(k, {})[-cfg["offset_dx"]] = row
        digests[name] = row["digest"]
        max_mach = max(max_mach, row["max_mach"])
        max_density = max(max_density, row["max_density_departure"])
    groups = []
    for (n, speed, wall), rows in results.items():
        pairs = {d: pair(d, rows[d], rows[-d]) for d in sorted(rows) if d > 0}
        group = dict(
            n=n,
            speed=speed,
            wall=wall,
            zero=dict(zip(("CL", "CM_ea", "CD"), rows[0]["mean"])),
            pairs=list(pairs.values()),
            events=crossings(n, pairs) if wall == "sharp" else [],
        )
        # The 6 m/s, 32/c pair was not available when this comparison was designed.
        if moving and (n, speed) != (32, 6):
            group["moving"] = moving_record(moving, n, speed, wall, pairs)
        groups.append(group)
    return dict(
        cases=len(digests),
        fixed_windows_chords=[[12, 18], [18, 24]],
        moving_window_s=[START, END],
        height_definition="upward section shift / dx = -offset_dx",
        pivot_chord=PIVOT,
        max_sampled_lattice_mach=max_mach,
        max_sampled_density_departure=max_density,
        groups=groups,
        fixed_sources=sources,
        fixed_history_sha256=digests,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("inputs", help="write JSON inputs to a new directory")
    inputs.add_argument("--out", required=True, type=Path)
    inputs.add_argument("--batch", choices=("pilot", "main", "edges"), default="main")
    report = commands.add_parser("audit", help="check all 116 fixed controls and write a report")
    report.add_argument("--runs", required=True, type=Path)
    report.add_argument("--moving", type=Path, help="optional root with free response histories")
    report.add_argument("--out", required=True, type=Path)
    report.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.command == "inputs":
        runs = matrix(args.batch)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, cfg in runs.items():
            save_json(args.out / (name + ".json"), cfg)
        print(f"Wrote {len(runs)} {args.batch} inputs to {args.out}")
    else:
        data = audit(args.runs, args.moving)
        save_json(args.out, data)
        if args.plot:
            from tools.grid_phase_plot import draw

            draw(data, args.plot)


if __name__ == "__main__":
    main()
