"""Recompute both Pandi–Mittal comparisons from completed rigid-wing runs.

    python tools/rigid_audit.py --runs runs --out docs --update

The default writes JSON and PNG into runs/rigid-audit. Pass --update only
when --out points to the directory containing section.md and rigid.md.
The analysis has no solver dependency. It never starts a flow calculation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

PAPER = "https://doi.org/10.1017/jfm.2023.80"
# J. Fluid Mech. 958 (2023) A10, Tables 1 and 4. The finite wing is steady.
REF = {
    "section": {
        "table": 1,
        "fine": [0.6470, 0.2443, 0.0952, 0.0134],
        "other": [0.6447, 0.2427, 0.0943, 0.0135],
    },
    "rigid": {"table": 4, "fine": [0.153, 0.123], "other": [0.154, 0.122]},
}
METRICS = ["CL", "CD", "rms_CL", "rms_CD"]
BASE_BOX = [2.5, 5.5, 1.75, 2.5]
LARGE = {"section": [4.5, 10.5, 1.75, 5.0], "rigid": [4.5, 14.5, 3.0, 5.0]}
TALL = [2.5, 5.5, 1.75, 5.0]
STRETCHED = [4.5, 10.5, 1.75, 2.5]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(root, study):
    """Ignore pilots and unfinished runs. Keep every matching production control."""
    for path in sorted(root.iterdir()):
        if path.name.startswith("pilot-") or not (path / "case.json").is_file():
            continue
        token = "section" if study == "section" else "fixed-re1000"
        if not re.search(rf"(?:^|-){token}(?:-|$)", path.name):
            continue
        c = _json(path / "case.json")
        if c.get("kind") != "rigid-wing" or c["alpha_deg"] != (14 if study == "section" else 5):
            continue
        status = path / "status.json"
        if status.is_file() and _json(status)["status"] == "complete":
            yield path


# Three historical controls changed the mass correction without changing
# case inputs. A directory name is insufficient to identify their solver.
MASS_CONTROLS = {
    (
        "69f95114b1a68aad8265c789e0a846b60748732d85465858869b02879526f76b",
        "6c1ce97cf659d743f056f7d9c20841ec197760188439629250dbe710ad31718f",
    ): "band",
    (
        "9f3be264f6981bbf65e28b037ae62723d12ab6e658f3abe14db238085fd8be52",
        "6c1ce97cf659d743f056f7d9c20841ec197760188439629250dbe710ad31718f",
    ): "global",
    (
        "529dd866833c9a0f64b17cebbf37c7d8a29eb5bea88e0712f6717c19061b0f75",
        "f1c90d6a3f550daaf51a966acf92ffedb93eab19bcff582fde54d439d1f627b1",
    ): "local",
}


def mass_control(sources):
    return MASS_CONTROLS.get((sources.get("surface.h"), sources.get("flow.cpp")))


def method(c, study, sources=None):
    """Build control labels from physical inputs, never from the run's nickname."""
    labels = [c.get("wall", "diffuse")]
    control = mass_control(sources or {})
    if control:
        labels.append("mass " + control)
    if "surface_scheme" in c:
        labels.append(c["surface_scheme"])
    if c.get("fine_box") is not None:
        labels.append("2:1 " + " to ".join(",".join(map(str, x)) for x in c["fine_box"]))
    if c.get("boundary", "open") != "radiation":
        labels.append(c.get("boundary", "open"))
    if c.get("collision", "regularized") != "recursive":
        labels.append("regularized")
    if c["clearance"] != BASE_BOX:
        sizes = {"large": LARGE[study], "tall": TALL, "stretched": STRETCHED}
        labels.append(
            next(
                (k for k, dims in sizes.items() if dims == c["clearance"]),
                "box " + "/".join(map(str, c["clearance"])),
            )
        )
    if c.get("skin_panels"):
        labels.append(f"skin {c['skin_panels']}")
    if c.get("offset_dx"):
        labels.append(f"offset {c['offset_dx']:g}")
    if c["lattice_speed"] != 0.06:
        labels.append(f"Ulat {c['lattice_speed']:g}")
    if c.get("marker_kernel", "roma") != "roma":
        labels.append(c["marker_kernel"])
    if c["ib_iterations"] != 6 and labels[0] == "diffuse":
        labels.append(f"IB {c['ib_iterations']}")
    if c["shape"] != ([96, 1, 4] if study == "section" else [32, 32, 4]):
        labels.append("panels " + "×".join(map(str, c["shape"])))
    duration = c["steps"] * c["lattice_speed"] / c["cells_per_chord"]
    if duration > (48 if study == "section" else 24) + 1e-8:
        labels.append(f"{duration:g} transits")
    return " ".join(labels)


def validate(c, meta, study):
    """Return chord, speed, reference area and physical step after consistency checks."""
    section = study == "section"
    n = c["cells_per_chord"]
    chord, u = c["chord_m"], c["speed_m_s"]
    span = chord / n if section else c["span_m"]
    a = meta["astra"]
    if any(c.get(k) != a.get(k) for k in ("surface_scheme", "fine_box")):
        raise ValueError("solid boundary or resolution control disagrees with metadata")
    dt = c["lattice_speed"] * chord / (u * n)
    area = span * chord
    duration = dt * c["steps"] * u / chord
    if c["kind"] != "rigid-wing" or bool(c.get("periodic_span")) != section:
        raise ValueError("expected a matching rigid NACA section or finite wing")
    if (
        c["alpha_deg"] != (14 if section else 5)
        or c.get("thickness_ratio", 0.12) != 0.12
        or c["cs"] != 0
        or c.get("gust_amplitude_m_s", 0)
        or c.get("section_only", False)
        or not np.isclose(u * chord / c["nu_m2_s"], 1000)
        or (section and c["shape"][1] != 1)
        or (not section and not np.isclose(span / chord, 2.5))
    ):
        raise ValueError("wrong benchmark geometry or physical parameters")
    if duration < (48 if section else 24) - 1e-9 or c["ramp_steps"] * 4 > c["steps"]:
        raise ValueError("short duration or ramp beyond first quarter")
    up, down, side, height = c["clearance"]
    grid = [
        (up + 1 + down) * n + 1,
        1 if section else (span / chord + 2 * side) * n,
        2 * height * n,
    ]
    grid = np.ceil(np.array(grid) - 1e-10).astype(int)
    origin = [
        -up * chord,
        (span - (grid[1] - 1) * chord / n) / 2,
        (c.get("offset_dx", 0.0) - (grid[2] - 1) / 2) * chord / n,
    ]
    expected = [chord / n, dt, c["nu_m2_s"], c["rho_kg_m3"], area, u, 0, 0, *origin]
    actual = [
        a["dx"],
        a["dt"],
        a["nu"],
        a["rho"],
        meta["reference_area_m2"],
        *a["velocity"],
        *a["origin"],
    ]
    if (
        not np.allclose(actual, expected, rtol=1e-10, atol=1e-14)
        or not np.array_equal(grid, a["shape"])
        or a["cs"] != 0
        or a.get("gust_amplitude", 0)
        or a["ramp_steps"] != c["ramp_steps"]
        or a["boundary"] != c.get("boundary", "open")
        or a.get("collision", "regularized") != c.get("collision", "regularized")
        or a.get("marker_kernel", "roma") != c.get("marker_kernel", "roma")
        or a["ib_iterations"] != c["ib_iterations"]
    ):
        raise ValueError("case and recorded ASTRA settings disagree")
    return chord, u, area, dt


def history(path, c, dt):
    """Read only required columns. history.csv also contains optional diagnostics."""
    cols = [
        "step",
        "time_s",
        "lift_N",
        "drag_N",
        "CL",
        "CD",
        "CM",
        "wake_z_m_s",
        "upstream_z_m_s",
        "upper_p_Pa",
    ]
    sharp = c.get("wall") == "sharp"
    cols.extend(
        ["links", "fallback_links", "volume_m3", "wall_mass_error_kg", "wall_mass_correction_kg"]
        if sharp
        else ["slip_rms_m_s", "slip_max_m_s"]
    )
    with path.open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        x = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in cols], ndmin=2)
    if (
        not np.isfinite(x).all()
        or len(x) != c["steps"]
        or not np.array_equal(x[:, 0], np.arange(1, len(x) + 1))
    ):
        raise ValueError("missing or nonfinite force samples")
    if not np.allclose(x[:, 1], np.arange(1, len(x) + 1) * dt, rtol=1e-10, atol=1e-13):
        raise ValueError("inconsistent physical sampling interval")
    return dict(zip(cols, x.T))


def moments(x):
    """Two-column dimensional force histories after dividing by q*S."""
    return np.r_[x.mean(axis=0), x.std(axis=0)]


def peak(signal):
    """Dominant nonzero bin of a Hann-windowed, linearly detrended signal."""
    t = np.arange(len(signal)) - (len(signal) - 1) / 2
    y = signal - np.mean(signal)
    y -= t * ((t @ y) / (t @ t))
    w = np.hanning(len(y))
    mag = abs(np.fft.rfft(w * y)) * (2 / w.sum())
    i = 1 + np.argmax(mag[1:])
    return int(i) if mag[i] else 0


def cycles(x, d_tau):
    """Secondary window from consecutive rising crossings of the late CL mean.

    Integrate the piecewise-linear interpolant and its square exactly over
    the interval from the first to the last crossing. Do not treat cycles
    as independent trials. Keep the protocol quarter as the primary estimate.
    """
    y = x[:, 0] - x[:, 0].mean()
    j = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if len(j) < 2:
        return {"complete": 0}
    times = j - y[j] / (y[j + 1] - y[j])
    periods = np.diff(times) * d_tau
    start, end = times[0], times[-1]
    edges = np.r_[start, np.arange(j[0] + 1, j[-1] + 1), end]
    f = np.column_stack([np.interp(edges, np.arange(len(v)), v) for v in x.T])
    dt = np.diff(edges) / (end - start)
    a, b = f[:-1], f[1:]
    avg = dt @ ((a + b) / 2)
    a, b = a - avg, b - avg
    variance = dt @ ((a * a + a * b + b * b) / 3)
    return {
        "complete": len(periods),
        "St_crossing": 1 / periods.mean(),
        "period_CV": periods.std() / periods.mean(),
        "whole_cycles_minus_quarter": np.r_[avg, np.sqrt(variance)] - moments(x),
    }


def spectrum(x, old, wake, pressure, dt, time_unit, section):
    """Retain finite record length, inter-window changes and independent wake bin."""
    spacing = time_unit / (len(x) * dt)
    ilift, iwake = peak(x[:, 0]), peak(wake)
    result = {
        "bin_spacing_St": spacing,
        "bin_spacing_Hz": spacing / time_unit,
        "CL_bin": ilift,
        "CL_Hz": ilift * spacing / time_unit,
        "St": ilift * spacing,
        "previous_CL_bin": peak(old[:, 0]),
        "CD_bin": peak(x[:, 1]),
        "wake_bin": iwake,
        "upper_pressure_bin": peak(pressure),
    }
    if section:
        result.update(cycles(x, dt / time_unit))
        result["shared_peak"] = bool(
            result["complete"] >= 2
            and ilift >= 2
            and iwake >= 2
            and abs(ilift - iwake) <= 1
            and abs(result["St_crossing"] / spacing - ilift) <= 1
        )
    return result


def section_upwash(height, coefficient, distance=0.75):
    """Isolated diagnostic for a vertical periodic row of clockwise vortices.

    Pitch and distance are in chords. The uniform term fixes horizontal
    flow at upstream infinity. Never used in force normalization.
    """
    return coefficient * (1 / np.tanh(np.pi * distance / height) - 1) / (4 * height)


def skin_volume(points, triangles):
    """Divergence theorem with field (x/2, 0, z/2) also works without y caps."""
    a, b, c = points[triangles].transpose(1, 0, 2)
    twice_area = np.cross(b - a, c - a)
    if np.any(np.linalg.norm(twice_area, axis=1) == 0):
        raise ValueError("degenerate wall triangle")
    return np.sum(((a + b + c) * twice_area)[:, [0, 2]]) / 12


def skin_checks(f, c, h, span):
    points = f["points"]
    result = {}
    if c.get("skin_panels", 0):
        from scipy.sparse import csr_matrix

        wall, tri = f["wall_points"], f["wall_triangles"]
        weights = tuple(f["wall_map_" + k] for k in ("data", "indices", "indptr"))
        transfer = csr_matrix(weights, shape=(len(wall), len(points)))
        transfer.check_format(full_check=True)
        error = np.max(abs(transfer @ points - wall))
        unity = np.max(abs(transfer @ np.ones(len(points)) - 1))
        if not np.isfinite(error + unity) or error > 1e-10 * c["chord_m"] or unity > 1e-10:
            raise ValueError("wall transfer does not preserve rigid displacements")
        alpha = np.deg2rad(c["alpha_deg"])
        s = (
            np.cos(alpha) * (wall[:, 0] / c["chord_m"] - 0.25)
            - np.sin(alpha) * wall[:, 2] / c["chord_m"]
            + 0.25
        )
        end = np.ptp(wall[tri, 1], axis=1) < 1e-12
        if bool(end.any()) == bool(c.get("periodic_span")) or not np.allclose(
            [s.min(), s.max(), np.ptp(wall[:, 1])], [0, 1, span], rtol=1e-10, atol=1e-12
        ):
            raise ValueError("independent wall endpoints, span or tips disagree")
        result.update(map_position_error_m=error, map_unity_error=unity)
    else:
        wall = points
        tri = f["faces"][:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    volume = skin_volume(wall, tri)
    if volume <= 0 or not np.allclose(h["volume_m3"], volume, rtol=1e-9, atol=1e-18):
        raise ValueError("skin volume differs from sharp wall history")
    result["wall_volume_m3"] = volume
    return result


def check_fields(path, h, c, span, force_unit):
    """Independent nodal sum, current-arm pitching moment and end-face audit."""
    chord = c["chord_m"]
    with np.load(path) as f:
        j = f["step"] - 1
        points, faces, loads = f["points"], f["faces"], f["force"]
        skin = skin_checks(f, c, h, span) if c.get("wall") == "sharp" else {}
    if (
        j.min() < 0
        or j.max() >= c["steps"]
        or not np.all(np.diff(j) > 0)
        or not np.isfinite(loads).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError("invalid nodal force frames")
    arm = points - [chord / 4, 0.0, 0.0]
    alpha = np.deg2rad(c["alpha_deg"])
    stations = (np.cos(alpha) * arm[:, 0] - np.sin(alpha) * arm[:, 2]) / chord + 0.25
    ordinates = (np.sin(alpha) * arm[:, 0] + np.cos(alpha) * arm[:, 2]) / chord
    tips = np.sum(np.ptp(points[faces, 1], axis=1) < 1e-12)
    expected_tips = 0 if c.get("periodic_span") else 2 * c["shape"][0] * c["shape"][2]
    if (
        tips != expected_tips
        or not (0.118 < np.ptp(ordinates) < 0.120)
        or not np.allclose(
            [stations.min(), stations.max(), np.ptp(points[:, 1])],
            [0.0005, 0.997, span],
            rtol=1e-10,
            atol=1e-13,
        )
    ):
        raise ValueError("trimming, incidence, span or tip transfer mismatch")
    raw = np.column_stack([h["drag_N"][j], h["lift_N"][j]])
    force = np.max(abs(loads.sum(axis=1)[:, [0, 2]] - raw))
    moment = np.cross(arm, loads).sum(axis=1)[:, 1]
    cm = np.max(abs(moment / (force_unit * chord) - h["CM"][j]))
    if force / force_unit > 1e-9 or cm > 1e-9:
        raise ValueError("nodal reactions do not match saved loads")
    return {
        **skin,
        "frames": len(j),
        "max_nodal_force_error_N": force,
        "max_nodal_CM_error": cm,
        "tip_quads": int(tips),
        "thickness_over_c": np.ptp(ordinates),
        "nose_cap_over_c": np.ptp(ordinates[np.isclose(stations, stations.min())]),
        "tail_cap_over_c": np.ptp(ordinates[np.isclose(stations, stations.max())]),
    }


def analyze(path, study):
    """Use SI samples as the primary records. Check coefficients and summaries."""
    c = _json(path / "case.json")
    meta, status = _json(path / "metadata.json"), _json(path / "status.json")
    chord, u, area, dt = validate(c, meta, study)
    n = c["cells_per_chord"]
    total = c["steps"]
    if status["status"] != "complete" or status["samples"] != total:
        raise ValueError("incomplete run")
    force_unit = 0.5 * c["rho_kg_m3"] * u * u * area
    h = history(path / "history.csv", c, dt)
    x = np.column_stack((h["lift_N"], h["drag_N"])) / force_unit
    check = check_fields(path / "fields.npz", h, c, area / chord, force_unit)
    check["max_history_error"] = np.max(abs(x - np.column_stack((h["CL"], h["CD"]))))
    start = 3 * total // 4
    old, recent = x[total // 2 : start], x[start:]
    previous, last = moments(old), moments(recent)
    summary = _json(path / "summary.json")
    check["max_summary_error"] = np.max(
        abs(
            np.r_[last, (last - previous)[:2]]
            - [
                summary[k]
                for k in ("mean_CL", "mean_CD", "std_CL", "std_CD", "change_CL", "change_CD")
            ]
        )
    )
    if (
        summary["mean_first_step"] != start + 1
        or max(check["max_history_error"], check["max_summary_error"]) > 1e-9
    ):
        raise ValueError("force normalization or sample window mismatch")
    ref = np.array(REF[study]["fine"])
    error = last[: len(ref)] - ref
    flow = meta["astra"]
    upper = h["upper_p_Pa"][start:]
    st = spectrum(recent, old, h["wake_z_m_s"][start:], upper, dt, chord / u, study == "section")
    if c.get("wall") == "sharp":
        mass_scale = flow["rho"] * area * u * dt
        wall = {
            "links": int(h["links"][-1]),
            "fallback_links": int(h["fallback_links"].max()),
            "skin_panels": c.get("skin_panels", 0),
            "mean_mass_defect_over_throughput": h["wall_mass_error_kg"][start:].mean() / mass_scale,
            "max_mass_residual_over_throughput": np.max(
                abs(h["wall_mass_error_kg"] + h["wall_mass_correction_kg"])
            )
            / mass_scale,
        }
    else:
        wall = {
            "iterations": c["ib_iterations"],
            "kernel": c.get("marker_kernel", "roma"),
            "max_rms_slip_over_U": h["slip_rms_m_s"][start:].max() / u,
            "max_slip_over_U": h["slip_max_m_s"][start:].max() / u,
        }
    alpha = np.deg2rad(c["alpha_deg"])
    cn = last[0] * np.cos(alpha) + last[1] * np.sin(alpha)
    ct = last[1] * np.cos(alpha) - last[0] * np.sin(alpha)
    diagnostics = {
        "mean_normal": cn,
        "mean_chordwise": ct,
        "mean_CM_quarter": h["CM"][start:].mean(),
        "upstream_mean_w_over_U": h["upstream_z_m_s"][start:].mean() / u,
        "upstream_probe_over_c": np.asarray(meta["probe_xyz_m"][0]) / chord,
    }
    if study == "section":
        diagnostics["periodic_row_w_over_U"] = section_upwash(flow["shape"][2] / n, ref[0])
    row = {
        "run": path.name,
        "method": method(c, study, meta["astra_sha256"]),
        "surface_sha256": meta["astra_sha256"].get("surface.h"),
        "flow_sha256": meta["astra_sha256"]["flow.cpp"],
        "n": n,
        "grid": flow["shape"],
        "body": c["shape"],
        "steps": total,
        "transits": total * dt * u / chord,
        "ramp": c["ramp_steps"] * dt * u / chord,
        "offset_dx": c.get("offset_dx", 0),
        "clearance": c["clearance"],
        "boundary": flow["boundary"],
        "collision": flow.get("collision", "regularized"),
        "U_lattice": c["lattice_speed"],
        "Mach": np.sqrt(3) * c["lattice_speed"],
        "tau": 0.5 + 3 * c["nu_m2_s"] * dt / flow["dx"] ** 2,
        "max_Mach_frames": summary["max_lattice_mach"],
        "max_abs_drho_over_rho_frames": summary["peak_density_departure"],
        "late_max_abs_drho_over_rho_upper": np.max(abs(upper))
        * 3
        * (dt / flow["dx"]) ** 2
        / flow["rho"],
        "upper_pressure_std_Pa": upper.std(),
        "wall": wall,
        "diagnostics": diagnostics,
        "last": last,
        "previous": previous,
        "change": last - previous,
        "signed_error": error,
        "percent_error": 100 * error / ref,
        "spectrum": st,
        "checks": check,
        "workers": flow["threads"],
        "elapsed_s": status["elapsed_s"],
        "binary_sha256": next(
            (v for k, v in meta["astra_sha256"].items() if Path(k).stem == "libastra_les"), None
        ),
        "history_sha256": hashlib.sha256((path / "history.csv").read_bytes()).hexdigest(),
    }
    return row, x


def study_data(root, study):
    rows, repeats = [], []
    paths = list(selected(root, study))
    # These earlier development builds used the same static geometry. Only
    # collapse a repeat if every dimensional sample agrees to roundoff.
    for path in paths:
        if (
            path.name.startswith("linkb-rec-rad-")
            and root / path.name.replace("linkb-rec-rad-", "link-") in paths
        ):
            continue
        try:
            row, series = analyze(path, study)
            if path.name.startswith("link-"):
                prior = root / path.name.replace("link-", "linkb-rec-rad-", 1)
                if prior in paths:
                    old, old_series = analyze(prior, study)
                    same = series.shape == old_series.shape and _json(path / "case.json") == _json(
                        prior / "case.json"
                    )
                    if same and np.max(abs(series - old_series)) < 1e-10:
                        repeats.append(
                            {
                                "run": prior.name,
                                "paired_with": path.name,
                                "max_CL_CD_difference": np.max(abs(series - old_series)),
                            }
                        )
                    else:
                        old["method"] += " earlier"
                        rows.append(old)
            rows.append(row)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    if not rows:
        raise ValueError(f"no complete {study} comparisons under {root}")
    previous = {}
    for row in sorted(rows, key=lambda r: r["n"]):
        label = row["method"]
        if label in previous and previous[label]["n"] != row["n"]:
            other = previous[label]
            row["coarser_n"] = other["n"]
            row["minus_coarser"] = row["last"] - other["last"]
        previous[label] = row
    return {
        "study": study,
        "source": PAPER,
        "reference": REF[study],
        "columns": METRICS,
        "error_columns": METRICS[: len(REF[study]["fine"])],
        "windows": "Last and preceding quarters, means and population RMS about the mean",
        "runs": sorted(rows, key=lambda r: (r["method"], r["n"])),
        "paired_repeats": repeats,
    }


def concise(obj):
    """Keep enough precision for the reported diagnostics while limiting file size."""
    if isinstance(obj, dict):
        return {k: concise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [concise(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(f"{obj:.8g}")
    return obj


def plot(data, output):
    """Only like-for-like grids are connected. Rigid-wing RMS has no reference value."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    section = data["study"] == "section"
    ref, rows = data["reference"], data["runs"]
    styles = {
        "sharp": ("Sharp", "#00766B", "o"),
        "sharp large": ("Sharp, larger box", "#3554AF", "s"),
        "diffuse": ("Diffuse", "#BA530F", "^"),
        "diffuse open regularized": ("Diffuse, open, regularized", "#99374B", "X"),
        "diffuse regularized": ("Diffuse, regularized", "#756286", "D"),
    }
    groups = {name: [r for r in rows if r["method"] == name] for name in styles}
    groups = {name: group for name, group in groups.items() if group}
    if not groups:
        raise ValueError("missing base series for grid comparison")
    ticks = sorted({r["n"] for g in groups.values() for r in g})
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10, 6.6))
    fig.subplots_adjust(left=0.091, right=0.975, top=0.79, bottom=0.158, wspace=0.21, hspace=0.35)
    labels = [
        "Mean lift coefficient",
        "Mean drag coefficient",
        "RMS lift fluctuation",
        "RMS drag fluctuation",
    ]
    for k, ax in enumerate(axes.flat):
        ax.set_title(labels[k], loc="left", fontsize=11, fontweight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#E3E8EB", lw=0.7)
        ax.tick_params(length=0, labelsize=9, pad=5)
        ax.set_axisbelow(True)
        ax.set_xticks(ticks)
        if k < len(ref["fine"]):
            fine, other = ref["fine"][k], ref["other"][k]
            ax.axhspan(min(fine, other), max(fine, other), color="#CCD1DA", alpha=0.5)
            ax.axhline(fine, ls="--", color="#384152", lw=1.25)
        for name, group in groups.items():
            _, color, marker = styles[name]
            x = [r["n"] for r in group]
            recent = [r["last"][k] for r in group]
            old = [r["previous"][k] for r in group]
            ax.vlines(x, old, recent, color=color, linewidth=1.1, alpha=0.65)
            ax.scatter(x, old, facecolor="white", edgecolor=color, s=23, marker=marker)
            ax.plot(x, recent, color=color, marker=marker, lw=1.8, markersize=6)
        if k >= len(ref["fine"]) and all(min(r["last"][k], r["previous"][k]) > 0 for r in rows):
            ax.set_yscale("log")
            ax.tick_params(which="minor", length=0)
        ax.margins(x=0.08, y=0.14)
        if k >= 2:
            ax.set_xlabel("Lattice cells per chord", fontsize=9)
    title = (
        "Two-dimensional section at 14°" if section else "Finite wing at 5°  ·  aspect ratio 2.5"
    )
    fig.text(0.05, 0.94, title, fontsize=16, fontweight="bold", color="#192635")
    handles = [
        Line2D([], [], color=styles[k][1], marker=styles[k][2], label=styles[k][0]) for k in groups
    ]
    handles.append(
        Line2D([], [], ls="--", color="#384152", label=f"JFM Table {ref['table']}, fine")
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.919),
        ncol=len(handles) if len(handles) <= 5 else 3,
        frameon=False,
        fontsize=8.8,
        columnspacing=1.5,
    )
    fig.text(
        0.05,
        0.059,
        "NACA 0012    •    Re = 1,000    •    Filled symbols show the final quarter. Open symbols show the preceding quarter.",
        fontsize=9,
    )
    note = "The grey interval spans the two reference meshes."
    if not section:
        note += " The reference wing is steady. Both lower axes are logarithmic."
    fig.text(0.05, 0.03, note, fontsize=9)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def _signed(values):
    return " / ".join(f"{x:+.5f}" for x in values)


def table(data):
    """Keep all prior, control and sensitivity values when later runs are added."""
    section = data["study"] == "section"
    rows = data["runs"]
    lines = [
        "| Wall and control | Cells/c | Mean lift | Mean drag | RMS lift | RMS drag |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        values = []
        for k, v in enumerate(r["last"]):
            pct = f" ({r['percent_error'][k]:+.1f}%)" if k < len(r["percent_error"]) else ""
            values.append(f"{v:.5f}{pct}")
        lines.append(f"| {r['method']} | {r['n']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "### Signed differences",
            "",
            "Each pair gives lift then drag. Grid change subtracts the preceding "
            "coarser grid with the same settings. Window change subtracts the preceding quarter.",
            "",
            "| Wall and control | Cells/c | Mean error | Window change in mean | Grid change in mean |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        mesh = _signed(r["minus_coarser"][:2]) if "minus_coarser" in r else "—"
        lines.append(
            f"| {r['method']} | {r['n']} | {_signed(r['signed_error'][:2])} | "
            f"{_signed(r['change'][:2])} | {mesh} |"
        )
    if section:
        lines.extend(
            [
                "",
                "### Periodic-height diagnostic",
                "",
                "Values are for the sharp wall. The upstream columns compare vertical velocity "
                "at the recorded probe with the ideal row estimate above. Neither column is "
                "used in the coefficient calculation.",
                "",
                "| Control | Cells/c | Height/c | Normal | Chordwise | Upstream w/U | Row estimate |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            if not r["method"].startswith("sharp"):
                continue
            d = r["diagnostics"]
            lines.append(
                f"| {r['method']} | {r['n']} | {r['grid'][2] / r['n']:g} | "
                f"{d['mean_normal']:.5f} | {d['mean_chordwise']:.5f} | "
                f"{d['upstream_mean_w_over_U']:.5f} | {d['periodic_row_w_over_U']:.5f} |"
            )
        lines.extend(
            [
                "",
                "### Shedding and window sensitivity",
                "",
                "Frequencies use the chord. The two bin indices count nominal cycles of "
                "lift and wake velocity in the final quarter. The crossing estimate "
                "uses complete lift periods only. The final column compares the mean "
                "lift over those periods with the full final-quarter result.",
                "",
                "| Wall and control | Cells/c | Lift / wake bins | Lift Hz | Bin St | Whole cycles | Crossing St | Δ mean lift |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            s = r["spectrum"]
            flag = "" if s["shared_peak"] else " (unresolved)"
            f = f"{s['St_crossing']:.4f}" if s["complete"] else "—"
            delta = f"{s['whole_cycles_minus_quarter'][0]:+.5f}" if s["complete"] else "—"
            lines.append(
                f"| {r['method']}{flag} | {r['n']} | {s['CL_bin']} / {s['wake_bin']} | "
                f"{s['CL_Hz']:.2f} | {s['St']:.4f} | {s['complete']} | {f} | {delta} |"
            )
    lines.extend(
        [
            "",
            "### Wall and pressure checks",
            "",
            "For diffuse walls, slip is the maximum over the final quarter of the "
            "marker RMS divided by inlet speed. For sharp walls the column gives "
            "the maximum count of fallback links. The pressure probe is above "
            "quarter chord. The last column estimates the peak local density "
            "departure during the final quarter from gauge pressure.",
            "",
            "| Wall and control | Cells/c | Slip or fallbacks | Probe RMS (Pa) | Peak density change |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        wall = r["wall"]
        slip = (
            f"{wall['max_rms_slip_over_U']:.3%}"
            if "iterations" in wall
            else str(wall["fallback_links"])
        )
        lines.append(
            f"| {r['method']} | {r['n']} | {slip} | {r['upper_pressure_std_Pa']:.3f} | "
            f"{r['late_max_abs_drho_over_rho_upper']:.3%} |"
        )
    checks = [r["checks"] for r in rows]
    force = max(c["max_nodal_force_error_N"] for c in checks)
    cm = max(c["max_nodal_CM_error"] for c in checks)
    err = max(max(c["max_summary_error"], c["max_history_error"]) for c in checks)
    lines.extend(
        [
            "",
            "The maximum difference between the reconstructed coefficients and the saved "
            f"histories or statistics is {err:.2e}. Reintegration of {sum(c['frames'] for c in checks)} "
            f"nodal frames gives maximum discrepancies of {force:.2e} N in lift or drag "
            f"and {cm:.2e} in pitching moment coefficient.",
        ]
    )
    repeats = data["paired_repeats"]
    if repeats:
        error = max(p["max_CL_CD_difference"] for p in repeats)
        lines.extend(
            [
                "",
                f"Across {len(repeats)} paired runs from an earlier sharp-wall build, the maximum "
                f"sample difference in lift or drag coefficient is {error:.2e}. Each pair counts once.",
            ]
        )
    return "\n".join(lines)


def update_doc(path, data):
    begin, end = "<!-- rigid-audit begin -->", "<!-- rigid-audit end -->"
    source = path.read_text(encoding="utf-8")
    if (
        source.count(begin) != 1
        or source.count(end) != 1
        or source.index(end) < source.index(begin)
    ):
        raise ValueError(f"expected one results block in {path}")
    text = source.split(begin)[0] + begin + "\n" + table(data) + "\n" + end + source.split(end)[1]
    path.write_text(text, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--runs", type=Path, default=Path("runs"))
    source.add_argument(
        "--studies", type=Path, help="redraw from existing JSON instead of raw output"
    )
    p.add_argument("--out", type=Path, default=Path("runs/rigid-audit"))
    p.add_argument("--study", choices=(*REF, "both"), default="both")
    p.add_argument(
        "--update", action="store_true", help="refresh tables in existing Markdown files"
    )
    args = p.parse_args()
    for sub in ("studies", "figures"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    for name in REF if args.study == "both" else [args.study]:
        target = args.out / "studies" / f"{name}.json"
        if args.studies:
            data = _json(args.studies / target.name)
            if data["study"] != name or data["reference"] != REF[name]:
                p.error("reference or study mismatch")
        else:
            data = concise(study_data(args.runs, name))
        target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        plot(data, args.out / "figures" / f"{name}.png")
        if args.update:
            update_doc(args.out / f"{name}.md", data)
        print(
            f"{name}: {len(data['runs'])} comparisons, {len(data['paired_repeats'])} paired repeats"
        )


if __name__ == "__main__":
    main()
