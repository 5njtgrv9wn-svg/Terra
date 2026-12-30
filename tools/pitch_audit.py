"""Independent postprocessing for the *forced* finite-wing pitch benchmark.

    python tools/pitch_audit.py runs/pitch-sharp-u{2,6}-16 --out audit.json --plot pitch.png

Use --paper PATH.pdf for a second, conditional comparison via the raster
traces in arXiv:2610.02402v1 (requires pypdf and Pillow). With no run
arguments this writes only the reference metrics. Reuse that JSON with
--traces instead of the PDF. No solver imports and no network access.
Velocity scale U, chord c, time in c/U, positive nose up.

For prescribed theta = A sin(psi) the rate is A*w cos(psi). Thus only
the in-phase cosine coefficient B of the *moment* can transfer net energy,
P = B*A*w/2. The phase angle here is unsigned, between the two fundamental
harmonics, independent of the mean, higher harmonics and time origin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PAPER = "https://arxiv.org/pdf/2610.02402v1"
PAPER_SHA256 = "5612ee347a3720ac46f916bf7c2f4a9428103ae2ab72a5152a051f09c8d48eab"
# Parvathgari, Sahu & Nair, sections 2.1, 3.2 and 3.4.
TEXT = {
    "source": PAPER,
    "U_star": [2, 4, 4.25, 4.5, 6, 10],
    "power": [-0.0007, -0.0003, 0.0, 0.0000962, 0.0011, 0.0006],
    "phase_gap_deg": [94, None, 90, None, 58, None],
    "note": "Approximate phase values. U*=4.25 is described as near neutral.",
    "CL_U6": [0.3287, 0.3373],
    "free_amplitude_deg": 28,
}


def harmonics(moment, rate):
    """Inputs are (cos, sin) coefficient pairs in any common phase convention."""
    m, r = np.asarray(moment), np.asarray(rate)
    mag, speed = np.linalg.norm(m), np.linalg.norm(r)
    dot = m @ r
    cross = m[1] * r[0] - m[0] * r[1]
    return {
        "CM_amplitude": mag,
        "rate_amplitude": speed,
        "phase_gap_deg": np.degrees(np.arctan2(abs(cross), dot)) if mag * speed else None,
        "power": dot / 2,
    }


def _clip(t, y, start, end):
    """Retain all native samples within the exact cycle and clip the end segments."""
    i, j = np.searchsorted(t, [start, end])
    if t[0] > start + 1e-10 or t[-1] < end - 1e-10:
        raise ValueError("incomplete pitch period")
    i += int(t[i] == start)
    x = np.r_[start, t[i:j], end]
    return x, np.array([np.interp(x, t, row) for row in y])


def cycle(t, loads, start, period, amplitude):
    """First harmonic from piecewise linear CM, raw CM, CL, CD and pivot shift.

    Integrate on the native nonuniform interval widths with two-point
    Gauss quadrature. Cross-check mean power with direct work around
    the closed angle loop, using endpoint moments and increments in rad.
    """
    x, values = _clip(t, loads, start, start + period)
    dt = np.diff(x)
    g = np.array([-1, 1])[:, None] / np.sqrt(3)
    omega = 2 * np.pi / period
    psi = (x - start) * omega
    angles = psi[:-1] + omega * dt * (1 + g) / 2
    midpoint = (values[:, 1:] + values[:, :-1]) / 2
    halves = np.diff(values, axis=1) / 2
    mean = midpoint @ dt / period
    fields = midpoint[:, None] + halves[:, None] * g
    weights = fields * dt / period
    cosine = (weights * np.cos(angles)).sum(axis=(1, 2))
    sine = (weights * np.sin(angles)).sum(axis=(1, 2))
    speed = amplitude * omega
    work = midpoint @ np.diff(amplitude * np.sin(psi)) / period
    return {
        "start_chords": start,
        **harmonics([cosine[0], sine[0]], [speed, 0]),
        "CM_cos": cosine[0],
        "CM_sin": sine[0],
        "mean_CM": mean[0],
        "mean_CL": mean[2],
        "mean_CD": mean[3],
        "loop_power": work[0],
        "raw_loop_power": work[1],
        "raw_power": cosine[1] * speed / 2,
        "trimmed_midpoint_delta_power": cosine[4] * speed / 2,
    }


def transition_sensitivity(t, cm, event, late, rate):
    """Local sampling diagnostic only. Never use the interpolant in reported power.

    Bound the scope of the test to reported wall transitions by interpolating
    only those samples between adjacent non-event moments. Use the same
    arithmetic mean at native late instants for both variants, which can
    differ slightly from the clipped period integrals. This cannot undo
    subsequent flow feedback or persistent wall bias.
    """
    jump = abs(np.diff(cm, prepend=0))
    samples = t[late & event]
    valid = t[~event]
    alternative = None
    if len(valid) and (not len(samples) or (samples[0] >= valid[0] and samples[-1] <= valid[-1])):
        comparison = np.interp(t[late], valid, cm[~event])
        alternative = np.mean(rate * comparison)
    return {
        "late_transition_steps": int(len(samples)),
        "max_late_abs_delta_CM": np.max(jump[late]),
        "max_late_abs_delta_CM_at_transition": np.max(jump[late & event], initial=0.0),
        "native_sample_power": np.mean(rate * cm[late]),
        "native_sample_power_interpolating_transitions_only": alternative,
    }


def _snapshots(directory, a, meta, axis, chord, alpha, dynamic_pressure, start, end):
    """Compare dimensional moments from all available saved nodal force fields."""
    with np.load(directory / "fields.npz") as f:
        j = f["step"] - 1
        arm = f["points"] - [axis, 0.0, 0.0]
        current = arm + f["u"]
        torque = np.cross(current, f["force"]).sum(axis=1)[:, 1]
        # Undo the rest incidence to recover actual unrotated chord stations.
        stations = (arm[:, 0] * np.cos(alpha) - arm[:, 2] * np.sin(alpha)) / chord
        midpoint = (stations.min() + stations.max()) / 2
        pressure = f["pressure"].astype(float)
    flow = meta["astra"]
    acoustic_speed = flow["dx"] / (flow["dt"] * np.sqrt(3))
    late = (a["time_chords"][j] >= start - 1e-11) & (a["time_chords"][j] <= end + 1e-11)
    cp = pressure[late] / dynamic_pressure
    # Gauge p = c_s² (rho - rho_infty). A sparse mid-span diagnostic only,
    # no reconstruction of full-volume statistics from the stored planes.
    bulk = flow["rho"] * acoustic_speed**2
    return {
        "frames": len(j),
        "max_torque_error_Nm": np.max(abs(torque - a["torque_Nm"][j])),
        "trimmed_midpoint_minus_pivot_c": midpoint,
        "late_slice_frames": int(late.sum()),
        "all_slice_peak_abs_drho_over_rho": np.max(abs(pressure)) / bulk,
        "late_slice_mean_Cp_inlet": cp[:, 0].mean() if late.any() else None,
        "late_slice_mean_Cp_exit": cp[:, -1].mean() if late.any() else None,
        "late_slice_peak_abs_drho_over_rho": (
            np.max(abs(pressure[late])) / bulk if late.any() else None
        ),
    }


def audit(directory, count=3):
    """Reconstruct pitch, moments and power from SI data, without summary.json."""
    case = json.loads((directory / "case.json").read_text())
    status = json.loads((directory / "status.json").read_text())
    if status["status"] != "complete" or status["samples"] != case["steps"]:
        raise ValueError(f"incomplete prescribed-motion run at {directory}")
    p = case["pitch"]
    if p["mode"] != "forced":
        raise ValueError("power projection requires prescribed sinusoidal pitch")
    meta = json.loads((directory / "metadata.json").read_text())
    a = np.genfromtxt(directory / "history.csv", names=True, delimiter=",", ndmin=1)
    if not np.array_equal(a["step"], np.arange(1, case["steps"] + 1)) or not all(
        np.isfinite(a[k]).all()
        for k in (
            "time_s",
            "time_chords",
            "pitch_deg",
            "omega_rad_s",
            "angular_acceleration_rad_s2",
            "CL",
            "CD",
            "torque_Nm",
            "CM",
            "CM_exterior_estimate",
            "power",
        )
    ):
        raise ValueError("missing step or nonfinite prescribed-motion record")
    chord = case["chord_m"]
    speed = case["speed_m_s"]
    q = 0.5 * case["rho_kg_m3"] * speed**2
    moment_unit = q * chord**2 * case["span_m"]
    tau = a["time_s"] * speed / chord
    dtau = case["lattice_speed"] / case["cells_per_chord"]
    if not np.allclose(tau, dtau * np.arange(1, len(tau) + 1), rtol=1e-11, atol=1e-12):
        raise ValueError("missing samples or inconsistent convective time")
    hold = round(p.get("hold_chords", 12.0) / dtau) * dtau
    period = p.get("reduced_speed", 6.0)
    amp = np.deg2rad(p.get("amplitude_deg", 5.0))
    full = int(np.floor((tau[-1] - hold) / period + 1e-12))
    first = int(np.ceil(p.get("rise_cycles", 1.0)))
    if count < 1 or full - first < count:
        raise ValueError("need enough complete post-ramp periods")
    end = hold + full * period
    start = end - count * period
    late = (tau > start + 1e-11) & (tau <= end + 1e-11)
    alpha = np.deg2rad(case["alpha_deg"])
    axis = p.get("axis_fraction", 0.5) * chord
    fields = _snapshots(directory, a, meta, axis, chord, alpha, q, start, end)
    raw = a["torque_Nm"] / moment_unit
    cm = raw + meta["displaced_inertia_kg_m2"] * a["angular_acceleration_rad_s2"] / moment_unit
    incidence = alpha + np.deg2rad(a["pitch_deg"])
    # Counterfactual change of reference point only, with no trajectory change.
    shift = fields["trimmed_midpoint_minus_pivot_c"] * (
        np.cos(incidence) * a["CL"] + np.sin(incidence) * a["CD"]
    )
    loads = [cm, raw, a["CL"], a["CD"], shift]
    cycles = [cycle(tau, loads, hold + i * period, period, amp) for i in range(first, full)]
    last = cycles[-count:]
    mean = {
        k: np.mean([v[k] for v in last])
        for k in last[0]
        if k not in ("start_chords", "phase_gap_deg")
    }
    # Phase of the aggregate coefficient, not the average of phase angles.
    omega = 2 * np.pi / period
    mean.update(harmonics([mean["CM_cos"], mean["CM_sin"]], [amp * omega, 0]))
    rate = amp * omega * np.cos(omega * (tau[late] - hold))
    check = {
        "max_late_angle_error_rad": np.max(
            abs(amp * np.sin(omega * (tau[late] - hold)) - np.deg2rad(a["pitch_deg"][late]))
        ),
        "max_late_rate_error": np.max(abs(rate - a["omega_rad_s"][late] * chord / speed)),
        "max_late_power_error": np.max(abs(rate * cm[late] - a["power"][late])),
        "max_raw_CM_error": np.max(abs(raw - a["CM"])),
        "max_exterior_CM_error": np.max(abs(cm - a["CM_exterior_estimate"])),
        "last_n_power_range": [min(v["power"] for v in last), max(v["power"] for v in last)],
        "steps_per_cycle": period / dtau,
    }
    if "covered_sites" in a.dtype.names:
        event = (a["covered_sites"] + a["uncovered_sites"]) > 0
        check.update(transition_sensitivity(tau, cm, event, late, rate))
    return {
        "run": directory.name,
        "hashes": {
            k: hashlib.sha256((directory / k).read_bytes()).hexdigest()
            for k in ("case.json", "history.csv", "metadata.json", "fields.npz")
        },
        "U_star": period,
        "cells_per_chord": case["cells_per_chord"],
        "lattice_speed": case["lattice_speed"],
        "clearance": case.get("clearance"),
        "offset_dx": case.get("offset_dx", 0.0),
        "shape": case.get("shape"),
        "wall": case["wall"],
        "marker_kernel": case.get("marker_kernel", "roma") if case["wall"] == "diffuse" else None,
        "acoustic_kc": omega * np.sqrt(3) * case["lattice_speed"],
        "moment_unit_Nm": moment_unit,
        "snapshots": fields,
        "checks": check,
        "post_ramp_cycles": cycles,
        "last_n": count,
        "late_steps": int(late.sum()),
        "late": mean,
    }


def _trace(mask, left, right, margin, top, span, terms):
    """Read one Fig. 3 trace. Ignore the title, frame, ticks and missing dashes."""
    x = np.arange(round(left + margin), round(right - margin))
    y, i = np.nonzero(mask[82:280, x])
    counts = np.bincount(i, minlength=len(x))
    keep = counts > 0
    if keep.sum() < 0.4 * len(x):
        raise ValueError("too few trace columns in Fig. 3")
    centers = np.bincount(i, weights=y + 82, minlength=len(x))[keep] / counts[keep]
    values = top - span * (centers - 42.5) / (301 - 42.5)
    psi = 2 * np.pi * (x[keep] - left) / (right - left)
    # Include a DC term and higher harmonics to avoid leakage through gaps.
    columns = [np.ones_like(psi)]
    for n in range(1, terms + 1):
        columns.extend([np.cos(n * psi), np.sin(n * psi)])
    coefficients = np.linalg.lstsq(np.column_stack(columns), values, rcond=None)[0]
    return coefficients[1:3]


def digitize_paper(path):
    """Estimate the harmonics of the curves *shown*, separate from text statistics.

    Native image coordinates (zero-based) in arXiv:2610.02402v1, pp. 4, 8, 11.
    Do not use a rasterization of the entire page. The sensitivity envelope
    varies threshold, edge exclusion and regression order only. It says
    nothing about physical, simulation or cycle-to-cycle uncertainty.
    """
    from pypdf import PdfReader

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pdf = PdfReader(path)
    fig1 = np.asarray(pdf.pages[3].images[0].image.convert("RGB"), dtype=np.int16)
    fig3 = np.asarray(pdf.pages[7].images[0].image.convert("RGB"), dtype=np.int16)
    fig5 = np.asarray(pdf.pages[10].images[0].image.convert("RGB"))
    if (fig1.shape[:2], fig3.shape[:2], fig5.shape[:2]) != ((484, 1082), (982, 1352), (1073, 1376)):
        raise ValueError("unexpected figure geometry, use arXiv:2610.02402v1")
    # The construction of the actual mesh is specified by the text, not
    # the diagram. Project the red marker onto a line through the visually
    # estimated leading and trailing edge pixels solely to audit the schematic.
    y, x = np.nonzero(fig1[:130, :282, 0] - fig1[:130, :282, 2] > 60)
    nose = np.array([32, 42])
    chord = np.array([258, 104]) - nose
    projection = ((np.array([x.mean(), y.mean()]) - nose) @ chord) / (chord @ chord)
    red, green, blue = np.moveaxis(fig3[:300], 2, 0)
    dark = fig3[:300].max(axis=2)
    panels = []
    for u, left in ((2, 97.5), (4.25, 510.0), (6, 922.0)):
        samples = []
        for cutoff in (100, 65, 140):
            black = dark < cutoff
            cyan = (blue - red > cutoff) & (green - red > 40)
            for margin in (12, 16):
                for order in (4, 3, 5):
                    m = _trace(black, left, left + 338, margin, 0.06, 0.30, order)
                    r = _trace(cyan, left, left + 338, margin, 0.4, 0.8, order)
                    samples.append(harmonics(m, r))
        bounds = {}
        for k in ("phase_gap_deg", "power"):
            y = [s[k] for s in samples]
            bounds[k] = [min(y), max(y)]
        expected = np.deg2rad(5) * 2 * np.pi / u
        if abs(samples[0]["rate_amplitude"] / expected - 1) > 0.02:
            raise ValueError("Fig. 3 pitch rate failed the axis calibration check")
        panels.append({"U_star": u, **samples[0], "extraction_range": bounds})

    # Fig. 5(a), cycles 20–29. Black pixels strictly inside the frame.
    # The outer ink limits include about one extra pixel at each extremum.
    rows = np.nonzero(fig5[55:292, 310:416].max(axis=2) < 100)[0] + 55
    high, low = 45 - 90 * (np.array([rows.min(), rows.max()]) - 43) / (304 - 43)
    return {
        "source": PAPER,
        "sha256": digest,
        "matches_reviewed_pdf": digest == PAPER_SHA256,
        "fig1a_schematic_marker_x_over_c": projection,
        "fig3_abc": panels,
        "fig5a_outer_ink_deg": {
            "max": high,
            "min": low,
            "half_range": (high - low) / 2,
            "midrange": (high + low) / 2,
        },
        "note": "Keep the stated mid-chord pivot. The schematic need not be to scale. "
        "Single displayed cycles, no claim to reproduce the text averaging window. "
        "Extraction ranges vary trace thresholds, margins and fit orders. "
        "Fig. 5(a) includes stroke width. Allow roughly one degree for image reading.",
    }


def plot(rows, paper, path):
    """Separate reported statistics, single-period trace estimates and run means."""
    import matplotlib.pyplot as plt

    def run_label(row):
        name = row["run"].removeprefix("pitch-").removesuffix("-one")
        base = f"{row['cells_per_chord']} / chord"
        if name.startswith(f"sharp-u{row['U_star']:g}-") and "skin" not in name:
            return base + "   sharp"
        return name

    entries = []
    for u in sorted({r["U_star"] for r in rows}):
        if u in TEXT["U_star"]:
            j = TEXT["U_star"].index(u)
            target = {k: TEXT[k][j] for k in ("power", "phase_gap_deg")}
            entries.append((u, "Reported in §3.2", "text", target, []))
        for panel in paper.get("fig3_abc", []):
            if panel["U_star"] == u:
                entries.append((u, "Fig. 3 trace", "trace", panel, []))
        for row in rows:
            if row["U_star"] == u:
                late = row["post_ramp_cycles"][-row["last_n"] :]
                entries.append((u, run_label(row), "Terra", row["late"], late))
    height = 2.2 + len(entries) * 0.47
    fig, axes = plt.subplots(1, 2, figsize=(10.8, height), sharey=True)
    colors = {"text": "#253548", "trace": "#954A12", "Terra": "#00786B"}
    markers = {"text": "D", "trace": "x", "Terra": "o"}
    for ax, key, title, ref, scale in zip(
        axes,
        ("power", "phase_gap_deg"),
        ("Mean power × 1,000", "Moment–rate phase gap (°)"),
        (0, 90),
        (1000, 1),
    ):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.axvline(ref, color="#596678", ls="--", lw=1)
        for j, (u, _label, kind, row, cycles) in enumerate(entries):
            if j and entries[j - 1][0] != u:
                ax.axhline(j - 0.5, color="#CFD6DA", lw=1)
            if row[key] is None:
                continue
            value = scale * row[key]
            if cycles:
                vals = [scale * c[key] for c in cycles if c[key] is not None]
                if vals:
                    ax.plot([min(vals), max(vals)], [j, j], color=colors[kind], lw=2)
            ax.scatter(value, j, color=colors[kind], s=48, marker=markers[kind], zorder=3)
            text = f"{value:+.3f}" if key == "power" else f"{value:.1f}°"
            ax.annotate(
                text,
                (value, j),
                (9, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=colors[kind],
                bbox={"edgecolor": "none", "facecolor": "white", "pad": 0.7},
            )
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + (high - low) * 0.25)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="x", color="#E1E8EB", lw=0.6)
        ax.set_axisbelow(True)
    labels = [f"U* = {u:g}    {label}" for u, label, *_ in entries]
    axes[0].set_yticks(range(len(entries)), labels)
    axes[0].set_ylim(len(entries) - 0.5, -0.5)
    fig.suptitle(
        "Forced pitch of a finite wing", x=0.035, y=0.97, ha="left", fontsize=16, fontweight="bold"
    )
    fig.text(
        0.035,
        0.045,
        f"Terra uses the last {rows[0]['last_n']} full cycles. "
        "Whiskers span those cycles. Dashed lines mark neutral work.   "
        "Source   arXiv:2610.02402v1",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0.02, 0.08, 0.99, 0.91])
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--redraw", type=Path, help="plot a previously checked JSON archive")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--paper", type=Path, help="local arXiv:2610.02402v1 PDF")
    source.add_argument("--traces", type=Path, help="previous --paper JSON output")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.redraw:
        if not args.plot or args.out or args.paper or args.traces or args.runs:
            parser.error("use --redraw with only --plot")
        data = json.loads(args.redraw.read_text())
        if data["reported"] != TEXT or not data.get("runs"):
            parser.error("expected a matching pitch audit archive")
        plot(data["runs"], data["traces"], args.plot)
        return
    if not args.runs and (not args.paper or args.plot):
        parser.error("provide run directories, or --paper alone for reference metrics")
    rows = [audit(path, args.cycles) for path in args.runs]
    paper = digitize_paper(args.paper) if args.paper else {}
    if args.traces:
        paper = json.loads(args.traces.read_text())["traces"]
        if (
            paper.get("source") != PAPER
            or paper.get("sha256") != PAPER_SHA256
            or len(paper.get("fig3_abc", [])) != 3
        ):
            parser.error("expected --paper metrics from the pitch preprint")
    data = {"reported": TEXT, "traces": paper, "runs": rows}
    result = json.dumps(data, indent=2, default=float, allow_nan=False)
    if args.out:
        args.out.write_text(result + "\n")
    else:
        print(result)
    if args.plot:
        plot(rows, paper, args.plot)


if __name__ == "__main__":
    main()
