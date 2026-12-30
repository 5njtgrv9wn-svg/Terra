"""Independently split aerodynamic work in three finite-wing experiments.

Run python -m tools.work_budget --runs runs --out budget.json --plot budget.png
or give explicit completed run directories. See docs/work-budget.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

COMMON = "step time_s time_chords pitch_deg CL CD CM work_J damping_J kinetic_J elastic_J"
HINGE = (
    "incidence_deg omega_rad_s angular_acceleration_rad_s2 CM_exterior_estimate "
    "torque_Nm power raw_power"
)
MOUNT = (
    "plunge_m lift_N drag_N generalized_pitch_Nm generalized_plunge_J "
    "plunge_work_J pitch_work_J elastic_work_J ib_body_J coupling_power_gap_W gust_m_s"
)
# Base records and the declared change-of-operator, box, step and amplitude controls.
SERIES = (
    [
        f"rec-rad-spring-{u}-{n}"
        for n, speeds in [(16, (4, 6, 7, 8, 9)), (24, (4, 5, 6, 9))]
        for u in speeds
    ]
    + ["rec-rad-spring-9-small-16", "rec-rad-spring-9-tiny-24"]
    + [f"pitch-sharp-u{u}-{n}" for u in (2, 6) for n in (16, 24, 32)]
    + [f"pitch-sharp-{v}-16" for v in ("half-dt", "offset", "large", "u4.5", "u10", "free")]
    + [f"pitch-{k}-u{u}-16" for k in ("roma", "linear") for u in (2, 6)]
)


def check(name, a, b):
    if not np.allclose(a, b, rtol=2e-10, atol=2e-12):
        raise ValueError(f"inconsistent {name} (max difference {np.max(np.abs(a - b)):g})")


def mid(x):
    return 0.5 * (x[1:] + x[:-1])


def integral(x, y, lo, hi):
    """Trapezoidal integral of the piecewise linear samples on exact bounds."""
    if lo < x[0] - 1e-10 or hi > x[-1] + 1e-10 or hi <= lo:
        raise ValueError("requested window is not covered")
    k = (x > lo) & (x < hi)
    t = np.r_[lo, x[k], hi]
    z = np.r_[np.interp(lo, x, y), y[k], np.interp(hi, x, y)]
    return mid(z) @ np.diff(t)


def prescribed(d, p, hold, raw, displaced, lift, drag):
    """Mean generalized power on the final three complete post-rise periods."""
    tau = d["time_chords"]
    dt = tau[1] - tau[0]
    period = p.get("reduced_speed", 6.0)
    w = 2 * np.pi / period
    amp = np.deg2rad(p.get("amplitude_deg", 5.0))
    cycles = int(np.floor((tau[-1] - hold) / period + 1e-10))
    if cycles < 3 + np.ceil(p.get("rise_cycles", 1.0)):
        raise ValueError("need three complete cycles after the rise")
    lo, hi = hold + (cycles - 3) * period, hold + cycles * period
    phase = (tau - hold) * w
    v = amp * w * np.cos(phase)
    late = tau >= lo - 1e-10
    check("prescribed angle", np.deg2rad(d["pitch_deg"][late]), amp * np.sin(phase[late]))
    check("prescribed rate", d["omega_rad_s"][late] * (d["time_s"][0] / tau[0]), v[late])

    def mean(y, a=lo, b=hi):
        return integral(tau, y, a, b) / (b - a)

    cm = raw + displaced
    net = mean(cm * v)
    # A sensitivity to sample phase. Do not retime the stored forces.
    offsets = [mean(cm * amp * w * np.cos(phase + h * dt * w)) - net for h in (-0.5, 0.5)]
    theta = np.deg2rad(d["pitch_deg"])
    clipped = np.r_[lo, tau[(tau > lo) & (tau < hi)], hi]
    loop = mid(np.interp(clipped, tau, cm)) @ np.diff(np.interp(clipped, tau, theta))
    return dict(
        kind="prescribed",
        U_star=period,
        window_chords=[lo, hi],
        lift_arm=mean(lift * v),
        drag_arm=mean(drag * v),
        quarter=mean((raw - lift - drag) * v),
        displaced=mean(displaced * v),
        raw=mean(raw * v),
        net=net,
        per_cycle=[mean(cm * v, lo + j * period, lo + (j + 1) * period) for j in range(3)],
        history_minus_net=mean(d["power"]) - net,
        loop_minus_net=loop / (hi - lo) - net,
        half_step_delta=offsets,
    )


def release(d, index, unit, raw, lift, drag):
    """After release use the realized angle. The hinge logs cumulative work."""
    t = d["time_s"]
    if index < 0 or index >= len(t) - 1:
        raise ValueError("need a retained state at release and a later sample")
    theta = np.deg2rad(d["pitch_deg"][index:])

    def work(moment):
        return unit * (mid(moment[index:]) @ np.diff(theta))

    def change(key):
        return d[key][-1] - d[key][index]

    total = work(raw)
    energy = change("kinetic_J") + change("elastic_J")
    loss = change("damping_J")
    check("hinge work", total, change("work_J"))
    check("hinge energy", total - loss, energy)
    # Independent of the solver's fitted peak times, take the higher angle
    # on either side of each change from positive to negative angular rate.
    rate = d["omega_rad_s"][index:]
    k = np.flatnonzero((rate[:-1] > 0) & (rate[1:] <= 0))
    peaks = k + (theta[k + 1] > theta[k])
    last = peaks[-4:]
    cycles = [
        dict(
            window_s=[t[index + i], t[index + j]],
            half_range_deg=np.rad2deg(np.ptp(theta[i : j + 1])) / 2,
            work_J=unit * (mid(raw[index + i : index + j + 1]) @ np.diff(theta[i : j + 1])),
        )
        for i, j in zip(last, last[1:])
    ]
    halfway = (len(t) + index) // 2
    return dict(
        kind="released",
        window_s=[t[index], t[-1]],
        lift_arm_J=work(lift),
        drag_arm_J=work(drag),
        quarter_J=work(raw - lift - drag),
        work_J=total,
        energy_change_J=energy,
        damping_J=loss,
        closure_J=total - loss - energy,
        late_window_s=[t[halfway], t[-1]],
        late_half_range_deg=np.ptp(d["pitch_deg"][halfway:]) * 0.5,
        complete_cycles=len(peaks) - 1 if len(peaks) else 0,
        last_cycles=cycles,
        last_three_half_range_deg=np.mean([r["half_range_deg"] for r in cycles])
        if len(cycles) == 3
        else None,
    )


def spring_budget(d, c, qsc, after):
    """Post-pulse net and per-coordinate work over twice integrated total energy."""
    t = d["time_s"]
    i = np.searchsorted(t, after - 1e-11)
    if i >= len(t) - 1 or abs(t[i] - after) > (t[1] - t[0]) * 1.001 or np.any(d["gust_m_s"][i:]):
        raise ValueError("need an unforced inlet throughout a covered window")
    dt = np.diff(t[i:])
    energy = (d["elastic_J"] + d["kinetic_J"])[i:]
    scale = 2 * (mid(energy) @ dt)
    if np.min(energy) <= 0:
        raise ValueError("need nonzero structural energy")
    chord = c["chord_m"]
    lift, drag = d["lift_N"], d["drag_N"]
    check("spring CL", d["CL"], lift * chord / qsc)
    check("spring CD", d["CD"], drag * chord / qsc)
    check("plunge force", d["generalized_plunge_J"], -0.5 * chord * lift)
    arm = (c["mount"]["x_ea"] - 0.25) * chord * lift
    torque = d["generalized_pitch_Nm"]
    angle_step = np.diff(np.deg2rad(d["pitch_deg"][i:]))
    plunge = -mid(lift[i:]) * np.diff(d["plunge_m"][i:])
    pitch = mid(torque[i:]) * angle_step

    # A wing row at n carries work for (n-1,n]. The initial row of this
    # window supplies the left endpoint only. No pre-window work enters.
    def increments(name):
        return d[name][i + 1 :]

    check("plunge work", increments("plunge_work_J"), plunge)
    check("pitch work", increments("pitch_work_J"), pitch)
    elastic = increments("elastic_work_J")
    work = increments("work_J")
    check("work split", plunge + pitch + elastic, work)
    loss = increments("damping_J").sum()
    delta = energy[-1] - energy[0]
    check("spring energy", work.sum() - loss, delta)
    gap = dt @ increments("coupling_power_gap_W")
    endpoint = increments("ib_body_J").sum() + gap
    # Counterfactual torque on the displaced axis from the spatial moment.
    # The linear support uses the reference basis for virtual displacement.
    spatial = qsc * d["CM"] + arm + d["plunge_m"] * drag
    return dict(
        window_s=[t[i], t[-1]],
        twice_integrated_energy_Js=scale,
        work_J=work.sum(),
        loss_J=loss,
        energy_change_J=delta,
        closure_J=delta - work.sum() + loss,
        net=delta / scale,
        log_rate=np.log(energy[-1] / energy[0]) / (2 * (t[-1] - t[i])),
        plunge=plunge.sum() / scale,
        pitch=pitch.sum() / scale,
        lift_arm=mid(arm[i:]) @ angle_step / scale,
        quarter=mid((torque - arm)[i:]) @ angle_step / scale,
        elastic=elastic.sum() / scale,
        damping=-loss / scale,
        endpoint_minus_work=(endpoint - work.sum()) / scale,
        coupling_gap=gap / scale,
        spatial_minus_reference=mid((spatial - torque)[i:]) @ angle_step / scale,
    )


def nodal_check(path, c, d, qsc, row):
    """Rebuild SI loads and estimate the quarter-chord work from sparse fields."""
    spring = row["kind"] == "spring"
    with np.load(path, allow_pickle=False) as a:
        idx = a["step"].astype(int) - 1
        if len(idx) == 0 or idx[0] < 0 or idx[-1] >= len(d["step"]) or np.any(np.diff(idx) <= 0):
            raise ValueError("invalid snapshot steps")
        check("snapshot step", a["step"], idx + 1)
        f, p = a["force"], a["points"]
        x = p + a["u"]
        chord = c["chord_m"]
        check("nodal lift", f[:, :, 2].sum(1), d["CL"][idx] * qsc / chord)
        check("nodal drag", f[:, :, 0].sum(1), d["CD"][idx] * qsc / chord)
        if spring:
            # At the clamped root only translation and linear support rotation
            # contribute. Reconstruct pitch rate as the negative slope of v_z.
            root = p[:, 1] == 0
            if not np.any(root) or np.ptp(p[root, 0]) == 0:
                raise ValueError("missing clamped root in snapshots")
            r = p[root, 0] - p[root, 0].mean()
            rate = -(a["v"][:, root, 2] @ r) / (r @ r)
            arm = p[None] - [0.25 * chord, 0, 0]
            full = row["full"]
            xaxis, (lo, hi) = d["time_s"][idx], full["window_s"]
            scale = full["twice_integrated_energy_Js"]
            target = full["quarter"]
            station = p[:, 0] / chord
            pivot = c["mount"]["x_ea"]
            check(
                "nodal generalized pitch",
                np.cross(p - [pivot * chord, 0, 0], f).sum(1)[:, 1],
                d["generalized_pitch_Nm"][idx],
            )
            point = 0.25 * chord
        else:
            pivot = c["pitch"].get("axis_fraction", 0.5)
            point = pivot * chord
            angle = np.deg2rad(d["incidence_deg"][idx])
            a0 = np.deg2rad(c["alpha_deg"])
            station = pivot + ((p[:, 0] - point) * np.cos(a0) - p[:, 2] * np.sin(a0)) / chord
            arm = x - [point, 0, 0]
            arm[:, :, 0] += (pivot - 0.25) * chord * np.cos(angle)[:, None]
            arm[:, :, 2] -= (pivot - 0.25) * chord * np.sin(angle)[:, None]
            rate = d["omega_rad_s"][idx] * chord / c["speed_m_s"]
            xaxis = d["time_chords"][idx]
            if row["kind"] == "prescribed":
                lo, hi = row["window_chords"]
                scale = qsc * (hi - lo)
                target = row["quarter"]
        torque = np.cross(x - [point, 0, 0], f).sum(1)[:, 1]
        check("nodal torque", torque, d["CM"][idx] * qsc)
        if row["kind"] == "released":
            return dict(snapshots=len(idx))
        # Do not interpret a handful of frames as a spatial partition.
        samples = int(((xaxis >= lo - 1e-10) & (xaxis <= hi + 1e-10)).sum())
        if samples < 18:
            return dict(snapshots=len(idx), samples=samples)
        mx = arm[:, :, 2] * f[:, :, 0]
        mz = -arm[:, :, 0] * f[:, :, 2]

        def contribution(m):
            return integral(xaxis, m.sum(1) * rate, lo, hi) / scale

        total = contribution(mx + mz)
        return dict(
            snapshots=len(idx),
            samples=samples,
            quarter=total,
            minus_full_history=total - target,
            from_Fx=contribution(mx),
            from_Fz=contribution(mz),
            by_station=[
                contribution((mx + mz)[:, j == np.clip((4 * station).astype(int), 0, 3)])
                for j in range(4)
            ],
        )


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def wall_balance(d, c, row):
    """Normalize the sharp-wall mass correction on the work interval.

    Balance is per step. A partial end step contributes the covered fraction
    of that step's mass, as distinct from interpolating instantaneous loads.
    """
    t = d["time_s"]
    dt = t[1] - t[0]
    if row["kind"] == "prescribed":
        lo, hi = np.asarray(row["window_chords"]) * c["chord_m"] / c["speed_m_s"]
    else:
        lo, hi = row.get("full", row)["window_s"]
    weight = np.maximum(0, np.minimum(t, hi) - np.maximum(t - dt, lo)) / (hi - lo)
    check("wall balance interval", weight.sum(), 1.0)
    rho, speed, chord = c["rho_kg_m3"], c["speed_m_s"], c["chord_m"]
    mass = rho * speed * chord * c["span_m"] * dt
    error = d["wall_mass_error_kg"]
    corrected = error + d["wall_mass_correction_kg"]
    check("wall correction", corrected / mass, 0.0)
    if np.min(d["volume_m3"]) <= 0:
        raise ValueError("invalid displaced volume")
    return dict(
        before=weight @ error / mass,
        mean_abs_before=weight @ np.abs(error) / mass,
        max_abs_after=np.max(np.abs(corrected[weight > 0])) / mass,
        before_per_chord_vs_displaced=weight
        @ (error / d["volume_m3"])
        * chord
        / (rho * speed * dt),
    )


def analyze(path):
    """Validate an unabridged, completed history against SI case settings."""
    status = json.loads((path / "status.json").read_text())
    if status["status"] != "complete":
        raise ValueError(f"{path} is not complete")
    c = json.loads((path / "case.json").read_text())
    meta = json.loads((path / "metadata.json").read_text())
    spring = c["kind"] == "wing"
    if spring:
        if not c.get("mount") or c.get("support_motion", "linear") != "linear" or c["alpha_deg"]:
            raise ValueError("need a zero-incidence linear spring wing")
        if not c.get("gust_cycles") or c.get("gust_frequency_Hz", 0) <= 0:
            raise ValueError("need a finite inlet pulse")
    elif c["kind"] != "pitch" or c["pitch"]["mode"] not in ("forced", "free"):
        raise ValueError("expected prescribed pitch, a free hinge or a spring wing")
    keys = (COMMON + " " + (MOUNT if spring else HINGE)).split()
    sharp = c.get("wall") == "sharp"
    if sharp:
        keys.extend(["wall_mass_error_kg", "wall_mass_correction_kg", "volume_m3"])
    with (path / "history.csv").open() as f:
        header = f.readline().strip().split(",")
        y = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in keys], ndmin=2)
    if (
        len(y) < 2
        or len(y) != c["steps"]
        or len(y) != status["samples"]
        or not np.isfinite(y).all()
    ):
        raise ValueError("incomplete or non-finite history")
    d = dict(zip(keys, y.T))
    chord, speed, n = c["chord_m"], c["speed_m_s"], c["cells_per_chord"]
    dt = chord * c["lattice_speed"] / (n * speed)
    area = c["span_m"] * chord
    qsc = 0.5 * c["rho_kg_m3"] * speed**2 * area * chord
    check("time step", meta["lattice_dt_s"], dt)
    check("reference area", meta["reference_area_m2"], area)
    check("step sequence", d["step"], np.arange(1, len(y) + 1))
    check("time", d["time_s"], d["step"] * dt)
    check("normalized time", d["time_chords"], d["time_s"] * speed / chord)
    if spring:
        start = 0.3
        cutoff = c["gust_cycles"] / c["gust_frequency_Hz"]
        if cutoff + 2 * chord / speed > start + 1e-10:
            raise ValueError("pulse ends too late for the selected window")
        late = start + (d["time_s"][-1] - start) / 4
        row = dict(
            kind="spring",
            gust_m_s=c["gust_amplitude_m_s"],
            full=spring_budget(d, c, qsc, start),
            late=spring_budget(d, c, qsc, late),
        )
    else:
        p = c["pitch"]
        hold = round(p.get("hold_chords", 12.0) * chord / speed / dt)
        check("hold", meta["release_step"], hold)
        check("pivot", meta["pitch_axis_x_m"], chord * p.get("axis_fraction", 0.5))
        check("moment unit", meta["moment_unit_Nm"], qsc)
        check("incidence", d["incidence_deg"], d["pitch_deg"] + c["alpha_deg"])
        raw = d["torque_Nm"] / qsc
        displaced = meta["displaced_inertia_kg_m2"] * d["angular_acceleration_rad_s2"] / qsc
        rate = d["omega_rad_s"] * chord / speed
        check("moment", d["CM"], raw)
        check("exterior moment", d["CM_exterior_estimate"], raw + displaced)
        check("raw power", d["raw_power"], raw * rate)
        check("power", d["power"], (raw + displaced) * rate)
        angle = np.deg2rad(d["incidence_deg"])
        length = p.get("axis_fraction", 0.5) - 0.25
        lift = length * np.cos(angle) * d["CL"]
        drag = length * np.sin(angle) * d["CD"]
        if p["mode"] == "forced":
            row = prescribed(d, p, hold * dt * speed / chord, raw, displaced, lift, drag)
        else:
            row = release(d, hold - 1, qsc, raw, lift, drag)
    fields = path / "fields.npz"
    if fields.exists():
        row["nodal"] = nodal_check(fields, c, d, qsc, row)
    if sharp:
        row["wall_balance"] = wall_balance(d, c, row)
        row["surface_sha256"] = meta.get("astra_sha256", {}).get("surface.h")
    return dict(
        run=path.name,
        n=n,
        speed_m_s=speed,
        wall=c.get("wall", "diffuse"),
        steps=len(y),
        dt_s=dt,
        moment_unit_Nm=qsc,
        sha256={
            f: digest(path / f)
            for f in ("case.json", "history.csv", "fields.npz")
            if (path / f).exists()
        },
        **row,
    )


def available(root):
    for name in SERIES:
        path = root / name
        if not path.is_dir():
            path = root / (name + "-one")
        status = path / "status.json"
        if not status.exists() or json.loads(status.read_text()).get("status") != "complete":
            print(f"Skipping missing or incomplete {name}", file=sys.stderr)
        else:
            yield path


def plot(rows, output):
    """Show signed component budgets with independent units and scales."""
    import matplotlib.pyplot as plt

    ink, blue, coral = "#132943", "#137990", "#c46132"
    colors = [blue, coral, "#6962a6"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.845, bottom=0.105, hspace=0.52, wspace=0.23)
    fig.text(
        0.044, 0.942, "Where the fluid does work on the wing", weight="bold", fontsize=20, color=ink
    )
    fig.text(
        0.044,
        0.901,
        "Positive values add structural energy. Each panel uses its own scale.",
        fontsize=11,
        color=ink,
    )
    for ax in axes.flat:
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#9baab6")
        ax.tick_params(colors=ink, labelsize=9, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7ee")
        ax.axhline(0, color=ink, lw=0.85, zorder=1)
    cases = {r["run"].removesuffix("-one"): r for r in rows}

    def groups(ax, data, labels, scale):
        x = np.arange(len(labels))
        if not data:
            raise ValueError("the publication plot needs the reference pitch and spring runs")
        for j, (n, record) in enumerate(data):
            y = scale * np.array([record[k] for k in labels])
            ax.bar(
                x + 0.24 * (j - 0.5 * (len(data) - 1)),
                y,
                0.22,
                color=colors[j],
                label=f"{n} per chord",
            )
        ax.set_xticks(x, labels.values())
        ax.legend(frameon=False, ncol=len(data), loc="upper left", labelcolor=ink, fontsize=9)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.23 * (high - low))

    for ax, u, target in zip(axes[0], (2, 6), (-0.70, 1.10)):
        data = [(n, cases[key]) for n in (16, 24, 32) if (key := f"pitch-sharp-u{u}-{n}") in cases]
        groups(
            ax,
            data,
            {
                "lift_arm": "Lift arm",
                "drag_arm": "Drag arm",
                "quarter": "Quarter chord",
                "net": "Net",
            },
            1000,
        )
        ax.scatter([3], [target], marker="D", color=ink, zorder=4, s=26)
        ax.annotate(
            "Paper",
            (3, target),
            (0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=ink,
        )
        ax.set_title(f"Prescribed pitch at U* = {u}", loc="left", weight="bold", color=ink, pad=10)
        ax.set_ylabel("Mean power × 1,000", color=ink)
    ax = axes[1, 0]
    data = [(n, cases[f"rec-rad-spring-6-{n}"]["full"]) for n in (16, 24)]
    groups(
        ax,
        data,
        {
            "plunge": "Plunge",
            "lift_arm": "Lift arm",
            "quarter": "Quarter\nchord",
            "elastic": "Elastic",
            "damping": "Damping",
            "net": "Net",
        },
        1.0,
    )
    ax.set_title("After the gust at 6 m/s", loc="left", weight="bold", color=ink, pad=10)
    ax.set_ylabel("Work contribution (1/s)", color=ink)
    ax = axes[1, 1]
    for color, n in zip(colors[:2], (16, 24)):
        series = [cases[key] for u in range(4, 10) if (key := f"rec-rad-spring-{u}-{n}") in cases]
        speeds = [r["speed_m_s"] for r in series]
        values = [r["full"]["net"] for r in series]
        ax.plot(speeds, values, "o", color=color, ms=6, label=f"{n} per chord")
        y = cases[f"rec-rad-spring-6-{n}"]["full"]["net"]
        ax.annotate(
            f"{y:+.3f}",
            (6, y),
            (0, 9 if y > 0 else -16),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=color,
            weight="bold",
        )
    ax.set_title("Response after the gust", loc="left", weight="bold", color=ink, pad=10)
    ax.set_ylabel("Net energy rate (1/s)", color=ink)
    ax.set_xlabel("Speed (m/s)", color=ink)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=ink)
    ax.text(
        0.035,
        0.70,
        "Work from 0.30 to 1 s",
        fontsize=9,
        transform=ax.transAxes,
        color=ink,
    )
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="*")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path)
    p.add_argument("--plot", type=Path)
    p.add_argument("--from-json", type=Path)
    args = p.parse_args(argv)
    if args.from_json:
        if args.directories or args.out or not args.plot:
            p.error("use --from-json only to regenerate --plot")
        rows = json.loads(args.from_json.read_text())
    else:
        rows = [analyze(path) for path in args.directories or available(args.runs)]
        if not rows:
            p.error("no complete records")
        text = json.dumps(rows, indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.write_text(text)
        else:
            print(text, end="")
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
