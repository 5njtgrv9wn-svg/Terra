"""Independent SI checks and extended hydrofoil controls. No solver imports.

python tools/hydro_sensitivity.py --runs runs --out docs --update
python tools/hydro_sensitivity.py --redraw docs/studies/hydro-sensitivity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix

NAME = "hydro-sensitivity"
ARMS = {
    "still": [
        "8",
        "",
        "24",
        "32",
        "40",
        "half-dt",
        "24-half-dt",
        "32-half-dt",
        "40-half-dt",
        "10us",
        "open",
        "channel",
        "mirror",
        "nominal",
        "diffuse",
    ],
    "moving": ["8", "", "24", "32", "half-dt", "mirror", "nominal", "no-weight"],
}
RHO, DRY, G = 1000.0, 2170.0, 9.80665
E, NU = 3.5e9, 0.3
Q_S = 0.5 * RHO * 0.08 * 0.14  # Same fixed 1 m/s normalization in still water.
SOURCE = "https://doi.org/10.1016/j.jfluidstructs.2022.103573"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _error(a, b):
    error = np.max(abs(np.asarray(a) - np.asarray(b)))
    if not np.isfinite(error):
        raise ValueError("nonfinite discrepancy")
    return error


def history(path, steps, dt):
    with path.open() as stream:
        keys = stream.readline().strip().split(",")
        raw = np.loadtxt(stream, delimiter=",", ndmin=2)
    if raw.shape != (steps, len(keys)) or not np.isfinite(raw).all():
        raise ValueError(f"invalid sample count or non-finite values in {path}")
    h = dict(zip(keys, raw.T))
    if _error(h["time_s"], np.arange(1, steps + 1) * dt) > 1e-12:
        raise ValueError("mismatched sampling times")
    for coeff, force in (("CL", "lift_N"), ("CD", "drag_N")):
        if _error(h[coeff], h[force] / Q_S) > 1e-11:
            raise ValueError("coefficient normalization")
    return h


def motion(z, dt):
    """Original unpadded spectrum, 5% prominence and parabolic peak timing."""
    peaks = find_peaks(z, prominence=0.05 * np.ptp(z))[0]
    left, right = z[peaks - 1] - z[peaks], z[peaks + 1] - z[peaks]
    offset = np.divide(
        0.5 * (left - right), left + right, out=np.zeros(len(peaks)), where=left + right != 0
    )
    times = (1 + peaks + offset) * dt
    periods = np.diff(times)
    mag = abs(np.fft.rfft(z - z.mean()))
    return dict(
        Hz=1 / periods.mean() if periods.size else None,
        periods=len(periods),
        period_cv=periods.std() / periods.mean() if periods.size > 1 else None,
        interval_Hz=[1 / periods.max(), 1 / periods.min()] if periods.size else None,
        bin_Hz=(1 + np.argmax(mag[1:])) / (len(z) * dt) if np.ptp(z) else None,
        first_um=z[peaks[0]] * 1e6 if peaks.size else None,
        first_ms=times[0] * 1e3 if peaks.size else None,
    )


def spectrum(y, dt):
    """Dominant unpadded positive bin, RMS and 50–70 Hz share of demeaned variance."""
    y = y - y.mean()
    energy = abs(np.fft.rfft(y)) ** 2
    energy[0] = 0
    if len(y) % 2 == 0:
        energy[-1] *= 0.5
    bins = np.arange(len(energy)) / (len(y) * dt)
    band = (bins >= 50 - 1e-9) & (bins <= 70 + 1e-9)
    total = energy.sum()
    return dict(
        bin_Hz=bins[energy.argmax()] if total else None,
        rms=y.std(),
        share50_70=energy[band].sum() / total if total else None,
    )


def dry_matrices(points, cells, modes):
    """Scalar dry mass and modal stiffness via eight Gauss sites per Hex8.

    Minimize the isotropic strain energy over nine internal gradients per
    brick. Use full 3x3 strains throughout to avoid engineering shear factors.
    """
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    x = points[cells].transpose(0, 2, 1)
    J0 = x @ (signs / 8)
    cofactor = np.linalg.det(J0)[:, None, None] * np.linalg.inv(J0)
    modes = modes.reshape(len(modes), len(points), 3)[:, cells].transpose(1, 0, 3, 2)
    mu, lam = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
    gram = np.zeros((len(cells),) + (9 + modes.shape[1],) * 2)
    local = np.zeros((len(cells), 8, 8))
    for xi in signs / np.sqrt(3):
        factors = 1 + xi * signs
        N = factors.prod(axis=1) / 8
        derivative = N[:, None] * signs / factors
        J = x @ derivative
        det = np.linalg.det(J)
        if np.any(det <= 0):
            raise ValueError("nonpositive brick Jacobian")
        local += DRY * det[:, None, None] * np.outer(N, N)
        # Internal gradient (xi_i det J0 / det J) e_j ⊗ row_i(inv J0).
        extra = cofactor * xi[None, :, None] / det[:, None, None]
        internal = np.einsum("eij,kl->eiklj", extra, np.eye(3)).reshape(-1, 9, 3, 3)
        nodal = modes @ (derivative @ np.linalg.inv(J))[:, None]
        gradient = np.concatenate((internal, nodal), axis=1)
        strain = (0.5 * (gradient + gradient.swapaxes(2, 3))).reshape(len(x), -1, 9)
        trace = strain[:, :, ::4].sum(axis=2, keepdims=True)
        energy = 2 * mu * (strain @ strain.swapaxes(1, 2)) + lam * (trace @ trace.swapaxes(1, 2))
        gram += det[:, None, None] * energy
    cross = gram[:, :9, 9:]
    stiffness = gram[:, 9:, 9:] - cross.transpose(0, 2, 1) @ np.linalg.solve(gram[:, :9, :9], cross)
    i, j = np.broadcast_arrays(cells[:, :, None], cells[:, None, :])
    matrix = coo_matrix((local.ravel(), (i.ravel(), j.ravel())), shape=(len(points),) * 2)
    return matrix.tocsr(), local.sum(axis=(1, 2)) / DRY, stiffness.sum(axis=0)


def validate(c, m, phase, arm):
    """Validate controls by physical settings, including shortened or misnamed jobs."""
    moving = phase == "moving"
    leading = arm.split("-")[0]
    n = int(leading) if leading.isdigit() else 16
    dt = 1e-5 if arm == "10us" else (0.0004 if arm.endswith("half-dt") else 0.0008) / n
    spec = {
        "kind": "hydrofoil",
        "chord_m": 0.08,
        "span_m": 0.14,
        "alpha_deg": 15,
        "modes": 8,
        "shape": [16, 24, 4],
        "speed_m_s": int(moving),
        "rho_kg_m3": RHO,
        "nu_m2_s": 1e-6,
        "cells_per_chord": n,
        "wall": "diffuse" if arm == "diffuse" else "sharp",
        "profile": "nominal" if arm == "nominal" else "tutorial",
        "net_weight": moving and arm != "no-weight",
        "paired_rigid": moving,
        "snapshots": 51,
        "controls": dict(rtol=1e-5, velocity_atol=1e-8, force_atol=1e-8, omega=0.7, max_iter=40),
        "steps": round((0.05 if moving else 0.1) / dt),
        "rigid_steps": round(2 / dt) if moving else 0,
        "ramp_steps": round(0.08 / dt) if moving else 0,
    }
    conf = {"open": "still-open", "channel": "still-channel", "mirror": "mirror-z"}.get(
        arm, "periodic-z"
    )
    if (
        any(c[k] != v for k, v in spec.items())
        or abs(c["dt_s"] - dt) > 1e-14
        or c.get("confinement", "periodic-z") != conf
    ):
        raise ValueError("different specimen, control or physical duration")
    material, flow = m["material"], m["astra"]
    if (material["E"], material["nu"], material["density"]) != (E, NU, DRY):
        raise ValueError("wrong stiffness, Poisson ratio or solid density")
    dx = 0.08 / n
    sound = dx / (np.sqrt(3) * dt)
    expected = dict(
        lattice_sound_m_s=sound,
        lattice_inflow_mach=int(moving) / sound,
        acoustic_phase_60_rad=2 * np.pi * 60 * 0.08 / sound,
        release_deflection_m=0 if moving else 20e-6,
        reference_area_m2=0.08 * 0.14,
        reference_velocity_m_s=1,
    )
    if any(_error(m[k], v) > 1e-12 for k, v in expected.items()):
        raise ValueError("acoustic scale, release or force units differ")
    nz = round(0.23 / dx)
    mirrored = arm == "mirror"
    if (
        flow["shape"] != [round(0.6 / dx) + 1, 2 * nz, (2 if mirrored else 1) * nz]
        or flow["boundary"] != (arm if arm in ("open", "channel") else "radiation")
        or flow["collision"] != "recursive"
        or flow["cs"] != 0.16
        or flow["gust_amplitude"] != 0
        or flow["ramp_steps"] != c["ramp_steps"]
        or m["mirrored_specimens"] != (4 if mirrored else 2)
        or _error(
            [flow["dx"], flow["dt"], flow["rho"], flow["nu"], *flow["velocity"]],
            [dx, dt, RHO, 1e-6, int(moving), 0, 0],
        )
        > 1e-12
    ):
        raise ValueError("fluid parameters or confinement differ")


def fields(folder, c, m, h):
    """Project saved fields on dry mass-normalized modes. Loads include weight."""
    with np.load(folder / "fields.npz") as f, np.load(folder / "modes.npz") as modes:
        j = f["step"] - 1
        if not np.array_equal(j, np.linspace(1, c["steps"], c["snapshots"], dtype=int) - 1):
            raise ValueError("missing or reordered solid frames")
        points, cell = f["points"], f["cells"]
        u, v, a, load = (f[key] for key in ("u", "v", "a", "force"))
        freq = modes["frequency"]
        basis = modes["shapes"].reshape(len(freq), -1)
        if len(freq) != c["modes"] or _error(freq[0], m["dry_clamped_first_Hz"]) > 1e-7:
            raise ValueError("wrong modal basis")
        M, volume, stiffness = dry_matrices(points, cell, basis)
        energy = f["energy_density"] @ volume
        if _error(volume, f["volume"]) > 1e-15:
            raise ValueError("volume mismatch")
    frac = 1 - RHO / DRY if c["wall"] == "diffuse" else 1.0
    # W = M Phi, matrix columns correspond to spatial components and modes.
    W = (M @ basis.T.reshape(len(points), -1)).reshape(-1, len(freq))
    omega2 = (2 * np.pi * freq) ** 2
    mass = np.asarray(M.sum(axis=1)).ravel()
    weight = np.zeros_like(points)
    if c["net_weight"]:
        weight[:, 2] = -G * (1 - RHO / DRY) * mass
    fluid = load - weight
    torque = np.cross(points + u, fluid).sum(axis=1)
    # Leading/trailing gauges are material points at the 140 mm straight rim.
    nc, ns, nt = c["shape"]
    ids = np.arange(len(points)).reshape(nc + 1, ns + 1, nt + 1)
    front, back = ids[0, -1, [0, -1]], ids[-1, -1, [0, -1]]
    tip = u[:, front].mean(axis=1)
    width = np.linalg.norm(points[front].mean(axis=0) - points[back].mean(axis=0))
    if (
        _error(m["structural_mass_kg"], mass.sum()) > 1e-10
        or _error(m["effective_mass_kg"], frac * mass.sum()) > 1e-10
        or _error(m["submerged_force_N"], weight.sum(axis=0)) > 1e-10
        or _error(freq / np.sqrt(frac), m["frequencies_Hz"]) > 1e-7
        or _error(width, m["modeled_chord_m"]) > 1e-12
    ):
        raise ValueError("mass, gravity, modal or chord mismatch")
    q, qd, qdd = (x.reshape(len(j), -1) @ W for x in (u, v, a))
    generalized = load.reshape(len(j), -1) @ basis.T
    correction = (1 - frac) * (a[:, :, 2] @ mass)
    force = fluid.sum(axis=1)
    audit = dict(
        mass_orthogonality=_error(basis @ W, np.eye(len(freq))),
        stiffness_orthogonality=_error(
            stiffness / np.sqrt(np.outer(omega2, omega2)), np.eye(len(freq))
        ),
        gauge_m=max(
            _error(tip[:, 2], h["tip_z_m"][j]),
            _error(tip[:, 0], h["tip_x_m"][j]),
            _error(u[:, back, 2].mean(axis=1), h["trailing_z_m"][j]),
        ),
        force_N=max(
            _error(force[:, 2], h["lift_N"][j]),
            _error(force[:, 0], h["drag_N"][j]),
            _error(correction, h["interior_inertia_lift_N"][j]),
        ),
        moment_Nm=_error(torque[:, 0], h["root_bending_Nm"][j]),
        energy_J=max(
            _error(energy, h["elastic_J"][j]),
            _error(0.5 * (q * q @ omega2), energy),
            _error(0.5 * frac * (qd * qd).sum(axis=1), h["kinetic_J"][j]),
        ),
        relative_modal_balance=_error(frac * qdd + omega2 * q, generalized)
        / np.max(abs(generalized)),
    )
    lead = basis.reshape(len(freq), len(points), 3)[:, front, 2].mean(axis=1)
    response = dict(
        dry_Hz=freq[:3].tolist(),
        chord_mm=width * 1000,
        mass_g=mass.sum() * 1000,
        submerged_N=weight[:, 2].sum(),
        initial_energy_J=0.5 * omega2[0] * (m["release_deflection_m"] / lead[0]) ** 2,
        errors=audit,
    )
    if c["speed_m_s"]:
        compliance = 1e6 * (lead / omega2) @ basis
        release = np.load(folder / "release_load.npy")
        response.update(
            static_weight_um=compliance @ weight.ravel(),
            static_release_um=compliance @ release.ravel(),
            release_force_N=release.sum(axis=0)[[2, 0]].tolist(),
        )
    return response


def analyze(folder, phase, arm):
    c, m, s = (_read(folder / (key + ".json")) for key in ("case", "metadata", "summary"))
    validate(c, m, phase, arm)
    dt, n = c["dt_s"], c["steps"]
    if hashlib.sha256((folder / "case.json").read_bytes()).hexdigest() != m["case_sha256"]:
        raise ValueError("input digest mismatch")
    if _read(folder / "status.json").get("samples") != n:
        raise ValueError("inconsistent completed status")
    h = history(folder / "history.csv", n, dt)
    if (
        not np.array_equal(h["fluid_step"], np.arange(1, n + 1) + c["rigid_steps"])
        or h["ratio"].max() > 1
        or h["iterations"].max() > c["controls"]["max_iter"]
    ):
        raise ValueError("synchronization or coupling tolerance")
    stats = fields(folder, c, m, h)
    checks = stats["errors"]
    checks["work_J"] = _error(
        h["kinetic_J"] + h["elastic_J"] - np.cumsum(h["work_J"]),
        h["energy_error_J"] + stats["initial_energy_J"],
    )
    checks["exterior_CL"] = _error(
        h["CL_exterior_estimate"], h["CL"] + h["interior_inertia_lift_N"] / Q_S
    )
    if max(checks.values()) > 1e-8 or checks["energy_J"] > 1e-11 or checks["work_J"] > 1e-12:
        raise ValueError(f"SI or modal audit failed: {checks}")
    z = h["tip_z_m"]
    fit = motion(z, dt)
    for key, source in (("Hz", "peak_Hz"), ("bin_Hz", "bin_Hz")):
        a, b = fit[key], s["vertical"][source]
        if a != b and (a is None or b is None or _error(a, b) > 1e-8):
            raise ValueError("crest spacing or DFT differs from archived statistic")
    result = dict(
        run=folder.name,
        arm=arm or "primary",
        cells=c["cells_per_chord"],
        us=dt * 1e6,
        sound_m_s=m["lattice_sound_m_s"],
        phase60_rad=m["acoustic_phase_60_rad"],
        case_sha256=m["case_sha256"],
        hydrofoil_sha256=m["source_sha256"]["hydrofoil.py"],
        native_sha256=m["astra_sha256"]["build/libastra_les.so"],
        max_iterations=int(h["iterations"].max()),
        max_ratio=h["ratio"].max(),
        max_energy_error_J=max(abs(h["energy_error_J"])),
        peak_mach_frames=s["max_lattice_mach"],
        z_seam_m_s=None if arm == "channel" else s.get("max_z_seam_normal_m_s"),
        occupancy_steps=int(np.sum((h["covered_sites"] + h["uncovered_sites"]) > 0))
        if "covered_sites" in h
        else None,
        history_sha256=hashlib.sha256((folder / "history.csv").read_bytes()).hexdigest(),
        **stats,
        **fit,
    )
    result["frequency_error_fraction"] = fit["Hz"] / 60 - 1 if fit["Hz"] else None
    result["checks"] = dict(crest_frequency=bool(54 <= (fit["Hz"] or 0) <= 66))
    if phase == "still":
        i = np.flatnonzero((z[:-1] <= 0) & (z[1:] > 0))
        t = dt * (i + 1 - z[i] / (z[i + 1] - z[i]))
        result.update(
            crossing_Hz=1 / np.diff(t).mean() if len(t) > 1 else None,
            inertia_ratio=(stats["dry_Hz"][0] / fit["Hz"]) ** 2 - 1 if fit["Hz"] else None,
        )
    else:
        if (fit["first_um"] is None) != ("first_peak_m" not in s) or (
            fit["first_um"] is not None
            and _error(
                [fit["first_um"], fit["first_ms"]],
                [s["first_peak_m"] * 1e6, s["first_peak_time_s"] * 1e3],
            )
            > 1e-7
        ):
            raise ValueError("inconsistent first vertical peak")
        rigid = history(folder / "rigid.csv", c["rigid_steps"], dt)
        paired = history(folder / "control.csv", n, dt)
        if _error(stats["release_force_N"], [rigid["lift_N"][-1], rigid["drag_N"][-1]]) > 1e-9:
            raise ValueError("mismatched release load")
        late = slice(c["rigid_steps"] // 2, None)
        cl = rigid["lift_N"][late] / Q_S
        delta = h["CL_exterior_estimate"] - paired["lift_N"] / Q_S
        result.update(
            rigid_CL=cl.mean(),
            rigid_CD=rigid["drag_N"][late].mean() / Q_S,
            rigid_half_change_CL=cl[len(cl) // 2 :].mean() - cl[: len(cl) // 2].mean(),
            rigid_lift=spectrum(cl, dt),
            rigid_wake_m_s=spectrum(rigid["wake_z_m_s"][late], dt),
            rigid_dp_Pa=spectrum((rigid["lower_p_Pa"] - rigid["upper_p_Pa"])[late], dt),
            delta_lift=spectrum(delta, dt),
            paired_sha256=hashlib.sha256((folder / "control.csv").read_bytes()).hexdigest(),
            peak_abs_delta_CL=max(abs(delta)),
            peak_edge_gap_um=max(abs(z - h["trailing_z_m"])) * 1e6,
            step_scale_um=2 * (stats["static_weight_um"] + stats["static_release_um"]),
        )
        result["checks"].update(
            rigid_lift=bool(0.45 <= result["rigid_CL"] <= 0.50),
            rigid_drag=bool(0.18 <= result["rigid_CD"] <= 0.22),
            peak_height=bool(32 <= (fit["first_um"] or 0) <= 48),
            peak_time=bool(6.4 <= (fit["first_ms"] or 0) <= 9.6),
            bin_frequency=bool(50 <= (fit["bin_Hz"] or 0) <= 70),
        )
    return result


def discover(root, phase, arm):
    name = "hydro-" + phase + ("-" + arm if arm else "")
    available = []
    for candidate in (root / name, root / (name + "-one")):
        if not candidate.is_dir():
            continue
        status = candidate / "status.json"
        try:
            record = _read(status)
        except (FileNotFoundError, json.JSONDecodeError):
            record = {}
        if record.get("status") != "complete":
            print(
                f"Skipping {candidate.name} ({record.get('status', 'incomplete')}, "
                f"{record.get('samples', 0)} release samples)",
                file=sys.stderr,
            )
        else:
            available.append(candidate)
    if not available:
        print(f"No completed {name} available", file=sys.stderr)
    return available


def collect(root):
    data = {"source": SOURCE}
    for phase, arms in ARMS.items():
        rows = [
            analyze(folder, phase, arm) for arm in arms for folder in discover(root, phase, arm)
        ]
        if not rows:
            raise ValueError(f"no completed {phase} controls")
        data[phase] = rows
    for phase in ("still", "moving"):
        primary = next((r for r in data[phase] if r["arm"] == "primary"), None)
        if primary:
            for r in data[phase]:
                shift = r["Hz"] / primary["Hz"] - 1 if r["Hz"] and primary["Hz"] else None
                r["shift_vs_primary"] = shift
                if phase == "still" and r["arm"].endswith("half-dt"):
                    pair = "primary" if r["cells"] == 16 else str(r["cells"])
                    base = next((x for x in data[phase] if x["arm"] == pair), None)
                    match = r["Hz"] / base["Hz"] - 1 if base and base["Hz"] and r["Hz"] else None
                    r["shift_vs_same_grid"] = match
                    r["checks"]["half_step_shift"] = bool(match is not None and abs(match) < 0.05)
                if r["arm"] == "no-weight" and r["paired_sha256"] != primary["paired_sha256"]:
                    raise ValueError("weight control has a different rigid continuation")
    return json.loads(
        json.dumps(data, default=float, allow_nan=False),
        parse_float=lambda x: float(f"{float(x):.9g}"),
    )


def label(row):
    arm = row["arm"]
    names = {"10us": "10 µs", "half-dt": "half step", "no-weight": "no weight"}
    if arm.endswith("-half-dt"):
        arm = "half-dt"
    return f"{row['cells']}/c" if arm.isdigit() else f"{row['cells']}/c {names.get(arm, arm)}"


def plot(data, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7))
    fig.subplots_adjust(left=0.14, right=0.965, bottom=0.18, top=0.79, wspace=0.54)
    fig.text(0.04, 0.925, "Hydrofoil sensitivity in water", fontsize=16, fontweight="bold")
    for ax, key, variable, band, base in zip(
        axes, ("still", "moving"), ("Hz", "first_um"), ((54, 66), (32, 48)), (60, 40)
    ):
        rows = data[key]
        ax.axvspan(*band, color="#DCEDE7")
        ax.axvline(base, ls="--", color="#387262", lw=1.2)
        for j, row in enumerate(rows):
            if key == "still" and row["interval_Hz"]:
                ax.plot(row["interval_Hz"], [j, j], color="#1B587D", lw=2)
            elif key == "moving":
                ax.scatter(row["step_scale_um"], j, marker="x", s=49, color="#BC511F")
            if row[variable] is not None:
                ax.scatter(row[variable], j, color="#1B587D", s=42, zorder=4)
            else:
                ax.text(base, j, "insufficient crests", ha="center", va="center", fontsize=8)
        ax.set_yticks(range(len(rows)), [label(r) for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#D5DFE4", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9, pad=6)
        ax.margins(x=0.08)
    axes[0].set_title(
        "Still water    •    first bending (Hz)", fontsize=11, loc="left", fontweight="bold"
    )
    axes[1].set_title(
        "1 m/s    •    first vertical peak (µm)", fontsize=11, loc="left", fontweight="bold"
    )
    fig.text(
        0.04,
        0.085,
        "Blue dots show coupled results. Lines through them span individual crest intervals. "
        "Green bands show the original acceptance ranges.",
        fontsize=9,
    )
    fig.text(
        0.04,
        0.046,
        "Orange crosses show twice the static deflection from the load at release. "
        "Dashed lines mark the approximate reference values.",
        fontsize=9,
    )
    fig.savefig(target, dpi=160)
    plt.close(fig)


def tables(data):
    def number(v, pattern=".2f"):
        return "—" if v is None else format(v, pattern)

    lines = [
        "| Case | Step (µs) | Dry (Hz) | Immersed (Hz) | Error vs 60 | Crossing (Hz) | Inertia ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["still"]:
        lines.append(
            f"| {label(r)} | {r['us']:.2f} | {r['dry_Hz'][0]:.2f} | {number(r['Hz'])} | "
            f"{number(r['frequency_error_fraction'], '+.1%')} | {number(r['crossing_Hz'])} | "
            f"{number(r['inertia_ratio'], '.3f')} |"
        )
    lines.extend(
        [
            "",
            "### Flow at 1 m/s",
            "",
            "| Case | Step (µs) | Rigid lift | Rigid drag | First peak (µm) | Time (ms) | Peak spacing (Hz) | DFT (Hz) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in data["moving"]:
        lines.append(
            f"| {label(r)} | {r['us']:.2f} | {r['rigid_CL']:.4f} | {r['rigid_CD']:.4f} | "
            f"{number(r['first_um'])} | {number(r['first_ms'], '.3f')} | "
            f"{number(r['Hz'])} | {number(r['bin_Hz'], '.0f')} |"
        )
    lines.extend(
        [
            "",
            "### Load at release",
            "",
            "| Case | Static from water (µm) | Static from weight (µm) | Twice sum (µm) | Max edge gap (µm) | Peak lift change |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in data["moving"]:
        lines.append(
            f"| {label(r)} | {r['static_release_um']:.2f} | {r['static_weight_um']:.2f} | "
            f"{r['step_scale_um']:.2f} | {r['peak_edge_gap_um']:.2f} | {r['peak_abs_delta_CL']:.4f} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--runs", type=Path, default=Path("runs"))
    source.add_argument("--redraw", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs") / NAME)
    p.add_argument("--update", action="store_true", help="write tables in the existing report")
    args = p.parse_args()
    data = _read(args.redraw) if args.redraw else collect(args.runs)
    for part in ("studies", "figures"):
        (args.out / part).mkdir(exist_ok=True, parents=True)
    (args.out / "studies" / f"{NAME}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    plot(data, args.out / "figures" / f"{NAME}.png")
    if args.update:
        path = args.out / f"{NAME}.md"
        start, end = "<!-- hydro begin -->", "<!-- hydro end -->"
        doc = path.read_text(encoding="utf-8")
        if doc.count(start) != 1 or doc.count(end) != 1 or doc.index(start) >= doc.index(end):
            raise ValueError("missing or ambiguous table markers")
        doc = (
            doc.split(start)[0] + start + "\n\n" + tables(data) + "\n\n" + end + doc.split(end)[-1]
        )
        path.write_text(doc, encoding="utf-8")
    print(f"Included {len(data['still'])} still and {len(data['moving'])} moving controls")


if __name__ == "__main__":
    main()
