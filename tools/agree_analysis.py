"""Verify local AGREE output, report signed work and static pressure discrepancies.

Only use complete production runs from a common driver and ASTRA build.
No fit to measured moment, phase shift or rescaling of the numerical loop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import agree_data as ag
from tools import agree_orbit as driver


def rms(a):
    return float(np.sqrt(np.mean(a**2)))


def checked(path, ref):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    case = driver.Case(**meta["case"])
    if case.pilot or meta.get("completed") is not True:
        raise ValueError(f"{path} is a timing pilot or incomplete")
    if (
        meta["flow"] != json.loads(json.dumps(case.options()))
        or meta["steps"] != case.production_steps
        or meta["hold"] != case.hold
        or meta["period"] != (case.period if case.moving else None)
        or meta["q_Pa"] != case.q
        or meta["source_sha256"] != ag.HASHES
        or meta["series_sha256"] != sha256(path / "series.npz")
    ):
        raise ValueError(f"{path} inconsistent flow, reference or series digest")
    with np.load(path / "series.npz", allow_pickle=False) as series:

        def load(key, columns):
            raw = series[key]
            if (
                meta[key + "_columns"] != list(columns)
                or raw.ndim != 2
                or raw.shape[1] != len(columns)
                or not np.isfinite(raw).all()
            ):
                raise ValueError(f"invalid {key} in {path}")
            return dict(zip(columns, raw.T))

        hist = load("history", driver.HISTORY)
        pres = load("pressure", driver.PRESSURE)
        fields = load("checks", driver.CHECKS)
    expected = np.arange(1, case.steps + 1)
    pressure_steps = [] if case.moving else expected[case.n // 2 - 1 :: case.n // 2]
    check_steps = expected[(expected % (10 * case.n) == 0) | (expected == case.steps)]
    if (
        len(hist["CL"]) != case.steps
        or not np.array_equal(pres["step"], pressure_steps)
        or not np.array_equal(fields["step"], check_steps)
    ):
        raise ValueError(f"{path} incomplete sampling schedule")
    angle, rate = driver.waveform(case, ref)
    torque = case.q * ag.CHORD**2 * ag.SPAN
    # Independently transfer the total load to the moving quarter chord.
    rx = (0.25 - ag.EA[0]) * np.cos(angle[1:]) - ag.EA[1] * np.sin(angle[1:])
    rz = (ag.EA[0] - 0.25) * np.sin(angle[1:]) - ag.EA[1] * np.cos(angle[1:])
    cm_q = hist["CM_ea"] + rx * hist["CL"] - rz * hist["CD"]
    defect = hist["work_J"] - case.dt * rate[1:] * hist["CM_ea"] * torque
    for label, got, exact in (
        ("angle", hist["angle_rad"], angle[1:]),
        ("rate", hist["rate_rad_s"], rate[1:]),
        ("virtual work", defect, np.zeros_like(defect)),
        ("quarter chord moment", hist["CM_quarter"], cm_q),
    ):
        if not np.allclose(got, exact, rtol=0, atol=1e-10):
            raise ValueError(f"inconsistent {label} in {path}")
    return case, meta, hist, pres, fields


def phase_bins(values, count):
    """Average committed samples j=1..N about reference phases i=0..count-1."""
    n = len(values)
    if n < count or count < 1:
        raise ValueError("insufficient samples per period")
    idx = ((2 * count * np.arange(1, n + 1) + n) // (2 * n)) % count
    return np.bincount(idx, weights=values) / np.bincount(idx)


def fundamental(values, right=False):
    phase = 2 * np.pi * (np.arange(len(values)) + int(right)) / len(values)
    return 2 * np.mean(values * np.exp(-1j * phase))


def persistent_link(period):
    """Direct time interpolation only, holding the spatial reflection fixed."""
    response = 1.0 / (2.0 - np.exp(-2j * np.pi / period))
    return dict(gain=abs(response), phase_deg=np.angle(response, deg=True))


def attached_limit(table, angle):
    """Post hoc linearized attached-flow sign check on source mean-line segments.

    On each segment the slope is constant, so the three cosine integrals
    below are exact for that polygon. Angle is positive nose up in radians.
    """
    camber = (table[25::-1] + table[25:]) / 2
    x, z = camber.T
    slope = np.diff(z) / np.diff(x)
    theta = np.arccos(1 - 2 * x)
    i0 = slope @ np.diff(theta)
    i1 = slope @ np.diff(np.sin(theta))
    i2 = slope @ np.diff(0.5 * np.sin(2 * theta))
    zero = (i0 - i1) / np.pi
    return dict(
        incidence_deg=np.rad2deg(angle),
        zero_lift_deg=np.rad2deg(zero),
        CL=2 * np.pi * (angle - zero),
        CM_quarter=0.5 * (i2 - i1),
    )


def harmonic_work(angle, cm):
    """Post hoc exact split of the polygonal integral into sample harmonics."""
    n = len(angle)
    # A cyclic trapezoid is also the centered difference sum
    # 1/2 Σ m[j] (a[j+1]-a[j-1]). DC and Nyquist contribute zero.
    mode = np.arange(1, (n + 1) // 2)
    a = 2 * np.fft.rfft(angle)[mode] / n
    m = 2 * np.fft.rfft(cm)[mode] / n
    energy = 0.5 * n * ag.TORQUE * np.sin(2 * np.pi * mode / n) * (m * a.conj()).imag
    if not np.isclose(energy.sum(), ag.TORQUE * ag.closed_work(angle, cm), atol=1e-11, rtol=1e-11):
        raise ValueError("harmonic work differs from the polygonal integral")
    return dict(first_five_J=energy[:5], rest_J=energy[5:].sum())


def components(angle, cl, cd, quarter):
    qx = (0.25 - ag.EA[0]) * np.cos(angle) - ag.EA[1] * np.sin(angle)
    qz = (ag.EA[0] - 0.25) * np.sin(angle) - ag.EA[1] * np.cos(angle)
    return dict(quarter=quarter, lift_arm=-qx * cl, drag_arm=qz * cd)


def moment_transfer(angle, cl, cd, quarter):
    """Post hoc work split. All input arrays are cycle means at each time."""
    report = {}
    for name, cm in components(angle, cl, cd, quarter).items():
        z = fundamental(cm, right=True)
        report[name] = dict(
            work_J=ag.TORQUE * ag.closed_work(angle, cm),
            amplitude=abs(z),
            complex_pair=[z.real, z.imag],
        )
    return report


def orbit(c, ref, hist):
    """Retain every committed step in six complete cycles, right endpoints."""

    def cycles(key):
        return hist[key][-6 * c.period :].reshape(6, c.period)

    angle, cm, work = (cycles(name) for name in ("angle_rad", "CM_ea", "work_J"))
    raw = hist["CM_ea"][-6 * c.period - 1 :]
    delta = np.diff(hist["angle_rad"][-6 * c.period - 1 :])
    closed = np.asarray([ag.TORQUE * ag.closed_work(a, m) for a, m in zip(angle, cm)])
    continuous = (0.5 * ag.TORQUE * (raw[:-1] + raw[1:]) * delta).reshape(6, -1).sum(axis=1)
    mean_cm = cm.mean(axis=0)
    binned = np.array([phase_bins(row, len(ref.cm)) for row in cm])
    average = binned.mean(axis=0)
    source = ag.TORQUE * ag.closed_work(ref.angle, ref.cm)
    loss = ag.DAMPING * np.mean(cycles("rate_rad_s") ** 2) / ag.FREQ
    computed, measured = fundamental(mean_cm, right=True), fundamental(ref.cm)
    response = computed / measured
    cycle_fund = np.asarray([fundamental(row, right=True) for row in cm])
    event = (cycles("covered") + cycles("uncovered")) > 0
    results = dict(
        closed_J=closed.tolist(),
        contiguous_J=continuous.tolist(),
        astra_endpoint_J=work.sum(axis=1).tolist(),
        mean_closed_J=closed.mean(),
        mean_minus_measured_J=closed.mean() - source,
        cycle_spread_J=np.ptp(closed),
        second_minus_first_half_J=closed[3:].mean() - closed[:3].mean(),
        same_sign_all_cycles=bool(np.all(closed * source > 0)),
        mean_minus_damping_loss_J=closed.mean() - loss,
        reference_over_nominal_damping=source / loss,
        nominal_damping_loss_J=loss,
        mean_power_W=closed.mean() * ag.FREQ,
        mean_net_power_W=(closed.mean() - loss) * ag.FREQ,
        air_work_per_integral_rate_squared_Nm_s_rad=ag.DAMPING * closed.mean() / loss,
        reference_nominal_power_W=source * ag.FREQ,
        moment_first_harmonic_Nm=ag.TORQUE * abs(computed),
        reference_moment_first_harmonic_Nm=ag.TORQUE * abs(measured),
        mean_cm=mean_cm.mean(),
        reference_mean_cm=ref.cm.mean(),
        cm_fund_abs=abs(computed),
        reference_cm_fund_abs=abs(measured),
        cm_fund_amplitude_ratio=abs(response),
        cm_fund_phase_error_deg=np.angle(response, deg=True),
        cm_fund_cycle_rms_scatter=rms(abs(cycle_fund - computed)),
        phase_bin_rmse_cm=rms(average - ref.cm),
        cycle_to_cycle_rms_cm=rms(binned - average),
        upstroke_rmse_cm=rms(average[: ref.n_up] - ref.cm[: ref.n_up]),
        downstroke_rmse_cm=rms(average[ref.n_up :] - ref.cm[ref.n_up :]),
        phase_bin_work_J=ag.TORQUE * ag.closed_work(phase_bins(angle[0], len(ref.angle)), average),
        event_fraction=event.mean(),
        mean_event_step_work_J=work[event].sum() / 6,
        post_hoc_harmonics=harmonic_work(angle[0], mean_cm),
        post_hoc_persistent_link=persistent_link(c.period),
        post_hoc_transfer=moment_transfer(
            angle[0],
            cycles("CL").mean(axis=0),
            cycles("CD").mean(axis=0),
            cycles("CM_quarter").mean(axis=0),
        ),
    )
    plot = (phase_bins(angle[0], len(ref.angle)), binned)
    return results, plot


def static(c, ref, hist, pres):
    selected = pres["step"] > c.hold
    target = ref.static[int(c.name[6:])]
    point = {}
    for i, name in enumerate(("CL", "CD", "CM_quarter"), start=1):
        signal = pres[name + "_extrap"][selected]
        near = pres[name + "_near"][selected]
        far = (2.5 * near - signal) / 1.5
        blocks = [block.mean() for block in np.array_split(signal, 4)]
        total = hist[name][c.hold :].mean()
        point[name] = dict(
            target=target[i],
            mean_pressure=signal.mean(),
            difference=signal.mean() - target[i],
            four_block_means=blocks,
            block_spread=np.ptp(blocks),
            mean_near=near.mean(),
            mean_far=far.mean(),
            near_minus_extrap=(near - signal).mean(),
            total_force_method=total,
            total_minus_extrap=total - signal.mean(),
            total_minus_near=total - near.mean(),
            total_minus_far=total - far.mean(),
        )
    ea = {
        key: sum(
            components(
                np.deg2rad(target[0]), point["CL"][key], point["CD"][key], point["CM_quarter"][key]
            ).values()
        )
        for key in ("target", "mean_pressure", "mean_near", "mean_far", "total_force_method")
    }
    if abs(ea["total_force_method"] - hist["CM_ea"][c.hold :].mean()) > 1e-10:
        raise ValueError("static axis transfer inconsistent")
    # Location at which the mean pressure resultant intersects the chord.
    # The elastic axis itself is slightly above the chord.
    angle = np.deg2rad(target[0])
    centers = {}
    for key in ("target", "mean_pressure", "mean_near", "mean_far"):
        normal = np.cos(angle) * point["CL"][key] + np.sin(angle) * point["CD"][key]
        centers[key] = None if abs(normal) < 1e-10 else 0.25 - point["CM_quarter"][key] / normal
    return dict(
        angle_deg=target[0],
        pressure_samples=int(selected.sum()),
        coefficients=point,
        post_hoc_cm_ea=ea,
        post_hoc_pressure_resultant_x_c=centers,
    )


def diagnostics(c, hist, fields):
    first = c.hold + (3 * c.period if c.moving else 0)
    selected = fields["step"] > first
    cm_error = rms(hist["mirror_dCM"][first:])
    wall_error = rms(fields["wall_normal_rms_over_U"][selected])
    result = dict(
        start_s=first * c.dt,
        end_s=c.steps * c.dt,
        samples=int(selected.sum()),
        peak_sampled_lattice_Mach=fields["max_lattice_Mach"][selected].max(),
        peak_sampled_abs_density_fraction=fields["max_abs_density_fraction"][selected].max(),
        total_fallback_fraction=hist["fallback"][first:].sum() / hist["links"][first:].sum(),
        max_abs_power_increment_defect_J=abs(hist["work_defect_J"][first:]).max(),
        max_abs_wall_mass_error_kg=abs(hist["wall_mass_error_kg"][first:]).max(),
    )
    if c.tunnel:
        result.update(
            mirror_dCM_rms=cm_error,
            mirror_dCL_rms=rms(hist["mirror_dCL"][first:]),
            wall_normal_rms_over_U=wall_error,
            peak_sampled_wall_normal_over_U=fields["wall_normal_max_over_U"][selected].max(),
            passes_tunnel_check=bool(cm_error < 0.01 and wall_error < 0.01),
        )
    return result


def analyze(paths, directory):
    ref = ag.reference(directory)
    table = np.loadtxt(Path(directory) / "naca643418.dat", skiprows=1)
    sound_estimate = np.sqrt(1.4 * 99500.0 / ag.RHO)
    summary = dict(
        experimental_source=dict(
            title="Experimental Database of Gust Induced Stall Flutter",
            creators=["Dimitris Gkiolas", "Marinos Manolesos"],
            year=2026,
            version="v2",
            url=f"https://doi.org/{ag.DOI}",
            license="CC BY 4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            adaptations="Selected static rows, integrated reconstructed moments, fitted "
            "prescribed angles and calculated discrepancies. See docs/agree.md.",
        ),
        reference=ref.report(),
        dynamic_air_estimate=dict(
            pressure_Pa=99500.0,
            gamma=1.4,
            sound_speed_m_s=sound_estimate,
            Mach=ag.SPEED / sound_estimate,
        ),
        post_hoc_reference_harmonics=harmonic_work(ref.angle, ref.cm),
        post_hoc_attached_limit=attached_limit(table, np.deg2rad(ref.static[4][0])),
        runs={},
    )
    curves = {}
    signatures = set()
    for path in paths:
        c, meta, hist, pres, fields = checked(path, ref)
        label = Path(path).name
        sig = json.dumps(meta["case"], sort_keys=True)
        if label in summary["runs"] or sig in signatures:
            raise ValueError(f"duplicate path label or condition at {path}")
        signatures.add(sig)
        for key in ("driver_sha256", "astra_sha256"):
            if summary.setdefault(key, meta[key]) != meta[key]:
                raise ValueError(f"inconsistent {key} across runs")
        entry = dict(
            case=meta["case"],
            series_sha256=meta["series_sha256"],
            steps=c.steps,
            dx_m=c.h,
            dt_s=c.dt,
            steps_per_period=c.period if c.moving else None,
            reynolds=c.speed * ag.CHORD / ag.NU,
            nominal_lattice_Mach=np.sqrt(3) * c.dt * c.speed / c.h,
            lattice_sound_speed_m_s=c.h / (np.sqrt(3) * c.dt),
            molecular_relaxation=0.5 + 3 * ag.NU * c.dt / c.h**2,
            leading_radius_cells=ag.LE_RADIUS * c.n,
            checks=diagnostics(c, hist, fields),
        )
        if c.moving:
            entry["orbit"], curves[label] = orbit(c, ref, hist)
        else:
            entry["static"] = static(c, ref, hist, pres)
        summary["runs"][label] = entry
    return summary, ref, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=ag.DATA)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    summary, ref, curves = analyze(args.results, args.data)
    save_json(args.summary, summary)
    if args.figure:
        from tools.agree_plot import render

        render(summary, ref, curves, args.figure)


if __name__ == "__main__":
    main()
