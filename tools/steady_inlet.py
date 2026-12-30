"""Measure unforced motion, wake phase and work at fixed incidence with no gust.

The first comparison at sixteen cells led to this post hoc analysis. For
every higher resolution use the same two late windows and full spectra.
A narrow peak shared by a wake and a moving wing cannot identify causality.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import detrend

from terra.output import save_json, sha256
from terra.response import dominant, harmonic
from tools.replay_events import audit
from tools.wake_study import read, signals
from tools.wing_matrix import matrix


def peak(t, y):
    """Refine the dominant Hann bin with constant + drift + one sinusoid."""
    row = dominant(t, y)
    f, df = row["bin_Hz"], row["resolution_Hz"]
    if np.std(y) <= np.finfo(float).eps or f / df < 3 or f / df > len(t) / 8:
        return dict(**row, fit=None)

    def residual(w):
        return harmonic(t, y, w)["residual_rms"]

    found = minimize_scalar(
        residual, bounds=(f - 0.77 * df, f + 0.77 * df), method="bounded", options={"xatol": 1e-8}
    )
    if not found.success:
        raise ValueError("single-frequency fit failed")
    return dict(**row, fit=project(t, y, found.x))


def project(t, y, f):
    result = harmonic(t, y, f)
    scale = np.std(detrend(y))
    return dict(
        **result,
        frequency_Hz=f,
        cycles=f * (t[-1] - t[0]),
        variance_explained=1 - (result["residual_rms"] / scale) ** 2 if scale > 1e-16 else None,
    )


def energy(history, frequency):
    """Interpolate endpoint energies and cumulative work to equal phase.

    The late interval ends at the final accepted step. Counting integer fitted
    periods backwards reduces boundary terms. It cannot force a periodic state.
    """
    t = history["time_s"]
    n = int(np.floor((t[-1] - t[0]) * frequency))
    if n < 2:
        return None
    at = t[-1] + np.arange(-n, 1) / frequency
    kinetic = history["kinetic_J"]
    elastic = history["elastic_J"]

    def delta(y):
        return np.diff(np.interp(at, t, y))

    change = delta(kinetic + elastic)
    work = delta(np.cumsum(history["work_J"]))
    loss = delta(np.cumsum(history["damping_J"]))
    defect = change + loss - work
    scale = np.maximum(np.maximum(abs(change), abs(work)), loss)
    return dict(
        cycles=n,
        start_s=at[0],
        end_s=at[-1],
        work_J=work,
        loss_J=loss,
        change_J=change,
        mean_power_W=np.mean(work) * frequency,
        net_change_J=change.sum(),
        max_abs_defect_J=abs(defect).max(),
        scaled_defect=abs(defect).max() / scale.max() if scale.max() else None,
    )


def wake_projection(path, config, w):
    """Resolve vertical-velocity harmonics along the sampled wake at each x."""
    with np.load(path / "wake.npz", allow_pickle=False) as data:
        n = config["steps"]
        idx = data["step"]
        interval = config["wake_interval"]
        if not np.array_equal(idx, np.arange(interval, n + 1, interval)):
            raise ValueError("unexpected wake cadence")
        keep = idx > n // 2
        t = (
            idx[keep]
            * config["lattice_speed"]
            * config["chord_m"]
            / config["speed_m_s"]
            / config["cells_per_chord"]
        )
        if np.max(np.diff(t)) * w >= 0.5:
            raise ValueError("undersampled wake")
        v = data["samples"][keep, ..., 2].astype(float) / config["speed_m_s"]
        if (
            v.shape != (len(t), len(data["x_m"]), len(data["y_m"]), len(data["z_m"]))
            or not np.isfinite(v).all()
        ):
            raise ValueError("missing wake velocity")
        rows = []
        # Project every probe independently. Equal weights at the sampled
        # stations give a probe statistic, not a domain energy integral.
        co = np.column_stack(
            [np.ones_like(t), t - t.mean(), np.sin(2 * np.pi * w * t), np.cos(2 * np.pi * w * t)]
        )
        for j, x in enumerate(data["x_m"]):
            u = v[:, j].reshape(len(t), -1)
            fit = np.linalg.lstsq(co, u, rcond=None)[0]
            dc = np.linalg.lstsq(co[:, :2], u, rcond=None)[0]
            den = np.sum((u - co[:, :2] @ dc) ** 2)
            y = fit[2:].reshape(2, v.shape[2], v.shape[3])
            mean = y.mean(axis=1, keepdims=True)
            power = np.sum(y**2)
            rows.append(
                dict(
                    x_c=x / config["chord_m"],
                    frequency_Hz=w,
                    rms_amplitude_over_U=np.sqrt(power / u.shape[1]),
                    variance_explained=1 - np.sum((u - co @ fit) ** 2) / den if den else None,
                    span_varying_fraction=np.sum((y - mean) ** 2) / power if power else None,
                )
            )
    return rows


def inspect(folder, cfg):
    """Use every physical endpoint, including both fluid and structural work."""
    path = Path(folder)
    meta = read(path, "metadata")
    status = read(path, "status")
    summary = read(path, "summary")
    if (
        status["status"] != "complete"
        or status["samples"] != cfg["steps"]
        or read(path, "case") != cfg
        or cfg.get("gust_amplitude_m_s", 0)
        or cfg["ramp_steps"] * 2 >= cfg["steps"]
    ):
        raise ValueError(f"need a matched zero-gust trajectory in {path}")
    checked = signals(path, cfg)
    flexible = cfg["kind"] == "wing"
    with (path / "history.csv").open() as f:
        names = f.readline().strip().split(",")
        a = np.loadtxt(f, delimiter=",")
    if not np.isfinite(a).all() or a.shape != (cfg["steps"], len(names)):
        raise ValueError("invalid physical history")
    v = dict(zip(names, a.T))
    i = len(a) // 2
    if np.any(v["gust_m_s"] != 0) or not np.allclose(
        v["inlet_m_s"][i:], cfg["speed_m_s"], rtol=0, atol=1e-10
    ):
        raise ValueError("inlet changes in the late interval")
    v["external_CL"] = v.get("CL_exterior_estimate", v["CL"])
    channels = ["CL", "external_CL", "wake_z_m_s", "upper_p_Pa", "upstream_z_m_s"]
    if flexible:
        channels += ["tip_z_m", "twist_deg", "root_bending_Nm"]
    h = {k: x[i:] for k, x in v.items()}
    t = h["time_s"]
    measures = {k: peak(t, h[k]) for k in channels}
    half = {
        k: [peak(t[j], h[k][j]) for j in np.array_split(np.arange(len(t)), 2)] for k in channels
    }
    # Determine the shared frequency from the load actually applied to Terra.
    # Record independent external and response peaks before this projection.
    common = measures["CL"]["fit"]
    duration = t[-1] - t[0]
    projection = {}
    w = common["frequency_Hz"] if common else None
    if w and w * duration >= 4:
        for key in channels:
            data = project(t, h[key], w)
            data["phase_relative_to_raw_lift_deg"] = (
                data["phase_deg"] - common["phase_deg"] + 180
            ) % 360 - 180
            projection[key] = data
    else:
        w = None
    selected = np.unique(np.linspace(0, len(t) - 1, 600, dtype=int))
    # Include spectra for several observed channels and a trace for plotting.
    fft_hz = np.fft.rfftfreq(len(t), t[1] - t[0])
    keep = fft_hz <= 200
    window = np.hanning(len(t))
    spectra = {"frequency_Hz": fft_hz[keep]}
    trace = {"time_s": t[selected]}
    for k in ["CL", "external_CL", "wake_z_m_s"] + (["tip_z_m"] if flexible else []):
        spectra[k] = 2 * abs(np.fft.rfft(detrend(h[k]) * window))[keep] / window.sum()
        trace[k] = h[k][selected]
    return dict(
        run=path.name,
        case=cfg,
        source_sha256=meta["astra_sha256"],
        sha256={
            k: sha256(path / k) for k in ["case.json", "metadata.json", "history.csv", "wake.npz"]
        },
        dry_Hz=meta.get("dry_clamped_first_Hz"),
        mean_lift=checked["exterior_CL"]["mean"],
        energy_balance=checked.get("relative_energy_error"),
        max_lattice_mach=summary["max_lattice_mach"],
        max_sgs_ratio=summary["max_sgs_ratio"],
        peak_density_departure=summary["peak_density_departure"],
        peak_tip_m=summary.get("peak_tip_m"),
        max_slip_rms_m_s=summary.get("max_slip_rms_m_s"),
        stations=meta["probe_xyz_m"],
        peaks=measures,
        halves=half,
        Strouhal=w * cfg["chord_m"] / cfg["speed_m_s"] if w else None,
        common=projection,
        periods=energy(h, w) if flexible and w else None,
        wake=wake_projection(path, cfg, w) if w else None,
        spectrum=spectra,
        trace=trace,
    )


def fixed_frequency_comparison(root, moving, rigid):
    """Compare matched records at the moving-wing lift frequency without a new peak search."""
    if moving["source_sha256"] != rigid["source_sha256"]:
        raise ValueError("unmatched ASTRA builds")
    original = dict(moving["case"])
    for key in (
        "modes",
        "zeta_first",
        "material",
        "controls",
        "displaced_mass",
        "checkpoint_every",
        "link_retry",
    ):
        original.pop(key, None)
    if original.pop("kind") != "wing":
        raise ValueError("expected a flexible wing")
    # Thread count can vary, but the clocks and physical controls must match.
    fixed = dict(rigid["case"])
    for case in (fixed, original):
        case.pop("threads", None)
    if fixed != dict(original, kind="rigid-wing"):
        raise ValueError("mismatched fixed-wing control")
    if "CL" not in moving["common"]:
        return None
    freq = moving["common"]["CL"]["frequency_Hz"]
    traces = {}
    clock = None
    for name, item in (("moving", moving), ("fixed", rigid)):
        path = root / item["run"] / "history.csv"
        if sha256(path) != item["sha256"]["history.csv"]:
            raise ValueError("history changed after the spectral analysis")
        with path.open() as handle:
            keys = handle.readline().strip().split(",")
            columns = [keys.index(q) for q in ("time_s", "CL", "wake_z_m_s")]
            d = np.loadtxt(handle, delimiter=",", usecols=columns, ndmin=2)
        if len(d) != original["steps"] or not np.isfinite(d).all():
            raise ValueError("incomplete signal")
        t, cl, wake = d[len(d) // 2 :].T
        if clock is not None and not np.array_equal(t, clock):
            raise ValueError("different accepted clocks")
        clock = t
        traces[name] = {}
        halves = np.array_split(np.arange(len(t)), 2)
        for k, values in [("CL", cl), ("wake_z_m_s", wake)]:
            fit = project(t, values, freq)
            if name == "moving" and not np.isclose(
                fit["amplitude"], item["common"][k]["amplitude"], rtol=1e-9, atol=1e-14
            ):
                raise ValueError("moving projection disagrees with stored amplitude")
            traces[name][k] = dict(
                full=fit, halves=[project(t[j], values[j], freq) for j in halves]
            )
    ratios = {}
    for k in ("CL", "wake_z_m_s"):
        amplitude = traces["moving"][k]["full"]["amplitude"]
        ratios[k] = (
            traces["fixed"][k]["full"]["amplitude"] / amplitude if amplitude > 1e-14 else None
        )
    return dict(frequency_Hz=freq, fixed_over_moving=ratios, **traces)


def collect(root, levels, retries=False, refill=False):
    if refill and not retries:
        raise ValueError("use --retries with --refill")
    items, comparisons, failed = {}, {}, {}
    for wall in ["diffuse", "sharp"]:
        for n in levels:
            generated = matrix([n], [], 5, wall=wall, boundary="radiation", collision="recursive")
            prefix = ("sharp-" if wall == "sharp" else "") + "rec-rad-separated-wake"
            options = ["", "-half-dt", "-large"] + (["-skin"] if wall == "sharp" else [])
            for option in options:
                group = f"{wall}-{n}{option}"
                for rigid in [False, True]:
                    k = prefix + ("-rigid" if rigid else "") + option + f"-{n}"
                    paths = [
                        root / (k + suffix)
                        for suffix in ["", "-one"]
                        if (root / (k + suffix) / "status.json").is_file()
                    ]
                    if len(paths) > 1:
                        raise ValueError(f"multiple records for {k}")
                    if not paths:
                        continue
                    path = paths[0]
                    cfg = generated[k]
                    if path.name.endswith("-one"):
                        cfg = dict(cfg, threads=1)
                    status = read(path, "status")
                    if status["status"] == "failed":
                        if read(path, "case") != cfg:
                            raise ValueError(f"failed case differs from planned input at {path}")
                        failed[k] = dict(accepted=status["samples"], error=status["error"])
                        if retries and not rigid and wall == "sharp":
                            recovered = path.with_name("recovered-" + path.name)
                            if (recovered / "status.json").is_file():
                                again = read(recovered, "status")
                                if again["status"] == "failed":
                                    failed["recovered-" + k] = dict(
                                        accepted=again["samples"], error=again["error"]
                                    )
                                    corrected = path.with_name("fixed-" + path.name)
                                    if refill and (corrected / "status.json").is_file():
                                        from tools.refill_check import refill_replay

                                        complete = path.with_name("recovered-fixed-" + path.name)
                                        event, check = refill_replay(
                                            path, recovered, corrected, complete, cfg
                                        )
                                        items[group] = dict(
                                            **inspect(complete, dict(cfg, link_retry=True)),
                                            recovery=event,
                                            refill_check=check,
                                        )
                                if again["status"] == "complete":
                                    event = audit(path, recovered, cfg)
                                    items[group] = dict(
                                        **inspect(recovered, dict(cfg, link_retry=True)),
                                        recovery=event,
                                    )
                    if status["status"] != "complete":
                        continue
                    items[group + ("-rigid" if rigid else "")] = inspect(path, cfg)
                if group in items and group + "-rigid" in items:
                    m, r = items[group], items[group + "-rigid"]
                    if m["source_sha256"] != r["source_sha256"]:
                        raise ValueError(f"unmatched flow engine at {group}")
                    comparisons[group] = dict(
                        raw_lift_rms_ratio=m["peaks"]["CL"]["std"] / r["peaks"]["CL"]["std"]
                        if r["peaks"]["CL"]["std"]
                        else None,
                        change_in_mean_CL=m["mean_lift"] - r["mean_lift"],
                        at_moving_frequency=fixed_frequency_comparison(root, m, r),
                    )
    return dict(items=items, comparisons=comparisons, failed=failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--levels", nargs="+", type=int, default=[16, 24, 32])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--retries",
        action="store_true",
        help="include audited wall-event replays, preserving failures",
    )
    p.add_argument(
        "--refill",
        action="store_true",
        help="verify and include corrected refill builds from step zero",
    )
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    data = collect(args.runs, args.levels, args.retries, args.refill)
    if not data["items"]:
        p.error("no completed cases at these resolutions")
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "steady-inlet.json", data)
    if args.plot:
        from tools.steady_plot import plot

        plot(data, args.out / "steady-inlet.png")


if __name__ == "__main__":
    main()
