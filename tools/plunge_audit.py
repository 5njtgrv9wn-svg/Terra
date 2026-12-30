"""Verify completed plunge archives and export compact measured comparisons."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from terra.coupling import Controls
from terra.output import save_json, sha256
from terra.plunge import Plunge
from terra.plunge_image import IMAGE_FIELDS, IMAGE_HISTORY, image_report, root_index
from terra.plunge_response import compare, driven, transfer


def _check_close(x, y, label, atol=1.0e-11, rtol=1.0e-8):
    a, b = np.asarray(x), np.asarray(y)
    if a.shape != b.shape or not np.allclose(a, b, rtol=rtol, atol=atol):
        raise ValueError(f"inconsistent plunge {label}")


def _check_comparison(new, old, label="comparison"):
    """Verify secondary stations, window choices and references as well as the main fit."""
    if isinstance(new, dict):
        if not isinstance(old, dict) or set(new) != set(old):
            raise ValueError(f"inconsistent plunge {label} fields")
        for k, v in new.items():
            _check_comparison(v, old[k], f"{label} {k}")
    elif new is None or isinstance(new, (str, bool)):
        if type(new) is not type(old) or new != old:
            raise ValueError(f"inconsistent plunge {label}")
    else:
        _check_close(new, old, label)


def check_fields(c, history, data):
    """Recover modal coordinates from measured wall motion and verify reactions."""
    d = c.dynamics()
    step = (
        np.linspace(1, c.steps, c.snapshots, dtype=int) if c.snapshots > 1 else np.array([c.steps])
    )
    idx = step - 1
    for key, expected in [("points", d.points), ("faces", d.faces), ("step", step)]:
        if not np.array_equal(data[key], expected):
            raise ValueError(f"unexpected plunge {key}")
    u, v, f = [data[k] for k in ("u", "v", "force")]
    for a in (u, v, f):
        if a.shape != (c.snapshots, len(d.points), 3) or not np.isfinite(a).all():
            raise ValueError("invalid plunge vector archive")
    nx, _, nz = c.flow_options["shape"]
    for key in ("velocity", "pressure", "nu_sgs", "vorticity_y", "elastic_J"):
        a = data[key]
        expected = (c.snapshots, nx, nz, 3) if key == "velocity" else (c.snapshots, nx, nz)
        if key == "elastic_J":
            expected = (c.snapshots, len(d.faces))
        if a.shape != expected or not np.isfinite(a).all():
            raise ValueError(f"invalid plunge {key}")
    velocity = data["velocity"]
    curl = np.gradient(velocity[..., 0], c.dx, axis=2) - np.gradient(velocity[..., 2], c.dx, axis=1)
    _check_close(curl, data["vorticity_y"], "slice vorticity")
    _check_close(
        f.sum(axis=1),
        np.column_stack([history[k][idx] for k in ("drag_N", "side_N", "lift_N")]),
        "force totals",
    )
    endpoint = c.dt * (f * v).sum(axis=(1, 2))
    _check_close(
        endpoint,
        history["ib_body_J"][idx] + c.dt * history["coupling_power_gap_W"][idx],
        "coupled endpoint work",
        atol=1.0e-14,
    )
    _check_close(data["elastic_J"].sum(axis=1), history["elastic_J"][idx], "cell energies")

    # Reconstruct rather than trust archived modal coordinates. The support
    # velocity and displacement are in the lab frame, the mode is normal.
    def recover(field, key):
        flex = field.copy()
        flex[:, :, 2] -= history[key][idx, None]
        if d.count:
            fit, _, rank, _ = np.linalg.lstsq(d.phi, (flex @ d.normal).T, rcond=None)
            if rank < d.count:
                raise ValueError("wall samples cannot recover every elastic coordinate")
            modal = fit.T
        else:
            modal = np.empty((len(step), 0))
        _check_close((modal @ d.phi.T)[:, :, None] * d.normal, flex, "modal " + key)
        return modal

    q = recover(u, "root_z_m")
    rate = recover(v, "root_velocity_m_s")
    vertical = history["root_velocity_m_s"][idx]
    accel = history["root_acceleration_m_s2"][idx]
    alpha = (f @ d.normal) @ d.phi - accel[:, None] * d.cross - d.k * q - d.d * rate
    reaction = d.mass * accel + alpha @ d.cross - f[:, :, 2].sum(axis=1)
    _check_close(reaction, history["root_force_N"][idx], "reaction", atol=1.0e-8)
    kinetic = 0.5 * ((rate**2).sum(1) + 2 * vertical * (rate @ d.cross) + d.mass * vertical**2)
    _check_close(kinetic, history["kinetic_J"][idx], "absolute kinetic energy")
    _check_close(0.5 * (q**2 @ d.k), history["elastic_J"][idx], "modal energy")
    local = 0.5 * np.einsum("fi,eij,fj->fe", q, d.cell_stiffness, q)
    _check_close(local, data["elastic_J"], "local elastic energy", atol=1.0e-15)
    leading = u[:, d.cells[1], :]
    twist = np.arctan((u[:, -1, :] - leading) @ d.normal / c.plate.chord_m)
    _check_close(np.degrees(twist), history["tip_twist_deg"][idx], "tip twist")
    tip, near = (
        d.plate.shapes([c.plate.chord_m / 2] * 2, [c.plate.span_m, c.plate.span_m * 0.95], d.count)
        * d.normal[2]
    )
    _check_close(q @ tip, history["relative_tip_m"][idx], "midchord tip")
    _check_close(q @ near + history["root_z_m"][idx], history["near_z_m"][idx], "near-tip station")
    gradient = np.hypot(q @ d.slope_x.T, q @ d.slope_y.T)
    _check_close(gradient.max(axis=1), history["max_slope"][idx], "maximum slope")
    # The linear transverse field alone stretches a spanwise line. This is a
    # kinematics check, never an inferred membrane strain or constitutive law.
    panel_lines = (u + d.points).reshape(c.snapshots, c.wall_cells[0] + 1, c.wall_cells[1] + 1, 3)
    line_lengths = np.linalg.norm(np.diff(panel_lines, axis=2), axis=-1).sum(axis=-1)
    extra = {}
    if c.root_image:
        for key in IMAGE_HISTORY:
            if not np.isfinite(history[key]).all():
                raise ValueError("invalid reflected force record")
        fields = dict(velocity=velocity, pressure=data["pressure"])
        for key in IMAGE_FIELDS:
            field = data[key]
            shape = velocity.shape if key == "image_velocity" else velocity.shape[:3]
            if field.shape != shape or not np.isfinite(field).all():
                raise ValueError("invalid reflected slice " + key)
            fields[key] = field
        extra["root_image"] = image_report(
            c, history, ({k: v[i] for k, v in fields.items()} for i in range(c.snapshots))
        )
    return dict(
        frames=len(idx),
        max_reaction_difference_N=np.max(abs(reaction - history["root_force_N"][idx])),
        max_kinetic_difference_J=np.max(abs(kinetic - history["kinetic_J"][idx])),
        max_span_extension_m=float(line_lengths.max() - c.plate.span_m),
        max_slope_frame=float(gradient.max()),
        **extra,
    )


def marker_forces(c, nodal):
    """Invert the adjoint of one midpoint marker per rectangular wall cell.

    In each direction a node receives half of each adjacent marker load.
    Starting at an edge makes this a forward substitution. The opposite
    edge supplies an independent consistency condition in each direction.
    """
    nx, ny = c.wall_cells
    nodes = nodal.reshape(len(nodal), nx + 1, ny + 1, 3)
    along = 2 * nodes[:, :-1]
    for i in range(1, nx):
        along[:, i] -= along[:, i - 1]
    cells = 2 * along[:, :, :-1]
    for j in range(1, ny):
        cells[:, :, j] -= cells[:, :, j - 1]
    check = np.zeros_like(nodes)
    for i in range(2):
        for j in range(2):
            check[:, i : i + nx, j : j + ny] += 0.25 * cells
    _check_close(nodes, check, "marker transfer", atol=1.0e-13)
    return cells


def span_lift(c, h, steps, cells, comparison):
    """Estimate mean lift on strips with the actual, unevenly sampled phases."""
    idx = steps - 1
    t = h["time_s"][idx]
    strips = cells[..., 2].sum(axis=1) * c.wall_cells[1] / c.lift_unit_N
    _check_close(strips.mean(axis=1), h["CL"][idx], "span-integrated lift")
    reports = {}
    for name, window in comparison["windows"].items():
        keep = (t >= window["first_s"]) & (t <= window["last_s"])
        if not keep.any():
            continue
        phase = 2 * np.pi * c.motion.frequency_Hz * t[keep]
        samples = strips[keep]
        modes = [np.ones_like(phase)]
        estimates = {}
        for harmonic in range(6):
            if harmonic:
                modes.extend((np.cos(harmonic * phase), np.sin(harmonic * phase)))
            if harmonic not in (0, 1, 3, 5) or len(modes) >= len(phase):
                continue
            basis = np.column_stack(modes)
            if np.linalg.cond(basis) > 1.0e4:
                continue
            mean = np.linalg.lstsq(basis, samples, rcond=None)[0][0]
            estimates[str(harmonic)] = dict(
                strip_CL=mean,
                integrated_CL=mean.mean(),
                difference_from_history=mean.mean() - window["mean_CL"],
            )
        reports[name] = dict(frames=len(samples), by_harmonic_order=estimates)
    return reports


def section_report(c, h, data, comparison):
    """Separate startup compression from the actual fitted window on saved planes."""
    idx = data["step"] - 1
    pressure = data["pressure"]
    velocity = data["velocity"]
    density = pressure * (3 * (c.dt / c.dx) ** 2 / c.rho_kg_m3)
    average = density.mean(axis=(1, 2))
    centered = density - average[:, None, None]
    speed = np.linalg.norm(velocity, axis=-1)
    outlet = velocity[:, -1, :, 0]
    ratio = data["nu_sgs"] / c.flow_options["nu"]

    def report(keep):
        return dict(
            frames=int(keep.sum()),
            peak_Mach=speed[keep].max() * np.sqrt(3) * c.dt / c.dx,
            peak_relative_density=abs(density[keep]).max(),
            peak_plane_mean_density_shift=abs(average[keep]).max(),
            peak_centered_relative_density=abs(centered[keep]).max(),
            mean_relative_density_shift=average[keep].mean(),
            peak_sgs_ratio=ratio[keep].max(),
            min_outlet_ux_U=outlet[keep].min() / c.reference_speed_m_s,
            negative_outlet_fraction=(outlet[keep] < 0).mean(),
        )

    result = {"whole": report(np.ones(len(idx), dtype=bool))}
    if comparison is not None:
        w = comparison["windows"]["all"]
        keep = (h["time_s"][idx] >= w["first_s"]) & (h["time_s"][idx] <= w["last_s"])
        if keep.any():
            result["fit_window"] = report(keep)
    return result


def _work(h, dt, keep=slice(None)):
    """Separate physical structural work from the split wall projection."""
    wall = h["ib_body_J"][keep]
    touched = h["ib_fluid_J"][keep]
    scale = max(abs(wall).max(), abs(touched).max())
    if max(wall + touched) > max(1.0e-15, scale * 1.0e-9):
        raise ValueError("positive energy production during immersed projection")
    out = {k: h[k][keep].sum() for k in ("root_work_J", "work_J", "loss_J", "base_quadrature_J")}
    return dict(
        **out,
        endpoint_body_J=wall.sum(),
        fluid_correction_J=touched.sum(),
        projection_loss_J=-np.sum(wall + touched),
        absolute_coupling_work_gap_J=dt * abs(h["coupling_power_gap_W"][keep]).sum(),
    )


def base_response(c, acceleration):
    """Elastic tip motion due solely to the driven base at the same preload.

    The average-acceleration equations imply the discrete derivative
    D = 2/dt * (1-z^-1)/(1+z^-1). Multiply (D^2+d D+k) q = -b h''
    by (1+z^-1)^2, starting at zero displacement, velocity and acceleration.
    """
    d = c.dynamics()
    g = 2 / c.dt
    tip = d.plate.shapes([c.plate.chord_m / 2], [c.plate.span_m], d.count)[0] * d.normal[2]
    out = np.zeros_like(acceleration, dtype=float)
    for weight, k, loss, b in zip(tip, d.k, d.d, d.cross):
        a = [g * g + loss * g + k, 2 * (k - g * g), g * g - loss * g + k]
        out -= weight * b * lfilter([1.0, 2.0, 1.0], a, acceleration)
    return out


def _driven_mechanics(c, h, comparison, steps, cell_energy):
    """Separate the linear structural response to the two realized load histories."""
    base = base_response(c, h["root_acceleration_m_s2"])
    water = h["relative_tip_m"] - base
    histories = np.column_stack([h["root_z_m"], base, water])
    answers = {}
    for name, w in comparison["windows"].items():
        keep = (h["time_s"] >= w["first_s"]) & (h["time_s"] <= w["last_s"])
        _, amplitudes, _ = transfer(h["time_s"][keep], histories[keep], c.motion.frequency_Hz)
        root = amplitudes[0]
        _check_close(abs(amplitudes[1:].sum()), w["relative_amplitude_m"], "elastic response")
        total = amplitudes.sum() / root
        _check_close(abs(total), w["gain"], "absolute gain")
        ledger = _work(h, c.dt, keep)
        duration = c.dt * np.sum(keep)
        driver = ledger["root_work_J"] / duration
        row = dict(
            root_power_W=driver,
            root_endpoint_power_W=np.mean(h["root_force_N"][keep] * h["root_velocity_m_s"][keep]),
            root_power_coefficient=driver / (c.reference_speed_m_s * c.lift_unit_N),
            water_power_W=ledger["work_J"] / duration,
            projection_loss_W=ledger["projection_loss_J"] / duration,
        )
        for label, z in zip(("base_inertia", "water_load"), amplitudes[1:]):
            ratio = z / root
            row[label] = dict(
                amplitude_m=abs(z), relative_real=ratio.real, relative_imag=ratio.imag
            )
        # Mean over actual field snapshots in the window. Keep the sample count
        # explicit since these are sparser than the physical endpoint records.
        selected = cell_energy[keep[steps - 1]]
        if len(selected) and selected.sum() > 0:
            share = selected.mean(axis=0).reshape(c.wall_cells)
            share /= share.sum()
            row["energy_share"] = dict(
                frames=len(selected),
                span_from_root=share.sum(axis=0),
                chord_from_leading_edge=share.sum(axis=1),
            )
        answers[name] = row
    return answers


def _compact(c, h, comparison):
    if c.condition == "pulse":
        rows = np.unique(np.linspace(0, c.steps - 1, min(481, c.steps), dtype=int))
        signal = dict(
            time_c=h["time_chords"][rows],
            tip_relative_m=h["relative_tip_m"][rows],
            balance_N=-h["root_force_N"][rows],
        )
        row = comparison["windows"]["all"]
        if row["balance"] is not None:
            # Dominant remaining frequencies after the pulse without masking
            # high-frequency balance or lattice-pressure content.
            t = h["time_s"]
            keep = t >= row["first_s"]
            y = h["root_force_N"][keep]
            amp = abs(np.fft.rfft(np.hanning(len(y)) * (y - y.mean())))
            f = np.fft.rfftfreq(len(y), c.dt)
            peaks = np.where((amp[1:-1] > amp[:-2]) & (amp[1:-1] >= amp[2:]))[0] + 1
            strongest = peaks[np.argsort(amp[peaks])[::-1][:5]]
            signal.update(
                balance_peak_Hz=f[strongest], balance_spectral_magnitude=amp[strongest] / max(amp)
            )
        return signal

    f = c.motion.frequency_Hz
    t = h["time_s"]
    num = comparison["windows"]["all"]["cycles"]
    phases = np.arange(24) / 24
    end = int(np.floor(t[-1] * f + 1.0e-8))
    x = (end - num + np.arange(num)[:, None] + phases) / f
    # Only average complete cosine cycles within the reported comparison.
    if (end - num) / f + 1.0e-8 * c.dt < t[-1] - num / f:
        x = x[1:]
    if not len(x):
        raise ValueError("no complete cycles aligned with the reference phase")
    signal = dict(phase=phases)
    for key in ("tip_z_m", "root_z_m", "CL", "relative_tip_m"):
        y = np.interp(x, t, h[key])
        signal[key + "_mean"] = y.mean(axis=0)
        signal[key + "_std"] = y.std(axis=0)
    cycles = []
    for times in x:
        keep = (t > times[0] + 1.0e-8 * c.dt) & (t <= times[0] + 1 / f + 1.0e-8 * c.dt)
        item = driven(t[keep], h["root_z_m"][keep], h["tip_z_m"][keep], f)
        cycles.append(
            dict(
                start_s=times[0],
                gain=item["gain"],
                lag_deg=item["lag_deg"],
                mean_CL=h["CL"][keep].mean(),
                work=_work(h, c.dt, keep),
            )
        )
    return dict(cycles=cycles, **signal)


def read(folder, *, allow_pilot=False):
    """Check every accepted step plus independent reconstructions on all frames."""
    path = Path(folder)

    def get(name):
        return json.loads((path / (name + ".json")).read_text())

    case = get("case")
    if case.pop("kind") != "plunge":
        raise ValueError("expected a plunge run")
    c = Plunge(**case)
    status, meta, summary = get("status"), get("metadata"), get("summary")
    if (
        status["status"] != "complete"
        or status["samples"] != c.steps
        or summary["steps"] != c.steps
    ):
        raise ValueError("incomplete plunge run")
    if not summary.get("comparison") and not allow_pilot:
        raise ValueError("short pilot has no comparison window")
    for key, expected in c.flow_options.items():
        value = list(expected) if isinstance(expected, tuple) else expected
        if meta["astra"].get(key) != value:
            raise ValueError("inconsistent flow parameter " + key)
    if meta["specimen"] != asdict(c.plate) or meta["prescribed"] != asdict(c.motion):
        raise ValueError("inconsistent specimen or root motion")
    if bool(meta.get("root_image")) != c.root_image or c.markers != summary["markers"]:
        raise ValueError("inconsistent root image or marker count")
    if c.root_image and (
        meta["root_image"]["twice_root_index"] != root_index(c)
        or meta["root_image"]["half_markers"] * 2 != c.markers
        or meta["root_image"]["plane_y_m"] != 0.0
    ):
        raise ValueError("inconsistent reflection plane")
    _check_close(meta["dt_s"], c.dt, "time step")
    _check_close(meta["reference_force_N"], c.lift_unit_N, "reference force")
    h = np.genfromtxt(path / "history.csv", delimiter=",", names=True, ndmin=1)
    steps = np.arange(1, c.steps + 1)
    if (
        not np.array_equal(h["step"], steps)
        or any(not np.isfinite(h[k]).all() for k in h.dtype.names)
        or h["ratio"].max() > 1
        or h["ratio"].min() < 0
        or np.min(h["iterations"]) < 2
        or np.max(h["iterations"]) > Controls(**c.controls).max_iter
        or not np.array_equal(h["iterations"], h["iterations"].astype(int))
    ):
        raise ValueError("incomplete or unconverged accepted history")
    _check_close(steps * c.dt, h["time_s"], "clock")
    _check_close(steps / c.steps_per_chord, h["time_chords"], "reference time")
    motion = c.motion
    state = [motion(t) for t in h["time_s"]]
    for key, dim in [
        ("root_z_m", "z"),
        ("root_velocity_m_s", "v"),
        ("root_acceleration_m_s2", "a"),
    ]:
        _check_close([getattr(b, dim) for b in state], h[key], key)
    support = np.r_[0.0, h["root_force_N"]]
    root_work = 0.5 * (support[1:] + support[:-1]) * np.diff(np.r_[0.0, h["root_z_m"]])
    _check_close(root_work, h["root_work_J"], "base work", atol=1.0e-17)
    _check_close(h["relative_tip_m"], h["tip_z_m"] - h["root_z_m"], "tip translation")
    _check_close(h["CL"], h["lift_N"] / c.lift_unit_N, "lift convention")
    _check_close(h["CD"], h["drag_N"] / c.lift_unit_N, "drag convention")
    defect = h["kinetic_J"] + h["elastic_J"] - np.cumsum(h["work_J"] + root_work - h["loss_J"])
    _check_close(defect, h["energy_error_J"], "work balance", atol=1.0e-13)
    _check_close(
        defect - np.cumsum(h["base_quadrature_J"]),
        h["corrected_energy_error_J"],
        "base trajectory correction",
        atol=1.0e-13,
    )
    _check_close(h["iterations"].sum(), summary["trials"], "trial count")
    _check_close(h["ratio"].max(), summary["peak_abs_ratio"], "coupling residual")
    for key in (
        "iterations",
        "energy_error_J",
        "corrected_energy_error_J",
        "coupling_power_gap_W",
        "relative_tip_m",
        "tip_z_m",
        "tip_twist_deg",
        "slip_rms_m_s",
        "slip_max_m_s",
    ):
        _check_close(
            np.max(abs(h[key])), summary["peak_abs_" + key], key + " maximum", atol=1.0e-16
        )
    _check_close(h["max_slope"].max(), summary["max_slope"], "maximum slope")
    _check_close(np.mean(h["slip_rms_m_s"] ** 2) ** 0.5, summary["rms_slip_m_s"], "overall slip")
    _check_close(h["iterations"].mean(), summary["mean_trials"], "average iterations")
    for key, value in summary["cumulative"].items():
        _check_close(h[key].sum(), value, key + " integral")
    dyn = c.dynamics()
    _check_close(dyn.plate.Hz[: dyn.count], meta["dry_Hz"], "preloaded frequencies")
    dry = dyn.plate.Hz[0] if not c.rigid else 0.0
    comparison = compare(c, h, dry)
    _check_comparison(comparison, summary["comparison"])
    extra = {}
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        frame_check = check_fields(c, h, data)
        cells = marker_forces(c, data["force"])
        section = section_report(c, h, data, comparison)
        for k in ("peak_Mach", "peak_relative_density", "peak_sgs_ratio"):
            _check_close(section["whole"][k], summary["slice_" + k], "section " + k)
        if c.root_image:
            marker_norm = np.linalg.norm(cells.reshape(len(cells), -1), axis=1)
            even, odd = h["image_even_N"], h["image_odd_N"]
            _check_close(marker_norm, even[data["step"] - 1], "reflected marker norm")
            if np.any(even < 0) or np.any(odd < 0):
                raise ValueError("negative reflected force norm")
            n = np.sqrt(c.markers / 2)
            resultant = np.hypot(np.hypot(h["lift_N"], h["side_N"]), h["drag_N"])
            if np.any(resultant > n * even + 1.0e-13) or np.any(
                abs(h["image_half_lift_split_N"]) > n * odd + 1.0e-13
            ):
                raise ValueError("reflected resultant exceeds its marker bound")
            for key, value in frame_check["root_image"].items():
                _check_close(value, summary["root_image"][key], key, atol=1.0e-15)
        if c.condition == "driven" and comparison is not None:
            extra["span_lift"] = span_lift(c, h, data["step"], cells, comparison)
            extra["mechanics"] = _driven_mechanics(
                c, h, comparison, data["step"], data["elastic_J"]
            )
    return dict(
        label=path.name,
        case=case,
        dt_s=c.dt,
        dx_m=c.dx,
        source_sha256={
            k: v
            for k, v in meta["source_sha256"].items()
            if k.startswith("plunge") or k in ("coupling.py", "interface.py")
        },
        astra_sha256=meta["astra_sha256"],
        astra=meta["astra"],
        specimen=meta["specimen"],
        prescribed=meta["prescribed"],
        reference_speed_m_s=c.reference_speed_m_s,
        reference_force_N=c.lift_unit_N,
        preloaded_Hz=meta["dry_Hz"],
        archive_sha256={
            k: sha256(path / k)
            for k in ("case.json", "fields.npz", "history.csv", "summary.json", "metadata.json")
        },
        runtime_s=status["elapsed_s"],
        frame_check=frame_check,
        section=section,
        summary=summary,
        full_work=_work(h, c.dt),
        signals=_compact(c, h, comparison) if comparison is not None else None,
        **extra,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="permit a short run without response fits")
    args = p.parse_args(argv)
    rows = [read(folder, allow_pilot=args.pilot) for folder in args.runs]
    if len({r["label"] for r in rows}) != len(rows):
        raise ValueError("use distinct run directory names")
    save_json(args.out, rows)
    for r in rows:
        if r["summary"]["comparison"] is None:
            print(r["label"], "accepted pilot", r["frame_check"])
            continue
        x = r["summary"]["comparison"]["windows"]["all"]
        if "gain" in x:
            print(r["label"], x["gain"], x["lag_deg"], x["mean_CL"])
        else:
            print(r["label"], x["balance"]["Sr_c"], x["tip"]["Sr_c"])


if __name__ == "__main__":
    main()
