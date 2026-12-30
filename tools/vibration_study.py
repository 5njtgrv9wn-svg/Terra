"""Audit paired physical cuts with independent motion and force fits.

The reduction of coherent tip motion, the peak over the complete trajectory
and the price in static compliance are intentionally kept separate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.evolution_audit import audit, read


def fit(t, x, frequency):
    """Solve for the sine and cosine in the SI histories, independently of the recorder."""
    t, x = np.asarray(t), np.asarray(x)
    if (
        t.ndim != 1
        or len(t) < 8
        or len(x) != len(t)
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
        or not np.all(np.diff(t) > 0)
        or not (frequency * np.max(np.diff(t)) < 0.5 and frequency * np.ptp(t) >= 1)
    ):
        raise ValueError("expected at least one resolved cycle")
    phase = 2 * np.pi * frequency * t
    basis = np.column_stack([np.ones_like(t), (t - t[0]) / np.ptp(t), np.sin(phase), np.cos(phase)])
    flat = x.reshape(len(t), -1)
    values, _, rank, _ = np.linalg.lstsq(basis, flat, rcond=None)
    if rank != 4:
        raise ValueError("unresolved fit")
    residual = (flat - basis @ values).reshape(x.shape)
    return (values[2] + 1j * values[3]).reshape(x.shape[1:]), residual


def motion(path, wing):
    """Cross-check the summed nodal projection against the load integrated by the flow."""
    meta, summary, status = (read(path, k) for k in ["metadata", "summary", "status"])
    f = wing["gust_frequency_Hz"]
    n = wing["steps"]
    dt = wing["chord_m"] * wing["lattice_speed"] / (wing["cells_per_chord"] * wing["speed_m_s"])
    if status["status"] != "complete" or status["samples"] != n or read(path, "case") != wing:
        raise ValueError("inconsistent source wing")
    names = ["step", "time_s", "ratio", "tip_z_m", "lift_N", "root_bending_Nm", "energy_error_J"]
    with (path / "history.csv").open() as stream:
        cols = stream.readline().strip().split(",")
        if "min_separation_ratio" in cols:
            names.append("min_separation_ratio")
        arr = np.loadtxt(stream, delimiter=",", usecols=[cols.index(k) for k in names])
    if (
        not np.isfinite(arr).all()
        or not np.array_equal(arr[:, 0], np.arange(1, n + 1))
        or not np.allclose(arr[:, 1], dt * arr[:, 0], rtol=1e-11, atol=1e-13)
        or np.min(arr[:, 2]) < 0
        or np.max(arr[:, 2]) > 1
    ):
        raise ValueError("missing or unconverged physical steps")
    win = arr[n // 2 :]
    z, r = fit(win[:, 1], win[:, 3:6], f)
    halves = [abs(fit(s[:, 1], s[:, 3], f)[0]) for s in np.array_split(win, 2)]
    with np.load(path / "harmonic-load.npz") as d:
        if (
            int(d["samples"]) != len(win)
            or d["frequency_Hz"] != f
            or int(d["first_step"]) != win[0, 0]
            or int(d["last_step"]) != n
            or not np.isclose(d["dt_s"], dt, rtol=1e-12, atol=0)
        ):
            raise ValueError("load projection covers a different interval")
        loads = d["load_N"]
        norm = np.linalg.norm(loads)
        dz = np.sum(loads[:, 2]) - z[1]
        variation, residual = (float(d[k + "_squared_N2"]) for k in ["variation", "residual"])
        if (
            not np.isfinite([norm, variation, residual, abs(dz)]).all()
            or norm <= 0
            or not (0 <= residual <= variation and variation > 0)
            or abs(dz) > 1e-9 * max(abs(z[1]), norm)
        ):
            raise ValueError("projected nodal force does not recover the measured lift")
    with np.load(path / "fields.npz") as d:
        use = d["step"] >= win[0, 0]
        step = d["step"][use]
        force = d["force"][use]
        if not np.allclose(force[:, :, 2].sum(axis=1), arr[step - 1, 4], rtol=1e-9, atol=1e-13):
            raise ValueError("saved force snapshots do not recover lift")
        qs = fit(dt * step, force, f)[0]
        stress = d["peak_von_mises"]
        i, j = np.unravel_index(np.argmax(stress), stress.shape)
        active = d["cell_ids"]
        peak_id, peak_step = int(active[j]), int(d["step"][i])
        if not (
            np.isclose(
                stress[i, j], summary.get("snapshot_peak_stress_Pa", summary["peak_stress_Pa"])
            )
            and np.isclose(np.max(abs(arr[:, 3])), summary["peak_tip_m"], rtol=1e-11, atol=0)
        ):
            raise ValueError("reported stress or tip peak disagrees with field history")
    metrics = dict(
        cells=len(active),
        mass_kg=meta["structural_mass_kg"],
        dry_Hz=meta["dry_clamped_first_Hz"],
        peak_stress_Pa=summary.get("snapshot_peak_stress_Pa", summary["peak_stress_Pa"]),
        stress_cell_id=peak_id,
        stress_step=peak_step,
        peak_tip_m=summary["peak_tip_m"],
        peak_bending_Nm=max(abs(arr[:, 5])),
        tip_m=abs(z[0]),
        lift_N=abs(z[1]),
        bending_Nm=abs(z[2]),
        tip_phase_deg=np.angle(z[0], deg=True),
        lift_phase_deg=np.angle(z[1], deg=True),
        phase_tip_minus_lift_deg=np.angle(z[0] * z[1].conjugate(), deg=True),
        tip_half_windows_m=halves,
        tip_residual_rms_m=np.sqrt(np.mean(r[:, 0] ** 2)),
        lift_residual_rms_N=np.sqrt(np.mean(r[:, 1] ** 2)),
        nodal_residual=np.sqrt(residual / variation),
        resultant_error_N=abs(dz),
        saved_load_samples=len(step),
        snapshot_load_difference=np.linalg.norm(qs - loads) / norm,
        endpoint_load_samples=len(win),
        peak_ratio=max(arr[:, 2]),
        peak_energy_error_J=np.max(abs(arr[:, 6])),
        sha256={k: sha256(path / k) for k in ["fields.npz", "history.csv", "harmonic-load.npz"]},
    )
    if len(active) < np.prod(wing["shape"]):
        if names[-1] != "min_separation_ratio" or min(arr[:, -1]) <= 0:
            raise ValueError("cut wing requires a positive separation check at every step")
        k = arr[:, -1].argmin()
        if not (
            k + 1 == summary["min_separation_step"]
            and arr[k, -1] == summary["min_separation_ratio"]
        ):
            raise ValueError("minimum separation history disagrees with summary")
        metrics.update(min_separation_ratio=arr[k, -1], min_separation_step=int(k + 1))
    return metrics, active


def group(path, source, baseline, cfg):
    report, fields = audit(path, source)
    wing = fields["wing"]
    recipe = read(path, "case")
    design = recipe["design"]
    freq = design.get("response_Hz")
    if (
        wing != cfg
        or design.get("first_step", wing["steps"] // 2 + 1) != wing["steps"] // 2 + 1
        or freq is not None
        and freq != wing["gust_frequency_Hz"]
    ):
        raise ValueError("different comparison intervals, source, or frequencies")
    rows = []
    previous = baseline
    for rec, info in zip(report["cycles"], read(path, "summary")["history"]):
        k = rec["cycle"]
        cut = path / f"design-{k:03d}"
        flow = path / f"flow-{k:03d}"
        metrics, active = motion(flow, wing)
        if rec["same_history_as_prior"] and (info["removed"] or info["regrown"]):
            raise ValueError("unchanged response after mesh change")
        metrics.update(
            cycle=k,
            removed=info["removed"],
            restored=info["regrown"],
            volume_fraction=rec["volume_fraction"],
            baseline_energy_fraction_removed=rec["baseline_energy_fraction_removed"],
            compliance_ratio=rec["compliance_ratio_to_full_at_new_loads"],
            load_change=info["load_change_relative"],
            step_density_change=info["final_density_change"],
        )
        if freq is not None:
            producer = read(cut, "metadata")["harmonic_fit"]
            pred = read(cut, "summary")["harmonic"]
            if (
                producer["load_sha256"] != previous["sha256"]["harmonic-load.npz"]
                or producer["samples"] != previous["endpoint_load_samples"]
                or not np.allclose(
                    [previous["tip_m"], metrics["tip_m"], pred["cut_tip_m"]],
                    [
                        info["prior_harmonic_tip_m"],
                        info["coupled_harmonic_tip_m"],
                        info["frozen_cut_harmonic_tip_m"],
                    ],
                    rtol=1e-10,
                    atol=1e-15,
                )
            ):
                raise ValueError("inconsistent harmonic prediction or replay")
            metrics["predicted"] = pred
        rows.append(metrics)
        previous = metrics
    return dict(design=design, cycles=rows), active


def study(source, harmonic, regular):
    cfg = read(source, "case")
    base, ids = motion(source, cfg)
    rows = {"original": base, "wing": cfg}
    final = []
    for name, path in [("harmonic", harmonic), ("static", regular)]:
        rows[name], active = group(path, source, base, cfg)
        final.append(active)
    left, right = rows["harmonic"], rows["static"]

    def comparable(r):
        opt = dict(r["design"]["design"])
        opt.pop("iterations")
        return opt, r["design"].get("spars", []), r["design"].get("ribs", [])

    if (
        len(left["cycles"]) != len(right["cycles"])
        or comparable(left) != comparable(right)
        or "response_Hz" not in left["design"]
        or "response_Hz" in right["design"]
    ):
        raise ValueError("expected matched designs at a common budget")
    with np.load(source / "fields.npz") as d:
        vol = d["volume"]
        if not np.array_equal(ids, np.arange(len(vol))):
            raise ValueError("source ID mismatch")
        for name, idx in zip(["harmonic", "static"], final):
            mask = np.zeros(len(ids), dtype=int)
            mask[idx] = 1
            rows[name]["through_thickness_cells"] = mask.reshape(cfg["shape"]).sum(axis=2)
        different = np.setxor1d(*final)
        rows["final_difference"] = dict(
            cells=len(different),
            volume_fraction=vol[different].sum() / vol.sum(),
            harmonic_only=np.setdiff1d(final[0], final[1]),
            static_only=np.setdiff1d(final[1], final[0]),
        )
    return rows


def table(data):
    lines = [
        "| Specimen | Mass (g) | Dry (Hz) | Fitted tip (mm) | Peak tip (mm) | Sampled peak stress (kPa) | Compliance / full | Removed / restored |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ["original", "harmonic", "static"]:
        for r in [data[k]] if k == "original" else data[k]["cycles"]:
            label = k.capitalize()
            change = "—"
            if k != "original":
                label += f" {r['cycle']}"
                change = f"{r['removed']} / {r['restored']}"
            lines.append(
                f"| {label} | {1e3 * r['mass_kg']:.4f} | {r['dry_Hz']:.3f} | {1e3 * r['tip_m']:.4f} "
                f"| {1e3 * r['peak_tip_m']:.4f} | {1e-3 * r['peak_stress_Pa']:.3f} "
                f"| {r.get('compliance_ratio', 1):.4f} | {change} |"
            )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--harmonic", type=Path)
    p.add_argument("--static", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    if a.study:
        data = json.loads(a.study.read_text())
    elif all((a.source, a.harmonic, a.static)):
        data = study(a.source, a.harmonic, a.static)
    else:
        p.error("supply three run directories or a saved study")
    a.out.mkdir(parents=True, exist_ok=False)
    save_json(a.out / "vibration.json", data)
    (a.out / "table.md").write_text(table(data))
    if a.plot:
        from tools.vibration_plot import plot

        plot(data, a.out / "vibration.png")


if __name__ == "__main__":
    main()
