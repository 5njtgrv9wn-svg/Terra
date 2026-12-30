"""Match periodic 3-D wake measurements with independently fitted lift and motion.

Run as python -m tools.wake_study --runs runs --out NEW --plot. All completed
controls from the wing matrix are included. A new output never replaces a run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.response import dominant, harmonic
from terra.wake import analyze_wake
from tools.wing_matrix import matrix


def read(folder, key):
    return json.loads((folder / (key + ".json")).read_text())


def signals(path, cfg):
    flexible = cfg["kind"] == "wing"
    names = ["step", "time_s", "CL", "CD", "upstream_z_m_s", "lift_N"]
    if flexible:
        names += ["tip_z_m", "ratio", "energy_error_J", "kinetic_J", "elastic_J"]
        if cfg["displaced_mass"]:
            names += ["CL_exterior_estimate", "interior_inertia_lift_N"]
    with (path / "history.csv").open() as f:
        header = f.readline().strip().split(",")
        values = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in names], ndmin=2)
    d = dict(zip(names, values.T))
    dt = cfg["lattice_speed"] * cfg["chord_m"] / cfg["cells_per_chord"] / cfg["speed_m_s"]
    if (
        not np.isfinite(values).all()
        or not np.array_equal(d["step"], np.arange(1, cfg["steps"] + 1))
        or not np.allclose(d["time_s"], dt * d["step"], rtol=1e-11, atol=1e-13)
        or (flexible and (np.min(d["ratio"]) < 0 or np.max(d["ratio"]) > 1))
    ):
        raise ValueError("incomplete or unconverged history")
    scale = cfg["rho_kg_m3"] * cfg["speed_m_s"] ** 2 * cfg["chord_m"] * cfg["span_m"] / 2
    if not np.allclose(d["CL"] * scale, d["lift_N"], rtol=1e-10, atol=1e-13):
        raise ValueError("lift normalization error")
    d["exterior_CL"] = d.get("CL_exterior_estimate", d["CL"])
    physical = d["lift_N"] + d.get("interior_inertia_lift_N", 0)
    if not np.allclose(d["exterior_CL"] * scale, physical, rtol=1e-10, atol=1e-13):
        raise ValueError("displaced mass mismatch")
    idx = cfg["steps"] // 2
    t = d["time_s"][idx:]
    f = cfg["gust_frequency_Hz"]
    if cfg.get("gust_cycles") or cfg["ramp_steps"] > idx:
        raise ValueError("comparison requires the full last half after the ramp")
    out = dict(window_s=[t[0], t[-1]], samples=len(t))
    if flexible:
        e = np.max(d["kinetic_J"] + d["elastic_J"])
        out.update(
            peak_tip_m=max(abs(d["tip_z_m"])),
            peak_ratio=max(d["ratio"]),
            relative_energy_error=max(abs(d["energy_error_J"])) / e if e else None,
        )
    for key in ["CL", "exterior_CL", "upstream_z_m_s", "CD"] + (["tip_z_m"] if flexible else []):
        y = d[key][idx:]
        row = dict(mean=np.mean(y), std=np.std(y), spectrum=dominant(t, y))
        if f > 0:
            row["forced"] = harmonic(t, y, f)
            row["half_amplitudes"] = [
                harmonic(a, b, f)["amplitude"]
                for a, b in zip(np.array_split(t, 2), np.array_split(y, 2))
            ]
        else:
            row["half_std"] = [np.std(a) for a in np.array_split(y, 2)]
        out[key] = row
    return out


def record(folder, cfg):
    path = Path(folder)
    actual = read(path, "case")
    status = read(path, "status")
    if actual != cfg or status["status"] != "complete" or status["samples"] != cfg["steps"]:
        raise ValueError(f"run differs from expected control in {folder}")
    freq = cfg["gust_frequency_Hz"]
    force = signals(path, cfg)
    wake = analyze_wake(path)
    n = cfg["steps"]
    step = cfg["wake_interval"]
    dt = force["window_s"][1] / n
    # Wake and force fits cover the same number of *time intervals*, with a
    # different first endpoint and cadence. A restart fragment is inadequate.
    if (
        wake["ramp_in_window"]
        or n % (2 * step)
        or wake["samples"] * 2 * step != n
        or not np.allclose(wake["window_s"], [(n // 2 + step) * dt, n * dt], rtol=1e-10, atol=0)
        or wake["removed_fundamental_Hz"] != freq
    ):
        raise ValueError("wake and structural windows differ")
    summary = read(path, "summary")
    meta = read(path, "metadata")
    return dict(
        case=cfg,
        sha256={f: sha256(path / f) for f in ["case.json", "history.csv", "wake.npz"]},
        astra_sha256=meta.get("astra_sha256"),
        max_lattice_mach=summary["max_lattice_mach"],
        peak_density_departure=summary["peak_density_departure"],
        wake=wake,
        response=force,
    )


def paired(left, right):
    """Require a controlled change from fixed to flexible motion."""
    a, b = left["case"], right["case"]
    ignored = {
        "kind",
        "material",
        "modes",
        "controls",
        "displaced_mass",
        "checkpoint_every",
        "zeta_first",
        "threads",
    }
    if (
        a["kind"] != "wing"
        or b["kind"] != "rigid-wing"
        or any(a.get(k) != b.get(k) for k in (a.keys() | b.keys()) - ignored)
    ):
        raise ValueError("flow inputs differ within a pair")
    w, v = left["wake"], right["wake"]
    for k in ["z_over_c", "window_s", "span_sites", "box_width_over_c"]:
        if not np.allclose(w[k], v[k], rtol=1e-11, atol=1e-14):
            raise ValueError("wake sampling grids differ")
    rows = []
    for x, y in zip(w["stations"], v["stations"]):
        if x["x_over_c"] != y["x_over_c"]:
            raise ValueError("wake station mismatch")
        dx = x["residual_energy_over_U2"] - y["residual_energy_over_U2"]
        rows.append(dict(x_over_c=x["x_over_c"], residual_change=dx))
    forced = a["gust_frequency_Hz"] > 0

    def value(r):
        cl = r["response"]["exterior_CL"]
        return cl["forced"]["amplitude"] if forced else cl["std"]

    return dict(
        stations=rows,
        metric="forced amplitude" if forced else "standard deviation",
        exterior_CL_change=value(left) - value(right),
        exterior_CL_ratio=value(left) / value(right) if value(right) > 0 else None,
    )


def study(root, levels):
    result = {}
    pairs = {}
    failures = {}
    for wall in ["diffuse", "sharp"]:
        entries = matrix(levels, [], 5, boundary="radiation", collision="recursive", wall=wall)
        for label, cfg in entries.items():
            if "wake" not in label or label.startswith("pilot-"):
                continue
            for suffix in ["", "-one"]:
                p = root / (label + suffix)
                if not (p / "status.json").exists():
                    continue
                status = read(p, "status")
                expected = dict(cfg, threads=1) if suffix else cfg
                if status["status"] == "failed":
                    if read(p, "case") != expected:
                        raise ValueError(f"failed control configuration mismatch at {p.name}")
                    failures[p.name] = dict(
                        case=expected,
                        accepted_steps=status["samples"],
                        exception=status["exception"],
                        error=status["error"],
                        case_sha256=sha256(p / "case.json"),
                    )
                    continue
                if status["status"] != "complete":
                    continue
                if label in result:
                    raise ValueError(f"two completed runs for {label}, use separate roots")
                result[label] = record(p, expected)
                print(p.name, flush=True)
            if label not in result or cfg["kind"] != "rigid-wing":
                continue
            key = label.replace("rigid-gust", "gust").replace("wake-rigid-", "wake-")
            if key in result:
                pairs[key] = dict(rigid=label, **paired(result[key], result[label]))
    if not result:
        raise ValueError("no 3-D wake runs found")
    return dict(cases=result, pairs=pairs, failed_controls=failures)


def table(data):
    lines = [
        "| Run | Tip (mm) | Exterior lift | Fixed lift | Residual (%) | Spanwise (%) | Short waves (%) | Mean eddy / molecular viscosity |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def lift(force, key):
        return force[key]["forced"]["amplitude"] if "forced" in force[key] else force[key]["std"]

    for name, row in data["cases"].items():
        if row["case"]["kind"] != "wing":
            continue
        x = row["wake"]["stations"][1]
        r = row["response"]
        fixed = "—"
        if name in data["pairs"]:
            q = data["cases"][data["pairs"][name]["rigid"]]["response"]
            fixed = f"{lift(q, 'exterior_CL'):.5f}"

        def pct(v):
            return "—" if v is None else f"{100 * v:.3f}"

        lines.append(
            f"| `{name}` | {lift(r, 'tip_z_m') * 1000:.4f} | {lift(r, 'exterior_CL'):.5f} | {fixed} "
            f"| {pct(x['residual_energy_over_U2'] / x['fluctuation_energy_over_U2'])} "
            f"| {pct(x['span_varying_fraction'])} | {pct(x['short_wave_fraction'])} "
            f"| {x['sgs_to_molecular']['mean']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--study", type=Path)
    source.add_argument("--runs", type=Path)
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24, 32, 48, 64])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    data = study(a.runs, a.levels) if a.runs else json.loads(a.study.read_text())
    a.out.mkdir(parents=True, exist_ok=False)
    save_json(a.out / "wake.json", data)
    (a.out / "table.md").write_text(table(data))
    if a.plot:
        from tools.wake_plot import plot

        plot(data, a.out / "wake.png")


if __name__ == "__main__":
    main()
