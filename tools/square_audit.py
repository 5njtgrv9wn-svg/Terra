"""Verify square-flag histories, archived stresses and energies, then compare with Flag 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.flapping import cycles
from terra.output import save_json, sha256
from terra.shell import PlateStep
from terra.square_flag import SquareFlag, quality
from tools.square_matrix import configurations


def same(name, a, b, *, atol=1e-12, rtol=2e-10):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=atol, rtol=rtol):
        raise ValueError(f"inconsistent {name}")


def fields(path, c, h):
    """Check the stored endpoint accelerations, constitutive fields and fluid force."""
    p = c.plate()
    dyn = PlateStep(p, c.dt)
    m = c.plate_cells
    tip = m * (m + 1) + m // 2
    steps = np.linspace(1, c.steps, c.snapshots, dtype=int)
    steps[-1] = c.steps
    idx = steps - 1
    with np.load(path / "fields.npz", allow_pickle=False) as f:
        for key in ["points", "faces", "node_mass", "step"]:
            same(
                key, f[key], dict(points=p.points, faces=p.faces, node_mass=p.mass, step=steps)[key]
            )
        nx, _, nz = c.flow_options["shape"]
        for key in ["pressure", "vorticity_y"]:
            a = f[key]
            if a.shape != (len(idx), nx, nz) or not np.isfinite(a).all():
                raise ValueError(f"invalid fluid section for {key}")
        u, v, a, force = (f[k] for k in ["u", "v", "a", "force"])
        for key, x in [("u", u), ("v", v), ("a", a), ("force", force)]:
            if x.shape != (len(steps), *p.points.shape) or not np.isfinite(x).all():
                raise ValueError(f"invalid {key} vectors")
        for key, node, axis in [
            ("tip_z_m", tip, 2),
            ("tip_x_m", tip, 0),
            ("left_z_m", tip - m // 2, 2),
            ("right_z_m", tip + m // 2, 2),
        ]:
            same(key, u[:, node, axis], h[key][idx])
        for axis, key in enumerate(["CD", "CY", "CL"]):
            same(key, 2 * force[:, :, axis].sum(axis=1), h[key][idx])
        arrays = {k: f[k] for k in p.fields(p.geometry(u[0]))}
        for i, j in enumerate(idx):
            s = dyn.initial(u=u[i], v=v[i], force=force[i])
            same("acceleration", s.a, a[i], atol=5e-10)
            for key, val in p.fields(s.geometry).items():
                same(key, val, arrays[key][i])
            for key, val in zip(["kinetic_J", "elastic_J"], dyn.energy(s)):
                same(key, val, h[key][j])
            for key, val in zip(["min_nodal_area_ratio", "max_edge_turn_deg"], quality(s.geometry)):
                same(key, val, h[key][j])
            for key in ["bending_J", "turn_correction_J"]:
                same(key, arrays[key][i].sum(), h[key][j])
            same("strain", np.max(abs(s.geometry.metric)), h["peak_green_component"][j])
        return dict(frames=len(idx), peak_abs_face_component_Pa=np.max(abs(arrays["stress_Pa"])))


def inspect(path, expected=None):
    def load(file):
        return json.loads((path / file).read_text())

    case = load("case.json")
    if case.get("kind") != "square-flag" or (
        expected is not None and case != json.loads(json.dumps(expected))
    ):
        raise ValueError(f"wrong square flag case in {path}")
    c = SquareFlag(**{k: v for k, v in case.items() if k != "kind"})
    status = load("status.json")
    if status["status"] != "complete" or status["samples"] != c.steps:
        raise ValueError(f"incomplete calculation in {path}")
    meta = load("metadata.json")
    for key, value in c.flow_options.items():
        if meta["astra"].get(key) != json.loads(json.dumps(value)):
            raise ValueError(f"unexpected {key} setting in flow metadata")
    if meta["astra"]["gust_amplitude"] != 0 or meta["reynolds"] != 200:
        raise ValueError("unexpected forcing or Reynolds number")
    with (path / "history.csv").open() as f:
        names = f.readline().strip().split(",")
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    if data.shape != (c.steps, len(names)) or not np.isfinite(data).all():
        raise ValueError("incomplete or nonfinite history")
    h = dict(zip(names, data.T))
    same("step", h["step"], np.arange(1, c.steps + 1), rtol=0)
    same("time", h["time_s"], h["step"] * c.dt)
    if (h["ratio"] > 1).any() or (h["ratio"] < 0).any() or h["min_nodal_area_ratio"].min() <= 0:
        raise ValueError("failed interface or geometric check")
    p = c.plate()
    initial = 0.5 * p.mass @ (c.seed_m_s * p.points[:, 0] ** 2) ** 2
    energy = h["kinetic_J"] + h["elastic_J"]
    err = energy - initial - h["work_J"].cumsum()
    same("cumulative energy", err, h["energy_error_J"])
    if c.fine_box:
        same("grid exchanges", h["grid_sync"], h["step"] % 2 == 0)
    result = cycles(
        h["time_s"],
        h["tip_z_m"],
        after=c.ramp_steps * c.dt,
        drag=h["CD"],
        lift=h["CL"],
        work=h["work_J"],
    )
    result["fold_screen_passed"] = bool(h["max_edge_turn_deg"].max() < 90)
    result["passed"] = result["passed"] and result["fold_screen_passed"]
    summary = load("summary.json")
    if result != summary["measurement"]:
        raise ValueError("reported cycle measurements do not match the accepted history")
    stats = dict(
        peak_abs_tip_m=np.max(abs(h["tip_z_m"])),
        max_edge_turn_deg=h["max_edge_turn_deg"].max(),
        min_nodal_area_ratio=h["min_nodal_area_ratio"].min(),
        max_slip_rms_m_s=h["slip_rms_m_s"].max(),
        max_ratio=h["ratio"].max(),
        max_iterations=h["iterations"].max(),
        peak_strain=h["peak_green_component"].max(),
        max_energy_error_J=max(abs(err)),
        relative_energy_error=max(abs(err)) / max(initial, energy.max())
        if max(initial, energy.max())
        else None,
        turn_energy_fraction=h["turn_correction_J"].sum() / h["bending_J"].sum()
        if h["bending_J"].sum()
        else None,
    )
    for key, val in stats.items():
        if val is None and summary[key] is None:
            continue
        same(key, val, summary[key], atol=1e-11)
    stats.update(
        max_abs_side_difference_m=max(abs(h["left_z_m"] - h["right_z_m"])),
        max_abs_interface_power_gap_W=max(abs(h["coupling_power_gap_W"])),
        **fields(path, c, h),
    )
    if c.fine_box:
        stats.update(
            grid_syncs=int(sum(h["grid_sync"])),
            peak_grid_pressure_rms_Pa=h["grid_pressure_rms_Pa"].max(),
            peak_grid_velocity_rms_m_s=h["grid_velocity_rms_m_s"].max(),
        )
    files = ["case.json", "fields.npz", "history.csv", "metadata.json", "summary.json"]
    stride = max(1, c.steps // 800)
    return dict(
        case=case,
        checks=stats,
        measurement=result,
        astra_sha256=meta["astra_sha256"],
        sha256={f: sha256(path / f) for f in files},
        trace_stride=stride,
        tip_z_m=np.round(h["tip_z_m"][stride - 1 :: stride], 8),
    ), h


def reflection(a, b, ramp):
    """Reflect the negative-seed trajectory *before* choosing rising crossings."""
    t = a["time_s"]
    same("paired clocks", t, b["time_s"])
    changes = {}
    for k, sign in (("tip_z_m", -1), ("CL", -1), ("CD", 1)):
        err = abs(b[k] - sign * a[k])
        changes[k] = dict(
            peak_time_s=t[err.argmax()],
            rms=float(np.sqrt(np.mean(err**2))),
            peak_per_quarter=[part.max() for part in np.array_split(err, 4)],
            peak=err.max(),
        )
    positive = cycles(t, a["tip_z_m"], after=ramp)
    flipped = cycles(t, -b["tip_z_m"], after=ramp)
    out = dict(difference=changes, reflected=flipped)
    if positive["settled"] and flipped["settled"]:
        out["relative_excursion_change"] = (
            flipped["excursion"]["mean"] / positive["excursion"]["mean"] - 1
        )
        out["relative_frequency_change"] = flipped["St"] / positive["St"] - 1
    return out


def compare(root, labels, suffix):
    runs, mirror, differences, reflected = {}, {}, {}, {}
    for label in labels:
        path = root / (label + suffix)
        cfg = json.loads((path / "case.json").read_text())
        expected = dict(configurations(cfg["cells_per_length"], cfg["threads"]))[label]
        row, h = inspect(path, expected)
        runs[label] = row
        if "-mirrored" in label or label.replace("long-", "long-mirrored-") in labels:
            mirror[label] = {k: h[k].copy() for k in ["CD", "CL", "tip_z_m", "time_s"]}
    for name, h in mirror.items():
        if "-mirrored" in name:
            ref = name.replace("-mirrored", "")
            if ref not in mirror:
                raise ValueError(f"missing baseline {ref}")
            cfg = runs[name]["case"]
            if dict(cfg, seed_m_s=-cfg["seed_m_s"]) != runs[ref]["case"]:
                raise ValueError("different reflected cases")
            if runs[name]["astra_sha256"] != runs[ref]["astra_sha256"]:
                raise ValueError("different reflected solver builds")
            ramp = cfg["ramp_steps"] * cfg["lattice_speed"] / cfg["cells_per_length"]
            reflected[name] = reflection(mirror[ref], h, ramp)
            differences[name] = {k: r["peak"] for k, r in reflected[name]["difference"].items()}
    return dict(
        reference=dict(
            source="https://pmc.ncbi.nlm.nih.gov/articles/PMC3884079/",
            table="2, Flag 1",
            excursion=0.812,
            St=0.263,
        ),
        runs=runs,
        mirror_peak_absolute_error=differences,
        **({"reflection": reflected} if reflected else {}),
    )


def plot(report, dest):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.06, 1])
    time = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
    for ax, field, eps, title in zip(
        axes,
        ["excursion", "St"],
        [0.10, 0.05],
        ["Peak-to-peak displacement / L", "Strouhal number"],
    ):
        r = report["reference"][field]
        ax.axhspan(r * (1 - eps), r * (1 + eps), color="#e3f1e9")
        ax.axhline(r, ls="--", lw=1, color="#237154")
        ax.set_ylabel(title)
        ax.set_xlabel("Fluid cells per length in fine box")
    palette = ["#8b5e34", "#0f7598", "#442983", "#b02c43", "#00976c", "#223656"]
    i, ticks = 0, []
    for label, row in report["runs"].items():
        n = row["case"]["cells_per_length"]
        if label != f"square-local-long-{n}":
            continue
        ticks.append(n)
        color = palette[i % len(palette)]
        i += 1
        dt = row["case"]["lattice_speed"] / n * row["trace_stride"]
        y = row["tip_z_m"]
        time.plot(dt * np.arange(1, len(y) + 1), y, lw=1.3, label=f"{n} cells", color=color)
        m = row["measurement"]
        if "St" not in m:
            continue
        for j, k in enumerate(["excursion", "period_s"]):
            y, lo, hi = [m[k][q] for q in ["mean", "minimum", "maximum"]]
            if j:
                y, lo, hi = 1 / y, 1 / hi, 1 / lo
            axes[j].errorbar(
                n,
                y,
                yerr=[[y - lo], [hi - y]],
                marker="o",
                color=color,
                capsize=4,
                mfc=color if m["settled"] else "white",
                ms=7,
                lw=1.5,
            )
    time.legend(ncol=i, fontsize=9, loc="upper left", frameon=False)
    time.set(
        xlabel="Convective time, tU/L",
        ylabel="Trailing edge z / L",
        ylim=(-0.57, 0.64),
        xlim=(0, None),
    )
    fig.suptitle("Square flag in a steady stream   /   Re = 200", fontsize=16, fontweight="bold")
    for ax in [time, *axes]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
    for ax in axes:
        ax.set_xticks(sorted(ticks))
        ax.set_xlim(min(ticks) - 1.5, max(ticks) + 1.5)
    fig.supxlabel(
        "Bars span the last six cycles. Open points are unsettled. Green bands show the comparison tolerances around Flag 1.",
        fontsize=9,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--cases", nargs="+", default=["square-local-long-24", "square-local-long-32"]
    )
    parser.add_argument("--suffix", default="")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--replot", type=Path)
    args = parser.parse_args()
    if args.replot:
        if args.plot is None:
            parser.error("--replot requires --plot")
        report = json.loads(args.replot.read_text())
    else:
        if args.out is None:
            parser.error("use --out to save an audit or --replot to read one")
        report = compare(args.runs, args.cases, args.suffix)
        save_json(args.out, report)
    if args.plot:
        plot(report, args.plot)


if __name__ == "__main__":
    main()
