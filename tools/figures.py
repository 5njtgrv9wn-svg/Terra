"""Render scientific figures from Terra outputs. Requires the plots extra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from terra.mesh import SIDES

DARK = "#153046"
BLUE = "#2665a4"
TEAL = "#007c79"
RED = "#bb4e2e"
PALE = "#ebf1f3"
GOLD = "#bd8925"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": DARK,
            "axes.edgecolor": "#9fb2bc",
            "axes.labelcolor": DARK,
            "axes.titlecolor": DARK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.titlepad": 12,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": PALE,
            "grid.linewidth": 0.9,
            "axes.axisbelow": True,
            "savefig.dpi": 165,
            "lines.linewidth": 1.65,
        }
    )


def read(p, k):
    return json.loads((Path(p) / (k + ".json")).read_text())


def history(p):
    if read(p, "status")["status"] != "complete":
        raise ValueError(f"{p} did not complete")
    return np.genfromtxt(Path(p) / "history.csv", names=True, delimiter=",")


def _heading(fig, title, subtitle):
    fig.text(0.06, 0.95, title, fontsize=18, fontweight="bold", va="center")
    fig.text(0.06, 0.905, subtitle, fontsize=10.5, va="center", color="#496579")


def _save(fig, dest):
    if dest.exists():
        raise FileExistsError(dest)
    fig.savefig(dest, facecolor="white", metadata={"Software": "Terra"})
    plt.close(fig)


def verification(data, dest):
    fig, ax = plt.subplots(2, 2, figsize=(11.6, 8.4))
    fig.subplots_adjust(left=0.09, bottom=0.09, right=0.96, top=0.8, hspace=0.56, wspace=0.27)
    _heading(
        fig,
        "Mechanics, load exchange and stability",
        "Independent analytical and experimental comparisons   /   see the validation notes for model assumptions",
    )
    a = ax[0, 0]
    for label, key, c, m in [
        ("Radial motion", "ur_L2", TEAL, "o"),
        ("Hoop stress", "hoop_L2", RED, "s"),
    ]:
        a.semilogy(
            [str(r["radial"]) for r in data["lame"]],
            [100 * r[key] for r in data["lame"]],
            marker=m,
            color=c,
            label=label,
        )
    a.set(
        title="Thick cylinder under two pressures",
        ylabel="Relative error  (%)",
        xlabel="Radial elements",
    )
    a.legend()
    a = ax[0, 1]
    rows = data["ring_mesh"]
    f = rows[0]["continuum_Hz"] / 1000
    a.axhline(f, color=DARK, lw=1.4, ls=":", label="Continuum")
    for key, c, m, label in [
        ("monolithic_Hz", BLUE, "D", "Monolithic mode"),
        ("coupled_Hz", RED, "o", "Time history"),
    ]:
        a.plot(
            [f"{r['radial']} × {r['angular']}" for r in rows],
            [r[key] / 1000 for r in rows],
            color=c,
            marker=m,
            markerfacecolor="white",
            mew=1.4,
            label=label,
        )
    a.set(
        title="Ring between two sealed fluid regions",
        ylabel="Radial frequency  (kHz)",
        xlabel="Radial × angular elements",
    )
    a.ticklabel_format(axis="y", style="plain", useOffset=False)
    a.legend()
    a = ax[1, 0]
    if "agard" in data:
        ref = data["agard"]
        x = np.arange(1, 5)
        a.bar(x - 0.17, ref["measured_hz"], 0.34, color=DARK, label="Measured")
        a.bar(x + 0.17, ref["meshes"][-1]["hz"], 0.34, color=TEAL, label="Terra")
        a.set(
            xticks=x,
            title="AGARD 445.6  ·  dry wing",
            xlabel="Mode in frequency order",
            ylabel="Frequency  (Hz)",
        )
        a.legend()
    else:
        a.plot(
            [r["cells"] for r in data["standing_wave"]],
            [r["pressure_error"] for r in data["standing_wave"]],
            "o-",
            color=TEAL,
        )
        a.set(
            xscale="log",
            yscale="log",
            xlabel="Duct cells",
            ylabel="Relative error",
            title="Acoustic pressure",
        )
    a = ax[1, 1]
    ref = data["flutter"]["wing_II"]
    series = np.asarray(ref["sweep_m_s"])
    a.axhline(0, color="#97aebc", lw=1.1)
    a.plot(series, ref["growth_per_s"], color=BLUE, label="Two-lag growth")
    a.axvline(ref["reference_m_s"], color=RED, lw=1.6, ls="--", label="Measured onset")
    a.scatter(
        ref["theodorsen"]["speed"], 0, color=TEAL, marker="D", s=45, zorder=3, label="Harmonic root"
    )
    a.set(
        title="Wing II  ·  linear flutter calculation",
        xlabel="Airspeed  (m/s)",
        ylabel="Growth rate  (1/s)",
    )
    a.legend()
    _save(fig, dest)


def response(path, control, dest):
    fixed = history(control) if control else None
    response_chart(
        read(path, "case"), read(path, "metadata")["lattice_dt_s"], history(path), fixed, dest
    )


def response_chart(cfg, dt, table, fixed, dest):
    mount = cfg.get("mount")
    time = table["time_s"] * 1.0e3
    fig, ax = plt.subplots(
        4 if mount else 3, 1, sharex=True, figsize=(11.6, 10.4 if mount else 8.4)
    )
    fig.subplots_adjust(left=0.105, right=0.95, bottom=0.09, top=0.83, hspace=0.19)
    _heading(
        fig,
        "Spring-supported wing" if mount else "Gust response of a flexible NACA 0012",
        f"{cfg['cells_per_chord']} sites per chord   /   {cfg['speed_m_s']:g} m/s   /   "
        f"{cfg['alpha_deg']:g}° incidence   /   {cfg['chord_m'] * 1000:.0f} mm chord   /   "
        f"{cfg['span_m'] * 1000:.0f} mm span",
    )
    if cfg.get("gust_amplitude_m_s"):
        ax[0].plot(time, table["gust_m_s"], color="#849ba8", ls="--", label="Inlet command")
    ax[0].plot(time, table["upstream_z_m_s"], color=BLUE, label="Upstream probe")
    ax[0].set_ylabel("Vertical flow  (m/s)")
    if fixed is not None:
        ax[1].plot(fixed["time_s"] * 1.0e3, fixed["CL"], color=RED, ls="--", label="Fixed")
    ax[1].plot(time, table["CL"], color=TEAL, label="Moving")
    ax[1].set_ylabel("Lift coefficient")
    ax[2].plot(time, table["tip_z_m"] * 1.0e3, color=BLUE, label="Quarter-chord tip")
    if mount:
        ax[2].plot(
            time, -1.0e3 * table["plunge_m"], color=RED, ls="--", label="Support, positive up"
        )
        ax[3].plot(time, table["pitch_deg"], color=TEAL, label="Support pitch")
        ax[3].plot(time, table["elastic_twist_deg"], color=RED, ls="--", label="Elastic tip twist")
        ax[3].set_ylabel("Rotation  (degrees)")
    ax[2].set_ylabel("Motion  (mm)")
    ax[-1].set(xlabel="Physical time  (ms)", xlim=(time[0], time[-1]))
    for a in ax:
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.margins(y=0.14)
        if mount:
            lo, hi = a.get_ylim()
            a.set_ylim(lo, hi + 0.15 * (hi - lo))
        a.axvspan(
            0,
            cfg["ramp_steps"] * dt * 1.0e3,
            color=PALE,
            zorder=-2,
        )
        if cfg.get("gust_cycles"):
            stop = 1.0e3 * cfg["gust_cycles"] / cfg["gust_frequency_Hz"]
            a.axvline(stop, color=DARK, lw=1.0, ls=":")
            if a is ax[0]:
                a.annotate(
                    "Gust stops",
                    (stop, 0.92),
                    xycoords=("data", "axes fraction"),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="top",
                )
        a.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, edgecolor="none")
    _save(fig, dest)


def _outside(cells):
    faces = cells[:, list(SIDES.values())].reshape(-1, 4)
    _, i, count = np.unique(np.sort(faces, axis=1), return_counts=True, return_index=True, axis=0)
    faceid = i[count == 1]
    return faces[faceid], faceid // 6


def _mesh(a, pts, cells, values, clim, *, angles=(23, -67)):
    faces, rows = _outside(cells)
    xyz = pts[faces]
    color = plt.cm.viridis(np.clip(values[rows] / max(clim, 1.0e-25), 0, 1))
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 3] - xyz[:, 0])
    normal = n / np.linalg.norm(n, axis=1)[:, None]
    shade = 0.72 + 0.28 * np.abs(normal @ np.array([0.3, -0.45, 0.8]))
    color[:, :3] *= shade[:, None]
    surf = Poly3DCollection(
        xyz, facecolors=color, edgecolors=(0.04, 0.13, 0.2, 0.32), linewidths=0.24
    )
    a.add_collection3d(surf)
    for dim, setter in enumerate((a.set_xlim, a.set_ylim, a.set_zlim)):
        setter(pts[:, dim].min(), pts[:, dim].max())
    a.set_proj_type("ortho")
    a.set_box_aspect(np.ptp(pts, axis=0), zoom=0.98)
    a.set_axis_off()
    a.view_init(*angles)


def design(path, dest):
    report = read(path, "summary")
    with np.load(path / "evolution.npz") as s, np.load(path / "binary.npz") as cut:
        d = s["density"]
        fig = plt.figure(figsize=(12, 6.6))
        _heading(
            fig,
            "Material redistribution in a clamped bracket",
            f"{len(d) - 1} updates   /   {len(s['baseline'])} loading directions   /   "
            f"{len(cut['cells']):,} retained cells   /   {report['binary_volume_fraction']:.1%} solid volume",
        )
        for i, j in enumerate([0, max(1, len(d) // 5), len(d) - 1]):
            a = fig.add_axes([0.01 + 0.33 * i, 0.35, 0.319, 0.47], projection="3d")
            if i < 2:
                keep = d[j] > 0.12
                _mesh(a, s["points"], s["cells"][keep], d[j, keep], 1.0)
                label = "Initial design" if i == 0 else f"After {j} updates"
            else:
                _mesh(a, cut["points"], cut["cells"], np.ones(len(cut["cells"])), 1.0)
                label = "Binary reanalysis"
            fig.text(0.169 + 0.33 * i, 0.808, label, ha="center", fontsize=12, fontweight="bold")
        a = fig.add_axes([0.1, 0.105, 0.54, 0.21])
        trace = history(path)
        a.plot(
            np.arange(len(d)),
            np.r_[trace["compliance"], report["final_compliance_J"]],
            color=TEAL,
            lw=2.0,
        )
        a.set(xlabel="Design update", ylabel="Compliance  (J)", xlim=(0, len(d) - 1))
        cax = fig.add_axes([0.725, 0.244, 0.22, 0.025])
        fig.colorbar(
            plt.cm.ScalarMappable(colors.Normalize(0, 1), cmap="viridis"),
            cax=cax,
            orientation="horizontal",
            label="Cell material fraction",
        )
        fig.text(0.724, 0.136, "Fractions ≤ 0.12 hidden in previews", fontsize=9, color="#496579")
        fig.text(
            0.724,
            0.087,
            f"Binary compliance   {report['binary_compliance_J']:.4g} J",
            fontsize=10,
            weight="bold",
        )
        _save(fig, dest)


def section(path, dest):
    cfg = read(path, "case")
    meta = read(path, "metadata")
    data = history(path)
    c = cfg["chord_m"]
    with np.load(path / "fields.npz") as s:
        i = len(s["step"]) // 2
        ids = np.flatnonzero(np.isin(data["step"], s["step"][i:]))
        j = i + int(np.argmax(abs(data["CL"][ids] - np.mean(data["CL"][ids]))))
        row = data[ids[j - i]]
        fig = plt.figure(figsize=(12, 6.6))
        _heading(
            fig,
            "Flow and deformation at a shared time level",
            f"{1.0e3 * row['time_s']:.2f} ms   /   lift coefficient {row['CL']:.3f}   /   "
            f"tip motion {1.0e3 * row['tip_z_m']:.3f} mm   /   {cfg['cells_per_chord']} sites per chord",
        )
        a = fig.add_axes([0.03, 0.19, 0.39, 0.61], projection="3d")
        d = s["u"][j]
        value = np.linalg.norm(d[s["cells"]].mean(axis=1), axis=1) * 1.0e3
        peak = value.max()
        factor = min(500.0, 0.08 * c / max(peak * 0.001, 1.0e-12))
        _mesh(a, s["points"] + factor * d, s["cells"], value, peak, angles=(24, -46))
        fig.text(0.213, 0.796, f"Displacement  ·  motion ×{factor:.1f}", weight="bold", ha="center")
        cax = fig.add_axes([0.077, 0.132, 0.275, 0.023])
        fig.colorbar(
            plt.cm.ScalarMappable(colors.Normalize(0, peak), cmap="viridis"),
            cax=cax,
            orientation="horizontal",
            label="Magnitude of cell-averaged motion  (mm)",
        )
        a = fig.add_axes([0.49, 0.24, 0.475, 0.525])
        grid = meta["astra"]
        dx = grid["dx"]
        field = s["vorticity_y"][j] * c / cfg["speed_m_s"]
        x, z = np.array(grid["origin"])[[0, 2]] - 0.5 * dx
        extent = np.array([x, x + dx * field.shape[0], z, z + dx * field.shape[1]]) / c
        limit = np.quantile(abs(field), 0.99)
        a.grid(False)
        im = a.imshow(
            field.T,
            vmin=-limit,
            vmax=limit,
            cmap="RdBu_r",
            extent=extent,
            interpolation="nearest",
            origin="lower",
        )
        from terra.viewer import _flow_info

        sec = _flow_info(cfg, meta, s)
        lo, hi = sec["section"]
        u = s["points"] + d
        p = ((1.0 - sec["blend"]) * u[lo] + sec["blend"] * u[hi]) / c
        a.fill(p[:, 0], p[:, 2], facecolor=DARK, edgecolor="white", lw=0.5)
        a.set(
            xlabel="x / chord",
            ylabel="z / chord",
            title="Spanwise vorticity  ·  physical coordinates",
        )
        cax = fig.add_axes([0.545, 0.132, 0.365, 0.023])
        fig.colorbar(
            im,
            cax=cax,
            orientation="horizontal",
            extend="both",
            label="Vorticity × chord / airspeed",
        )
        _save(fig, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    for name in ("validation", "wing", "rigid", "springs", "bracket"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    style()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.validation:
        verification(read(args.validation, "comparisons"), args.out / "verification.png")
    if args.wing:
        response(args.wing, args.rigid, args.out / "gust.png")
        section(args.wing, args.out / "fields.png")
    if args.springs:
        response(args.springs, None, args.out / "springs.png")
    if args.bracket:
        design(args.bracket, args.out / "design.png")


if __name__ == "__main__":
    main()
