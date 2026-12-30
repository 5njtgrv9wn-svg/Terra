"""Audit matched 24/c submerged foil controls without a flow solver.

    python -m tools.hydro_skin runs/hydro-moving-24 --out hydro-skin.json

Full records and timing pilots have separate outputs. A pilot has no
aerodynamic comparison values. See docs/hydro-skin.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from terra.hydrofoil import Hydrofoil, MirrorBoundary, specimen, surface
from terra.output import save_json, sha256
from terra.profile import wall_archive
from tools.hydro_sensitivity import DRY, NU, E, fields, history, motion, spectrum
from tools.hydrofoil import configurations


def components(cl, cd):
    """Resolve resultant along the section normal and leading-to-trailing chord."""
    a = np.deg2rad(15.0)
    return cl * np.cos(a) + cd * np.sin(a), cd * np.cos(a) - cl * np.sin(a)


def volume(x, triangles):
    """One foil. The omitted root is in y=0, so it contributes zero."""
    a, b, c = x[triangles].transpose(1, 0, 2)
    return np.sum(np.cross(b - a, c - a) * a) / 6


def section_grid(c, skin):
    """Site census of the straight section via the welded root perimeter.

    The undeformed straight span has the same x-z polygon as the root.
    Include the two small end caps. Work in cell units for the ray test.
    """
    x = skin.reference
    tri = skin.triangles
    edges = np.column_stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()))
    edges = edges[(x[edges, 1] == 0).all(axis=1)]
    _, counts = np.unique(edges, return_counts=True)
    if not len(edges) or not np.all(counts == 2):
        raise ValueError("malformed root boundary")
    points = (x - c.flow_options["origin"]) / c.dx
    a, b = points[edges][:, :, [0, 2]].transpose(1, 0, 2)
    lattice = np.mgrid[
        tuple(slice(np.floor(i) - 1, np.ceil(j) + 2) for i, j in zip(a.min(axis=0), a.max(axis=0)))
    ]
    sample = lattice.reshape(2, -1).T
    d, p = b - a, sample[:, None, :] - a
    along = np.clip((p * d).sum(-1) / (d**2).sum(-1), 0, 1)
    distance = np.linalg.norm(p - along[:, :, None] * d, axis=2).min(axis=1)
    # Half-open segments count a vertex once when a horizontal ray crosses it.
    below = p[:, :, 1] < 0
    crosses = below != (p[:, :, 1] < d[:, 1])
    side = p[:, :, 0] * d[:, 1] - p[:, :, 1] * d[:, 0]
    inside = np.count_nonzero(crosses & (side * d[:, 1] < 0), axis=1) % 2 == 1
    r = np.argmin(distance)
    return dict(
        inside=int(inside.sum()),
        closest_ik=sample[r].astype(int),
        closest_um=1e6 * distance[r] * c.dx,
        within_40um=int((distance * c.dx <= 40e-6).sum()),
    )


def _check(label, actual, expected, tol=1e-11):
    if not np.allclose(actual, expected, atol=tol, rtol=0):
        raise ValueError("inconsistent " + label)


def occupancy(h, control, start):
    """Audit changing fluid sites and estimate unfiltered time-step jumps.

    The two trajectories share their initial condition, so their force
    difference is zero at step zero. This includes the release transient.
    """
    off, on = h["covered_sites"], h["uncovered_sites"]
    for key in ("solid_sites", "covered_sites", "uncovered_sites", "links", "fallback_links"):
        if np.any(h[key] < 0) or np.any(h[key] != np.floor(h[key])):
            raise ValueError("invalid count of " + key)
    _check("solid site counts", h["solid_sites"], start + np.cumsum(off - on), 0.0)
    changed = (off + on) > 0

    def increments(y):
        d = np.abs(np.diff(y, prepend=0.0))

        def group(mask):
            if not mask.any():
                return None
            return dict(maximum=d[mask].max(), median=np.median(d[mask]))

        return dict(
            mean=y.mean(),
            rms=np.sqrt(np.mean(y**2)),
            peak_abs=np.max(abs(y)),
            largest_step=int(np.argmax(d) + 1),
            changed=group(changed),
            unchanged=group(~changed),
        )

    return dict(
        solid_sites=int(start),
        covered=int(off.sum()),
        uncovered=int(on.sum()),
        changed_steps=int(changed.sum()),
        fallback_links=int(h["fallback_links"].sum()),
        CL=increments(h["CL"] - control["CL"]),
        CD=increments(h["CD"] - control["CD"]),
    )


def verify_motion(h, c, dry):
    """Validate convergence, clocks and structure work in physical units."""
    steps = np.arange(1, c.steps + 1)
    _check("step", h["step"], steps, 0.0)
    _check("fluid step", h["fluid_step"], c.rigid_steps + steps, 0.0)
    if (
        h["iterations"].min() < 1
        or h["iterations"].max() > c.controls["max_iter"]
        or h["ratio"].min() < 0
        or h["ratio"].max() > 1
    ):
        raise ValueError("coupling outside declared tolerance")
    _check("initial energy", dry["initial_energy_J"], 0.0)
    errors = dry["errors"]
    if max(errors.values()) > 1e-8 or errors["energy_J"] > 1e-11:
        raise ValueError(f"SI or modal audit failed {errors}")
    _check(
        "work",
        h["kinetic_J"] + h["elastic_J"] - np.cumsum(h["work_J"]),
        h["energy_error_J"],
        1e-12,
    )
    _check("sharp-wall inertia", h["interior_inertia_lift_N"], 0.0)
    _check("sharp-wall lift", h["CL_exterior_estimate"], h["CL"])
    _check("sharp-wall drag", h["CD_exterior_estimate"], h["CD"])


def criteria(cl, cd, peak):
    """Use the original moving-water bands, including both frequency checks."""

    def band(key, low, high):
        return peak[key] is not None and low <= peak[key] <= high

    return dict(
        rigid_lift=0.45 <= cl <= 0.50,
        rigid_drag=0.18 <= cd <= 0.22,
        first_height=band("first_um", 32, 48),
        first_time=band("first_ms", 6.4, 9.6),
        spacing=band("Hz", 54, 66),
        fourier=band("bin_Hz", 50, 70),
    )


def static_projection(mesh, modes, frequency, load):
    """Project load work onto the dry static leading-edge influence field."""
    modes = modes.reshape(len(frequency), len(load), 3)
    rim = mesh.indices[0, -1, [0, -1]]
    z = modes[:, rim, 2].mean(axis=1)
    influence = np.einsum("m,mij->ij", 1e6 * z / (2 * np.pi * frequency) ** 2, modes)
    return influence * load  # µm at the gauge for this nodal force component.


def audit(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    config, meta, status = map(read, ("case", "metadata", "status"))
    if status["status"] != "complete" or status["samples"] != config["steps"]:
        raise ValueError(f"incomplete run {folder}")
    threads = config["threads"]
    candidates = configurations(threads, skin_threads=threads)
    names = [n for n, v in candidates.items() if "moving-24" in n and config == v]
    if len(names) != 1:
        raise ValueError("expected a matched 24/c skin or offset control")
    name = names[0]
    c = Hydrofoil(**{k: v for k, v in config.items() if k != "kind"})
    flow = meta["astra"]
    expected = json.loads(json.dumps(c.flow_options))
    if (
        any(flow[k] != v for k, v in expected.items())
        or meta["mirrored_specimens"] != 2
        or any(flow.get(k, 0) for k in ("gust_amplitude", "gust_frequency", "gust_cycles"))
    ):
        raise ValueError("changed ASTRA settings")
    material = meta["material"]
    if (material["density"], material["E"], material["nu"]) != (DRY, E, NU):
        raise ValueError("changed solid properties")
    sound = c.dx / (np.sqrt(3) * c.dt_s)
    _check("reference area", meta["reference_area_m2"], c.chord_m * c.span_m)
    _check("reference speed", meta["reference_velocity_m_s"], c.speed_m_s)
    _check("lattice sound speed", meta["lattice_sound_m_s"], sound)
    _check("inflow Mach", meta["lattice_inflow_mach"], c.speed_m_s / sound)
    for file, key in [
        ("case.json", "case_sha256"),
        ("release_load.npy", "release_load_sha256"),
        ("release.npz", "release_sha256"),
    ]:
        if sha256(folder / file) != meta[key]:
            raise ValueError("changed " + file)
    mesh = specimen(c)
    skin = surface(c, mesh)
    wall = MirrorBoundary(SimpleNamespace(step=1), skin, skin.reference)
    with np.load(folder / "release.npz", allow_pickle=False) as z:
        cfg = json.loads(z["metadata"].item())
        if cfg["config"] != flow or cfg["periodic_y"] or cfg["last"]["step"] != c.rigid_steps:
            raise ValueError("changed precursor")
        _check("mirrored coordinates", z["surface_points"], wall.positions(skin.reference))
        _check("mirrored topology", z["surface_triangles"], wall.triangles, 0.0)
        last = cfg["last"]
    h = history(folder / "history.csv", c.steps, c.dt_s)
    rigid = history(folder / "rigid.csv", c.rigid_steps, c.dt_s)
    control = history(folder / "control.csv", c.steps, c.dt_s)
    dry = fields(folder, config, meta, h)
    verify_motion(h, c, dry)
    events = occupancy(h, control, last["solid_sites"])
    load = np.load(folder / "release_load.npy", allow_pickle=False)
    totals = load.sum(axis=0)
    _check("one-foil resultant", totals[[0, 2]], np.array(last["force"])[[0, 2]] / 2)
    _check("rigid history", totals[[0, 2]], [rigid["drag_N"][-1], rigid["lift_N"][-1]])
    # The pre-collision, zero-velocity population receives equal mass
    # at every exterior cut site. This is an instantaneous density change,
    # not the net pressure error or a missing force on the foil.
    norm = c.rho_kg_m3 * c.speed_m_s * c.chord_m * c.span_m * c.dt_s * 2
    pressure_change = sound**2 * last["wall_mass_correction"] / (last["sites"] * c.dx**3)
    residual = (h["wall_mass_error_kg"] + h["wall_mass_correction_kg"]) / norm
    _check("wall mass balance", residual, 0.0)
    # Verify the enclosed volume on the same deformed surface as the viewer.
    # The accepted structural endpoint can differ from the last fluid trial
    # by the fixed-point tolerance. Preserve the measured discrepancy.
    v = volume(skin.reference, skin.triangles)
    _check("one-foil volume", v, last["solid_volume"] / 2, 1e-14)
    with np.load(folder / "fields.npz", allow_pickle=False) as f:
        _check("solid points", f["points"], mesh.points)
        for key, value in wall_archive(skin).items():
            _check("wall transfer", f[key], value)
        displacement = np.array([skin.H @ u for u in f["u"]])
        modeled = np.array([volume(skin.reference + u, skin.triangles) for u in displacement])
        magnitudes = np.linalg.norm(displacement, axis=-1)
        frame, vertex = np.unravel_index(magnitudes.argmax(), magnitudes.shape)
        saved_max = dict(
            displacement_um=magnitudes[frame, vertex] * 1e6,
            initial_position_mm=skin.reference[vertex] * 1e3,
            step=int(f["step"][frame]),
        )
        delta = np.max(abs(modeled - h["volume_m3"][f["step"] - 1] / 2)) / v
        if not delta < 1e-6:
            raise ValueError("wall motion or volume discrepancy")
    result = dict(
        run=folder.name,
        control=name,
        threads=threads,
        skin_panels=c.skin_panels,
        offset_dx=c.offset_dx,
        astra=meta["astra_sha256"]["build/libastra_les.so"],
        hydrofoil_source=meta["source_sha256"]["hydrofoil.py"],
        case_sha256=meta["case_sha256"],
        release_sha256=meta["release_sha256"],
        release_load_sha256=meta["release_load_sha256"],
        records_sha256={
            file: sha256(folder / file)
            for file in ("rigid.csv", "history.csv", "control.csv", "fields.npz", "modes.npz")
        },
        vertices=skin.count,
        triangles=len(skin.triangles),
        volume_m3=v,
        section_grid=section_grid(c, skin),
        max_saved_wall_motion=saved_max,
        map_l1_max=float(abs(skin.H).sum(axis=1).max()),
        max_relative_volume_discrepancy=delta,
        solid_checks=dry["errors"],
        peak_ratio=h["ratio"].max(),
        trials=int(h["iterations"].sum()),
        changed_steps=events["changed_steps"],
        covered=events["covered"],
        uncovered=events["uncovered"],
        fallback_links=events["fallback_links"],
        peak_energy_error_J=np.max(abs(h["energy_error_J"])),
        elapsed_s=status["elapsed_s"],
        pilot=name.startswith("pilot-"),
    )
    if result["pilot"]:
        return result

    select = (rigid["time_s"] > 1) & (rigid["time_s"] <= 2)
    _check("one-second averaging interval", select.sum(), 30000, 0.0)
    cl, cd = [rigid[k][select].mean() for k in ("CL", "CD")]
    cn, ca = components(cl, cd)
    peak = motion(h["tip_z_m"], c.dt_s)
    # Use the actual quarter-chord stations of the mapped structural loads.
    # This is a footprint of nodal weights, not a pressure/viscous split.
    x = mesh.points @ np.array([np.cos(np.pi / 12), 0.0, -np.sin(np.pi / 12)])
    bins = np.clip((4 * (x - x.min()) / np.ptp(x)).astype(int), 0, 3)
    by_chord = np.array([np.bincount(bins, v, minlength=4) for v in load.T]) / c.reference_force
    with np.load(folder / "modes.npz", allow_pickle=False) as modes:
        work = static_projection(mesh, modes["shapes"], modes["frequency"], load)
    _check("static load footprint", work.sum(), dry["static_release_um"], 1e-9)
    span = np.clip((4 * mesh.points[:, 1] / c.span_m).astype(int), 0, 3)
    return dict(
        **result,
        CL=cl,
        CD=cd,
        normal=cn,
        axial=ca,
        lift_to_drag=cl / cd,
        rigid_quarters={
            k: [p.mean() for p in np.array_split(rigid[k][select], 4)] for k in ("CL", "CD")
        },
        release_CL_by_station=by_chord[2],
        release_CD_by_station=by_chord[0],
        static_release_um_by_chord=np.bincount(bins, work.sum(axis=1), minlength=4),
        static_release_um_by_span=np.bincount(span, work.sum(axis=1), minlength=4),
        static_release_um_by_force=work.sum(axis=0),
        release_mass_imbalance=last["wall_mass_error"] / norm,
        release_mass_residual=(last["wall_mass_error"] + last["wall_mass_correction"]) / norm,
        release_cut_sites=last["sites"],
        release_rest_pressure_increment_Pa=pressure_change,
        release_volume_ratio_sites_to_surface=last["solid_sites"] * c.dx**3 / (2 * v),
        max_mass_residual=np.max(abs(residual)),
        mean_abs_mass_imbalance=np.mean(abs(h["wall_mass_error_kg"])) / norm,
        motion_minus_rigid=events,
        spectra=dict(
            rigid_lift=spectrum(rigid["CL"][select], c.dt_s),
            rigid_wake=spectrum(rigid["wake_z_m_s"][select], c.dt_s),
            moving_minus_rigid_lift=spectrum(h["CL"] - control["CL"], c.dt_s),
        ),
        static_weight_um=dry["static_weight_um"],
        static_release_um=dry["static_release_um"],
        released=peak,
        horizontal=motion(h["tip_x_m"], c.dt_s),
        within_original_bands=criteria(cl, cd, peak),
    )


def plot(rows, path):
    """Keep each case separate and show all four blocks, including drift."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cases = {r["control"]: r for r in rows}
    if not cases or len(rows) != len(cases) or any(r["pilot"] for r in rows):
        raise ValueError("plot needs distinct full runs")
    labels = [
        f"{r['skin_panels'] or 16} panels, " + {-0.25: "−¼", 0.25: "+¼", 0: "0"}[r["offset_dx"]]
        for r in rows
    ]
    ink, main, quarter, band = "#173247", "#095e79", "#ac4d1c", "#deeedc"
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.1 + len(rows) * 0.60))
    fig.subplots_adjust(left=0.145, right=0.97, bottom=0.09, top=0.765, wspace=0.39, hspace=0.62)
    fig.text(
        0.035,
        0.93,
        "Surface resolution and grid placement at 24 cells per chord",
        color=ink,
        size=16,
        weight="bold",
    )
    fig.text(
        0.035,
        0.88,
        "Rows give chord panels per side and vertical lattice offset in cells.",
        color=ink,
        size=11,
    )
    for ax, key, title, axis, bounds in [
        (axes[0, 0], "CL", "Rigid lift", "Mean lift coefficient", (0.45, 0.50)),
        (axes[0, 1], "CD", "Rigid drag", "Mean drag coefficient", (0.18, 0.22)),
        (axes[1, 0], "first_um", "First vertical peak", "Leading-edge displacement (µm)", (32, 48)),
        (axes[1, 1], "first_ms", "Time of that peak", "Time after release (ms)", (6.4, 9.6)),
    ]:
        ax.axvspan(*bounds, color=band, lw=0, zorder=-1)
        for i, r in enumerate(rows):
            if key in ("CL", "CD"):
                blocks = r["rigid_quarters"][key]
                ax.scatter(
                    blocks,
                    i + np.array([-0.35, -0.18, 0.18, 0.35]),
                    color=quarter,
                    s=14,
                    marker="o",
                    zorder=2,
                )
                value = r[key]
            else:
                value = r["released"][key]
            if value is not None:
                ax.scatter(value, i, color=main, s=52, marker="D", zorder=3, ec="white", lw=0.7)
        ax.set_yticks(np.arange(len(rows)), labels, color=ink)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=9)
        ax.grid(axis="y", color="#c4d1d7", lw=0.55)
        ax.set_xlabel(axis, color=ink)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#b1c4d0")
        ax.tick_params(length=0, colors=ink, pad=5)
    fig.legend(
        handles=[
            Line2D([], [], lw=0, marker="D", color=main, label="1–2 s mean or release peak"),
            Line2D([], [], lw=0, marker="o", color=quarter, ms=4, label="¼ s means, top to bottom"),
            Patch(color=band, label="Original comparison band"),
        ],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.87),
        frameon=False,
        labelcolor=ink,
        handlelength=1.4,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--from-json", type=Path)
    args = parser.parse_args()
    if args.from_json:
        if args.runs or args.out or not args.plot:
            parser.error("use --from-json only with --plot")
        rows = json.loads(args.from_json.read_text())
    else:
        if not args.runs or not args.out:
            parser.error("provide completed run paths and --out")
        rows = [audit(p) for p in args.runs]
        save_json(args.out, rows)
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
