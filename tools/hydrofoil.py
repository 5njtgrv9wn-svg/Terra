"""Generate and score the hydrofoil comparison in docs/hydrofoil.md."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from terra.coupling import Controls, Coupled, Region
from terra.hydrofoil import (
    DRY_HZ,
    Gauges,
    Hydrofoil,
    MirrorBoundary,
    _advance,
    _coefficient_summary,
    _probes,
    dry_solid,
    specimen,
    submerged_weight,
    surface,
)
from terra.output import Run, save_json, sha256, sources
from terra.profile import wall_archive
from terra.solid import Newmark
from terra.wing import _astra_sources, astra_module

BASE = Path(__file__).resolve().parents[1] / "cases" / "hydrofoil.json"


def configurations(threads=1, coarse_threads=1, skin_threads=1):
    """All durations are physical seconds. Pilot runs are for timing only."""
    config = json.loads(BASE.read_text(encoding="utf-8"))
    config["threads"] = threads
    still = dict(
        config,
        speed_m_s=0.0,
        net_weight=False,
        rigid_steps=0,
        ramp_steps=0,
        paired_rigid=False,
        steps=2000,
    )

    def smaller_dt(case, factor):
        counts = {name: case[name] * factor for name in ("rigid_steps", "ramp_steps", "steps")}
        return dict(case, **counts, dt_s=case["dt_s"] / factor)

    coarse_still = dict(still, cells_per_chord=8, dt_s=1e-4, steps=1000, threads=coarse_threads)
    coarse_moving = dict(
        config,
        cells_per_chord=8,
        dt_s=1e-4,
        rigid_steps=20000,
        ramp_steps=800,
        steps=500,
        threads=coarse_threads,
    )
    cases = {
        "pilot": dict(config, rigid_steps=400, ramp_steps=160, steps=32, snapshots=3),
        "pilot-still": dict(still, steps=32, snapshots=3),
        "pilot-still-8": dict(coarse_still, steps=16, snapshots=3),
        "pilot-moving-8": dict(
            coarse_moving, rigid_steps=200, ramp_steps=80, steps=16, snapshots=3
        ),
        "still": still,
        "still-half-dt": smaller_dt(still, 2),
        "still-10us": smaller_dt(still, 5),
        "still-diffuse": dict(still, wall="diffuse"),
        "still-nominal": dict(still, profile="nominal"),
        "still-open": dict(still, confinement="still-open"),
        "still-channel": dict(still, confinement="still-channel"),
        "still-mirror": dict(still, confinement="mirror-z"),
        "still-8": coarse_still,
        "still-24": dict(still, cells_per_chord=24, steps=3000, dt_s=0.1 / 3000),
        **{
            f"still-{n}-half-dt": dict(
                still, cells_per_chord=n, steps=250 * n, dt_s=0.1 / (250 * n)
            )
            for n in (24, 32, 40)
        },
        "still-32": dict(still, cells_per_chord=32, steps=4000, dt_s=0.1 / 4000),
        "still-40": dict(still, cells_per_chord=40, steps=5000, dt_s=0.1 / 5000),
        "moving": config,
        "moving-8": coarse_moving,
        "moving-mirror": dict(config, confinement="mirror-z"),
        "moving-half-dt": smaller_dt(config, 2),
        "moving-nominal": dict(config, profile="nominal"),
        "moving-no-weight": dict(config, net_weight=False),
        "moving-32": dict(
            config,
            cells_per_chord=32,
            rigid_steps=80000,
            ramp_steps=3200,
            steps=2000,
            dt_s=0.05 / 2000,
        ),
        "moving-24": dict(
            config,
            cells_per_chord=24,
            rigid_steps=60000,
            ramp_steps=2400,
            steps=1500,
            dt_s=0.05 / 1500,
        ),
    }
    for suffix, panels, offset in (
        ("skin", 96, 0.0),
        ("minus", 0, -0.25),
        ("plus", 0, 0.25),
        ("skin-minus", 96, -0.25),
        ("skin-plus", 96, 0.25),
    ):
        name = "moving-24-" + suffix
        cfg = dict(cases["moving-24"], threads=skin_threads)
        if panels:
            cfg["skin_panels"] = panels
        if offset:
            cfg["offset_dx"] = offset
        cases[name] = cfg
        cases["pilot-" + name] = dict(cfg, rigid_steps=200, ramp_steps=80, steps=16, snapshots=3)
    return cases


def generate(out, threads, coarse_threads=1, skin_threads=1):
    out.mkdir(parents=True, exist_ok=False)
    for name, config in configurations(threads, coarse_threads, skin_threads).items():
        Hydrofoil(**{k: v for k, v in config.items() if k != "kind"})
        path = out / (name + ".json")
        save_json(path, config)
        print(f"{sha256(path)}  {path}")


def dry_case(config, shape, *, rounded=True, profile="tutorial"):
    config = dict(config, shape=shape, profile=profile)
    config.pop("kind")
    c = Hydrofoil(**config)
    mesh = specimen(c, rounded=rounded)
    probes = Gauges(c, mesh)
    solid = dry_solid(mesh)
    hz, modes = solid.modes(c.modes)
    character = [probes.character(u) for u in modes]
    identified = {}
    for i, mode in enumerate(character):
        name = mode["character"]
        if name in DRY_HZ and not mode["interior_nodes"] and name not in identified:
            identified[name] = dict(
                index=i + 1,
                frequency_Hz=hz[i],
                reference_Hz=DRY_HZ[name],
                error_fraction=hz[i] / DRY_HZ[name] - 1,
            )
    weight = submerged_weight(solid, c.rho_kg_m3)
    return dict(
        shape=shape,
        profile=profile,
        rounded=rounded,
        cells=len(mesh.cells),
        mass_kg=solid.mass,
        extent_m=mesh.points[:, 1].max(),
        chord_m=np.ptp(probes.x),
        frequencies_Hz=hz,
        classification=character,
        identified=identified,
        weight_in_water_N=weight[:, 2].sum(),
        static_weight_tip_z_m=probes.displacement(solid.static(weight))["tip_z_m"],
    )


def dry(out, skip_fine):
    out.mkdir(parents=True, exist_ok=False)
    base = configurations()["moving"]
    cases = dict(
        coarse=dict(shape=(12, 16, 2)),
        baseline=dict(shape=base["shape"]),
        nominal=dict(shape=base["shape"], profile="nominal"),
        flat=dict(shape=base["shape"], rounded=False),
    )
    if not skip_fine:
        cases["fine"] = dict(shape=(20, 32, 6))
    results = {}
    save_json(
        out / "metadata.json",
        dict(source_sha256=sources(), generator_sha256=sha256(__file__), input_sha256=sha256(BASE)),
    )
    for name, variant in cases.items():
        row = dry_case(base, **variant)
        results[name] = row
        print(name, row["frequencies_Hz"][:4], flush=True)
        save_json(out / (name + ".json"), row)
    checks = {}
    if not skip_fine:
        for name in DRY_HZ:
            a = results["baseline"]["identified"].get(name)
            b = results["fine"]["identified"].get(name)
            if a and b:
                change = b["frequency_Hz"] / a["frequency_Hz"] - 1
                checks[name] = dict(
                    change_fraction=change,
                    passed=bool(abs(change) < 0.03 and abs(b["error_fraction"]) <= 0.1),
                )
            else:
                checks[name] = dict(passed=False, reason="unidentified mode")
        print({k: r["passed"] for k, r in checks.items()})
    save_json(out / "summary.json", dict(results=results, checks=checks))


def _read(folder, filename):
    return json.loads((folder / filename).read_text(encoding="utf-8"))


def release(source, out):
    """Branch a trusted, completed, sharp run at release and omit net weight.

    Reuse no coupled history. Check the rigid state and the projection of
    its saved load by replaying the first *original* step before branching.
    """
    raw = _read(source, "case.json")
    if raw.pop("kind") != "hydrofoil":
        raise ValueError("expected a hydrofoil case")
    c = Hydrofoil(**raw)
    status = _read(source, "status.json")
    if (
        status["status"] != "complete"
        or status["samples"] != c.steps
        or not c.paired_rigid
        or not c.net_weight
        or c.wall != "sharp"
        or c.snapshots < 2
    ):
        raise ValueError(
            "need completed paired sharp run with submerged weight and two or more snapshots"
        )

    astra = astra_module()
    meta = _read(source, "metadata.json")
    checkpoint = source / "release.npz"
    if sha256(checkpoint) != meta["release_sha256"]:
        raise ValueError("release checkpoint checksum mismatch")
    for key, filename in (
        ("case_sha256", "case.json"),
        ("release_load_sha256", "release_load.npy"),
    ):
        if key in meta and sha256(source / filename) != meta[key]:
            raise ValueError(f"release checksum mismatch for {filename}")
    current = sources()
    dependencies = (
        "hydrofoil",
        "mesh",
        "interface",
        "sharp",
        "coupling",
        "solid",
        "solid_hex",
        "materials",
    )
    if c.skin_panels:
        dependencies += ("profile",)
    if any(meta["source_sha256"][k + ".py"] != current[k + ".py"] for k in dependencies):
        raise ValueError("changed hydrofoil or structural sources")
    if meta["astra_sha256"] != _astra_sources(astra):
        raise ValueError("changed ASTRA build or sources")

    mesh = specimen(c)
    skin = surface(c, mesh)
    solid = dry_solid(mesh)
    gauges = Gauges(c, mesh)
    load = np.load(source / "release_load.npy", allow_pickle=False)
    if load.shape != mesh.points.shape or not np.isfinite(load).all():
        raise ValueError("invalid release load")
    with np.load(source / "fields.npz", allow_pickle=False) as fields:
        if not (
            np.array_equal(mesh.points, fields["points"])
            and np.array_equal(mesh.cells, fields["cells"])
        ):
            raise ValueError("changed hydrofoil geometry")
        for key, array in wall_archive(skin).items():
            if key not in fields or not np.array_equal(fields[key], array):
                raise ValueError("changed hydrofoil wall transfer")
    with np.load(source / "modes.npz", allow_pickle=False) as modes:
        hz = modes["frequency"]
        if len(hz) != c.modes or not np.array_equal(hz, meta["frequencies_Hz"]):
            raise ValueError("mismatched mode count or frequencies")
        dynamics = Newmark(solid, c.dt_s, modes=(hz, modes["shapes"]))

    reflected = raw.get("confinement") == "mirror-z"
    options = {"mirror_z": True} if reflected else {}

    def system(flow, external):
        return Coupled(
            dynamics,
            dynamics.initial(force=load + external),
            [Region("water", MirrorBoundary(flow, skin, skin.reference, **options), skin)],
            controls=Controls(**c.controls),
            step=flow.step,
        )

    with astra.Flow.load(checkpoint) as flow:
        actual = json.loads(json.dumps(asdict(flow.config)))
        expected = json.loads(json.dumps(c.flow_options))
        if (
            actual != meta["astra"]
            or flow.step != c.rigid_steps
            or any(actual[k] != v for k, v in expected.items())
            or flow.config.gust_amplitude
            or flow.config.gust_frequency
            or flow.config.gust_cycles
        ):
            raise ValueError("mismatched flow or release time")
        weight = submerged_weight(solid, c.rho_kg_m3)
        original = system(flow, weight)
        mirror = original.regions[0].flow
        geometry = mirror.positions(skin.reference) if reflected else mirror.reflect(skin.reference)
        with np.load(checkpoint, allow_pickle=False) as chk:
            if not (
                np.array_equal(chk["surface_points"], geometry)
                and np.array_equal(chk["surface_triangles"], mirror.triangles)
                and not json.loads(chk["metadata"].item())["periodic_y"]
            ):
                raise ValueError("changed hydrofoil geometry")
        axes = [0] if reflected else [0, 2]
        if not np.allclose(
            load.sum(axis=0)[axes],
            np.asarray(flow.diagnostics()["force"])[axes] / (4 if reflected else 2),
            atol=1e-11,
            rtol=1e-10,
        ):
            raise ValueError("release load does not match fluid resultant")
        state = original.advance(external=weight).state
        with np.load(source / "fields.npz", allow_pickle=False) as fields:
            if fields["step"][0] != 1 or not all(
                np.allclose(getattr(state, k), fields[k][0], rtol=1e-9, atol=tol)
                for k, tol in (("u", 1e-14), ("v", 1e-11), ("a", 1e-7))
            ):
                raise ValueError("first coupled step does not replay")

    target = replace(c, net_weight=False)
    rigid = np.atleast_1d(np.genfromtxt(source / "control.csv", delimiter=",", names=True))
    if not np.array_equal(rigid["time_s"], target.dt_s * np.arange(1, target.steps + 1)):
        raise ValueError("mismatched control times")
    with Run(out, dict(raw, kind="hydrofoil", net_weight=False)) as run:
        run.metadata.update({k: v for k, v in meta.items() if k not in run.metadata})
        run.metadata.update(
            submerged_force_N=[0, 0, 0],
            case_sha256=sha256(out / "case.json"),
            original_case_sha256=sha256(source / "case.json"),
            original_load_sha256=sha256(source / "release_load.npy"),
            helper_sha256=sha256(__file__),
        )
        for filename in (
            "modes.npz",
            "rigid.csv",
            "control.csv",
            "precursor.json",
            "release.npz",
            "release_load.npy",
        ):
            shutil.copyfile(source / filename, out / filename)
        with astra.Flow.load(out / "release.npz") as flow:
            zero = np.zeros_like(load)
            report, data = _advance(
                run, target, system(flow, zero), load, zero, _probes(target), gauges, hz[0]
            )
        report["precursor"] = _read(source, "precursor.json")
        report["control"] = dict(steps=c.steps, reused=True, overall=_coefficient_summary(rigid))
        report["moving_minus_rigid"] = _coefficient_summary(
            {k: data[k] - rigid[k] for k in ("CL", "CD")}
        )
        save_json(out / "summary.json", report)
    return report


def compare(still, half, moving, *, level=16):
    """Score a matched grid, rejecting pilots, mixed arms and incomplete solves."""
    if type(level) is not int or level not in (16, 24, 32):
        raise ValueError("select one of the matched levels 16, 24 or 32")
    suffix = "" if level == 16 else f"-{level}"
    names = (f"still{suffix}", f"still{suffix}-half-dt", f"moving{suffix}")
    rows = []
    for folder, name in zip((still, half, moving), names):
        case = _read(folder, "case.json")
        if case != configurations(case["threads"])[name]:
            raise ValueError(f"{folder} must match {name}.json")
        status = _read(folder, "status.json")
        if status["status"] != "complete" or status["samples"] != case["steps"]:
            raise ValueError(f"incomplete history in {folder}")
        rows.append(_read(folder, "summary.json"))
    a, b, motion = rows
    f, g = a.get("immersed_first_Hz"), b.get("immersed_first_Hz")
    shift = g / f - 1 if f and g else None
    coefficients = motion["precursor"]["from_1s_to_2s"]
    cl, cd = (coefficients[k]["mean"] for k in ("CL", "CD"))
    checks = dict(
        still_frequency=bool(
            f and g and all(abs(row["peak_frequency_error_fraction"]) <= 0.1 for row in (a, b))
        ),
        still_time_step=shift is not None and abs(shift) < 0.05,
        rigid_lift=0.45 <= cl <= 0.5,
        rigid_drag=abs(cd / 0.2 - 1.0) <= 0.10,
        peak_height=abs(motion.get("peak_amplitude_error_fraction", 1)) <= 0.20,
        peak_time=abs(motion.get("peak_time_error_fraction", 1)) <= 0.20,
        motion_frequency=(
            motion["vertical"]["bin_Hz"] is not None
            and abs(motion["vertical"]["bin_Hz"] - 60.0) <= 10.0
            and motion["peak_frequency_error_fraction"] is not None
            and abs(motion["peak_frequency_error_fraction"]) <= 0.10
        ),
    )
    return dict(
        dry_first_Hz=a["dry_first_Hz"],
        immersed_first_Hz=[f, g],
        shift_fraction=shift,
        rigid_CL=cl,
        rigid_CD=cd,
        first_peak_m=motion.get("first_peak_m"),
        first_peak_time_s=motion.get("first_peak_time_s"),
        motion_Hz=motion["vertical"]["peak_Hz"],
        checks=checks,
    )


def _history(folder, name):
    path = folder / name
    with path.open(encoding="utf-8") as stream:
        names = stream.readline().strip().split(",")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    if len(names) != rows.shape[1] or not np.isfinite(rows).all():
        raise ValueError(f"incomplete or nonfinite history in {path}")
    return dict(zip(names, rows.T))


def _spectrum(x, dt):
    """Unwindowed positive-frequency DFT. Magnitudes are peak amplitudes."""
    x = np.asarray(x)
    y = np.fft.rfft(x - x.mean()) * (2 / len(x))
    y[0] = 0
    if len(x) % 2 == 0:
        y[-1] *= 0.5
    k = np.argmax(abs(y))
    result = dict(
        mean=x.mean(),
        std=x.std(),
        peak_amplitude=abs(y[k]),
        dominant_Hz=k / (len(x) * dt) if k else None,
    )
    for target in (60, 280, 560):
        j = target * len(x) * dt
        if 1 <= round(j) < len(y) and abs(j - round(j)) < 1e-6:
            result[f"amplitude_{target}_Hz"] = abs(y[round(j)])
    return result


def _crossings(time, z):
    """Linear interpolation between samples crossing the equilibrium upward."""
    i = np.flatnonzero((z[:-1] <= 0) & (z[1:] > 0))
    return time[i] - z[i] * (time[i + 1] - time[i]) / (z[i + 1] - z[i])


def audit(folder):
    """Recompute independent diagnostics from raw accepted histories."""
    case = _read(folder, "case.json")
    status = _read(folder, "status.json")
    if case["kind"] != "hydrofoil" or status["status"] != "complete":
        raise ValueError("expected a completed hydrofoil run")
    meta = _read(folder, "metadata.json")
    h = _history(folder, "history.csv")
    dt, t, z = case["dt_s"], h["time_s"], h["tip_z_m"]
    if not np.array_equal(t, dt * np.arange(1, case["steps"] + 1)):
        raise ValueError("missing accepted steps")
    energy = h["kinetic_J"] + h["elastic_J"]
    report = dict(
        samples=len(t),
        dt_s=dt,
        lattice_sound_m_s=meta["lattice_sound_m_s"],
        vertical_m=_spectrum(z, dt),
        horizontal_m=_spectrum(h["tip_x_m"], dt),
        exterior_lift=_spectrum(h["CL_exterior_estimate"], dt),
        tap_difference_Pa=_spectrum(h["lower_p_Pa"] - h["upper_p_Pa"], dt),
        peak_twist_deg=max(abs(h["twist_deg"])),
        absolute_energy_error_J=max(abs(h["energy_error_J"])),
        relative_energy_error=max(abs(h["energy_error_J"])) / max(energy) if max(energy) else None,
        net_work_J=h["work_J"].sum(),
        max_ratio=max(h["ratio"]),
        history_sha256=sha256(folder / "history.csv"),
    )
    with np.load(folder / "fields.npz", allow_pickle=False) as fields:
        pressure = fields["bulk_gauge_pressure_Pa"]
        report["sampled_mean_pressure_Pa"] = pressure.mean()
        report["sampled_peak_abs_pressure_Pa"] = max(abs(pressure))
        # Independent plate-strip estimate based on the polygonal root.
        # Width b, equivalent uniform thickness t = section_area / b.
        nc, ns, nt = case["shape"]
        root = fields["points"].reshape(nc + 1, ns + 1, nt + 1, 3)[:, 0]
        centre = (root[:, 0] + root[:, -1]) / 2
        width = np.linalg.norm(centre[-1] - centre[0])
        length = np.linalg.norm(np.diff(centre, axis=0), axis=1)
        thickness = np.linalg.norm(root[:, -1] - root[:, 0], axis=1)
        area = length @ ((thickness[1:] + thickness[:-1]) / 2)
        ratio = np.pi * width**2 / (4 * area) * case["rho_kg_m3"] / meta["material"]["density"]
        report["plate_strip"] = dict(
            root_area_m2=area,
            modeled_chord_m=width,
            mean_thickness_m=area / width,
            inertia_ratio=ratio,
            frequency_Hz=meta["dry_clamped_first_Hz"] / np.sqrt(1 + ratio),
        )
    if not case["speed_m_s"]:
        times = _crossings(t, z)
        report["upward_crossings_s"] = times
        if len(times) >= 2:
            f = 1 / np.diff(times).mean()
            report["crossing_Hz"] = f
            report["apparent_inertia_ratio"] = (meta["dry_clamped_first_Hz"] / f) ** 2 - 1
        return report

    pre = _history(folder, "rigid.csv")
    mask = (pre["time_s"] > 1) & (pre["time_s"] <= 2)
    if pre["time_s"][-1] >= 2 and mask.any():
        report["rigid_1s_to_2s"] = {
            key: _spectrum(pre[key][mask], dt)
            for key in ("CL", "CD", "wake_z_m_s", "upstream_z_m_s")
        }
        report["rigid_1s_to_2s"]["half_means_CL"] = [
            a.mean() for a in np.array_split(pre["CL"][mask], 2)
        ]
    if "covered_sites" in h:
        events = h["covered_sites"] + h["uncovered_sites"] > 0
        jump = abs(np.diff(h["CL"], prepend=pre["CL"][-1]))
        report["occupancy"] = dict(
            steps=int(events.sum()),
            median_jump=np.median(jump),
            peak_jump=max(jump),
            peak_at_event=max(jump[events]) if events.any() else None,
        )
    if case["paired_rigid"]:
        fixed = _history(folder, "control.csv")
        if not np.array_equal(t, fixed["time_s"]):
            raise ValueError("rigid continuation is not aligned with flexible release")
        for key in ("CL", "CD"):
            delta = h[key + "_exterior_estimate"] - fixed[key]
            result = _spectrum(delta, dt)
            result["peak_abs"] = max(abs(delta))
            result["rigid_mean"] = fixed[key].mean()
            # Phase at the dominant displacement bin, positive when force leads.
            k = np.argmax(abs(np.fft.rfft(z - z.mean()))[1:]) + 1 if len(t) > 1 else 0
            if k:
                a = np.fft.rfft(delta - delta.mean())[k]
                b = np.fft.rfft(z - z.mean())[k]
                if abs(a) * abs(b):
                    result["phase_vs_vertical_deg"] = np.angle(a * np.conj(b), deg=True)
            report[f"motion_change_{key}"] = result
    return report


def plot(still, half, moving, no_weight, out):
    """Plot unfiltered accepted data and isolated published targets."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    comparison = compare(still, half, moving)
    if _read(no_weight, "case.json") != dict(_read(moving, "case.json"), net_weight=False):
        raise ValueError("weight sensitivity must match the primary run")
    if sha256(moving / "control.csv") != sha256(no_weight / "control.csv"):
        raise ValueError("weight sensitivity must use identical rigid history")
    a, b, m, w = (_history(path, "history.csv") for path in (still, half, moving, no_weight))
    pre = _history(moving, "rigid.csv")
    control = _history(moving, "control.csv")
    teal, blue, orange, ink = "#007b70", "#395ba9", "#c15b23", "#1b3043"
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#96a5b3",
            "xtick.color": "#405060",
            "ytick.color": "#405060",
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.3))
        fig.subplots_adjust(
            left=0.083, bottom=0.117, right=0.974, top=0.82, hspace=0.55, wspace=0.24
        )
        fig.text(0.035, 0.94, "A flexible NACA 0015 in water", fontsize=19, weight="bold")
        fig.text(
            0.036,
            0.894,
            "Terra + ASTRA   /   16 cells per nominal chord   /   Sharp surface   /   15° incidence",
            fontsize=11,
        )
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d8e0e5", linewidth=0.7)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.margins(x=0)
        ax = axes[0, 0]
        for h, color, label, f in zip(
            (a, b), (teal, blue), ("50 µs", "25 µs"), comparison["immersed_first_Hz"]
        ):
            text = label + (f"   {f:.2f} Hz" if f else "")
            ax.plot(h["time_s"] * 1e3, h["tip_z_m"] * 1e6, color=color, label=text)
        ax.set(
            title="A    First-mode release in still water",
            xlabel="Time after release (ms)",
            ylabel="Leading-edge rise (µm)",
            xlim=(0, 100),
            yticks=[-20, -10, 0, 10, 20],
        )
        ax.legend(loc="upper right", fontsize=8.5, ncol=2)
        ax.margins(y=0.20)
        ax = axes[0, 1]
        mask = pre["time_s"] > 1
        for key, color, band in (("CL", teal, (0.45, 0.50)), ("CD", blue, (0.18, 0.22))):
            ax.axhspan(*band, color=color, alpha=0.13)
            ax.plot(pre["time_s"][mask], pre[key][mask], color=color, linewidth=1.0, label=key)
        ax.set(
            title="B    Rigid precursor at 1 m/s",
            xlabel="Time from flow start (s)",
            ylabel="Force coefficient",
            xlim=(1, 2),
            yticks=[0.2, 0.3, 0.4, 0.5],
        )
        ax.legend(ncol=2, fontsize=8.5)
        ax = axes[1, 0]
        time = m["time_s"] * 1e3
        for h, color, label in ((m, teal, "Submerged weight"), (w, blue, "No weight")):
            ax.plot(time, h["tip_z_m"] * 1e6, label=label, color=color)
        ax.scatter(8, 40, s=42, marker="D", color=orange, label="Published peak", zorder=4)
        ax.set(
            title="C    Weight sensitivity after release",
            xlabel="Time after release (ms)",
            ylabel="Leading-edge rise (µm)",
            xlim=(0, 50),
        )
        ax.legend(loc="upper left", fontsize=8.1, ncol=3, columnspacing=0.8)
        ax.set_ylim(top=ax.get_ylim()[1] + 0.24 * np.ptp(ax.get_ylim()))
        ax = axes[1, 1]
        ax.plot(time, m["CL"], color=teal, label="Flexible")
        ax.plot(time, control["CL"], color=orange, label="Held rigid")
        ax.set(
            title="D    Same flow state at release",
            xlabel="Time after release (ms)",
            ylabel="Lift coefficient",
            xlim=(0, 50),
        )
        ax.legend(ncol=2, fontsize=8.5)
        fig.text(
            0.036,
            0.024,
            "Shading marks the comparison bands. The diamond estimates the first peak in Salmon & Chatellier (2022), Fig. 10.",
            fontsize=9,
        )
        fig.savefig(out, dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("generate", help="write cases without starting simulations")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--coarse-threads", type=int, default=1, help="workers for 8/c cases")
    p.add_argument(
        "--skin-threads", type=int, default=1, help="workers for 24/c skin and offset controls"
    )
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("dry", help="dry structural refinement and shape sensitivities")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-fine", action="store_true", help="omit fine solve and pass/fail checks")
    p = sub.add_parser("release", help="replay a trusted moving run without submerged weight")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("audit", help="analyze accepted hydrofoil histories independently")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("plot", help="compare releases and rigid histories")
    p.add_argument("still", type=Path)
    p.add_argument("half", type=Path)
    p.add_argument("moving", type=Path)
    p.add_argument("no_weight", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("compare", help="score three matching wet arms at one resolution")
    p.add_argument(
        "--level", type=int, choices=[16, 24, 32], default=16, help="fluid cells per chord"
    )
    p.add_argument("still", type=Path)
    p.add_argument("half", type=Path, help="still water with half the time step")
    p.add_argument("moving", type=Path)
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.out, args.threads, args.coarse_threads, args.skin_threads)
    elif args.action == "dry":
        dry(args.out, args.skip_fine)
    elif args.action == "release":
        release(args.source, args.out)
    elif args.action == "audit":
        if len({p.name for p in args.runs}) != len(args.runs):
            parser.error("please use distinct names for each run")
        save_json(args.out, {p.name: audit(p) for p in args.runs})
    elif args.action == "plot":
        plot(args.still, args.half, args.moving, args.no_weight, args.out)
    else:
        print(json.dumps(compare(args.still, args.half, args.moving, level=args.level), indent=2))


if __name__ == "__main__":
    main()
