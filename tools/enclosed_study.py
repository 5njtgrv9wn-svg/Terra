"""Compare independent inner ASTRA grids with acoustic and empty controls."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from terra.brace import _choose
from terra.output import save_json, sha256
from tools.evolution_audit import audit as audit_growth
from tools.pocket_study import inspect

BASE = Path(__file__).resolve().parents[1] / "cases" / "wing-enclosed.json"


def cases(extended=False, controls=False, impulse=False):
    src = json.loads(BASE.read_text())
    yield "grid", src
    original = deepcopy(src)
    for p in original["pockets"]:
        p["lattice"]["mass_rule"] = "reference"
    yield "reference", original
    reduced = deepcopy(src)
    for p in reduced["pockets"]:
        p["lattice"]["bulk_tau"] = 0.51
    yield "reduced", reduced
    fine = deepcopy(src)
    fine["lattice_speed"] *= 0.5
    for name in ("ramp_steps", "steps"):
        fine[name] *= 2
    for p in fine["pockets"]:
        p["lattice"]["padding"] = 5
    yield "half", fine
    acoustic = deepcopy(src)
    for p in acoustic["pockets"]:
        del p["lattice"]
    yield "acoustic", acoustic
    for name, base in (("empty", acoustic), ("passive", src)):
        yield (
            name,
            dict(
                base,
                pockets=[dict(p, initial_Pa=0.0, filled=name != "empty") for p in base["pockets"]],
            ),
        )
    molecular = deepcopy(src)
    for p in molecular["pockets"]:
        p["lattice"]["cs"] = 0.0
    yield "molecular", molecular
    if controls:
        # Factorial grid and physical time step. At a fixed interior sound speed,
        # dt alone sets the sealed grid resolution. Exterior sound speed depends
        # on dx / dt. The diagonal pair holds that ratio constant.
        yield "outer32", dict(src, cells_per_chord=32, lattice_speed=0.006)
        yield "both32", dict(fine, cells_per_chord=32, lattice_speed=0.003)
        yield "acoustic-half", dict(fine, pockets=acoustic["pockets"])
        yield (
            "acoustic-both32",
            dict(fine, cells_per_chord=32, lattice_speed=0.003, pockets=acoustic["pockets"]),
        )
    if extended:
        for name, base in (("grid", src), ("acoustic", acoustic)):
            yield name + "-long", dict(base, ramp_steps=8000, steps=40000, snapshots=81)

    if impulse:
        # An exact duplicate under the new coupling code establishes
        # comparability with the earlier endpoint study before changing timing.
        yield "duplicate", deepcopy(src)
        option = deepcopy(src)
        for chamber in option["pockets"]:
            chamber["lattice"]["time_scheme"] = "impulse"
        if json.loads(BASE.with_name("wing-enclosed-impulse.json").read_text()) != option:
            raise ValueError("the impulse example must only change chamber timing")
        yield "impulse", option
        if extended:
            yield "impulse-long", dict(option, ramp_steps=8000, steps=40000, snapshots=81)
        if controls:
            fine = deepcopy(fine)
            for chamber in fine["pockets"]:
                chamber["lattice"]["time_scheme"] = "impulse"
            yield "impulse-both32", dict(fine, cells_per_chord=32, lattice_speed=0.003)


def generate(root, extended=False, controls=False, impulse=False):
    root.mkdir(parents=True, exist_ok=False)
    for label, cfg in cases(extended, controls, impulse):
        save_json(root / f"volume-{label}.json", cfg)


def compare(run, reference):
    """Compare equal physical times. Only sub-sample integer step ratios."""
    factor, extra = divmod(len(run), len(reference))
    if (
        not factor
        or extra
        or not np.allclose(
            run["time_s"][factor - 1 :: factor], reference["time_s"], atol=1e-15, rtol=1e-13
        )
    ):
        raise ValueError("incompatible chamber comparison clocks")
    out = {}
    for key in (
        "tip_z_m",
        "lift_N",
        "cell_stress_Pa",
        "upper_p_Pa",
        "inlet_p_Pa",
        "front_mean_Pa",
        "aft_mean_Pa",
        "front_peak_speed_m_s",
        "aft_peak_speed_m_s",
    ):
        if key in run.dtype.names and key in reference.dtype.names:
            delta = run[key][factor - 1 :: factor] - reference[key]
            scale = np.linalg.norm(reference[key])
            out[key] = dict(
                max_abs=abs(delta).max(),
                rms=np.sqrt(np.mean(delta**2)),
                relative_l2=np.linalg.norm(delta) / scale if scale else None,
            )
    return out


def selection(search, source):
    """Tie the winning physical cut to the source fields and bounded search."""
    data = json.loads((search / "report.json").read_text())
    winner = _choose(data["trials"])
    if data["status"] != "selected" or winner is None:
        raise ValueError("expected a completed support search with a feasible layout")
    chosen = data["selected"]
    folder = f"trial-{winner['trial']:03d}"
    if (
        chosen["trial"] != winner["trial"]
        or winner["folder"] != folder
        or chosen["folder"] != folder
        or chosen["ratio"] != winner["ratio"]
        or chosen["objective"] != winner["objective"]
        or winner["ratio"] < data["required_ratio"]
    ):
        raise ValueError("automatic layout differs from the winning trial")
    design = search / folder
    if not {"case_sha256", "binary_sha256", "screen_sha256", "summary_sha256"} <= winner.keys():
        raise ValueError("incomplete checksums for the automatic cut")
    for path, digest in [
        (source / "case.json", data["source_case_sha256"]),
        (source / "fields.npz", data["source_fields_sha256"]),
        (search / "selected.json", winner["case_sha256"]),
        (design / "case.json", winner["case_sha256"]),
        (design / "screen.json", winner["screen_sha256"]),
        (design / "binary.npz", winner["binary_sha256"]),
        (design / "summary.json", winner["summary_sha256"]),
    ]:
        if sha256(path) != digest:
            raise ValueError(f"automatic cut checksum mismatch for {path.name}")
    config = json.loads((design / "case.json").read_text())
    if any(list(config.get(k, [])) != winner[k] for k in ("spars", "ribs")):
        raise ValueError("support indices differ from the winning trial")
    return design, data


def report(root, extended=False, controls=False, growth=None, impulse=False, automatic=None):
    """Audit every accepted time against input, snapshots and chamber equations."""
    records, histories, traces = {}, {}, {}
    sources = {}
    astra = None
    matrix = dict(cases(extended, controls, impulse))
    baseline = "impulse-long" if impulse else "grid-long"
    jobs = {name: (root / ("volume-" + name), cfg, None) for name, cfg in matrix.items()}
    changes = None
    if growth is not None:
        if not extended:
            raise ValueError("the design study uses the slower extended startup")
        changes, _ = audit_growth(growth, jobs[baseline][0])
        for row in changes["cycles"]:
            tag = f"{row['cycle']:03d}"
            jobs["cut-" + tag] = (
                growth / ("flow-" + tag),
                matrix[baseline],
                growth / ("design-" + tag),
            )
    search = None
    if automatic is not None:
        if not extended:
            raise ValueError("the support study requires the extended startup")
        layout, search = selection(automatic[0], jobs[baseline][0])
        jobs["automatic"] = (automatic[1], matrix[baseline], layout)
    for name, (path, cfg, design) in jobs.items():
        info, h, keys, hashes = inspect(path, cfg, design)
        family = (
            "timing"
            if name.startswith(("duplicate", "impulse"))
            or (impulse and (name.startswith("cut-") or name == "automatic"))
            else "original"
        )
        if hashes[0] != sources.setdefault(family, hashes[0]) or (
            astra is not None and hashes[1] != astra
        ):
            raise ValueError("source or flow build differs within a chamber series")
        astra = hashes[1]
        info["source_group"] = family
        data = json.loads((path / "metadata.json").read_text())
        keys += ["upper_p_Pa", "inlet_p_Pa"]
        dt = data["lattice_dt_s"]
        model = data["astra"]
        for p in cfg["pockets"]:
            if "lattice" not in p:
                continue
            lattice = p["lattice"]
            k = p["name"]
            chamber = info["chambers"][k]
            raw = data["pockets"][k]
            if (
                chamber["mass_rule"] != lattice.get("mass_rule", "volume")
                or raw.get("time_scheme", "endpoint") != lattice.get("time_scheme", "endpoint")
                or raw["bulk_tau"] != lattice.get("bulk_tau", 1.0)
                or not chamber["impulse_reconstructed"]
                or raw["astra"]["dt"] != dt
                or raw["astra"]["cs"] != lattice["cs"]
                or raw["astra"]["nu"] != lattice["nu_m2_s"]
            ):
                raise ValueError("chamber controls do not match the recorded solve")
            chamber["bulk_tau"] = raw["bulk_tau"]
            keys.append(k + "_peak_speed_m_s")
        # Late statistics have the same duration for each member of a pair.
        # Keep startup in global extrema, even if later plots show a shorter window.
        late = h["time_s"] > h["time_s"][-1] * 0.5
        outer = h["outer_work_J"] if "outer_work_J" in h.dtype.names else h["work_J"]
        info.update(
            dt_s=dt,
            duration_s=h["time_s"][-1],
            ramp_s=cfg["ramp_steps"] * dt,
            exterior_sound_m_s=model["dx"] / (np.sqrt(3) * dt),
            peak_upper_pressure_Pa=abs(h["upper_p_Pa"]).max(),
            peak_inlet_pressure_Pa=abs(h["inlet_p_Pa"]).max(),
            net_outer_work_J=outer.sum(),
            total_work_J=h["work_J"].sum(),
            late_mean_tip_m=h["tip_z_m"][late].mean(),
            late_tip_range_m=np.ptp(h["tip_z_m"][late]),
            late_rms_lift_N=h["lift_N"][late].std(),
            max_work_split_error_J=(
                abs(h["work_decomposition_error_J"]).max() if info["chambers"] else None
            ),
        )
        # The published curves are reduced. All comparisons use full records.
        show = np.linspace(0, len(h) - 1, min(501, len(h)), dtype=int)
        for key in keys:
            show = np.union1d(show, [h[key].argmin(), h[key].argmax()])
        traces[name] = {key: np.asarray(h[key][show], dtype=float) for key in keys}
        records[name], histories[name] = info, h
    pairs = [
        ("grid", "reference"),
        ("reduced", "grid"),
        ("half", "grid"),
        ("acoustic", "grid"),
        ("molecular", "grid"),
        ("grid", "passive"),
        ("passive", "empty"),
    ]
    if controls:
        pairs.extend(
            [
                ("outer32", "grid"),
                ("both32", "grid"),
                ("both32", "half"),
                ("both32", "outer32"),
                ("acoustic-half", "half"),
                ("acoustic-both32", "both32"),
            ]
        )
    if impulse:
        a, b = records["grid"], records["duplicate"]
        for key in ["history_sha256", "fields_sha256", "case_sha256"]:
            if a[key] != b[key]:
                raise ValueError("repeated endpoint run differs from the original")
        for k, region in a["chambers"].items():
            if region["pressure_archive"] != b["chambers"][k]["pressure_archive"]:
                raise ValueError("repeated chamber fields differ from the original")
        pairs.append(("impulse", "duplicate"))
        if controls:
            pairs.append(("impulse-both32", "both32"))
        if extended:
            pairs.append(("impulse-long", "grid-long"))
    if extended:
        pairs.append(("acoustic-long", baseline))
        pairs.extend((k, baseline) for k in jobs if k.startswith("cut-"))
        if automatic is not None:
            pairs.append(("automatic", baseline))
            pairs.extend(("automatic", k) for k in jobs if k.startswith("cut-"))
    return dict(
        inputs=matrix,
        evolution=changes,
        **({"support_search": search} if search is not None else {}),
        runs=records,
        traces=traces,
        differences={a + "_vs_" + b: compare(histories[a], histories[b]) for a, b in pairs},
        source_sha256=sources,
        astra_sha256=astra,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", type=Path)
    mode.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--impulse", action="store_true")
    p.add_argument("--growth", type=Path)
    p.add_argument("--automatic", type=Path, nargs=2, metavar=("SEARCH", "FLOW"))
    a = p.parse_args()
    if a.generate is not None:
        if a.out or a.growth or a.automatic:
            p.error("use --generate with a new directory")
        generate(a.generate, a.extended, a.controls, a.impulse)
    else:
        if not a.out or a.out.exists():
            p.error("supply a new JSON file with --out")
        save_json(a.out, report(a.runs, a.extended, a.controls, a.growth, a.impulse, a.automatic))


if __name__ == "__main__":
    main()
