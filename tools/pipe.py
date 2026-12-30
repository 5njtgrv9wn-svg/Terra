"""Measure liquid modes and replay the comparison protocol in docs/bore.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.bore import fill_bore
from terra.cavity import Cavity
from terra.mesh import tube
from terra.output import save_json, sha256

BASE = Path(__file__).resolve().parents[1] / "cases" / "crossflow-3d.json"


def cases(threads=1, *, feedback=False):
    """Keep the end load, ramp and observation length constant in SI units."""
    c = json.loads(BASE.read_text())
    c["threads"] = threads
    b = c["bore"]
    off = dict(b, inlet=0.0)
    half = dict(
        c,
        steps=c["steps"] * 2,
        ramp_steps=c["ramp_steps"] * 2,
        lattice_speed=c["lattice_speed"] / 2,
    )
    gas = dict(
        c,
        steps=c["steps"] * 3 // 2,
        ramp_steps=c["ramp_steps"] * 3 // 2,
        cells_per_diameter=c["cells_per_diameter"] * 3 // 2,
    )
    runs = {
        "pulse": c,
        "control": dict(c, bore=off),
        "half-dt": half,
        "half-control": dict(half, bore=off),
        "duct": dict(c, bore={k: v for k, v in b.items() if k != "model"}),
        "n24": dict(c, shape=[2, 24, 12]),
        "axial24": dict(c, shape=[2, 32, 24]),
        "gas18": gas,
        "gas18-control": dict(gas, bore=off),
    }
    if feedback:
        # Match the physical acoustic speed of half-dt at the refined
        # resolution. The shorter gas step changes the lattice Mach number.
        fine = dict(
            gas,
            steps=2 * gas["steps"],
            ramp_steps=2 * gas["ramp_steps"],
            lattice_speed=half["lattice_speed"],
        )
        runs["gas18-half"] = fine
        runs["gas18-half-control"] = dict(fine, bore=off)
    return runs


def pilot(case):
    """Exercise pressure loading in a short pilot. Exclude this from comparisons."""
    dx = 2 * case["outer_m"] / case["cells_per_diameter"]
    c = dict(case, steps=80, snapshots=3, ramp_steps=30)
    if isinstance(c["bore"]["inlet"], dict):
        end = dict(
            c["bore"]["inlet"],
            start_s=0.0,
            duration_s=30 * dx * c["lattice_speed"] / case["speed_m_s"],
        )
        c["bore"] = dict(c["bore"], inlet=end)
    return c


def mode(nz, nt=16):
    """Axial standing wave in an impermeable liquid volume with no wall motion."""
    L, c = 0.08, 1480.0
    grid = fill_bore(tube(0.008, 0.010, L, [1, nt, nz]))
    exact = c / (2 * L)
    n = 12 * nz
    dt = 1 / (n * exact)
    p0 = 100 * np.cos(np.pi * grid.points[:, 2] / L)
    fluid = Cavity(grid.points, grid.cells, dt=dt, rho=1000.0, speed=c, p0=p0)
    energy = fluid.energy()
    peaks = [grid.average @ p0[grid.stations[0]]]
    error = spread = 0.0
    for _ in range(5 * n):
        fluid.trial()
        fluid.commit()
        p = fluid.pressure[grid.stations]
        peaks.append(grid.average @ p[0])
        spread = max(spread, np.ptp(p, axis=1).max())
        error = max(error, abs(fluid.energy() / energy - 1))
    trace = np.array(peaks)
    idx = np.where((trace[:-1] > 0) & (trace[1:] <= 0))[0]
    if len(idx) < 4:
        raise ValueError("too few downward crossings")
    t = dt * (idx + trace[idx] / (trace[idx] - trace[idx + 1]))
    f = (len(t) - 1) / (t[-1] - t[0])
    return dict(
        nz=nz,
        nt=nt,
        cells=len(grid.cells),
        dt_s=dt,
        reference_Hz=exact,
        frequency_Hz=f,
        error_fraction=f / exact - 1,
        crossings_s=t,
        energy_drift_fraction=error,
        max_sectional_range_Pa=spread,
        pressure_amplitude_Pa=100.0,
    )


def _history(path, cfg):
    state = json.loads((path / "status.json").read_text())
    if state["status"] != "complete" or state["samples"] != cfg["steps"]:
        raise ValueError(f"incomplete run {path.name}")
    if json.loads((path / "case.json").read_text()) != cfg:
        raise ValueError(f"unexpected configuration in {path.name}")
    d = np.genfromtxt(path / "history.csv", delimiter=",", names=True)
    if len(d) != cfg["steps"] or not np.allclose(
        d["step"], np.arange(1, len(d) + 1), rtol=0, atol=0
    ):
        raise ValueError("expected all accepted steps")
    meta = json.loads((path / "metadata.json").read_text())
    if not np.isfinite(d.view(float)).all() or not np.allclose(
        d["time_s"], meta["lattice_dt_s"] * d["step"], atol=1e-14, rtol=1e-11
    ):
        raise ValueError("non-finite result or malformed clock")
    return d, meta


def comparisons(root, *, feedback=False):
    """Require matching case inputs and the same ASTRA build for the whole series."""
    versions = None
    raw = {}
    metrics = {}
    inputs = cases(feedback=feedback)
    for name, cfg in inputs.items():
        folder = root / ("pipe-" + name)
        d, m = _history(folder, cfg)
        key = m["astra_sha256"], m["source_sha256"]
        if versions is None:
            versions = key
        if key != versions:
            raise ValueError("comparison requires matching versions")
        summary = json.loads((folder / "summary.json").read_text())
        stored = (d["bore_energy_J"] + d["kinetic_J"] + d["elastic_J"]).max()
        scale = max(stored, abs(d["gas_work_J"]).max(), abs(d["end_work_J"]).max())
        if scale <= 0:
            raise ValueError("missing applied work")
        metrics[name] = dict(
            case_sha256=sha256(folder / "case.json"),
            history_sha256=sha256(folder / "history.csv"),
            dt_s=m["lattice_dt_s"],
            steps=len(d),
            cells=m["cells"],
            gas_sound_speed_m_s=cfg["speed_m_s"] / (np.sqrt(3) * cfg["lattice_speed"]),
            gas_cells_per_diameter=cfg["cells_per_diameter"],
            liquid_cells=m.get("fluid_cells", cfg["shape"][-1]),
            reference_energy_J=scale,
            max_relative_balance=abs(d["energy_defect_J"]).max() / scale,
            peak_original_probe_Pa=abs(d["inside_p_Pa"]).max(),
            peak_time_s=d["time_s"][np.argmax(abs(d["midpoint_p_Pa"]))],
            **summary,
        )
        raw[name] = d
    elapsed = cases()["pulse"]["bore"]["inlet"]["start_s"]
    pairs = {}
    keys = ["midpoint_p_Pa", "radial_m", "gas_drag_N", "center_x_m", "gas_lift_N"]
    baselines = {"half-control": "half-dt", "gas18-control": "gas18"}
    if feedback:
        baselines["gas18-half-control"] = "gas18-half"
    for name in list(inputs)[1:]:
        a, b = raw[baselines.get(name, "pulse")], raw[name]
        # Compare points at exactly coincident physical times. For 18 sites
        # this is every second coarse time and every third fine time.
        common = np.gcd(len(a), len(b))
        sa, sb = len(a) // common, len(b) // common
        a, b = a[sa - 1 :: sa], b[sb - 1 :: sb]
        if not np.allclose(a["time_s"], b["time_s"], rtol=0, atol=1e-14):
            raise ValueError("clocks differ")
        selected = a["time_s"] > elapsed + 1e-14
        pre, post = {}, {}
        for key in keys:
            difference = np.abs(a[key] - b[key])
            pre[key] = difference[~selected].max()
            post[key] = difference[selected].max()
        pairs[name] = dict(
            baseline=baselines.get(name, "pulse"),
            matched_times=len(a),
            pre_max_difference=pre,
            post_max_difference=post,
        )
    unchanged = all(
        value == 0.0
        for k in ("control", *baselines)
        for value in pairs[k]["pre_max_difference"].values()
    )
    return dict(
        metrics=metrics,
        differences=pairs,
        paired_identical_before_pulse=unchanged,
        energy_check=all(v["max_relative_balance"] < 1e-4 for v in metrics.values()),
    ), raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    for name in ("generate", "modes", "compare"):
        p = action.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name == "compare":
            p.add_argument("run_folder", type=Path)
        if name != "modes":
            p.add_argument(
                "--feedback",
                action="store_true",
                help="include paired half-speed lattice runs at 18 sites",
            )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "generate":
        for name, cfg in cases(feedback=args.feedback).items():
            for prefix, v in (("", cfg), ("pilot-", pilot(cfg))):
                save_json(args.out / (prefix + "pipe-" + name + ".json"), v)
    elif args.action == "modes":
        results = [mode(n) for n in (4, 8, 16, 32)]
        e = np.abs([row["error_fraction"] for row in results])
        save_json(
            args.out / "modes.json",
            dict(
                levels=results,
                order=np.log2(e[:-1] / e[1:]),
                passed=bool((np.diff(e) < 0).all() and e[-1] < 0.01),
            ),
        )
    else:
        metrics, _ = comparisons(args.run_folder, feedback=args.feedback)
        save_json(args.out / "comparison.json", metrics)


if __name__ == "__main__":
    main()
