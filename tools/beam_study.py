"""Generate and audit free cantilever releases on the measured 0.50c setting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.beam_history import _close, checked_history, history, window
from terra.beam_history import _fit as _fit
from terra.beam_history import frames as frames
from terra.beam_wing import BeamDynamics, beam_case
from terra.output import save_json, sha256
from tools.beam_baseline import common_path, pair
from tools.beam_replay import _record
from tools.replay_events import check_event

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "cases/beam-wing.json"
WALLS = ("roma", "sharp", "bao5")
STARTS = (0.35, 0.55, 0.75)
CONTROLS = {
    "one": {},
    "offset": {"offset_dx": 0.25},
    "zero": {"gust_cycles": 0, "gust_frequency_Hz": 0.0, "gust_amplitude_m_s": 0.0},
    "half-gust": {"gust_amplitude_m_s": 0.01},
    "tenth": {"gust_amplitude_m_s": 0.002},
    "small": {"gust_amplitude_m_s": 0.0002},
    "rotating": {"beam_motion": "rotating"},
    "rotating-small": {"beam_motion": "rotating", "gust_amplitude_m_s": 0.0002},
    "double-gust": {"gust_amplitude_m_s": 0.04},
    "impulse": {"outer_time_scheme": "impulse"},
    "damped": {"modal_damping": 0.01},
    "fine": {"shape": [24, 48, 2]},
    "large": {"clearance": [2.5, 5.5, 1.5, 2.5]},
    "halfdt": {"lattice_speed": 0.03},
    "wale": {"cs": 0.0, "sgs": "wale", "cw": 0.5},
}


def case(wall, percent=100, level=16, control="one", threads=1):
    if wall not in WALLS or control not in CONTROLS or (control == "impulse" and wall != "sharp"):
        raise ValueError("expected a supported wall and control")
    if not (type(percent) is int and 1 <= percent <= 300 and type(level) is int and level >= 8):
        raise ValueError("use an integer percentage from 1 to 300 and at least 8 sites per chord")
    if type(threads) is not int or not 1 <= threads <= 96:
        raise ValueError("expected 1..96 threads")
    c = json.loads(SEED.read_text())
    c.update(CONTROLS[control])
    if wall == "sharp":
        c.update(wall=wall, displaced_mass=False, link_retry=True)
    if wall == "bao5":
        c.update(marker_kernel=wall)
    speed = c["speed_m_s"] * percent / 100
    dt = c["chord_m"] / level * c["lattice_speed"] / speed
    return dict(
        c,
        threads=threads,
        speed_m_s=speed,
        cells_per_chord=level,
        steps=round(1.5 / dt),
        ramp_steps=round(0.04 / dt),
    )


def generate(dest, walls, speeds, levels, control="one", threads=1):
    inputs = {}
    for level in levels:
        for speed in speeds:
            for wall in walls:
                cfg = case(wall, speed, level, control, threads)
                key = f"cantilever-{wall}-{speed}-{level}-{control}"
                if key in inputs:
                    raise ValueError("repeated case")
                inputs[key] = cfg
                inputs["pilot-" + key] = dict(cfg, steps=128 if level <= 16 else 80, snapshots=2)
    dest.mkdir(parents=True, exist_ok=False)
    for key, cfg in inputs.items():
        save_json(dest / (key + ".json"), cfg)


def _test_specimen(c, duration=1.5):
    reference = json.loads(SEED.read_text())
    if not np.isclose(c.dt * c.steps, duration, rtol=0, atol=c.dt * 0.5001):
        raise ValueError(f"expected a {duration:g} s release")
    for name in ("chord_m", "span_m", "rho_kg_m3", "nu_m2_s"):
        if not np.isclose(getattr(c, name), reference[name], rtol=1e-10, atol=0):
            raise ValueError(f"unexpected {name}")
    if any(
        not np.isclose(getattr(c.beam, key), value, rtol=1e-10, atol=0)
        for key, value in reference["beam"].items()
    ):
        raise ValueError("expected the specified aft-mass beam")
    if c.gust_amplitude_m_s > 0 and (c.gust_cycles != 1 or c.gust_frequency_Hz != 8):
        raise ValueError("expected a single 8 Hz pulse")


def _failed(folder, status, cfg):
    """Retain diagnostics and provenance for a failed run without fitting a prefix."""
    args = dict(cfg)
    del args["kind"]
    c = beam_case(args)[0]
    _test_specimen(c)
    count = status["samples"]
    meta = json.loads((folder / "metadata.json").read_text())
    if (
        type(count) is not int
        or not 0 <= count < c.steps
        or meta.get("restart_step") != 0
        or meta.get("mechanics") != "beam"
        or c.beam_motion != "linear"
    ):
        raise ValueError("expected a partial linear trajectory starting at step zero")
    error = status.get("error", "")
    if status.get("exception") == "ConvergenceError" and error:
        reason = "coupling"
    elif status.get("exception") == "RuntimeError" and "outside low-Mach limits" in error:
        reason = "fluid guard"
    else:
        raise ValueError("unrecognized failure, inspect the solver status")
    row = dict(
        status="failed",
        accepted_steps=count,
        case=cfg,
        reason=reason,
        status_sha256=sha256(folder / "status.json"),
        metadata_sha256=sha256(folder / "metadata.json"),
    )
    if count:
        h = history(folder / "history.csv", count)
        _close(h["step"], np.arange(1, count + 1), "accepted steps", rtol=0)
        _close(h["time_s"], c.dt * h["step"], "physical time")
        energy = h["kinetic_J"] + h["elastic_J"]
        deficit = energy - np.cumsum(h["work_J"] - h["damping_J"])
        _close(deficit, h["energy_error_J"], "energy error", atol=1e-13)
        row.update(
            history_sha256=sha256(folder / "history.csv"),
            last_s=h["time_s"][-1],
            peak_tip_m=max(abs(h["tip_z_m"])),
            peak_twist_deg=max(abs(h["twist_deg"])),
            peak_rotation_rad=max(h["max_rotation_rad"]),
            max_ratio=max(h["ratio"]),
            max_energy_defect_J=max(abs(deficit)),
            peak_energy_J=max(energy),
        )
    return row


def summarize(folder, *, duration=1.5):
    status = json.loads((folder / "status.json").read_text())
    cfg = json.loads((folder / "case.json").read_text())
    if status["status"] == "failed" and cfg.get("kind") == "beam-wing":
        return _failed(folder, status, cfg)
    c, beam, count, damping, rec = _record(folder)
    _test_specimen(c, duration)
    meta = json.loads((folder / "metadata.json").read_text())
    score = json.loads((folder / "summary.json").read_text())
    dyn = BeamDynamics(c, c.structural_geometry, beam, count, damping)
    if list(meta["astra"]["shape"]) != list(c.flow_options["shape"]):
        raise ValueError("wrong fluid grid")
    _close(meta["frequencies_Hz"], dyn.frequencies, "dry frequencies")
    h, checks, impulse, energy = checked_history(folder, c, dyn, rec, score)
    diagnostics = dict()
    if c.wall == "sharp":
        for k in ("covered_sites", "uncovered_sites", "fallback_links", "links"):
            diagnostics[k] = int(h[k].sum())
            _close(score["total_" + k], diagnostics[k], "total " + k, atol=0, rtol=0)
        diagnostics["transitions"] = transitions(h)
        if c.link_retry:
            files = sorted(folder.glob("retry-*.json"))
            diagnostics["retries"] = {p.name: sha256(p) for p in files}
            indices = np.flatnonzero(h["discarded_trials"])
            if len(files) != score.get("retried_steps", 0) or len(files) != len(indices):
                raise ValueError("inconsistent number of sharp retries")
            for i, path in zip(indices, files):
                row = {k: col[i] for k, col in h.items()}
                check_event(json.loads(path.read_text()), row, c.controls.get("max_iter", 40))
    else:
        diagnostics["mean_post_slip_over_U"] = (
            h["slip_rms_m_s"][h["time_s"] >= STARTS[0]].mean() / c.speed_m_s
        )
    checks["mean_iterations"] = h["iterations"].mean()
    windows = [window(h, rec, start, impulse) for start in STARTS]
    # This additional check was proposed after observing the first growing
    # trace. Keep the original fixed windows regardless of the outcome.
    limit = 0.05
    rotation = h["max_rotation_rad"]
    exceed = np.flatnonzero(rotation > limit)
    diagnostics["rotation_check"] = dict(
        limit_rad=limit,
        first_above_s=h["time_s"][exceed[0]] if len(exceed) else None,
        peak_rad=rotation.max(),
        fraction_above=len(exceed) / len(rotation),
        early_peak_rad=rotation[h["time_s"] <= 0.8 + 1e-12].max(),
    )
    early = window(h, rec, 0.25, impulse, end=0.8)
    # Always use original samples for metrics. Preserve global extrema even
    # in the reduced traces intended only for visual comparison.
    h["mechanical_J"] = energy
    trace_keys = (
        "time_s",
        "mechanical_J",
        "tip_axis_z_m",
        "tip_z_m",
        "twist_deg",
        "clamp_flexure_Nm",
        "clamp_torsion_Nm",
        "max_rotation_rad",
        "CL",
    )
    show = np.unique(
        np.r_[
            np.linspace(0, c.steps - 1, 601, dtype=int),
            [idx for k in trace_keys for idx in (h[k].argmin(), h[k].argmax())],
        ]
    )
    return dict(
        status="complete",
        case=cfg,
        dt_s=c.dt,
        dry_Hz=dyn.frequencies,
        summary=score,
        consistency=checks,
        diagnostics=diagnostics,
        windows=windows,
        early=early,
        sha256={
            p: sha256(folder / p)
            for p in (
                "case.json",
                "metadata.json",
                "status.json",
                "summary.json",
                "coordinates.npz",
                "history.csv",
                "fields.npz",
            )
        },
        trace={k: h[k][show] for k in trace_keys},
    )


def _events(h):
    """Mark steps where at least one fluid site became solid or vice versa."""
    counts = np.stack([h[k] for k in ("covered_sites", "uncovered_sites", "solid_sites")])
    if not np.all(counts >= 0) or not np.all(counts == np.floor(counts)):
        raise ValueError("invalid moving-wall counts")
    _close(np.diff(counts[2]), (counts[0] - counts[1])[1:], "changing solid sites", rtol=0, atol=0)
    return np.any(counts[:2] > 0, axis=0)


def transitions(h):
    """Locate coefficient jumps. Treat a coincidence as timing evidence only."""
    changed = _events(h)
    index = np.flatnonzero(changed)
    work = h["work_J"]
    result = dict(
        steps=len(index),
        fraction=changed.mean(),
        first_step=int(index[0] + 1) if len(index) else None,
        first_s=h["time_s"][index[0]] if len(index) else None,
        signed_work_on_steps_J=work[changed].sum(),
        unsigned_work_fraction=abs(work[changed]).sum() / abs(work).sum()
        if abs(work).sum()
        else None,
    )
    for key in ("CL", "CM"):
        jump = np.diff(h[key])
        i = int(abs(jump).argmax()) + 1
        norm = jump @ jump
        result[key] = dict(
            largest_jump=jump[i - 1],
            step=i + 1,
            time_s=h["time_s"][i],
            coincident=bool(changed[i]),
            fraction_squared_jumps_on_steps=np.sum(jump[changed[1:]] ** 2) / norm if norm else None,
        )
    return result


def amplification(large, small, scale):
    """Compare raw, synchronous signals with only the forcing amplitude scaled."""
    t = large["time_s"]
    _close(t, small["time_s"], "pulse comparison times", rtol=0)
    if not np.isfinite(scale) or scale <= 1:
        raise ValueError("expected the pulse ratio above one")
    windows = []
    for start, end in ((0, 0.25), (0.25, 0.80), (0.80, 1.15), (1.15, 1.50)):
        idx = (t > start + 1e-12) & (
            (t <= end + 1e-12) if end < 1.5 else np.ones_like(t, dtype=bool)
        )
        if not np.any(idx):
            raise ValueError("empty comparison window")
        metrics = {}
        for name in (
            "tip_z_m",
            "tip_axis_z_m",
            "twist_deg",
            "clamp_torsion_Nm",
            "clamp_flexure_Nm",
            "CL",
        ):
            x, y = large[name][idx], scale * small[name][idx]
            div = np.linalg.norm(x)
            u, v = x - x.mean(), y - y.mean()
            product = np.linalg.norm(u) * np.linalg.norm(v)
            metrics[name] = dict(
                relative_difference=np.linalg.norm(y - x) / div if div else None,
                gain=np.linalg.norm(y) / div if div else None,
                correlation=(u @ v) / product if product else None,
                large_peak=max(abs(x)),
                scaled_small_peak=max(abs(y)),
            )
        windows.append(
            dict(start_s=t[idx][0], end_s=t[idx][-1], samples=int(idx.sum()), signals=metrics)
        )
    pair = dict(scale=scale, windows=windows)
    if "solid_sites" in large:
        where = np.flatnonzero(_events(large) | _events(small))
        cutoff = int(where[0]) if len(where) else len(t)
        # The first changed configuration is excluded from both histories.
        prefix = dict(samples=cutoff, end_s=t[cutoff - 1] if cutoff else None)
        for key in ("tip_z_m", "twist_deg", "CL", "CM"):
            x, y = large[key][:cutoff], scale * small[key][:cutoff]
            norm = np.linalg.norm(x)
            prefix[key] = np.linalg.norm(x - y) / norm if norm else None
        pair["before_site_changes"] = prefix
    return pair


def collect(folders):
    folders = list(folders)
    runs, builds = {}, {}
    for folder in folders:
        if folder.name in runs:
            raise ValueError("provide distinct run names")
        row = summarize(folder)
        meta = json.loads((folder / "metadata.json").read_text())
        for k in ("source_sha256", "astra_sha256"):
            if not meta[k] or builds.setdefault(k, meta[k]) != meta[k]:
                raise ValueError("expected one solver build for matched runs")
        runs[folder.name] = row
    pairs = {}
    controls = {}
    for a in folders:
        x = runs[a.name]
        peak = x["case"]["gust_amplitude_m_s"]
        if x["status"] != "complete" or peak <= 0:
            continue
        for b in folders:
            y = runs[b.name]
            reference = y["case"]["gust_amplitude_m_s"]
            if y["status"] == "complete" and common_path(x["case"], y["case"]):
                controls[f"{a.name}/{b.name}"] = pair(a, b, history)
            if (
                y["status"] != "complete"
                or not 0 < reference < peak
                or dict(y["case"], gust_amplitude_m_s=peak) != x["case"]
            ):
                continue
            steps = x["case"]["steps"]
            key = f"{a.name}/{b.name}"
            pairs[key] = amplification(
                history(a / "history.csv", steps),
                history(b / "history.csv", steps),
                peak / reference,
            )
    return dict(
        starts_s=STARTS,
        summary_sha256=sha256(Path(__file__)),
        runs=runs,
        pulse_comparisons=pairs,
        unforced_comparisons=controls,
        baseline_sha256=sha256(Path(__file__).with_name("beam_baseline.py")),
        **builds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", type=Path)
    mode.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--walls", nargs="+", choices=WALLS, default=WALLS)
    parser.add_argument(
        "--speeds",
        nargs="+",
        type=int,
        default=[90, 100, 110],
        help="integer percent of 27.7368 m/s",
    )
    parser.add_argument("--levels", nargs="+", type=int, default=[16])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--control", choices=CONTROLS, default="one")
    a = parser.parse_args()
    if a.generate:
        if a.out:
            parser.error("specify an input directory only for --generate")
        generate(a.generate, a.walls, a.speeds, a.levels, a.control, a.threads)
    else:
        if not a.out or a.out.exists():
            parser.error("use --out with a new JSON path")
        save_json(a.out, collect(a.runs))


if __name__ == "__main__":
    main()
