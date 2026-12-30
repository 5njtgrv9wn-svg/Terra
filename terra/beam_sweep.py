"""Check joint motion and mechanical work across matched 3-D cantilever releases."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .beam_history import _close, accepted_record, checked_history, window
from .beam_wing import BeamDynamics, beam_case
from .output import sha256
from .sweep import _poles, evaluate

LOAD_CHANNELS = ("tip_axis_z_m", "twist_deg", "clamp_flexure_Nm", "clamp_torsion_Nm")


def classify(windows, peak_angle, starts, end_s):
    """Require twist estimates, tip, dominant joint load mode and work to agree.

    Apply the existing spring criteria to twist without changing the mode
    orders or the acceptance thresholds. The additional conditions can
    demote a result, never promote an uncertain twist estimate.
    """
    if len(windows) != 3 or len(starts) != 3:
        raise ValueError("missing or duplicate windows")
    angular = {}
    signed = []
    frequencies = []
    rows = []
    issues = []
    for start, w in zip(starts, windows):
        _close(w["start_s"], start, "start", atol=w["work"]["dt_s"] + 1e-12)
        _close(w["end_s"], end_s, "end", atol=0.501 * w["work"]["dt_s"] + 1e-12)
        key = f"{start:g} s"
        if key in angular:
            key = f"{start:.17g} s"
        a = w["fits"]["twist_deg"]
        tip = w["fits"]["tip_z_m"]
        poles = _poles(w["modes"], "twist_deg")
        angular[key] = dict(pitch=a, crests=w["twist_crests"], joint=poles)
        passed = []
        for fit in (w["modes"] or {}).get("fits", []):
            if not fit["oscillatory"]:
                continue
            p = max(fit["oscillatory"], key=lambda v: v["relative_norm"].get("twist_deg", 0.0))
            if p["cycles"] >= 4 and all(
                p["relative_norm"].get(k, 0) >= 0.5 and fit["relative_fit_error"].get(k, 1) <= 0.15
                for k in LOAD_CHANNELS
            ):
                passed.append(
                    dict(
                        rank=fit["rank"],
                        frequency_Hz=p["frequency_Hz"],
                        growth_per_s=p["growth_per_s"],
                    )
                )
        if not passed:
            issues.append(key + " joint motion and load fit")
        if not tip or not tip["descriptive"]:
            issues.append(key + " tip fit")
        for rec in [tip, a, *passed]:
            if rec:
                signed.append(rec["growth_per_s"])
                frequencies.append(rec["frequency_Hz"])
        work = w["work"]["exterior_estimate"]
        g = work["work_over_twice_integrated_energy_per_s"]
        # For damped runs compare net work with dry energy growth, not gross fluid input.
        loss = w["work"].get("damping_J", 0.0)
        if loss:
            den = work["twice_integrated_energy_Js"]
            g = (work["total_J"] - loss) / den if den > 0 else None
        if (
            not g
            or work["relative_balance_error"] is None
            or work["relative_balance_error"] > 1e-8
            or work["energy_change_J"] * g <= 0
        ):
            issues.append(key + " dry energy")
        if g is not None:
            signed.append(g)
        rows.append(
            dict(
                start_s=start,
                twist_per_s=a and a["growth_per_s"],
                tip_per_s=tip and tip["growth_per_s"],
                crest_per_s=w["twist_crests"] and w["twist_crests"]["growth_per_s"],
                joint=passed,
                energy_per_s=g,
                net_J=work["total_J"] - loss,
            )
        )
    onset = evaluate(angular)
    if not np.isfinite(peak_angle) or peak_angle < 0 or not np.isfinite(signed + frequencies).all():
        raise ValueError("nonfinite estimates")
    if peak_angle > 0.05:
        issues.append("rotation beyond 0.05 rad")
    if not frequencies or min(frequencies) <= 0 or max(frequencies) / min(frequencies) > 1.10:
        issues.append("motion and load frequencies")
    if not signed or min(signed) <= 0 <= max(signed):
        issues.append("motion and energy sign")
    elif onset["direction"] not in ("uncertain", "growth" if signed[0] > 0 else "decay"):
        issues.append("inconsistent direction")
    return dict(
        twist=onset,
        checks=rows,
        issues=issues,
        direction="uncertain" if issues else onset["direction"],
    )


def _json(path, name):
    return json.loads((path / (name + ".json")).read_text())


def signature(path):
    """Only speed, sampling and the number of steps may change between releases."""
    cfg = _json(path, "case")
    if cfg.pop("kind", None) != "beam-wing":
        raise ValueError("a cantilever sweep needs only beam-wing runs")
    if "flow_m_s" in cfg and "speed_m_s" not in cfg:
        cfg["speed_m_s"] = cfg.pop("flow_m_s")
    c, *_ = beam_case(cfg)
    if c.beam_motion != "linear":
        raise ValueError("cantilever sweeps use linear kinematics, use response for rotating beams")
    if not c.gust_amplitude_m_s or not c.gust_cycles or not c.gust_frequency_Hz or c.speed_m_s <= 0:
        raise ValueError("cantilever sweep requires a finite gust and positive speed")
    meta = _json(path, "metadata")
    if (
        not meta.get("astra_sha256")
        or not meta.get("source_sha256")
        or meta.get("astra") != json.loads(json.dumps(c.flow_options))
    ):
        raise ValueError("missing provenance or different flow configuration")
    key = asdict(c)
    for k in (
        "speed_m_s",
        "steps",
        "ramp_steps",
        "threads",
        "snapshots",
        "save_volume",
        "checkpoint_every",
        "wake_interval",
        "section_thickness_scale",  # absent on beam models
    ):
        del key[k]
    return c, dict(
        model=key, astra_sha256=meta["astra_sha256"], source_sha256=meta["source_sha256"]
    )


def schedule(cases, after, starts):
    first, key = cases[0]
    t_end = first.steps * first.dt
    if starts is None:
        t0 = float(after) if after is not None else 0.3
        starts = np.linspace(t0, 0.5 * (t_end + t0), 3)
    elif after is not None:
        raise ValueError("choose either after or three starts")
    starts = np.asarray(starts, dtype=float)
    if starts.shape != (3,) or not np.isfinite(starts).all() or np.any(np.diff(starts) <= 0):
        raise ValueError("supply three increasing finite start times")
    if len({c.speed_m_s for c, _ in cases}) != len(cases):
        raise ValueError("provide one run per speed")
    for c, current in cases:
        if current != key or any(
            abs(n * c.dt - m * first.dt) > max(c.dt, first.dt)
            for n, m in ((c.steps, first.steps), (c.ramp_steps, first.ramp_steps))
        ):
            raise ValueError("mismatched cantilever, grid, build, pulse, ramp or duration")
        wait = (
            max(c.gust_cycles / c.gust_frequency_Hz, c.dt * c.ramp_steps)
            + 2 * c.chord_m / c.speed_m_s
        )
        if starts[0] + 1e-12 < wait:
            raise ValueError("allow two chord transits after both the gust and inlet ramp")
        ids = np.searchsorted(np.arange(1, c.steps + 1) * c.dt, starts - 1e-12)
        if np.any(np.diff(ids) <= 0) or c.steps - ids[-1] < 80:
            raise ValueError("need distinct analysis windows with at least 80 samples")
    return tuple(map(float, starts))


def modal_shape(t, q, fit):
    """Complex single-tone coefficient of the generalized motion after a linear trend."""
    if not fit or not fit["descriptive"]:
        return None
    z = fit["growth_per_s"] + 2j * np.pi * fit["frequency_Hz"]
    t = t - t.mean()
    w = np.exp(z * t - np.max(z.real * t))
    x = np.column_stack([np.ones(len(t)), t, w.real, -w.imag])
    coef, _, rank, _ = np.linalg.lstsq(x, q, rcond=None)
    if rank != 4:
        return None
    phi = coef[2] + 1j * coef[3]
    return phi if np.linalg.norm(phi) > 0 else None


def mac(a, b, mass):
    """Compare mode shapes independently of scale or phase."""
    if a is None or b is None:
        return None
    den = np.vdot(a, mass @ a).real * np.vdot(b, mass @ b).real
    if not np.isfinite(den) or den <= 0:
        return None
    return min(1.0, float(abs(np.vdot(a, mass @ b)) ** 2 / den))


def sample(path, starts):
    c, beam, k, damping, rec = accepted_record(path, motion="linear")
    dyn = BeamDynamics(c, c.structural_geometry, beam, k, damping)
    score = _json(path, "summary")
    h, consistency, impulse, _ = checked_history(path, c, dyn, rec, score)
    _close(h["time_s"], rec["t"][1:], "clock")
    if any(np.any(rec[key][0]) for key in ("q", "qv", "qa")):
        raise ValueError("require a cantilever released from rest")
    # Independently reconstruct angular excursion in bounded batches.
    q = rec["q"][1:]
    for j in range(0, len(q), 1024):
        part = q[j : j + 1024]
        rot = np.hypot(part[:, :k] @ dyn.slope.T, part @ dyn.theta.T).max(axis=1)
        _close(h["max_rotation_rad"][j : j + len(part)], rot, "rotation")
    peak = float(h["max_rotation_rad"].max())
    _close(score["max_rotation_rad"], peak, "angle summary")
    windows = [window(h, rec, t, impulse) for t in starts]
    verdict = classify(windows, peak, starts, c.steps * c.dt)
    shapes = []
    for t, w in zip(starts, windows):
        use = h["time_s"] >= t - 1e-12
        shapes.append(modal_shape(h["time_s"][use], q[use], w["fits"]["twist_deg"]))
    return (
        dict(
            speed_m_s=c.speed_m_s,
            dt_s=c.dt,
            duration_s=c.steps * c.dt,
            peak_coupling_ratio=float(h["ratio"].max()),
            peak_abs_tip_m=max(abs(h["tip_z_m"])),
            peak_twist_deg=max(abs(h["twist_deg"])),
            peak_rotation_rad=peak,
            windows=windows,
            consistency=consistency,
            **verdict,
            files={
                name: sha256(path / name)
                for name in (
                    "case.json",
                    "metadata.json",
                    "summary.json",
                    "history.csv",
                    "coordinates.npz",
                    "fields.npz",
                    "status.json",
                )
            },
        ),
        shapes,
        dyn.dry_M,
    )


def compare_rows(rows, modes, mass):
    adj, changes = [], []
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        u, v = (r["speed_m_s"] for r in (a, b))
        scores = [mac(x, y, mass) for x, y in zip(modes[i], modes[i + 1])]
        fits = [
            (p["fits"]["twist_deg"], q["fits"]["twist_deg"])
            for p, q in zip(a["windows"], b["windows"])
        ]
        matched = (
            len(scores) == len(fits) == 3
            and all(s is not None and s >= 0.9 for s in scores)
            and all(
                x
                and y
                and min(x["frequency_Hz"], y["frequency_Hz"]) > 0
                and max(x["frequency_Hz"], y["frequency_Hz"])
                <= 1.10 * min(x["frequency_Hz"], y["frequency_Hz"])
                for x, y in fits
            )
        )
        adj.append(dict(limits_m_s=[u, v], mass_mac=scores, matched=bool(matched)))
        if matched and {a["direction"], b["direction"]} == {"growth", "decay"}:
            rates = [(x["growth_per_s"], y["growth_per_s"]) for x, y in fits]
            changes.append(
                dict(
                    limits_m_s=[u, v],
                    change=a["direction"] + " to " + b["direction"],
                    window_secants_m_s=[u - x * (v - u) / (y - x) for x, y in rates],
                )
            )
    return adj, changes


def beam_sweep(paths, *, after=None, starts=None):
    """Reconstruct each accepted trajectory and test only adjacent compatible releases."""
    if len(paths) < 2:
        raise ValueError("provide at least two cantilever speeds")
    items = sorted(((p, *signature(p)) for p in map(Path, paths)), key=lambda r: r[1].speed_m_s)
    starts = schedule([(c, key) for p, c, key in items], after, starts)
    rows, modes = [], []
    matrix = None
    for path, _, _ in items:
        row, shapes, mass = sample(path, starts)
        if matrix is None:
            matrix = mass
        _close(mass, matrix, "dry mass basis")
        rows.append(row)
        modes.append(shapes)
    links, changes = compare_rows(rows, modes, matrix)
    return dict(
        kind="beam-wing",
        starts_s=starts,
        inputs=items[0][2],
        rows=rows,
        adjacent=links,
        brackets=changes,
        interpretation=(
            "Free response after an inlet pulse on one grid. Positive means growth. "
            "Secants only select candidate speeds for new runs. Check motion amplitude, "
            "grid placement, resolution and duration before attributing a sign to flutter."
        ),
    )
