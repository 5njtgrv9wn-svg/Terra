"""Follow an observed cantilever pole by complex dry-mass shape correlation.

This diagnostic uses only completed sharp-wall releases. It does not change
the independent growth screen, impose a frequency band or fit a critical speed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import linalg

from terra.beam_wing import _stations, beam_case
from terra.output import save_json, sha256
from terra.response import pencil
from tools.beam_frequency import _derivative
from tools.beam_growth import decision
from tools.beam_replay import accepted_record
from tools.beam_study import STARTS, _close, case, window
from tools.neutral_mode import PANELS

SPEEDS = (70, 80, 90, 91, 92, 95, 97, 100)
ENDS = (1.25, 1.50)
RANKS = (4, 6, 8)
NOMINAL = (0.55, 1.50, 6)


def _ratio(a, b):
    return float(a / b) if b else None


def mac(a, b, metric):
    """Squared Hermitian shape correlation in a positive-definite metric."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or metric.shape != (len(a), len(a)):
        raise ValueError("incompatible shape vectors or metric")
    x, y = metric @ a, metric @ b
    n = np.vdot(a, x).real
    m = np.vdot(b, y).real
    if not (n > 0 and m > 0):
        raise ValueError("need nonzero modal shapes")
    value = abs(np.vdot(a, y)) ** 2 / (n * m)
    if not 0 <= value <= 1 + 1e-10:
        raise ValueError("invalid shape correlation")
    return float(min(value, 1.0))


def _shape(pole):
    return np.asarray(pole["q_real"]) + 1j * np.asarray(pole["q_imag"])


def _projection(matrix, values):
    # Unit column norms keep a rapidly decaying competitor from dominating
    # the least-squares conditioning. Retain the unscaled coefficients.
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales == 0):
        raise ValueError("degenerate pole basis")
    q, r = linalg.qr(matrix / scales, mode="economic")
    singular = linalg.svdvals(r)
    if singular[-1] <= singular[0] * np.finfo(float).eps * max(matrix.shape):
        raise ValueError("linearly dependent pole basis")
    coef = linalg.solve_triangular(r, q.T @ values) / scales[:, None]
    return coef, values - matrix @ coef, float(singular[0] / singular[-1])


def identify(t, x, v, f, basis, omega, damping, down, twist, orders=RANKS, seed=2):
    """Identify from leading dry modes, then recover shapes in all coordinates.

    x, v are mass-normalized dry coordinates and rates. f is the conjugate
    endpoint load. basis maps these coordinates back to the beam coefficients.
    """
    if (
        len(t) < 48
        or x.shape != v.shape
        or x.shape != f.shape
        or x.shape != (len(t), len(omega))
        or not 2 <= seed <= len(omega)
        or np.any(omega <= 0)
        or not all(np.isfinite(a).all() for a in (t, x, v, f))
    ):
        raise ValueError("invalid modal series")
    joint = pencil(t, {f"dry{i + 1}": x[:, i] for i in range(seed)}, orders=orders)
    if not joint:
        return {}
    center = t.mean()
    tau = t - center
    dt = (t[-1] - t[0]) / (len(t) - 1)
    trend = np.column_stack((np.ones_like(t), tau))
    Y = np.column_stack((x, v, f))
    xb, vb, fb = np.split(_projection(trend, Y)[1], 3, axis=1)
    norm = np.linalg.norm
    scale = norm(xb)
    elastic = norm(xb * omega)
    angular = norm(xb @ twist)
    result = {}
    for fit in joint["fits"]:
        if fit["rank"] not in orders:
            continue
        roots = [p["growth_per_s"] + 2j * np.pi * p["frequency_Hz"] for p in fit["oscillatory"]]
        z = np.exp(np.outer(tau, roots))
        # Positive-frequency convention x(t) = Re{A exp(s(t-center))}.
        B = np.column_stack((trend, z.real, -z.imag))
        coef, residual, cond = _projection(B, Y)
        dx, dv, df = np.split(residual, 3, axis=1)
        poles = []
        for j, (s, p) in enumerate(zip(roots, fit["oscillatory"])):
            cols = [2 + j, 2 + j + len(roots)]
            pair = B[:, cols] @ coef[cols, : x.shape[1]]
            A, V, F = np.split(coef[cols[0]] + 1j * coef[cols[1]], 3)
            if not norm(A):
                continue
            q = basis @ A
            _, single, _ = _projection(B[:, [0, 1] + cols], x)
            D = _derivative(s, dt)
            required = (omega**2 + D**2) * A + D * (damping @ A)
            # Independently fitted F and V. For one exact Newmark pole the
            # phase-averaged work rate / (twice energy) is Re(D), even for
            # growing motion. This removes the effect of a partial last cycle.
            work_rate = np.vdot(V, F - damping @ V).real / (norm(V) ** 2 + norm(omega * A) ** 2)
            h, theta = down @ A, twist @ A
            poles.append(
                dict(
                    frequency_Hz=p["frequency_Hz"],
                    growth_per_s=p["growth_per_s"],
                    cycles=p["cycles"],
                    strength_M=norm(pair) / scale,
                    strength_twist=_ratio(norm(pair @ twist), angular),
                    single_residual_M=norm(single) / scale,
                    single_residual_K=norm(single * omega) / elastic,
                    velocity_mismatch_M=_ratio(norm(V - D * A), norm(D * A)),
                    force_mismatch_Kinv=_ratio(
                        norm((F - required) / omega), norm(required / omega)
                    ),
                    work_rate_per_s=work_rate,
                    newmark_rate_per_s=D.real,
                    work_defect_per_s=work_rate - D.real,
                    pitch_minus_down_deg=float(np.angle(theta * h.conjugate(), deg=True))
                    if theta and h
                    else None,
                    dry_mass_fraction=abs(A) ** 2 / norm(A) ** 2,
                    dry_stiffness_fraction=abs(omega * A) ** 2 / norm(omega * A) ** 2,
                    q_real=q.real,
                    q_imag=q.imag,
                )
            )
        result[fit["rank"]] = dict(
            start_s=t[0],
            end_s=t[-1],
            center_s=center,
            samples=len(t),
            block_length=joint["block_length"],
            basis_condition=cond,
            residual_M=norm(dx) / scale,
            residual_K=norm(dx * omega) / elastic,
            residual_velocity_M=_ratio(norm(dv), norm(vb)),
            residual_load_Kinv=_ratio(norm(df / omega), norm(fb / omega)),
            poles=poles,
        )
    return result


def _best(scores):
    """Find a unique best match. No frequency or growth prior breaks a tie."""
    order = np.argsort(-np.asarray(scores))
    best = int(order[0])
    other = float(scores[order[1]]) if len(order) > 1 else None
    if other is not None and scores[best] - other <= 1e-12:
        best = None
    return best, other


def _dominant(poles, key):
    strengths = [p[key] or 0.0 for p in poles]
    if not any(strengths):
        return None
    return _best(strengths)[0]


def _link(prior, selected, poles, mass, stiffness):
    """Best shape at a new station, plus independent reverse and alternate choices."""
    a = _shape(prior[selected])
    scores = [mac(a, _shape(p), mass) for p in poles]
    index, second = _best(scores)
    rec = dict(
        index=index,
        mass_scores=scores,
        next_best_MAC=second,
        stiffness_choice=_best([mac(a, _shape(p), stiffness) for p in poles])[0],
        closest_frequency=_best(
            [-abs(prior[selected]["frequency_Hz"] - p["frequency_Hz"]) for p in poles]
        )[0],
    )
    if index is None:
        return rec
    b = _shape(poles[index])
    reverse, competitor = _best([mac(b, _shape(p), mass) for p in prior])
    rec.update(
        MAC_M=scores[index],
        MAC_K=mac(a, b, stiffness),
        reverse_choice=reverse,
        reverse_next_best_MAC=competitor,
        reciprocal=(reverse == selected),
        delta_Hz=poles[index]["frequency_Hz"] - prior[selected]["frequency_Hz"],
    )
    if reverse != selected or scores[index] <= 1e-12:
        rec["rejected_index"] = index
        rec["index"] = None
    return rec


def _leaders(poles):
    return dict(
        twist_leader=_dominant(poles, "strength_twist"),
        mass_leader=_dominant(poles, "strength_M"),
    )


def follow(stations, mass, stiffness, speeds=SPEEDS):
    """Start at highest-speed maximum twist, continue down by shape alone.

    Return matches at observed speeds only. Retain intervening gaps and
    competing hypotheses. A tie or a failed reciprocal match stops continuation.
    """
    ordered = tuple(sorted(speeds, reverse=True))
    out = {}
    previous = anchor = None
    skipped = []
    for i, speed in enumerate(ordered):
        poles = stations.get(speed, {}).get("poles", [])
        if not poles:
            if i == 0:
                break
            skipped.append(speed)
            continue
        rec = dict(_leaders(poles), skipped_percent=skipped)
        if i == 0:
            rec["index"] = rec["twist_leader"]
        else:
            p_speed, prior, selected = previous
            rec.update(_link(prior, selected, poles, mass, stiffness), from_percent=p_speed)
        out[speed] = rec
        index = rec["index"]
        if index is None:
            break
        b = _shape(poles[index])
        if i == 0:
            anchor = b
        rec["anchor_MAC_M"] = mac(anchor, b, mass)
        skipped = []
        previous = (speed, poles, index)
    return out


def _checks(d):
    """Check that the eight coordinates obey the endpoint Newmark equations."""
    dt = d["t"][1] - d["t"][0]
    q, v, a, force = (d[k] for k in ("q", "qv", "qa", "Q"))
    load = a @ d["dry_M"] + v @ d["C"] + q @ d["K"]
    defects = {}
    for key, actual, expected in [
        ("force", force, load),
        ("velocity", np.diff(q, axis=0) / dt, 0.5 * (v[:-1] + v[1:])),
        ("acceleration", np.diff(v, axis=0) / dt, 0.5 * (a[:-1] + a[1:])),
    ]:
        err = _ratio(np.linalg.norm(actual - expected), np.linalg.norm(expected))
        if err is None or err > 1e-7:
            raise ValueError(f"invalid endpoint series in {key}")
        defects[key] = err
    return defects


def _reference(folder, beam, count, d):
    """Recompute the unchanged motion/load screen independently from raw histories."""
    keys = (
        "step",
        "time_s",
        "ratio",
        "iterations",
        "tip_axis_z_m",
        "tip_z_m",
        "twist_deg",
        "clamp_flexure_Nm",
        "clamp_torsion_Nm",
        "max_rotation_rad",
        "CL",
        "CD",
        "upstream_z_m_s",
    )
    with (folder / "history.csv").open() as stream:
        header = stream.readline().strip().split(",")
        fields = np.loadtxt(stream, delimiter=",", usecols=[header.index(k) for k in keys], ndmin=2)
    h = dict(zip(keys, fields.T))
    if (
        not np.isfinite(fields).all()
        or h["ratio"].min() < 0
        or h["ratio"].max() > 1
        or h["iterations"].min() < 2
        or h["max_rotation_rad"].min() < 0
    ):
        raise ValueError("nonfinite history or unconverged sample")
    q = d["q"][1:]
    _close(h["step"], np.arange(1, len(q) + 1), "accepted steps", rtol=0)
    _close(h["time_s"], d["t"][1:], "time")
    down, pitch, _, bend, rate = _stations(np.array([0.0, beam.span]), beam, count)
    _close(h["tip_axis_z_m"], -q @ down[1], "axis displacement")
    _close(
        h["tip_z_m"],
        -q @ (down[1] + (0.25 * beam.chord - beam.axis) * pitch[1]),
        "tip displacement",
    )
    _close(h["twist_deg"], np.degrees(q @ pitch[1]), "twist")
    _close(h["clamp_flexure_Nm"], beam.EI * (q[:, :count] @ bend[0]), "root flexure")
    _close(h["clamp_torsion_Nm"], beam.GJ * (q[:, count:] @ rate[0]), "root torque")
    summary = json.loads((folder / "summary.json").read_text())
    _close(h["max_rotation_rad"].max(), summary["max_rotation_rad"], "peak rotation")
    windows = [window(h, d, start, False) for start in STARTS]
    check = decision(windows, summary["max_rotation_rad"])
    out = {}
    for start, row in zip(STARTS, windows):
        for fit in (row["modes"] or {}).get("fits", []):
            modes = fit["oscillatory"]
            if modes:
                p = max(modes, key=lambda m: m["relative_norm"].get("twist_deg", 0))
                out[start, 1.50, fit["rank"]] = {k: p[k] for k in ("frequency_Hz", "growth_per_s")}
    return (
        dict(
            direction=check["direction"],
            issues=check["issues"],
            fit_residuals={
                key: [w["fits"][key] and w["fits"][key]["relative_fit_error"] for w in windows]
                for key in ("twist_deg", "tip_z_m")
            },
        ),
        out,
        summary["max_rotation_rad"],
    )


def station(folder, speed, *, expected=None):
    """Load and fit one release, returning small arrays and scalar estimates only."""
    cfg = json.loads((folder / "case.json").read_text())
    if cfg != (expected if expected is not None else case("sharp", speed, 16, "small")):
        raise ValueError(f"run does not match {speed}% centred sharp small-pulse case")
    c, beam, count, _, d = accepted_record(folder, motion="linear")
    if c.outer_time_scheme != "endpoint" or c.displaced_mass:
        raise ValueError("need a sharp endpoint run without artificial interior mass")
    if any(np.any(d[k][0]) for k in ("q", "qv", "qa", "Q")):
        raise ValueError("expected an unloaded start from rest")
    M, K, C = (d[k] for k in ("dry_M", "K", "C"))
    w2, basis = linalg.eigh(K, M)
    omega = np.sqrt(w2)
    h, theta = _stations(np.array([beam.span]), beam, count)[:2]
    down, twist = basis.T @ h[0], basis.T @ theta[0]
    hashes = {
        k: sha256(folder / k)
        for k in (
            "case.json",
            "coordinates.npz",
            "metadata.json",
            "status.json",
            "summary.json",
            "history.csv",
        )
    }
    entry = dict(
        status="complete",
        speed_m_s=c.speed_m_s,
        dt_s=c.dt,
        sha256=hashes,
        relative_endpoint_defects=_checks(d),
    )
    t = d["t"]
    x, v = (d[k] @ (M @ basis) for k in ("q", "qv"))
    force = d["Q"] @ basis
    fits = {}
    entry["four_channel"] = None
    for start in STARTS:
        for end in ENDS:
            i = np.searchsorted(t, start - 1e-12)
            j = np.searchsorted(t, end + 1e-12, side="right")
            args = (
                t[i:j],
                x[i:j],
                v[i:j],
                force[i:j],
                basis,
                omega,
                basis.T @ C @ basis,
                down,
                twist,
            )
            results = identify(*args)
            if (start, end) == NOMINAL[:2]:
                entry["four_channel"] = identify(*args, orders=(8,), seed=4).get(8)
                if entry["four_channel"]:
                    entry["four_channel"].update(rank=8, seed_modes=4)
            for rank, fit in results.items():
                fits[start, end, rank] = fit
    del args, x, v, force, t
    screen, joint, entry["peak_rotation_rad"] = _reference(folder, beam, count, d)
    entry["combined_screen"] = screen
    for key in fits.keys() & joint.keys():
        fits[key]["joint_twist"] = joint[key]
    return entry, fits, M, K


def _range(values):
    use = [v for v in values if v is not None]
    return [min(use), max(use)] if use else None


def _selected(fit):
    index = fit.get("match", {}).get("index")
    return None if index is None else fit["poles"][index]


def summarize(fits, mass):
    """Keep all rank and interval estimates, including signs and competing poles."""
    ref = _selected(fits.get(NOMINAL, {}))
    chosen = [(f, _selected(f)) for f in fits.values() if _selected(f) is not None]
    poles = [p for _, p in chosen]
    matches = [f["match"] for f, _ in chosen]
    if ref is not None:
        for m, p in zip(matches, poles):
            m["nominal_MAC_M"] = mac(_shape(p), _shape(ref), mass)
    adjacent = [m for m in matches if "from_percent" in m or "from_grid" in m]
    paired = [(f["joint_twist"], p) for f, p in chosen if "joint_twist" in f]
    ranges = {
        k: _range(p[k] for p in poles)
        for k in (
            "frequency_Hz",
            "growth_per_s",
            "cycles",
            "strength_M",
            "strength_twist",
            "single_residual_M",
            "single_residual_K",
            "velocity_mismatch_M",
            "force_mismatch_Kinv",
            "work_rate_per_s",
            "work_defect_per_s",
            "pitch_minus_down_deg",
        )
    }
    ranges.update(
        {
            k: _range(f[k] for f, _ in chosen)
            for k in (
                "residual_M",
                "residual_K",
                "residual_velocity_M",
                "residual_load_Kinv",
                "basis_condition",
            )
        }
    )
    ranges.update(
        {
            k: _range(m.get(k) for m in matches)
            for k in (
                "MAC_M",
                "MAC_K",
                "anchor_MAC_M",
                "nominal_MAC_M",
                "next_best_MAC",
                "reverse_next_best_MAC",
                "delta_Hz",
            )
        }
    )
    ranges["first_two_dry_mass_fraction"] = _range(sum(p["dry_mass_fraction"][:2]) for p in poles)
    ranges["first_two_dry_stiffness_fraction"] = _range(
        sum(p["dry_stiffness_fraction"][:2]) for p in poles
    )
    for key in ("frequency_Hz", "growth_per_s"):
        ranges["minus_joint_" + key] = _range(p[key] - jp[key] for jp, p in paired)
    return dict(
        available=len(fits),
        tracked=len(chosen),
        paired_with_joint=len(paired),
        reciprocal=sum(m["reciprocal"] for m in adjacent),
        links=len(adjacent),
        with_competitors=sum(m["next_best_MAC"] is not None for m in adjacent),
        across_gap=sum(bool(m.get("skipped_percent")) for m in adjacent),
        twist_swaps=sum(m["index"] != m["twist_leader"] for m in matches),
        mass_swaps=sum(m["index"] != m["mass_leader"] for m in matches),
        stiffness_swaps=sum(m["index"] != m["stiffness_choice"] for m in adjacent),
        frequency_swaps=sum(m["index"] != m["closest_frequency"] for m in adjacent),
        growth_positive=sum(p["growth_per_s"] > 0 for p in poles),
        growth_negative=sum(p["growth_per_s"] < 0 for p in poles),
        work_sign_disagreements=sum(
            np.sign(p["work_rate_per_s"]) != np.sign(p["growth_per_s"]) for p in poles
        ),
        ranges=ranges,
    )


def _shorten(fit):
    """Retain each competing frequency, rate and strength even in compact reports."""
    for k, pole in enumerate(fit["poles"]):
        if k == fit.get("match", {}).get("index"):
            for name in ("q_real", "q_imag", "dry_mass_fraction", "dry_stiffness_fraction"):
                del pole[name]
        else:
            fit["poles"][k] = {
                name: pole[name]
                for name in ("frequency_Hz", "growth_per_s", "strength_M", "strength_twist")
            }


def neutral_reference(path, mass, stiffness):
    """Read the saved UVLM comparison after tracking. Do not fit or solve it."""
    source = json.loads(Path(path).read_text())["reference"]
    keys = ("speed_m_s", "frequency_Hz", "q_real", "q_imag", "Q_real", "Q_imag")
    ref = {k: source[k] for k in keys}
    digest = hashlib.sha256(
        json.dumps(ref, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    q = _shape(ref)
    force = np.asarray(ref["Q_real"]) + 1j * np.asarray(ref["Q_imag"])
    inputs = case("sharp", 100, 16, "small")
    inputs.pop("kind")
    c, beam, count, _ = beam_case(inputs)
    tip = _stations(np.array([beam.span]), beam, count)[1][0]
    if (
        q.shape != tip.shape
        or force.shape != tip.shape
        or ref["speed_m_s"] <= 0
        or ref["frequency_Hz"] <= 0
        or not np.isclose(q @ tip, 1.0, rtol=1e-10, atol=1e-10)
    ):
        raise ValueError("invalid neutral amplitude, speed or tip convention")
    dt = c.chord_m / (PANELS[0] * ref["speed_m_s"])
    D = _derivative(2j * np.pi * ref["frequency_Hz"], dt)
    imbalance = _ratio(np.linalg.norm((stiffness + D**2 * mass) @ q - force), np.linalg.norm(force))
    if imbalance is None or not imbalance < 1e-8:
        raise ValueError("neutral archive is inconsistent with the dry beam and panel clock")
    w2, basis = linalg.eigh(stiffness, mass)
    weights = abs(basis.T @ (mass @ q)) ** 2
    return dict(
        reference=ref,
        reference_sha256=digest,
        panels=PANELS,
        dt_s=dt,
        relative_equilibrium_error=imbalance,
        dry_mass_fraction=weights / weights.sum(),
        dry_stiffness_fraction=w2 * weights / (w2 @ weights),
    )


def audit(root, *, partial=False, full=False, orbit=None):
    """Audit the declared speed set without fitting unfinished prefixes."""
    root = Path(root)
    inputs, results = {}, {}
    mass = stiff = None
    for speed in reversed(SPEEDS):
        name = f"cantilever-sharp-{speed}-16-small"
        folder = root / name
        path = folder / "status.json"
        status = json.loads(path.read_text())["status"] if path.exists() else "absent"
        if status != "complete":
            if not partial or speed == 100:
                raise ValueError(f"{name} is {status}, need a completed release")
            inputs[speed] = dict(status=status)
            continue
        info, fits, M, K = station(folder, speed)
        if mass is not None and not (
            np.allclose(mass, M, atol=1e-13, rtol=1e-12)
            and np.allclose(stiff, K, atol=1e-13, rtol=1e-12)
        ):
            raise ValueError("inconsistent dry operators")
        inputs[speed], results[speed] = info, fits
        mass, stiff = M, K
    sweeps = []
    for a in STARTS:
        for b in ENDS:
            for rank in RANKS:
                key = a, b, rank
                stations = {speed: r[key] for speed, r in results.items() if key in r}
                for speed, match in follow(stations, mass, stiff).items():
                    stations[speed]["match"] = match
                sweeps.append(
                    dict(
                        requested_start_s=a,
                        requested_end_s=b,
                        rank=rank,
                        nominal=key == NOMINAL,
                        stations=stations,
                    )
                )
    neutral = neutral_reference(orbit, mass, stiff) if orbit else None
    return _report(inputs, results, mass, stiff, sweeps, full, neutral=neutral)


def _report(inputs, results, mass, stiff, sweeps, full, *, neutral=None, grids=False):
    for speed, fits in results.items():
        inputs[speed]["sensitivity"] = summarize(fits, mass)
        if neutral:
            shape = _shape(neutral["reference"])
            for fit in fits.values():
                for p in fit["poles"]:
                    p["uvlm_MAC_M"] = mac(shape, _shape(p), mass)
                    p["uvlm_MAC_K"] = mac(shape, _shape(p), stiff)
            for key in ("uvlm_MAC_M", "uvlm_MAC_K"):
                inputs[speed]["sensitivity"]["ranges"][key] = _range(
                    _selected(f)[key] for f in fits.values() if _selected(f) is not None
                )
        ref = _selected(fits.get((*NOMINAL[:2], 8), {}))
        probe = inputs[speed]["four_channel"]
        if ref is not None and probe and probe["poles"]:
            scores = [mac(_shape(ref), _shape(p), mass) for p in probe["poles"]]
            pick, second = _best(scores)
            probe["match"] = dict(index=pick, mass_scores=scores, next_best_MAC=second)
            if pick is not None:
                p = probe["poles"][pick]
                probe["match"].update(
                    MAC_M=scores[pick],
                    delta_Hz=p["frequency_Hz"] - ref["frequency_Hz"],
                    delta_growth_per_s=p["growth_per_s"] - ref["growth_per_s"],
                )
        if not full:
            for key, fit in fits.items():
                if key != NOMINAL:
                    _shorten(fit)
    return dict(
        kind="sharp-beam-grid-tracking" if grids else "sharp-beam-tracking",
        tool_sha256=sha256(Path(__file__)),
        analysis_sha256={
            f"{p.parent.name}/{p.name}": sha256(p)
            for p in (
                Path(__file__).with_name("beam_frequency.py"),
                Path(__file__).with_name("beam_growth.py"),
                Path(__file__).with_name("beam_study.py"),
                Path(__file__).with_name("beam_replay.py"),
                Path(__file__).with_name("neutral_mode.py"),
                Path(__file__).parents[1] / "terra/response.py",
                Path(__file__).parents[1] / "terra/beam_history.py",
                Path(__file__).parents[1] / "terra/beam_wing.py",
            )
        },
        starts_s=STARTS,
        ends_s=ENDS,
        ranks=RANKS,
        seed_modes=2,
        nominal=NOMINAL,
        speeds_percent=(90,) if grids else SPEEDS,
        vortex_comparison=neutral,
        dry_Hz=np.sqrt(linalg.eigvalsh(stiff, mass)) / (2 * np.pi),
        dry_M=mass,
        K=stiff,
        inputs=inputs,
        sweeps=sweeps,
    )


def _grid_match(stations, names, mass, stiff, reference):
    """Select by direct comparison to the archived U16 branch, then test transitivity."""
    base = stations[names[0]]
    anchor = reference["match"]
    index = anchor["index"]
    # Match by input identity and numerical value. Never accept a foreign
    # report just because it assigned the same integer to an unrelated pole.
    if (
        type(index) is not int
        or not 0 <= index < len(base["poles"])
        or len(base["poles"]) != len(reference["poles"])
        or not anchor.get("reciprocal")
        or len(anchor.get("mass_scores", ())) != len(base["poles"])
        or _best(anchor["mass_scores"])[0] != index
        or not all(
            np.isclose(a[key], b[key], atol=1e-8, rtol=1e-8)
            for a, b in zip(base["poles"], reference["poles"])
            for key in ("frequency_Hz", "growth_per_s")
        )
    ):
        raise ValueError("uniform 16/c poles disagree with the speed study")
    base["match"] = dict(_leaders(base["poles"]), index=index, anchor_MAC_M=1.0)
    for name in names[1:]:
        fit = stations.get(name)
        if not fit or not fit["poles"]:
            continue
        poles = fit["poles"]
        m = _link(base["poles"], index, poles, mass, stiff)
        m.update(_leaders(poles), from_grid=names[0], anchor_MAC_M=m.get("MAC_M"))
        fit["match"] = m

    links = {}
    for first, second in combinations(names, 2):
        a, b = stations.get(first, {}), stations.get(second, {})
        x, y = _selected(a), _selected(b)
        key = first + "->" + second
        if not x or not y:
            links[key] = dict(consistent=False, reason="missing or ambiguous anchor match")
            continue
        link = _link(a["poles"], a["match"]["index"], b["poles"], mass, stiff)
        link["consistent"] = link["index"] == b["match"]["index"]
        if link["consistent"]:
            link.update(
                delta_growth_per_s=y["growth_per_s"] - x["growth_per_s"],
                delta_work_per_s=y["work_rate_per_s"] - x["work_rate_per_s"],
                growth_sign_change=bool(np.sign(y["growth_per_s"]) != np.sign(x["growth_per_s"])),
                work_sign_change=bool(
                    np.sign(y["work_rate_per_s"]) != np.sign(x["work_rate_per_s"])
                ),
            )
        links[key] = link
    return links


def _grid_plans(boxes, clocks):
    """Preserve the two uniform references in both studies. Read only generated controls."""
    from tools.beam_grid import inputs as grid_input

    if clocks:
        from tools.beam_clock import controls

        if boxes:
            raise ValueError("use separate reports for --boxes and --clocks")
        codes = ("u16-16", *clocks, "u24-24")
        names = ("U16", *(code.upper() for code in clocks), "U24")
        plans = controls(codes, 90)
        return {name: plans[code] for name, code in zip(names, codes)}
    if len(boxes) != len(set(boxes)):
        raise ValueError("duplicate box levels")
    specs = {"U16": (16, "uniform"), "U24": (24, "uniform")}
    specs.update({f"B{n}": (n, "box") for n in sorted(boxes)})
    return {name: grid_input(n, 90, variant) for name, (n, variant) in specs.items()}


def grid_audit(root, track, *, boxes=(), clocks=(), full=False):
    """Compare native time histories at 90% without interpolating mechanical states."""
    from tools.beam_grid import match_build

    plans = _grid_plans(boxes, clocks)
    root, track = Path(root), Path(track)
    source = json.loads(track.read_text())
    if source.get("kind") != "sharp-beam-tracking":
        raise ValueError("need the sharp speed study as the uniform 16/c anchor")
    primary = source["inputs"]["90"]
    names = list(plans)
    inputs, results = {}, {}
    build = driver = None
    mass = np.asarray(source["dry_M"])
    stiff = np.asarray(source["K"])
    # Start with the largest allocation. Each call releases the raw arrays
    # before the next one is read. No fields or repeated flow solves.
    for name in sorted(plans, key=lambda k: plans[k][2]["steps"], reverse=True):
        key, _, cfg = plans[name]
        folder = root / key
        stored = json.loads((folder / "case.json").read_text())
        meta = json.loads((folder / "metadata.json").read_text())
        if stored != cfg or meta["astra"].get("fine_box") != cfg.get("fine_box"):
            raise ValueError(f"unexpected grid or case for {key}")
        common, extra = match_build(meta, cfg.get("fine_box") is not None)
        if build is not None and build != common:
            raise ValueError("different fluid or structural builds across grids")
        if driver is not None and extra is not None and driver != extra:
            raise ValueError("different refinement drivers")
        build, driver = common, extra or driver
        row, fits, M, K = station(folder, 90, expected=cfg)
        if name == "U16" and primary["sha256"] != row["sha256"]:
            raise ValueError("uniform 16/c files differ from the speed study")
        if not (
            np.allclose(mass, M, atol=1e-13, rtol=1e-12)
            and np.allclose(stiff, K, atol=1e-13, rtol=1e-12)
        ):
            raise ValueError("inconsistent dry operators across grids")
        row.update(folder=key, cells_per_chord=cfg["cells_per_chord"], fine_box=cfg.get("fine_box"))
        if clocks:
            row.update(
                offset_dx=cfg.get("offset_dx", 0.0),
                lattice_speed=cfg["lattice_speed"],
                steps=cfg["steps"],
                ramp_steps=cfg["ramp_steps"],
            )
        inputs[name], results[name] = row, fits

    sweeps = []
    expected = {(a, b, r) for a in STARTS for b in ENDS for r in RANKS}
    for s in source["sweeps"]:
        key = s["requested_start_s"], s["requested_end_s"], s["rank"]
        if key not in expected or key not in results["U16"]:
            raise ValueError("unmatched speed study ranks or windows")
        expected.remove(key)
        stations = {k: results[k][key] for k in names if key in results[k]}
        links = _grid_match(stations, names, mass, stiff, s["stations"]["90"])
        sweeps.append(
            dict(
                requested_start_s=key[0],
                requested_end_s=key[1],
                rank=key[2],
                nominal=key == NOMINAL,
                stations=stations,
                pairs=links,
            )
        )
    if expected:
        raise ValueError("incomplete speed study windows")
    report = _report(inputs, results, mass, stiff, sweeps, full, grids=True)
    report["analysis_sha256"]["tools/beam_grid.py"] = sha256(
        Path(__file__).with_name("beam_grid.py")
    )
    if clocks:
        report["analysis_sha256"]["tools/beam_clock.py"] = sha256(
            Path(__file__).with_name("beam_clock.py")
        )
        report["clock_codes"] = dict(zip(names, ("u16-16", *clocks, "u24-24")))
    report.update(
        anchor=names[0],
        speed_report_sha256=sha256(track),
        shared_build=build,
        refinement_sha256=driver,
        pairs={},
    )
    for pair in sweeps[0]["pairs"]:
        records = [s["pairs"][pair] for s in sweeps if s["pairs"][pair]["consistent"]]
        report["pairs"][pair] = dict(
            matched=len(records),
            requested=len(sweeps),
            growth_sign_changes=sum(r["growth_sign_change"] for r in records),
            work_sign_changes=sum(r["work_sign_change"] for r in records),
            ranges={
                k: _range(r[k] for r in records)
                for k in (
                    "MAC_M",
                    "MAC_K",
                    "next_best_MAC",
                    "reverse_next_best_MAC",
                    "delta_Hz",
                    "delta_growth_per_s",
                    "delta_work_per_s",
                )
            },
        )
        if clocks:
            a, b = (inputs[key] for key in pair.split("->"))
            report["pairs"][pair].update(
                same_grid=all(a[k] == b[k] for k in ("cells_per_chord", "fine_box", "offset_dx")),
                same_clock=a["dt_s"] == b["dt_s"],
            )
    return report


def plot(report, output):
    """Plot an existing complete comparison without interpolating a neutral speed."""
    if report.get("kind") != "sharp-beam-tracking" or Path(output).suffix.lower() != ".png":
        raise ValueError("need a beam-tracking report and a PNG output path")
    rows = sorted(report["inputs"], key=int)
    nominal = next(s for s in report["sweeps"] if s["nominal"])
    if not rows or any(
        not _selected(nominal["stations"].get(speed, {}))
        or report["inputs"][speed]["sensitivity"]["tracked"] != len(report["sweeps"])
        for speed in rows
    ):
        raise ValueError("plot requires complete tracks at every declared speed")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ink, muted, main, other = "#1a3242", "#486073", "#006d78", "#b34a20"
    fig = Figure(figsize=(11.0, 5.2), dpi=150)
    FigureCanvasAgg(fig)
    freq, growth, shapes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.05, 1.08, 1]})
    fig.subplots_adjust(left=0.095, right=0.968, bottom=0.235, top=0.75, wspace=0.20)
    fig.text(
        0.035,
        0.91,
        "Cantilever mode tracking at 16 cells per chord",
        color=ink,
        size=16,
        weight="bold",
    )
    fig.text(
        0.035,
        0.854,
        "Sharp wall   /   0.0002 m/s gust   /   Release speed as a percentage of 27.7368 m/s",
        color=muted,
        size=10,
    )
    for i, (ax, title) in enumerate(
        zip((freq, growth, shapes), ("Frequency (Hz)", "Growth rate (s⁻¹)", "Mass-weighted MAC"))
    ):
        ax.set_title(title, loc="left", pad=10, color=ink, size=11, weight="bold")
        ax.set_ylim(-0.55, len(rows) - 0.45)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{k}%" for k in rows] if not i else [], weight="bold")
        ax.tick_params(labelcolor=ink, length=0, labelsize=9, pad=6)
        ax.spines[:].set_visible(False)
        for j in range(0, len(rows), 2):
            ax.axhspan(j - 0.49, j + 0.49, color="#eef4f6", zorder=-2)
        ax.grid(axis="x", lw=0.6, color="#d7e2e6", zorder=-1)
    growth.axvline(0, color=muted, lw=1, ls=(0, (3, 3)))
    shapes.set_xlim(-0.03, 1.05)
    shapes.set_xticks([0, 0.25, 0.5, 0.75, 1])
    freq.margins(x=0.16)
    growth.margins(x=0.18)
    for i, speed in enumerate(rows):
        station = nominal["stations"][speed]
        tracked = _selected(station)
        for p in station["poles"]:
            if p is not tracked:
                freq.scatter(
                    p["frequency_Hz"], i, s=31, color="white", edgecolor=other, lw=1.5, zorder=3
                )
        x = tracked["frequency_Hz"]
        freq.scatter(x, i, s=32, color=main, zorder=3)
        freq.annotate(
            f"{x:.2f}",
            (x, i),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=main,
            size=8,
            weight="bold",
        )
        ranges = report["inputs"][speed]["sensitivity"]["ranges"]
        lo, hi = ranges["growth_per_s"]
        g = tracked["growth_per_s"]
        growth.plot([lo, hi], [i, i], "|-", color=main, lw=1.7, ms=7, zorder=3)
        growth.scatter(g, i, color=main, s=22, zorder=3)
        label_left = -1 < g < 0 or g >= 1
        growth.annotate(
            f"{g:+.3f}",
            (g, i),
            xytext=(-9 if label_left else 9, 0),
            textcoords="offset points",
            va="center",
            ha="right" if label_left else "left",
            color=main,
            size=8,
            weight="bold",
        )
        if ranges["MAC_M"] is None:
            shapes.text(
                0.5, i, "Tracking starts here", ha="center", va="center", size=9, color=muted
            )
            continue
        best = ranges["MAC_M"][0]
        shapes.scatter(best, i, s=32, color=main, zorder=3)
        shapes.annotate(
            f"{best:.4f}",
            (best, i),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            size=8,
            color=main,
            weight="bold",
        )
        if ranges["next_best_MAC"] is not None:
            shapes.scatter(
                ranges["next_best_MAC"][1],
                i,
                s=31,
                color="white",
                edgecolor=other,
                lw=1.5,
                zorder=3,
            )
    fig.text(
        0.035,
        0.11,
        "Filled circles show the tracked mode. Open circles show other fitted frequencies or the best competing shape.",
        color=ink,
        size=9,
    )
    fig.text(
        0.035,
        0.063,
        "Rank 6, 0.55–1.50 s. Bars span 18 growth estimates. MAC shows the weakest match to the next higher speed.",
        color=muted,
        size=9,
    )
    fig.savefig(output, facecolor="white")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="parent of completed release folders or a speed report for --plot",
    )
    parser.add_argument("--plot", action="store_true", help="plot an existing complete JSON report")
    parser.add_argument(
        "--grids", type=Path, help="compare 90%% grids using a speed report as anchor"
    )
    parser.add_argument(
        "--boxes",
        type=int,
        nargs="+",
        choices=(16, 24, 32),
        help="include these completed 2:1 boxes with the uniform 16/24 pair",
    )
    parser.add_argument(
        "--clocks",
        nargs="+",
        help="include extra beam_clock controls (e.g. u16-24) between U16 and U24",
    )
    parser.add_argument(
        "--partial", action="store_true", help="retain explicit gaps except at the anchor"
    )
    parser.add_argument(
        "--orbit", type=Path, help="optional saved neutral reference for comparison after tracking"
    )
    parser.add_argument(
        "--full", action="store_true", help="save complex shapes at every rank and interval"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            parser.error("--out must be new")
        if (args.boxes or args.clocks) and not args.grids:
            parser.error("--boxes and --clocks require --grids")
        if args.grids:
            if args.partial or args.plot or args.orbit:
                parser.error("--grids takes only --boxes or --clocks, --full, and --out")
            out = grid_audit(
                args.root,
                args.grids,
                boxes=args.boxes or (),
                clocks=args.clocks or (),
                full=args.full,
            )
            save_json(args.out, out)
            for pair, row in out["pairs"].items():
                print(
                    f"{pair}  {row['matched']}/{row['requested']} consistent pairs   "
                    f"growth sign changes {row['growth_sign_changes']}"
                )
            return
        if args.plot:
            if args.partial or args.full or args.orbit:
                parser.error("plot an existing complete report without fit options")
            plot(json.loads(args.root.read_text()), args.out)
            return
        out = audit(args.root, partial=args.partial, full=args.full, orbit=args.orbit)
        save_json(args.out, out)
        for speed, run in out["inputs"].items():
            s = run.get("sensitivity")
            band = s["ranges"]["frequency_Hz"] if s else None
            if band:
                lo, hi = s["ranges"]["growth_per_s"]
                print(
                    f"{speed}%   {s['tracked']} picks   {band[0]:.4f} to {band[1]:.4f} Hz   {lo:+.4f} to {hi:+.4f} /s"
                )
            else:
                print(f"{speed}%   {run['status']}   no track")
    except (KeyError, OSError, TypeError, ValueError, linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
