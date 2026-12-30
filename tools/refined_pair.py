"""Compare a refined ASTRA run with an equivalent uniform mesh at every physical time."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.response import harmonic


def read(path, name):
    return json.loads((path / (name + ".json")).read_text())


def record(path):
    cfg = read(path, "case")
    state = read(path, "status")
    n = cfg["steps"]
    if state["status"] != "complete" or state["samples"] != n:
        raise ValueError(f"incomplete case at {path}")
    with (path / "history.csv").open() as f:
        rows = csv.reader(f)
        columns = next(rows)
        if len(columns) != len(set(columns)):
            raise ValueError("duplicate trajectory channel")
        if cfg["kind"] == "pitch":
            # The hinge balance is undefined while an external actuator sets
            # the rotation, including the stationary part of a free release.
            v = np.empty((n, len(columns)), dtype=float)
            ifree = columns.index("iterations")
            i = -1
            for i, row in enumerate(rows):
                if i >= n or len(row) != len(columns):
                    raise ValueError("inconsistent pitch record")
                if not int(row[ifree]):
                    for name in ("energy_error_J", "power_defect_W"):
                        j = columns.index(name)
                        if row[j] == "":
                            row[j] = "0"
                v[i] = row
            if i + 1 != n:
                raise ValueError("missing pitch rows")
        else:
            v = np.loadtxt(f, delimiter=",", ndmin=2)
    if v.shape != (n, len(columns)) or not np.isfinite(v).all():
        raise ValueError("missing or non-finite values in trajectory")
    d = dict(zip(columns, v.T))
    if not np.array_equal(d["step"], np.arange(1, n + 1)):
        raise ValueError("unexpected time step sequence")
    if "ratio" in d and np.any((d["ratio"] < 0) | (d["ratio"] > 1)):
        raise ValueError("unconverged step")
    m = read(path, "metadata")
    if m["astra"]["shape"] is None:
        raise ValueError("missing lattice")
    t = d["time_s"]
    if not np.allclose(t, m["astra"]["dt"] * d["step"], rtol=1e-10, atol=1e-13):
        raise ValueError("incorrect physical times")
    if cfg["kind"] == "pitch":
        # Unlike the elastic wing, the hinge keeps running energy totals.
        # Convert them to individual increments before computing net work.
        for key in ("work_J", "damping_J"):
            d[key] = np.diff(d[key], prepend=0.0)
        # A prescribed motion has no free-hinge equilibrium check. Never report the placeholders.
        del d["energy_error_J"], d["power_defect_W"]
    return d, dict(
        run=path.name,
        case=cfg,
        sha256={
            k: sha256(path / k)
            for k in ("case.json", "history.csv", "metadata.json", "summary.json")
        },
        astra=m["astra"],
        astra_sha256=m["astra_sha256"],
        seconds=state["elapsed_s"],
    )


def compare_trace(t, a, b, f):
    reference = np.linalg.norm(a)
    residual = np.linalg.norm(b - a)
    centered = np.linalg.norm(a - a.mean())
    out = dict(
        uniform_mean=a.mean(),
        refined_mean=b.mean(),
        uniform_rms=np.std(a),
        refined_rms=np.std(b),
        rms_difference=np.sqrt(np.mean((a - b) ** 2)),
        max_difference=np.max(abs(b - a)),
        relative_l2=residual / reference if reference > 0 else None,
        centered_relative_l2=np.linalg.norm((b - a) - (b - a).mean()) / centered
        if centered > 0
        else None,
    )
    if f:
        p, q = harmonic(t, a, f), harmonic(t, b, f)
        out.update(uniform=p, refined=q)
        if min(q["amplitude"], p["amplitude"]) > 0:
            out.update(
                amplitude_change=q["amplitude"] / p["amplitude"] - 1,
                phase_change_deg=(q["phase_deg"] - p["phase_deg"] + 180) % 360 - 180,
            )
    return out


def admittance(late):
    """Divide by the measured upstream harmonic, retaining the raw comparison."""
    if "upstream_z_m_s" not in late or "uniform" not in late["upstream_z_m_s"]:
        return {}
    w = late["upstream_z_m_s"]
    result = {}
    for name in ["CL", "tip_z_m", "CL_exterior_estimate"]:
        if name not in late or any(
            min(w[grid]["amplitude"], late[name][grid]["amplitude"]) <= 1e-12
            for grid in ["uniform", "refined"]
        ):
            continue
        item = {}
        for grid in ["uniform", "refined"]:
            z = late[name][grid]
            item[grid] = dict(
                amplitude_per_m_s=z["amplitude"] / w[grid]["amplitude"],
                phase_deg=(z["phase_deg"] - w[grid]["phase_deg"] + 180) % 360 - 180,
            )
        a, b = item["uniform"], item["refined"]
        item.update(
            amplitude_change=b["amplitude_per_m_s"] / a["amplitude_per_m_s"] - 1,
            phase_change_deg=(b["phase_deg"] - a["phase_deg"] + 180) % 360 - 180,
        )
        result[name] = item
    return result


def writes(d, e):
    """Compare work with an absolute-power denominator as net work can vanish."""
    scale = np.abs(d).sum()
    return dict(
        uniform_J=d.sum(),
        refined_J=e.sum(),
        uniform_abs_J=scale,
        scaled_net_difference=(e.sum() - d.sum()) / scale if scale > 0 else None,
        scaled_l1=np.abs(e - d).sum() / scale if scale > 0 else None,
    )


def _audited(path, strict):
    from tools.replay_events import audit

    d, info = record(path)
    case = info["case"]
    if case.get("link_retry"):
        if strict is None:
            raise ValueError("supply the strict failure record for a bounded retry")
        original = read(strict, "case")
        info["recovery"] = audit(strict, path, original)
    elif strict is not None:
        raise ValueError("a strict comparison needs no separate failure record")
    return d, info


def grid_diagnostics(e, summary):
    """Reconcile every synchronized sample, including signed flux totals."""
    if "grid_sync" not in e or not np.array_equal(e["grid_sync"], (e["step"] % 2 == 0).astype(int)):
        raise ValueError("missing grid synchronization")
    valid = e["grid_sync"] == 1
    if not np.any(valid) or np.sum(valid) != summary["grid_synchronizations"]:
        raise ValueError("bad synchronization count")
    from terra.refinement import _CHANNELS

    if not set(_CHANNELS.values()) <= e.keys():
        raise ValueError("missing flux or interpolation history")
    grid = {}
    for k, v in e.items():
        if k == "grid_sync" or not k.startswith("grid_"):
            continue
        if np.any(v[~valid]) or np.max(np.abs(v[valid])) != summary["max_abs_" + k]:
            raise ValueError("unaccounted transfer")
        if k.startswith("grid_flux") and not np.isclose(
            v[valid].sum(), summary["sum_" + k], rtol=1e-10, atol=1e-12 * np.abs(v[valid]).sum()
        ):
            raise ValueError(f"invalid flux total for {k}")
        grid[k] = dict(
            mean=v[valid].mean(), rmse=np.sqrt(np.mean(v[valid] ** 2)), peak=abs(v[valid]).max()
        )
    return grid


def paired(uniform, refined, *, strict_uniform=None, strict_refined=None):
    d, u = _audited(uniform, strict_uniform)
    e, r = _audited(refined, strict_refined)
    if u["case"].get("fine_box") is not None or r["case"].get("fine_box") is None:
        raise ValueError("require the uniform case followed by its refined variant")
    for field in ("case", "astra"):

        def standard(q, field=field):
            # Remove the retry switch only after replay_events audits the
            # original failed trajectory, all common steps and every retry.
            ignored = (
                ("threads", "fine_box", "link_retry")
                if field == "case"
                else ("threads", "fine_box")
            )
            return {k: v for k, v in q[field].items() if k not in ignored}

        if standard(u) != standard(r):
            raise ValueError(f"unmatched {field} in {refined}")
    if r["case"]["fine_box"] != r["astra"]["fine_box"]:
        raise ValueError("fine box differs from request")
    t = d["time_s"]
    drivers = ["time_s", "inlet_m_s", "gust_m_s"]
    if u["case"].get("pitch", {}).get("mode") == "forced":
        drivers.extend(["pitch_deg", "omega_rad_s"])
    for k in drivers:
        if (k in d) != (k in e) or k in d and not np.allclose(e[k], d[k], rtol=1e-12, atol=1e-14):
            raise ValueError(f"{k} differs")
    grid = grid_diagnostics(e, read(refined, "summary"))
    i = len(t) // 2
    f = (
        u["case"].get("gust_frequency_Hz", 0)
        if u["case"].get("gust_amplitude_m_s") and not u["case"].get("gust_cycles")
        else 0
    )
    if f and np.ptp(t[i:]) * f < 1:
        f = 0
    full, late = {}, {}
    for k in [
        "CL",
        "CL_exterior_estimate",
        "CD",
        "CM",
        "root_bending_Nm",
        "tip_z_m",
        "twist_deg",
        "upper_p_Pa",
        "upstream_z_m_s",
        "wake_z_m_s",
        "lift_N",
        "pitch_deg",
        "work_J",
        "power",
        "CM_exterior_estimate",
        "omega_rad_s",
    ]:
        if (k in d) != (k in e):
            raise ValueError(f"inconsistent output channels for {k}")
        if k not in d:
            continue
        full[k] = compare_trace(t, d[k], e[k], 0)
        late[k] = compare_trace(t[i:], d[k][i:], e[k][i:], f)
    work = {k: writes(d[k][i:], e[k][i:]) for k in ("work_J", "damping_J") if k in d}
    screening = {}
    if f and u["case"].get("kind") == "wing" and not u["case"].get("gust_cycles"):
        for channel in ("CL", "tip_z_m"):
            z = late[channel]
            screening[channel] = dict(
                amplitude=abs(z["amplitude_change"]) < 0.05 if "amplitude_change" in z else None,
                phase=abs(z["phase_change_deg"]) < 3 if "phase_change_deg" in z else None,
                relative_l2=z["relative_l2"] < 0.10 if z["relative_l2"] is not None else None,
            )
    power = {}
    if u["case"].get("kind") == "pitch":
        for path, label in [(uniform, "uniform"), (refined, "refined")]:
            settings = read(path, "summary")
            power[label] = {
                k: settings[k]
                for k in ("last_three_mean_power", "range_mean_power", "power_sign")
                if k in settings
            }
    return dict(
        uniform=u,
        refined=r,
        pitch_power=power,
        gust_comparison=screening,
        grid=grid,
        entire=full,
        late=late,
        normalized=admittance(late),
        work=work,
        interval_s=[t[i], t[-1]],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uniform", type=Path)
    p.add_argument("refined", type=Path)
    p.add_argument("--strict-uniform", type=Path, help="original failure before uniform retry")
    p.add_argument("--strict-refined", type=Path, help="original failure before fine-box retry")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new output file")
    save_json(
        args.out,
        paired(
            args.uniform,
            args.refined,
            strict_uniform=args.strict_uniform,
            strict_refined=args.strict_refined,
        ),
    )


if __name__ == "__main__":
    main()
