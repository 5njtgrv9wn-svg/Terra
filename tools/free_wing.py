"""Audit free vibration after a short gust on the 3-D spring-mounted wing.

The fitted rate measures pitch. Independently compare mechanical energy and
integrate load work with the generalized coordinate increments. Keep
individual controls separate from the velocity sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.sweep import _signature, brackets, sample
from tools.wing_matrix import matrix

AFTER = 0.30
COLS = (
    "step",
    "time_s",
    "ratio",
    "pitch_deg",
    "plunge_m",
    "tip_z_m",
    "gust_m_s",
    "inlet_m_s",
    "upstream_z_m_s",
    "wake_z_m_s",
    "elastic_twist_deg",
    "kinetic_J",
    "elastic_J",
    "work_J",
    "damping_J",
    "energy_error_J",
    "generalized_pitch_Nm",
    "generalized_plunge_J",
    "plunge_work_J",
    "pitch_work_J",
    "elastic_work_J",
)


def load_columns(path):
    with path.open() as f:
        keys = f.readline().strip().split(",")
        cols = list(COLS)
        if "work_quadrature_gap_J" in keys:
            cols.append("work_quadrature_gap_J")
        if "pulse_work_J" in keys:
            cols.extend(
                [
                    "pulse_fraction",
                    "pulse_down_N",
                    "pulse_nose_up_Nm",
                    "pulse_work_J",
                    "outer_work_J",
                ]
            )
        data = np.loadtxt(f, delimiter=",", usecols=[keys.index(k) for k in cols], ndmin=2)
    if len(data) < 200 or not np.isfinite(data).all():
        raise ValueError("expected a complete finite motion record")
    return dict(zip(cols, data.T))


def rms(y):
    return float(np.sqrt(np.mean(y * y)))


def integrate(q, f):
    """Average endpoint load times the signed change in its coordinate."""
    return 0.5 * (f + np.r_[0, f[:-1]]) * np.diff(q, prepend=0.0)


def pulse_audit(d, c):
    """Reconstruct actuator work from known loads and support translations/angles."""
    q = getattr(c, "root_pulse", None)
    if bool(q) != ("pulse_work_J" in d):
        raise ValueError("inconsistent mechanical drive")
    if q is None:
        return np.zeros_like(d["time_s"])
    u = (d["time_s"] - q["start_s"]) / q["duration_s"]
    w = np.where((u > 0) & (u < 1), np.sin(np.pi * u) ** 2, 0.0)
    force = w * q["down_N"]
    moment = w * q["nose_up_Nm"]
    a = np.deg2rad(d["pitch_deg"])
    work = integrate(d["plunge_m"], force)
    if c.support_motion == "rotating":
        from terra.excitation import SupportPulse

        mesh = c.structural_geometry
        load = SupportPulse(c, mesh).peak
        z = w * np.dot(mesh.points[:, 2], load[:, 2])
        work += integrate(np.sin(a), moment) + integrate(-2 * np.sin(a / 2) ** 2, z)
        moment = np.cos(a) * moment - np.sin(a) * z
    else:
        work += integrate(a, moment)
    for key, expected in [
        ("pulse_fraction", w),
        ("pulse_down_N", force),
        ("pulse_nose_up_Nm", moment),
    ]:
        if not np.allclose(expected, d[key], atol=1.0e-15, rtol=1e-10):
            raise ValueError("mechanical pulse differs from the commanded force or moment")
    return work


def mechanics(d, c, after):
    """Check work in the actual coordinates of the mount, from rest."""
    t = d["time_s"]
    i = int(np.searchsorted(t, after))
    if (
        c.steps != len(t)
        or not np.array_equal(d["step"], np.arange(1, len(t) + 1))
        or not np.allclose(t, c.dt * d["step"], rtol=1e-12, atol=1e-13)
        or i < 1
        or len(t) - i < 100
        or np.max(np.abs(d["gust_m_s"][i:])) > 1e-12
        or not np.allclose(d["inlet_m_s"][i:], c.speed_m_s, rtol=1e-10, atol=1e-13)
        or not np.logical_and(d["ratio"] >= 0, d["ratio"] <= 1).all()
    ):
        raise ValueError("expected a converged uniform post-pulse record")
    if ("work_quadrature_gap_J" in d) != (c.support_motion == "rotating"):
        raise ValueError("rotation integration mismatch")
    h = d["plunge_m"] / (0.5 * c.chord_m)
    a = np.deg2rad(d["pitch_deg"])
    if getattr(c, "outer_time_scheme", "endpoint") == "impulse":
        heave = np.diff(h, prepend=0.0) * d["generalized_plunge_J"]
        pitch = np.diff(a, prepend=0.0) * d["generalized_pitch_Nm"]
    else:
        heave = integrate(h, d["generalized_plunge_J"])
        pitch = integrate(a, d["generalized_pitch_Nm"])
    gap = d.get("work_quadrature_gap_J", np.zeros(len(t)))
    flex = d["elastic_work_J"]
    power = d["work_J"]
    actuator = pulse_audit(d, c)
    if np.any(d.get("pulse_work_J", actuator)[i:]):
        raise ValueError("pulse is active in the measurement interval")
    air = d.get("outer_work_J", power)
    loss = d["damping_J"]
    energy = d["elastic_J"] + d["kinetic_J"]
    if min(energy) < 0 or min(loss) < -1e-25:
        raise ValueError("negative structural energy or dissipation")
    residual = energy - np.cumsum(power - loss)
    absolute = np.abs(power).sum()
    denominator = max(absolute, float(energy.max()), 1e-25)
    for measured, recorded in (
        (heave, d["plunge_work_J"]),
        (pitch, d["pitch_work_J"]),
        (power, air + actuator),
        (actuator, d.get("pulse_work_J", actuator)),
        (air, heave + pitch + flex + gap),
    ):
        if abs(measured - recorded).sum() > 2e-8 * denominator + 1e-23:
            raise ValueError("signed generalized work disagrees with motion and forces")
    if np.max(abs(residual - d["energy_error_J"])) > 1e-8 * denominator + 1e-23:
        raise ValueError("recorded energy error disagrees with the integrated work")
    j = (len(t) - i) // 4
    start = energy[i : i + j].mean()
    end = energy[-j:].mean()
    rate = None
    if min(start, end) > 1.0e-24:
        rate = 0.5 * np.log(end / start) / (np.mean(t[-j:]) - np.mean(t[i : i + j]))
    # Work starting with the endpoint at/after 0.30 s includes its
    # increment from i-1. Resolve the initial energy at that exact row.
    budget = dict(
        start_J=energy[i - 1],
        end_J=energy[-1],
        plunge_J=heave[i:].sum(),
        pitch_J=pitch[i:].sum(),
        elastic_J=flex[i:].sum(),
        quadrature_J=gap[i:].sum(),
        fluid_J=air[i:].sum(),
        actuator_from_rest_J=actuator.sum(),
        damping_J=loss[i:].sum(),
        difference_J=energy[-1] - energy[i - 1],
        peak_balance_J=np.max(abs(residual)),
        peak_energy_J=energy.max(),
        absolute_work_J=absolute,
        relative_work_defect=abs(power - actuator - heave - pitch - flex - gap).sum() / denominator,
        first_quarter_mean_J=start,
        last_quarter_mean_J=end,
        energy_rate_per_s=rate,
    )
    # Retain exact extrema and RMS in each interval for compact plotting.
    groups = np.array_split(np.arange(i, len(t)), 70)
    history = []
    for indices in groups:
        y = d["pitch_deg"][indices]
        history.append([t[indices].mean(), y.min(), y.max(), rms(y), np.mean(energy[indices])])
    stats = {}
    for key in [
        "pitch_deg",
        "plunge_m",
        "tip_z_m",
        "elastic_twist_deg",
        "upstream_z_m_s",
        "wake_z_m_s",
    ]:
        y = d[key][i:]
        stats[key] = dict(peak=np.max(np.abs(y)), rms=rms(y), mean=np.mean(y))
    return dict(budget=budget, signals=stats, history=history)


def scaling(ref, trial, factor, after=AFTER):
    """Compare linear response to two finite pulses on an identical clock."""
    if factor <= 0 or not np.array_equal(ref["time_s"], trial["time_s"]):
        raise ValueError("expected positive amplitude ratio and identical clocks")
    if not np.allclose(factor * ref["gust_m_s"], trial["gust_m_s"], rtol=1e-11, atol=1e-14):
        raise ValueError("gust histories are not proportional")
    t = ref["time_s"]
    i = int(np.searchsorted(t, after))
    if len(t) - i < 100:
        raise ValueError("insufficient comparison window")
    j = (len(t) - i) // 4
    out = {}
    for key in ["pitch_deg", "plunge_m", "tip_z_m", "upstream_z_m_s"]:
        x = ref[key] * factor
        y = trial[key]
        out[key] = {}
        for name, win in [
            ("post", slice(i, None)),
            ("first", slice(i, i + j)),
            ("last", slice(-j, None)),
        ]:
            scale = rms(x[win])
            if scale <= 1e-15:
                out[key][name] = None
            else:
                out[key][name] = dict(
                    relative_l2=rms(y[win] - x[win]) / scale, rms_ratio=rms(y[win]) / scale
                )
    return dict(amplitude_ratio=factor, signals=out)


def valid_intervals(rows, unavailable):
    """A failed speed must not be bridged by a nominal change of sign."""
    intervals = brackets(rows)
    return [
        change
        for change in intervals
        if not any(change["limits_m_s"][0] < x < change["limits_m_s"][1] for x in unavailable)
    ]


def collect(root, folders, cache=None):
    modules = [Path(__file__), Path(__file__).with_name("wing_matrix.py")]
    modules.extend(
        Path(__file__).parents[1] / "terra" / name
        for name in ("response.py", "sweep.py", "wing.py")
    )
    version = {p.name: sha256(p) for p in modules}
    old = {}
    if cache is not None:
        previous = json.loads(cache.read_text())
        if previous["analysis_sha256"] == version:
            old = previous["runs"]
    groups = {}
    sources = {}
    inputs = {}
    result = {}
    failures = {}
    for name in folders:
        if Path(name).name != name or not name.startswith("rec-rad-spring-"):
            raise ValueError("choose a generated diffuse wing case name")
        path = root / name
        tag = name.removesuffix("-one")
        if tag in sources:
            raise ValueError("duplicate control")
        status = json.loads((path / "status.json").read_text())
        cfg = json.loads((path / "case.json").read_text())
        n = cfg["cells_per_chord"]
        u = cfg["speed_m_s"]
        model = matrix([n], [u], cfg["threads"])
        if tag not in model or model[tag] != cfg:
            raise ValueError(f"inputs differ from the generated case {name}")
        inputs[name] = cfg
        sources[tag] = name
        if status["status"] == "failed":
            failures[name] = dict(
                baseline=tag == f"rec-rad-spring-{u:g}-{n}",
                level=n,
                speed=u,
                samples=status["samples"],
                reason=str(status.get("error", "failed")),
                case_sha256=sha256(path / "case.json"),
            )
            continue
        if status["status"] != "complete" or status["samples"] != cfg["steps"]:
            raise ValueError(f"incomplete run {name}")
        base = f"rec-rad-spring-{u:g}-{n}"
        # A no-pulse run is a check on background drift, not a decay fit.
        no_gust = tag == f"rec-rad-spring-{u:g}-no-gust-{n}"
        if no_gust:
            from terra.wing import WingCase

            case = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
            meta = json.loads((path / "metadata.json").read_text())
            if meta["restart_step"] or meta.get("design_sha256"):
                raise ValueError("use an uncut full background run from rest")
            signature = dict(astra_sha256=meta["astra_sha256"], material_record=meta["material"])
        else:
            case, signature = _signature(path)
            if "design_sha256" in signature:
                raise ValueError("use an uncut baseline for this comparison")
        hashes = {
            k: sha256(path / k)
            for k in ("case.json", "metadata.json", "history.csv", "status.json")
        }
        if name in old and old[name]["hashes"] == hashes:
            entry = old[name]
        else:
            d = load_columns(path / "history.csv")
            entry = dict(
                tag=tag,
                base=base,
                level=n,
                speed=u,
                hashes=hashes,
                astra_sha256=signature["astra_sha256"],
                gust_amplitude_m_s=case.gust_amplitude_m_s,
                fit=None if no_gust else sample(path, case, AFTER),
                **mechanics(d, case, AFTER),
            )
        result[name] = entry
        if tag == base:
            g = groups.setdefault(str(n), dict(inputs=signature, rows=[]))
            if signature != g["inputs"]:
                raise ValueError("do not pool different flow builds or models")
            g["rows"].append(name)
    for level, g in groups.items():
        g["rows"].sort(key=lambda k: result[k]["speed"])
        g["failed_speeds"] = sorted(
            f["speed"] for f in failures.values() if str(f["level"]) == level and f["baseline"]
        )
        g["brackets"] = valid_intervals([result[k]["fit"] for k in g["rows"]], g["failed_speeds"])
    scaled = {}
    for name, row in result.items():
        tag = row["tag"]
        u = row["speed"]
        n = row["level"]
        if tag not in {f"rec-rad-spring-{u:g}-{v}-{n}" for v in ("small", "tiny")}:
            continue
        ref = sources.get(row["base"])
        if ref is None or ref not in result:
            continue
        if row["astra_sha256"] != result[ref]["astra_sha256"]:
            raise ValueError("flow build changed for the scaling pair")
        factor = row["gust_amplitude_m_s"] / result[ref]["gust_amplitude_m_s"]
        scaled[name] = dict(
            reference=ref,
            **scaling(
                load_columns(root / ref / "history.csv"),
                load_columns(root / name / "history.csv"),
                factor,
            ),
        )
    if not groups:
        raise ValueError("supply at least one baseline trajectory")
    return dict(
        after_s=AFTER,
        history_columns=[
            "mean_time_s",
            "min_pitch_deg",
            "max_pitch_deg",
            "rms_pitch_deg",
            "mean_mechanical_J",
        ],
        analysis_sha256=version,
        inputs=inputs,
        runs=result,
        groups=groups,
        scaling=scaled,
        failed=failures,
    )


def restore(study, folder):
    """Regenerate the exact input set, retaining the archived key order."""
    records = study["runs"]
    cases = study["inputs"]
    if set(cases) != set(records) | set(study["failed"]):
        raise ValueError("missing input or measurement")
    for name, cfg in cases.items():
        tag = name.removesuffix("-one")
        if (
            Path(name).name != name
            or not tag.startswith("rec-rad-spring-")
            or cfg != matrix([cfg["cells_per_chord"]], [cfg["speed_m_s"]], cfg["threads"]).get(tag)
        ):
            raise ValueError("unexpected input name or case")
    folder.mkdir(parents=True, exist_ok=False)
    for name, cfg in cases.items():
        path = folder / (name + ".json")
        save_json(path, cfg)
        expected = (
            records[name]["hashes"]["case.json"]
            if name in records
            else study["failed"][name]["case_sha256"]
        )
        if sha256(path) != expected:
            raise ValueError(f"input hash mismatch for {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*", help="generated directory names inside --runs")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path)
    mode.add_argument("--restore", type=Path, help="write checked case inputs from a study")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("select a new output file")
    if a.restore:
        if a.cases or a.cache:
            p.error("restore takes only a study and a new output directory")
        restore(json.loads(a.restore.read_text()), a.out)
    else:
        if not a.cases:
            p.error("supply at least one generated case")
        save_json(a.out, collect(a.runs, a.cases, a.cache))


if __name__ == "__main__":
    main()
