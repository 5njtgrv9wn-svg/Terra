"""Measure tunnel-section modal and total-energy trends without selecting the best fit.

Run python -m tools.rig_report --runs runs --out new-folder. Every completed
control is checked against tools.rig_controls. The comparison refers only to
the one-plane, sharp-wall solver. The older diffuse results have their own
table in docs/sodja.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.rig_controls import controls
from tools.sodja import MEASURED, compare


def energy_rate(path, start=0.30):
    keys = [
        "step",
        "time_s",
        "work_J",
        "damping_J",
        "kinetic_J",
        "elastic_J",
        "plunge_work_J",
        "pitch_work_J",
        "elastic_work_J",
        "pitch_deg",
        "plunge_m",
    ]
    with (path / "history.csv").open() as f:
        head = f.readline().strip().split(",")
        values = np.loadtxt(f, usecols=[head.index(k) for k in keys], delimiter=",", ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite motion or work")
    d = dict(zip(keys, values.T))
    if not np.array_equal(d["step"], np.arange(1, len(values) + 1)) or not np.all(
        np.diff(d["time_s"]) > 0
    ):
        raise ValueError("expected successive steps and increasing time")
    i = np.searchsorted(d["time_s"], start)
    t = d["time_s"][i:]
    if i == 0 or len(t) < 64:
        raise ValueError("inadequate post-pulse energy interval")
    e = d["kinetic_J"] + d["elastic_J"]
    if np.min(e) < 0 or np.max(e) <= 0:
        raise ValueError("expected positive mechanical energy")
    # The flow and both supports start from rest in every control.
    balance = e - np.cumsum(d["work_J"] - d["damping_J"])
    residual = d["work_J"] - d["pitch_work_J"] - d["plunge_work_J"] - d["elastic_work_J"]
    m = len(t) // 4
    energy_a, energy_b = e[i : i + m].mean(), e[-m:].mean()
    if min(energy_a, energy_b) <= 0:
        raise ValueError("unresolved post-pulse energy")
    equivalent = 0.5 * np.log(energy_b / energy_a) / (t[-m:].mean() - t[:m].mean())
    return dict(
        first_window_s=[t[0], t[m - 1]],
        last_window_s=[t[-m], t[-1]],
        mean_start_J=energy_a,
        mean_end_J=energy_b,
        effective_rate_per_s=equivalent,
        relative_balance=np.max(abs(balance)) / e.max(),
        relative_work_mismatch=abs(residual).sum() / max(abs(d["work_J"]).sum(), e.max()),
        peak_pitch_deg=max(abs(d["pitch_deg"][i:])),
        peak_heave_m=max(abs(d["plunge_m"][i:])),
        post_pulse={
            k: d[k][i:].sum() for k in ["work_J", "damping_J", "pitch_work_J", "plunge_work_J"]
        },
    )


def common(fit):
    i = fit["dominant_index"]
    if i is None:
        return None
    return fit["oscillatory"][i]


def assessment(row):
    """Use rank 6 for the table and show disagreement across all six fits."""
    modes = [fit for part in ["full", "late"] for fit in row[part]["fits"]]
    estimates = [common(f) for f in modes]
    typical = next(common(f) for f in row["full"]["fits"] if f["rank"] == 6)
    diagnostics = sorted(set(issue for f in modes for issue in f["issues"]))
    if any(s is None for s in estimates):
        diagnostics.append("missing dominant pole")
    estimates = [s for s in estimates if s]
    rate = np.array([s["growth_per_s"] for s in estimates])
    freq = np.array([s["frequency_Hz"] for s in estimates])
    e = row["energy"]["effective_rate_per_s"]
    if len(rate):
        if np.ptp(freq) > 0.1 * np.median(freq):
            diagnostics.append("frequency depends on fit")
        if rate.min() <= 0 <= rate.max():
            diagnostics.append("growth sign depends on fit")
        if typical and e * typical["growth_per_s"] < 0:
            diagnostics.append("total energy trend differs")
    return dict(
        rate_range_per_s=[np.min(rate), np.max(rate)] if len(rate) else None,
        frequency_range_Hz=[np.min(freq), np.max(freq)] if len(freq) else None,
        reported=typical,
        diagnostics=diagnostics,
    )


def record(path, cfg):
    if json.loads((path / "case.json").read_text()) != cfg:
        raise ValueError(f"configuration differs from design in {path.name}")
    result = compare(path)
    result["energy"] = energy_rate(path)
    result["assessment"] = assessment(result)
    result["case_sha256"] = sha256(path / "case.json")
    result["history_sha256"] = sha256(path / "history.csv")
    return result


def rows(folder, cache=None):
    old = {}
    version = {
        f.name: sha256(f)
        for f in [
            Path(__file__),
            Path(__file__).with_name("sodja.py"),
            Path(__file__).parents[1] / "terra" / "response.py",
        ]
    }
    if cache is not None:
        cached = json.loads(cache.read_text())
        if version == cached.get("analysis_sha256"):
            old = cached["cases"]
    out = {}
    for config in MEASURED:
        for n in [16, 32, 64, 96, 128]:
            for name, cfg in controls(config, n):
                path = folder / name
                state = path / "status.json"
                if not state.is_file():
                    continue
                status = json.loads(state.read_text())
                if status["status"] != "complete":
                    print("Incomplete", name, flush=True)
                    continue
                if status["samples"] != cfg["steps"]:
                    raise ValueError("wrong step count")
                if (
                    name in old
                    and old[name]["history_sha256"] == sha256(path / "history.csv")
                    and old[name]["case_sha256"] == sha256(path / "case.json")
                    and json.loads((path / "case.json").read_text()) == cfg
                ):
                    out[name] = old[name]
                else:
                    out[name] = record(path, cfg)
                print(name, flush=True)
    if not out:
        raise ValueError("no completed controls")
    return dict(
        cases=out,
        analysis_sha256=version,
        fits="Joint pitch and normalized plunge after 0.30 s. "
        "Full rank-6 dominant by common participation, with rank 4, 6, 8 and later windows retained.",
    )


def table(data):
    def fmt(v, k):
        return "—" if v is None or v.get(k) is None else f"{v[k]:.3f}"

    lines = [
        "| Input | Frequency (Hz) | Rate (s⁻¹) | Pitch / (h/b) | Phase (°) | Energy rate (s⁻¹) | Diagnostics |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, r in data["cases"].items():
        fit = r["assessment"]
        typ = fit["reported"]
        diag = ", ".join(fit["diagnostics"]) or "—"
        values = [fmt(typ, k) for k in ("frequency_Hz", "growth_per_s", "ratio", "phase_deg")]
        values += [fmt(r["energy"], "effective_rate_per_s"), diag]
        lines.append("| `" + name + "` | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", type=Path)
    src.add_argument("--study", type=Path)
    parser.add_argument(
        "--cache", type=Path, help="reuse previous fit results with matching SHA-256 files"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = rows(args.runs, args.cache) if args.runs else json.loads(args.study.read_text())
    save_json(args.out / "rig.json", data)
    (args.out / "table.md").write_text(table(data))


if __name__ == "__main__":
    main()
