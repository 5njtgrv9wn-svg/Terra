"""Check release duration, fixed endpoints and work between equal twist phases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.beam_history import _close
from terra.beam_sweep import classify, mac
from terra.output import save_json, sha256
from tools.beam_cycle_energy import matched
from tools.beam_duration import BLOCKS, STARTS, WIDTH, inputs, prefix, stem

STUDIES = Path(__file__).resolve().parents[1] / "docs" / "studies"
SPEEDS = (91, 92)


def _energy(q, v, mass, stiffness):
    return 0.5 * np.sum(q * (q @ stiffness) + v * (v @ mass), axis=1)


def energy_model(row, t):
    """Phase mean and full energy of the fitted tone, retaining its twice-frequency term."""
    tau = np.asarray(t) - row["center_s"]
    growth = np.exp(2 * row["twist_per_s"] * tau)
    harmonic = complex(*row["ripple_J"]) * np.exp(4j * np.pi * row["twist_Hz"] * tau)
    return growth * row["mean_J"], growth * (row["mean_J"] + harmonic.real)


def fit(t, q, v, mass, stiffness, frequency, rate):
    """Use t[1:] in the fit and include t[0] only for the first work increment."""
    center = t[1:].mean()
    tau = t[1:] - center
    z = np.exp((rate + 2j * np.pi * frequency) * tau)
    basis = np.column_stack((np.ones(len(tau)), tau, z.real, -z.imag))
    coef, _, rank, _ = np.linalg.lstsq(basis, np.hstack((q[1:], v[1:])), rcond=None)
    if rank != 4:
        raise ValueError("singular fit")
    a, b = np.split(coef[2] + 1j * coef[3], 2)
    mean = (np.vdot(a, stiffness @ a) + np.vdot(b, mass @ b)).real / 4
    ripple = (a @ stiffness @ a + b @ mass @ b) / 4
    if not mean > 0 or abs(ripple) > mean * (1 + 1e-12):
        raise ValueError("invalid tone energy")
    energy = _energy(q, v, mass, stiffness)
    row = dict(
        start_s=t[0],
        end_s=t[-1],
        start_J=energy[0],
        end_J=energy[-1],
        center_s=center,
        twist_Hz=frequency,
        twist_per_s=rate,
        mean_J=mean,
        ripple_J=[ripple.real, ripple.imag],
        ripple_fraction=abs(ripple) / mean,
    )
    _, model = energy_model(row, t)
    row.update(
        relative_energy_error=np.linalg.norm(model - energy) / np.linalg.norm(energy),
        model_rate_per_s=(model[-1] - model[0]) / ((model[1:] + model[:-1]) @ np.diff(t)),
    )
    return row, a


def _check_cycles(phase, data):
    """Compare every period and both signs, with no rejection of adverse estimates."""
    for sign in ("rising", "falling"):
        old, new = phase[sign], data[sign]
        if old.get("reason") or new.get("reason") or old["cycles"] != new["cycles"]:
            raise ValueError("missing or ambiguous phase interval")
        for k in (
            "start_s",
            "end_s",
            "periods_s",
            "cycle_growth_per_s",
            "log_growth_per_s",
            "initial_J",
            "final_J",
            "net_J",
        ):
            _close(old[k], new[k], k, rtol=1e-8, atol=1e-20 if k.endswith("_J") else 1e-10)


def _measure(root, speed, run):
    """Reconstruct the balance from generalized force and state, independent of CSV energy."""
    name = stem(speed, 16)
    path = root / (name + "-long")
    if run["prefix"] != prefix(root / name, path, inputs(speed)) or any(
        sha256(path / k) != digest for k, digest in run["sha256"].items()
    ):
        raise ValueError("different short or extended release")
    with np.load(path / "coordinates.npz", allow_pickle=False) as f:
        if f["C"].any() or f["M_displaced"].any():
            raise ValueError("expected an undamped sharp-wall wing")
        t, q, v, force, mass, stiffness = (f[k] for k in ("t", "q", "qv", "Q", "dry_M", "K"))
    _close(t, np.arange(run["case"]["steps"] + 1) * run["dt_s"], "accepted clock")
    # The four unit-tip twist modes alternate in sign at the free end.
    theta = q[:, 4:] @ [1.0, -1.0, 1.0, -1.0]
    _close(np.degrees(abs(theta).max()), run["summary"]["peak_twist_deg"], "peak twist")
    energy = _energy(q, v, mass, stiffness)
    work = np.sum(0.5 * (force[1:] + force[:-1]) * np.diff(q, axis=0), axis=1)
    balance = np.max(abs(energy[1:] - energy[0] - np.cumsum(work))) / energy.max()
    if not balance <= 1e-8:
        raise ValueError("work and energy disagree")
    fits, shapes = [], []
    for block in run["blocks"]:
        for check in block["checks"]:
            i, j = np.searchsorted(t, [check["start_s"] - 1e-12, check["end_s"] + 1e-12])
            if i < 1 or j - i != check["samples"]:
                raise ValueError("incorrect fit interval")
            # The fixed test includes work ending at i. Phase interpolation starts at i.
            u = slice(i - 1, j)
            net = np.sum(work[i - 1 : j - 1])
            _close(net, check["net_J"], "fixed work", atol=1e-20)
            twice_integral = (energy[i:j] + energy[i - 1 : j - 1]) @ np.diff(t[u])
            _close(net / twice_integral, check["energy_per_s"], "fixed rate")
            phase = matched(t[i:j], theta[i:j], energy[i:j], work[i : j - 1], check["twist_Hz"])
            _check_cycles(check["same_phase"], phase)
            fit_row, shape = fit(
                t[u], q[u], v[u], mass, stiffness, check["twist_Hz"], check["twist_per_s"]
            )
            fits.append(fit_row)
            shapes.append(shape)
    return dict(balance=balance, fits=fits), shapes, mass


def check_inputs(study, sweep):
    """Keep the original combined direction test and tie the late sweep to the same histories."""
    names = [stem(speed, 16) for speed in SPEEDS]
    starts = [WIDTH * (BLOCKS - 1) + x for x in STARTS]
    if (
        list(study["runs"]) != names
        or len(sweep["rows"]) != 2
        or sweep["kind"] != "beam-wing"
        or sweep["starts_s"] != starts
        or set(study["common"]) != {"source_sha256", "astra_sha256"}
        or any(not v or sweep["inputs"][k] != v for k, v in study["common"].items())
    ):
        raise ValueError("expected a matched 91% and 92% duration sweep")
    for speed, name, late in zip(SPEEDS, names, sweep["rows"]):
        run = study["runs"][name]
        short, extended = inputs(speed)
        if (
            run["case"] != extended
            or run["prefix"]["steps"] != short["steps"]
            or not {
                "history.csv",
                "case.json",
                "status.json",
                "coordinates.npz",
                "summary.json",
                "fields.npz",
                "metadata.json",
            }
            <= run["sha256"].keys()
            or run["sha256"] != late["files"]
            or extended["speed_m_s"] != late["speed_m_s"]
            or run["dt_s"] != late["dt_s"]
            or abs(run["dt_s"] * extended["steps"] - BLOCKS * WIDTH) > 1e-12
            or len(run["blocks"]) != BLOCKS
        ):
            raise ValueError("mismatched speed, duration or trajectory")
        for n, block in enumerate(run["blocks"]):
            checks = block["checks"]
            _close([block["start_s"], block["end_s"]], [n * WIDTH, (n + 1) * WIDTH], "block times")
            _close([w["start_s"] for w in checks], n * WIDTH + np.array(STARTS), "window starts")
            _close(
                [w["end_s"] for w in checks], np.full(len(STARTS), (n + 1) * WIDTH), "window ends"
            )
        verdict = classify(late["windows"], late["peak_rotation_rad"], starts, WIDTH * BLOCKS)
        last = run["blocks"][-1]
        if (
            any(verdict[k] != late[k] for k in verdict)
            or any(last[k] != late[k] for k in ("direction", "issues", "twist"))
            or any(
                new[k] != old[k] for old, new in zip(last["checks"], late["checks"]) for k in new
            )
        ):
            raise ValueError("inconsistent late classification")


def derive(root, study, sweep):
    check_inputs(study, sweep)
    results, shapes = {}, []
    mass = None
    for speed, (name, run) in zip(SPEEDS, study["runs"].items()):
        results[name], modes, matrix = _measure(root, speed, run)
        if mass is not None:
            _close(matrix, mass, "dry mass")
        mass = matrix
        shapes.append(modes)
    scores = [mac(a, b, mass) for a, b in zip(*shapes)]
    _close(scores[-3:], sweep["adjacent"][0]["mass_mac"], "late shape correlations")
    return dict(runs=results, mass_mac=scores)


def table(study):
    lines = [
        "| Speed | End (s) | Hz | Twist | Tip | Window work | Rising | Falling | Combined |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for speed, run in zip(SPEEDS, study["runs"].values()):
        for block in run["blocks"]:
            w = block["checks"][-1]
            rates = [w[k] for k in ("twist_per_s", "tip_per_s", "energy_per_s")]
            rates.extend(w["same_phase"][s]["log_growth_per_s"] for s in ("rising", "falling"))
            values = " | ".join(f"{x:+.5f}" for x in rates)
            lines.append(
                f"| {speed}% | {block['end_s']:.1f} | {w['twist_Hz']:.4f} | {values} | {block['direction']} |"
            )
    return "\n".join(lines)


def _cycle_points(c):
    dt = np.asarray(c["periods_s"])
    g = np.asarray(c["cycle_growth_per_s"])
    if len(dt) != c["cycles"] or g.shape != dt.shape or np.any(dt <= 0):
        raise ValueError("incomplete cycle sequence")
    t = c["start_s"] + np.r_[0, np.cumsum(dt)]
    e = c["initial_J"] * np.exp(2 * np.r_[0, np.cumsum(g * dt)])
    _close(t[-1], c["end_s"], "crossing time")
    _close(e[-1], c["final_J"], "phase energy", atol=1e-20)
    _close(e[-1] - e[0], c["net_J"], "phase work", atol=1e-20)
    _close(np.average(g, weights=dt), c["log_growth_per_s"], "cycle growth")
    return t, e


def verify(study, sweep, phase):
    """Check the stored comparison without access to the original flow directories."""
    check_inputs(study, sweep)
    if len(phase["mass_mac"]) != len(STARTS) * BLOCKS or not all(
        0 <= x <= 1 for x in phase["mass_mac"]
    ):
        raise ValueError("missing or invalid shape scores")
    _close(phase["mass_mac"][-3:], sweep["adjacent"][0]["mass_mac"], "MAC")
    for key, run in study["runs"].items():
        fits = phase["runs"][key]["fits"]
        if len(fits) != len(STARTS) * BLOCKS or not 0 <= phase["runs"][key]["balance"] <= 1e-8:
            raise ValueError("incomplete energy audit")
        checks = (c for b in run["blocks"] for c in b["checks"])
        for row, check in zip(fits, checks):
            t = row["start_s"] + run["dt_s"] * np.arange(check["samples"] + 1)
            _close(t[-1], check["end_s"], "end")
            _close(t[1:].mean(), row["center_s"], "fit time")
            _close(row["end_J"] - row["start_J"], check["net_J"], "endpoint energy", atol=1e-20)
            for field in ("twist_Hz", "twist_per_s"):
                _close(row[field], check[field], field)
            _close(
                abs(complex(*row["ripple_J"])) / row["mean_J"], row["ripple_fraction"], "modulation"
            )
            _, e = energy_model(row, t)
            rate = (e[-1] - e[0]) / ((e[:-1] + e[1:]) @ np.diff(t))
            _close(rate, row["model_rate_per_s"], "modeled endpoint rate")
            for origin in ("rising", "falling"):
                _cycle_points(check["same_phase"][origin])


def figure(study, phase):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, blue, warm, gray = "#18364b", "#007488", "#b84b20", "#738492"
    fig = Figure(figsize=(10.8, 4.1), facecolor="white")
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [0.90, 1.24]})
    fig.subplots_adjust(left=0.121, right=0.981, top=0.83, bottom=0.255, wspace=0.23)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=ink)
        ax.spines[:].set_visible(False)
    a.set_title("A    Amplitude rate (s⁻¹)", loc="left", size=12, color=ink, weight="bold", pad=15)
    a.axhspan(3.55, 4.45, color="#fcf0e7")
    a.grid(axis="x", color="#d9e1e6", linewidth=0.7)
    a.axhline(2.5, color="#ced9df", linewidth=1)
    a.axvline(0, color=ink, linewidth=1)
    a.set_ylim(5.50, -0.50)
    a.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    labels = []
    variables = (
        ("twist_per_s", blue, "o", "Twist fit"),
        ("energy_per_s", warm, "s", "Window work"),
    )
    limit = 0.207
    for speed, run in zip(SPEEDS, study["runs"].values()):
        for block in run["blocks"]:
            y = len(labels)
            labels.append(f"{speed}%     {block['end_s']:.1f} s")
            for field, color, symbol, _ in variables:
                x = [c[field] for c in block["checks"]]
                limit = max(limit, max(map(abs, x)) * 1.05)
                a.hlines(y, min(x), max(x), lw=3, color=color, alpha=0.6)
                a.scatter(x[-1], y, color=color, marker=symbol, edgecolor="white", zorder=3, s=49)
    a.set_xlim(-limit, limit)
    a.set_yticks(range(len(labels)), labels)
    a.text(-0.27, 1.10, "Speed    End", transform=a.transAxes, color=gray, fontsize=9)
    a.legend(
        handles=[
            Line2D([], [], ls="none", color=color, marker=m, label=label)
            for _, color, m, label in variables
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=ink,
    )

    key = stem(92, 16)
    row = phase["runs"][key]["fits"][2 * len(STARTS) - 1]
    cycle = study["runs"][key]["blocks"][1]["checks"][-1]["same_phase"]["rising"]
    times, crossing_energy = _cycle_points(cycle)
    t = np.linspace(row["start_s"], row["end_s"], 1800)
    _, e = energy_model(row, t)
    b.set_title(
        "B    Dry energy at 92% speed (nJ)", loc="left", size=12, color=ink, weight="bold", pad=15
    )
    b.grid(axis="y", color="#d9e1e6", linewidth=0.7)
    b.plot(t, 1e9 * e, color=gray, lw=1.15, label="Fitted tone")
    b.plot(
        [t[0], t[-1]],
        1e9 * np.array([row["start_J"], row["end_J"]]),
        "s--",
        ms=5,
        color=warm,
        mec="white",
        lw=1.3,
        label="Window ends",
    )
    b.plot(
        times,
        crossing_energy * 1e9,
        "o-",
        color=blue,
        mec="white",
        ms=5,
        lw=1.5,
        label="Rising crossings",
    )
    b.set_xticks([2.25, 2.5, 2.75, 3.0])
    b.set_xlabel("Time (s)", color=ink, fontsize=9, labelpad=3)
    b.set_xlim(2.23, 3.02)
    b.yaxis.set_major_locator(MaxNLocator(5))
    b.margins(y=0.09)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.21),
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=ink,
        handlelength=1.6,
        columnspacing=1.2,
    )
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=STUDIES / "beam-duration.json")
    p.add_argument("--sweep", type=Path, default=STUDIES / "beam-duration-sweep.json")
    p.add_argument("--phase", type=Path, default=STUDIES / "beam-duration-phase.json")
    p.add_argument("--runs", type=Path, help="derive a new --phase archive from saved releases")
    p.add_argument("--out", type=Path, help="new PNG figure")
    args = p.parse_args(argv)
    if args.out and (args.out.exists() or args.out.suffix != ".png" or args.out == args.phase):
        p.error("use a new PNG for --out")
    study, sweep = [json.loads(path.read_text()) for path in (args.study, args.sweep)]
    sources = dict(study=sha256(args.study), sweep=sha256(args.sweep))
    if args.runs:
        if args.phase.exists() or args.phase.suffix != ".json":
            p.error("use a new JSON path for --phase")
        phase = dict(
            inputs=sources,
            analysis_sha256=sha256(Path(__file__)),
            **derive(args.runs, study, sweep),
        )
    else:
        phase = json.loads(args.phase.read_text())
        if phase["inputs"] != sources:
            raise ValueError("phase archive belongs to different histories")
    verify(study, sweep, phase)
    if args.runs:
        save_json(args.phase, phase)
    print(table(study))
    if args.out:
        figure(study, phase).savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
