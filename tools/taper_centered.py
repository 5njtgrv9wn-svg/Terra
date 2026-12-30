"""Matched determinant-ratio and centered taper studies on the same dry geometries."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from terra.output import save_json, sha256
from terra.shape_design import step
from tools.taper_check import (
    _case,
    beam,
    continuous_bound,
    measure,
    moment,
    section,
    tip_force,
    wing,
)

SOURCE = Path(__file__).resolve().parents[1] / "docs/studies/taper-check.json"
TARGET = 2e-4
MODES = {"determinant": True, "centered": "centered"}
MESHES = (8, 16, 32, 48, 64)
LO, HI = 0.7, 1.3


def box_gap(scales, mass_gradient, gradient, compliance):
    """Maximum relative linearized decrease over the mass plane and box.

    Filling in order of marginal benefit minimizes the linearized objective.
    Omitting jump and step constraints gives an upper bound on first-order
    improvements. It cannot certify global optimality for a 3-D solid.
    """
    s, a, g = map(np.asarray, (scales, mass_gradient, gradient))
    if (
        s.ndim != 1
        or len(s) < 2
        or s.shape != a.shape
        or s.shape != g.shape
        or not np.isfinite([s, a, g]).all()
        or np.any(a <= 0)
        or not 0 < compliance < np.inf
        or np.any((s < LO) | (s > HI))
    ):
        raise ValueError("invalid profile or marginal data")
    y = np.full(s.shape, LO)
    remaining = a @ (s - y)
    for j in np.argsort(g / a):
        add = min(remaining, (HI - LO) * a[j])
        y[j] += add / a[j]
        remaining -= add
    return float(max(0, g @ (s - y) / compliance))


def _check(scales):
    s = np.asarray(scales)
    if (
        s.shape != (9,)
        or not np.isfinite(s).all()
        or np.any((s < LO) | (s > HI))
        or np.max(abs(np.diff(s))) > 0.30 + 1e-12
        or abs(np.mean((s[1:] + s[:-1]) / 2) - 1) > 1e-12
    ):
        raise ValueError("expected nine feasible mass-preserving station scales")
    return s


def _archived(path):
    """Freeze the previous profiles so that both 3-D elements see identical inputs."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["slender"]["optimization"]["history"]
    if len(rows) != 12:
        raise ValueError("expected the original 12 taper updates")
    s = np.ones(9)
    c = wing()
    baseline = beam(c, s)["tip_m"]
    for i, row in enumerate(rows, 1):
        old, s = s, _check(row["scales"])
        fraction = beam(c, s)["tip_m"] / baseline
        if (
            row["cycle"] != i
            or max(abs(s - old)) > 0.10 + 1e-12
            or not np.isclose(row["beam_fraction"], fraction, rtol=1e-10, atol=0)
        ):
            raise ValueError("prior taper record does not match the beam history")
    return data, {"uniform": np.ones(9), "determinant_5": rows[4]["scales"], "determinant_12": s}


def centered_search():
    """Use the production gradient, line search and constraints on eight intervals."""
    c = wing(enhanced_strain="centered")
    load = tip_force(c.structural_geometry, section(c))[None]
    history = []
    for i in range(33):
        trial = step(c, load)
        s = _check(trial["before"])
        current = trial["compliance_before_J"]
        if not i:
            baseline = current
        gap = box_gap(s, trial["mass_gradient_kg"], trial["gradient_J"], current)
        history.append(
            dict(cycle=i, scales=s, compliance_fraction=current / baseline, relative_gap=gap)
        )
        # This test uses the incoming geometry and gradient. Do not accept
        # the extra proposal evaluated on the last call.
        if i >= 12 and gap <= TARGET:
            return dict(
                relative_target=TARGET,
                history=history,
                stop_compliance_J=current,
                stop_gradient_J=trial["gradient_J"],
                stop_mass_gradient_kg=trial["mass_gradient_kg"],
            )
        if trial["status"] != "improved":
            raise ArithmeticError("centered search stalled before its first-order check")
        c = replace(c, section_thickness_scale=trial["after"])
    raise ArithmeticError("centered search exhausted the cycle budget")


def beam_optimum():
    """Convex static beam design in the same nine-parameter space."""
    c = wing()
    baseline = beam(c, np.ones(9))["tip_m"]
    weights = np.ones(9) / 8
    weights[[0, -1]] *= 0.5

    def objective(s):
        row = beam(c, s, order=2)
        # The load is 1 N, so compliance and tip motion are equal numerically.
        return row["tip_m"] / baseline, row["gradient_J"] / baseline

    optimum = minimize(
        objective,
        np.ones(9),
        jac=True,
        method="SLSQP",
        bounds=[(LO, HI)] * 9,
        constraints=dict(type="eq", fun=lambda s: weights @ s - 1, jac=lambda s: weights),
        options=dict(ftol=1e-13, maxiter=100),
    )
    if not optimum.success:
        raise ArithmeticError(f"beam minimization failed: {optimum.message}")
    # The optimum of the relaxed problem has slack neighbor constraints.
    s = _check(optimum.x)
    objective_value, gradient = objective(s)
    gap = box_gap(s, weights, gradient, objective_value)
    if gap > 1e-6:
        raise ArithmeticError("beam optimizer failed the independent linearized gap check")
    return dict(
        scales=s,
        compliance_fraction=objective_value,
        relative_gap=gap,
        continuous_bound=continuous_bound()["compliance_fraction"],
    )


def _beam_rows(c, profiles, force):
    results = {}
    for name, s in profiles.items():
        b = beam(c, s, force_N=force)
        results[name] = dict(tip_m=b["tip_m"], frequency_Hz=b["frequency_Hz"], mass_kg=b["mass_kg"])
    return results


def _verify_original(observed, archive):
    for key in ("tip_m", "frequency_Hz", "mass_kg"):
        if not np.isclose(observed[key], archive[key], atol=0, rtol=2e-6):
            raise ArithmeticError(f"determinant-ratio reference changed for {key}")


def _verify_moment(row, archive):
    for key in ("applied_moment_Nm", "extra_energy_fraction", "moment_compliance_relative_error"):
        if not np.isclose(
            row["determinant"]["pure_moment"][key], archive[key], atol=1e-7, rtol=1e-6
        ):
            raise ArithmeticError(f"determinant-ratio moment check changed for {key}")


def compare(c, profiles, force):
    """Matched solves. The only change per profile is enhanced_strain."""
    reference = _beam_rows(c, profiles, force)
    records = {}
    for key, mode in MODES.items():
        trial = replace(c, enhanced_strain=mode)
        records[key] = {}
        for name, s in profiles.items():
            row = measure(trial, s, force_N=force)
            for k in ("mass_kg", "tip_m", "frequency_Hz"):
                if not np.isfinite(row[k]) or row[k] <= 0:
                    raise ArithmeticError("nonpositive solid response")
            if not np.isclose(row["mass_kg"], reference["uniform"]["mass_kg"], atol=0, rtol=1e-12):
                raise ArithmeticError("unequal dry masses")
            records[key][name] = {
                k: row[k]
                for k in (
                    "tip_m",
                    "frequency_Hz",
                    "mass_kg",
                    "tip_spread_fraction",
                    "tip_relative_error",
                    "frequency_relative_error",
                    "mean_section_MAC",
                    "static_residual",
                    "modal_residual",
                )
            }
        records[key]["pure_moment"] = moment(trial, centered=mode == "centered")
    return dict(shape=c.shape, **records)


def study(source=SOURCE):
    old, profiles = _archived(source)
    found = centered_search()
    candidates = found["history"]
    profiles.update(centered_12=candidates[12]["scales"], centered_stop=candidates[-1]["scales"])
    grids = []
    c = wing()
    for ns, control in zip(MESHES, old["slender"]["span_refinement"]):
        if list(control["uniform"]["shape"]) != [8, ns, 2]:
            raise ValueError("unexpected span sequence")
        row = compare(replace(c, shape=(8, ns, 2)), profiles, 1.0)
        _verify_original(row["determinant"]["uniform"], control["uniform"])
        _verify_original(row["determinant"]["determinant_12"], control["design"])
        _verify_moment(row, old["slender"]["pure_moment"][len(grids)])
        grids.append(row)
    if len(grids) != len(MESHES):
        raise ValueError("missing reference grids")
    _verify_original(
        grids[-1]["determinant"]["determinant_5"], old["slender"]["lowest_beam_cycle_on_fine_grid"]
    )
    short = wing((12, 16, 6), span_m=0.16, material="rohacell-31")
    extra = compare(short, profiles, 0.01)
    for name, prior in (("uniform", "uniform"), ("determinant_12", "design")):
        _verify_original(extra["determinant"][name], old["short"]["solid"][prior])
    _verify_moment(extra, old["short"]["pure_moment"])
    return dict(
        original_sha256=sha256(source),
        profiles=profiles,
        centered_search=found,
        beam_optimum=beam_optimum(),
        slender=dict(inputs=_case(c, 1.0), beam=_beam_rows(c, profiles, 1.0), grids=grids),
        short=dict(inputs=_case(short, 0.01), beam=_beam_rows(short, profiles, 0.01), grid=extra),
    )


def _rank(points):
    return (
        100
        * (points["determinant_12"]["tip_m"] - points["determinant_5"]["tip_m"])
        / points["uniform"]["tip_m"]
    )


def plot(data, dest):
    """Render the checked records only. Plot dependencies stay optional."""
    from matplotlib.ticker import NullLocator, ScalarFormatter

    from tools.figures import DARK, RED, TEAL, _heading, _save, plt, style

    style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    fig.subplots_adjust(left=0.087, right=0.959, bottom=0.091, top=0.781, wspace=0.26, hspace=0.61)
    _heading(
        fig,
        "Bending stiffness on a coarse wing mesh",
        "Clamped 800 mm span, 80 mm chord    /    1 N over the tip    /    1.090 kg dry    /    eight chord cells",
    )
    rows = data["slender"]["grids"]
    span = [r["shape"][1] for r in rows]
    series = [
        ("determinant", "Original enhancement", RED, "s"),
        ("centered", "Centered enhancement", TEAL, "o"),
    ]
    for ax, key, sign, title in (
        (axes[0, 0], "tip_relative_error", -1, "Tip deflection below beam prediction"),
        (axes[0, 1], "frequency_relative_error", 1, "First frequency above beam prediction"),
    ):
        for mode, label, color, marker in series:
            error = sign * 100 * np.array([r[mode]["uniform"][key] for r in rows])
            if np.any(error <= 0):
                raise ValueError("the sign of the discrepancy has changed")
            ax.semilogy(span, error, marker=marker, color=color, label=label)
        ax.set(
            title=title,
            xlabel="Span intervals",
            ylabel="Uniform wing  (%)",
            xticks=span,
            ylim=(0.55, 72),
        )
        ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
    a = axes[1, 0]
    for mode, label, color, marker in series:
        a.plot(span, [_rank(r[mode]) for r in rows], marker=marker, color=color, label=label)
    a.axhline(0, color=DARK, alpha=0.5, lw=0.9)
    a.axhline(_rank(data["slender"]["beam"]), color=DARK, ls=":", label="Beam")
    a.set(
        title="Which original taper deflects less?",
        xlabel="Span intervals",
        ylabel="Update 12 minus 5  (% of uniform)",
        xticks=span,
        ylim=(-0.84, 0.75),
    )
    a.text(33, 0.59, "Update 5 deflects less", ha="center", fontsize=9.4)
    a.text(33, -0.54, "Update 12 deflects less", ha="center", fontsize=9.4)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="center", bbox_to_anchor=(0.52, 0.853), ncol=3, columnspacing=3.3
    )
    b = axes[1, 1]
    cycle = data["centered_search"]["history"][-1]["cycle"]
    x = np.linspace(0, 100, 9)
    for key, label, color, m in (
        ("determinant_12", "Original 12", RED, "s"),
        ("centered_stop", f"Centered {cycle}", TEAL, "o"),
    ):
        b.plot(x, data["profiles"][key], color=color, marker=m, label=label)
    b.plot(x, data["beam_optimum"]["scales"], ls=":", color=DARK, label="Beam optimum")
    b.set(
        title="Equal-mass thickness redistribution",
        xlabel="Root to tip  (% of span)",
        ylabel="Thickness multiplier",
        xticks=[0, 25, 50, 75, 100],
        yticks=[0.7, 0.85, 1.0, 1.15, 1.3],
        ylim=(0.64, 1.36),
    )
    b.legend(loc="lower left")
    _save(fig, Path(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("study", help="Recompute the two matched element series")
    run.add_argument("--source", type=Path, default=SOURCE, help="original taper-check JSON")
    run.add_argument("--out", type=Path, default=Path("taper-centered.json"))
    draw = sub.add_parser("plot", help="Plot an existing centered comparison")
    draw.add_argument("source", type=Path)
    draw.add_argument("--out", type=Path, default=Path("taper-centered.png"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    if args.command == "study":
        save_json(args.out, study(args.source))
    else:
        plot(json.loads(args.source.read_text(encoding="utf-8")), args.out)
    print(args.out)


if __name__ == "__main__":
    main()
