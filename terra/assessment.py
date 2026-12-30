"""Report numerical checks separately from comparisons without an acceptance threshold."""

from __future__ import annotations

import argparse
import json
import math
from numbers import Real
from pathlib import Path

from .output import save_json, sha256


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError("expected a finite scalar in the verification study")
    return float(x)


def _error(x):
    v = _number(x)
    if v < 0:
        raise ValueError("expected a nonnegative error or magnitude")
    return v


def study_rows(data, key, keys, levels):
    """Reject a truncated study instead of using an intermediate row as the fine mesh."""
    rows = data[key]
    if [tuple(r[k] for k in keys) for r in rows] != levels:
        raise ValueError(f"unexpected {key} levels or order")
    return rows


def assess(data):
    checks = []
    rows = []

    def test(label, value, op, bound):
        x = _error(value)
        ok = {"<": x < bound, "≤": x <= bound, ">": x > bound}[op]
        checks.append(dict(quantity=label, actual=x, relation=op, limit=bound, passed=ok))

    def value(name, actual, ref, unit, source):
        a = _number(actual)
        b = _number(ref)
        if b == 0:
            raise ValueError("zero comparison scale")
        rows.append(
            dict(
                quantity=name,
                computed=a,
                reference=b,
                unit=unit,
                relative_error=a / b - 1,
                comparison=source,
            )
        )

    cyl = study_rows(data, "lame", ["radial", "angular"], [(2, 12), (4, 24), (8, 48), (16, 96)])
    for key, label in [("ur_L2", "radial displacement"), ("hoop_L2", "hoop stress")]:
        errors = [_error(r[key]) for r in cyl]
        if any(x == 0 for x in errors[:-1]):
            raise ValueError("cannot form a successive cylinder error ratio")
        test(
            f"Cylinder, largest successive {label} error ratio",
            max(b / a for a, b in zip(errors, errors[1:])),
            "<",
            1.0,
        )
        test(f"Cylinder, fine relative L2 error in {label}", errors[-1], "<", 0.01)

    grids = study_rows(
        data,
        "ring_mesh",
        ["radial", "angular", "steps_per_period"],
        [(1, 12, 64), (2, 24, 64), (4, 48, 64)],
    )
    times = study_rows(
        data,
        "ring_time",
        ["radial", "angular", "steps_per_period"],
        [(2, 24, 32), (2, 24, 48), (2, 24, 128)],
    )
    ring = times[1]
    test("Ring, modal assurance", ring["seed_modal_assurance"], ">", 0.99)
    test("Ring, relative spatial error", ring["spatial_error"], "<", 0.02)
    test(
        "Ring, relative displacement error against monolithic update",
        ring["displacement_error"],
        "<",
        1.0e-6,
    )
    test("Ring, relative energy drift", ring["relative_energy_error"], "<", 1.0e-6)
    test(
        "Ring, worst normalized coupling residual across all meshes and clocks",
        max(_error(r["max_ratio"]) for r in grids + times),
        "≤",
        1.0,
    )
    value(
        "Ring, natural frequency",
        ring["monolithic_Hz"],
        ring["continuum_Hz"],
        "Hz",
        "Continuum annulus",
    )

    beam = data["cantilever"][-1]
    value("Cantilever, mean tip", beam["tip_m"], beam["beam_tip_m"], "m", "Euler–Bernoulli")
    value(
        "Cantilever, first frequency",
        beam["first_Hz"],
        beam["beam_first_Hz"],
        "Hz",
        "Euler–Bernoulli",
    )
    for k, name, kind in (
        ("wing_II", "Wing II", "Experiment"),
        ("goland", "Goland", "Published strip model"),
    ):
        s = data["flutter"][k]
        r = s["theodorsen"]
        value(name + ", neutral speed", r["speed"], s["reference_m_s"], "m/s", kind)
        value(name + ", frequency", r["omega"], s["reference_rad_s"], "rad/s", kind)
    wave = study_rows(data, "standing_wave", ["cells"], [(8,), (16,), (32,), (64,)])
    value("Duct, pressure convergence order", wave[-1]["order"], 2, "–", "Second-order scheme")
    if "agard" in data:
        a = data["agard"]
        result = a["meshes"][-1]
        if len(result["hz"]) != 4 or len(a["measured_hz"]) != 4:
            raise ValueError("expected four AGARD modes")
        value("AGARD 445.6, dry mass", result["mass_kg"], a["measured_mass_kg"], "kg", "Experiment")
        for i, (x, y) in enumerate(zip(result["hz"], a["measured_hz"]), start=1):
            value(f"AGARD 445.6, dry mode {i}", x, y, "Hz", "Experiment")

    if ("shear" in data) != ("sandwich" in data):
        raise ValueError("both ASTRA shear studies must be present")
    fluids = []
    if "shear" in data:
        single = study_rows(data, "shear", ["planes"], [(16,), (32,), (64,)])
        double = study_rows(data, "sandwich", ["n"], [(8,), (12,), (16,)])
        for name, group in (("One fluid", single), ("Two fluids", double)):
            test(
                name + ", worst normalized coupling residual",
                max(_error(r["max_ratio"]) for r in group),
                "≤",
                1.0,
            )
        for r in single:
            fluids.append(
                dict(
                    region="Single",
                    level=r["planes"],
                    wall=_error(r["wall_complex_error"]),
                    velocity=_error(r["fluid_velocity_error"]),
                    traction=_error(r["stress_error"]),
                    change=_error(r["last_period_change"]),
                )
            )
        for side in ("inside", "outside"):
            for r in double:
                part = r[side]
                fluids.append(
                    dict(
                        region=side.capitalize(),
                        level=r["n"],
                        wall=_error(part["complex_motion_error"]),
                        velocity=_error(part["velocity_error"]),
                        traction=_error(part["traction_error"]),
                        change=_error(part["last_period_change"]),
                    )
                )
    return dict(
        checks=checks,
        comparisons=rows,
        shear=fluids,
        checks_passed=all(r["passed"] for r in checks),
    )


def markdown(summary):
    ok = sum(r["passed"] for r in summary["checks"])
    lines = [
        "# Terra verification",
        "",
        f"**{ok} of {len(summary['checks'])} numerical checks met their limits.**",
        "",
        "These checks apply to the specified meshes and time steps. They do not establish a physical flutter boundary or a structural strength limit.",
        "",
        "## Numerical checks",
        "",
        "The ring comparison uses 2 radial by 24 circumferential elements and 48 steps per period unless indicated. A normalized coupling residual of one is the acceptance limit.",
        "",
        "| Quantity | Value | Criterion | Result |",
        "| --- | ---: | ---: | --- |",
    ]
    for r in summary["checks"]:
        flag = "Met" if r["passed"] else "Missed"
        lines.append(
            f"| {r['quantity']} | {r['actual']:.6g} | {r['relation']} {r['limit']:g} | {flag} |"
        )
    lines.extend(
        [
            "",
            "## Comparisons without pass criteria",
            "",
            "Signed difference is the computed value divided by the reference, minus one. The flutter rows use the linear Theodorsen model. The cantilever, duct and optional AGARD rows use their finest grids.",
            "",
            "| Quantity | Computed | Reference | Unit | Difference | Compared with |",
            "| --- | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for r in summary["comparisons"]:
        lines.append(
            f"| {r['quantity']} | {r['computed']:.6g} | {r['reference']:.6g} | {r['unit']} | {r['relative_error']:+.3%} | {r['comparison']} |"
        )
    if summary["shear"]:
        lines.extend(
            [
                "",
                "## Harmonic shear errors",
                "",
                "Relative errors against the analytical solution are distinct from the change between the final two cycles. A small cycle change alone cannot establish spatial accuracy.",
                "",
                "| Fluid | Planes per depth | Wall motion | Velocity | Traction | Cycle change |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in summary["shear"]:
            lines.append(
                f"| {r['region']} | {r['level']} | {r['wall']:.3%} | {r['velocity']:.3%} | {r['traction']:.3%} | {r['change']:.3g} |"
            )
    return "\n".join(lines) + "\n"


def write(folder):
    """Read back the serialized comparisons so the summary and digest refer to one file."""
    path = folder / "comparisons.json"
    summary = assess(json.loads(path.read_text()))
    save_json(folder / "assessment.json", dict(summary, comparisons_sha256=sha256(path)))
    (folder / "report.md").write_text(markdown(summary), encoding="utf-8")
    return summary["checks_passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparisons", type=Path, help="comparisons.json or a saved verification report")
    a = p.parse_args()
    data = json.loads(a.comparisons.read_text())
    if "comparisons" in data:
        if data.get("execution", {}).get("status") != "complete":
            p.error("expected a completed verification report")
        data = data["comparisons"]
    summary = assess(data)
    print(markdown(summary), end="")
    return 0 if summary["checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
