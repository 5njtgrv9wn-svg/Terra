"""Compare the same physical cuts clamped and on the original two springs.

Use an explicit ballast reference, a dry FE basis, independent strip and
finite-wing aerodynamics, and a small uneliminated wake spectrum. The linear
models cannot certify flutter of the viscous or separated flow.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from terra.cli import read_case
from terra.output import save_json, sha256
from terra.response import envelope
from terra.study import dry_model, screen
from terra.vortex import FiniteWing
from terra.wing_cut import validate_topology
from tools.vortex_spectrum import spectrum
from tools.vortex_study import sample

ROOT = Path(__file__).resolve().parents[1]
GRIDS = ((4, 8, 15), (8, 16, 20), (12, 24, 30), (18, 36, 30))
STANDARD = GRIDS[1]
LABELS = ("Full", "Harmonic", "Stress")


def verify_designs(harmonic, stress):
    """Demand separate, watertight cuts of the same mass and check seed order."""
    retained = []
    for folder in (harmonic, stress):
        with np.load(folder / "binary.npz", allow_pickle=False) as z:
            validate_topology(z["cells"])
            retained.append(np.sort(z["cell_ids"]))
    second = json.loads((stress / "metadata.json").read_text())
    if second.get("seed_binary_sha256") != sha256(harmonic / "binary.npz"):
        raise ValueError("the stress design was not made from this harmonic cut")
    if np.array_equal(*retained):
        raise ValueError("the two designs retained the same cells")


def release(model, pole, *, duration=1.2):
    """Fit the late pitch signal without passing the eigenvalue to the fit."""
    d = model.release(pole.speed_m_s, duration, 0.005)
    t = d["time_s"]
    pitch = np.rad2deg(d["tip_pitch_rad"])
    late = t >= t[-1] / 2
    fit = envelope(t[late], pitch[late])
    if fit is None or fit["at_bound"]:
        raise ArithmeticError("no identifiable late pitch mode")
    peak_energy = max(d["kinetic_J"] + d["elastic_J"])
    take = np.unique(np.linspace(0, len(t) - 1, min(len(t), 401), dtype=int))
    return dict(
        pole=asdict(pole),
        late=fit,
        time_s=t[take],
        pitch_deg=pitch[take],
        saved_steps=take,
        steps=len(t) - 1,
        peak_energy_J=peak_energy,
        max_relative_energy_error=max(abs(d["energy_error_J"])) / peak_energy,
        max_scaled_residual=max(d["equilibrium_error"]),
    )


def check_mode(wing, reference):
    """Independent state-space check of a local root on a modest grid."""
    result = []
    for f in [0.99, 1.0, 1.01]:
        speed = f * reference["speed_m_s"]
        p = wing.pole(speed, reference["omega_rad_s"])
        direct = spectrum(wing, speed)
        modes = direct["leading"]
        error = min(
            np.hypot(z["growth_per_s"] - p.growth_per_s, z["omega_rad_s"] - p.omega_rad_s)
            for z in modes
        )
        result.append(dict(**direct, nearest_pole_error_per_s=error, pole=asdict(p)))
    return result


def analyze(cfg, design, grids, detailed=False):
    """One specimen, one set of springs and one retained modal count."""
    clamp = dict(cfg, mount=None)
    support = screen(cfg, 1, 27, 85, design=design)
    fixed = screen(clamp, 1, 120, 239, design=design)
    _, mounted, _, _, y, _, _ = dry_model(cfg, design=design)
    _, clamped, _, solid_mass, positions, _, _ = dry_model(clamp, design=design)
    if not np.array_equal(y, positions):
        raise ValueError("different span stations")
    if not np.isclose(
        solid_mass + support["ballast_kg"], support["dry_mass_kg"], rtol=1e-10, atol=1e-15
    ):
        raise ValueError("support and solid mass disagree")
    data = dict(
        modes=cfg["modes"],
        solid_mass_kg=solid_mass,
        mounted=support,
        clamped=fixed,
        finite_wing=[],
    )
    for grid in grids:
        f = FiniteWing.from_sections(mounted, y, *grid)
        bare = FiniteWing.from_sections(clamped, y, *grid)
        pole = sample(f, 11.0, 65.0)
        pole["clamped_divergence_m_s"] = bare.divergence()
        data["finite_wing"].append(pole)
        if detailed and grid == GRIDS[0]:
            data["full_spectrum"] = check_mode(f, pole)
            divergence = pole["clamped_divergence_m_s"]
            if divergence is not None:
                data["clamped_spectrum"] = [
                    spectrum(bare, u * divergence) for u in (0.25, 0.50, 0.75, 0.99, 1.01)
                ]
        if detailed and grid == STANDARD:
            data["releases"] = [
                release(f, f.pole(pole["speed_m_s"] * fac, pole["omega_rad_s"]))
                for fac in [0.98, 1.0, 1.02]
            ]
    return data


def study(harmonic, stress, *, pilot=False):
    verify_designs(harmonic, stress)
    cfg = read_case(ROOT / "cases" / "wing-springs-cut.json")
    if cfg["mount"]["mass_reference"] != "uncut":
        raise ValueError("expect the uncut assembly calibration")
    runs = {}
    for label, design in zip(LABELS, [None, harmonic, stress]):
        main = analyze(cfg, design, GRIDS[:2] if pilot else GRIDS, True)
        runs[label] = main
        if pilot:
            continue
        main["basis_controls"] = [
            analyze(dict(cfg, modes=k), design, [STANDARD]) for k in [6, 20, 32]
        ]
        if design is not None:
            tuned = dict(cfg, mount=dict(cfg["mount"], mass_reference="current"))
            main["changed_fixture"] = analyze(tuned, design, [STANDARD])
    a, b = runs["Harmonic"], runs["Stress"]
    if not np.isclose(a["solid_mass_kg"], b["solid_mass_kg"], rtol=1.0e-9, atol=1e-14):
        raise ValueError("expect mass-matched physical cuts")
    for key in [
        "plunge_stiffness_N_m",
        "pitch_stiffness_Nm_rad",
        "plunge_damping_Ns_m",
        "pitch_damping_Nms_rad",
    ]:
        if np.ptp([r["mounted"]["rig"][key] for r in runs.values()]) > 1e-12:
            raise ValueError("rig changed")
    if np.ptp([r["mounted"]["ballast_kg"] for r in runs.values()]) > 1e-12:
        raise ValueError("fixture mass changed")
    return dict(wing=cfg, pilot=pilot, designs=runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harmonic", type=Path)
    p.add_argument("--stress", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--study", type=Path)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    if args.study:
        if args.pilot or args.harmonic or args.stress:
            p.error("choose a study archive or new analysis")
        results = json.loads(args.study.read_text())
    else:
        if not (args.harmonic and args.stress):
            p.error("supply both physical designs")
        results = study(args.harmonic, args.stress, pilot=args.pilot)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "stability.json", results)
    if args.plot:
        from tools.design_stability_plot import render

        render(results, args.out / "stability.png")


if __name__ == "__main__":
    main()
