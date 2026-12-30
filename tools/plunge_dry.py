"""Verify the prescribed-base plate and estimate water inertia independently."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

from terra.output import save_json
from terra.plunge import Plunge
from terra.plunge_added import estimate_water
from terra.plunge_plate import PlungeDynamics, Ritz, Specimen


def strip(p, rho, pressure):
    """Normal dead load on an inextensible beam with hanging weight.

    The linear and finite-angle models have the same EI, net weight and
    clamp. This probes geometric nonlinearity alone in pure span bending.
    """
    L = p.free_m
    y = np.linspace(0, L, 101)
    out = {}
    for name, exact in (("linear", False), ("rotated", True)):

        def ode(y, v, exact=exact):
            s, c = (np.sin(v[0]), np.cos(v[0])) if exact else (v[0], np.ones_like(v[0]))
            k = p.chord_m / p.EI_Nm2 * (p.tension(y + p.grip_m, rho) * s - pressure * (L - y) * c)
            return np.vstack((v[1], k, s, c))

        sol = solve_bvp(
            ode,
            lambda a, b: np.array([a[0], b[1], a[2], a[3]]),
            y,
            np.zeros((4, len(y))),
            tol=1.0e-9,
        )
        if not sol.success:
            raise ArithmeticError("strip rotation equilibrium failed")
        angle, _, tip, end = sol.y[:, -1]
        out[name] = dict(tip_m=tip, rotation_deg=np.degrees(angle), span_loss_m=L - end)
    out.update(
        pressure_Pa=pressure,
        relative_difference=out["rotated"]["tip_m"] / out["linear"]["tip_m"] - 1,
    )
    return out


def check_strip():
    """No Poisson coupling, no gravity. Use the complete Ritz space."""
    p = Specimen(poisson=0, gravity_m_s2=0)
    r = Ritz(p)
    area = p.span_m * p.chord_m
    pressure = 1.0
    f = pressure / (p.density_kg_m3 * p.thickness_m * p.normal[2]) * r.base_mass
    u = np.linalg.solve(r.stiffness, f)
    tip = float((r.basis([p.chord_m / 2], [p.span_m]) @ u)[0])
    exact = pressure * p.chord_m * p.span_m**4 / (8 * p.EI_Nm2)
    beam = 1.875104068711961**2 / (2 * np.pi) * np.sqrt(p.EI_Nm2 / (p.mass_kg * p.span_m**3))
    return dict(
        pressure_Pa=pressure,
        resultant_N=pressure * area,
        tip_m=tip,
        beam_tip_m=exact,
        relative_static=tip / exact - 1,
        plate_Hz=r.Hz[0],
        euler_bernoulli_Hz=beam,
        relative_rotary=r.Hz[0] / beam - 1,
    )


def check_square():
    """Symmetric and torsional modes of Leissa's cantilever, NASA SP-160."""
    p = Specimen(span_m=0.1, thickness_m=0.0001, poisson=0.3, gravity_m_s2=0)
    r = Ritz(p, order=(11, 14), rho=0)
    reference = np.array([3.472, 8.55, 21.29, 27.2, 31.1])
    scale = p.span_m**2 * np.sqrt(p.density_kg_m3 * p.thickness_m / p.rigidity_Nm)
    parameter = np.sqrt(r.omega2[: len(reference)]) * scale
    x = np.linspace(0, p.chord_m, 11)
    edge = r.shapes(x, np.full_like(x, p.span_m), len(reference))
    parity = (edge * edge[::-1]).sum(axis=0) / (edge**2).sum(axis=0)
    return dict(
        source="NASA SP-160, Tables 4.51 and 4.52, square cantilever",
        specimen=asdict(p),
        order=r.order,
        reference=reference,
        parameter=parameter,
        relative_error=parameter / reference - 1,
        free_edge_parity=parity,
    )


def base_balance(c):
    """Pulse in vacuum. Compare physical work and prescribed-base quadrature."""
    model = PlungeDynamics(
        Ritz(c.plate, c.order, rho=0), c.dt, c.motion, cells=(4, 6), modes=c.modes
    )
    state = model.initial()
    force = np.zeros_like(model.points)
    peak = error = corrected = work = quadrature = 0.0
    for _ in range(c.steps_per_chord):
        old = state
        state = model.trial(old, force)
        energy = sum(model.energy(state))
        ledger = model.balance(old, state)
        work += ledger["root_work_J"]
        quadrature += ledger["base_quadrature_J"]
        peak = max(peak, energy)
        error = max(error, abs(energy - work))
        corrected = max(corrected, abs(energy - work - quadrature))
    return dict(
        steps=c.steps_per_chord,
        dt_s=c.dt,
        root_work_J=work,
        peak_energy_J=peak,
        physical_max_relative=error / peak,
        corrected_max_relative=corrected / peak,
    )


def holder_case():
    """Apply the 6 mm dimension of Fig. 2c to b, retaining the whole planform S."""
    case = Plunge(cells_per_chord=16, specimen=dict(grip_m=0.006))
    p = case.plate
    q = p.EI_Nm2 / (3.4 * p.chord_m * p.span_m * p.free_m**2)
    return replace(case, reference_speed_m_s=float(np.sqrt(2 * q / case.rho_kg_m3)))


def survey():
    c = Plunge()
    p = c.plate
    r = Ritz(p, c.order, c.rho_kg_m3)
    report = dict(
        specimen=asdict(p),
        reference_speed_m_s=c.reference_speed_m_s,
        reference_nu_m2_s=c.flow_options["nu"],
        reference_Re=c.reynolds,
        stiffness_parameter=p.EI_Nm2 / (c.lift_unit_N * p.span_m**2),
        reference_force_N=c.lift_unit_N,
        mass_kg=p.mass_kg,
        EI_Nm2=p.EI_Nm2,
        strip=check_strip(),
        square=check_square(),
        dry_hanging_Hz=Ritz(p, c.order, rho=0).Hz[:4],
        order_study=[],
        panel_study=[],
        mode_study=[],
        sensitivities={},
        work=[base_balance(replace(c, steps_per_chord=n)) for n in [360, 720, 1440]],
        strip_rotations=[
            strip(p, c.rho_kg_m3, c.lift_unit_N / (p.chord_m * p.span_m) * a) for a in [1.0, 2.0]
        ],
    )
    for order in [(3, 4), (5, 6), (5, 8), (7, 10), (9, 12), (11, 14)]:
        rr = Ritz(p, order)
        report["order_study"].append(dict(order=order, preloaded_Hz=rr.Hz[:4]))
    for n in [8, 12, 16, 24, 32, 40]:
        report["panel_study"].append(estimate_water(r, c.reference_speed_m_s, n, modes=c.modes))
    for modes in [1, 2, 4, 8, 12, 20, 40]:
        report["mode_study"].append(estimate_water(r, c.reference_speed_m_s, 24, modes=modes))
    fixed = holder_case()
    held = Ritz(fixed.plate, fixed.order, fixed.rho_kg_m3)
    report["holder"] = dict(
        grip_m=fixed.plate.grip_m,
        free_m=fixed.plate.free_m,
        reference_speed_m_s=fixed.reference_speed_m_s,
        reference_nu_m2_s=fixed.flow_options["nu"],
        stiffness_parameter=fixed.plate.EI_Nm2 / (fixed.lift_unit_N * fixed.plate.free_m**2),
        drive_Hz=fixed.Sr_c / fixed.transit_s,
        panel_study=[
            estimate_water(held, fixed.reference_speed_m_s, n, modes=fixed.modes) for n in [24, 40]
        ],
        reflected=estimate_water(held, fixed.reference_speed_m_s, 24, modes=fixed.modes, mirror=1),
    )
    # Deliberate stress tests of uncertain assumptions, not confidence intervals.
    spring = 30 * p.EI_Nm2 / p.span_m
    for name, kwargs, image in [
        ("nominal", {}, 0),
        ("weight_off", dict(gravity_m_s2=0), 0),
        ("tension_poisson", dict(poisson=0.36), 0),
        ("density_2220", dict(density_kg_m3=2220), 0),
        ("rigid_root_plane", {}, 1),
        ("zero_potential_root_plane", {}, -1),
        ("grip_6mm", dict(grip_m=fixed.plate.grip_m), 0),
        ("grip_10mm", dict(grip_m=0.01), 0),
        ("finite_root_spring", dict(root_spring_Nm_rad=spring), 0),
        ("softer_sheet", dict(young_Pa=0.9 * p.young_Pa), 0),
        ("stiffer_sheet", dict(young_Pa=1.1 * p.young_Pa), 0),
        (
            "compliant_support_and_sheet",
            dict(young_Pa=0.9 * p.young_Pa, root_spring_Nm_rad=spring),
            1,
        ),
        ("shorter_stiffer_sheet", dict(young_Pa=1.1 * p.young_Pa, grip_m=0.01), -1),
    ]:
        m = Ritz(replace(p, **kwargs), c.order)
        result = estimate_water(m, c.reference_speed_m_s, 24, modes=c.modes, mirror=image)
        result["change"] = kwargs
        report["sensitivities"][name] = result
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = survey()
    save_json(args.out, report)
    for name, row in report["sensitivities"].items():
        print(f"{name:36s} {row['dry_first_Hz']:7.3f} Hz     water Sr_c={row['water_Sr'][0]:.4f}")


if __name__ == "__main__":
    main()
