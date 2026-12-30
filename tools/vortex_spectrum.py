"""Check the finite-wing pole search against the full discrete state transition.

Keep every bound circulation at two times, all the wake rows that survive the
next step, and displacement, velocity and acceleration. This is deliberately
more expensive than the time integrator. No frequency or growth guess enters.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import linalg

from terra.cli import read_case
from terra.output import save_json
from terra.study import dry_model
from terra.vortex import FiniteWing

ROOT = Path(__file__).resolve().parents[1]


def transition(wing, speed):
    """Linear one-step map [q, v, a, Γ, Γprev, wake from the previous TE back].

    Generalized loading is integrated from independent elemental circulations.
    This uses neither the reduced wake kernel nor any frequency-domain operator.
    Finite dense check for modest grids only.
    """
    if not 0 < speed < np.inf:
        raise ValueError("positive finite speed required")
    grid = wing.grid
    dt = grid.dx / speed
    r, n, b = wing.r, grid.n, grid.m * grid.n
    new = 3 * r + b
    size = new + b + (grid.steps - 1) * n
    if size > 5000:
        raise ValueError("full spectrum limited to 5000 unknowns")
    q, v, a, g, prev, tail = [
        slice(*p)
        for p in [(0, r), (r, 2 * r), (2 * r, 3 * r), (3 * r, new), (new, new + b), (new + b, size)]
    ]
    A, B = np.zeros((new, new)), np.zeros((new, size))
    # Kinematics and momentum of the solid, with pressure at the endpoint.
    h, eye = 0.5 * dt, np.eye(r)
    A[q, q] = B[q, q] = A[v, v] = B[v, v] = eye
    A[q, v] = A[v, a] = -h * eye
    B[q, v] = B[v, a] = h * eye
    A[a, q], A[a, v], A[a, a] = wing.K, wing.C, wing.M
    lift = wing.rho * grid.dy
    impulse = lift * grid.dx * wing.V.T
    bound = lift * speed * wing.front.T.copy()
    bound[:, :-n] -= lift * speed * wing.front[n:].T
    A[a, g] = bound + (1.5 / dt) * impulse
    B[a, g], B[a, prev] = (2 / dt) * impulse, (-0.5 / dt) * impulse
    # No penetration. The newest wake row comes from the current trailing edge.
    A[g, q], A[g, v] = -speed * wing.P, -wing.V
    influence = grid.influence(0, grid.m + grid.steps)
    A[g, g] = influence[:, :b]
    B[g, new - n : new] = -influence[:, b : b + n]
    B[g, tail] = -influence[:, b + n :]
    Z = np.zeros((size, size))
    # SI acceleration, angle, mass-normalized deflection and circulation
    # coexist here. Equilibrate the equations and unknowns before the
    # dense solve, then return the map in the original state coordinates.
    row = np.max(np.abs(A), axis=1, keepdims=True)
    scaled = A / row
    col = np.max(np.abs(scaled), axis=0)[:, None]
    Z[:new] = linalg.solve(scaled / col.T, B / row) / col
    residual = np.abs(A @ Z[:new] - B)
    weight = np.abs(A) @ np.abs(Z[:new]) + np.abs(B)
    if np.max(residual) > 1.0e-11 * np.max(weight):
        raise ArithmeticError("inaccurate discrete state transition")
    Z[prev, g] = np.eye(b)
    if grid.steps > 1:
        Z[new + b : new + b + n, new - n : new] = np.eye(n)
        np.fill_diagonal(Z[new + b + n :, new + b :], 1)
    return Z


def spectrum(wing, speed):
    Z = transition(wing, speed)
    mu = linalg.eigvals(Z, overwrite_a=True)
    if not np.isfinite(mu).all():
        raise ArithmeticError("nonfinite eigenvalue")
    dt = wing.grid.dx / speed
    keep = mu[(mu.imag >= 0.0) & (abs(mu) > 1.0e-8)]
    s = np.log(keep) / dt
    leading = s[np.argsort(-s.real)[:5]]
    return dict(
        speed_m_s=speed,
        states=len(mu),
        unstable_multipliers=int(np.sum(abs(mu) > np.exp(1.0e-6 * dt))),
        leading=[dict(growth_per_s=p.real, omega_rad_s=p.imag) for p in leading],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    models = [
        (
            FiniteWing.goland(6, 18),
            [155.0]
            if args.pilot
            else [40.0, 75.0, 110.0, 140.0, 155.0, 165.0, 169.0, 175.0, 176.0, 180.0, 200.0],
        )
    ]
    if not args.pilot:
        _, modes, _, _, y, _, _ = dry_model(read_case(ROOT / "cases/wing-springs.json"))
        models.append(
            (
                FiniteWing.from_sections(modes, y, 8, 16, 20),
                [3.0, 5.0, 7.5, 9.0, 10.0, 11.0, 11.17, 11.18, 11.35, 12.0],
            )
        )
    data = {}
    for i, (wing, speeds) in enumerate(models):
        name = ["goland", "finite-spring"][i]
        data[name] = []
        for speed in speeds:
            row = spectrum(wing, speed)
            data[name].append(row)
            print(
                name,
                speed,
                row["states"],
                row["unstable_multipliers"],
                row["leading"][0],
                flush=True,
            )
    save_json(args.out, data)


if __name__ == "__main__":
    main()
