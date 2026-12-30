"""Compare partitioned 3-D pressure coupling with one monolithic sparse solve.

This check excludes exterior flow. Both cases use a wing with two separate
sealed volumes, initially pressurized at +100 Pa and −50 Pa. The reference
reuses the spatial matrices and builds its own time update with one
displacement increment and two pressure increments as unknowns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from terra.coupling import Controls, Coupled
from terra.output import save_json
from terra.pockets import force, regions
from terra.solid import Newmark
from terra.wing import WingCase, build_wing


def inputs():
    case = json.loads(
        (Path(__file__).resolve().parents[1] / "cases" / "wing-small.json").read_text()
    )
    case.pop("kind")
    return dict(
        case,
        wall="sharp",
        displaced_mass=False,
        modes=0,
        shape=[6, 6, 4],
        threads=1,
        pockets=[
            dict(
                name="front",
                cells=[[1, 1, 1], [3, 5, 3]],
                rho_kg_m3=1.2,
                sound_m_s=343,
                initial_Pa=100,
            ),
            dict(
                name="aft",
                cells=[[4, 2, 1], [5, 4, 3]],
                rho_kg_m3=1.8,
                sound_m_s=250,
                initial_Pa=-50,
            ),
        ],
    )


class Reference:
    def __init__(self, solid, fluids, dt, beta):
        self.dt = dt
        self.free = solid.free
        self.M, self.K = [a[self.free][:, self.free] for a in (solid.M, solid.K)]
        self.x = np.zeros(len(self.free))
        self.v = self.x.copy()
        self.p = np.concatenate([r.flow.pressure for r in fluids])
        self.psi = np.zeros_like(self.p)
        self.faces = sparse.vstack(
            [
                (r.flow.B @ sparse.kron(r.surface.H, sparse.eye(3), format="csr"))[:, self.free]
                for r in fluids
            ],
            format="csr",
        )
        self.Ac = sparse.block_diag([r.flow.M / r.flow.bulk for r in fluids], format="csr")
        self.L = sparse.block_diag([r.flow.K for r in fluids], format="csr")
        self.rho = np.concatenate([np.full(len(r.flow.points), r.flow.rho) for r in fluids])
        coupled = sparse.bmat(
            [
                [4 * self.M / dt**2 + (1 + 2 * beta / dt) * self.K, -self.faces.T],
                [self.faces, self.Ac + (dt / 2) ** 2 * (self.L @ sparse.diags(1 / self.rho))],
            ],
            format="csc",
        )
        # The blocks are measured in N/m and m³/Pa. Normalize the diagonal
        # before pivoting and verify the residual of the scaled equations.
        self.scale = 1.0 / np.sqrt(coupled.diagonal())
        scaling = sparse.diags(self.scale)
        self.system = (scaling @ coupled @ scaling).tocsc()
        self.solve = splu(self.system).solve
        self.residual = 0.0

    def step(self):
        # Trapezoidal momentum balance, v1=2*dx/dt-v0. The attachment does
        # no work. A constant shift of potential has no physical effect.
        dt = self.dt
        load = self.faces.T @ self.p
        rhs = np.r_[
            2 * (load - self.K @ self.x) + 4 / dt * (self.M @ self.v),
            dt * (self.L @ (self.psi - 0.5 * dt * self.p / self.rho)),
        ]
        rhs *= self.scale
        y = self.solve(rhs)
        self.residual = max(
            self.residual, float(np.linalg.norm(self.system @ y - rhs) / np.linalg.norm(rhs))
        )
        delta = self.scale * y
        dx, dp = np.split(delta, [len(self.free)])
        self.x += dx
        self.v = 2 * dx / dt - self.v
        self.psi -= (dt / self.rho) * (self.p + dp / 2)
        self.p += dp


def check(steps=20):
    if steps < 1:
        raise ValueError("use at least one coupled step")
    c = WingCase(**inputs())
    mesh, _, solid = build_wing(c)
    inner = regions(c, mesh)
    beta = 6e-5
    d = Newmark(solid, c.dt, beta=beta)
    f0 = sum(force(r) for r in inner)
    initial = d.initial(force=f0)
    options = Controls(rtol=1e-10, force_atol=1e-16, velocity_atol=1e-13, displacement_atol=1e-17)
    system = Coupled(d, initial, inner, controls=options, predictor_force=f0)
    ref = Reference(solid, inner, c.dt, beta)
    e0 = sum(r.flow.energy() for r in inner)
    losses = 0.0
    errors = {"u": [], "v": [], "p": []}
    trace = []
    for i in range(1, steps + 1):
        ref.step()
        start = system.state
        result = system.advance()
        s = result.state
        pressure = np.concatenate([r.flow.pressure for r in inner])
        for k, a, b in (
            ("u", s.u.ravel()[solid.free], ref.x),
            ("v", s.v.ravel()[solid.free], ref.v),
            ("p", pressure, ref.p),
        ):
            errors[k].append([float(np.sum((a - b) ** 2)), float(b @ b)])
        v = (s.v + start.v).ravel() / 2
        losses += c.dt * beta * (v @ (solid.K @ v))
        joint = sum(d.energy(s)) + sum(r.flow.energy() for r in inner) + losses
        trace.append(
            dict(
                step=i,
                time_s=i * c.dt,
                iterations=len(result.history),
                ratio=result.history[-1]["ratio"],
                relative_energy_error=(joint - e0) / e0,
                peak_motion_m=float(np.max(np.linalg.norm(s.u, axis=1))),
                mass_error_m3=max(abs(r.flow.balance["mass_defect_m3"]) for r in inner),
                **{r.name + "_mean_Pa": r.flow.mean_pressure for r in inner},
            )
        )
    rel = {
        k: float(np.sqrt(a / b)) for k, data in errors.items() for a, b in [np.sum(data, axis=0)]
    }
    return dict(
        step_s=c.dt,
        steps=steps,
        beta_s=beta,
        free_dofs=len(solid.free),
        input=inputs(),
        pressure_dofs=len(ref.p),
        max_scaled_reference_residual=ref.residual,
        initial_energy_J=e0,
        relative_l2=rel,
        max_relative_energy_error=max(abs(r["relative_energy_error"]) for r in trace),
        max_mass_error_m3=max(r["mass_error_m3"] for r in trace),
        trace=trace,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new report file")
    report = check(args.steps)
    save_json(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("trace", "input")}))


if __name__ == "__main__":
    main()
