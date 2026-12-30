"""Measure one-way elastic response to the *complete* history of fixed-wall loads.

The production two-way simulation still uses the ordinary wing case.
Use this separate experiment to isolate the effect of movement feedback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.cli import read_case
from terra.fixed import run_fixed
from terra.layup import clamped_wing, material_summary, physical_density
from terra.output import Run, save_json, sha256
from terra.wing import WingCase, _markers


def control(case):
    """Remove structural inputs only. No dynamic geometry or fluid-filled cut."""
    cfg = dict(case)
    if cfg.pop("kind", None) != "wing":
        raise ValueError("supply a moving wing input")
    c = WingCase(**cfg)
    if (
        c.mount
        or c.pockets
        or c.mechanics != "linear"
        or not c.modes
        or c.section_only
        or c.enrich
        or c.root_pulse
        or c.outer_time_scheme != "endpoint"
    ):
        raise ValueError("use a clamped, linear, modal, exterior-only wing with endpoint loads")
    for k in (
        "material",
        "modes",
        "zeta_first",
        "displaced_mass",
        "checkpoint_every",
        "controls",
        "link_retry",
        "track_extrema",
        "enhanced_strain",
        "mechanics",
        "enrich",
    ):
        cfg.pop(k, None)
    return c, dict(kind="rigid-wing", **cfg)


def integrate(force, dt, frequency, beta, mass=1.0):
    """Newmark average acceleration in a dry mass-normalized basis, from rest.

    mass scales only the modal inertia. Beta multiplies the *dry* stiffness.
    Force samples are ordered from step 1, with zero initial load.
    """
    force, frequency = np.asarray(force, dtype=float), np.asarray(frequency, dtype=float)
    if (
        force.ndim != 2
        or not len(force)
        or force.shape[1] == 0
        or frequency.shape != (force.shape[1],)
        or not np.isfinite(force).all()
        or not np.isfinite(frequency).all()
        or np.any(frequency <= 0)
        or not np.isfinite([dt, beta, mass]).all()
        or min(dt, mass) <= 0
        or beta < 0
    ):
        raise ValueError("invalid modal history or parameters")
    k = (2 * np.pi * frequency) ** 2
    damping = beta * k
    half = 0.5 * dt
    diagonal = mass + half * damping + half**2 * k
    q = np.zeros((len(force) + 1, len(k)))
    v = np.zeros_like(q)
    f0 = np.zeros_like(k)
    for i, f in enumerate(force):
        # Eliminate acceleration using the mean of two endpoint equilibria.
        dv = (half * (f0 + f) - dt * (k * q[i] + (damping + half * k) * v[i])) / diagonal
        v[i + 1] = v[i] + dv
        q[i + 1] = q[i] + dt * (v[i] + 0.5 * dv)
        f0 = f
    avg = 0.5 * (force + np.vstack([np.zeros_like(k), force[:-1]]))
    work = avg * np.diff(q, axis=0)
    loss = dt * damping * (0.5 * (v[1:] + v[:-1])) ** 2
    elastic = 0.5 * k * q[1:] ** 2
    kinetic = 0.5 * mass * v[1:] ** 2
    residual = elastic + kinetic - np.cumsum(work - loss, axis=0)
    scale = max(float(np.max(kinetic + elastic)), float(np.abs(work).sum()), 1e-25)
    if not np.isfinite(residual).all() or np.max(abs(residual)) > 1e-9 * scale:
        raise ValueError("one-way modal work balance failed")
    return dict(
        coordinates=q[1:],
        rates=v[1:],
        work_J=work,
        loss_J=loss,
        kinetic_J=kinetic,
        elastic_J=elastic,
        energy_residual_J=residual,
    )


class Receiver:
    """Project all the nodal forces, including the distributed aerodynamic moment."""

    def __init__(self, c):
        self.case = c
        mesh = c.structural_geometry
        self.solid = clamped_wing(c, mesh)
        self.hz, self.phi = self.solid.modes(c.modes)
        self.beta = c.zeta_first / (np.pi * self.hz[0])
        tips = _markers(c, mesh)
        self.transfer = np.asarray([tips(u) for u in self.phi])
        self.force = np.empty((c.steps, c.modes))
        self.count = 0

    def observe(self, step, force):
        if step != self.count + 1 or step > self.case.steps:
            raise ValueError("expected exactly one load at each accepted endpoint")
        if force.shape != self.solid.points.shape or not np.isfinite(force).all():
            raise ValueError("invalid nodal force")
        self.force[step - 1] = np.einsum("ijk,jk->i", self.phi, force)
        self.count = step

    def response(self, mass=1.0):
        if self.count != self.case.steps:
            raise ValueError("need all physical endpoints")
        data = integrate(self.force, self.case.dt, self.hz, self.beta, mass)
        tip, twist = (data["coordinates"] @ self.transfer).T
        return dict(**data, tip_z_m=tip, twist_deg=twist)

    def save(self, path):
        arrays = dict(modal_load=self.force, tip_map=self.transfer, modes=self.phi, dry_hz=self.hz)
        masses = {"dry": 1.0}
        rho = physical_density(self.solid)
        if self.case.displaced_mass and np.ptp(rho) == 0:
            masses["effective"] = 1 - self.case.rho_kg_m3 / rho[0]
        for label, mass in masses.items():
            arrays.update({label + "_" + k: v for k, v in self.response(mass).items()})
        np.savez_compressed(path / "response.npz", **arrays)
        return dict(
            dry_mass_kg=self.solid.mass,
            modal_mass_ratio=masses,
            damping_beta_s=self.beta,
            material=material_summary(self.solid),
            dry_hz=self.hz,
            dt_s=self.case.dt,
            response_sha256=sha256(path / "response.npz"),
        )


def run(case, dest):
    c, fixed = control(case)
    params = {k: v for k, v in fixed.items() if k != "kind"}
    with Run(dest, fixed) as output:
        save_json(output.path / "receiver.json", case)
        receiver = Receiver(c)
        summary = run_fixed(params, output, observe_load=receiver.observe)
        output.metadata["one_way"] = receiver.save(output.path)
        output.metadata["one_way"]["tool_sha256"] = sha256(Path(__file__))
        save_json(output.path / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path, help="clamped moving-wing JSON, as used for the two-way case")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(read_case(args.case), args.out)
    print(json.loads((args.out / "metadata.json").read_text())["one_way"]["response_sha256"])


if __name__ == "__main__":
    main()
