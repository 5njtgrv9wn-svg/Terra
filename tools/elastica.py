"""Independent inextensible elastica reference for the dry bending example.

The deflected tip (x,z) is compared to the mean of the loaded face. Supply a
JSON output path to preserve results. The reference is 1-D, the FE bar 3-D.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

from terra.cli import read_case
from terra.finite import Finite
from terra.materials import get_material
from terra.output import save_json
from terra.statics import _analytic_model, _patch_loads


def beam(length, inertia, modulus, tip_force):
    q = tip_force * length**2 / (modulus * inertia)

    def ode(_, v):
        theta, dtheta, _, _ = v
        return np.stack((dtheta, -q * np.cos(theta), np.cos(theta), -np.sin(theta)))

    def bc(left, right):
        return np.array([left[0], right[1], left[2], left[3]])

    s = np.linspace(0.0, 1.0, 20)
    trial = np.vstack([q * s * (1.0 - 0.5 * s), q * (1.0 - s), s, np.zeros_like(s)])
    result = solve_bvp(ode, bc, s, trial, tol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    theta, _, x, z = result.sol(1.0)
    return dict(
        tip_m=length * np.array([x - 1.0, 0.0, z]),
        angle_rad=theta,
        max_residual=float(np.max(result.rms_residuals)),
        linear_tip_z_m=-length * q / 3,
    )


def study():
    c = read_case(Path(__file__).resolve().parents[1] / "cases/bending.json")
    Lx, width, h = c["geometry"]["size"]
    m = get_material(c["material"])
    ref = beam(Lx, width * h**3 / 12, m.E, -c["loads"][0]["force_N"][2])
    rows = []
    for shape in [(50, 2, 2), (100, 2, 4), (200, 3, 6)]:
        mesh, solid = _analytic_model(dict(c["geometry"], shape=shape), m.id, c["supports"])
        f = _patch_loads(mesh, c["loads"])
        model = Finite(solid)
        u = model.static(f, steps=c["load_steps"])
        tip = mesh.surface("x+")
        motion = (tip.area @ (tip.H @ u)) / tip.area.sum()
        g = model.gauss(u)
        rows.append(
            dict(
                shape=shape,
                tip_m=motion,
                tip_z_error=motion[2] / ref["tip_m"][2] - 1,
                tip_x_error=motion[0] / ref["tip_m"][0] - 1,
                min_jacobian=np.linalg.det(g.F).min(),
                peak_abs_green_strain=np.max(np.abs(g.E)),
                free_residual_N=np.linalg.norm((model.internal(u) - f).ravel()[solid.free]),
            )
        )
    return dict(elastica=ref, meshes=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    path = p.parse_args().out
    if path.exists():
        p.error("use a new output file")
    save_json(path, study())
    print(json.dumps(json.loads(path.read_text()), indent=2))
