"""Independent dry blade checks. Run with python -m tools.blade_dry [--solid]."""

import argparse
import json

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh

from terra.blade_beam import (
    BUOYANCY,
    DENSITY,
    LENGTH,
    MASS,
    POISSON,
    REFERENCE_FORCE,
    SECOND_MOMENT,
    THICKNESS,
    WIDTH,
    YOUNG,
    BladeDynamics,
)
from terra.finite import Finite
from terra.materials import Material
from terra.mesh import block
from terra.output import _json
from terra.solid import Solid


def elastica(EI):
    """Integrate the continuum angle equation with no Ritz projection."""
    scale = REFERENCE_FORCE * LENGTH**2 / EI

    def ode(s, y):
        angle, derivative, _, _ = y
        return np.vstack(
            (derivative, -scale * (1 - s) * np.cos(angle), np.sin(angle), np.cos(angle))
        )

    def ends(left, right):
        return np.array([left[0], right[1], left[2], left[3]])

    s = np.linspace(0, 1, 51)
    bvp = solve_bvp(ode, ends, s, np.zeros((4, len(s))), tol=1e-10, max_nodes=5000)
    if not bvp.success:
        raise RuntimeError(bvp.message)
    angle, _, x, z = bvp.sol(1)
    return dict(
        tip_x_m=LENGTH * x,
        tip_z_m=LENGTH * (z - 1),
        tip_rad=angle,
        root_Nm=bvp.sol(0)[1] * EI / LENGTH,
    )


def uniform(dyn):
    """Load in the fixed +x direction, normalized to one unit of reference drag."""
    f = np.zeros_like(dyn.solid.points)
    f[:, 0] = dyn.body_force(True)[:, 2] * (REFERENCE_FORCE / BUOYANCY)
    return f


def projected(order, segments=40, bending="beam"):
    d = BladeDynamics(0.001, order=order, segments=segments, bending=bending)
    f = uniform(d)
    state = d.equilibrium(f)
    tip = state.u[d.solid.nodes("z+")].mean(axis=0)
    curvature, energies = d.fields(state.q)
    return dict(
        bending=bending,
        order=order,
        segments=segments,
        tip_x_m=tip[0],
        tip_z_m=tip[2],
        tip_rad=state.q[0],
        root_Nm=d.EI * curvature[0],
        frequency_Hz=d.frequencies_Hz[:3],
        elastic_J=energies.sum(),
    )


def free_quarter(steps):
    """Small free release. The linear first-mode angle vanishes at a quarter period."""
    base = BladeDynamics(0.001)
    period = 1.0 / base.frequencies_Hz[0]
    dyn = BladeDynamics(period / steps)
    _, shapes = eigh(dyn._K, dyn._M0)
    q = shapes[:, 0]
    amplitude = 1.0e-4
    state = dyn.initial(q=amplitude * q / q[0])
    first = sum(dyn.energy(state))
    force = np.zeros_like(state.u)
    for _ in range(steps // 4):
        state = dyn.trial(state, force)
    return dict(
        steps_per_period=steps,
        angle_fraction=state.q[0] / amplitude,
        relative_energy_error=sum(dyn.energy(state)) / first - 1.0,
    )


def brick(shape):
    """Independent compatible 3-D StVK solve under a uniform body force."""
    size = np.array([THICKNESS, WIDTH, LENGTH])
    mesh = block(size, shape, origin=-size / 2)
    material = Material.isotropic(E=YOUNG, nu=POISSON, density=DENSITY)
    solid = Solid(mesh.points, mesh.cells, material, mesh.nodes("z-"), enhanced=False)
    accel = np.zeros_like(mesh.points)
    accel[:, 0] = REFERENCE_FORCE / MASS
    force = (solid.M @ accel.ravel()).reshape(-1, 3)

    # Start from the plane-section displacement to save continuation steps.
    # Equilibrium itself is solved over all free nodal degrees of freedom.
    d = BladeDynamics(0.001, segments=shape[2])
    faces = d.equilibrium(uniform(d)).u.reshape(2, 2, -1, 3)[:, 0]
    x = np.linspace(0, 1, shape[0] + 1)[:, None, None, None]
    guess = (1 - x) * faces[0] + x * faces[1]
    u0 = np.broadcast_to(guess, (*mesh.indices.shape, 3)).reshape(-1, 3)
    model = Finite(solid)
    u = model.static(force, initial=u0, max_iter=60)
    residual = (model.internal(u) - force).ravel()[solid.free]
    # Average the centre nodes on odd through-thickness counts.
    centre = mesh.indices[shape[0] // 2 : (shape[0] + 1) // 2 + 1, shape[1] // 2, -1]
    tip = u[centre].mean(axis=0)
    return dict(
        shape=shape,
        mass_kg=solid.mass,
        tip_x_m=tip[0],
        tip_z_m=tip[2],
        frequency_Hz=solid.modes(1)[0][0],
        elastic_J=model.energy(u),
        relative_residual=float(np.linalg.norm(residual) / np.linalg.norm(force)),
    )


def study(solid=False):
    EI = YOUNG * SECOND_MOMENT
    result = dict(
        uniform_total_N=REFERENCE_FORCE,
        Euler_Bernoulli_Hz=1.875104068711961**2 / (2 * np.pi) * np.sqrt(EI / (MASS * LENGTH**3)),
        elastica=elastica(EI),
        free_quarter=[free_quarter(n) for n in (32, 64, 128)],
        beam=[projected(n) for n in (4, 6, 8)] + [projected(8, 80)],
        plate=projected(6, bending="plate"),
    )
    if solid:
        result["compatible_StVK"] = [
            brick(shape) for shape in ((2, 4, 40), (2, 6, 80), (4, 8, 120))
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solid", action="store_true", help="also solve three 3-D StVK meshes")
    print(json.dumps(study(parser.parse_args().solid), default=_json, indent=2, allow_nan=False))
