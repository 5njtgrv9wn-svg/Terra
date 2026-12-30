"""Turek–Hron CSM1 and CSM2, stationary structural benchmarks without flow.

Run with python -m terra.finite_csm. The reference values are tip motions
from Tables 9 and 10 of https://riemann.mathematik.uni-dortmund.de/papers/TurekHron2006.pdf
"""

from __future__ import annotations

import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .finite import Finite
from .materials import Material
from .mesh import block
from .solid import Solid

LEVELS = ((35, 2), (70, 4), (140, 8), (280, 16))
# Apply the same force tolerance to every grid. The norm of nodal forces
# decreases as a fixed distributed load is shared by more vertices.
RESIDUAL_N = 1.0e-9
# E in Pa, displacement at A in metres. Both use nu=.4 and rho=1000 kg/m³.
CASES = {
    "CSM1": (1.4e6, (-0.007187, -0.06610)),
    "CSM2": (5.6e6, (-0.0004690, -0.01697)),
}


def model(case, shape):
    """Return a plane-strain beam, nodal gravity loads and two copies of tip A."""
    nx, ny = shape
    if ny % 2:
        raise ValueError("use an even number of cells across the height for tip A")
    mesh = block((1.0, 0.02, 1.0), (nx, ny, 1), origin=(0.0, 0.19, -0.5))
    points = mesh.points.copy()
    s, y, _ = points.T
    root = 0.2 + np.sqrt(0.05**2 - (y - 0.2) ** 2)
    points[:, 0] = (1.0 - s) * root + s * 0.6
    fixed = np.zeros(points.shape, dtype=bool)
    fixed[:, 2] = True
    fixed[mesh.nodes("x-")] = True
    mat = Material.isotropic(CASES[case][0], 0.4, 1000.0)
    solid = Solid(points, mesh.cells, mat, fixed, enhanced=False)
    acceleration = np.tile([0.0, -2.0, 0.0], len(points))
    force = (solid.M @ acceleration).reshape(-1, 3)
    return Finite(solid), force, mesh.indices[-1, ny // 2]


def _axes(shape):
    return tuple(np.linspace(0.0, 1.0, n + 1) for n in shape)


def _solve(case, shape, initial):
    model_3d, force, tip = model(case, shape)
    solid = model_3d.solid
    u = model_3d.static(force, initial=initial, atol=RESIDUAL_N, rtol=0.0)
    state = model_3d.gauss(u)
    internal = model_3d.internal(u)
    residual = internal - force
    total = np.where(solid.fixed, residual, 0.0) + force
    depth = u.reshape(-1, 2, 3)
    mismatch = np.max(np.abs(depth[:, 1] - depth[:, 0]))
    if mismatch > 1.0e-10:
        raise RuntimeError("CSM solution lost plane-strain symmetry")
    delta = u[tip, :2].mean(axis=0)
    report = dict(
        shape=list(shape),
        cells=len(solid.cells),
        tip_m=delta.tolist(),
        error_pct=(100.0 * (delta / CASES[case][1] - 1.0)).tolist(),
        min_gauss_det_F=float(np.linalg.det(state.F).min()),
        through_depth_mismatch_m=float(mismatch),
        residual_tolerance_N=RESIDUAL_N,
        free_residual_N=float(np.linalg.norm(residual[~solid.fixed])),
        net_force_N=total.sum(axis=0).tolist(),
        net_moment_Nm=np.cross(solid.points + u, total).sum(axis=0).tolist(),
        elastic_energy_J=float(state.energy.sum()),
        applied_N=force.sum(axis=0).tolist(),
    )
    return report, u.reshape(shape[0] + 1, shape[1] + 1, 2, 3)


def study(shapes=LEVELS):
    """Mesh sensitivity of both dry beams. Reuse the preceding equilibrium as a guess."""
    shapes = tuple(shapes)
    if not shapes:
        raise ValueError("provide at least one mesh shape")
    results = {}
    for name, (young, target) in CASES.items():
        rows = []
        previous = None
        for shape in shapes:
            guess = None
            if previous is not None:
                # Interpolate in logical coordinates to follow the curved root.
                interpolation = RegularGridInterpolator(_axes(rows[-1]["shape"]), previous)
                grid = np.meshgrid(*_axes(shape), indexing="ij")
                guess = interpolation(np.stack(grid, axis=-1)).reshape(-1, 3)
            row, previous = _solve(name, shape, guess)
            if rows:
                row["change_pct"] = (
                    100.0 * (np.asarray(row["tip_m"]) / rows[-1]["tip_m"] - 1.0)
                ).tolist()
            rows.append(row)
        results[name] = dict(young_Pa=young, reference_tip_m=list(target), meshes=rows)
    return results


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
