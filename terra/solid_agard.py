"""AGARD 445.6 weakened semispan model 3, structural comparison in SI.

Run `python -m terra.solid_agard` for JSON. No fluid loads, target-frequency
substitution or parameter fitting. See docs/solid.md for sources and limits.
"""

import json

import numpy as np
from scipy.interpolate import PchipInterpolator

from .materials import get_material
from .mesh import block
from .solid import Solid

# E. C. Yates Jr., NASA TM-100492, 1987, Tables 1 and 2.
# https://ntrs.nasa.gov/citations/19880001820
_X = np.array(
    [
        0.0,
        0.005,
        0.0075,
        0.0125,
        0.025,
        0.05,
        0.075,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
        1.0,
    ]
)
_Z = np.array(
    [
        0.0,
        0.00304,
        0.00368,
        0.00469,
        0.00647,
        0.00875,
        0.01059,
        0.01213,
        0.01459,
        0.01645,
        0.01788,
        0.01892,
        0.01962,
        0.01997,
        0.01996,
        0.01954,
        0.01868,
        0.01743,
        0.01586,
        0.01402,
        0.01195,
        0.00967,
        0.00729,
        0.00490,
        0.00250,
        0.00009,
    ]
)
_INCH = 0.0254
ROOT = 21.960 * _INCH
TIP = (46.362 - 31.866) * _INCH
SPAN = 30.0 * _INCH
# Midchord grain direction from DOI 10.1061/(ASCE)AS.1943-5525.0001232.
# The baseline is unchanged. Only the 50%-chord sweep differs from 45°.
MIDCHORD_DEG = float(np.rad2deg(np.arctan2(SPAN + 0.25 * (TIP - ROOT), SPAN)))

# Yates, Appendix Table I, as reproduced in ZEUS Applications Manual
# v4.0, Table 5.1. These are measured values, sorted by frequency.
MEASURED_HZ = (9.60, 38.10, 50.70, 98.50)
# Yuan et al., Table 2 experimental column, DOI 10.1061/(ASCE)AS.1943-5525.0001232.
MEASURED_MASS_KG = 1.86
# H. Güner, University of Liège (2020), Table 4.2 and Figure 4.13.
# https://orbi.uliege.be/bitstream/2268/245578/1/Guner20.pdf#page=107
PUBLISHED_SOLID_HZ = (9.54, 40.35, 50.22, 97.67)
LEVELS = ((10, 12, 1), (20, 24, 2), (40, 48, 4))


def model(shape=LEVELS[1], *, grain_deg=45.0, full_clamp=False):
    """Return the unsolved Terra wing. Orientation is from +y towards +x."""
    mesh = block((1.0, 1.0, 2.0), shape, origin=(0.0, 0.0, -1.0))
    if shape[0] % 5:
        raise ValueError("chordwise count must be divisible by 5 for the root constraint")
    chordwise, eta, through = mesh.points.T
    # Preserve x/c=.2 and .8 on every grid. Keep a finite end face at the
    # nose to avoid collapsed bricks and retain the tabulated trailing edge.
    xi = chordwise.copy()
    fore, aft = xi < 0.2, xi > 0.8
    xi[fore] = 0.00025 + (0.2 - 0.00025) * (xi[fore] / 0.2) ** 1.5
    xi[aft] = 1.0 - 0.2 * ((1.0 - xi[aft]) / 0.2) ** 1.5
    height = PchipInterpolator(np.sqrt(_X), _Z)(np.sqrt(xi))
    chord = ROOT * (1.0 - eta) + TIP * eta
    y = SPAN * eta
    x = 0.25 * ROOT + y + (xi - 0.25) * chord  # 45 degree quarter-chord
    z = chord * through * height
    points = np.column_stack((x, y, z))
    # Yates Table 4 shows the constrained root joints 3 through 9. Model
    # the wall attachment directly without adding a fictitious mounting mass.
    margin = 0 if full_clamp else shape[0] // 5
    fixed = mesh.indices[margin : shape[0] + 1 - margin, 0, :].ravel()
    angle = np.deg2rad(grain_deg)
    cs, sn = np.cos(angle), np.sin(angle)
    axes = np.array([[sn, -cs, 0.0], [cs, sn, 0.0], [0.0, 0.0, 1.0]])
    material = get_material("agard-445-6")
    return Solid(points, mesh.cells, material, fixed, orientations=axes)


def _solve(shape, *, grain_deg=45.0, full_clamp=False):
    solid = model(shape, grain_deg=grain_deg, full_clamp=full_clamp)
    hz, modes = solid.modes(4)
    phi = modes.reshape(4, -1).T
    target = (solid.M @ phi)[solid.free] * (2.0 * np.pi * hz) ** 2
    residual = (solid.K @ phi)[solid.free] - target
    tip = modes.reshape((4,) + tuple(n + 1 for n in shape) + (3,))[:, :, -1, :, 2]
    trace = tip.mean(axis=-1)
    trace /= np.abs(trace).max(axis=1, keepdims=True)
    report = {
        "shape": list(shape),
        "cells": len(solid.cells),
        "material": solid.materials[0].id,
        "grain_deg_from_span": grain_deg,
        "root_clamp_x_over_c": [0.0, 1.0] if full_clamp else [0.2, 0.8],
        "mass_kg": solid.mass,
        "mass_error_pct": 100.0 * (solid.mass / MEASURED_MASS_KG - 1.0),
        "hz": hz.tolist(),
        "error_pct": (100.0 * (hz / MEASURED_HZ - 1.0)).tolist(),
        "relative_residual": (
            np.linalg.norm(residual, axis=0) / np.linalg.norm(target, axis=0)
        ).tolist(),
        "tip_z_normalized": trace.tolist(),
    }
    return report, solid, phi


def _mac(coarse_phi, mass, fine_phi, shape, ratio):
    """Mass-weighted mode assurance on the common coarse-grid nodes."""
    dims = tuple(n + 1 for n in shape)
    restrict = tuple(slice(None, None, step) for step in ratio)
    nested = fine_phi.reshape(dims + (3, 4))[restrict].reshape(-1, 4)
    mc, mf = mass @ coarse_phi, mass @ nested
    return (
        (coarse_phi.T @ mf) ** 2
        / np.sum(coarse_phi * mc, axis=0)[:, None]
        / np.sum(nested * mf, axis=0)[None, :]
    )


def study(shapes=LEVELS, *, sensitivity=True):
    """Check discretization, orientation and support effects separately."""
    shapes = tuple(shapes)
    if not shapes:
        raise ValueError("at least one mesh required")
    meshes = []
    old_mass = old_phi = old_shape = middle_phi = None
    for index, shape in enumerate(shapes):
        if old_shape is not None:
            if any(a % b or a < b for a, b in zip(shape, old_shape)):
                raise ValueError("use nested counts to compare modes on common nodes")
        report, solid, phi = _solve(shape)
        if index == len(shapes) // 2:
            middle_phi = phi
        if old_shape is not None:
            ratio = tuple(a // b for a, b in zip(shape, old_shape))
            mac = _mac(old_phi, old_mass, phi, shape, ratio)
            report["mac"] = np.diag(mac).tolist()
            report["mac_matrix"] = mac.tolist()
            report["change_pct"] = (
                100.0 * (np.asarray(report["hz"]) / meshes[-1]["hz"] - 1.0)
            ).tolist()
        old_mass, old_phi, old_shape = solid.M, phi, shape
        meshes.append(report)
        del solid
    variants = {}
    if sensitivity:
        middle = meshes[len(meshes) // 2]
        for label, option in [
            ("full_root_clamp", {"full_clamp": True}),
            ("spanwise_grain", {"grain_deg": 0.0}),
            ("midchord_grain", {"grain_deg": MIDCHORD_DEG}),
        ]:
            result, variant, phi = _solve(middle["shape"], **option)
            # Root constraints and material axes leave the full mass matrix
            # unchanged. Check shape mixing before interpreting shifts by rank.
            mac = _mac(middle_phi, variant.M, phi, middle["shape"], (1, 1, 1))
            result["mac"] = np.diag(mac).tolist()
            result["mac_matrix"] = mac.tolist()
            result["change_pct"] = (
                100.0 * (np.asarray(result["hz"]) / middle["hz"] - 1.0)
            ).tolist()
            variants[label] = result
            del variant
    return {
        "case": "AGARD 445.6 weakened model 3, dry modes",
        "measured_hz": list(MEASURED_HZ),
        "measured_mass_kg": MEASURED_MASS_KG,
        "published_solid_hz": list(PUBLISHED_SOLID_HZ),
        "meshes": meshes,
        "sensitivity": variants,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
