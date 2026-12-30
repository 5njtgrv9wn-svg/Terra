"""Dry support sensitivity to a *prescribed static* translation-to-force law.

Only the two root coordinates receive the resultant. There is no aerodynamic
response here to pitch, bending, velocity or acceleration. All matrices refer
to dimensional downward plunge (m), pitch (rad) and the six recorded modes.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigvalsh

from terra.mesh import wing
from terra.mount import RigidVolume
from terra.output import sha256


def poles(m, c, k, force_per_m, chord, kl, km):
    """Solve det(s²M + sC + K + ΔK) = 0. The static addition need not be symmetric."""
    stiff = k.copy()
    # Upward body shift in cells = -h/dx. Positive L opposes positive h.
    stiff[0, 0] -= force_per_m * kl
    stiff[1, 0] += force_per_m * chord * km
    n = len(m)
    first_order = np.vstack(
        (np.hstack((np.zeros_like(m), np.eye(n))), -np.linalg.solve(m, np.hstack((stiff, c))))
    )
    roots = np.linalg.eigvals(first_order)
    modes = sorted((r for r in roots if r.imag > 0), key=lambda r: r.imag)
    return dict(
        max_rate_per_s=max(roots.real),
        real_poles=int(np.sum(roots.imag == 0)),
        low_mode_Hz=[r.imag / (2 * np.pi) for r in modes[:2]],
        low_mode_rates_per_s=[r.real for r in modes[:2]],
    )


def support_check(path, cfg, md, inner, force_per_m):
    """Reconstruct the physical mass, including the six rigid/elastic cross inertias."""
    mount = cfg["mount"]
    chord, span = cfg["chord_m"], cfg["span_m"]
    mesh = wing(chord, span, 0.0, cfg["shape"])
    volume = RigidVolume(mesh, 1.0)
    density = md["structural_mass_kg"] / volume.volumes.sum()
    if not np.isclose(density, 31.0, rtol=1e-10):
        raise ValueError("expected the dry Rohacell 31 specimen")
    with np.load(path / "modes.npz", allow_pickle=False) as data:
        shapes, hz = data["shapes"], data["frequency"]
    if shapes.shape != (6, len(mesh.points), 3) or hz.shape != (6,):
        raise ValueError("expected six elastic modes")
    phi = np.empty((8, len(mesh.points), 3))
    phi[0] = [0, 0, -1]
    phi[1] = np.cross([0, 1, 0], mesh.points - [mount["x_ea"] * chord, 0, 0])
    phi[2:] = shapes
    fields = phi.reshape(8, -1)
    m = density * (fields @ (volume.fluid_inertia @ fields.T))
    m = (m + m.T) / 2
    # Total dry inertia replaces the bare wing block, retaining its cross terms.
    arm = (mount["x_cg"] - mount["x_ea"]) * chord
    radius = mount["radius_b"] * chord / 2
    mass = mount["mass_ratio"] * np.pi * cfg["rho_kg_m3"] * (chord / 2) ** 2 * span
    m[:2, :2] = mass * np.array([[1, arm], [arm, radius**2]])
    w = 2 * np.pi * np.array([mount["plunge_Hz"], mount["pitch_Hz"]])
    # The recorded eigenvectors are mass-normalized on the solver basis.
    # On the diffuse path their physical mass block is consequently not I.
    ke = (2 * np.pi * hz) ** 2
    k = np.diag(np.r_[np.diag(m)[:2] * w**2, ke])
    c = np.diag(np.r_[np.diag(m)[:2] * 2 * mount["damping"] * w, md["rayleigh_s"] * ke])
    dry = np.sqrt(eigvalsh(k, m)) / (2 * np.pi)
    error = np.max(abs(dry - md["mounted_frequencies_Hz"]))
    if not np.isfinite(error) or error > 1e-7:
        raise ValueError(f"failed to reconstruct dry modes for {path.name}")
    result = dict(
        modes_sha256=sha256(path / "modes.npz"),
        dry_max_error_Hz=error,
        dry=poles(m, c, k, force_per_m, chord, 0.0, 0.0),
    )
    for key in ("current", "previous"):
        slopes = [
            (inner[label] - (inner["drift_" + label] if key == "previous" else 0)) / inner["d"]
            for label in ("CL", "CM_ea")
        ]
        result[key] = poles(m, c, k, force_per_m, chord, *slopes)
    return result
