"""Check equal-mass tapered wings against independent static and vibration theory."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss
from scipy.linalg import eigh
from scipy.optimize import brentq

from terra.layup import clamped_wing
from terra.materials import get_material
from terra.mesh import chord_stations, naca0012
from terra.output import save_json
from terra.shape_design import step
from terra.wing import WingCase
from tools.mass_modes import _modes, _order


def wing(shape=(8, 8, 2), **overrides):
    """Dry control geometry. Flow inputs are unused by this study."""
    case = WingCase(
        chord_m=0.08,
        span_m=0.8,
        alpha_deg=0.0,
        material="al-6061-t6",
        shape=shape,
        enhanced_strain=True,
        modes=0,
        zeta_first=0.0,
        rho_kg_m3=1.2,
        nu_m2_s=1.5e-5,
        speed_m_s=1.0,
        cells_per_chord=8,
        lattice_speed=0.05,
        clearance=(1.5, 3.0, 1.0, 1.5),
        cs=0.16,
        ib_iterations=4,
        steps=16,
        ramp_steps=0,
        controls={},
        displaced_mass=False,
    )
    return replace(case, **overrides)


@dataclass(frozen=True)
class Section:
    area: float
    inertia: float
    centroid: float
    weights: np.ndarray
    x: np.ndarray
    height: np.ndarray


def section(c):
    """Exact area, second moment and vertical unit-load weights for the polygon."""
    if (
        c.alpha_deg != 0
        or c.pockets
        or c.mount is not None
        or c.mechanics != "linear"
        or c.material is None
        or isinstance(c.material, list)
    ):
        raise ValueError("reference requires a solid homogeneous, clamped wing at zero incidence")
    nc, _, nt = c.shape
    t = chord_stations(nc, cosine=c.cosine)
    x = c.chord_m * t
    h = c.chord_m * (c.thickness_ratio / 0.12) * naca0012(t)
    a, b = h[:-1], h[1:]
    dx = np.diff(x)
    area = dx @ (a + b)
    inertia = dx @ ((a + b) * (a * a + b * b)) / 6
    chord = np.zeros(nc + 1)
    chord[:-1] += dx * (2 * a + b) / 3
    chord[1:] += dx * (a + 2 * b) / 3
    thick = np.ones(nt + 1) / nt
    thick[[0, -1]] *= 0.5
    return Section(area, inertia, chord @ x / area, np.outer(chord / area, thick), x, h)


def tip_force(mesh, sec):
    """1 N in +z as constant transverse traction over the actual tip face."""
    f = np.zeros_like(mesh.points)
    f[mesh.indices[:, -1, :], 2] = sec.weights
    return f


def _curvature_basis(q, n, order):
    """Integrate piecewise Legendre curvatures twice from a fixed root."""
    r = np.asarray(q)[:, None] * n - np.arange(n)
    local = np.clip(r, 0, 1)
    bend = np.empty((len(q), n * order))
    shape = np.empty_like(bend)
    for k in range(order):
        p = Legendre.basis(k, domain=(0, 1))
        w = p.integ(2, lbnd=0)
        bend[:, k::order] = np.where((r >= 0) & (r < 1), p(local), 0)
        shape[:, k::order] = (w(local) + np.maximum(r - 1, 0) * w.deriv()(1)) / n**2
    return bend, shape


def beam(c, scales, order=6, quadrature=16, *, force_N=1.0):
    """Euler-Bernoulli static integral and lowest Ritz mode on a fixed taper."""
    if not np.isfinite(force_N) or force_N <= 0:
        raise ValueError("positive transverse force required")
    if order < 1 or quadrature < order + 2:
        raise ValueError("use positive Ritz order and quadrature >= order + 2")
    s = np.asarray(scales, dtype=float)
    if s.ndim != 1 or len(s) < 2 or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("positive thickness factors at two or more stations required")
    n = len(s) - 1
    sec = section(c)
    mat = get_material(c.material)
    if mat.E is None:
        raise ValueError("beam check assumes isotropic material")
    length = c.span_m
    ei = mat.E * sec.inertia
    line_mass = mat.density * sec.area
    knots = np.linspace(0, 1, len(s))
    x, w = leggauss(quadrature)
    q = ((np.arange(n)[:, None] + (x + 1) / 2) / n).ravel()
    weight = np.tile(w / (2 * n), n)
    scale = np.interp(q, knots, s)
    # The integral of F^2 (L-y)^2 / EI is compliance. Differentiate
    # it at each piecewise linear control knot with F held fixed.
    work = force_N**2 * length**3 / ei * weight * (1 - q) ** 2 / scale**3
    dw = (-3 * work / scale).reshape(n, -1)
    g = np.zeros(n + 1)
    g[:-1] += dw @ ((1 - x) / 2)
    g[1:] += dw @ ((1 + x) / 2)
    b, v = _curvature_basis(q, n, order)
    k = (b.T * (weight * scale**3)) @ b
    m = (v.T * (weight * scale)) @ v
    # Largest reciprocal eigenvalue keeps the well-scaled curvature
    # inner product on the right and targets the lowest frequency.
    i = len(k) - 1
    a, y = eigh(m, k, subset_by_index=(i, i))
    freq = np.sqrt(ei / (line_mass * a[0])) / (2 * np.pi * length**2)
    stations = np.linspace(0, 1, c.shape[1] + 1)
    first = _curvature_basis(stations, n, order)[1] @ y[:, 0]
    return dict(
        tip_m=work.sum() / force_N,
        mass_kg=length * line_mass * (weight @ scale),
        frequency_Hz=freq,
        mode=first / first[-1],
        gradient_J=g,
    )


def _response(mesh, solid, force):
    """One span-banded factor serves both dry statics and inverse iteration."""
    ids = _order(mesh, solid)
    k, m = (a[ids][:, ids] for a in (solid.K, solid.M))
    load = force.ravel()[ids]
    w2, eig, errors, displacement = _modes(k, m, 1, load)
    defect = np.linalg.norm(k @ displacement - load) / np.linalg.norm(load)
    if not defect < 1e-5:
        raise ArithmeticError("unresolved static residual")
    u = np.zeros_like(force)
    v = np.zeros_like(force)
    u.ravel()[ids] = displacement
    v.ravel()[ids] = eig[:, 0]
    return u, v, np.sqrt(w2[0]) / (2 * np.pi), defect, errors["max_relative_residual"]


def measure(c, scales, *, force_N=1.0):
    """Full 3-D dry statics and mode one. Keep the knot geometry on every grid."""
    if len(scales) < 2:
        raise ValueError("a taper requires at least two control knots")
    knots = np.linspace(0, 1, len(scales))
    ns = c.shape[1]
    if ns % (len(scales) - 1):
        raise ValueError("each span refinement must retain all control knots")
    ref = beam(c, scales, force_N=force_N)
    s = np.interp(np.linspace(0, 1, ns + 1), knots, scales)
    c = replace(c, section_thickness_scale=tuple(s))
    sec = section(c)
    mesh = c.structural_geometry
    nodes = mesh.indices
    xyz = mesh.points[nodes]
    target = np.einsum("i,j,k->ijk", sec.height, s, np.linspace(-1, 1, c.shape[2] + 1))
    if not np.allclose(xyz[..., 2], target, rtol=1e-12, atol=1e-15):
        raise ArithmeticError("mesh height differs from the taper")
    unit = tip_force(mesh, sec)
    f = force_N * unit
    solid = clamped_wing(c, mesh)
    u, phi, freq, static_residual, residual = _response(mesh, solid, f)
    v = phi.ravel()
    mv = solid.M @ v
    first = np.einsum("ik,ijk->j", sec.weights, phi[nodes, 2])
    mass = s.copy()
    mass[[0, -1]] *= 0.5
    w = ref["mode"]
    mac = ((mass * first) @ w) ** 2 / (((mass * w) @ w) * ((mass * first) @ first))
    tip = np.sum(unit * u)
    x = sec.x - sec.centroid
    uz = u[nodes[:, -1, :], 2]
    twist = -(x @ (sec.weights * (uz - tip)).sum(axis=1)) / (x**2 @ sec.weights.sum(axis=1))
    vertical = v[2::3] @ mv[2::3] / (v @ mv)
    if not (mac > 0.95 and vertical > 0.95):
        raise ArithmeticError("the lowest mode is not clearly first bending")
    if not np.isclose(solid.mass, ref["mass_kg"], rtol=1e-12, atol=0):
        raise ArithmeticError("dry mass does not match integrated polygon area")
    return dict(
        shape=c.shape,
        mass_kg=solid.mass,
        tip_m=tip,
        tip_spread_fraction=np.ptp(uz) / tip,
        tip_chord_rotation_rad=twist,
        frequency_Hz=freq,
        vertical_modal_mass_fraction=vertical,
        static_residual=static_residual,
        modal_residual=residual,
        mean_section_MAC=mac,
        tip_relative_error=tip / ref["tip_m"] - 1,
        frequency_relative_error=freq / ref["frequency_Hz"] - 1,
    )


def _moment_force(mesh, sec, E_kappa):
    """Consistent tip integral of t_y = -E kappa z on a uniform extrusion."""
    a, b = sec.height[:-1], sec.height[1:]
    dx = np.diff(sec.x)
    chord = np.zeros_like(sec.height)
    chord[:-1] += dx * (3 * a * a + 2 * a * b + b * b) / 12
    chord[1:] += dx * (a * a + 2 * a * b + 3 * b * b) / 12
    t = np.linspace(-1, 1, mesh.shape[2] + 1)
    through = np.zeros_like(t)
    through[:-1] += np.diff(t) * (2 * t[:-1] + t[1:]) / 6
    through[1:] += np.diff(t) * (t[:-1] + 2 * t[1:]) / 6
    f = np.zeros_like(mesh.points)
    f[mesh.indices[:, -1, :], 1] = -E_kappa * np.outer(chord, through)
    return f


def _zero_nu(c):
    law = get_material(c.material)
    si = dict(E=law.E, density=law.density, nu=0.0)
    return replace(c, material=dict(id="zero-nu", model="isotropic", si=si))


def moment(c, *, centered=False):
    """Exact 3-D constant-curvature solution with a synthetic zero-Poisson law.

    centered=True asserts a shear-free interpolation for an independently
    selected strain basis spanning the pure span coordinate. This does
    not change the actual formulation supplied by the wing case.
    """
    if c.section_thickness_scale is not None:
        raise ValueError("constant curvature check needs a uniform extrusion")
    law = get_material(c.material)
    c = _zero_nu(c)
    sec = section(c)
    mesh = c.structural_geometry
    solid = clamped_wing(c, mesh)
    kappa = 0.01
    f = _moment_force(mesh, sec, law.E * kappa)
    y, z = mesh.points[:, 1:].T
    exact = np.column_stack((np.zeros_like(z), -kappa * y * z, kappa * y * y / 2))
    work = law.E * sec.inertia * c.span_m * kappa**2
    if not np.isclose(np.sum(f * exact), work, rtol=1e-12, atol=0):
        raise ArithmeticError("constant bending moment load does not reproduce exact work")
    # The interpolated quadratic transverse motion produces residual
    # shear. Enhanced gradients can remove only its projection onto
    # eta * det(J0) / det(J), which varies across a trapezoidal strip.
    a, b = sec.height[:-1], sec.height[1:]
    area = np.diff(sec.x) * (a + b)
    share = ((b - a) / (a + b)) ** 2 / 3 if solid.enhanced else np.ones_like(a)
    if centered:
        share = np.zeros_like(a)
    dy = c.span_m / c.shape[1]
    prediction = dy**2 * (area @ share) / (24 * sec.inertia)
    measured = 2 * solid.fields(exact).energy.sum() / work - 1
    if not np.isclose(measured, prediction, rtol=1e-8, atol=1e-12):
        raise ArithmeticError("interpolated field does not reproduce parasitic shear energy")
    u, _, _, residual, _ = _response(mesh, solid, f)
    return dict(
        shape=c.shape,
        enhanced=solid.enhanced,
        centered_check=centered,
        applied_moment_Nm=law.E * sec.inertia * kappa,
        static_residual=residual,
        predicted_extra_energy_fraction=prediction,
        extra_energy_fraction=measured,
        moment_compliance_relative_error=np.sum(f * u) / work - 1,
        tip_relative_error=np.sum(tip_force(mesh, sec) * u) / (0.5 * kappa * c.span_m**2) - 1,
    )


def continuous_bound():
    """Best static beam compliance with only mass and box constraints."""
    lo, hi = 0.7, 1.3

    def averages(k):
        a, b = min(1.0, (lo / k) ** 2), min(1.0, (hi / k) ** 2)
        middle = 2 * (b**1.5 - a**1.5) / 3
        mass = lo * a + k * middle + hi * (1 - b)
        normalized = a**3 / lo**3 + 3 * middle / k**3 + (1 - b**3) / hi**3
        return mass, normalized

    k = brentq(lambda k: averages(k)[0] - 1.0, lo, 4 * hi)
    mass, ratio = averages(k)
    return dict(scale_factor=k, mass_fraction=mass, compliance_fraction=ratio)


def _case(c, force):
    sec = section(c)
    mat = get_material(c.material)
    exact_root = brentq(lambda b: np.cos(b) * np.cosh(b) + 1.0, 1.0, 2.0)
    freq = (
        exact_root**2
        * np.sqrt(mat.E * sec.inertia / (mat.density * sec.area))
        / (2 * np.pi * c.span_m**2)
    )
    return dict(
        chord_m=c.chord_m,
        span_m=c.span_m,
        chord_intervals=c.shape[0],
        through_layers=c.shape[2],
        material=mat.id,
        E_Pa=mat.E,
        density_kg_m3=mat.density,
        nu=mat.nu,
        tip_force_N=force,
        polygon_area_m2=sec.area,
        polygon_Ixx_m4=sec.inertia,
        tip_centroid_x_m=sec.centroid,
        exact_uniform_tip_m=force * c.span_m**3 / (3 * mat.E * sec.inertia),
        exact_uniform_frequency_Hz=freq,
    )


def _reference(c, scales, force):
    base = beam(c, scales, force_N=force)
    check = beam(c, scales, quadrature=8, force_N=force)
    return dict(
        scales=scales,
        mass_kg=base["mass_kg"],
        tip_m=base["tip_m"],
        frequency_Hz=base["frequency_Hz"],
        ritz_order_2_Hz=beam(c, scales, order=2)["frequency_Hz"],
        ritz_order_4_Hz=beam(c, scales, order=4)["frequency_Hz"],
        static_quadrature_relative_change=check["tip_m"] / base["tip_m"] - 1,
    )


def _optimize(c, updates=12):
    """Fix the design mesh, default controls and iteration budget before refinement."""
    load = tip_force(c.structural_geometry, section(c))[None]
    uniform = np.ones(c.shape[1] + 1)
    ref = beam(c, uniform)
    history = []
    for cycle in range(1, updates + 1):
        row = step(c, load)
        if cycle == 1:
            start = row["compliance_before_J"]
            g = row["gradient_J"]
        if row["status"] != "improved":
            raise ArithmeticError(f"unexpected stop on design cycle {cycle}")
        c = replace(c, section_thickness_scale=row["after"])
        trial = beam(c, row["after"])
        if not np.isclose(trial["mass_kg"], ref["mass_kg"], rtol=1e-12, atol=0):
            raise ArithmeticError("dry mass changed along the design history")
        history.append(
            dict(
                cycle=cycle,
                scales=row["after"],
                solid_fraction=row["compliance_after_J"] / start,
                beam_fraction=trial["tip_m"] / ref["tip_m"],
            )
        )
    best = min(history, key=lambda r: r["beam_fraction"])
    return dict(
        shape=c.shape,
        initial_solid_gradient_J=g,
        initial_beam_gradient_J=ref["gradient_J"],
        history=history,
        lowest_beam_cycle=best["cycle"],
        continuous_beam_bound=continuous_bound(),
    )


def _pair(c, uniform, design, force):
    a = measure(c, uniform, force_N=force)
    b = measure(c, design, force_N=force)
    if not np.isclose(a["mass_kg"], b["mass_kg"], atol=0, rtol=1e-12):
        raise ArithmeticError("mass changed between the two full solid geometries")
    return dict(
        uniform=a,
        design=b,
        compliance_fraction=b["tip_m"] / a["tip_m"],
        frequency_fraction=b["frequency_Hz"] / a["frequency_Hz"],
    )


def study():
    """Run the span sequence, exact moment controls and a compact short-wing check."""
    c = wing()
    search = _optimize(c)
    uniform = [1.0] * (c.shape[1] + 1)
    best = search["history"][search["lowest_beam_cycle"] - 1]["scales"]
    end = search["history"][-1]["scales"]
    grids = [replace(c, shape=(8, ns, 2)) for ns in (8, 16, 32, 48, 64)]
    slender = dict(
        inputs=_case(c, 1.0),
        optimization=search,
        uniform=_reference(c, uniform, 1.0),
        design=_reference(c, end, 1.0),
        span_refinement=[_pair(g, uniform, end, 1.0) for g in grids],
        lowest_beam_cycle_on_fine_grid=measure(grids[-1], best),
        zero_poisson_uniform=measure(_zero_nu(grids[-1]), uniform),
        pure_moment=[moment(g) for g in grids],
        conventional_moment=moment(replace(c, enhanced_strain=False)),
    )
    short = wing((12, 16, 6), span_m=0.16, material="rohacell-31")
    short_force = 0.01
    control = dict(
        inputs=_case(short, short_force),
        uniform=_reference(short, uniform, short_force),
        design=_reference(short, end, short_force),
        solid=_pair(short, uniform, end, short_force),
        pure_moment=moment(short),
        zero_poisson_uniform=measure(_zero_nu(short), uniform, force_N=short_force),
        uniform_controls=[
            measure(replace(short, shape=(12, ns, 3)), uniform, force_N=short_force)
            for ns in (16, 32)
        ],
    )
    return dict(slender=slender, short=control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("taper-check.json"))
    out = parser.parse_args().out
    save_json(out, study())
    print(out)


if __name__ == "__main__":
    main()
