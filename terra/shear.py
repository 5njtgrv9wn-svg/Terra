"""Closed-form harmonic Stokes/elastic benchmark for the ASTRA–Terra interface.

An elastic shear layer supports a massless, two-sided, zero-thickness
tangentially translating sheet in a periodic fluid. The two domains are
independent and overlap in coordinates. Only the sheet exchanges traction.
"""

from __future__ import annotations

from inspect import signature

import numpy as np

from .coupling import Controls, Coupled, Region
from .mesh import block
from .solid import Material, Newmark, Solid
from .wing import _astra_sources, astra_module


def _marker_options(flow, marker_kernel):
    """Earlier ASTRA wrappers have the Roma stencil only."""
    if marker_kernel not in ("roma", "linear"):
        raise ValueError("marker_kernel must be 'roma' or 'linear'")
    if "marker_kernel" in signature(flow).parameters:
        return {"marker_kernel": marker_kernel}
    if marker_kernel == "linear":
        raise RuntimeError("Linear markers require an updated ASTRA LES wrapper and library")
    return {}


def coupled_shear(n=16, periods=8, run=None, *, marker_kernel="roma", **tolerances):
    if type(n) is not int or n < 16 or n % 16 or type(periods) is not int or periods < 4:
        raise ValueError("use a multiple of 16 fluid planes and at least four periods")
    # Synthetic problem in SI. All inputs are independent of resolution.
    H, h, side = 0.04, 0.005, 0.01
    rho, nu, rho_s = 1000.0, 0.0002, 1000.0
    mu_s, poisson, beta = 10.0, 0.25, 0.01
    f, stress = 2.0, 0.1
    omega = 2 * np.pi * f
    G = mu_s * (1 + 1j * omega * beta)
    k = omega * np.sqrt(rho_s / G)
    q = np.sqrt(1j * omega / nu)
    Zs = G * k / np.tan(k * h)
    Zf = 2 * rho * nu * q * np.tanh(q * H / 2)
    exact = stress / (Zs + 1j * omega * Zf)
    exact_load = -1j * omega * Zf * exact

    samples = 80 * (n // 16) ** 2
    dt = 1 / (f * samples)
    dx = H / n
    shape = (n // 4, n // 4, n)
    mesh = block((side, side, h), (4, 4, n // 4), origin=(0.0, 0.0, -h))
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[:, 0] = False
    fixed[mesh.nodes("z-"), 0] = True
    mat = Material.isotropic(2 * mu_s * (1 + poisson), poisson, rho_s)
    solid = Solid(mesh.points, mesh.cells, mat, fixed)
    dyn = Newmark(solid, dt, beta=beta)
    top = mesh.surface("z+", subdivision=(n // 16, n // 16))
    load = top.distribute(top.area[:, None] * [stress, 0.0, 0.0])
    settings = dict(
        rtol=2.0e-7, force_atol=1.0e-14, displacement_atol=1.0e-15, velocity_atol=1.0e-11
    )
    controls = Controls(**dict(settings, **tolerances))
    predicted_motion = exact * np.sin(k * (mesh.points[:, 2] + h)) / np.sin(k * h)
    measured = np.zeros(len(mesh.points), complex)
    measured_load = 0j
    previous = 0j
    maxit = worst = slip = 0.0
    x = np.arange(n) * dx
    exact_profile = 1j * omega * exact * np.cosh(q * (x - H / 2)) / np.cosh(q * H / 2)
    profile = np.zeros(n, dtype=complex)
    nodes = mesh.nodes("z+")
    plane = top.area.sum()
    astra = astra_module()
    options = _marker_options(astra.Flow, marker_kernel)
    if run is not None:
        run.metadata.update(
            astra_sha256=_astra_sources(astra),
            marker_kernel=marker_kernel,
            grid=shape,
            solid_cells=mesh.shape,
            periods=periods,
            frequency_Hz=f,
            sheet_area_m2=plane,
            controls=controls,
            dt_s=dt,
            dx_m=dx,
        )
    with astra.Flow(
        shape, dx, dt, rho, nu, boundary="periodic", cs=0.0, ib_iterations=2, **options
    ) as flow:
        solver = Coupled(dyn, dyn.initial(), [Region("fluid", flow, top)], controls=controls)
        for i in range(1, periods * samples + 1):
            phase = i * dt * omega
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(1.0, i / (2 * samples))))
            a = solver.advance(load * ramp * np.cos(phase))
            wall = a.state.u[nodes, 0].mean()
            stress_f = a.marker_forces["fluid"][:, 0].sum() / plane
            count = len(a.history)
            ratio = a.history[-1]["ratio"]
            maxit = max(maxit, count)
            worst = max(worst, ratio)
            slip = max(slip, flow.diagnostics()["slip_max"])
            if run is not None:
                run.record(
                    dict(
                        step=i,
                        time_s=a.time,
                        wall_m=wall,
                        force_Pa=stress_f,
                        steady_solution_m=(exact * np.exp(1j * phase)).real,
                        iterations=count,
                        ratio=ratio,
                    )
                )
            weight = (2.0 / samples) * np.exp(-1j * phase)
            if i > (periods - 1) * samples:
                measured += weight * a.state.u[:, 0]
                measured_load += weight * stress_f
                profile += weight * flow.fields()["velocity"][..., 0].mean(axis=(0, 1))
            elif i > (periods - 2) * samples:
                previous += weight * wall
    sim = measured[nodes].mean()
    if run is not None:
        np.savez(
            run.path / "amplitudes.npz",
            fluid_z=x,
            fluid=profile,
            fluid_exact=exact_profile,
            solid_z=mesh.points[:, 2],
            solid=measured,
            solid_exact=predicted_motion,
        )
    return dict(
        planes=n,
        marker_kernel=marker_kernel,
        dt_s=dt,
        steps=samples * periods,
        exact_wall_m=float(abs(exact)),
        measured_wall_m=float(abs(sim)),
        wall_complex_error=float(abs(sim / exact - 1)),
        phase_error_deg=float(np.angle(sim / exact, deg=True)),
        full_solid_error=float(
            np.linalg.norm(measured - predicted_motion) / np.linalg.norm(predicted_motion)
        ),
        fluid_velocity_error=float(
            np.linalg.norm(profile - exact_profile) / np.linalg.norm(exact_profile)
        ),
        stress_error=float(abs(measured_load / exact_load - 1)),
        last_period_change=float(abs(sim / previous - 1)),
        slip_max_m_s=float(slip),
        max_iterations=maxit,
        max_ratio=worst,
    )
