"""Quantitative structural, acoustic FSI and reduced flutter comparisons."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy import optimize, sparse, special
from scipy.sparse.linalg import eigsh

from .acoustics import Duct
from .flutter import bollay_brown, goland
from .materials import get_material
from .mesh import block, tube
from .solid import Solid
from .tube import TubeCase, make_system, tube_supports


def beam_study():
    """Slender cantilever. Compare mean end deflection and first bending mode."""
    length, width, depth = 0.3, 0.02, 0.01
    load = 10.0
    mat = get_material("al-6061-t6")
    inertia = width * depth**3 / 12.0
    tip_ref = -load * length**3 / (3 * mat.E * inertia)
    hz_ref = (
        1.875104068711961**2
        / (2 * np.pi * length**2)
        * np.sqrt(mat.E * inertia / (mat.density * width * depth))
    )
    rows = []
    for shape in [(15, 2, 2), (30, 4, 4), (60, 6, 6), (120, 8, 8)]:
        mesh = block((length, width, depth), shape)
        solid = Solid(mesh.points, mesh.cells, mat, mesh.nodes("x-"))
        tip = mesh.surface("x+")
        f = tip.distribute(tip.area[:, None] * [0, 0, -load] / tip.area.sum())
        u = solid.static(f)
        z = -float((u * f).sum()) / load
        freq, modes = solid.modes(3)
        norms = np.einsum("kij,ij->k", modes, f) ** 2 / (2 * np.pi * freq) ** 2
        support = (solid.K @ u.ravel() - f.ravel()).reshape(-1, 3)
        rows.append(
            dict(
                shape=shape,
                tip_m=z,
                beam_tip_m=tip_ref,
                tip_relative_error=z / tip_ref - 1,
                first_Hz=freq[0],
                beam_first_Hz=hz_ref,
                frequency_relative_error=freq[0] / hz_ref - 1,
                first_mode_compliance_fraction=norms[0] / (-load * z),
                reaction_z_N=support[mesh.nodes("x-"), 2].sum(),
                relative_work_error=abs(2 * solid.fields(u).energy.sum() / (-load * z) - 1),
            )
        )
    return rows


def wave_study():
    """Sealed uniform duct with a standing acoustic wave and a stationary wall."""
    rows = []
    for n in [8, 16, 32, 64]:
        s = block((1.0, 1.0, 1.0), (1, 1, n)).surface("x+")
        z = (np.arange(n) + 0.5) / n
        d = Duct(
            s, dt=0.25 / n, length=1.0, area=1.0, cells=n, rho=1.0, speed=1.0, p0=np.cos(np.pi * z)
        )
        e0 = d.energy()
        for _ in range(n):
            d.trial(s.reference, 0 * s.reference, s.area)
            d.commit()
        p = np.cos(np.pi * z) * np.cos(np.pi * 0.25)
        w = np.sin(np.pi * np.arange(n + 1) / n) * np.sin(np.pi * 0.25)
        error = np.linalg.norm(d.pressure - p) / np.linalg.norm(p)
        order = None if not rows else np.log2(rows[-1]["pressure_error"] / error)
        rows.append(
            dict(
                cells=n,
                dt_s=d.dt,
                pressure_error=error,
                order=order,
                velocity_error=np.linalg.norm(d.velocity - w) / np.linalg.norm(w),
                relative_energy_error=abs(d.energy() / e0 - 1.0),
            )
        )
    return rows


def ring_case(nr, nt, dt, steps):
    return TubeCase(
        inner_m=0.020,
        outer_m=0.024,
        jacket_m=0.044,
        length_m=0.02,
        shape=(nr, nt, 1),
        material="al-6061-t6",
        dt_s=dt,
        steps=steps,
        bore=dict(rho_kg_m3=1000.0, sound_speed_m_s=1480.0, inlet=None, outlet=None),
        annulus=dict(rho_kg_m3=850.0, sound_speed_m_s=1300.0, inlet=None, outlet=None),
        controls=dict(
            rtol=1e-9, displacement_atol=1.0e-17, velocity_atol=1.0e-12, force_atol=1.0e-12
        ),
    )


def exact_ring(c):
    """First radial eigenpair from the continuum plane-strain Bessel solution.

    Both uniform, closed acoustic columns see only change in volume. The
    comparison is exact for these specified fluid models without radial inertia.
    """
    a, b, R = c.inner_m, c.outer_m, c.jacket_m
    mat = get_material(c.material)
    E, v, rho = mat.E, mat.nu, mat.density
    lam, mu = E * v / ((1 + v) * (1 - 2 * v)), E / (2 * (1 + v))
    B1, B2 = [f["rho_kg_m3"] * f["sound_speed_m_s"] ** 2 for f in (c.bore, c.annulus)]
    radial_speed = np.sqrt((lam + 2 * mu) / rho)

    def traction(x):
        # x = k a. Positive radial displacement unloads the bore and
        # compresses the annular fluid. Both boundaries have sigma_rr = -p.
        k = x / a
        r = np.array([a, b])
        spring = np.array([-2 * B1 / a, 2 * B2 * b / (R**2 - b**2)])

        def column(Z0, Z1):
            return ((lam + 2 * mu) * k * Z0(k * r) + (spring - 2 * mu / r) * Z1(k * r)) * a / E

        return np.column_stack([column(special.j0, special.j1), column(special.y0, special.y1)])

    def determinant(x):
        return np.linalg.det(traction(x))

    grid = np.linspace(1.0e-5, 6.0, 600)
    vals = np.array([determinant(x) for x in grid])
    idx = np.flatnonzero(vals[:-1] * vals[1:] < 0)[0]
    x = optimize.brentq(determinant, grid[idx], grid[idx + 1], xtol=1e-14)
    coeff = np.linalg.svd(traction(x))[2][-1]

    def mode(r):
        return coeff[0] * special.j1(x * r / a) + coeff[1] * special.y1(x * r / a)

    return radial_speed * x / a, lambda r: mode(r) / mode(a)


def _monolithic_mode(solid, system, seed, omega):
    # Eliminate two sealed pressure unknowns in a monolithic *reference*
    # eigenproblem. Each fluid adds one positive rank-one spring.
    free = solid.free
    K, M = (matrix[free][:, free].tocsc() for matrix in (solid.K, solid.M))
    for region in system.regions:
        g = region.surface.pressure(1.0).ravel()[free]
        f = region.flow
        vec = sparse.csc_matrix(g[:, None])
        K = K + (f.bulk / (f.area * f.dz)) * (vec @ vec.T)
    target = seed.ravel()[free]
    eig, phi = eigsh(
        K, k=6, M=M, sigma=omega**2, which="LM", v0=np.random.default_rng(19).normal(size=len(free))
    )
    mac = (phi.T @ (M @ target)) ** 2 / (target @ (M @ target))
    j = np.argmax(mac)
    full = np.zeros(solid.points.size)
    full[free] = phi[:, j]
    full *= phi[:, j] @ (M @ target)
    return np.sqrt(eig[j]), full.reshape(-1, 3), float(mac[j])


def ring_run(nr, nt, steps_per_period, cycles=3):
    omega, mode = exact_ring(ring_case(nr, nt, 1.0, 1))
    dt = 2 * np.pi / omega / steps_per_period
    c = ring_case(nr, nt, dt, steps_per_period * cycles + 3)
    mesh = tube(c.inner_m, c.outer_m, c.length_m, c.shape)
    solid = Solid(mesh.points, mesh.cells, get_material(c.material), tube_supports(mesh))
    system = make_system(c, mesh, solid)
    dyn = system.dynamics
    xy = mesh.points[:, :2]
    r = np.linalg.norm(xy, axis=1)
    seed = np.zeros_like(mesh.points)
    seed[:, :2] = xy * (0.01 * mode(r) / r)[:, None]
    seed[solid.fixed] = 0.0
    w_h, v0, mac = _monolithic_mode(solid, system, seed, omega)
    system.state = dyn.initial(v=v0)
    e0 = sum(dyn.energy(system.state))
    # Newmark/trapezoidal quadrature maps one harmonic to this exact discrete frequency.
    w_dt = 2 * np.arctan(dt * w_h / 2) / dt
    motion, energy, iters, rat = [0.0], [], [], []
    monitor = mesh.indices[0, 0, 0]
    for _ in range(c.steps):
        a = system.advance()
        e = sum(dyn.energy(a.state)) + sum(d.flow.energy() for d in system.regions)
        energy.append(abs(e / e0 - 1))
        motion.append(a.state.u[monitor, 0])
        iters.append(len(a.history))
        rat.append(a.history[-1]["ratio"])
    motion = np.asarray(motion)
    t = dt * np.arange(len(motion))
    oracle = v0[monitor, 0] * np.sin(w_dt * t) / w_h
    crossing = np.flatnonzero((motion[:-1] <= 0) & (motion[1:] > 0))
    if len(crossing) < 2:
        raise RuntimeError("insufficient radial cycles")
    periods = dt * (crossing - motion[crossing] / (motion[crossing + 1] - motion[crossing]))
    w_measured = 2 * np.pi / np.mean(np.diff(periods))
    return dict(
        radial=nr,
        angular=nt,
        steps_per_period=steps_per_period,
        dt_s=dt,
        continuum_Hz=omega / (2 * np.pi),
        monolithic_Hz=w_h / (2 * np.pi),
        discrete_Hz=w_dt / (2 * np.pi),
        coupled_Hz=w_measured / (2 * np.pi),
        seed_modal_assurance=mac,
        spatial_error=abs(w_h / omega - 1),
        total_error=abs(w_measured / omega - 1),
        time_error=abs(w_measured / w_h - 1),
        displacement_error=np.max(abs(motion - oracle)) / np.max(abs(oracle)),
        relative_energy_error=max(energy),
        max_iterations=max(iters),
        max_ratio=max(rat),
    )


def lame_study():
    """Thick plane-strain cylinder with independent uniform surface pressures."""
    rows = []
    a, b, L = 0.01, 0.02, 0.01
    pi, po = 2.5e6, 0.3e6
    mat = get_material("al-6061-t6")
    A = (pi * a * a - po * b * b) / (b * b - a * a)
    B = (pi - po) * (a * b) ** 2 / (b * b - a * a)

    def exact(r):
        return (1 + mat.nu) / mat.E * ((1 - 2 * mat.nu) * A * r + B / r)

    for nr, nt in ((2, 12), (4, 24), (8, 48), (16, 96)):
        mesh = tube(a, b, L, (nr, nt, 1))
        solid = Solid(mesh.points, mesh.cells, mat, tube_supports(mesh))
        f = mesh.surface("bore").pressure(pi) + mesh.surface("outer").pressure(po)
        u = solid.static(f)
        r = np.linalg.norm(mesh.points[:, :2], axis=1)
        ur = (u[:, :2] * mesh.points[:, :2]).sum(axis=1) / r
        v = exact(r)
        stress = solid.fields(u).stress
        # Hoop stress at each element's mid angle. Reference radius follows
        # the circular geometry's cell midpoint, not its polygon apothem.
        x = mesh.points[mesh.cells].mean(axis=1)
        rmid = r[mesh.cells].mean(axis=1)
        xi = np.arctan2(x[:, 1], x[:, 0])
        hoop = (
            np.sin(xi) ** 2 * stress[:, 0]
            + np.cos(xi) ** 2 * stress[:, 1]
            - np.sin(2 * xi) * stress[:, 3]
        )
        h = A + B / rmid**2
        rows.append(
            dict(
                radial=nr,
                angular=nt,
                bore_displacement_m=u[mesh.indices[0, 0, 0], 0],
                exact_m=exact(a),
                ur_L2=np.linalg.norm(ur - v) / np.linalg.norm(v),
                hoop_L2=np.linalg.norm(hoop - h) / np.linalg.norm(h),
            )
        )
    return rows


def flutter_study():
    data = {}
    for name, case, bracket, reference in [
        ("wing_II", bollay_brown(), (20.0, 49.0), (78 * 0.44704, 77.2)),
        ("goland", goland(6), (90.0, 175.0), (137.4, 69.351)),
    ]:
        jones, exact = case.neutral(*bracket)
        speeds = np.linspace(*bracket, 81)
        roots = [case.growth(v) for v in speeds]
        data[name] = dict(
            jones=asdict(jones),
            theodorsen=asdict(exact),
            divergence_m_s=case.divergence_speed(),
            reference_m_s=reference[0],
            reference_rad_s=reference[1],
            reference_kind="experiment" if name == "wing_II" else "published model",
            speed_error=exact.speed / reference[0] - 1,
            omega_error=exact.omega / reference[1] - 1,
            sweep_m_s=speeds,
            growth_per_s=[v.real for v in roots],
            frequency_Hz=[v.imag / (2 * np.pi) for v in roots],
        )
    data["goland_convergence"] = [
        dict(order=i, **asdict(goland(i).neutral(90.0, 175.0)[1])) for i in [1, 2, 3, 4, 5, 6]
    ]
    return data


def benchmark(*, agard=False):
    results = dict(
        cantilever=beam_study(),
        standing_wave=wave_study(),
        lame=lame_study(),
        ring_mesh=[ring_run(nr, nt, 64) for nr, nt in ((1, 12), (2, 24), (4, 48))],
        ring_time=[ring_run(2, 24, s) for s in [32, 48, 128]],
        flutter=flutter_study(),
    )
    if agard:
        from .solid_agard import study

        results["agard"] = study()
    return results
