"""Independent acoustic and coupled comparisons. Run python -m tools.cavity."""

import json

import numpy as np
from scipy import optimize, sparse, special
from scipy.sparse.linalg import LinearOperator, eigs, eigsh, splu

from terra.bore import fill_bore
from terra.cavity import Cavity, wet_surface
from terra.coupling import Controls, Coupled, Region
from terra.materials import get_material
from terra.mesh import SIDES, block, tube
from terra.solid import Material, Newmark, Solid
from terra.tube import tube_supports


def _max(x):
    return float(np.max(np.abs(x)))


def box(level):
    """Three nonzero wave numbers, evaluated after one continuum quarter-period."""
    size = np.array([0.7, 0.9, 1.3])
    shape = np.array([3, 4, 5]) * level
    wave = np.pi / size
    rho, c = 1000.0, 1500.0
    omega = c * np.linalg.norm(wave)
    steps = 8 * level
    dt = np.pi / (2 * omega * steps)
    grid = block(size, shape)
    mode = np.prod(np.cos(wave * grid.points), axis=1)
    mean, amplitude = 250.0, 100.0
    flow = Cavity(
        grid.points, grid.cells, dt=dt, rho=rho, speed=c, p0=mean + amplitude * mode, phi0=7.0
    )
    h = size / shape
    cos = np.cos(wave * h)
    omega_h = c * np.sqrt(np.sum(6 * (1 - cos) / ((2 + cos) * h**2)))
    angle = 2 * np.arctan(dt * omega_h / 2)
    e0 = flow.energy()
    drift = err = 0.0
    for k in range(1, steps + 1):
        flow.trial()
        flow.commit()
        p_h = mean + amplitude * np.cos(k * angle) * mode
        err = max(err, _max(flow.pressure - p_h))
        drift = max(drift, abs(flow.energy() / e0 - 1))
    # Exact cell mean of the discrete trilinear gradient on a rectangle.
    phi_h = -amplitude * np.sin(steps * angle) / (rho * omega_h) * mode

    def trace(side):
        return phi_h[grid.cells[:, SIDES[side]]].mean(axis=1)

    velocity = np.stack([trace(d + "+") - trace(d + "-") for d in "ijk"], axis=1) / h
    return dict(
        cells=shape.tolist(),
        dt_s=dt,
        continuum_Hz=omega / (2 * np.pi),
        semidiscrete_Hz=omega_h / (2 * np.pi),
        discrete_Hz=angle / (2 * np.pi * dt),
        continuum_pressure_error_Pa=_max(flow.pressure - mean),
        discrete_pressure_error_Pa=err,
        discrete_velocity_error_m_s=_max(flow.velocity - velocity),
        relative_energy_drift=drift,
    )


def pulse(n, *, piston):
    """Right-going plane wave, sampled before reflection from the far end."""
    length, width, height = 1.2, 0.3, 0.2
    rho, c, amplitude = 2.1, 10.0, 0.01
    duration, dt = length / (2 * c), length / (4 * n * c)
    grid = block((length, width, height), (n, 1, 1))

    def speed(t):
        return amplitude * np.sin(np.pi * np.clip(t / duration, 0, 1)) ** 4

    def travel(t):
        s = np.clip(t / duration, 0, 1)
        return (
            amplitude
            * duration
            * (
                3 * s / 8
                - np.sin(2 * np.pi * s) / (4 * np.pi)
                + np.sin(4 * np.pi * s) / (32 * np.pi)
            )
        )

    surface = wet_surface(grid.points, grid.patches["x-"][:, ::-1]) if piston else None
    ports = () if piston else [(grid.nodes("x-"), lambda t: rho * c * speed(t))]
    flow = Cavity(grid.points, grid.cells, surface, rho=rho, speed=c, dt=dt, pressure_bc=ports)
    energy = rho * c * width * height * amplitude**2 * duration * 35 / 128
    work = defect = volume_defect = 0.0
    for k in range(1, 3 * n + 1):
        t = k * dt
        if piston:
            d = np.zeros_like(surface.reference)
            v = np.zeros_like(d)
            d[:, 0], v[:, 0] = travel(t), speed(t)
            f0 = flow.forces()
            f1 = flow.trial_displacement(d, v, surface.area)
            work -= 0.5 * (f0 + f1)[:, 0].sum() * (travel(t) - travel(t - dt))
        else:
            flow.trial()
        flow.commit()
        if not piston:
            work += flow.balance["ends_J"]
        defect = max(defect, abs(flow.energy() - work))
        volume_defect = max(volume_defect, abs(flow.balance["mass_defect_m3"]))
    p = rho * c * speed(t - grid.points[:, 0] / c)
    d = travel(t - np.linspace(0, length, n + 1) / c)
    u = -np.diff(d) * (c * n / length)
    return dict(
        drive="piston" if piston else "pressure",
        cells=n,
        dt_s=dt,
        relative_pressure_L2=float(np.linalg.norm(flow.pressure - p) / np.linalg.norm(p)),
        relative_velocity_L2=float(np.linalg.norm(flow.velocity[:, 0] - u) / np.linalg.norm(u)),
        transverse_velocity_m_s=_max(flow.velocity[:, 1:]),
        relative_wave_energy_error=abs(flow.energy() / energy - 1),
        relative_work_defect=defect / energy,
        volume_defect_m3=volume_defect,
        volume_change_m3=flow.volume_change,
    )


def piston_system():
    """A clamped slab interacting with a closed column. Return a separate 1-D solve."""
    n, length, width, height = 5, 1.0, 0.2, 0.4
    area, h = width * height, length / n
    dt, rho, c = 0.005, 5.0, 10.0
    young, density, thickness = 400.0, 4.0, 0.3
    solid_mesh = block((thickness, width, height), (1, 1, 1), origin=(-thickness, 0.0, 0.0))
    fixed = np.ones_like(solid_mesh.points, dtype=bool)
    fixed[solid_mesh.nodes("x+"), 0] = False
    material = Material.isotropic(young, 0.0, density)
    solid = Solid(solid_mesh.points, solid_mesh.cells, material, fixed)
    dyn = Newmark(solid, dt)
    wall = wet_surface(solid.points, solid_mesh.patches["x+"])
    fluid_mesh = block((length, width, height), (n, 1, 1))

    def initial(x):
        return 0.3 + 0.2 * np.cos(np.pi * x / length)

    flow = Cavity(
        fluid_mesh.points,
        fluid_mesh.cells,
        wall,
        dt=dt,
        rho=rho,
        speed=c,
        p0=initial(fluid_mesh.points[:, 0]),
    )
    state = dyn.initial(force=wall.distribute(flow.forces()))
    system = Coupled(
        dyn,
        state,
        [Region("inside", flow, wall)],
        controls=Controls(
            rtol=1e-10, displacement_atol=1e-16, velocity_atol=1e-14, force_atol=1e-14
        ),
    )

    # Independent first-order mixed model, without velocities derived from
    # potentials or any use of the assembled 3-D fluid or solid operators.
    # y = [piston displacement, speed, n+1 nodal pressures, n cell speeds].
    p, u = slice(2, 3 + n), slice(3 + n, None)
    y = np.r_[0.0, 0.0, initial(np.linspace(0, length, n + 1)), np.zeros(n)]
    M = np.zeros((len(y), len(y)))
    M[0, 0] = young * area / thickness
    M[1, 1] = density * area * thickness / 3
    M[u, u] = rho * area * h * np.eye(n)
    for i in range(2, 2 + n):
        M[i : i + 2, i : i + 2] += area * h / (6 * rho * c**2) * np.array([[2, 1], [1, 2]])
    L = np.zeros_like(M)
    L[0, 1] = M[0, 0]
    L[1, 2] = -area
    L[p, u] = area * np.diff(np.eye(n + 1), axis=0).T
    L -= L.T
    update = np.linalg.solve(M - 0.5 * dt * L, M + 0.5 * dt * L)
    return system, y, update


def coupled(steps=40):
    system, y, update = piston_system()
    region = system.regions[0]
    flow, wall = region.flow, region.surface
    e0 = flow.energy()
    drift = err_p = err_u = err_v = err_d = 0.0
    iterations = 0
    for _ in range(steps):
        y = update @ y
        answer = system.advance()
        u, v = wall.H @ answer.state.u, wall.H @ answer.state.v
        n = len(flow.cells)
        err_d = max(err_d, _max(u[:, 0] - y[0]))
        err_v = max(err_v, _max(v[:, 0] - y[1]))
        err_p = max(err_p, _max(flow.pressure.reshape(-1, 4) - y[2 : n + 3, None]))
        err_u = max(err_u, _max(flow.velocity[:, 0] - y[n + 3 :]))
        energy = flow.energy() + sum(system.dynamics.energy(answer.state))
        drift = max(drift, abs(energy / e0 - 1))
        iterations = max(iterations, len(answer.history))
    return dict(
        steps=steps,
        dt_s=system.dt,
        max_iterations=iterations,
        displacement_error_m=err_d,
        speed_error_m_s=err_v,
        pressure_error_Pa=err_p,
        fluid_velocity_error_m_s=err_u,
        relative_energy_drift=drift,
    )


RI, RO, LENGTH, RHO, SOUND = 0.020, 0.024, 0.010, 1000.0, 1480.0


def cylinder(nt):
    """First radial mode and the degenerate azimuthal pair of a rigid circular bore."""
    grid = fill_bore(tube(RI, RO, LENGTH, (1, nt, 2)))
    flow = Cavity(grid.points, grid.cells, rho=RHO, speed=SOUND, dt=1e-7)
    # Solve the full 3-D pressure eigenproblem. The first axial root is
    # pi*RI/LENGTH=2*pi, above both target wave numbers.
    vals, shapes = eigsh(
        RI**2 * flow.K,
        k=8,
        M=flow.M,
        sigma=-1,
        which="LM",
        v0=np.random.default_rng(1).standard_normal(len(grid.points)),
    )
    x, y = grid.points[:, :2].T
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    results = dict(sectors=nt, cells=len(grid.cells))
    for m, label in ((0, "radial"), (1, "azimuthal")):
        root = special.jnp_zeros(m, 1)[0]
        radial = special.jv(m, root * radius / RI)
        target = (
            radial[:, None]
            if not m
            else radial[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        )
        # The azimuthal pair has an arbitrary orientation. Test the whole
        # eigenspace against the analytic cosine/sine pair in the mass norm.
        weighted = flow.M @ target
        overlap = (shapes.T @ weighted) ** 2 / np.sum(target * weighted, axis=0)
        select = np.argsort(overlap.sum(axis=1))[-target.shape[1] :]
        freq = SOUND / (2 * np.pi * RI)
        value = np.sqrt(vals[select])
        results[label] = dict(
            continuum_Hz=float(root * freq),
            eigen_Hz=np.sort(value * freq).tolist(),
            relative_error=_max(value / root - 1),
            min_shape_assurance=float(overlap[select].sum(axis=0).min()),
        )
    return results


def breathing_root(mat):
    """First positive axisymmetric plane-strain root x=omega*RI/SOUND."""
    E, nu = mat.E, mat.nu
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    longitudinal = np.sqrt((lam + 2 * mu) / mat.density)
    radii = np.array([1, RO / RI])

    def determinant(x):
        y = x * SOUND / longitudinal

        def column(z0, z1):
            stress = (lam + 2 * mu) * y * z0(y * radii) - 2 * mu * z1(y * radii) / radii
            return np.r_[stress / E, RHO * SOUND**2 / E * x * z1(y)]

        # sigma_rr(RI)+p(RI)=0, sigma_rr(RO)=0, p'(RI)=rho*omega^2*u(RI).
        return np.linalg.det(
            np.column_stack(
                [
                    column(special.j0, special.j1),
                    column(special.y0, special.y1),
                    [special.j0(x), 0.0, special.j1(x)],
                ]
            )
        )

    # Bracket the first sign change below the first rigid radial root.
    grid = np.linspace(1e-4, special.jnp_zeros(0, 1)[0], 100)
    d = np.array([determinant(x) for x in grid])
    i = np.flatnonzero(d[:-1] * d[1:] < 0)[0]
    return optimize.brentq(determinant, grid[i], grid[i + 1], xtol=1e-14)


def _wall_integral(pipe, grid):
    """Independent exact pressure load matrix for the polygon's rectangles."""
    nt, nz = pipe.shape[1:]
    j, k = np.indices((nt, nz)).reshape(2, -1)
    theta = (j + 0.5) * (2 * np.pi / nt)
    normal = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    area = 2 * RI * np.sin(np.pi / nt) * LENGTH / nz
    corner_mass = np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36
    load = area * normal[:, None, :, None] * corner_mass[None, :, None, :]
    theta_id = (j[:, None] + np.array([0, 1, 1, 0])) % nt
    axial_id = k[:, None] + np.array([0, 0, 1, 1])
    solid = pipe.indices[0, theta_id, axial_id]
    fluid = grid.ring[theta_id, axial_id]
    rows = np.broadcast_to((3 * solid[:, :, None] + np.arange(3))[..., None], load.shape)
    cols = np.broadcast_to(fluid[:, None, None, :], load.shape)
    shape = (pipe.points.size, len(grid.points))
    return sparse.coo_matrix((load.ravel(), (rows.ravel(), cols.ravel())), shape=shape).tocsr()


def _breathing_mode(pipe, grid, solid, fluid, E, root):
    """Find the radial pair with a monolithic displacement-pressure eigenproblem."""
    free = solid.free
    K = solid.K[free][:, free] / (E * RI)
    M = solid.M[free][:, free] * (SOUND**2 / (E * RI**3))
    C = _wall_integral(pipe, grid)[free] / RI**2
    # Dimensionless eigenvalue x², unknowns u/RI and p/E. The pressure
    # acceleration equation gives a nonsymmetric generalized mass matrix.
    A = sparse.bmat([[K, -C], [None, fluid.K / RI]], format="csc")
    B = sparse.bmat([[M, None], [(RHO * SOUND**2 / E) * C.T, fluid.M / RI**3]], format="csc")
    shift = root**2
    solve = splu(A - shift * B, permc_spec="MMD_AT_PLUS_A").solve
    op = LinearOperator(A.shape, matvec=lambda v: solve(B @ v), dtype=float)
    vals, modes = eigs(op, k=6, which="LM", v0=np.random.default_rng(2).standard_normal(A.shape[0]))
    target = special.j0(root * np.linalg.norm(grid.points[:, :2], axis=1) / RI)
    P = modes[len(free) :]
    weighted = fluid.M @ P
    overlap = abs(target @ weighted) ** 2 / (
        (target @ (fluid.M @ target)) * np.sum(P.conj() * weighted, axis=0).real
    )
    i = int(np.argmax(overlap))
    value = shift + 1 / vals[i]
    if abs(value.imag) > 1e-9 or value.real <= 0 or overlap[i] < 0.8:
        raise RuntimeError("could not identify the coupled radial mode")
    u = np.zeros(pipe.points.size)
    u[free] = modes[: len(free), i].real
    u = u.reshape(-1, 3)
    ring = pipe.indices[0, :-1, :]
    scale = np.sum(u[ring, :2] * pipe.points[ring, :2], axis=-1).mean() / RI
    return np.sqrt(value.real), u / scale, P[:, i].real / scale, float(overlap[i])


def breathing(nt, samples=48):
    """Free outer wall around a sealed 3-D bore, with full transverse fluid inertia."""
    mat = get_material("al-6061-t6")
    root = breathing_root(mat)
    dt = 2 * np.pi * RI / (root * SOUND * samples)
    pipe = tube(RI, RO, LENGTH, (nt // 8, nt, 2))
    fixed = tube_supports(pipe)
    fixed[:, 2] = True
    solid = Solid(pipe.points, pipe.cells, mat, fixed)
    grid = fill_bore(pipe)
    surface = wet_surface(pipe.points, pipe.patches["bore"])
    empty = Cavity(grid.points, grid.cells, rho=RHO, speed=SOUND, dt=dt)
    root_h, u, p, overlap = _breathing_mode(pipe, grid, solid, empty, mat.E, root)
    omega = root_h * SOUND / RI
    theta = 2 * np.arctan(dt * omega / 2)
    # Initialize at zero displacement and pressure. A sine pressure history
    # corresponds to a cosine potential in the velocity-potential solver.
    amplitude = 0.01
    v0 = amplitude * u
    p_peak = p * (mat.E * amplitude / (RI * omega))
    fluid = Cavity(
        grid.points, grid.cells, surface, rho=RHO, speed=SOUND, dt=dt, phi0=p_peak / (RHO * omega)
    )
    dyn = Newmark(solid, dt)
    system = Coupled(
        dyn,
        dyn.initial(v=v0),
        [Region("bore", fluid, surface)],
        controls=Controls(
            rtol=1e-9, displacement_atol=1e-17, velocity_atol=1e-12, force_atol=1e-12
        ),
    )
    e0 = sum(dyn.energy(system.state)) + fluid.energy()
    drift = err_u = err_p = 0.0
    iterations = 0
    ring = pipe.indices[0, :-1, :]
    radial = pipe.points[ring, :2] / RI
    motion = np.zeros(samples + 1)
    for k in range(1, samples + 1):
        answer = system.advance()
        motion[k] = np.sum(radial * answer.state.u[ring, :2], axis=-1).mean()
        sine = np.sin(k * theta)
        err_u = max(err_u, _max(answer.state.u - (sine / omega) * v0))
        err_p = max(err_p, _max(fluid.pressure - sine * p_peak))
        energy = sum(dyn.energy(answer.state)) + fluid.energy()
        drift = max(drift, abs(energy / e0 - 1))
        iterations = max(iterations, len(answer.history))
    # Estimate the harmonic directly from the accepted wall history using
    # y[k+1]+y[k-1] = 2*cos(angle)*y[k]. This is a single-mode test.
    center = motion[1:-1]
    angle = np.arccos(center @ (motion[2:] + motion[:-2]) / (2 * (center @ center)))
    return dict(
        sectors=nt,
        solid_layers=nt // 8,
        fluid_cells=len(grid.cells),
        continuum_Hz=root * SOUND / (2 * np.pi * RI),
        monolithic_Hz=omega / (2 * np.pi),
        discrete_Hz=theta / (dt * 2 * np.pi),
        coupled_Hz=angle / (dt * 2 * np.pi),
        spatial_error=abs(root_h / root - 1),
        temporal_error=abs(theta / (omega * dt) - 1),
        coupling_frequency_error=abs(angle / theta - 1),
        pressure_shape_assurance=overlap,
        dt_s=dt,
        steps=samples,
        max_iterations=iterations,
        peak_normalized_displacement_error=err_u * omega / _max(v0),
        peak_normalized_pressure_error=err_p / _max(p_peak),
        relative_energy_drift=drift,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                box=[box(level) for level in (1, 2, 4)],
                pulse=[pulse(n, piston=drive) for drive in (True, False) for n in (32, 64, 128)],
                coupled=coupled(),
                cylinder=[cylinder(nt) for nt in (8, 16, 32, 64)],
                breathing=[breathing(nt) for nt in (8, 16, 32, 64)],
                breathing_time=[breathing(16, n) for n in (24, 48, 96)],
            ),
            indent=2,
            allow_nan=False,
        )
    )
