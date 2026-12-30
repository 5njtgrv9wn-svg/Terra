"""Verify the two standard flat-layer cases. See docs/layers.md for the derivation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import expm

# Independent dimensional inputs for the two reference problems in SI.
W = 2 * np.pi * 2
AREA, H, RHO, G, BETA = 0.01**2, 0.005, 1000.0, 10.0, 0.01
G_STAR = G * (1 + 1j * W * BETA)
SHEET_PA = 0.1
DRIVER = 0.002


class Liquid(NamedTuple):
    name: str
    rho: float
    nu: float

    @property
    def viscosity(self):
        return self.rho * self.nu


@dataclass(frozen=True)
class Case:
    kind: str
    n: int
    periods: int = 8
    marker_kernel: str = "roma"

    def __post_init__(self):
        if self.kind not in ("shear", "sandwich"):
            raise ValueError("choose shear or sandwich")
        if self.marker_kernel not in ("roma", "linear"):
            raise ValueError("choose the roma or linear marker kernel")
        step = 16 if self.sheet else 4
        if type(self.n) is not int or self.n < max(8, step) or self.n % step:
            raise ValueError(f"invalid resolution for {self.kind}")
        if type(self.periods) is not int or self.periods < 4:
            raise ValueError("at least four periods are required")

    @property
    def sheet(self):
        return self.kind == "shear"

    @property
    def liquids(self):
        if self.sheet:
            return (Liquid("fluid", 1000, 2.0e-4),)
        return (Liquid("inside", 850, 1.0e-4), Liquid("outside", 1000, 2.0e-4))

    @property
    def depth(self):
        return 0.04 if self.sheet else 0.01

    @property
    def samples(self):
        return 80 * (self.n // 16) ** 2 if self.sheet else 4 * self.n**2

    @property
    def dt(self):
        return 0.5 / self.samples

    @property
    def dx(self):
        return self.depth / self.n

    @property
    def z(self):
        cells = self.n // (4 if self.sheet else 2)
        return np.linspace(0.0, H, cells + 1)

    @property
    def distances(self):
        return self.dx * np.arange(self.n if self.sheet else self.n + 1)

    @property
    def walls(self):
        return [-1] if self.sheet else [0, -1]

    def config(self):
        config = dict(
            kind=self.kind, n=self.n, periods=self.periods, marker_kernel=self.marker_kernel
        )
        if not self.sheet:
            config.update(
                depth_m=self.depth,
                thickness_m=H,
                frequency_Hz=2.0,
                driver_m_s=DRIVER,
                shear_Pa=G,
                density_kg_m3=RHO,
                poisson=0.25,
                damping_s=BETA,
            )
            for liq in self.liquids:
                config[liq.name] = dict(rho_kg_m3=liq.rho, nu_m2_s=liq.nu)
        return config


class Mode(NamedTuple):
    u: np.ndarray  # displacement on solid z planes, from bottom to top
    traction: np.ndarray  # fluid on solid, net over both sides of the sheet
    fluid: np.ndarray  # velocity, one column per physical fluid


def _transfer(rho, compliance, length):
    """Propagate [x velocity, xz shear stress] along the positive z axis."""
    return expm(length * np.array([[0, compliance], [1j * W * rho, 0]]))


def _profile(rho, compliance, initial, offsets):
    return np.array([_transfer(rho, compliance, d) @ initial for d in offsets])


class Stokes:
    """Continuum solution by propagation of velocity and stress through each layer."""

    def __init__(self, case):
        self.case = case
        solid = _transfer(RHO, 1j * W / G_STAR, H)
        if case.sheet:
            liq = case.liquids[0]
            # The fluid starts and ends at the sheet. Use a midpoint state
            # to avoid cancellation of growing and decaying exponentials.
            left, right = [
                _transfer(liq.rho, 1 / liq.viscosity, s * case.depth / 2) for s in (-1, 1)
            ]
            system = [
                [-solid[0, 1], *left[0]],
                [-solid[0, 1], *right[0]],
                [solid[1, 1], *(right[1] - left[1])],
            ]
            base, *mid = np.linalg.solve(system, [0, 0, SHEET_PA])
            self.base = np.array([0, base])
            self.start = [mid]
            self.traction = np.array([(left[1] - right[1]) @ mid])
            self.drive = 0j
        else:
            lower, upper = [
                _transfer(liq.rho, 1 / liq.viscosity, case.depth) for liq in case.liquids
            ]
            system = upper @ solid @ lower
            floor = np.array([0, DRIVER / system[0, 1]])
            self.base = lower @ floor
            top = solid @ self.base
            self.start = [floor, top]
            self.traction = np.array([-self.base[1], top[1]])
            self.drive = (upper @ top)[1]

    def solid(self, z):
        return _profile(RHO, 1j * W / G_STAR, self.base, z)

    def fluid(self, index, distances):
        liq = self.case.liquids[index]
        if self.case.sheet:
            z = distances - self.case.depth / 2
        elif index == 0:
            z = self.case.depth - distances
        else:
            z = distances
        return _profile(liq.rho, 1 / liq.viscosity, self.start[index], z)

    def mode(self):
        c = self.case
        v = [self.fluid(i, c.distances)[:, 0] for i in range(len(c.liquids))]
        return Mode(self.solid(c.z)[:, 0] / (1j * W), self.traction, np.column_stack(v))

    def energy(self):
        """Independent spatial quadrature of continuum cycle means and interface work."""
        c = self.case
        x, weights = np.polynomial.legendre.leggauss(48)
        velocity, stress = self.solid((x + 1) * H / 2).T
        w = AREA * H * weights / 2
        ke = RHO / 4 * (w @ abs(velocity) ** 2)
        elastic = G / 4 * (w @ abs(stress / G_STAR) ** 2)
        wall = self.solid(np.array([0, H]))[c.walls, 0]
        fluid_ke, dissipation = [], []
        w = AREA * c.depth * weights / 2
        for j, liq in enumerate(c.liquids):
            velocity, stress = self.fluid(j, (x + 1) * c.depth / 2).T
            fluid_ke.append(liq.rho / 4 * (w @ abs(velocity) ** 2))
            dissipation.append((w @ abs(stress) ** 2) / (2 * liq.viscosity))
        return _budget(c, wall, self.traction, self.drive, ke, elastic, fluid_ke, dissipation, W)


def _stencil(c, kernel, offset=0.0):
    size = c.n if c.sheet else 2 * c.n
    stencil = np.eye(size, 1)
    if kernel == "roma" and offset == 0:
        stencil[[0, 1, -1], 0] = [2 / 3, 1 / 6, 1 / 6]
    elif kernel == "linear" and 0 <= offset <= 1:
        stencil[:2, 0] = [1 - offset, offset]
    else:
        raise ValueError("unsupported kernel or wall offset")
    if not c.sheet:
        stencil = np.column_stack([stencil, np.roll(stencil, c.n, axis=0)])
    return stencil


def _mobility(c, liq, kernel, offset=0.0):
    """Velocity at each plane per unit correction, then at the marker planes.

    For the regularized collision only two moments are needed in planar shear.
    The plane projection keeps the xz moment and changes x momentum.
    """
    stencil = _stencil(c, kernel, offset)
    wave = 2 * np.pi * np.fft.fftfreq(len(stencil))
    keep = 1 - 1 / (0.5 + 3 * liq.nu * c.dt / c.dx**2)
    lag = np.exp(-1j * W * c.dt)
    # Eliminate the xz moment from (I - lag * stream_collide).
    a = 1 - lag * (2 + np.cos(wave)) / 3
    d = 1 - lag * keep * np.cos(wave)
    response = d / (a * d + keep * (lag * np.sin(wave)) ** 2 / 3)
    planes = np.fft.ifft(np.fft.fft(stencil, axis=0) * response[:, None], axis=0)
    return planes, stencil.T @ planes


def mobility_bias(c, liq, kernel, offset=0.0):
    """Coefficient of dx/viscosity in the periodic plane's self-mobility error.

    Both comparisons apply unit load to one plane only. A mirrored channel
    sends half this load to each side. Report the full-box coefficient here.
    """
    _, mobility = _mobility(c, liq, kernel, offset)
    actual = c.dt / (liq.rho * c.dx) * mobility[0, 0]
    q = np.sqrt(1j * W / liq.nu)
    length = c.depth if c.sheet else 2 * c.depth
    exact = 1 / (2 * liq.viscosity * q * np.tanh(q * length / 2))
    measured = (actual - exact) * liq.viscosity / c.dx
    lattice_nu = liq.nu * c.dt / c.dx**2
    nodal = 1.5 * lattice_nu - 0.25
    product = offset * (1 - offset)
    limit = nodal / 2 - 5 / 18 if kernel == "roma" else (1 - 2 * product) * nodal - product
    return dict(real=measured.real, imag=measured.imag, limit=limit)


def _solid(c):
    """Mass and stiffness per area for uniform tangential displacement."""
    dz = H / (len(c.z) - 1)
    stiffness = np.zeros((len(c.z), len(c.z)))
    mass = np.zeros_like(stiffness)
    for j in range(len(c.z) - 1):
        stiffness[j : j + 2, j : j + 2] += G / dz * np.array([[1, -1], [-1, 1]])
        mass[j : j + 2, j : j + 2] += RHO * dz / 6 * np.array([[2, 1], [1, 2]])
    if c.sheet:
        return stiffness[1:, 1:], mass[1:, 1:]
    return stiffness, mass


def discrete(c, kernel=None):
    """Harmonic limit for planar regularized ASTRA, consistent bricks and Newmark."""
    wd = 2 * np.tan(W * c.dt / 2) / c.dt
    k, m = _solid(c)
    dynamic = (1 + 1j * wd * BETA) * k - wd**2 * m
    load = np.zeros(len(k), complex)
    if c.sheet:
        load[-1] = SHEET_PA
    responses = []
    for liq, node in zip(c.liquids, c.walls):
        planes, mobility = _mobility(c, liq, kernel or c.marker_kernel)
        scale = liq.rho * c.dx / c.dt * (1 if c.sheet else 0.5)
        base = np.zeros(len(mobility), complex)
        if liq.name == "outside":
            base[1] = DRIVER
        # Impulse on fluid = constant part + coefficient * wall displacement.
        correction = np.linalg.solve(
            mobility, np.column_stack([base, 1j * wd * np.eye(len(base))[0]])
        )
        load[node] -= scale * correction[0, 0]
        dynamic[node, node] += scale * correction[0, 1]
        responses.append((planes, correction, scale))
    u = np.linalg.solve(dynamic, load)
    if c.sheet:
        u = np.r_[0, u]
    traction, fluid = [], []
    for node, (planes, correction, scale) in zip(c.walls, responses):
        impulse = correction @ [1, u[node]]
        traction.append(-scale * impulse[0])
        fluid.append((planes @ impulse)[: len(c.distances)])
    return Mode(u, np.array(traction), np.column_stack(fluid))


def replay(c):
    """Eliminate the fluid impulses before solving for the new solid acceleration.

    This diagnostic has one degree of freedom per moving solid plane and two
    moments per fluid plane. It uses no Terra or ASTRA solver routines.
    """
    stencil = _stencil(c, c.marker_kernel)
    norm = stencil[:, 0] @ stencil[:, 0]
    rho = np.array([liq.rho for liq in c.liquids])
    nu = np.array([liq.nu for liq in c.liquids])
    keep = (1 - 1 / (0.5 + 3 * nu * c.dt / c.dx**2))[:, None]
    resistance = rho * c.dx / (c.dt * norm) * (1 if c.sheet else 0.5)
    h = c.dt / 2
    nodes = np.array(c.walls)
    k, m = _solid(c)
    dynamic = m + (h**2 + h * BETA) * k
    dynamic[nodes, nodes] += h * resistance
    solve = np.linalg.solve(dynamic, np.eye(len(k)))
    u, v, a = np.zeros((3, len(k)))
    velocity, stress = np.zeros((2, len(rho), len(stencil)))
    target = np.zeros((len(rho), stencil.shape[1]))
    n = c.samples
    times = np.arange(1, n * c.periods + 1) / n
    forcing = 0.5 * (1 - np.cos(np.pi * np.minimum(1, times / 2))) * np.cos(2 * np.pi * times)
    trace = np.empty((len(times), 2 * len(nodes)))
    solid_cycle = np.zeros((n, len(c.z)))
    fluid_cycle = np.empty((n, len(c.distances), len(rho)))
    for i, drive in enumerate(forcing):
        up = np.roll(velocity / 6 + stress / 2, 1, axis=1)
        down = np.roll(velocity / 6 - stress / 2, -1, axis=1)
        predictor = 2 * velocity / 3 + up + down
        stress = keep * (up - down)
        vp = v + h * a
        upred = u + h * (v + vp)
        target[:, 0] = vp[nodes]
        if not c.sheet:
            target[1, 1] = DRIVER * drive
        jump = target - predictor @ stencil
        rhs = -(k @ (upred + BETA * vp))
        rhs[nodes] -= resistance * jump[:, 0]
        if c.sheet:
            rhs[-1] += SHEET_PA * drive
        a = solve @ rhs
        u, v = upred + h**2 * a, vp + h * a
        jump[:, 0] += h * a[nodes]
        velocity = predictor + jump @ stencil.T / norm
        trace[i, : len(nodes)] = u[nodes]
        trace[i, len(nodes) :] = -resistance * jump[:, 0]
        j = i - len(times) + n
        if j >= 0:
            solid_cycle[j, -len(u) :] = u
            fluid_cycle[j] = velocity[:, : fluid_cycle.shape[1]].T
    mode = Mode(_fit(solid_cycle), _fit(trace[-n:, len(nodes) :]), _fit(fluid_cycle))
    return trace, mode


def _budget(c, wall, traction, drive, ke, elastic, fluid_ke, loss, frequency):
    solid_loss = 2 * BETA * frequency**2 * elastic
    wall_work = AREA / 2 * (traction * wall.conj()).real
    supply = AREA / 2 * (SHEET_PA * wall[0].real if c.sheet else DRIVER * drive.real)
    solid_net = sum(wall_work) + (supply if c.sheet else 0)
    result = dict(
        elastic_J=elastic,
        kinetic_J=ke,
        damping_W=solid_loss,
        supply_W=supply,
        solid_residual_W=solid_net - solid_loss,
        total_residual_W=supply - solid_loss - sum(loss),
    )
    for j, liq in enumerate(c.liquids):
        result[liq.name] = dict(
            kinetic_J=fluid_ke[j],
            viscous_W=loss[j],
            to_solid_W=wall_work[j],
        )
    return result


def _integral_square(values, spacing):
    """Integral of |v|² for a piecewise-linear complex phasor."""
    left, right = values[:-1], values[1:]
    return spacing / 3 * np.sum(abs(left) ** 2 + abs(right) ** 2 + (left.conj() * right).real)


def harmonic_budget(c, mode):
    """Cycle means reconstructed from the archived fundamental, in physical units."""
    wd = 2 * np.tan(W * c.dt / 2) / c.dt
    dz = H / (len(mode.u) - 1)
    v = 1j * wd * mode.u
    ke = RHO * AREA / 4 * _integral_square(v, dz)
    elastic = G * AREA / (4 * dz) * sum(abs(np.diff(mode.u)) ** 2)
    fluid_ke, loss = [], []
    drive = 0j
    for j, liq in enumerate(c.liquids):
        field = mode.fluid[:, j]
        if c.sheet:
            field = np.r_[field, field[0]]
        fluid_ke.append(liq.rho * AREA / 4 * _integral_square(field, c.dx))
        loss.append(liq.viscosity * AREA / (2 * c.dx) * sum(abs(np.diff(field)) ** 2))
        if liq.name == "outside":
            # Plate force is absent from the archive. Infer it from the change
            # in total fluid momentum and the recorded opposite interface load.
            momentum = liq.rho * c.dx * sum((field[1:] + field[:-1]) / 2)
            drive = mode.traction[j] - np.expm1(-1j * W * c.dt) / c.dt * momentum
    return _budget(c, v[c.walls], mode.traction, drive, ke, elastic, fluid_ke, loss, wd)


def discrete_budget(c, mode):
    """Steady power split from the plane fields, independent of gradient quadrature.

    Recover the predictor by streaming the two moments. This uses the periodic
    solution, so there is no net change in stored energy over the cycle.
    """
    lag = np.exp(-1j * W * c.dt)
    midpoint = np.cos(W * c.dt / 2) ** 2
    vs = 2j * np.tan(W * c.dt / 2) / c.dt * mode.u
    damping = AREA * BETA * G * midpoint * sum(abs(np.diff(vs)) ** 2) / (2 * c.z[1])
    supply = AREA / 2 * midpoint * SHEET_PA * vs[-1].real if c.sheet else 0.0
    stencil = _stencil(c, c.marker_kernel)
    wave = 2 * np.pi * np.fft.fftfreq(len(stencil))
    total = damping
    result = dict(damping_W=damping)
    for j, (node, liq) in enumerate(zip(c.walls, c.liquids)):
        u = mode.fluid[:, j]
        if not c.sheet:
            u = np.r_[u, u[-2:0:-1]]
        keep = 1 - 1 / (0.5 + 3 * liq.nu * c.dt / c.dx**2)
        factor = -1j * keep * lag * np.sin(wave) / (3 * (1 - keep * lag * np.cos(wave)))
        p = np.fft.ifft(factor * np.fft.fft(u))
        star = lag * (2 * u / 3 + np.roll(u / 6 + p / 2, 1) + np.roll(u / 6 - p / 2, -1))
        jump = u - star
        correction = stencil.T @ jump / (stencil[:, 0] @ stencil[:, 0])
        scale = liq.rho * c.dx / c.dt * (1 if c.sheet else 0.5)
        predictor = scale * AREA / 4 * sum(abs(u) ** 2 - abs(star) ** 2)
        projection = scale * AREA / 4 * sum(abs(jump) ** 2)
        endpoint = AREA / 2 * (mode.traction[j] * vs[node].conj()).real
        mismatch = (1 - midpoint) * endpoint
        total += predictor + projection + mismatch
        if liq.name == "outside":
            supply = scale * AREA / 2 * DRIVER * correction[-1].real
        result[liq.name] = dict(
            predictor_loss_W=predictor,
            projection_loss_W=projection,
            endpoint_to_solid_W=endpoint,
            time_quadrature_W=mismatch,
            recovered_traction_error=abs(-scale * correction[0] / mode.traction[j] - 1),
            unsupported_impulse_fraction=_relative(jump, stencil @ correction),
        )
    return dict(**result, supply_W=supply, residual_W=supply - total)


def _relative(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def _fit(values):
    """The first saved sample of a period is at phase 2π/N, not zero."""
    n = len(values)
    return np.fft.rfft(values, axis=0)[1] * (2 / n) * np.exp(-2j * np.pi / n)


def _velocities(u, dt):
    """Invert Newmark's displacement update from rest, allowing startup drift."""
    sign = np.where(np.arange(len(u)) % 2, -1, 1)
    delta = np.diff(u, prepend=0)
    return (2 / dt) * sign * np.cumsum(sign * delta)


def _scalar(value, target, previous):
    return dict(
        amplitude=abs(value),
        exact_amplitude=abs(target),
        phase_deg=np.angle(value, deg=True),
        exact_phase_deg=np.angle(target, deg=True),
        complex_error=abs(value / target - 1),
        phase_error_deg=np.angle(value / target, deg=True),
        last_period_change=abs(value / previous - 1),
    )


def errors(c, value, target):
    result = dict(solid=_relative(value.u, target.u))
    for j, (liq, node) in enumerate(zip(c.liquids, c.walls)):
        result[liq.name] = dict(
            wall=abs(value.u[node] / target.u[node] - 1),
            traction=abs(value.traction[j] / target.traction[j] - 1),
            velocity=_relative(value.fluid[:, j], target.fluid[:, j]),
        )
    return result


def _history(path, c):
    with (path / "history.csv").open() as file:
        names = file.readline().strip().split(",")
        data = np.loadtxt(file, delimiter=",", ndmin=2)
    hist = dict(zip(names, data.T))
    count = c.periods * c.samples
    if (
        len(data) != count
        or not np.isfinite(data).all()
        or not np.array_equal(hist["step"], np.arange(1, count + 1))
        or not np.allclose(hist["time_s"], c.dt * hist["step"], atol=1e-13, rtol=1e-12)
        or np.min(hist["ratio"]) < 0
        or np.max(hist["ratio"]) > 1
    ):
        raise ValueError("expected complete, converged time steps")
    keys = (
        ["wall_m", "force_Pa"]
        if c.sheet
        else ["inner_m", "outer_m", "inner_traction_Pa", "outer_traction_Pa"]
    )
    signal = np.column_stack([hist[k] for k in keys])
    return hist, signal, _fit(signal[-2 * c.samples : -c.samples]), _fit(signal[-c.samples :])


def _archive(path, c, current, exact):
    """Ignore the bundled exact fields when constructing the reference."""
    with np.load(path / "amplitudes.npz") as data:
        if c.sheet:
            z, xi = data["solid_z"] + H, data["fluid_z"]
            measured, fluid = data["solid"], data["fluid"][:, None]
        else:
            z, xi = data["solid_z_m"], data["fluid_distance_m"]
            measured, fluid = data["solid_m"], data["fluid_m_s"]
            if _relative(data["traction_Pa"], current[2:]) > 1e-9:
                raise ValueError("traction phasor differs from history")
    levels, ids, counts = np.unique(z, return_inverse=True, return_counts=True)
    if (
        not np.allclose(levels, c.z, rtol=1e-12, atol=1e-14)
        or not np.all(counts == 25)
        or not np.allclose(xi, c.distances, rtol=1e-12, atol=1e-14)
        or not np.isfinite(measured).all()
        or not np.isfinite(fluid).all()
        or measured.shape != z.shape
        or fluid.shape != exact.fluid.shape
    ):
        raise ValueError("unexpected field or geometry in amplitudes.npz")
    planes = np.array([measured[ids == i].mean() for i in range(len(levels))])
    if _relative(planes[c.walls], current[: len(c.walls)]) > 1e-9:
        raise ValueError("wall motion differs from history")
    mode = Mode(planes, current[len(c.walls) :], fluid)
    return mode, _relative(measured, exact.u[ids]), _relative(measured, planes[ids])


def _snapshot_check(path, c, hist, mode):
    """Cross-check harmonic energies against the sandwich's 32 actual snapshots."""
    with np.load(path / "fields.npz") as data:
        step = data["step"]
        if not np.array_equal(
            step, len(hist["step"]) - c.samples + np.arange(1, 33) * c.samples // 32
        ):
            raise ValueError("expected 32 equally spaced snapshots of the last period")
        volume, velocity = data["volume"], data["v"][:, :, 0]
        z = data["points"][:, 2]
        means = np.array([velocity[:, np.isclose(z, plane)].mean(axis=1) for plane in c.z]).T
        elastic = data["energy_density"] @ volume
        fluid_mode = _fit(data["fluid_velocity"]).T
    kinetic = np.array([AREA * RHO / 2 * _integral_square(v, c.z[1]) for v in means])
    defect = np.max(abs(hist["energy_defect_J"]))
    return dict(
        mean_elastic_J=np.mean(elastic),
        mean_kinetic_J=np.mean(kinetic),
        peak_work_defect_J=defect,
        defect_over_peak_sampled_energy=defect / np.max(elastic + kinetic),
        fluid_phasor_vs_all_steps=_relative(fluid_mode, mode.fluid),
    )


def compare(run, *, replay_history=False):
    """Compare an ordinary completed Terra archive with the two independent models."""
    path = Path(run)
    raw = json.loads((path / "case.json").read_text())
    c = Case(raw["kind"], raw["n"], raw.get("periods", 8), raw.get("marker_kernel", "roma"))
    expected = c.config()
    if any(expected.get(k) != v or k not in expected for k, v in raw.items()):
        raise ValueError(
            "use the reference configuration, varying only n, periods and marker_kernel"
        )
    status = json.loads((path / "status.json").read_text())
    if status["status"] != "complete" or status["samples"] != c.periods * c.samples:
        raise ValueError("expected a completed Terra run")
    summary = json.loads((path / "summary.json").read_text())
    meta = json.loads((path / "metadata.json").read_text())
    if any(doc.get("marker_kernel", "roma") != c.marker_kernel for doc in (summary, meta)):
        raise ValueError("marker kernel disagrees with the archived case")
    grid = [c.n // 4, c.n // 4, c.n] if c.sheet else [c.n, c.n, 2 * c.n]
    if (
        meta["grid" if c.sheet else "grid_per_fluid"] != grid
        or meta["solid_cells" if c.sheet else "solid_shape"] != [4, 4, len(c.z) - 1]
        or not np.allclose([meta["dt_s"], meta["dx_m"]], [c.dt, c.dx], rtol=1e-12, atol=0)
    ):
        raise ValueError("archived mesh or time step disagrees with the reference problem")
    ref = Stokes(c)
    exact = ref.mode()
    hist, signal, previous, current = _history(path, c)
    mode, full_error, spread = _archive(path, c, current, exact)
    limits = {kernel: discrete(c, kernel) for kernel in ("roma", "linear")}
    result = dict(
        run=path.name,
        kind=c.kind,
        marker_kernel=c.marker_kernel,
        astra_sha256=meta["astra_sha256"],
        n=c.n,
        periods=c.periods,
        dt_s=c.dt,
        dx_m=c.dx,
        steps=len(hist["step"]),
        full_solid_error=full_error,
        solid_departure_from_plane_mean=spread,
        max_ratio=np.max(hist["ratio"]),
        max_iterations=int(np.max(hist["iterations"])),
        max_slip_m_s=summary["slip_max_m_s" if c.sheet else "max_slip_m_s"],
        continuum_error=errors(c, mode, exact),
        departure_from_discrete=errors(c, mode, limits[c.marker_kernel]),
        steady_limit_errors={k: errors(c, solution, exact) for k, solution in limits.items()},
        continuum=ref.energy(),
        reconstructed=harmonic_budget(c, mode),
        discrete_steady=discrete_budget(c, limits[c.marker_kernel]),
    )
    if not c.sheet:
        result["snapshots"] = _snapshot_check(path, c, hist, mode)
        result["mirror_mismatch_m_s"] = summary["mirror_mismatch_m_s"]
    if replay_history:
        predicted, unsteady = replay(c)
        result["departure_from_replay"] = errors(c, mode, unsteady)
        result["history_relative_l2"] = {
            f"{liq.name}_{name}": _relative(signal[:, index], predicted[:, index])
            for j, liq in enumerate(c.liquids)
            for index, name in [(j, "wall"), (len(c.walls) + j, "traction")]
        }
    for j, (liq, node) in enumerate(zip(c.liquids, c.walls)):
        velocity = mode.fluid[:, j]
        neighbor = velocity[-1] if c.sheet else velocity[1]
        projected = (
            (neighbor + 4 * velocity[0] + velocity[1]) / 6
            if c.marker_kernel == "roma"
            else velocity[0]
        )
        wall = _fit(_velocities(signal[:, j], c.dt)[-c.samples :])
        result[liq.name] = dict(
            displacement_m=_scalar(mode.u[node], exact.u[node], previous[j]),
            traction_Pa=_scalar(mode.traction[j], exact.traction[j], previous[len(c.walls) + j]),
            nearest_plane_vs_wall=abs(velocity[0] / wall - 1),
            gather_vs_wall=abs(projected / wall - 1),
            roma_bias=mobility_bias(c, liq, "roma"),
            linear_bias=mobility_bias(c, liq, "linear"),
            half_plane_linear_bias=mobility_bias(c, liq, "linear", 0.5),
        )
    return result


def _baseline(kind, row):
    """Use saved coarse validation errors only for estimating convergence order."""
    if kind == "shear":
        return row["planes"], dict(
            solid=row["full_solid_error"],
            fluid=dict(
                wall=row["wall_complex_error"],
                traction=row["stress_error"],
                velocity=row["fluid_velocity_error"],
            ),
        )
    data = dict(solid=row["solid_error"])
    for key in ("inside", "outside"):
        data[key] = dict(
            wall=row[key]["complex_motion_error"],
            traction=row[key]["traction_error"],
            velocity=row[key]["velocity_error"],
        )
    return row["n"], data


def _order(coarse, fine, factor):
    if isinstance(coarse, dict):
        return {k: _order(v, fine[k], factor) for k, v in coarse.items()}
    if min(coarse, fine) <= 0:
        return None
    return np.log(coarse / fine) / np.log(factor)


def convergence(results, baseline=None):
    records = {}
    for row in results:
        kind = row["kind"]
        if row["periods"] != 8:
            continue
        rows = records.setdefault((kind, row["marker_kernel"]), {})
        if row["n"] in rows:
            raise ValueError("duplicate kind, kernel and resolution in order estimate")
        rows[row["n"]] = dict(row["continuum_error"], solid=row["full_solid_error"])
    if baseline is not None:
        for (kind, kernel), rows in records.items():
            for raw in baseline[kind]:
                if raw.get("marker_kernel", "roma") != kernel:
                    continue
                n, errors = _baseline(kind, raw)
                rows.setdefault(n, errors)
    orders = {}
    for (kind, kernel), runs in records.items():
        levels = sorted(runs)
        orders.setdefault(kind, {})[kernel] = [
            dict(coarse=a, fine=b, order=_order(runs[a], runs[b], b / a))
            for a, b in zip(levels, levels[1:])
        ]
    return orders


def plot(paths, results, destination):
    """Show both kernel refinements and the finest common two-fluid profiles."""
    if __package__:
        from . import figures as art
    else:
        import figures as art

    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator, ScalarFormatter

    selected = {
        (r["kind"], r["marker_kernel"], r["n"]): (path, r)
        for path, r in zip(paths, results)
        if r["periods"] == 8
    }
    colors = {"roma": art.RED, "linear": art.TEAL}
    levels = {}
    for kind in ("shear", "sandwich"):
        levels[kind] = sorted({n for k, _, n in selected if k == kind})
        if any(not any((kind, k, n) in selected for n in levels[kind]) for k in colors):
            raise ValueError("plot requires both kernels for each eight-period problem")
    common = [n for n in levels["sandwich"] if all(("sandwich", k, n) in selected for k in colors)]
    if not common:
        raise ValueError("plot requires matched sandwich resolutions")
    art.style()
    fig, axes = art.plt.subplots(2, 3, figsize=(11.6, 8.4))
    fig.subplots_adjust(left=0.083, right=0.967, bottom=0.085, top=0.775, wspace=0.32, hspace=0.78)
    art._heading(
        fig,
        "Oscillatory shear through a solid",
        "Coupled ASTRA and Terra   /   2 Hz forcing   /   complex errors against the continuum solution after eight periods",
    )
    handles = [
        Line2D([], [], color=colors["roma"], lw=3, label="Roma"),
        Line2D([], [], color=colors["linear"], lw=3, label="Linear"),
        Line2D([], [], color=art.DARK, marker="o", mfc="white", label="Wall motion"),
        Line2D([], [], color=art.DARK, ls="--", marker="s", mfc="white", label="Fluid traction"),
        Line2D([], [], color=art.DARK, ls=":", lw=2.2, label="Continuum profile"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.055, 0.858), ncol=5)
    for panel, (face, title) in zip(
        axes[0],
        [("fluid", "Two-sided sheet"), ("inside", "Inside wall"), ("outside", "Outside wall")],
    ):
        kind = "shear" if face == "fluid" else "sandwich"
        for kernel, color in colors.items():
            ns = [n for n in levels[kind] if (kind, kernel, n) in selected]
            for metric, symbol, style in [("wall", "o", "-"), ("traction", "s", "--")]:
                yy = [
                    100 * selected[kind, kernel, n][1]["continuum_error"][face][metric] for n in ns
                ]
                panel.loglog(
                    ns,
                    yy,
                    color=color,
                    marker=symbol,
                    ls=style,
                    mfc="white",
                    mew=1.4,
                    ms=5,
                )
        panel.set_xticks(levels[kind], levels[kind])
        panel.xaxis.set_minor_locator(NullLocator())
        lo, hi = panel.get_ylim()
        panel.set(
            title=title,
            xlabel="Fluid planes" if kind == "shear" else "Cells per channel depth",
            ylim=(min(lo, 0.5), max(hi, 70)),
        )
        lo, hi = panel.get_ylim()
        ticks = [
            m * 10.0**k
            for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))))
            for m in (1, 2, 5)
        ]
        panel.set_yticks([t for t in ticks if lo < t < hi])
        panel.yaxis.set_major_formatter(ScalarFormatter())
    axes[0, 0].set_ylabel("Relative error  (%)")
    c = Case("sandwich", max(common))
    ref = Stokes(c)
    fig.text(
        0.06,
        0.415,
        f"Velocity amplitude from fixed to driven plate   /   {c.n} cells per fluid depth",
        fontsize=12,
        color=art.DARK,
        fontweight="bold",
    )
    s = np.linspace(0, c.depth, 201)
    z = np.linspace(0, H, 101)
    profiles = [
        (c.depth - s, ref.fluid(0, s)[:, 0]),
        (c.depth + z, ref.solid(z)[:, 0]),
        (c.depth + H + s, ref.fluid(1, s)[:, 0]),
    ]
    for panel, (x, y), label in zip(axes[1], profiles, ["Inner fluid", "Solid", "Outer fluid"]):
        panel.plot(x * 1000, abs(y) * 1000, ls=":", lw=2.5, color=art.DARK)
        panel.set_xticks(1000 * np.linspace(min(x), max(x), 6))
        panel.set(title=label, xlabel="Position  (mm)")
    for kernel, color in colors.items():
        path, _ = selected["sandwich", kernel, c.n]
        with np.load(path / "amplitudes.npz") as data:
            fluid = data["fluid_m_s"]
            vel = np.array(
                [data["solid_m"][np.isclose(data["solid_z_m"], zi)].mean() for zi in c.z]
            )
        vel *= 2j * np.tan(W * c.dt / 2) / c.dt
        samples = [
            (c.depth - c.distances, fluid[:, 0]),
            (c.depth + c.z, vel),
            (c.depth + H + c.distances, fluid[:, 1]),
        ]
        for panel, (x, y) in zip(axes[1], samples):
            panel.plot(x * 1000, abs(y) * 1000, color=color, marker="o", mfc="white", ms=4, lw=1.25)
    axes[1, 0].set_ylabel("Speed amplitude  (mm/s)")
    art._save(fig, destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="launch serial Terra simulations in new directories")
    run.add_argument("root", type=Path, help="parent directory for layer-KIND-N")
    run.add_argument("--shear", nargs="+", type=int, default=[])
    run.add_argument("--sandwich", nargs="+", type=int, default=[])
    run.add_argument("--marker-kernel", choices=("roma", "linear"), default="roma")
    report = sub.add_parser("compare", help="analyze completed runs without launching ASTRA")
    report.add_argument("paths", nargs="+", type=Path)
    report.add_argument(
        "--baseline", type=Path, help="optional terra validate --astra comparisons.json"
    )
    report.add_argument(
        "--replay",
        action="store_true",
        help="also compare all time steps with a direct plane solve",
    )
    report.add_argument("--out", type=Path, help="new JSON file for the report, default stdout")
    report.add_argument(
        "--plot", type=Path, help="new PNG for matched refinements (requires Matplotlib)"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            from terra.cli import execute

            cases = [
                Case(kind, n, marker_kernel=args.marker_kernel)
                for kind in ("shear", "sandwich")
                for n in getattr(args, kind)
            ]
            if not cases:
                raise ValueError("specify one or both of --shear and --sandwich")
            suffix = "-linear" if args.marker_kernel == "linear" else ""
            paths = [args.root / f"layer-{c.kind}{suffix}-{c.n}" for c in cases]
            if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
                raise ValueError("all run directories must be distinct and new")
            for path, c in zip(paths, cases):
                print(f"Running {path}", flush=True)
                execute(c.config(), path)
            return
        targets = [p.resolve() for p in (args.out, args.plot) if p is not None]
        if len(set(targets)) != len(targets) or any(p.exists() for p in targets):
            raise ValueError("output paths must be distinct and new")
        results = [compare(path, replay_history=args.replay) for path in args.paths]
        baseline = json.loads(args.baseline.read_text()) if args.baseline else None
        result = dict(runs=results, eight_period_orders=convergence(results, baseline))
        data = json.dumps(result, indent=2, allow_nan=False)
        if args.plot:
            plot(args.paths, results, args.plot)
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
        else:
            print(data)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
