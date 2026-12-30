"""Transmission through a solid layer between two independent viscous fluids.

A tangentially driven outer wall excites its fluid, the elastic solid and
finally the second fluid. A reflection gives one periodic ASTRA box per
channel. Each box has its own populations, viscosity and density. The
reflection is valid for this flat, in-plane-uniform tangential motion only.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from .coupling import Controls, Coupled, Region
from .interface import FlowAdapter
from .materials import Material
from .mesh import block
from .output import write_vtu
from .shear import _marker_options
from .solid import Newmark, Solid
from .wing import _astra_sources, astra_module


@dataclass(frozen=True)
class Liquid:
    rho_kg_m3: float
    nu_m2_s: float

    def __post_init__(self):
        if not 0 < self.rho_kg_m3 < np.inf or not 0 < self.nu_m2_s < np.inf:
            raise ValueError("positive density and viscosity required")


@dataclass(frozen=True)
class Layer:
    """A square periodic patch with equal physical channel depths."""

    n: int = 8  # sites per fluid depth in each physical channel
    periods: int = 8
    depth_m: float = 0.01
    thickness_m: float = 0.005
    frequency_Hz: float = 2.0
    driver_m_s: float = 0.002
    shear_Pa: float = 10.0
    density_kg_m3: float = 1000.0
    poisson: float = 0.25
    damping_s: float = 0.01
    inside: Liquid = Liquid(850.0, 1.0e-4)
    outside: Liquid = Liquid(1000.0, 2.0e-4)

    def __post_init__(self):
        if (
            type(self.n) is not int
            or self.n < 8
            or self.n % 4
            or type(self.periods) is not int
            or self.periods < 4
        ):
            raise ValueError("use n = 8, 12, 16, ... and at least four periods")
        required = (
            self.depth_m,
            self.thickness_m,
            self.shear_Pa,
            self.density_kg_m3,
            self.driver_m_s,
            self.frequency_Hz,
        )
        if (
            not np.isfinite(required).all()
            or min(required) <= 0
            or not -1 < self.poisson < 0.5
            or not 0 <= self.damping_s < np.inf
        ):
            raise ValueError("invalid shear layer parameters")
        for name in ("inside", "outside"):
            obj = getattr(self, name)
            if not isinstance(obj, Liquid):
                object.__setattr__(self, name, Liquid(**obj))
        if self.driver_m_s * self.dt / self.dx > 0.06:
            raise ValueError("decrease the plate speed or increase resolution")

    @property
    def omega(self):
        return 2 * np.pi * self.frequency_Hz

    @property
    def dx(self):
        return self.depth_m / self.n

    @property
    def samples(self):
        return 4 * self.n**2

    @property
    def dt(self):
        return 1.0 / (self.frequency_Hz * self.samples)


def exact(c, z, xi):
    """Complex phasors at solid z and fluid distances xi from each interface."""
    w, h, H = c.omega, c.thickness_m, c.depth_m
    g = c.shear_Pa * (1.0 + 1j * w * c.damping_s)
    k = w * np.sqrt(c.density_kg_m3 / g)
    # Traction to sustain the two displacements, with opposing outward normals.
    d = np.cos(k * h)
    stiffness = (g * k / np.sin(k * h)) * np.array([[d, -1.0], [-1.0, d]])
    rho = np.array([c.inside.rho_kg_m3, c.outside.rho_kg_m3])
    nu = np.array([c.inside.nu_m2_s, c.outside.nu_m2_s])
    q = np.sqrt(1j * w / nu)
    impedance = rho * nu * q / np.tanh(q * H)
    drive = np.array([0.0, c.driver_m_s])
    traction0 = rho * nu * q * drive / np.sinh(q * H)
    u = np.linalg.solve(stiffness + 1j * w * np.diag(impedance), traction0)
    stress = stiffness @ u
    motion = (u[0] * np.sin(k * (h - z)) + u[1] * np.sin(k * z)) / np.sin(k * h)
    velocity = (
        (1j * w * u) * np.sinh(np.outer(H - xi, q)) + drive * np.sinh(np.outer(xi, q))
    ) / np.sinh(H * q)
    return u, stress, motion, velocity


class MirroredChannel(FlowAdapter):
    """Use only the physical half of the mirrored solution and integrated reaction."""

    def __init__(self, flow, side, height, surface, driver, omega):
        self.flow, self.dt = flow, flow.dt
        self.surface = surface
        self.sign = side
        self.drive, self.omega = driver, omega
        self.plate = surface.reference + np.array([0.0, 0.0, side * height])
        self.areas = np.tile(surface.area, 2)
        self.count = surface.count
        self._speed = self._x = 0.0
        self._trial = None

    @property
    def step(self):
        return self.flow.step

    def trial(self, positions, velocities, areas):
        t = (self.step + 1) * self.dt
        ramp = 0.5 * (1.0 - np.cos(min(np.pi, t * self.omega / 4)))
        speed = ramp * self.drive * np.cos(self.omega * t)
        x = self._x + self.dt * 0.5 * (speed + self._speed)
        self.areas[: self.count] = areas
        xyz = np.vstack([positions, self.plate + [x, 0.0, 0.0]])
        velocity = np.vstack([velocities, np.broadcast_to([speed, 0.0, 0.0], velocities.shape)])
        f = self.flow.trial(xyz, velocity, self.areas)
        self._trial = x, speed
        return 0.5 * f[: self.count]

    def commit(self):
        self.flow.commit()
        self._x, self._speed = self._trial
        self._trial = None

    def rollback(self):
        self.flow.rollback()
        self._trial = None

    def profile(self):
        plane = self.flow.fields()["velocity"][..., 0].mean(axis=(0, 1))
        n = len(plane) // 2
        physical = self.sign * np.arange(n + 1)
        return plane[physical], np.max(abs(plane[physical] - plane[-physical]))


def sandwich(n=8, periods=8, run=None, controls=None, *, marker_kernel="roma", **parameters):
    c = Layer(n, periods, **parameters)
    spec = dict(rtol=5.0e-7, force_atol=1.0e-14, displacement_atol=1.0e-15, velocity_atol=1.0e-11)
    spec.update(controls or {})
    settings = Controls(**spec)
    mat = Material.isotropic(
        2 * c.shear_Pa * (1 + c.poisson), c.poisson, c.density_kg_m3, name="Reference shear layer"
    )
    mesh = block((c.depth_m, c.depth_m, c.thickness_m), (4, 4, n // 2))
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[:, 0] = False
    # Free in x, including rigid translation. Mass supplies dynamic restraint.
    solid = Solid(mesh.points, mesh.cells, mat, fixed)
    dyn = Newmark(solid, c.dt, beta=c.damping_s)
    astra = astra_module()
    options = _marker_options(astra.Flow, marker_kernel)
    regions = []
    grid = (n, n, 2 * n)
    with ExitStack() as stack:
        for name, sign, z, speed in (
            ("inside", -1, 0.0, 0.0),
            ("outside", 1, c.thickness_m, c.driver_m_s),
        ):
            liq = getattr(c, name)
            surface = mesh.surface("z-" if sign < 0 else "z+", subdivision=(n // 4, n // 4))
            flow = stack.enter_context(
                astra.Flow(
                    grid,
                    c.dx,
                    c.dt,
                    liq.rho_kg_m3,
                    liq.nu_m2_s,
                    boundary="periodic",
                    cs=0.0,
                    origin=(0.0, 0.0, z),
                    ib_iterations=2,
                    **options,
                )
            )
            channel = MirroredChannel(flow, sign, c.depth_m, surface, speed, c.omega)
            regions.append(Region(name, channel, surface))
        solver = Coupled(dyn, dyn.initial(), regions, controls=settings)
        if run is not None:
            run.metadata.update(
                grid_per_fluid=grid,
                solid_shape=mesh.shape,
                material=mat.as_dict(),
                astra_sha256=_astra_sources(astra),
                marker_kernel=marker_kernel,
                parameters=c,
                controls=settings,
                dt_s=c.dt,
                dx_m=c.dx,
                reflection="two identical physical channels per periodic box",
            )
        return dict(marker_kernel=marker_kernel, **_measure(c, mesh, solver, run))


def _relative(measured, target):
    return float(np.linalg.norm(measured - target) / np.linalg.norm(target))


def _measure(c, mesh, solver, run):
    samples, steps = c.samples, c.periods * c.samples
    z, xi = mesh.points[:, 2], np.arange(c.n + 1) * c.dx
    target_f, stress, motion, profile = exact(c, z, xi)
    nodes = np.array([mesh.nodes("z-"), mesh.nodes("z+")])
    result = np.zeros_like(motion)
    measured = np.zeros_like(stress)
    velocity = np.zeros_like(profile)
    previous = np.zeros_like(target_f)
    worst = maxit = slip = asymmetry = spread = balance = work = 0.0
    last = np.zeros_like(mesh.points)
    dyn = solver.dynamics
    frames = []
    for i in range(1, steps + 1):
        before = solver.state
        step = solver.advance()
        force = step.force
        state = step.state
        v = 0.5 * (before.v + state.v).ravel()
        work += 0.5 * np.sum((last + force) * (state.u - before.u)) - c.dt * c.damping_s * (
            v @ (dyn.solid.K @ v)
        )
        defect = sum(dyn.energy(state)) - work
        last = force
        balance = max(balance, abs(defect))
        u = state.u[nodes, 0]
        position = u.mean(axis=1)
        t = np.array(
            [step.marker_forces[r.name][:, 0].sum() / c.depth_m**2 for r in solver.regions]
        )
        maxit = max(maxit, len(step.history))
        ratio = step.history[-1]["ratio"]
        worst = max(worst, ratio)
        spread = max(spread, np.max(np.ptp(u, axis=1)))
        slip = max(slip, *(r.flow.flow.diagnostics()["slip_max"] for r in solver.regions))
        weight = (2.0 / samples) * np.exp(-1j * step.time * c.omega)
        if i > steps - samples:
            result += weight * state.u[:, 0]
            measured += weight * t
            current = []
            for j, r in enumerate(solver.regions):
                p, err = r.flow.profile()
                velocity[:, j] += weight * p
                current.append(p)
                asymmetry = max(asymmetry, err)
            if run is not None and (i - steps) % (samples // 32) == 0:
                field = dyn.solid.fields(state.u)
                frames.append(
                    (
                        i,
                        state.u,
                        state.v,
                        force,
                        field.peak_von_mises,
                        field.energy_density,
                        current,
                    )
                )
        elif i > steps - 2 * samples:
            previous += weight * position
        if run is not None:
            run.record(
                dict(
                    step=i,
                    time_s=step.time,
                    inner_m=position[0],
                    outer_m=position[1],
                    inner_traction_Pa=t[0],
                    outer_traction_Pa=t[1],
                    driver_m_s=solver.regions[1].flow._speed,
                    energy_defect_J=defect,
                    iterations=len(step.history),
                    ratio=ratio,
                )
            )
    sim = result[nodes].mean(axis=1)
    if run is not None:
        np.savez_compressed(
            run.path / "amplitudes.npz",
            fluid_distance_m=xi,
            fluid_m_s=velocity,
            fluid_exact_m_s=profile,
            traction_Pa=measured,
            traction_exact_Pa=stress,
            solid_z_m=z,
            solid_m=result,
            solid_exact_m=motion,
        )
        labels = ("step", "u", "v", "force", "peak_von_mises", "energy_density", "fluid_velocity")
        np.savez_compressed(
            run.path / "fields.npz",
            points=mesh.points,
            cells=mesh.cells,
            volume=dyn.solid.volumes,
            material_ids=[m.id for m in dyn.solid.materials],
            **{name: np.asarray(v) for name, v in zip(labels, zip(*frames))},
        )
        write_vtu(run.path / "last.vtu", dyn.solid, state.u, velocity=state.v, force=force)
    channels = {}
    for j, r in enumerate(solver.regions):
        channels[r.name] = dict(
            exact_m=abs(target_f[j]),
            amplitude_m=abs(sim[j]),
            complex_motion_error=abs(sim[j] / target_f[j] - 1),
            phase_error_deg=float(np.angle(sim[j] / target_f[j], deg=True)),
            last_period_change=abs(sim[j] / previous[j] - 1),
            traction_error=abs(measured[j] / stress[j] - 1),
            velocity_error=_relative(velocity[:, j], profile[:, j]),
        )
    return dict(
        n=c.n,
        dt_s=c.dt,
        steps=steps,
        max_ratio=worst,
        max_iterations=maxit,
        max_slip_m_s=slip,
        mirror_mismatch_m_s=asymmetry,
        wall_nonuniformity_m=spread,
        max_energy_defect_J=balance,
        solid_error=_relative(result, motion),
        **channels,
    )
