"""One independent ASTRA fluid inside a moving sealed triangular wall.

The outward-wound triangles describe the *fluid* volume. Nodal reactions
are already forces on the surrounding solid. Time and all file data use SI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np

from .interface import FlowAdapter, vectors
from .output import write_hex_vtu
from .sharp import Skin


@dataclass(frozen=True)
class Options:
    nu_m2_s: float
    cs: float = 0.0
    padding: int = 6
    mass_rule: str = "volume"
    bulk_tau: float = 1.0
    time_scheme: str = "endpoint"

    def __post_init__(self):
        if (
            type(self.bulk_tau) not in (int, float)
            or not 0.5 < self.bulk_tau <= 1
            or (self.mass_rule == "reference" and self.bulk_tau != 1)
        ):
            raise ValueError("lattice needs 0.5 < bulk_tau <= 1 and bulk_tau = 1 for reference")
        if self.time_scheme not in ("endpoint", "impulse"):
            raise ValueError("lattice time_scheme must be endpoint or impulse")
        if self.mass_rule not in ("volume", "reference"):
            raise ValueError("lattice mass_rule must be volume or reference")
        if (
            type(self.padding) is not int
            or self.padding < 3
            or any(
                type(x) not in (int, float) or not np.isfinite(x) for x in (self.nu_m2_s, self.cs)
            )
            or self.nu_m2_s <= 0
            or not 0 <= self.cs <= 1.0
        ):
            raise ValueError(
                "interior lattice needs positive viscosity, 0 <= cs <= 1 and at least three padding sites"
            )


def skin(points, solid_faces):
    """Reverse the wet solid to obtain outward fluid winding."""
    return Skin(SimpleNamespace(points=points, patches={"cavity": solid_faces[:, [0, 3, 2, 1]]}))


def options(c, pocket, points):
    # A common physical dt fixes the lattice pitch for a requested sound speed.
    dx = np.sqrt(3.0) * pocket.sound_m_s * c.dt
    if not (0 < dx < np.inf):
        raise ValueError("invalid interior spacing")
    size = np.ptp(points, axis=0)
    width = np.ceil(size / dx)
    if not np.isfinite(width).all() or np.prod(width + 2 * pocket.lattice.padding) >= 2**31:
        raise ValueError("interior lattice is too large")
    shape = tuple(int(v) + 2 * pocket.lattice.padding for v in width)
    centre = 0.5 * (np.min(points, axis=0) + np.max(points, axis=0))
    origin = centre - 0.5 * (np.array(shape) - 1) * dx
    return dict(
        shape=shape,
        origin=tuple(origin),
        dx=dx,
        dt=c.dt,
        rho=pocket.rho_kg_m3,
        nu=pocket.lattice.nu_m2_s,
        boundary="periodic",
        cs=pocket.lattice.cs,
        threads=c.threads,
        collision=c.collision,
    )


def reactions(surface, pressure):
    """Exact virtual work of uniform initial pressure on linear triangles."""
    p, t = surface.reference, surface.triangles
    a, b, c = p[t].transpose(1, 0, 2)
    force = np.zeros_like(p)
    one = pressure * np.cross(b - a, c - a) / 6.0
    for k in t.T:
        np.add.at(force, k, one)
    return force


class Enclosed(FlowAdapter):
    """Adapt one interior sharp grid to the common reversible trial protocol."""

    def __init__(self, c, pocket, surface, Flow):
        self.surface = surface
        self.pocket = pocket
        self.rho = pocket.rho_kg_m3
        self.speed = pocket.sound_m_s
        self.bulk = self.rho * self.speed**2
        self.dt = c.dt
        self.flow = flow = Flow(**options(c, pocket, surface.reference))
        try:
            if not hasattr(flow, "interior"):
                raise RuntimeError("rebuild ASTRA LES with closed interior wall support")
            self.density0 = self.rho + pocket.initial_Pa / self.speed**2
            if pocket.initial_Pa:
                flow.initialize(np.zeros(flow.shape + (3,)), np.full(flow.shape, self.density0))
            self.time_scheme = pocket.lattice.time_scheme
            self.rule = pocket.lattice.mass_rule
            self.bulk_tau = pocket.lattice.bulk_tau
            if hasattr(flow, "interior_mass"):
                flow.set_surface(
                    surface.reference,
                    surface.triangles,
                    interior=True,
                    interior_mass=self.rule,
                    bulk_tau=self.bulk_tau,
                )
            elif self.rule == "reference":
                flow.set_surface(surface.reference, surface.triangles, interior=True)
            else:
                raise RuntimeError("rebuild ASTRA LES with geometric chamber mass support")
            self.volume = flow.diagnostics()["fluid_volume"]
            self.mass0 = self.volume * self.density0
            self._current = reactions(surface, pocket.initial_Pa)
            self.pending = None
        except BaseException:
            flow.close()
            raise

    def close(self):
        self.flow.close()

    @property
    def step(self):
        return self.flow.step

    def trial(self, positions, velocities, areas):
        self.pending = None
        self.pending = self.flow.trial_surface(positions, velocities)
        # Keep the accepted force independent of later mutation by a caller.
        return self.pending.copy()

    def commit(self):
        self.flow.commit()
        self._current, self.pending = self.pending, None

    def rollback(self):
        self.pending = None
        self.flow.rollback()

    def forces(self):
        return self._current.copy()

    def fields(self):
        """Use only active sites. The inactive periodic padding carries no mass."""
        f = self.flow
        active = ~f.solid_mask()
        data = f.fields()
        obs = f.diagnostics()
        d = data["density"][active]
        u = data["velocity"][active]
        p = data["pressure"][active]
        cell = f.dx**3
        r0 = obs["surface_reference_density"]
        volume = obs["fluid_volume"]
        mass = volume * d.mean() if self.rule == "volume" else volume * r0 + cell * np.sum(d - r0)
        momentum = cell * np.sum(d[:, None] * u, axis=0)
        v2 = np.sum(u * u, axis=1)
        values = dict(
            mean_Pa=p.mean(),
            peak_Pa=np.max(np.abs(p)),
            volume_change_m3=volume - self.volume,
            mass_defect_kg=mass - self.mass0,
            kinetic_J=0.5 * cell * (d @ v2),
            peak_speed_m_s=np.sqrt(v2.max()),
            peak_mach=np.sqrt(v2.max()) / self.speed,
            peak_eddy_m2_s=np.max(data["nu_sgs"][active]),
            active_sites=len(d),
            covered_sites=obs["covered_sites"],
            uncovered_sites=obs["uncovered_sites"],
            links=obs["links"],
            fallback_links=obs["fallback_links"],
            wall_mass_error_kg=obs["wall_mass_error"],
            wall_mass_correction_kg=obs["wall_mass_correction"],
            **{
                "stream_work_J" if self.time_scheme == "impulse" else "endpoint_work_J": obs[
                    "ib_body_work"
                ]
            },
        )
        return active, data, momentum, values

    def metadata(self):
        obs = self.flow.diagnostics()
        return dict(
            model="astra",
            time_scheme=self.time_scheme,
            mass_rule=self.rule,
            bulk_tau=self.bulk_tau,
            astra=asdict(self.flow.config),
            markers=self.surface.count,
            active_sites=int(np.prod(self.flow.shape)) - obs["solid_sites"],
            volume_m3=self.volume,
            fluid_mass_kg=self.mass0,
            bulk_Pa=self.bulk,
            sound_m_s=self.speed,
            initial_Pa=self.pocket.initial_Pa,
            start_step=self.step,
        )

    def checkpoint(self):
        return dict(step=self.step, force=self._current)

    def restore(self, path, archive, step, displacement, controls):
        if set(archive) != {"force", "step"} or archive["step"].item() != step:
            raise ValueError("incomplete enclosed fluid restart")
        load = vectors(archive["force"], self.surface.count, "saved chamber force").copy()
        f = self.flow
        other = type(f).load(path, threads=f.config.threads)
        try:
            if (
                not other.interior
                or other.config != f.config
                or other.step != step
                or getattr(other, "interior_mass", "reference") != self.rule
                or getattr(other, "bulk_tau", 1.0) != self.bulk_tau
            ):
                raise ValueError("interior grid or clock mismatch")
            points, faces = other.surface_mesh()
            delta = displacement[self.surface.ids]
            tol = controls.displacement_atol + controls.rtol * np.max(abs(delta))
            if (
                not np.array_equal(faces, self.surface.triangles)
                or np.max(abs(points - self.surface.reference - delta)) > 1.01 * tol + 1.0e-15
            ):
                raise ValueError("interior surface mismatch")
            state = other.diagnostics()
            if (
                not np.allclose(load.sum(axis=0), state["force"], rtol=1e-10, atol=1e-13)
                or state["surface_reference_density"]
                != f.diagnostics()["surface_reference_density"]
            ):
                raise ValueError("interior force or pressure datum mismatch")
        except BaseException:
            other.close()
            raise
        f.close()
        self.flow = other
        self._current = load


class Monitor:
    def __init__(self, solver):
        self.solver = solver
        self.active, self.data, self.momentum, _ = solver.fields()
        self.frames = []

    def observe(self, resultant):
        f = self.solver
        self.active, self.data, momentum, values = f.fields()
        transport = f.flow.diagnostics()["wall_transport_impulse"]
        error = momentum - self.momentum + resultant * f.dt - transport
        for j, axis in enumerate("xyz"):
            values[f"momentum_{axis}_Ns"] = momentum[j]
            values[f"transport_{axis}_Ns"] = transport[j]
            values[f"force_{axis}_N"] = resultant[j]
        values["impulse_defect_Ns"] = float(np.linalg.norm(error))
        self.momentum = momentum
        return values

    def snapshot(self, step, force):
        self.frames.append(
            dict(
                step=step,
                active=self.active,
                force=force,
                pressure_Pa=self.data["pressure"].astype(np.float32),
                velocity_m_s=self.data["velocity"].astype(np.float32),
                nu_sgs_m2_s=self.data["nu_sgs"].astype(np.float32),
            )
        )

    def write(self, path):
        f = self.solver.flow
        surface = self.solver.surface
        np.savez_compressed(
            path.with_suffix(".npz"),
            dx_m=f.dx,
            origin_m=f.origin,
            wall_triangles=surface.ids[surface.triangles],
            **{k: np.asarray([frame[k] for frame in self.frames]) for k in self.frames[0]},
        )
        # Cell-centred samples on the lattice. Only write active sites.
        ids = np.argwhere(self.active)
        corners = np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
        )
        vertices, inverse = np.unique(
            (ids[:, None, :] + corners).reshape(-1, 3), axis=0, return_inverse=True
        )
        points = f.origin + f.dx * (vertices - 0.5)
        write_hex_vtu(
            path.with_suffix(".vtu"),
            points,
            inverse.reshape(-1, 8),
            {},
            dict(
                pressure_Pa=self.data["pressure"][self.active],
                velocity_m_s=self.data["velocity"][self.active],
                nu_sgs_m2_s=self.data["nu_sgs"][self.active],
            ),
        )
