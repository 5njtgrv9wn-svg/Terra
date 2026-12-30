"""Transform a span-uniform moving section to a single periodic lattice pitch."""

from dataclasses import replace

import numpy as np

from .interface import FlowAdapter
from .sharp import LinkBoundary


class SectionTransfer:
    """Co-located planar motion on the structural span and the CFD extrusion.

    The rigid pitch/plunge fields have zero y-component and are invariant in
    y. Sampling at a single lattice pitch therefore preserves the x,z motion.
    The boundary converts reactions to the physical span before distribution.
    """

    def __init__(self, c, mesh, surface_builder):
        self.points = mesh.points
        patches = {k: v for k, v in mesh.patches.items() if k not in ("root", "tip")}
        points = mesh.points.copy()
        points[:, 1] = 0.5 * c.span_m + (points[:, 1] / c.span_m - 0.5) * c.dx
        surface = surface_builder(replace(mesh, points=points, patches=patches))
        self.H, self.count, self.faces = surface.H, surface.count, surface.faces
        self.surface = surface

    def wall(self, u, v):
        return self.surface.wall(u, v)

    def distribute(self, f):
        return self.surface.distribute(f)


class IntegratedBoundary(FlowAdapter):
    """Convert one-pitch forces to total reactions on the spring apparatus."""

    def __init__(self, c, flow, section):
        self.factor = c.span_m / c.dx
        self.flow = (
            LinkBoundary(flow, section.surface, periodic=True) if c.wall == "sharp" else flow
        )
        self.dt = flow.dt

    @property
    def step(self):
        return self.flow.step

    def trial(self, positions, velocities, areas):
        return self.factor * self.flow.trial(positions, velocities, areas)

    def commit(self):
        self.flow.commit()

    def rollback(self):
        self.flow.rollback()


def integrated_diagnostics(c, diag):
    """Scale extensive measures, leave local slip and actual link counts alone."""
    if not c.section_only:
        return diag
    d = diag.copy()
    for k in (
        "ib_body_work",
        "ib_fluid_energy_change",
        "wall_mass_error",
        "wall_mass_correction",
        "wall_transport_impulse",
        "solid_volume",
        "force",
    ):
        if k in d:
            d[k] = np.asarray(d[k]) * (c.span_m / c.dx)
    return d
