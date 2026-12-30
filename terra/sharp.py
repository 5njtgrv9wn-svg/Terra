"""Nodal exchange on a triangulated skin for ASTRA link boundaries."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .interface import FlowAdapter, Wall, vectors


class Skin:
    """Restrict to the exterior nodes, scatter integrated reactions by transpose.

    Split each outward face at corners 0 and 2. The two-node rings in a
    periodic section are distinct at the two ends of a lattice pitch.
    """

    def __init__(self, mesh):
        self.points = mesh.points
        self.faces = np.vstack(list(mesh.patches.values()))
        self.ids = np.unique(self.faces)
        self.count = len(self.ids)
        self.reference = self.points[self.ids]
        self.triangles = np.searchsorted(
            self.ids, self.faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        )
        self.H = csr_matrix(
            (np.ones(self.count), (np.arange(self.count), self.ids)),
            shape=(self.count, len(self.points)),
        )
        self.area, self.normal = self._geometry(self.reference)

    def _geometry(self, points):
        a, b, c = points[self.triangles].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths <= 0) or not np.isfinite(lengths).all():
            raise ValueError("singular wall triangle")
        # Tributary nodal area and unit normal. ASTRA uses the triangles
        # directly for its link intersections, including force integration.
        area = np.zeros(self.count)
        normal = np.zeros_like(points)
        for column in self.triangles.T:
            np.add.at(area, column, lengths / 6)
            np.add.at(normal, column, normals)
        scale = np.linalg.norm(normal, axis=1)
        if np.any(scale <= 0):
            raise ValueError("ambiguous nodal wall normal")
        return area, normal / scale[:, None]

    def wall(self, u, v):
        x = self.reference + vectors(u, len(self.points), "displacement")[self.ids]
        area, normal = self._geometry(x)
        velocity = vectors(v, len(self.points), "velocity")[self.ids]
        return Wall(x, velocity, area, normal)

    def distribute(self, forces):
        nodal = np.zeros_like(self.points)
        nodal[self.ids] = vectors(forces, self.count, "vertex reactions")
        return nodal


class LinkBoundary(FlowAdapter):
    """Adapt ASTRA surface trials to Terra's time coupling protocol."""

    def __init__(self, flow, skin, periodic=False, *, time_scheme="endpoint", previous=None):
        if not hasattr(flow, "trial_surface"):
            raise RuntimeError("sharp wings require ASTRA LES with surface link support")
        if time_scheme not in ("endpoint", "impulse"):
            raise ValueError("choose endpoint or impulse for wall timing")
        self.time_scheme = time_scheme
        if time_scheme == "impulse":
            if flow.step and previous is None:
                raise ValueError("a resumed interval wall requires its preceding force")
            self._current = (
                np.zeros((skin.count, 3))
                if previous is None
                else vectors(previous, skin.count, "preceding wall load").copy()
            )
            self._candidate = None
        elif previous is not None:
            raise ValueError("unexpected interval load on an endpoint wall")
        if flow.step == 0:
            flow.set_surface(skin.reference, skin.triangles, periodic_y=periodic)
        self.flow = flow

    @property
    def step(self):
        return self.flow.step

    @property
    def dt(self):
        return self.flow.dt

    def trial(self, positions, velocities, areas):
        f = self.flow.trial_surface(positions, velocities)
        if self.time_scheme == "impulse":
            self._candidate = f.copy()
        return f

    def forces(self):
        """The previous interval's raw force at each wall vertex."""
        if self.time_scheme != "impulse":
            raise ValueError("endpoint link loads are stored by the solid")
        return self._current.copy()

    def commit(self):
        self.flow.commit()
        if self.time_scheme == "impulse":
            self._current, self._candidate = self._candidate, None

    def rollback(self):
        self.flow.rollback()
        if self.time_scheme == "impulse":
            self._candidate = None


def wall_diagnostics(diag):
    """Keep unlike boundary diagnostics separate in the public history."""
    if "slip_rms" in diag:
        return dict(slip_rms_m_s=diag["slip_rms"], slip_max_m_s=diag["slip_max"])
    transport = diag["wall_transport_impulse"]
    return dict(
        links=diag["links"],
        fallback_links=diag["fallback_links"],
        solid_sites=diag["solid_sites"],
        uncovered_sites=diag["uncovered_sites"],
        covered_sites=diag["covered_sites"],
        volume_m3=diag["solid_volume"],
        wall_mass_error_kg=diag["wall_mass_error"],
        wall_mass_correction_kg=diag["wall_mass_correction"],
        wall_transport_x_Ns=transport[0],
        wall_transport_y_Ns=transport[1],
        wall_transport_z_Ns=transport[2],
    )


def score_wall(score, row):
    if "slip_rms_m_s" in row:
        score["max_slip_rms_m_s"] = max(score.get("max_slip_rms_m_s", 0.0), row["slip_rms_m_s"])
        return
    for field in ("covered_sites", "uncovered_sites", "links", "fallback_links"):
        score["total_" + field] = score.get("total_" + field, 0) + row[field]
    fraction = row["fallback_links"] / max(row["links"], 1)
    score["max_fallback_fraction"] = max(score.get("max_fallback_fraction", 0.0), fraction)
    for name in ("wall_mass_error_kg", "wall_mass_correction_kg"):
        score["sum_" + name] = score.get("sum_" + name, 0.0) + row[name]
        score["sum_abs_" + name] = score.get("sum_abs_" + name, 0.0) + abs(row[name])
    for axis in "xyz":
        key = "wall_transport_" + axis + "_Ns"
        score["sum_" + key] = score.get("sum_" + key, 0.0) + row[key]
