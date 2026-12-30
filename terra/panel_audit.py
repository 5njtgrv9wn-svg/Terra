"""Screen clamped, closed wing panels against archived and uniform loads.

This reuses the full linear stiffness, independent of any modal truncation.
A positive sampled clearance cannot establish dynamic admissibility.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from . import pockets
from .interface import Interface, vectors
from .layup import clamped_wing
from .mesh import compact_mesh
from .output import sha256
from .profile import sharp_skin, wall_archive
from .sharp import Skin
from .solid_archive import material_arrays
from .solid_hex import von_mises
from .wing import WingCase
from .wing_clearance import WingClearance, retained


def _unit_load(surface):
    """One Pa inward, integrated over every reference triangle by virtual work."""
    tri = surface.triangles
    edges = np.vstack([tri[:, [i, (i + 1) % 3]] for i in range(3)])
    directed = np.unique(edges, axis=0)
    if len(directed) != len(edges) or not np.array_equal(
        directed, np.unique(edges[:, ::-1], axis=0)
    ):
        raise ValueError("need a closed, consistently oriented wing surface")
    a, b, c = surface.reference[tri].transpose(1, 0, 2)
    share = -np.cross(b - a, c - a) / 6
    if np.sum(share * a) >= 0:
        raise ValueError("wing triangles must point outward")
    nodal = np.zeros_like(surface.reference)
    for ids in tri.T:
        np.add.at(nodal, ids, share)
    return surface.distribute(nodal)


class PanelAudit:
    """Full-space linear checks on one physical wing from build_wing."""

    def __init__(self, mesh, surface, solid, *, inner_nodes=None):
        if not (
            np.array_equal(mesh.points, solid.points)
            and np.array_equal(mesh.cells, solid.cells)
            and np.array_equal(surface.points, mesh.points)
            and np.array_equal(surface.faces, np.vstack(list(mesh.patches.values())))
        ):
            raise ValueError("inconsistent solid, mesh and wing surface")
        self.mesh = mesh
        self.solid = solid
        # Use the exterior triangulation even when the source was diffuse.
        self.surface = Skin(mesh) if isinstance(surface, Interface) else surface
        self.guard = WingClearance(mesh, self.surface)
        self.unit_load = _unit_load(self.surface)
        self.exterior = mesh.nodes()
        self._inside = np.ones(len(mesh.points), dtype=bool)
        self._inside[self.exterior] = False
        if inner_nodes is not None:
            self._inside[inner_nodes] = False

    def _minimum(self, u, scale):
        u = vectors(u, len(self.mesh.points), "displacement")
        g = self.guard
        # Retain the slope directly for the pressure intercept of stiff bodies.
        change = np.einsum("ij,ij->i", u[g.hi] - u[g.lo], g.direction)
        j = change.argmin()
        slope, direction = change[j], g.direction[j]
        ids = np.array([g.lo[j], g.hi[j]])
        if self.mesh.node_ids is not None:
            ids = self.mesh.node_ids[ids]
        where = dict(kind="column", lower_ijk=g.ijk[j].tolist(), node_ids=ids.tolist())
        if g.map is not None:
            delta = np.einsum("ij,ij->i", g.map @ u, g.profile_direction)
            k = delta.argmin()
            if delta[k] < slope or not np.isfinite(delta[k]):
                slope, direction = delta[k], g.profile_direction[k]
                where = dict(kind="profile", pair=int(k))
        rest = 1 / np.linalg.norm(direction)
        ratio = 1 + scale * slope
        if not np.isfinite((ratio, rest, ratio * rest)).all() or rest <= 0:
            raise ValueError("non-finite or degenerate separation")
        return dict(
            **where, ratio=float(ratio), rest_m=float(rest), gap_m=float(ratio * rest)
        ), float(slope)

    def minimum(self, u):
        """Smallest local ratio at this displacement, including any fluid profile."""
        return self._minimum(u, 1.0)[0]

    def peak_stress(self, u):
        """Linear peak von Mises stress over cells and volume quadrature points."""
        stress = von_mises(self.solid.gauss(u)[1])
        if not np.isfinite(stress).all():
            raise ValueError("non-finite linear stress")
        i, q = np.unravel_index(stress.argmax(), stress.shape)
        cell = int(i if self.mesh.cell_ids is None else self.mesh.cell_ids[i])
        return dict(
            von_mises_Pa=float(stress[i, q]),
            cell_id=cell,
            cell_ijk=list(map(int, np.unravel_index(cell, self.mesh.shape))),
            gauss=int(q),
        )

    def response(self, u):
        """Report local clearance and stress extrema, which need not coincide."""
        return dict(**self.minimum(u), peak_stress=self.peak_stress(u))

    def static(self, force):
        """Apply one set of integrated nodal forces in N on the wet faces."""
        f = vectors(force, len(self.mesh.points), "force")
        if np.any(f[self._inside]):
            raise ValueError("non-surface wing force")
        return self.response(self.solid.static(f))

    def pressure(self, pressure_Pa):
        """Uniform inward pressure and the extrapolated first zero separation."""
        if (
            not np.isscalar(pressure_Pa)
            or np.asarray(pressure_Pa).dtype.kind not in "iuf"
            or not 0 < pressure_Pa < np.inf
        ):
            raise ValueError("supply a finite positive nominal pressure in Pa")
        unit = self.solid.static(self.unit_load)
        minimum, slope = self._minimum(unit, float(pressure_Pa))
        return dict(
            pressure_Pa=float(pressure_Pa),
            closure_Pa=-1 / slope if slope < 0 else None,
            minimum=minimum,
            peak_stress=self.peak_stress(pressure_Pa * unit),
        )


def _case(path, kind):
    status = json.loads((path / "status.json").read_text())
    config = json.loads((path / "case.json").read_text())
    if (
        not isinstance(status, dict)
        or not isinstance(config, dict)
        or status.get("status") != "complete"
        or config.pop("kind", None) != kind
    ):
        raise ValueError(f"need a completed {kind} run in {path}")
    return config, status


def _same(data, key, value):
    if key not in data:
        raise ValueError(f"missing {key} in wing archive")
    old = data[key]
    expected = np.asarray(value)
    if old.dtype.kind != expected.dtype.kind or not np.array_equal(old, expected):
        raise ValueError(f"wing archive disagrees with {key}")


def _model(c, full, data, *, design=None):
    if len(set(data.files)) != len(data.files) or not {
        "node_ids",
        "cell_ids",
        "points",
        "cells",
    }.issubset(data.files):
        raise ValueError("need unique arrays including original cell and node IDs")
    mesh = compact_mesh(full, data["node_ids"], data["cell_ids"])
    _same(data, "points", mesh.points)
    _same(data, "cells", mesh.cells)
    mask = np.zeros(len(full.cells), dtype=bool)
    mask[mesh.cell_ids] = True
    cfg = design or {}
    reserved = retained(full.shape, cfg.get("spars", ()), cfg.get("ribs", ()))
    if c.pockets:
        pockets.validate_cut(c, mesh.cell_ids)
        reserved |= pockets.masks(c)[1]
    if not mask[reserved].all() or label(mask.reshape(full.shape))[1] != 1:
        raise ValueError("need intact wing skin, reserved webs and a face-connected solid")
    surface = sharp_skin(mesh, c)
    solid = clamped_wing(c, mesh)
    expected = material_arrays(solid)
    if design is not None:
        expected["fixed"] = solid.fixed
        if "protected" in data:
            protected = data["protected"]
            if (
                protected.dtype != bool
                or protected.shape != mesh.cell_ids.shape
                or not protected[reserved[mesh.cell_ids]].all()
            ):
                raise ValueError("wing design does not preserve protected cells")
    else:
        # Flow archives keep law parameters and strain formulation in case.json.
        expected.pop("enhanced")
        expected.pop("custom_materials_json", None)
        expected.update(faces=surface.faces, **wall_archive(surface))
    for key, value in expected.items():
        _same(data, key, value)
    if ("orientations" in data) != (solid.orientations is not None) or (
        design is None and ("wall_points" in data) != bool(c.skin_panels)
    ):
        raise ValueError("wing material axes or profile do not match case")
    return PanelAudit(mesh, surface, solid, inner_nodes=pockets.wall_nodes(c, mesh))


def _frames(data, c, samples, shape):
    if type(samples) is not int or not 1 <= samples <= c.steps:
        raise ValueError("invalid number of accepted wing steps")
    expected = np.linspace(c.steps - samples + 1, c.steps, min(c.snapshots, samples), dtype=int)
    steps = np.union1d(expected, [c.steps])
    _same(data, "step", steps)
    arrays = []
    for key in ("u", "force"):
        if key not in data:
            raise ValueError(f"missing {key} in wing archive")
        a = data[key]
        if a.dtype.kind not in "iuf" or a.shape != (len(steps), *shape) or not np.isfinite(a).all():
            raise ValueError(f"invalid {key} snapshots")
        arrays.append(a)
    return steps, *arrays


def _summary(rows, field):
    worst = min(rows, key=lambda row: row[field]["ratio"])
    peak = max(rows, key=lambda row: row[field]["peak_stress"]["von_mises_Pa"])
    loss = next((row["step"] for row in rows if row[field]["ratio"] <= 0), None)
    minimum = {k: v for k, v in worst[field].items() if k != "peak_stress"}
    return dict(
        minimum=dict(step=worst["step"], **minimum),
        peak_stress=dict(step=peak["step"], **peak[field]["peak_stress"]),
        first_nonpositive_step=loss,
    )


def audit(source, design=None, *, pressure_Pa=None, include_global_peak=False):
    """Replay every saved accepted load as a static solve on the requested wing.

    With no design, the source can itself be compact. Recorded motion is always
    checked on the source, separately from the target's static predictions.
    """
    source = Path(source)
    cfg, status = _case(source, "wing")
    c = WingCase(**cfg)
    if c.mount is not None or c.section_only:
        raise ValueError("need a clamped, closed three-dimensional wing")
    full = c.structural_geometry
    path = source / "fields.npz"
    with np.load(path, allow_pickle=False) as data:
        model = _model(c, full, data)
        steps, u, force = _frames(data, c, status.get("samples", c.steps), model.mesh.points.shape)
    from .peak_load import check_option, verified_peak

    original = model.mesh.node_ids
    if design is not None:
        design = Path(design)
        config, _ = _case(design, "wing-design")
        peak_setting = config.get("include_global_peak", False)
        check_option(c, peak_setting)
        include_global_peak = include_global_peak or peak_setting
    check_option(c, include_global_peak)
    peak = {}
    if include_global_peak:
        active = np.zeros(len(full.cells), bool)
        active[model.mesh.cell_ids] = True
        g, x, event = verified_peak(c, full, source, active, original)
        t = event["step"]
        event["added"] = t not in steps
        if event["added"]:
            j = np.searchsorted(steps, t)
            steps = np.insert(steps, j, t)
            force = np.insert(force, j, g[original], axis=0)
            u = np.insert(u, j, x, axis=0)
        peak["global_peak"] = event
    if np.any(force[:, model._inside]):
        raise ValueError("non-surface force cannot be transferred between wing designs")
    if np.any(u[:, model.solid.fixed]):
        raise ValueError("saved wing motion violates root clamp")
    motion = [model.response(x) for x in u]
    binary = None
    budget = {}
    if design is not None:
        from .wing_cut import check_mass

        binary = design / "binary.npz"
        del model
        with np.load(binary, allow_pickle=False) as data:
            model = _model(c, full, data, design=config)
            budget = check_mass(c, full, design, data, config)

    # Map by the original envelope IDs in both directions. Unloaded dry nodes
    # may disappear or be rebuilt. Never silently drop a nodal contribution.
    to_target = np.full(len(full.points), -1, dtype=int)
    to_target[model.mesh.node_ids] = np.arange(len(model.mesh.points))
    target = to_target[original]
    keep = target >= 0
    if np.any(force[:, ~keep]):
        raise ValueError("removed node carries a load")
    nominal = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 if pressure_Pa is None else pressure_Pa
    uniform = model.pressure(nominal)
    uniform["basis"] = "freestream_dynamic_pressure" if pressure_Pa is None else "specified"
    loads = np.zeros_like(model.mesh.points)
    rows = []
    for step, f, actual in zip(steps, force, motion):
        loads[target[keep]] = f[keep]
        rows.append(dict(step=int(step), static=model.static(loads), source_motion=actual))
    static = _summary(rows, "static")
    measured = _summary(rows, "source_motion")
    return dict(
        method="full_linear_static",
        **budget,
        source_mechanics=c.mechanics,
        source_modes=c.modes,
        dt_s=c.dt,
        stress_measure="linear_von_mises_at_gauss_points",
        source_case_sha256=sha256(source / "case.json"),
        source_fields_sha256=sha256(path),
        design_case_sha256=sha256(design / "case.json") if design is not None else None,
        design_binary_sha256=sha256(binary) if binary is not None else None,
        source_nodes=len(original),
        target_nodes=len(model.mesh.points),
        target_cells=len(model.mesh.cells),
        uniform=uniform,
        static=static,
        source_motion=measured,
        positive_clearance=all(
            item["minimum"]["ratio"] > 0 for item in (uniform, static, measured)
        ),
        snapshots=rows,
        **peak,
    )
