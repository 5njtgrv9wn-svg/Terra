"""Virtual-work resultants on span stations of an elastic, clamped wing.

A plane takes the negative-span faces of the cells immediately beyond it.
Concentrated loads on the plane are assigned to the inboard side. Elastic,
damping and consistent mass forces below are signed forces on the outboard
portion. Moments use reference positions, as in small-strain elasticity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import pockets
from .interface import vectors
from .layup import physical_density
from .mesh import SIDES
from .output import sha256
from .ply import _restore
from .wing import WingCase

_FACE = SIDES["j-"]


def _wrench(x, f):
    """Force and moment about a common origin, last axis (Fx,Fy,Fz,Mx,My,Mz)."""
    return np.concatenate((f, np.cross(x, f)), axis=-1)


def _shift(values, offsets):
    local = values.copy()
    local[..., 3:] -= np.cross(offsets, values[..., :3])
    return local


def _groups(values, bins, n, *, cumulative=False):
    out = np.zeros((n, 6))
    np.add.at(out, bins, values)
    return np.cumsum(out[::-1], axis=0)[::-1] if cumulative else out


class SpanSections:
    """Station resultants for a complete or compact structured linear solid.

    `node_ids` and `cell_ids` map to the original structured mesh. Use the
    original logical shape, including all removed cells. The second mesh
    direction must be increasing global y. The moment reference line is
    parallel to y through `axis_xz`. All data are in SI units.
    """

    def __init__(self, solid, shape, *, node_ids=None, cell_ids=None, axis_xz=(0.0, 0.0)):
        self.solid = solid
        if len(shape) != 3 or any(type(n) not in (int, np.int32, np.int64) or n < 1 for n in shape):
            raise ValueError("expected three positive cell counts")
        self.shape = tuple(shape)
        self.n = shape[1]

        def original(ids, size, extent):
            ids = np.arange(size) if ids is None else np.asarray(ids)
            if (
                ids.dtype.kind not in "iu"
                or ids.shape != (size,)
                or len(np.unique(ids)) != size
                or ids.min() < 0
                or ids.max() >= np.prod(extent)
            ):
                raise ValueError("invalid original IDs")
            return ids, np.asarray(np.unravel_index(ids, extent)).T

        _, nodes = original(node_ids, len(solid.points), np.asarray(shape) + 1)
        self.ids, cells = original(cell_ids, len(solid.cells), shape)
        corners = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ]
        )
        if not np.array_equal(nodes[solid.cells], cells[:, None, :] + corners):
            raise ValueError("node and cell order must follow the original structured mesh")
        self.nodes = nodes[:, 1]
        self.cells = cells[:, 1]
        if len(np.unique(self.nodes)) != self.n + 1 or len(np.unique(self.cells)) != self.n:
            raise ValueError("missing span station")
        axis = np.asarray(axis_xz, dtype=float)
        if axis.shape != (2,) or not np.isfinite(axis).all():
            raise ValueError("provide x and z coordinates for the moment reference")
        y = solid.points[:, 1]
        _, idx = np.unique(self.nodes, return_index=True)
        station = y[idx]
        if np.any(np.diff(station) <= 0) or not np.allclose(
            y, station[self.nodes], rtol=1e-12, atol=1e-14
        ):
            raise ValueError("cuts must be planar and ordered in y")
        self.origins = np.zeros((self.n, 3))
        self.origins[:, [0, 2]] = axis
        self.origins[:, 1] = station[:-1]
        self.position = solid.points - self.origins[0]
        self.arms = self.origins - self.origins[0]
        self.face = solid.cells[:, _FACE]

    def _outboard(self, f):
        applied = vectors(f, len(self.position), "applied forces")
        total = _groups(_wrench(self.position, applied), self.nodes, self.n + 1, cumulative=True)
        return _shift(total[1:], self.arms), total[0] - total[1]

    def _face(self, field):
        f = field[:, _FACE]
        relative = self.position[self.face] - self.arms[self.cells, None, :]
        local = _wrench(relative, f).sum(axis=1)
        return _groups(local, self.cells, self.n), local

    def evaluate(self, u, loads, *, v=None, a=None, beta=0.0):
        """Accumulate signed six-component actions and a free-body check.

        `loads` maps each participant to its own nodal forces on the solid.
        Returned values cover every station except the free tip. Supports
        and cross-boundary nodal loads are excluded from the outboard sums.
        """
        if not loads:
            raise ValueError("supply at least one nodal load")
        local = self.solid.element_forces(u, v, a, beta=beta)
        elastic, contributions = self._face(local.elastic)
        damping, _ = self._face(local.damping)
        cut_mass, _ = self._face(local.inertia)
        mass = _wrench(self.position[self.solid.cells], local.inertia).sum(axis=1)
        inertia = _shift(_groups(mass, self.cells, self.n, cumulative=True), self.arms)
        reactions = {}
        fixed = np.zeros(6)
        for name, f in loads.items():
            reactions[name], root = self._outboard(f)
            fixed += root
        action = elastic + damping + cut_mass
        required = inertia - sum(reactions.values())
        return dict(
            elastic=elastic,
            damping=damping,
            cut_inertia=cut_mass,
            applied_outboard=reactions,
            inertia_outboard=inertia,
            action=action,
            required=required,
            defect=action - required,
            clamp=action[0] - fixed,
            at_clamp=fixed,
            elastic_by_cell=contributions,
        )

    def detail(self, result, station):
        """Per-element contributions on a single plane, using original IDs."""
        if type(station) is not int or not 0 <= station < self.n:
            raise ValueError("station must be an original zero-based span cell index")
        selected = self.cells == station
        values = result["elastic_by_cell"][selected]
        original = self.ids[selected]
        coords = np.asarray(np.unravel_index(original, self.shape)).T
        return dict(
            index=station,
            origin_m=self.origins[station],
            original_cell_ids=original,
            ijk=coords,
            elastic=values,
            by_layer=_groups(values, coords[:, 2], self.shape[2]),
            by_chord=_groups(values, coords[:, 0], self.shape[0]),
        )


def _pressure_loads(folder, c, fields):
    """Load the pressure force at every saved step in the same nodal ordering."""
    total = fields["force"]
    target = (len(fields["step"]), *fields["points"].shape)
    if total.shape != target or not np.isfinite(total).all():
        raise ValueError("invalid archive forces")
    loaded = {}
    for p in c.pockets:
        if not p.filled:
            continue
        with np.load(folder / f"pocket-{p.name}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["step"], fields["step"]):
                raise ValueError("inconsistent chamber clock")
            forces = data["force"]
            if forces.shape != target or not np.isfinite(forces).all():
                raise ValueError("invalid archived chamber forces")
            loaded[p.name] = forces
    external = fields["force_outer"] if loaded else total
    if external.shape != target or not np.allclose(
        external + sum(loaded.values()), total, rtol=1e-11, atol=1e-15
    ):
        raise ValueError("pressure contributions disagree with the combined load")
    return {"outer": external, **loaded}


def report(folder, *, step=None, station=0):
    """Read the physical wing archive. Default to the largest saved elastic root Mx."""
    path = Path(folder)

    def read(name):
        return json.loads((path / (name + ".json")).read_text())

    config, meta, status = read("case"), read("metadata"), read("status")
    if (
        status["status"] != "complete"
        or config.get("kind") != "wing"
        or config.get("mount") is not None
        or config.get("mechanics", "linear") != "linear"
    ):
        raise ValueError("use a completed clamped linear elastic wing")
    c = WingCase(**{k: v for k, v in config.items() if k != "kind"})
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        solid, ids = _restore(config, meta, data)
        pockets.validate_cut(c, ids)
        if c.displaced_mass:
            solid = solid.scaled(np.ones(len(ids)), 1 - c.rho_kg_m3 / physical_density(solid))
        if not np.isclose(solid.mass, meta["effective_mass_kg"], rtol=1e-10, atol=0):
            raise ValueError("archive inertia disagrees with inferred effective mass")
        sections = SpanSections(
            solid, c.shape, node_ids=data["node_ids"], cell_ids=ids, axis_xz=(0.25 * c.chord_m, 0)
        )
        times = data["step"]
        first = 1 + meta["restart_step"]
        n = status["samples"]
        expected = np.union1d(
            np.linspace(first, c.steps, min(c.snapshots, n), dtype=int), [c.steps]
        )
        if (
            not n
            or c.steps - first + 1 != n
            or times.dtype.kind not in "iu"
            or not np.array_equal(times, expected)
        ):
            raise ValueError("invalid saved steps")
        loads = _pressure_loads(path, c, data)
        disp, vel, acc = [data[k] for k in ("u", "v", "a")]
        if any(
            x.shape != loads["outer"].shape
            or not np.isfinite(x).all()
            or np.any(x[:, sections.nodes == 0])
            for x in [disp, vel, acc]
        ):
            raise ValueError("invalid wing states or root motion")
    if step is not None and (type(step) is not int or step not in times):
        raise ValueError("choose a saved step")
    selected = None
    peak = -1.0
    root = []
    for j, t in enumerate(times):
        result = sections.evaluate(
            disp[j],
            {k: f[j] for k, f in loads.items()},
            v=vel[j],
            a=acc[j],
            beta=meta["rayleigh_s"],
        )
        mx = result["elastic"][0, 3]
        root.append(
            dict(
                step=int(t),
                elastic_bending_Nm=mx,
                clamp=result["clamp"],
                max_force_defect_N=np.linalg.norm(result["defect"][:, :3], axis=1).max(),
                max_moment_defect_Nm=np.linalg.norm(result["defect"][:, 3:], axis=1).max(),
            )
        )
        if step == t or (step is None and abs(mx) > peak):
            peak = abs(mx)
            selected = int(t), result
    instant, result = selected
    detail = sections.detail(result, station)
    del result["elastic_by_cell"]
    return dict(
        step=instant,
        time_s=instant * c.dt,
        origins_m=sections.origins,
        components=["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"],
        selection="specified" if step is not None else "largest saved absolute elastic root Mx",
        convention="Action on outboard cells. Loads at the cut belong to the inboard side. Reference quarter-chord moments.",
        modes=c.modes,
        displaced_mass=c.displaced_mass,
        equilibrium="Full-space"
        if not c.modes
        else "Projected. Check the unsolved force and moment defects.",
        case_sha256=sha256(path / "case.json"),
        fields_sha256=sha256(path / "fields.npz"),
        **result,
        station=detail,
        root_history=root,
    )


def display_fields(config, meta, data):
    """Signed elastic actions at the inboard face of each cell and layer.

    Return one value per cell per frame in the same order as the archive.
    Only the elastic assembly is needed, even with displaced-fluid mass.
    """
    if (
        config.get("kind") != "wing"
        or config.get("mount") is not None
        or config.get("mechanics", "linear") != "linear"
    ):
        raise ValueError("section fields require a clamped linear elastic wing")
    solid, ids = _restore(config, meta, data)
    spans = SpanSections(
        solid,
        config["shape"],
        node_ids=data["node_ids"],
        cell_ids=ids,
        axis_xz=(0.25 * config["chord_m"], 0.0),
    )
    nt = config["shape"][2]
    layers = ids % nt
    u = data["u"]
    if u.shape != (len(data["step"]), *solid.points.shape) or np.any(u[:, spans.nodes == 0]):
        raise ValueError("invalid saved displacements or root motion")
    raw = np.empty((len(u), len(ids), 3))
    total = np.empty((len(u), spans.n, 3))
    groups = np.empty((len(u), spans.n, nt, 3))
    for j, disp in enumerate(u):
        summed, contributions = spans._face(solid.element_forces(disp).elastic)
        # Convert N to mN and N m to mN m.
        cols = [3, 4, 2]
        raw[j] = 1e3 * contributions[:, cols]
        total[j] = 1e3 * summed[:, cols]
        grouped = _groups(contributions, nt * spans.cells + layers, spans.n * nt)
        groups[j] = 1e3 * grouped.reshape(spans.n, nt, 6)[:, :, cols]
    return dict(
        station=spans.cells,
        layer=layers,
        station_mm=spans.origins[:, 1] * 1e3,
        layers=nt,
        raw=raw,
        total=total,
        grouped=groups,
    )
