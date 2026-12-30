"""Conforming, sealed fluid volumes in a clamped elastic wing."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import enclosed
from .cavity import Cavity, _boundary, wet_surface
from .coupling import Region
from .mesh import compact_mesh
from .output import write_hex_vtu


@dataclass(frozen=True)
class Pocket:
    """A half-open FE box, optionally restricted to a list of original cell IDs."""

    name: str
    cells: tuple
    rho_kg_m3: float
    sound_m_s: float
    initial_Pa: float = 0.0
    filled: bool = True
    lattice: enclosed.Options = None
    cell_ids: tuple = None

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not re.fullmatch(r"[a-z][a-z0-9]{0,30}", self.name)
            or self.name == "outer"
        ):
            raise ValueError("use a distinct lowercase pocket name starting with a letter")
        if (
            not isinstance(self.cells, (tuple, list))
            or len(self.cells) != 2
            or any(
                not isinstance(row, (tuple, list))
                or len(row) != 3
                or any(type(x) is not int for x in row)
                for row in self.cells
            )
        ):
            raise ValueError("pocket cells need integer [start, stop] triples")
        object.__setattr__(self, "cells", tuple(tuple(row) for row in self.cells))
        if self.cell_ids is not None:
            if self.lattice is not None:
                raise ValueError("irregular pockets require an acoustic fluid")
            ids = self.cell_ids
            if (
                not isinstance(ids, (tuple, list))
                or not ids
                or any(type(x) is not int or x < 0 for x in ids)
                or any(x >= y for x, y in zip(ids, ids[1:]))
            ):
                raise ValueError("pocket cell_ids must be strictly increasing nonnegative integers")
            object.__setattr__(self, "cell_ids", tuple(ids))
        values = (self.rho_kg_m3, self.sound_m_s, self.initial_Pa)
        if (
            type(self.filled) is not bool
            or any(type(x) not in (int, float) or not np.isfinite(x) for x in values)
            or min(values[:2]) <= 0
            or (not self.filled and self.initial_Pa != 0)
        ):
            raise ValueError("check pocket density, sound speed, pressure and fill")
        if self.lattice is not None:
            if not self.filled:
                raise ValueError("an empty chamber cannot have a lattice")
            if not isinstance(self.lattice, enclosed.Options):
                try:
                    object.__setattr__(self, "lattice", enclosed.Options(**self.lattice))
                except TypeError as err:
                    raise ValueError("invalid interior lattice options") from err
        bulk = self.rho_kg_m3 * self.sound_m_s * self.sound_m_s
        if self.lattice and abs(self.initial_Pa) >= 0.5 * bulk:
            raise ValueError("lattice pressure is outside the density limit")
        if not abs(self.initial_Pa) < bulk < np.inf:
            raise ValueError("initial gauge pressure must be small relative to bulk modulus")

    def box(self, margin=0):
        return tuple(slice(a - margin, b + margin) for a, b in zip(*self.cells))

    def element_ids(self, shape):
        """Original element numbers in C order with thickness varying fastest."""
        if self.cell_ids is not None:
            return np.asarray(self.cell_ids, dtype=np.intp)
        return np.ravel_multi_index(np.mgrid[self.box()].reshape(3, -1), shape)


def parse(c):
    """Validate geometry without allocating arrays proportional to domain size."""
    if not isinstance(c.pockets, (tuple, list)):
        raise ValueError("pockets must be an array of sealed volumes")
    if not c.pockets:
        return ()
    if (
        c.mount is not None
        or c.section_only
        or c.material is None
        or c.mechanics != "linear"
        or c.wall != "sharp"
    ):
        raise ValueError("pockets require a 3-D linear elastic clamped wing with a sharp wall")
    pockets = []
    for data in c.pockets:
        try:
            p = data if isinstance(data, Pocket) else Pocket(**data)
        except TypeError as exc:
            raise ValueError("invalid pocket definition") from exc
        if any(not 0 < a < b < n for a, b, n in zip(*p.cells, c.shape)):
            raise ValueError("keep a solid skin between each pocket and the exterior")
        if p.cell_ids is not None:
            from .trapped import check_region

            check_region(p, c.shape)
        for other in pockets:
            if other.name == p.name:
                raise ValueError("pocket names must be unique")
            if any(b < u or v < a for a, b, u, v in zip(*p.cells, *other.cells)):
                continue
            if p.cell_ids is not None or other.cell_ids is not None:
                from .trapped import touches

                if not touches(p, other, c.shape):
                    continue
            raise ValueError("leave at least one cell of wall between pockets")
        pockets.append(p)
    return tuple(pockets)


def masks(c):
    """Permanent void and its one-cell protective shell, including corner cells."""
    void = np.zeros(c.shape, dtype=bool)
    if not c.pockets:
        return void.ravel(), void.copy().ravel()
    from scipy.ndimage import binary_dilation

    for pocket in c.pockets:
        void.flat[pocket.element_ids(c.shape)] = True
    shell = binary_dilation(void, structure=np.ones((3, 3, 3), bool))
    return void.ravel(), (shell & ~void).ravel()


def carve(c, mesh):
    if not c.pockets:
        return mesh
    void, _ = masks(c)
    ids = np.flatnonzero(~void)
    compact = compact_mesh(mesh, np.unique(mesh.cells[ids]), ids)
    if any(p.cell_ids is not None for p in c.pockets):
        from .wing_cut import validate_topology

        validate_topology(compact.cells)
    return compact


def validate_cut(c, ids):
    if c.pockets:
        void, walls = masks(c)
        if np.any(void[ids]) or not np.isin(np.flatnonzero(walls), ids).all():
            raise ValueError("the cut must preserve all pocket voids and walls")


def wall_nodes(c, mesh):
    """Return compact structure nodes that can receive chamber pressures."""
    nodes = []
    for p in c.pockets:
        if p.filled:
            from .trapped import logical_cells

            wet = np.unique(_boundary(logical_cells(p, c.shape)))
            nodes.append(mesh.indices.ravel()[wet])
    ids = np.concatenate(nodes) if nodes else np.empty(0, dtype=int)
    if np.any(ids < 0):
        raise ValueError("a pocket wet node was removed")
    return ids


def regions(c, mesh, *, resources=None):
    """Build independent fluid solvers with coincident, oppositely wound wet faces."""
    if not any(p.filled for p in c.pockets):
        return ()
    validate_cut(c, mesh.cell_ids)
    full = c.structural_geometry
    result = []
    for p in c.pockets:
        if not p.filled:
            continue
        original = full.cells[p.element_ids(c.shape)]
        nodes = np.unique(original)
        cells = np.searchsorted(nodes, original)
        wet = _boundary(cells)[:, [0, 3, 2, 1]]
        faces = np.searchsorted(mesh.node_ids, nodes[wet])
        if faces.max() >= len(mesh.points) or not np.array_equal(mesh.node_ids[faces], nodes[wet]):
            raise ValueError("pocket lacks a conforming solid wall")
        if p.lattice:
            from .wing import astra_module

            surface = enclosed.skin(mesh.points, faces)
            fluid = enclosed.Enclosed(c, p, surface, astra_module().Flow)
            if resources is not None:
                resources.callback(fluid.close)
            result.append(Region(p.name, fluid, surface))
            continue
        surface = wet_surface(mesh.points, faces)
        fluid = Cavity(
            full.points[nodes],
            cells,
            surface,
            dt=c.dt,
            rho=p.rho_kg_m3,
            speed=p.sound_m_s,
            p0=p.initial_Pa,
            wet_faces=wet,
        )
        result.append(Region(p.name, fluid, surface))
    return tuple(result)


def metadata(c, regions):
    by_name = {r.name: r.flow for r in regions}
    specs = {}
    for p in c.pockets:
        data = dict(filled=p.filled, cells=p.cells)
        if p.cell_ids is not None:
            data["cell_ids"] = p.cell_ids
        if p.filled:
            fluid = by_name[p.name]
            if p.lattice:
                specs[p.name] = dict(data, **fluid.metadata())
                continue
            data.update(
                nodes=len(fluid.points),
                elements=len(fluid.cells),
                volume_m3=fluid.volume,
                fluid_mass_kg=fluid.volume * fluid.rho,
                bulk_Pa=fluid.bulk,
                sound_m_s=fluid.speed,
                markers=fluid.surface.count,
                initial_Pa=p.initial_Pa,
                start_energy_J=fluid.energy(),
                start_step=fluid.step,
            )
        specs[p.name] = data
    return specs


def force(region):
    return region.surface.distribute(region.flow.forces())


def checkpoint(regions):
    return {
        f"pocket_{r.name}_{k}": value for r in regions for k, value in r.flow.checkpoint().items()
    }


def lattice_files(regions, root, step):
    return {
        r.name: root / f"{step:09d}-inside-{r.name}.npz"
        for r in regions
        if isinstance(r.flow, enclosed.Enclosed)
    }


def restore(regions, archive, step, *, lattices=None, displacement=None, controls=None):
    for r in regions:
        prefix = f"pocket_{r.name}_"
        fields = {k[len(prefix) :]: archive[k] for k in archive if k.startswith(prefix)}
        if isinstance(r.flow, enclosed.Enclosed):
            r.flow.restore(lattices[r.name], fields, step, displacement, controls)
            continue
        if set(fields) != {"step", "pressure", "potential", "swept"}:
            raise ValueError(f"incomplete pocket checkpoint for {r.name}")
        r.flow.restore(**fields, expected_step=step)


class Recorder:
    """Keep independent energy and volume accounts across a coupled segment."""

    def __init__(self, regions, last, *, outer_impulse=False):
        self.outer_impulse = outer_impulse
        self.regions = regions
        self.previous = {r.name: force(r) for r in regions}
        self.outer = last.copy()
        for f in self.previous.values():
            self.outer -= f
        self.initial = {r.name: r.flow.energy() for r in regions if isinstance(r.flow, Cavity)}
        self.grids = {
            r.name: enclosed.Monitor(r.flow)
            for r in regions
            if isinstance(r.flow, enclosed.Enclosed)
        }
        self.exchange = 0.0
        self.frames = {r.name: [] for r in regions}

    def observe(self, result, old, outer, row, score):
        du = result.state.u - old.u
        outer_work = (
            float(np.sum(outer * du))
            if self.outer_impulse
            else float(0.5 * np.sum((outer + self.outer) * du))
        )
        self.outer = outer
        row["outer_work_J"] = outer_work
        supplied = outer_work
        delta = 0.0
        viscous_work = 0.0
        for r in self.regions:
            name, f = r.name, r.flow
            current = r.surface.distribute(result.marker_forces[name])
            impulse = isinstance(f, enclosed.Enclosed) and f.time_scheme == "impulse"
            work = (
                float(np.sum(current * du))
                if impulse
                else float(0.5 * np.sum((current + self.previous[name]) * du))
            )
            self.previous[name] = current
            supplied += work
            if name in self.grids:
                viscous_work += work
                values = self.grids[name].observe(current.sum(axis=0))
                values["work_quadrature_gap_J"] = (
                    work - values["stream_work_J" if impulse else "endpoint_work_J"]
                )
                extra = (
                    "mass_defect_kg",
                    "impulse_defect_Ns",
                    "peak_speed_m_s",
                    "peak_mach",
                    "peak_eddy_m2_s",
                    "work_quadrature_gap_J",
                )
            else:
                b = f.balance
                delta += f.energy() - self.initial[name]
                values = dict(
                    mean_Pa=f.mean_pressure,
                    peak_Pa=float(np.abs(f.pressure).max()),
                    volume_change_m3=f.volume_change,
                    mass_defect_m3=b["mass_defect_m3"],
                    compression_J=b["compression_J"],
                    kinetic_J=b["kinetic_J"],
                    fluid_defect_J=b["defect_J"],
                    wall_J=b["wall_J"],
                    transfer_defect_J=work + b["wall_J"],
                )
                extra = ("mass_defect_m3", "transfer_defect_J", "fluid_defect_J")
            err = result.history[-1]["regions"][name]
            values.update(
                work_J=work,
                power_gap_W=result.power_defect[name],
                resultant_N=float(np.linalg.norm(current.sum(axis=0))),
                residual_m=err["u_m"],
                residual_m_s=err["v_m_s"],
                residual_N=err["f_N"],
                ratio=max(err["ratio_u"], err["ratio_v"], err["ratio_f"]),
            )
            row.update({f"{name}_{k}": value for k, value in values.items()})
            rec = score.setdefault("pockets", {}).setdefault(name, {})
            for key in (
                "peak_Pa",
                "ratio",
                "volume_change_m3",
                *extra,
                "power_gap_W",
                "resultant_N",
            ):
                rec[key] = max(rec.get(key, 0.0), abs(values[key]))
            rec["max_abs_dV_over_V"] = rec["volume_change_m3"] / f.volume
            rec["max_abs_p_over_bulk"] = rec["peak_Pa"] / f.bulk
        # The control volume includes the solid and acoustic fluids. Every
        # viscous lattice supplies measured work to its respective interface.
        self.exchange += row["work_J"] - outer_work - viscous_work
        row["joint_defect_J"] = row["energy_error_J"] + self.exchange + delta
        row["work_decomposition_error_J"] = row["work_J"] - supplied
        for k in ("joint_defect_J", "work_decomposition_error_J"):
            score["max_" + k] = max(score.get("max_" + k, 0.0), abs(row[k]))

    def snapshot(self, step):
        for r in self.regions:
            f = r.flow
            if r.name in self.grids:
                self.grids[r.name].snapshot(step, self.previous[r.name])
                continue
            self.frames[r.name].append(
                (step, f.pressure, f.potential, f.velocity, self.previous[r.name])
            )

    def write(self, root):
        for r in self.regions:
            f = r.flow
            if r.name in self.grids:
                self.grids[r.name].write(root / ("pocket-" + r.name))
                continue
            keys = ("step", "pressure_Pa", "potential_m2_s", "velocity_m_s", "force")
            data = {k: np.asarray(v) for k, v in zip(keys, zip(*self.frames[r.name]))}
            path = root / ("pocket-" + r.name)
            np.savez_compressed(
                path.with_suffix(".npz"),
                points=f.points,
                cells=f.cells,
                volumes=f.volumes,
                wet_faces=f.wet_faces,
                solid_faces=r.surface.faces,
                **data,
            )
            write_hex_vtu(
                path.with_suffix(".vtu"),
                f.points,
                f.cells,
                dict(pressure_Pa=f.pressure, potential_m2_s=f.potential),
                dict(velocity_m_s=f.velocity, volume_m3=f.volumes),
            )
