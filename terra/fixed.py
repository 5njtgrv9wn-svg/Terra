"""Rigid-wall control for a finite NACA 0012 wing.

This single-fluid control uses exactly the membrane markers, sign convention,
reference area, kinematics and probe locations of the elastic simulation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import refinement
from .output import save_json
from .profile import sharp_skin, wall_archive
from .sharp import LinkBoundary, score_wall, wall_diagnostics
from .wake import Wake
from .wing import (
    WingCase,
    _astra_sources,
    _clearance,
    _flow_slice,
    _probe_indices,
    astra_module,
    wetted_surface,
)


class Section(WingCase):
    """Spanwise uniform flow using one periodic cell and no end faces."""

    @property
    def flow_options(self):
        opts = super().flow_options
        nx, _, nz = opts["shape"]
        x, _, z = opts["origin"]
        opts["shape"] = (nx, 1, nz)
        opts["origin"] = (x, self.span_m / 2, z)
        return opts

    @property
    def structural_geometry(self):
        section = super().structural_geometry
        faces = {k: v for k, v in section.patches.items() if k not in ("root", "tip")}
        return replace(section, patches=faces)


def fixed_case(params):
    params = dict(params)
    periodic = params.pop("periodic_span", False)
    if type(periodic) is not bool:
        raise ValueError("periodic_span must be boolean")
    solver = Section if periodic else WingCase
    if periodic:
        if "span_m" in params or params["shape"][1] != 1:
            raise ValueError("a periodic section has one span cell and derives its span from dx")
        params["span_m"] = params["chord_m"] / max(1, params["cells_per_chord"])
    c = solver(material=None, modes=0, zeta_first=0.0, controls={}, displaced_mass=False, **params)
    if c.mount is not None or c.checkpoint_every or c.mechanics != "linear":
        raise ValueError("no moving mechanics, mount or checkpoint for the fixed-wing control")
    return c


def run_fixed(params, run, *, observe_load=None):
    """Observe converged loads on the fixed wall without moving its fluid boundary.

    The optional receiver sees independent nodal arrays on every physical
    step. It cannot change the saved reactions or the solver state.
    """
    c = fixed_case(params)
    mesh = c.structural_geometry
    _clearance(c, mesh, periodic_span=isinstance(c, Section))
    surface = sharp_skin(mesh, c) if c.wall == "sharp" else wetted_surface(mesh, c.marker_dx * c.dx)
    wake = Wake(c) if c.wake_interval else None
    astra = astra_module()
    area = c.span_m * c.chord_m
    norm = 0.5 * c.rho_kg_m3 * area * c.speed_m_s**2
    snapshots = set(np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int)) | {c.steps}
    frames, values = [], []
    score = {k: 0.0 for k in ("max_lattice_mach", "peak_density_departure", "max_sgs_ratio")}
    velocity = np.zeros_like(surface.reference)
    relative = surface.reference - [0.25 * c.chord_m, 0.0, 0.0]
    with refinement.flow_class(c, astra)(**c.flow_options) as flow:
        boundary = (
            LinkBoundary(flow, surface, periodic=isinstance(c, Section))
            if c.wall == "sharp"
            else flow
        )
        probes = _probe_indices(flow, c)
        run.metadata.update(
            astra_sha256=_astra_sources(astra, c),
            astra=flow.config,
            markers=surface.count,
            reynolds=c.chord_m * c.speed_m_s / c.nu_m2_s,
            lattice_dt_s=c.dt,
            probe_xyz_m=flow.origin + probes * c.dx,
            slice_y_m=flow.origin[1] + c.dx * (flow.shape[1] // 2),
            reference_area_m2=area,
            periodic_span=isinstance(c, Section),
        )
        save_json(run.path / "metadata.json", run.metadata)
        for i in range(1, c.steps + 1):
            f = boundary.trial(surface.reference, velocity, surface.area)
            flow.commit()
            if observe_load is not None:
                observe_load(i, surface.distribute(f))
            if wake:
                wake.observe(flow)
            diag = flow.diagnostics()
            v = flow.probes(probes)
            drag, side, lift = f.sum(axis=0)
            moment = np.cross(relative, f).sum(axis=0)
            values.append([lift / norm, drag / norm, moment[1] / (norm * c.chord_m)])
            row = dict(
                step=i,
                time_s=flow.time,
                time_chords=flow.time * c.speed_m_s / c.chord_m,
                CL=values[-1][0],
                CD=values[-1][1],
                CM=values[-1][2],
                drag_N=drag,
                side_N=side,
                lift_N=lift,
                root_bending_Nm=moment[0],
                inlet_m_s=flow.inlet_velocity[0],
                gust_m_s=flow.inlet_velocity[2],
                upstream_z_m_s=v["velocity"][0, 2],
                wake_z_m_s=v["velocity"][1, 2],
                upper_p_Pa=v["pressure"][2],
                inlet_p_Pa=v["pressure"][3],
                downstream_p_Pa=v["pressure"][4],
                **wall_diagnostics(diag),
            )
            refinement.record(c, flow, row, score)
            run.record(row)
            score_wall(score, row)
            if i in snapshots:
                section, extra = _flow_slice(flow, c)
                for k, value in extra.items():
                    score[k] = max(score.get(k, 0.0), value)
                frames.append((i, surface.distribute(f), *section))
        if c.save_volume:
            np.savez_compressed(
                run.path / "flow.npz", origin=flow.origin, dx=flow.dx, **flow.fields()
            )
    if wake:
        wake.write(run.path)
    names = ("step", "force", "vorticity_y", "pressure", "nu_sgs")
    np.savez_compressed(
        run.path / "fields.npz",
        points=mesh.points,
        cells=mesh.cells,
        node_ids=np.arange(len(mesh.points)),
        faces=surface.faces,
        **wall_archive(surface),
        **{k: np.asarray(v) for k, v in zip(names, zip(*frames))},
    )
    # Always disclose the averaging window, statistics and persistent drift.
    start = 3 * c.steps // 4
    score["mean_first_step"] = start + 1
    score["ramp_in_window"] = c.ramp_steps > start
    for col, y in zip(("CL", "CD", "CM"), np.asarray(values).T):
        recent = y[start:]
        score["mean_" + col] = float(recent.mean())
        score["std_" + col] = float(recent.std())
        if start > c.steps // 2:
            previous = y[c.steps // 2 : start]
            score["change_" + col] = float(recent.mean() - previous.mean())
            score["previous_std_" + col] = float(previous.std())
    if isinstance(c, Section) and len(values) - start >= 8:
        from .response import dominant

        t = np.arange(start + 1, c.steps + 1) * c.dt
        lift = np.asarray(values)[start:, 0]
        peak = dominant(t, lift)
        score["lift_spectrum"] = peak
        score["lift_St_chord"] = peak["bin_Hz"] * c.chord_m / c.speed_m_s
        score["cycles_in_last_quarter"] = peak["bin_Hz"] * len(t) * c.dt
    return score
