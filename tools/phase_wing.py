"""Coupled grid-origin quadrature for the linear spring-wing diagnostic.

Every grid advances its own populations from rest. The one moving structure
sees their instantaneous *mean* reaction. This is a numerical sensitivity
control for a periodically repeated exterior, not a physical extra fluid.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np

from terra.cli import read_case
from terra.coupling import Controls, Coupled, Region
from terra.mount import MountedWing
from terra.output import Run, save_json, sha256
from terra.sharp import LinkBoundary
from terra.wing import (
    WingCase,
    _astra_sources,
    _displaced_inertia,
    _dry_frequency,
    _flow_slice,
    _markers,
    _probe_indices,
    _record,
    astra_module,
    build_wing,
)


def quadrature(count):
    if type(count) is not int or count < 1:
        raise ValueError("need a positive whole number of independent grids")
    return (np.arange(count) + 0.5) / count - 0.5


class Portion:
    """Scale only the returned reaction. Keep the actual prescribed wall motion."""

    def __init__(self, participant, count):
        self.participant = participant
        self.count = count

    @property
    def step(self):
        return self.participant.step

    @property
    def dt(self):
        return self.participant.dt

    def trial(self, positions, velocities, areas):
        return self.participant.trial(positions, velocities, areas) / self.count

    def rollback(self):
        self.participant.rollback()

    def commit(self):
        self.participant.commit()


def fixture(config):
    d = dict(config)
    if d.pop("kind", None) != "wing":
        raise ValueError("use a moving wing case")
    c = WingCase(**d)
    if (
        c.mount is None
        or c.rigid_support
        or c.support_motion != "linear"
        or c.pockets
        or c.fine_box is not None
        or c.section_only
        or c.link_retry
        or c.outer_time_scheme != "endpoint"
        or c.offset_dx != 0
        or c.root_pulse
        or c.track_extrema
        or c.wake_interval
        or c.save_volume
        or c.checkpoint_every
        or c.boundary not in ("open", "radiation")
    ):
        raise ValueError(
            "use a free linear elastic spring wing with endpoint forcing, a centered uniform "
            "exterior, strict coupling, no checkpoints and no extra field outputs"
        )
    return c


def _row(c, mesh, surface, system, result, old, last, flows, probes, tip, displaced):
    # First build the ordinary support diagnostics from the combined reaction.
    contributions = list(result.marker_forces.values())
    aggregate = replace(
        result,
        marker_forces={"outer": sum(contributions)},
        power_defect={"outer": sum(result.power_defect.values())},
    )
    row = _record(c, system, flows[0], mesh, tip, aggregate, last, old, probes[0], displaced)
    # Assert the transpose map commutes with summing over quadrature points.
    mapped = surface.distribute(aggregate.marker_forces["outer"])
    if not np.allclose(mapped, result.force, rtol=2e-12, atol=1e-18):
        raise ValueError("inconsistent nodal force average")
    history = result.history[-1]["regions"]
    n = len(flows)
    row["residual_N"] = max(a["f_N"] for a in history.values()) * n
    # Probe coordinates use the nearest site on each shifted grid.
    observed = [f.probes(p) for f, p in zip(flows, probes)]
    for k, j in (("upstream_z_m_s", 0), ("wake_z_m_s", 1)):
        row[k] = float(np.mean([o["velocity"][j, 2] for o in observed]))
    for k, j in (("upper_p_Pa", 2), ("inlet_p_Pa", 3), ("downstream_p_Pa", 4)):
        row[k] = float(np.mean([o["pressure"][j] for o in observed]))
    records = [flow.diagnostics() for flow in flows]
    row["ib_body_J"] = np.mean([r["ib_body_work"] for r in records])
    if c.wall == "diffuse":
        row["slip_rms_m_s"] = np.sqrt(np.mean([r["slip_rms"] ** 2 for r in records]))
        row["slip_max_m_s"] = max(r["slip_max"] for r in records)
        row["ib_fluid_J"] = np.mean([r["ib_fluid_energy_change"] for r in records])
    else:
        # Count transitions on every lattice, average the extensive fluid quantities.
        for key in ("links", "fallback_links", "solid_sites", "covered_sites", "uncovered_sites"):
            row[key] = sum(r[key] for r in records)
        for key, name in (
            ("volume_m3", "solid_volume"),
            ("wall_mass_error_kg", "wall_mass_error"),
            ("wall_mass_correction_kg", "wall_mass_correction"),
        ):
            row[key] = np.mean([r[name] for r in records])
        for i, ax in enumerate("xyz"):
            row["wall_transport_" + ax + "_Ns"] = np.mean(
                [r["wall_transport_impulse"][i] for r in records]
            )
    scale = 0.5 * c.rho_kg_m3 * c.speed_m_s**2 * c.span_m * c.chord_m
    for j, weighted in enumerate(contributions):
        drive = np.einsum("kij,ij->k", system.dynamics.phi[:2], surface.distribute(weighted))
        row[f"grid_{j}_CL"] = n * weighted[:, 2].sum() / scale
        row[f"grid_{j}_Qh_J"] = n * drive[0]
        row[f"grid_{j}_Qa_Nm"] = n * drive[1]
    return row


def run(config, count, out):
    offsets = quadrature(count)
    c = fixture(config)
    astra = astra_module()
    mesh, surface, solid = build_wing(c)
    basis = solid.modes(c.modes)
    hz = _dry_frequency(c, solid, basis[0][0])
    dynamics = MountedWing(c, solid, basis, 2 * c.zeta_first / (2 * np.pi * hz))
    with Run(out, dict(config, grid_origins_dx=offsets)) as output, ExitStack() as stack:
        flows, probes, regions = [], [], []
        for j, z in enumerate(offsets):
            opts = replace(c, offset_dx=float(z))
            flow = stack.enter_context(astra.Flow(**opts.flow_options))
            participant = LinkBoundary(flow, surface) if c.wall == "sharp" else flow
            flows.append(flow)
            probes.append(_probe_indices(flow, opts))
            regions.append(
                Region("outer" if not j else f"grid{j}", Portion(participant, count), surface)
            )
        controls = Controls(**c.controls)
        system = Coupled(
            dynamics,
            dynamics.initial(),
            regions,
            controls=replace(controls, force_atol=controls.force_atol / count),
        )
        output.metadata.update(
            astra_sha256=_astra_sources(astra, c),
            driver_sha256=sha256(Path(__file__)),
            flow_configs=[f.config for f in flows],
            physical_force_atol_N=controls.force_atol,
            mounted_frequencies_Hz=dynamics.frequencies,
            dry_clamped_first_Hz=hz,
            total_dry_mass_kg=dynamics.dry_mass_kg,
            rig=dynamics.rig_properties(),
            integration="equal-weight midpoint quadrature on one vertical lattice interval",
        )
        tip, displaced = _markers(c, mesh), _displaced_inertia(c, solid)
        last = np.zeros_like(mesh.points)
        net, e0 = 0.0, sum(dynamics.energy(system.state))
        frames = set(np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int)) | {c.steps}
        stored = []
        sampled_peaks = [dict() for _ in flows]
        limit, defect = 0.0, 0.0
        for i in range(1, c.steps + 1):
            old = system.state
            result = system.advance()
            if any(f.step != i for f in flows):
                raise ValueError("a fluid missed the shared physical step")
            row = _row(c, mesh, surface, system, result, old, last, flows, probes, tip, displaced)
            net += row["work_J"] - row["damping_J"]
            row["energy_error_J"] = row["kinetic_J"] + row["elastic_J"] - e0 - net
            limit = max(limit, row["ratio"])
            defect = max(defect, abs(row["energy_error_J"]))
            output.record(row)
            last = result.force
            if i in frames:
                for f, peaks in zip(flows, sampled_peaks):
                    _, snapshot = _flow_slice(f, c)
                    for key, value in snapshot.items():
                        if not np.isfinite(value):
                            raise ValueError("nonfinite flow sample")
                        peaks[key] = max(peaks.get(key, 0.0), float(value))
                forces = [surface.distribute(q) * count for q in result.marker_forces.values()]
                stored.append((i, system.state.u.copy(), last.copy(), np.stack(forces)))
        step, u, force, per_grid = map(np.asarray, zip(*stored))
        np.savez_compressed(
            output.path / "samples.npz",
            step=step,
            points=mesh.points,
            cells=mesh.cells,
            displacement=u,
            force=force,
            grid_force=per_grid,
            modes=basis[1],
            support_shapes=dynamics.phi[:2],
        )
        summary = dict(
            steps=system.step,
            max_ratio=limit,
            max_energy_error_J=defect,
            sampled_fluid_peaks=sampled_peaks,
            samples_sha256=sha256(output.path / "samples.npz"),
        )
        save_json(output.path / "summary.json", summary)
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("--members", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(run(read_case(a.case), a.members, a.out))


if __name__ == "__main__":
    main()
