"""Resolution and workload estimates, and a dry-basis linear stability screen."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .crossflow import Crossflow
from .fixed import fixed_case
from .flutter import elastic_wing
from .mesh import chord_stations, naca0012
from .mount import MountedWing
from .wing import WingCase, build_wing


def _outlet(c, dt):
    """Axial acoustic scale for a velocity inlet and a fixed-pressure outlet."""
    sound = c.dx / (dt * np.sqrt(3.0))
    length = (c.flow_options["shape"][0] - 1) * c.dx
    diagnostics = dict(
        boundary=c.boundary,
        collision=c.collision,
        sound_speed_m_s=sound,
        domain_length_m=length,
        ramp_acoustic_transits=c.ramp_steps * dt * sound / length,
    )
    if c.boundary == "open":
        # Ideal 1-D estimate without convection or blockage. Real modes and
        # reflections depend on Mach number, the geometry and the stencil.
        quarter = sound / (4.0 * length)
        diagnostics["axial_quarter_wave_Hz"] = quarter
        if getattr(c, "gust_amplitude_m_s", 0):
            diagnostics["gust_to_quarter_wave_ratio"] = c.gust_frequency_Hz / quarter
    return diagnostics


def _grid_bytes(c):
    nx, ny, nz = c.flow_options["shape"]
    # Two population fields with the subgrid viscosity, site and row
    # indices, and two temporary outlet planes of four doubles per site.
    scratch = 64 * ny * nz if c.flow_options.get("boundary") == "radiation" else 0
    if getattr(c, "sgs", None) == "wale":
        scratch += 3 * 8 * nx * ny * nz
        if c.hrr is not None:
            scratch += 2 * 8 * nx * ny * nz
    return (2 * 20 * 8 + 4) * nx * ny * nz + 4 * nx * ny + scratch


def _case(config):
    args = dict(config)
    kind = args.pop("kind")
    if kind == "wing":
        return WingCase(**args)
    if kind == "beam-wing":
        from .beam_wing import beam_case

        return beam_case(args)[0]
    if kind == "rigid-wing":
        return fixed_case(args)
    if kind == "pitch":
        from .pitch import pitch_case

        return pitch_case(args)[0]
    raise ValueError("expected a wing, beam-wing, pitch or rigid-wing case")


def section_resolution(c, *, fluid=False):
    """Geometric diagnostics independent of fluid stepping or the solid basis."""
    if fluid and c.skin_panels:
        x = 0.5 * (1.0 - np.cos(np.pi * np.arange(c.skin_panels + 1) / c.skin_panels))
    else:
        x = chord_stations(c.shape[0], cosine=c.cosine)
    h = naca0012(x) * (c.thickness_ratio / 0.12)
    width = np.diff(x)
    area = width @ (h[1:] + h[:-1])
    # The sharp-edge polynomial is degree eight in s = sqrt(x). The
    # Jacobian gives degree nine, integrated exactly with five Gauss nodes.
    a, b = np.sqrt(x[[0, -1]])
    r, w = np.polynomial.legendre.leggauss(5)
    s = a + 0.5 * (r + 1.0) * (b - a)
    exact = 2.0 * (b - a) * (w @ (s * naca0012(s**2))) * (c.thickness_ratio / 0.12)
    thickness = 2.0 * h * c.cells_per_chord
    lo = np.minimum(thickness[1:], thickness[:-1])
    hi = np.maximum(thickness[1:], thickness[:-1])

    # Keep the original three-cell diagnostic even when the transfer changes.
    def fraction(k):
        thin = np.divide(k - lo, hi - lo, out=(lo < k).astype(float), where=hi != lo)
        return float(width @ thin.clip(0, 1) / width.sum())

    transfer = {}
    if c.wall == "diffuse":
        k = {"linear": 2, "roma": 3, "bao5": 5}[c.marker_kernel]
        transfer = dict(
            marker_support_cells=k,
            chord_fraction_thinner_than_marker_support=fraction(k),
        )
    out = dict(
        first_panel_chord_fraction=float(width[0]),
        section_area_m2=float(area * c.chord_m**2),
        relative_area_error=float(area / exact - 1),
        max_thickness_cells=float(thickness.max()),
        chord_fraction_thinner_than_3_cells=fraction(3),
        **transfer,
    )
    if c.section_thickness_scale is not None:
        scale = np.asarray(c.section_thickness_scale)
        # Uniform span spacing, linear section ordinates between stations.
        areas = scale * out["section_area_m2"]
        peaks = scale * out["max_thickness_cells"]
        out["station_areas_m2"] = areas.tolist()
        out["section_area_m2"] = float((areas[1:] + areas[:-1]).mean() / 2)
        if c.wall == "sharp" and (fluid or not c.skin_panels):
            # Splitting each planform quad on 0--2 changes its mean
            # ordinate by (h00 + h11 - h01 - h10)/12. Opposite skins
            # double the correction, which telescopes along the span.
            delta = (width @ np.diff(h)) * (scale[-1] - scale[0]) / (6 * c.shape[1])
            out["triangulated_wall_volume_m3"] = float(
                c.span_m * (out["section_area_m2"] + c.chord_m**2 * delta)
            )
        out["station_max_thickness_cells"] = peaks.tolist()
        out["max_thickness_cells"] = float(peaks.max())
        # A generous root section must not hide a poorly resolved tip.
        limits = {"3_cells": 3}
        if transfer:
            limits["marker_support"] = transfer["marker_support_cells"]
        for label, limit in limits.items():
            name = "chord_fraction_thinner_than_" + label
            fractions = [
                1.0 if peak < limit else fraction(limit / s) for s, peak in zip(scale, peaks)
            ]
            out["station_" + name] = fractions
            out[name] = max(fractions)
    return out


def _hydro_estimate(config, pilot):
    """Rigid preparation, free response and rigid comparison use separate costs."""
    from .hydrofoil import Hydrofoil

    def params(raw):
        if raw.get("kind") != "hydrofoil":
            raise ValueError("expected a hydrofoil pilot")
        return Hydrofoil(**{k: v for k, v in raw.items() if k != "kind"})

    c = params(config)
    nx, ny, nz = shape = c.flow_options["shape"]
    sites = nx * ny * nz
    if sites > 2**31 - 1:
        raise ValueError("too many lattice sites for ASTRA's 32-bit site indices")
    nodes = int(np.prod(np.array(c.shape) + 1))
    cells = int(np.prod(c.shape))
    planes = nz // (2 if c.confinement == "mirror-z" else 1)
    phases = dict(precursor=c.rigid_steps, coupled=c.steps, control=c.steps * c.paired_rigid)
    populations = sites * 160 if c.paired_rigid else 0
    output = dict(
        kind="hydrofoil",
        shape=shape,
        sites=sites,
        native_grid_bytes=_grid_bytes(c),
        steps=c.steps,
        phase_steps=phases,
        lattice_updates=sites * sum(phases.values()),
        dx_m=c.dx,
        dt_s=c.dt_s,
        duration_s=c.steps * c.dt_s,
        rigid_duration_s=c.rigid_steps * c.dt_s,
        lattice_sound_m_s=c.dx / (c.dt_s * np.sqrt(3)),
        lattice_speed=c.speed_m_s * c.dt_s / c.dx,
        molecular_tau=0.5 + 3 * c.nu_m2_s * c.dt_s / c.dx**2,
        checkpoint_populations_bytes=populations,
        peak_checkpoint_disk_bytes=populations,
        field_copy_bytes=48 * sites,
        snapshot_uncompressed_bytes=c.snapshots * (12 * nx * planes + nodes * 96 + cells * 16 + 16),
        note="Grid and array sizes only. Allow for surface data, FE factors, "
        "saved modes, copies, Python, CSV, geometry and VTU.",
    )
    if pilot is not None:
        folder = Path(pilot)
        status = json.loads((folder / "status.json").read_text())
        other = params(json.loads((folder / "case.json").read_text()))
        ignored = {"ramp_steps", "rigid_steps", "steps", "snapshots"}
        baseline = asdict(other)
        if (
            status["status"] != "complete"
            or status["samples"] != other.steps
            or any(v != baseline[k] for k, v in asdict(c).items() if k not in ignored)
        ):
            raise ValueError("expected a matching completed hydrofoil pilot")
        result = json.loads((folder / "summary.json").read_text())
        times = {"coupled": result["coupled_seconds"]}
        costs = {"coupled": times["coupled"] / other.steps}
        for phase in ("precursor", "control"):
            if phases[phase]:
                r = result[phase]
                times[phase] = r["seconds"]
                costs[phase] = r["seconds"] / r["steps"]
        if not all(np.isfinite(v) and v > 0 for v in costs.values()):
            raise ValueError("invalid hydrofoil timings")
        overhead = max(0.0, status["elapsed_s"] - sum(times.values()))
        output.update(
            pilot_overhead_s=overhead,
            seconds_per_step_by_phase=costs,
            projected_wall_s=overhead + sum(phases[k] * v for k, v in costs.items()),
            timing_note="Each phase scaled by its own steps. One-time setup and "
            "storage overhead taken from the pilot. Coupling iterations and I/O can change.",
        )
    return output


def estimate(config, pilot=None):
    """Give a lower bound for memory before a run. Does not require ASTRA."""
    if config["kind"] == "blade":
        from .blade import estimate_blade

        return estimate_blade(config, pilot)
    if config["kind"] == "plunge":
        from .plunge import estimate_plunge

        return estimate_plunge(config, pilot)
    if config["kind"] == "square-flag":
        from .square_flag import estimate_square_flag

        return estimate_square_flag(config, pilot)
    if config["kind"] == "hydrofoil":
        return _hydro_estimate(config, pilot)
    if config["kind"] == "crossflow":
        c = Crossflow(**{k: v for k, v in config.items() if k != "kind"})
        nx, ny, nz = c.flow_options["shape"]
        n = nx * ny * nz
        out = dict(
            kind="crossflow",
            **_outlet(c, c.dt_s),
            shape=(nx, ny, nz),
            sites=n,
            steps=c.steps,
            dx_m=c.dx,
            dt_s=c.dt_s,
            duration_s=c.dt_s * c.steps,
            lattice_updates=n * c.steps,
            diameter_transits=c.steps * c.lattice_speed / c.cells_per_diameter,
            acoustic_Courant=c.bore["sound_speed_m_s"] * c.dt_s * c.shape[2] / c.length_m,
            reynolds=2 * c.outer_m * c.speed_m_s / c.nu_m2_s,
            native_grid_bytes=_grid_bytes(c),
            field_copy_bytes=48 * n,
            structural_cells=int(np.prod(c.shape)),
            note="Flow allocations only. Budget separately for FE factors and snapshots.",
        )
        if c.volumetric:
            from .bore import dimensions

            _, nodes, elements = dimensions(*c.shape[1:], c.bore.get("radial_layers"))
            count = 1 if c.steps == 1 else max(2, min(c.steps, c.snapshots))
            out.update(
                bore_model="acoustic-3d",
                fluid_nodes=nodes,
                fluid_cells=elements,
                bore_snapshot_bytes=8 * (nodes + 3 * elements) * count,
            )
        if pilot is not None:
            folder = Path(pilot)
            status = json.loads((folder / "status.json").read_text())
            base = json.loads((folder / "case.json").read_text())
            keys = (
                "kind",
                "shape",
                "cells_per_diameter",
                "length_m",
                "outer_m",
                "clearance",
                "threads",
                "ib_iterations",
                "modes",
            )
            if (
                status["status"] != "complete"
                or not status["samples"]
                or c.boundary != base.get("boundary", "open")
                or c.collision != base.get("collision", "regularized")
                or c.bore.get("model", "duct") != base.get("bore", {}).get("model", "duct")
                or c.bore.get("radial_layers") != base.get("bore", {}).get("radial_layers")
                or any(config.get(k) != base.get(k) for k in keys)
            ):
                raise ValueError("expected a completed matching crossflow pilot")
            out["projected_wall_s"] = c.steps * status["elapsed_s"] / status["samples"]
        return out
    c = _case(config)
    nx, ny, nz = shape = c.flow_options["shape"]
    n = nx * ny * nz
    if n > 2**31 - 1:
        raise ValueError("too many lattice sites for ASTRA's 32-bit site indices")
    native = _grid_bytes(c)
    checkpoint = 20 * 8 * n if c.checkpoint_every else 0
    blend_checkpoint = 8 * n if c.checkpoint_every and c.hrr is not None else 0
    rigid = config["kind"] == "rigid-wing"
    snapshots = min(max(c.snapshots, 2), c.steps)
    nodes = int(np.prod(np.array(c.shape) + 1))
    hexes = int(np.prod(c.shape))
    # Two immutable checkpoint generations coexist briefly. One remains.
    # NPZ and VTU metadata, OS caches, FE factors and Python are not estimated.
    body = c.support_motion == "rotating" and not c.rigid_support
    # Mixed and pure interval forcing retain work-conjugate snapshots in
    # addition to the end-equilibrium loads. Empty spaces exert no force.
    increment = False
    if config["kind"] in ("wing", "beam-wing"):
        from .harmonic_design import load_timing

        increment = load_timing(c) != "endpoint"
    frames = snapshots * (
        nx * nz * 3 * 4
        + (nodes * 3 * 8 if increment else 0)
        + nodes * (3 if rigid else (15 if body else 12)) * 8
        + (0 if rigid else hexes * 16)
        + (nodes * 3 * 8 if c.root_pulse is not None else 0)
    )
    out = dict(
        kind=config["kind"],
        **_outlet(c, c.dt),
        shape=shape,
        sites=n,
        steps=c.steps,
        lattice_updates=n * c.steps,
        dx_m=c.dx,
        dt_s=c.dt,
        duration_s=c.dt * c.steps,
        chord_transits=c.steps * c.lattice_speed / c.cells_per_chord,
        thickness_cells=c.thickness_ratio * c.cells_per_chord,
        section=section_resolution(c),
        wall=c.wall,
        Mach_lattice=np.sqrt(3) * c.lattice_speed,
        reynolds=c.chord_m * c.speed_m_s / c.nu_m2_s,
        molecular_tau=0.5 + 3 * c.nu_m2_s * c.dt / (c.dx**2),
        native_grid_bytes=native,
        field_copy_bytes=48 * n,
        checkpoint_populations_bytes=checkpoint,
        peak_checkpoint_disk_bytes=2 * (checkpoint + blend_checkpoint),
        snapshot_uncompressed_bytes=frames,
        final_volume_uncompressed_bytes=48 * n if c.save_volume else 0,
        structural_cells=0
        if (rigid or c.rigid_support or config["kind"] in ("pitch", "beam-wing"))
        else hexes,
        section_only=c.section_only,
        note="Grid and array payloads only. Budget extra for FE factors, marker scratch, "
        "Python, copies, CSV and VTU.",
    )
    if c.section_thickness_scale is not None:
        cells = out["thickness_cells"] * np.asarray(c.section_thickness_scale)
        out["thickness_cells_by_station"] = cells.tolist()
        out["thickness_cells"] = float(cells.max())
    if c.hrr is not None:
        out["hrr_checkpoint_bytes"] = blend_checkpoint
        out["field_copy_bytes"] += 8 * n
    if config["kind"] == "beam-wing":
        out["generalized_coordinates"] = c.modes
        out["beam_history_bytes"] = (1 + 4 * c.modes) * (c.steps + 1) * 8
    if c.fine_box is not None:
        from . import refinement

        refinement.estimate(c, out)
    if c.pockets:
        from .pockets import masks

        void, walls = masks(c)
        out["structural_cells"] -= int(void.sum())
        out["pocket_wall_cells"] = int(walls.sum())
        out["pocket_cells"] = out["pocket_nodes"] = 0
        lattice_bytes = 0
        for p in c.pockets:
            if p.lattice:
                from .enclosed import options

                base = c.structural_geometry
                ids = base.indices[tuple(slice(a, b + 1) for a, b in zip(*p.cells))]
                grid = options(c, p, base.points[ids.ravel()])
                inner_shape = grid["shape"]
                sites = int(np.prod(inner_shape))
                # Base populations, slot indices and complete candidate buffer.
                memory = 324 * sites + 4 * inner_shape[0] * inner_shape[1]
                output = 21 * sites * snapshots
                out.setdefault("sealed_lattices", {})[p.name] = dict(
                    shape=inner_shape,
                    dx_m=grid["dx"],
                    sites=sites,
                    base_grid_bytes=memory,
                    snapshot_uncompressed_bytes=output,
                    note="Additional cut geometry, transaction buffers and file compression scratch required.",
                )
                out["native_grid_bytes"] += memory
                out["lattice_updates"] += sites * c.steps
                out["field_copy_bytes"] += 49 * sites
                out["snapshot_uncompressed_bytes"] += output
                lattice_bytes += 160 * sites
            elif p.filled and p.cell_ids is not None:
                from .trapped import logical_cells

                out["pocket_nodes"] += int(np.unique(logical_cells(p, c.shape)).size)
                out["pocket_cells"] += len(p.cell_ids)
            elif p.filled:
                size = np.subtract(p.cells[1], p.cells[0])
                out["pocket_nodes"] += int(np.prod(size + 1))
                out["pocket_cells"] += int(np.prod(size))
        active = sum(p.filled for p in c.pockets)
        if active:
            # Force split on structural nodes, nodal p and phi, cell velocity.
            out["snapshot_uncompressed_bytes"] += (
                8
                * snapshots
                * (3 * nodes * (1 + active) + 2 * out["pocket_nodes"] + 3 * out["pocket_cells"])
            )
            out["pocket_checkpoint_bytes"] = (
                24 * out["pocket_nodes"] + lattice_bytes if c.checkpoint_every else 0
            )
            out["peak_checkpoint_disk_bytes"] += 2 * out["pocket_checkpoint_bytes"]
    if c.skin_panels:
        out["skin_panels"] = c.skin_panels
        out["fluid_section"] = section_resolution(c, fluid=True)
    if c.wake_interval:
        from .wake import Wake

        lines = Wake(c)
        out["wake_samples"] = c.steps // c.wake_interval
        out["wake_payload_bytes"] = (c.steps // c.wake_interval) * int(lines.indices.size // 3) * 20
        out["wake_samples_per_transit"] = c.cells_per_chord / (c.lattice_speed * c.wake_interval)
    if c.gust_amplitude_m_s:
        out["gust_period_steps"] = 1.0 / (c.dt * c.gust_frequency_Hz)
        out["gust_cutoff_s"] = c.gust_cycles / c.gust_frequency_Hz if c.gust_cycles else None
    if pilot is not None:
        folder = Path(pilot)
        base = json.loads((folder / "case.json").read_text())
        status = json.loads((folder / "status.json").read_text())
        other = _case(base)
        if (
            status["status"] != "complete"
            or status["samples"] < 1
            or base["kind"] != config["kind"]
            or other.flow_options["shape"] != shape
            or other.fine_box != c.fine_box
            or other.shape != c.shape
            or other.boundary != c.boundary
            or other.collision != c.collision
            or other.wall != c.wall
            or other.outer_time_scheme != c.outer_time_scheme
            or other.support_motion != c.support_motion
            or base.get("beam_motion", "linear") != config.get("beam_motion", "linear")
            or other.marker_kernel != c.marker_kernel
            or (other.sgs, other.cw, other.hrr) != (c.sgs, c.cw, c.hrr)
            or other.skin_panels != c.skin_panels
            or other.pockets != c.pockets
            or other.root_pulse != c.root_pulse
            or other.thickness_ratio != c.thickness_ratio
            or other.section_thickness_scale != c.section_thickness_scale
            or base.get("pitch", {}).get("mode") != config.get("pitch", {}).get("mode")
            or other.wake_interval != c.wake_interval
            or other.mechanics != c.mechanics
            or other.enrich != c.enrich
            or other.enhanced_strain != c.enhanced_strain
            or (other.threads, other.modes, other.ib_iterations, other.marker_dx)
            != (c.threads, c.modes, c.ib_iterations, c.marker_dx)
            or bool(c.mount) != bool(other.mount)
        ):
            raise ValueError(
                "expected a completed pilot with matching grid, structure and solver sizing"
            )
        per = status["elapsed_s"] / status["samples"]
        out.update(
            pilot_seconds_per_step=per,
            projected_wall_s=per * c.steps,
            timing_note="Linear extrapolation including pilot setup. Iterations and I/O may change.",
        )
    return out


def dry_model(config, *, design=None, metadata=None):
    """Physical mass and the same section basis for strip and finite-wing models."""
    c = _case(config)
    if config["kind"] != "wing" or (c.modes < 1 and c.mount is None):
        raise ValueError("expected a modal wing")
    if any(p.filled for p in c.pockets):
        raise ValueError("the dry aeroelastic screen omits sealed chamber dynamics")
    # Linearize about zero incidence. The aerodynamic model adds its own
    # noncirculatory mass, so the fictitious lattice fluid plays no role.
    c = replace(c, alpha_deg=0.0, displaced_mass=False)
    mesh, _, solid = build_wing(c, design)
    if metadata is not None and design is not None:
        from .output import sha256

        metadata.update(
            design_sha256=sha256(Path(design) / "binary.npz"),
            retained_cells=len(mesh.cells),
            solid_mass_kg=solid.mass,
        )
    basis = solid.modes(c.modes)
    beta = 0.0 if c.rigid_support else 2 * c.zeta_first / (2 * np.pi * basis[0][0])
    if c.mount is None:
        strips = elastic_wing(mesh, basis, c.rho_kg_m3, chord=c.chord_m, beta=beta)
        freq, mass = basis[0], solid.mass
    else:
        dyn = MountedWing(c, solid, basis, beta)
        strips = dyn.strips(mesh, c.rho_kg_m3)
        freq, mass = dyn.frequencies, dyn.dry_mass_kg
        if metadata is not None:
            metadata["ballast_kg"] = dyn.ballast_kg
            metadata["rig"] = dyn.rig_properties()
    y = mesh.points[mesh.indices[0, :, 0], 1]
    return c, strips, freq, mass, y, beta, None if c.rigid_support else basis[0][0]


def screen(config, low, high, count, *, design=None):
    """Find decay-to-growth brackets below divergence. No fluid grids or LES."""
    if not 0 < low < high < np.inf or count < 2:
        raise ValueError("expected a modal wing, positive speed range and at least two samples")
    metadata = {}
    c, strips, freq, mass, _, beta, clamped = dry_model(config, design=design, metadata=metadata)
    divergence = strips.divergence_speed()
    speeds = np.linspace(low, high, count)
    roots = np.array([strips.growth(u) for u in speeds])
    crossings = []
    for i in np.flatnonzero((roots[:-1].real <= 0.0) & (roots[1:].real > 0.0)):
        # Use a wider neighbourhood for exact harmonic refinement. The Jones
        # approximation is allowed to differ slightly from the exact root.
        lo = speeds[max(i - 1, 0)]
        hi = min(speeds[min(i + 2, len(speeds) - 1)], divergence * (1.0 - 1e-8))
        if hi <= lo:
            continue
        row = dict(bracket_m_s=[lo, hi])
        try:
            j, t = strips.neutral(lo, hi)
            row.update(jones=asdict(j), theodorsen=asdict(t))
        except ValueError as e:
            row.update(error=str(e))
        crossings.append(row)
    return dict(
        **metadata,
        method="Independent linear strip theory, incompressible, attached, no tip correction",
        incidence_deg=0.0,
        support="mounted" if c.mount else "clamped",
        dry_frequencies_Hz=freq,
        dry_clamped_first_Hz=clamped,
        rayleigh_s=beta,
        dry_mass_kg=mass,
        divergence_m_s=divergence if np.isfinite(divergence) else None,
        crossings=crossings,
        sweep_m_s=speeds,
        below_divergence=speeds < divergence,
        rightmost_oscillatory_growth_per_s=roots.real,
        frequency_Hz=roots.imag / (2 * np.pi),
    )
