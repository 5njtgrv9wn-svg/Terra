"""Independent snapshot checks for completed, locally generated FSI2 runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .finite import Finite
from .finite_dynamics import FiniteNewmark
from .flag_dynamic import DynamicFlag, _model


def _samples(path, steps):
    """Read only the rows matching the saved frames, even for long histories."""
    needed = {int(step) for step in steps}
    records = {}
    with open(path, newline="") as f:
        keys = next(csv.reader([next(f)]))
        for line in f:
            step = int(line.partition(",")[0])
            if step in needed:
                records[step] = dict(zip(keys, map(float, next(csv.reader([line])))))
    if set(records) != needed:
        raise ValueError("missing FSI2 history rows for saved frames")
    return [records[int(step)] for step in steps]


def _interior(dx, center, speed, pressure, velocity):
    """Bilinear samples on the moving beam centerline, excluding both ends."""
    coordinates = (center[:, 0] / dx, center[:, 2] / dx - 0.5)
    sample = map_coordinates(pressure, coordinates, order=1)
    local = np.column_stack(
        [map_coordinates(v, coordinates, order=1) for v in np.moveaxis(velocity, 2, 0)]
    )
    return np.ptp(sample), np.mean(np.sum((local - speed) ** 2, axis=1))


def _wave(time_s, dx, dt, vertical_hz, pressure, velocity):
    """Check the second harmonic against a uniform, inviscid acoustic duct.

    Ignore mean flow and wall friction for this diagnostic. With exp(i wt)
    and p(L)=0, momentum conservation fixes p(x) = i rho c u(L) sin(k(L-x)).
    No pressure amplitude, phase, frequency or sound speed is adjusted.
    """
    if len(time_s) < 17 or (time_s[-1] - time_s[0]) * vertical_hz < 1.5:
        return None
    if np.max(np.diff(time_s)) * vertical_hz >= 1 / 8:
        return None
    angle = 2 * np.pi * vertical_hz * (time_s - time_s[0])
    columns = [np.ones(len(time_s))]
    for n in range(1, 5):
        columns.extend((np.cos(n * angle), np.sin(n * angle)))
    mean_p = pressure.mean(axis=2)
    outlet = velocity[:, -1, :, 0].mean(axis=1)
    coefficients, _, rank, _ = np.linalg.lstsq(
        np.column_stack(columns), np.column_stack((mean_p, outlet)), rcond=None
    )
    if rank < len(columns):
        return None
    harmonic = coefficients[3] - 1j * coefficients[4]
    x = np.arange(mean_p.shape[1]) * dx
    aft = (x >= 1.0) & (x < x[-1])
    measured = harmonic[:-1][aft]
    c = dx / (np.sqrt(3.0) * dt)
    k = 4 * np.pi * vertical_hz / c
    prediction = 1j * 1000 * c * harmonic[-1] * np.sin(k * (x[-1] - x[aft]))
    scale = np.linalg.norm(measured)
    if scale == 0:
        return None
    return dict(
        frequency_Hz=2 * vertical_hz,
        lattice_sound_speed_m_s=c,
        outlet_velocity_amplitude_m_s=abs(harmonic[-1]),
        aft_peak_section_pressure_amplitude_Pa=np.max(np.abs(measured)),
        aft_peak_acoustic_prediction_Pa=np.max(np.abs(prediction)),
        relative_complex_pressure_error=np.linalg.norm(measured - prediction) / scale,
    )


def check_frames(path):
    """Re-evaluate full quadrature and motion checks without rebuilding ASTRA."""
    path = Path(path)
    config = json.loads((path / "case.json").read_text())
    if config.pop("kind") != "flag-dynamic":
        raise ValueError("expected a transient flag run")
    c = DynamicFlag(**config)
    mesh, solid, _, _, _, _ = _model(c)
    finite = Finite(solid)
    dyn = FiniteNewmark(solid, c.dt, modes=c.modes, enrich=c.enrich)
    phi = dyn.basis.reshape(len(dyn.basis), -1)
    # Use the central 80% of the reference centerline. Sampling the
    # inlet arc or the exposed end would mix the two sides of the wall.
    center = mesh.indices[:, :, c.elements[1] // 2]
    x = mesh.points[center[:, 0], 0]
    center = center[(x >= 0.285) & (x <= 0.565)]
    if not len(center):
        raise ValueError("centerline diagnostics need interior beam nodes")
    metrics = []
    with np.load(path / "fields.npz", allow_pickle=False) as frames:
        if not (
            np.array_equal(mesh.points, frames["points"])
            and np.array_equal(mesh.cells, frames["cells"])
        ):
            raise ValueError("FSI2 snapshot does not match its case geometry")
        rows = _samples(path / "history.csv", frames["step"])
        # Load each compressed field once, avoiding a full-volume history.
        u, v, a, applied = (frames[key] for key in ("u", "v", "a", "force"))
        p, velocity = frames["pressure"], frames["velocity"]
        wave = None
        if (path / "summary.json").is_file():
            summary = json.loads((path / "summary.json").read_text())
            if summary.get("settled"):
                wave = _wave(
                    frames["time_s"],
                    c.dx,
                    c.dt,
                    summary["vertical_crossing_frequency_Hz"],
                    p,
                    velocity,
                )
        for i, row in enumerate(rows):
            state = finite.gauss(u[i])
            det = np.linalg.det(state.F)
            kinetic = 0.5 * v[i].ravel() @ (solid.M @ v[i].ravel())
            elastic = state.energy.sum()
            force = applied[i].ravel()
            inertia = solid.M @ a[i].ravel()
            internal = finite._internal(state).ravel()
            modal = phi @ np.column_stack([force, inertia, internal])
            residual = modal[:, 0] - modal[:, 1] - modal[:, 2]
            spread, speed2 = _interior(
                c.dx,
                (mesh.points[center] + u[i][center]).mean(axis=1),
                v[i][center].mean(axis=1),
                p[i],
                velocity[i],
            )
            metrics.append(
                dict(
                    min_det=det.min(),
                    max_det=det.max(),
                    volume_change=abs(np.sum((det - 1) * state.weights) / solid.volumes.sum()),
                    plane_error=np.max(abs(u[i][mesh.indices[:, 0]] - u[i][mesh.indices[:, 1]])),
                    support_error=np.max(abs(u[i][solid.fixed])),
                    kinetic=kinetic,
                    elastic=elastic,
                    energy_error=abs(kinetic - row["kinetic_J"]) + abs(elastic - row["elastic_J"]),
                    work_error=abs(kinetic + elastic - row["work_J"]),
                    projected_norm=np.linalg.norm(modal, axis=0).max(),
                    projected_residual=np.linalg.norm(residual),
                    pressure_error=abs(row["interior_pressure_Pa"] - row["pressure_correction_Pa"]),
                    pressure_spread=spread,
                    speed_squared=speed2,
                )
            )

    def peak(name):
        return max(m[name] for m in metrics)

    energy = max(m["kinetic"] + m["elastic"] for m in metrics)
    return dict(
        frames=len(metrics),
        acoustic_diagnostic=wave,
        min_gauss_detF=min(m["min_det"] for m in metrics),
        max_gauss_detF=peak("max_det"),
        max_relative_volume_change=peak("volume_change"),
        max_plane_mismatch_m=peak("plane_error"),
        max_support_error_m=peak("support_error"),
        peak_energy_J=energy,
        max_energy_reconstruction_error_J=peak("energy_error"),
        max_work_error_over_peak_energy=peak("work_error") / energy if energy else None,
        max_projected_residual_over_peak_load=(
            peak("projected_residual") / peak("projected_norm") if peak("projected_norm") else None
        ),
        max_pressure_prediction_error_Pa=peak("pressure_error") if c.correct_pressure else None,
        max_beam_centerline_pressure_range_Pa=peak("pressure_spread"),
        rms_beam_centerline_relative_velocity_m_s=np.sqrt(
            np.mean([m["speed_squared"] for m in metrics])
        ),
    )
