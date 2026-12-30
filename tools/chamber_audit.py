"""Independent replay of the archived fields in one moving viscous cavity."""

from __future__ import annotations

import numpy as np

from terra.output import sha256


def _compare(x, y, field, *, rtol=5e-7, atol=0.0):
    if np.shape(x) != np.shape(y) or not np.allclose(x, y, rtol=rtol, atol=atol):
        raise ValueError(f"chamber {field} reconstruction failed")


def sealed(region, path, history, frames, initial, rule):
    """Check the volume, state statistics, load support and mass of one grid.

    Density and pressure refer to the same isothermal equation of state.
    Stored 3-D fields are float32, while history, nodal force and geometry
    are float64. No simulation step is executed during this audit.
    """
    f = region.flow
    g = f.flow
    skin = region.surface
    name = region.name + "_"
    k = frames["step"] - 1

    def column(key):
        return history[name + key]

    def components(key, unit):
        return np.column_stack([column(f"{key}_{axis}_{unit}") for axis in "xyz"])

    archive_impulse = name + "momentum_x_Ns" in history.dtype.names
    if archive_impulse:
        momentum = components("momentum", "Ns")
        reaction = components("force", "N")
        transport = components("transport", "Ns")
        dp = np.diff(momentum, axis=0, prepend=np.zeros((1, 3)))
        error = np.linalg.norm(dp + reaction * g.dt - transport, axis=1)
        _compare(error, column("impulse_defect_Ns"), "impulse defect", atol=1e-22)
    with np.load(path) as a:
        ids = skin.ids[skin.triangles]
        for key, expected in (
            ("step", frames["step"]),
            ("dx_m", g.dx),
            ("origin_m", g.origin),
            ("wall_triangles", ids),
        ):
            if not np.array_equal(a[key], expected):
                raise ValueError("different chamber grid, wall or sampling")
        active, force = a["active"], a["force"]
        u = a["velocity_m_s"]
        p, eddy = a["pressure_Pa"], a["nu_sgs_m2_s"]
    shape = (len(k), *g.shape)
    if (
        active.shape != shape
        or active.dtype != bool
        or p.shape != shape
        or eddy.shape != shape
        or u.shape != (*shape, 3)
        or force.shape != frames["u"].shape
        or not all(np.isfinite(x).all() for x in (p, u, eddy, force))
        or np.any(eddy < 0)
        or np.any(force[:, np.setdiff1d(np.arange(len(skin.points)), skin.ids)] != 0)
    ):
        raise ValueError("invalid chamber field or force outside its wall")
    if archive_impulse:
        _compare(reaction[k], force.sum(axis=1), "nodal resultant", atol=1e-15)
    _compare(active.sum(axis=(1, 2, 3)), column("active_sites")[k], "mask", rtol=0)
    _compare(
        np.linalg.norm(force.sum(axis=1), axis=1),
        column("resultant_N")[k],
        "force resultant",
        rtol=1e-10,
        atol=1e-15,
    )
    # The stored solid is the converged end state. The triangulated wall
    # used by the fluid differs by at most its last interface residual.
    points = frames["points"] + frames["u"]
    triangles = points[:, ids]
    x = triangles[:, :, 0]
    cross = np.cross(triangles[:, :, 1] - x, triangles[:, :, 2] - x)
    volume = np.sum((x - x[:, 0:1]) * cross, axis=(1, 2)) / 6.0
    delta = column("volume_change_m3")
    mismatch = np.abs(volume - f.volume - delta[k])
    area = 0.5 * np.linalg.norm(cross, axis=2).sum(axis=1)
    if np.any(mismatch > 2 * area * column("residual_m")[k] + 5e-13 * f.volume):
        raise ValueError("different chamber and structural volume change")
    # Integrate back from the archived pressures and velocities.
    cell = g.dx**3
    for j, idx in enumerate(k):
        mask = active[j]
        pressure = p[j][mask].astype(float)
        density = f.rho + pressure / f.speed**2
        v = u[j][mask].astype(float)
        v2 = (v * v).sum(axis=1)
        if not len(v) or np.min(density) <= 0:
            raise ValueError("missing or inadmissible chamber fluid")
        if archive_impulse:
            # Account for cancellation of equal and opposite momenta.
            scale = cell * np.sum(density * np.sqrt(v2))
            _compare(cell * (density @ v), momentum[idx], "momentum", atol=scale * 2e-7)
        peak = abs(pressure).max()
        _compare(pressure.mean(), column("mean_Pa")[idx], "pressure", atol=peak * 1e-7)
        _compare(peak, column("peak_Pa")[idx], "pressure peak")
        _compare(np.sqrt(v2.max()), column("peak_speed_m_s")[idx], "velocity")
        _compare(eddy[j][mask].max(), column("peak_eddy_m2_s")[idx], "viscosity")
        _compare(0.5 * cell * (density @ v2), column("kinetic_J")[idx], "kinetic energy")
    count = column("active_sites")
    previous = np.r_[np.count_nonzero(~g.solid_mask()), count[:-1]]
    _compare(count - previous, column("uncovered_sites") - column("covered_sites"), "site changes")
    rho_star = g.diagnostics()["surface_reference_density"]
    rho_bar = f.rho + column("mean_Pa") / f.speed**2
    if rule == "volume":
        mass = rho_bar * (f.volume + delta)
    elif rule == "reference":
        mass = rho_star * (f.volume + delta) + cell * count * (rho_bar - rho_star)
    else:
        raise ValueError("unknown chamber mass rule")
    _compare(mass - f.mass0, column("mass_defect_kg"), "mass", atol=1e-13 * f.mass0)
    _compare(column("wall_mass_error_kg"), -column("wall_mass_correction_kg"), "mass correction")
    scheme = f.time_scheme
    stream_key = "stream_work_J" if scheme == "impulse" else "endpoint_work_J"
    if scheme == "impulse":
        _compare(
            column("work_quadrature_gap_J"),
            column("power_gap_W") * f.dt,
            "midpoint work",
            atol=1e-16,
        )
    _compare(
        column("work_J") - column(stream_key),
        column("work_quadrature_gap_J"),
        "work",
    )
    if column("ratio").max() > 1 or (count < 1).any():
        raise ValueError("unconverged interior boundary or missing sites")
    displacement = delta / f.volume
    # Continuum mean pressure from the geometric volume and initial mass.
    # This diagnostic is distinct from the corrected whole-cell mass.
    ideal = (f.mass0 / (f.volume + delta) - f.rho) * f.speed**2
    defect = column("mean_Pa") - ideal
    # The wall diagnostic uses whole site weights h^3. Convert the removed
    # population sum to the mass functional used by the selected rule.
    correction = abs(column("wall_mass_correction_kg")) / f.mass0
    if rule == "volume":
        correction *= (f.volume + delta) / (count * cell)
    return force, dict(
        pressure_archive=sha256(path),
        model="astra",
        mass_rule=rule,
        impulse_reconstructed=archive_impulse,
        volume_m3=f.volume,
        fluid_mass_kg=f.mass0,
        initial_Pa=initial,
        shape=g.shape,
        dx_m=g.dx,
        active_range=[int(count.min()), int(count.max())],
        initial_cell_volume_bias=previous[0] * cell / f.volume - 1,
        max_mesh_disagreement_m3=mismatch.max(),
        max_mean_Pa=column("mean_Pa").max(),
        min_mean_Pa=column("mean_Pa").min(),
        max_abs_dV_over_V=abs(displacement).max(),
        max_volume_pressure_gap_Pa=abs(defect).max(),
        max_local_pressure_Pa=column("peak_Pa").max(),
        peak_speed_m_s=column("peak_speed_m_s").max(),
        peak_mach=column("peak_mach").max(),
        peak_nu_sgs_m2_s=column("peak_eddy_m2_s").max(),
        max_mass_defect_kg=abs(mass - f.mass0).max(),
        peak_mass_correction_fraction=correction.max(),
        sum_abs_mass_correction_fraction=correction.sum(),
        peak_wall_correction_fraction=abs(column("wall_mass_correction_kg")).max() / f.mass0,
        sum_abs_wall_correction_fraction=abs(column("wall_mass_correction_kg")).sum() / f.mass0,
        max_impulse_defect_Ns=column("impulse_defect_Ns").max(),
        covered=int(column("covered_sites").sum()),
        exposed=int(column("uncovered_sites").sum()),
        fallback_fraction=column("fallback_links").sum() / column("links").sum(),
        net_work_J=column("work_J").sum(),
        time_scheme=scheme,
        net_stream_work_J=column(stream_key).sum(),
        net_endpoint_work_J=column(stream_key).sum() if scheme == "endpoint" else None,
        sum_abs_work_J=abs(column("work_J")).sum(),
        sum_abs_work_difference_J=abs(column("work_quadrature_gap_J")).sum(),
        max_resultant_N=column("resultant_N").max(),
        max_ratio=column("ratio").max(),
    )
