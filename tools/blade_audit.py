"""Reconstruct signed Tian observables and check saved wall work without replaying flow.

Example: python -m tools.blade_audit runs/blade-* --out runs/blade-results.json
Pass completed Re=100 benchmark folders explicitly if the glob includes other studies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Legendre
from scipy.special import roots_legendre

from terra.output import _json, sha256

# Independent dimensionalization of the no-gravity row in Tian et al., Table 4.
B, L, H, U, RHO = 0.01, 0.05, 0.002, 0.16, 1000.0
F0 = 0.5 * RHO * U**2 * B * L
TARGET = {"CD": 1.02, "dx_over_b": 2.34, "drop_over_b": 0.67}


def _read(path):
    return path.read_text(encoding="utf-8")


def _check(label, actual, expected, *, atol=2e-12):
    a, b = np.asarray(actual), np.asarray(expected)
    if (
        a.shape != b.shape
        or not np.all(np.isfinite(a))
        or not np.allclose(a, b, atol=atol, rtol=2e-10)
    ):
        raise ValueError(f"inconsistent {label}")
    return float(np.max(np.abs(a - b), initial=0))


def _angle_basis(x, n):
    """Shift, normalize and integrate each polynomial independently."""
    return np.stack(
        [
            np.sqrt(2 * j + 1) * Legendre.basis(j, domain=[0, 1]).integ(lbnd=0.0)(x)
            for j in range(n)
        ],
        axis=-1,
    )


def _rebuild(points, station_m, q, rate):
    """Integrate kinematics separately inside each wall segment."""
    s = station_m / L
    gx, gw = roots_legendre(12)
    u = np.zeros((len(q), len(points), 3))
    v = np.zeros_like(u)
    mid = (s[:-1] + s[1:]) * 0.5
    half = np.diff(s) * 0.5
    f = mid[:, None] + half[:, None] * gx
    basis = _angle_basis(f, q.shape[1])
    angle = np.einsum("ijm,fm->fij", basis, q)
    speed = np.einsum("ijm,fm->fij", basis, rate)
    x = points[:, 0]
    idx = np.searchsorted((station_m[1:] + station_m[:-1]) * 0.5, points[:, 2] + L / 2)
    _check("reference stations", station_m[idx], points[:, 2] + L / 2)
    nodes = _angle_basis(s, q.shape[1])[idx]
    phi, omega = q @ nodes.T, rate @ nodes.T

    def cumulative(field):
        integral = L * (field @ gw) * half
        return np.cumsum(np.pad(integral, ((0, 0), (1, 0))), axis=1)[:, idx]

    u[:, :, 0] = cumulative(np.sin(angle)) + x * (np.cos(phi) - 1.0)
    u[:, :, 2] = cumulative(np.cos(angle) - 1.0) - x * np.sin(phi)
    v[:, :, 0] = cumulative(speed * np.cos(angle)) - x * omega * np.sin(phi)
    v[:, :, 2] = cumulative(-speed * np.sin(angle)) - x * omega * np.cos(phi)
    return u, v


def _center(s, q, rate, alpha):
    """Return the centreline virtual translations and physical accelerations."""
    gx, gw = roots_legendre(32)
    nodes = s[:, None] * (gx + 1) * 0.5
    basis = _angle_basis(nodes, q.shape[1])
    beta = np.einsum("ijm,fm->fij", basis, q)
    omega = np.einsum("ijm,fm->fij", basis, rate)
    accel = np.einsum("ijm,fm->fij", basis, alpha)
    c, t = np.cos(beta), np.sin(beta)
    weight = 0.5 * L * s[:, None] * gw
    jx = np.einsum("fij,ijm,ij->fim", c, basis, weight)
    jz = -np.einsum("fij,ijm,ij->fim", t, basis, weight)
    ax = np.einsum("fij,ij->fi", c * accel - t * omega**2, weight)
    az = -np.einsum("fij,ij->fi", t * accel + c * omega**2, weight)
    return jx, jz, ax, az


def _mechanics(points, q, rate, alpha, force, EI):
    """Reconstruct each virtual work equation using direct spatial quadrature."""
    p, w = roots_legendre(48)
    s = (p + 1) * 0.5
    A = _angle_basis(s, q.shape[1])
    jx, jz, ax, az = _center(s, q, rate, alpha)
    spin = rate @ A.T
    vx = np.einsum("fim,fm->fi", jx, rate)
    vz = np.einsum("fim,fm->fi", jz, rate)
    dm = 0.5 * L * 678 * B * H * w
    kinetic = 0.5 * ((vx**2 + vz**2 + H**2 * spin**2 / 12) @ dm)
    inertia = (
        np.einsum("fi,fim,i->fm", ax, jx, dm)
        + np.einsum("fi,fim,i->fm", az, jz, dm)
        + H**2 / 12 * (((alpha @ A.T) * dm) @ A)
    )

    # Loads apply at the actual fibre, including the virtual motion due to
    # cross-section rotation. The admissible displacement has no y component.
    xi = (points[:, 2] + L / 2) / L
    arm = points[:, 0]
    jx, jz, _, _ = _center(xi, q, rate, alpha)
    wall = _angle_basis(xi, q.shape[1])
    beta = q @ wall.T
    jx -= (arm * np.sin(beta))[:, :, None] * wall
    jz -= (arm * np.cos(beta))[:, :, None] * wall
    reaction = np.einsum("fi,fim->fm", force[:, :, 0], jx) + np.einsum(
        "fi,fim->fm", force[:, :, 2], jz
    )
    return kinetic, inertia + EI * q / L - reaction


def _bending(q, EI, stations):
    """Integrate the actual squared curvature polynomial between requested stations."""
    scale = np.sqrt(2 * np.arange(q.shape[1]) + 1)
    result = []
    for values in q:
        curvature = Legendre(scale * values, domain=[0.0, L]) / L
        integral = (curvature**2).integ()
        result.append(0.5 * EI * np.diff(integral(stations)))
    return np.asarray(result)


def _frames(data, h, dt, EI):
    step = data["step"]
    if not len(step) or np.any(np.diff(step) <= 0) or step[0] <= 0 or step[-1] != len(h):
        raise ValueError("expected ordered frame steps including the last step")
    s = h[step - 1]
    _check("frame clocks", data["time_s"], s["time_s"])
    q = data["q"]
    x = data["points"]
    u, v = _rebuild(x, data["station_m"], q, data["rate"])
    eu = _check("wall displacement", u, data["u"])
    ev = _check("wall velocity", v, data["v"])
    free = np.isclose(x[:, 2], L / 2)
    _check(
        "free-end displacement",
        u[:, free].mean(axis=1)[:, ::2],
        np.column_stack((s["tip_x_m"], s["tip_z_m"])),
    )
    ten = np.sum(q**2, axis=1) * EI / (2 * L)
    load = data["force"]
    kin, residual = _mechanics(x, q, data["rate"], data["alpha"], load, EI)
    residual_max = _check("virtual work balance", residual, np.zeros_like(q), atol=2.0e-14)
    kinetic_gap = _check("kinetic energy", kin, s["kinetic_J"], atol=2e-15)
    _check("bending energy", ten, s["elastic_J"])
    cells = _bending(q, EI, data["station_m"])
    _check("segment energy", data["elastic_J"], cells, atol=2e-16)
    for_quarters = _bending(q[-1:], EI, np.linspace(0, L, 5))[0]
    _check("final energy", for_quarters.sum(), ten[-1], atol=2e-16)
    col = np.arange(q.shape[1])
    root = ((q @ ((-1.0) ** col * np.sqrt(2 * col + 1))) / L) * EI
    _check("root moment", root, s["root_bending_Nm"])
    _check("tip angle", q[:, 0], s["tip_angle_rad"])
    _check("external body force", data["body_force_N"], np.zeros_like(x))
    _check(
        "net fluid load",
        load.sum(axis=1),
        np.column_stack((s["drag_N"], s["side_N"], s["vertical_N"])),
    )
    arm = x + u + np.array([0, 0, L / 2])
    moment = np.cross(arm, load).sum(axis=1)[:, 1]
    _check("fluid moment about root", moment, s["fluid_moment_y_Nm"])
    # Include the final, finite velocity residual. The IB work uses the velocity
    # sent to the fluid, the structural power uses the returned trial velocity.
    power = np.einsum("fij,fij->f", load, v)
    gap = _check("endpoint power", power, s["ib_body_J"] / dt + s["coupling_power_gap_W"])
    return dict(
        frames=len(step),
        max_reconstruction_m=eu,
        max_reconstruction_m_s=ev,
        max_kinetic_error_J=kinetic_gap,
        max_virtual_work_residual_Nm=residual_max,
        max_endpoint_power_error_W=gap,
        last_angle_rad=float(q[-1, 0]),
        last_bending_J_by_quarter_from_root=for_quarters,
        last_lower_half_fraction=(for_quarters[:2].sum() / ten[-1] if ten[-1] > 0 else None),
    )


def _mask_check(r, e, mask, origin, dx):
    """Independent x-directed crossings of the x,z polygon at each lattice row."""
    x = origin[0] + dx * np.arange(mask.shape[1])
    z = origin[2] + dx * np.arange(mask.shape[2])
    different, farthest = 0, 0.0
    for vertices, gap, observed in zip(r, e, mask):
        a = vertices
        b = np.roll(a, -1, axis=0)
        edge = b - a
        hit = (a[:, 1, None] > z) != (b[:, 1, None] > z)
        fraction = np.divide(
            z - a[:, 1, None], edge[:, 1, None], out=np.zeros_like(hit, dtype=float), where=hit
        )
        crossing = a[:, 0, None] + fraction * edge[:, 0, None]
        expected = np.zeros_like(observed)
        for j in np.flatnonzero(hit.any(axis=0)):
            roots = np.sort(crossing[hit[:, j], j])
            expected[:, j] = np.searchsorted(roots, x) % 2
        for i, j in zip(*np.nonzero(expected != observed)):
            # Resolve ambiguous edge sites geometrically. The skin code shifts
            # intersections by less than 1e-8 dx to break exact ties.
            p = [x[i], z[j]] - a
            t = np.sum(p * edge, axis=1) / np.sum(edge**2, axis=1)
            distance = np.linalg.norm(p - np.clip(t, 0, 1)[:, None] * edge, axis=1).min()
            if distance > np.sqrt(2) * gap + 1.0e-8 * dx:
                raise ValueError("inconsistent interior mask on sampled cut")
            different += 1
            farthest = max(distance, farthest)
    return dict(
        sampled_cut_sites=mask.size,
        cut_mask_differences=different,
        farthest_different_site_m=farthest,
    )


def _wall_geometry(data, h, dx, width, astra):
    """Check the actual extruded volume, site bookkeeping and scalar wall correction."""
    x = data["points"]
    positions = x + data["u"]
    shape = positions.shape
    _check("spanwise position", positions[:, :, 1], np.broadcast_to(x[:, 1], shape[:2]))

    def outline(side):
        # Follow the +x face from bottom to top and the -x face in reverse.
        edges = []
        for a in (H / 2, -H / 2):
            ids = np.flatnonzero(np.isclose(x[:, 0], a) & np.isclose(x[:, 1], side))
            edges.append(ids[np.argsort(x[ids, 2])])
        if len(edges[0]) != len(edges[1]) or 4 * len(edges[0]) != len(x):
            raise ValueError("unexpected reference strip corners")
        return positions[:, np.r_[edges[0], edges[1][::-1]], ::2]

    r = outline(-B / 2)
    _check("parallel sides", r, outline(B / 2))
    next_r = np.roll(r, -1, axis=1)
    mesh = 0.5 * B * np.sum(r[:, :, 0] * next_r[:, :, 1] - r[:, :, 1] * next_r[:, :, 0], axis=1)
    perimeter = np.linalg.norm(next_r - r, axis=2).sum(axis=1)
    frame = h[data["step"] - 1]
    delta = np.abs(frame["volume_m3"] - mesh)
    # For each outline vertex the position difference has norm <= sqrt(2) e.
    # The linear part of the shoelace change is bounded by sqrt(2) e P.
    # Each remaining determinant contributes at most e^2 to the area change.
    e = dx * frame["geometry_error_dx"]
    bound = B * (np.sqrt(2) * e * perimeter + r.shape[1] * e**2)
    if np.any(mesh <= 0) or np.any(h["volume_m3"] <= 0) or np.any(delta > bound + 1e-16):
        raise ValueError("submitted volume inconsistent with the deformed strip")

    mask = data["solid_mask"]
    origin = astra["origin"]
    y = origin[1] + dx * np.arange(astra["shape"][1])
    count = mask.sum(axis=(1, 2))
    minimum = np.count_nonzero(np.abs(y) < B / 2 - 1.0e-8 * dx)
    maximum = np.count_nonzero(np.abs(y) <= B / 2 + 1.0e-8 * dx)
    if np.any(frame["solid_sites"] < minimum * count) or np.any(
        frame["solid_sites"] > maximum * count
    ):
        raise ValueError("three-dimensional occupancy inconsistent with sampled cut")
    cut = _mask_check(r, e, mask, origin, dx)

    covered, uncovered = h["covered_sites"], h["uncovered_sites"]
    solid = h["solid_sites"]
    _check("site occupancy", np.diff(solid), (covered - uncovered)[1:])
    correction = h["wall_mass_correction_kg"]
    gap = _check("wall mass correction", -correction, h["wall_mass_error_kg"], atol=1.0e-18)
    reference = B * H * L
    return dict(
        reference_volume_m3=reference,
        initial_site_volume_over_reference=(solid[0] - covered[0] + uncovered[0])
        * dx**3
        / reference,
        final_site_volume_over_reference=solid[-1] * dx**3 / reference,
        max_submitted_volume_fraction_change=np.abs(h["volume_m3"] / reference - 1).max(),
        max_frame_mesh_volume_fraction_change=np.abs(mesh / reference - 1).max(),
        max_frame_volume_gap_m3=delta.max(),
        max_frame_volume_bound_m3=bound.max(),
        late_cover_and_exposure_count=int((covered + uncovered)[-width:].sum()),
        sum_wall_mass_correction_kg=correction.sum(),
        sum_abs_wall_mass_correction_kg=np.abs(correction).sum(),
        max_abs_wall_mass_correction_kg=np.abs(correction).max(),
        late_sum_abs_wall_mass_correction_kg=np.abs(correction[-width:]).sum(),
        max_wall_mass_closure_error_kg=gap,
        **cut,
    )


def _history(path):
    with path.open("r", encoding="utf-8") as stream:
        names = stream.readline().strip().split(",")
        values = np.loadtxt(stream, delimiter=",", ndmin=2)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("empty or nonfinite blade history")
    return np.rec.fromarrays(values.T, names=names)


def _cuts(data, meta, first, ramp):
    """Recover signed density changes during the ramp and in the final window."""
    astra = meta["astra"]
    wave = astra["dx"] / astra["dt"] / np.sqrt(3)
    step = data["step"]
    pressure = data["pressure_Pa"]
    velocity = data["velocity_m_s"]
    mask = data["solid_mask"]
    nx, _, nz = astra["shape"]
    shape = (len(step), nx, nz)
    if (
        not np.any(step >= first)
        or pressure.shape != shape
        or velocity.shape != shape + (3,)
        or mask.shape != shape
        or mask.dtype.kind != "b"
        or np.any(np.all(mask, axis=(1, 2)))
    ):
        raise ValueError("inconsistent saved flow slice")

    def summarize(keep):
        if not np.any(keep):
            return None
        wet = ~mask[keep]
        speed = np.linalg.norm(velocity[keep][wet].astype(float), axis=-1)
        departure = pressure[keep].astype(float) / (RHO * wave**2)
        if not np.isfinite(speed).all() or not np.isfinite(departure[wet]).all():
            raise ValueError("invalid fluid fields on sampled cut")
        # The largest absolute perturbation selects a frame. Report both signs
        # over that frame to distinguish through-flow compression from a local peak.
        peak = np.max(np.abs(departure), where=wet, initial=0, axis=(1, 2))
        i = int(peak.argmax())
        delta = departure[i][wet[i]]
        return dict(
            snapshots=int(keep.sum()),
            slice_y_m=meta["flow_slice_y_m"],
            max_Mach=speed.max() / wave,
            max_density_departure=peak[i],
            peak_density_step=int(step[keep][i]),
            signed_density_min_at_peak=delta.min(),
            signed_density_mean_at_peak=delta.mean(),
            signed_density_max_at_peak=delta.max(),
        )

    return summarize(step >= first), summarize(step <= ramp)


def _metrics(window):
    return np.column_stack((window["drag_N"] / F0, window["tip_x_m"] / B, -window["tip_z_m"] / B))


def _observables(h, n, ramp):
    """Independent construction of the assessed forces and signed tip coordinates."""
    width = round(10 * n)
    if len(h) < ramp + 2 * width:
        raise ValueError("need two post-ramp windows of ten width transits")
    _check("accepted steps", h["step"], np.arange(1, len(h) + 1))
    _check("time in widths", h["time_widths"], h["step"] / n)
    _check("time in seconds", h["time_s"], B / U * h["time_widths"])
    data = _metrics(h)
    target = np.array(list(TARGET.values()))
    for col, key in enumerate(TARGET):
        _check(key, data[:, col], h[key])
    recent = data[-width:]
    mean = recent.mean(axis=0)
    previous = data[-2 * width : -width].mean(axis=0)
    drift = np.abs(mean - previous) / target

    def by_key(values):
        return dict(zip(TARGET, values))

    return dict(
        first_step=len(h) - width + 1,
        last_step=len(h),
        window_steps=width,
        previous_mean=by_key(previous),
        mean=by_key(mean),
        peak_to_peak=by_key(np.ptp(recent, axis=0)),
        relative_error=by_key(mean / target - 1),
        relative_mean_drift=by_key(drift),
        adjacent_means_stable=bool(np.max(drift) < 0.01),
        mean_drag_mN=1000 * F0 * mean[0],
        mean_signed_x_mm=1000 * B * mean[1],
        mean_signed_z_mm=-1000 * B * mean[2],
    )


def _crosscheck(measured, stored):
    for key, value in measured.items():
        if key not in stored:
            raise ValueError(f"missing comparison {key}")
        if isinstance(value, dict):
            _crosscheck(value, stored[key])
        elif isinstance(value, bool):
            if stored[key] is not value:
                raise ValueError(f"inconsistent comparison {key}")
        elif isinstance(value, str) or value is None:
            if value != stored[key]:
                raise ValueError(f"inconsistent comparison {key}")
        else:
            _check(key, value, stored[key])


def _switches(path, h, dx):
    retry = np.flatnonzero(h["predicted_geometry"])
    second = np.flatnonzero(h["refrozen_geometry"])
    _check("discarded trials", retry, np.flatnonzero(h["discarded_trials"]))
    _check("rejected gap", second, np.flatnonzero(h["rejected_gap_dx"]))
    if (
        np.any(h["geometry_error_dx"] > 0.001)
        or np.any(h["geometry_error_dx"] < 0)
        or np.any(h["rejected_gap_dx"][second] <= 0.001)
        or np.any(h["ratio"] > 1)
        or not np.isin(h["predicted_geometry"], [0, 1]).all()
        or not np.isin(h["refrozen_geometry"], [0, 1]).all()
        or not np.isin(second, retry).all()
    ):
        raise ValueError("invalid coupling acceptance or retry flag")
    keys = ("links", "solid_sites", "fallback_links", "covered_sites", "uncovered_sites")
    logs = sorted(path.glob("retry-*.json"))
    if len(logs) != len(retry):
        raise ValueError("expected one switch record per retry")
    first = first_refrozen = None
    for i, logfile in zip(retry, logs):
        report = json.loads(_read(logfile))
        trial = report["trials"]
        counts = [tuple(r[k] for k in keys) for r in trial]
        changes = [j for j in range(1, len(trial)) if counts[j] != counts[j - 1]]
        attempts = report["retries"]
        last = attempts[-1]
        _check("accepted gap", last["gap_dx"], h["geometry_error_dx"][i])
        if (
            report["step"] != i + 1
            or len(trial) != len(report["rejected"])
            or report["rejected"][-1]["ratio"] <= 1
            or sum(j > len(trial) - 12 for j in changes) < 2
            or last["status"] != "accepted"
            or last["iterations"] != h["iterations"][i]
            or len(attempts) != 1 + h["refrozen_geometry"][i]
            or [a["rule"] for a in attempts] != ["taylor", "closest"][: len(attempts)]
        ):
            raise ValueError(f"inconsistent switch record at step {i + 1}")
        rejected = len(trial)
        if len(attempts) == 2:
            bad = attempts[0]
            rejected += len(bad["trials"])
            _check("predictor rejection", bad["gap_dx"], h["rejected_gap_dx"][i])
            index = np.argmin([r["regions"]["fluid"]["u_m"] for r in report["rejected"][-12:]])
            if (
                bad["status"] != "rejected"
                or bad["residuals"][-1]["ratio"] > 1
                or report["closest_trial"] != max(0, len(trial) - 12) + index + 1
            ):
                raise ValueError("invalid frozen-wall selection")
            if first_refrozen is None:
                first_refrozen = dict(
                    step=i + 1,
                    exact_trials=len(trial),
                    links=sorted({row["links"] for row in trial}),
                    sites=sorted({row["solid_sites"] for row in trial}),
                    taylor_iterations=len(bad["residuals"]),
                    rejected_gap_dx=bad["gap_dx"],
                    closest_trial=report["closest_trial"],
                    final_iterations=last["iterations"],
                    final_gap_dx=last["gap_dx"],
                    final_ratio=h["ratio"][i],
                    power_gap_W=h["coupling_power_gap_W"][i],
                )
        _check("trial count", rejected, h["discarded_trials"][i])
        if first is None:
            first = dict(
                step=i + 1,
                exact_trials=len(trial),
                changes=len(changes),
                links=sorted({row["links"] for row in trial}),
                sites=sorted({row["solid_sites"] for row in trial}),
                max_newly_covered=max(row["covered_sites"] for row in trial),
                max_newly_uncovered=max(row["uncovered_sites"] for row in trial),
                accepted_rule=last["rule"],
                accepted_iterations=last["iterations"],
                gap_dx=last["gap_dx"],
                power_gap_W=h["coupling_power_gap_W"][i],
            )
    return dict(
        first=first,
        first_refrozen=first_refrozen,
        retried_steps=len(retry),
        refrozen_steps=len(second),
        discarded_trials=int(h["discarded_trials"].sum()),
        max_geometry_error_dx=h["geometry_error_dx"].max(),
        max_rejected_gap_dx=h["rejected_gap_dx"].max(),
        max_mismatch_m=dx * h["geometry_error_dx"].max(),
        max_mismatch_step=int(h["geometry_error_dx"].argmax() + 1),
        max_retry_power_gap_W=np.abs(h["coupling_power_gap_W"][retry]).max(initial=0),
        retry_wall_work_J=h["ib_body_J"][retry].sum(),
    )


def _tip_crossings(h, z0, dx, start):
    """Correlate crossings of a horizontal lattice plane with link-count changes.

    Use only successive exact-geometry endpoints without any change of fluid
    occupancy, and require the sign to be robust to the final coupling residual.
    """
    corner = L / 2 + h["tip_z_m"] + (H / 2) * np.sin(h["tip_angle_rad"])
    k = np.rint((corner - z0) / dx)
    signed = corner - (z0 + k * dx)
    exact = (
        (h["predicted_geometry"] == 0)
        & (np.abs(signed) > dx * (h["geometry_error_dx"] + 1.0e-8))
        & (h["step"] > start)
    )
    crossings = (
        exact[1:]
        & exact[:-1]
        & (signed[1:] * signed[:-1] < 0)
        & (k[1:] == k[:-1])
        & (h["covered_sites"][1:] + h["uncovered_sites"][1:] == 0)
        & (h["solid_sites"][1:] == h["solid_sites"][:-1])
    )
    orientation = np.sign(signed[1:])
    delta = np.diff(h["links"]) * orientation
    expected = 6 * round(B / dx)
    pairs = np.flatnonzero(crossings & (delta == expected))
    result = dict(
        first_step=start + 1,
        exact_crossings_without_occupancy_change=int(crossings.sum()),
        directed_links_for_horizontal_graze=expected,
        matching_changes=len(pairs),
        min_abs_edge_plane_gap_m=np.min(np.abs(signed[start:])),
        median_abs_edge_plane_gap_m=np.median(np.abs(signed[start:])),
        max_abs_edge_plane_gap_m=np.max(np.abs(signed[start:])),
        within_one_thousandth_dx_fraction=np.mean(np.abs(signed[start:]) <= 0.001 * dx),
        mean_edge_z_m=np.mean(corner[start:]),
    )
    if len(pairs):
        i = pairs[0]
        result.update(
            mean_signed_CD_jump=np.mean((np.diff(h["drag_N"]) / F0 * orientation)[pairs]),
            first_pair_steps=[int(i + 1), int(i + 2)],
            first_plane_z_m=z0 + k[i] * dx,
            first_signed_edge_gaps_m=signed[i : i + 2],
            first_links=h["links"][i : i + 2],
            first_CD=h["drag_N"][i : i + 2] / F0,
        )
    return result


def _flow_inputs(config, h, n, dt):
    """Rebuild box placement and imposed dimensional inflow from the case."""
    box = config.get("box", "small")
    if box == "small":
        shape = 12 * n + 1, 8 * n, 11 * n
        corner = [-3, -4, -5.5]
    elif box == "reference":
        shape = 21 * n + 1, 16 * n, 17 * n
        corner = [-5, -8, -8.5]
    else:
        raise ValueError("unknown blade box")
    dx = B / n
    shift = np.asarray(config.get("offset_dx", (0, 0, 0)))
    origin = B * np.array(corner) + dx * (shift + [0, 0.5, 0.5])
    ramp = config.get("ramp_steps", 1000)
    reltime = np.minimum(h["step"] / max(1, ramp), 1)
    expected = U * np.sin(np.pi * reltime / 2) ** 2
    _check("inlet velocity", h["inlet_m_s"], expected)
    return dict(
        shape=shape,
        origin=origin,
        dx=dx,
        dt=dt,
        velocity=[U, 0.0, 0.0],
        rho=RHO,
        nu=U * B / 100,
        cs=0,
        ramp_steps=ramp,
        boundary="radiation",
        collision="recursive",
        threads=config.get("threads", 1),
    )


def audit(path):
    """Require a completed Re=100 run and verify published observables from raw SI rows."""
    path = Path(path)
    config = json.loads(_read(path / "case.json"))
    status = json.loads(_read(path / "status.json"))
    if (
        config.get("kind") != "blade"
        or config.get("reynolds", 100) != 100
        or config.get("buoyant", False)
        or status.get("status") != "complete"
    ):
        raise ValueError("expected a completed unbuoyed Re=100 blade case")
    meta = json.loads(_read(path / "metadata.json"))
    score = json.loads(_read(path / "summary.json"))
    h = _history(path / "history.csv")
    if len(h) != status["samples"] or len(h) != config.get("steps", 12000):
        raise ValueError("incomplete blade history")
    n = config.get("cells_per_width", 8)
    ul = config.get("lattice_speed", 0.04)
    dx, dt = B / n, ul * B / (n * U)
    plate = config.get("bending", "beam") == "plate"
    geometry = config.get("geometry", "endpoint")
    EI = 487805.44 * B * H**3 / 12 / (1 - 0.4**2 if plate else 1)
    _crosscheck(
        dict(
            width_m=B,
            length_m=L,
            thickness_m=H,
            EI_Nm2=EI,
            wall="sharp",
            geometry=geometry,
            retry_error_limit_dx=0.001 if geometry == "predict-on-switch" else None,
            order=config.get("order", 6),
            segments=config.get("segments", 40),
            bending=config.get("bending", "beam"),
            density_kg_m3=678,
            young_Pa=487805.44,
            poisson=0.4,
            net_buoyancy_N=0.0,
            drag_reference_N=F0,
            target=TARGET,
            astra=_flow_inputs(config, h, n, dt),
        ),
        meta,
    )
    result = _observables(h, n / ul, config.get("ramp_steps", 1000))
    comp = score["comparison"]
    _crosscheck(
        dict(
            reference=TARGET, **{k: v for k, v in result.items() if not k.endswith(("_mm", "_mN"))}
        ),
        comp,
    )
    _check(
        "cumulative work defect",
        h["kinetic_J"] + h["elastic_J"] - np.cumsum(h["work_J"]),
        h["energy_error_J"],
        atol=2e-16,
    )
    _check("zero buoyancy work", h["buoyancy_work_J"], np.zeros(len(h)))
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        if len(data["step"]) != config.get("snapshots", 61):
            raise ValueError("incomplete blade frames")
        if data["q"].shape[1] != meta["order"] or len(data["station_m"]) != meta["segments"] + 1:
            raise ValueError("inconsistent blade motion or mesh")
        frames = _frames(data, h, dt, EI)
        cuts, startup = _cuts(data, meta, result["first_step"], config.get("ramp_steps", 1000))
        wall = _wall_geometry(data, h, dx, result["window_steps"], meta["astra"])
    _crosscheck(
        {k: wall[k] for k in ("sum_wall_mass_correction_kg", "sum_abs_wall_mass_correction_kg")},
        score,
    )
    for sample in (cuts, startup):
        if sample is not None and (
            sample["max_Mach"] > (1 + 1.0e-6) * score["max_lattice_mach"]
            or sample["max_density_departure"] > (1 + 1.0e-6) * score["peak_density_departure"]
        ):
            raise ValueError("saved flow slice exceeds reported global snapshot extrema")
    switched = _switches(path, h, dx)
    if geometry == "endpoint" and switched["retried_steps"]:
        raise ValueError("unexpected retries with endpoint geometry")
    mechanics = dict(
        trials=int(h["iterations"].sum() + h["discarded_trials"].sum()),
        max_iterations=int(h["iterations"].max()),
        max_ratio=h["ratio"].max(),
        max_abs_energy_error_J=np.abs(h["energy_error_J"]).max(),
        total_covered_sites=int(h["covered_sites"].sum()),
        total_uncovered_sites=int(h["uncovered_sites"].sum()),
        total_fallback_links=int(h["fallback_links"].sum()),
    )
    _crosscheck(mechanics, score)
    _crosscheck(
        {
            k: switched[k]
            for k in (
                "discarded_trials",
                "retried_steps",
                "refrozen_steps",
                "max_geometry_error_dx",
                "max_rejected_gap_dx",
            )
        },
        score,
    )
    width = result["window_steps"]
    mechanics.update(
        max_abs_power_gap_W=np.abs(h["coupling_power_gap_W"]).max(),
        peak_mechanical_J=(h["kinetic_J"] + h["elastic_J"]).max(),
        late_kinetic_mean_J=h["kinetic_J"][-width:].mean(),
        late_elastic_mean_J=h["elastic_J"][-width:].mean(),
        late_root_bending_Nm=h["root_bending_Nm"][-width:].mean(),
        late_fluid_moment_Nm=h["fluid_moment_y_Nm"][-width:].mean(),
        late_retried_steps=int(h["predicted_geometry"][-width:].sum()),
        largest_CD_jump_after_ramp=np.abs(np.diff(h["CD"][config.get("ramp_steps", 1000) :])).max(),
        snapshot_max_lattice_mach=score["max_lattice_mach"],
        snapshot_max_density_departure=score["peak_density_departure"],
    )
    records = []
    for t in (5, 10, 20, 40, 50, 60):
        i = round(t * n / ul) - 1
        if i >= len(h):
            break
        row = h[i]
        records.append(
            [
                int(i + 1),
                row["time_widths"],
                row["drag_N"] * 1000,
                row["tip_x_m"] * 1000,
                row["tip_z_m"] * 1000,
                row["tip_angle_rad"],
            ]
        )
    return dict(
        config=config,
        source_sha256={
            k: meta["source_sha256"][k]
            for k in ("blade.py", "blade_beam.py", "coupling.py", "sharp.py")
        },
        astra_sha256=meta["astra_sha256"],
        history_sha256=sha256(path / "history.csv"),
        steps=len(h),
        dt_s=dt,
        dx_m=dx,
        shape=meta["astra"]["shape"],
        origin_m=meta["astra"]["origin"],
        duration_s=dt * len(h),
        elapsed_s=status["elapsed_s"],
        EI_Nm2=EI,
        comparison=result,
        coupling=mechanics,
        retry=switched,
        frame_audit=frames,
        wall_audit=wall,
        ramp_slice=startup,
        late_slice=cuts,
        tip_crossings=_tip_crossings(
            h, meta["astra"]["origin"][2], dx, config.get("ramp_steps", 1000)
        ),
        late_tip_crossings=_tip_crossings(h, meta["astra"]["origin"][2], dx, len(h) - width),
        signed_samples=records,
    )


def report(paths):
    return dict(
        source="https://doi.org/10.1016/j.jcp.2013.10.047",
        reference="Table 4, Re_b = 100, no buoyancy. Only equilibrium quantities are tabulated.",
        target=TARGET,
        signed_columns=["step", "tU_b", "drag_mN", "tip_x_mm", "tip_z_mm", "angle_rad"],
        runs=[audit(path) for path in paths],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(report(args.runs), default=_json, indent=2, allow_nan=False)
    if args.out is None:
        print(text)
    else:
        with args.out.open("x", encoding="utf-8") as fp:
            print(text, file=fp)


if __name__ == "__main__":
    main()
