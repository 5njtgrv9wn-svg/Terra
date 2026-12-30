"""Write a portable result explorer with compressed frame arrays and no CDN.

Float32 is used only for the display payload. Reanalysis uses the original
double-precision fields and histories. The mesh connectivity remains exact.
"""

from __future__ import annotations

import base64
import csv
import json
import zlib
from collections import ChainMap
from pathlib import Path

import numpy as np

from .mesh import SIDES
from .output import sha256


def _array(a, kind="f"):
    v = np.asarray(a, dtype={"f": "<f4", "i": "<i4", "u": "<u4"}[kind], order="C")
    if not np.isfinite(v).all():
        raise ValueError("non-finite display field")
    return dict(
        type=kind,
        shape=list(v.shape),
        z=base64.b64encode(zlib.compress(v.tobytes(), 6)).decode("ascii"),
    )


def _read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def _history(path, kind, frame_times=None):
    numeric = kind in ("wing", "beam-wing", "rigid-wing", "hydrofoil")
    if numeric:
        from .output import numeric_history

        rows = numeric_history(path)
    else:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    if not len(rows):
        return []
    names = rows.dtype.names if numeric else rows[0]

    def data(label, field, factor, unit):
        if numeric:
            values = rows[field] * factor
        else:
            values = np.asarray([float(row[field]) * factor for row in rows])
        # Preserve both extrema per horizontal bucket. Plot values are not
        # used to fit frequencies or estimate damping.
        if len(values) <= 2600:
            ix = np.arange(len(rows))
        else:
            chosen = [0, len(rows) - 1]
            for g in np.array_split(np.arange(len(rows)), 1200):
                chosen.extend([g[np.argmin(values[g])], g[np.argmax(values[g])]])
            if frame_times is not None:
                # Preserve the real samples next to every saved panel state
                # so the history cursor never substitutes a bucket extremum.
                right = np.searchsorted(x, frame_times).clip(1, len(rows) - 1)
                chosen.extend(right)
                chosen.extend(right - 1)
            ix = np.unique(chosen)
        return dict(title=label, unit=unit, time=x[ix].tolist(), y=values[ix].tolist())

    if kind == "plunge":
        x = np.asarray([float(r["time_s"]) for r in rows])
        return [
            data("Tip relative to root", "relative_tip_m", 1e3, "mm"),
            data("Root translation", "root_z_m", 1e3, "mm"),
            data("Absolute tip displacement", "tip_z_m", 1e3, "mm"),
            data("Tip twist", "tip_twist_deg", 1, "°"),
            data("Lift", "lift_N", 1, "N"),
            data("Drag", "drag_N", 1, "N"),
            data("Root force", "root_force_N", 1, "N"),
            data("Root work per step", "root_work_J", 1e6, "µJ"),
            data("Water work per step", "work_J", 1e6, "µJ"),
            data("Elastic energy", "elastic_J", 1e3, "mJ"),
            data("Wall RMS slip", "slip_rms_m_s", 1e3, "mm/s"),
            data("Coupling iterations", "iterations", 1, ""),
        ]
    if kind in ("square-flag", "blade"):
        sheet = kind == "square-flag"
        x = np.asarray([float(r["time_s"]) for r in rows])
        series = [
            data("Vertical tip displacement", "tip_z_m", 1e3, "mm"),
            data("Streamwise tip displacement", "tip_x_m", 1e3, "mm"),
            data("Drag coefficient", "CD", 1, ""),
            data("Bending and stretching" if sheet else "Bending energy", "elastic_J", 1e3, "mJ"),
            data("Coupling iterations", "iterations", 1, ""),
        ]
        if sheet:
            series += [
                data("Lift coefficient", "CL", 1, ""),
                data("Largest turn", "max_edge_turn_deg", 1, "°"),
                data("Wall RMS slip", "slip_rms_m_s", 1e3, "mm/s"),
            ]
        else:
            series[0], series[1] = series[1], series[0]
            series.append(data("Root moment", "root_bending_Nm", 1000, "mN·m"))
            if "geometry_error_dx" in names:
                series.append(data("Geometry discrepancy", "geometry_error_dx", 1, "cells"))
        return series
    if kind in ("flag", "flag-dynamic"):
        steady = kind == "flag"
        x = np.asarray([float(r["block" if steady else "time_s"]) for r in rows])
        series = [
            data("Vertical tip displacement", "tip_z_m", 1e3, "mm"),
            data("Horizontal tip displacement", "tip_x_m", 1e3, "mm"),
            data("Total lift per unit span", "lift_N_m", 1.0, "N/m"),
            data("Total drag per unit span", "drag_N_m", 1.0, "N/m"),
            data("Immersed wall RMS slip", "slip_rms_m_s", 1000.0, "mm/s"),
        ]
        if not steady:
            series.append(data("Coupling iterations", "iterations", 1.0, ""))
        return series
    if kind == "pitch":
        x = np.asarray([float(r["time_s"]) * 1000 for r in rows])
        return [
            data("Pitch from rest", "pitch_deg", 1.0, "°"),
            data("Incidence", "incidence_deg", 1.0, "°"),
            data("Hinge moment coefficient", "CM_exterior_estimate", 1.0, ""),
            data("Power coefficient", "power", 1.0, ""),
            data("Lift coefficient", "CL", 1.0, ""),
            data("Drag coefficient", "CD", 1.0, ""),
            data("Work on hinge", "work_J", 1000, "mJ"),
            data("Angular velocity", "omega_rad_s", 1.0, "rad/s"),
        ]
    if kind == "vortex":
        x = np.asarray([float(r["time_s"]) * 1000 for r in rows])
        series = [
            data("Tip displacement", "tip_z_m", 1000, "mm"),
            data("Tip pitch", "tip_pitch_deg", 1, "°"),
            data("Lift on displayed span", "lift_N", 1, "N"),
            data("Kinetic energy", "kinetic_J", 1, "J"),
            data("Elastic energy", "elastic_J", 1, "J"),
            data("Aerodynamic work per step", "work_J", 1, "J"),
        ]
        if "damping_J" in names and any(float(row["damping_J"]) for row in rows):
            series.append(data("Damping loss per step", "damping_J", 1, "J"))
        return series + [data("Energy balance error", "energy_error_J", 1, "J")]
    if numeric:
        x = rows["time_s"] * 1000
        series = [
            data("Lift coefficient", "CL", 1.0, ""),
            data("Drag coefficient", "CD", 1.0, ""),
            data("Root bending moment", "root_bending_Nm", 1.0, "N·m"),
            data("Upstream vertical velocity", "upstream_z_m_s", 1.0, "m/s"),
            data("Wake vertical velocity", "wake_z_m_s", 1.0, "m/s"),
        ]
        if "slip_rms_m_s" in names:
            series.append(data("Immersed wall RMS slip", "slip_rms_m_s", 1000.0, "mm/s"))
        if "links" in names:
            series.append(data("Lattice links meeting the wall", "links", 1.0, ""))
            series.append(data("New fluid sites", "uncovered_sites", 1.0, ""))
        if "cell_stress_Pa" in names:
            series.append(data("Peak stress at each step", "cell_stress_Pa", 1e-3, "kPa"))
        if kind == "rigid-wing":
            return series
        motion = [
            data("Tip displacement", "tip_z_m", 1000.0, "mm"),
            data("Tip twist", "twist_deg", 1.0, "°"),
        ]
        if kind == "beam-wing":
            motion += [
                data("Elastic axis at tip", "tip_axis_z_m", 1000.0, "mm"),
                data("Clamp bending moment", "clamp_flexure_Nm", 1.0, "N·m"),
                data("Clamp torque", "clamp_torsion_Nm", 1.0, "N·m"),
                data("Flexure work per step", "bending_work_J", 1e6, "µJ"),
                data("Torsion work per step", "torsion_work_J", 1e6, "µJ"),
            ]
        if "pulse_work_J" in names:
            motion += [
                data("Applied plunge force", "pulse_down_N", 1e3, "mN"),
                data("Applied pitch moment", "pulse_nose_up_Nm", 1e6, "µN·m"),
                data("Actuator work per step", "pulse_work_J", 1e9, "nJ"),
                data("Exterior work per step", "outer_work_J", 1e9, "nJ"),
            ]
        if "joint_defect_J" in names:
            for key in names:
                if key.endswith("_mean_Pa"):
                    label = key[: -len("_mean_Pa")]
                    motion += [
                        data(label + " mean pressure", key, 1.0, "Pa"),
                        data(label + " volume change", label + "_volume_change_m3", 1e9, "mm³"),
                        data(label + " work on wing", label + "_work_J", 1e9, "nJ"),
                        data(label + " residual ratio", label + "_ratio", 1.0, ""),
                    ]
            viscous = False
            for key in names:
                if key.endswith("_mass_defect_kg"):
                    viscous = True
                    label = key[: -len("_mass_defect_kg")]
                    motion += [
                        data(label + " peak fluid speed", label + "_peak_speed_m_s", 1.0, "m/s"),
                        data(label + " fluid mass error", key, 1e12, "ng"),
                        data(label + " peak Mach", label + "_peak_mach", 1.0, ""),
                    ]
            series += [
                data("Exterior work on wing", "outer_work_J", 1e9, "nJ"),
                data(
                    "Solid + acoustic energy error" if viscous else "Joint energy error",
                    "joint_defect_J",
                    1e9,
                    "nJ",
                ),
            ]
        if "pitch_deg" in names:
            motion += [
                data("Root pitch", "pitch_deg", 1.0, "°"),
                data("Root plunge", "plunge_m", 1000.0, "mm"),
                data("Elastic twist", "elastic_twist_deg", 1.0, "°"),
            ]
        return motion + series + [data("Coupling iterations", "iterations", 1.0, "")]
    if kind == "tube":
        x = np.asarray([float(r["time_s"]) * 1e6 for r in rows])
        return [
            data("Bore displacement", "bore_radial_m", 1e6, "µm"),
            data("Bore pressure", "inside_p_Pa", 0.001, "kPa"),
            *(
                [
                    data("Opposite wall pressure difference along flow", "diametral_x_Pa", 1, "Pa"),
                    data(
                        "Opposite wall pressure difference across flow", "diametral_y_Pa", 1, "Pa"
                    ),
                    data("Acoustic energy in the bore", "bore_energy_J", 1e6, "µJ"),
                ]
                if "diametral_x_Pa" in names
                else []
            ),
            data("Annulus pressure", "outside_p_Pa", 0.001, "kPa"),
            data("Solid strain energy", "elastic_J", 1.0e6, "µJ"),
            data("Coupling iterations", "iterations", 1.0, ""),
        ]
    if kind == "crossflow":
        x = np.asarray([float(r["time_s"]) * 1000 for r in rows])
        return [
            data("Pipe translation along flow", "center_x_m", 1e6, "µm"),
            data("Pipe translation across flow", "center_y_m", 1e6, "µm"),
            data("Mean radial expansion", "radial_m", 1e6, "µm"),
            data("Bore pressure", "inside_p_Pa", 0.001, "kPa"),
            *(
                [
                    data("Opposite wall pressure difference along flow", "diametral_x_Pa", 1, "Pa"),
                    data(
                        "Opposite wall pressure difference across flow", "diametral_y_Pa", 1, "Pa"
                    ),
                    data("Acoustic energy in the bore", "bore_energy_J", 1e6, "µJ"),
                ]
                if "diametral_x_Pa" in names
                else []
            ),
            data("Gas drag", "gas_drag_N", 1.0, "N"),
            data("Gas lift", "gas_lift_N", 1.0, "N"),
            data("Coupling iterations", "iterations", 1.0, ""),
        ]
    if kind == "sandwich":
        x = np.asarray([float(r["time_s"]) * 1000 for r in rows])
        return [
            data("Outer displacement", "outer_m", 1e6, "µm"),
            data("Inner displacement", "inner_m", 1e6, "µm"),
            data("Inner shear", "inner_traction_Pa", 1.0, "Pa"),
            data("Outer shear", "outer_traction_Pa", 1.0, "Pa"),
            data("Driver speed", "driver_m_s", 1000.0, "mm/s"),
            data("Coupling iterations", "iterations", 1.0, ""),
        ]
    if kind == "solid":
        return []
    x = np.asarray([float(r["iteration"]) for r in rows])
    compliance = data("Fractional compliance", "compliance", 1.0, "J")
    x += 1  # Updates happen after the current iteration's compliance solve.
    changes = [
        data("Material added", "added_volume", 1e6, "cm³"),
        data("Material removed", "removed_volume", 1e6, "cm³"),
        data("Largest density change", "max_change", 1.0, ""),
    ]
    for line in changes:
        line["time"].insert(0, 0)
        line["y"].insert(0, 0)
    return [compliance] + changes


def _adjacency(cells):
    faces = cells[:, list(SIDES.values())].reshape(-1, 4)
    _, inverse, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if count.max() > 2:
        raise ValueError("more than two cells share a face")
    owners = np.argsort(inverse.ravel())
    j = np.cumsum(count)[count == 2] - 1
    adjacent = np.full(len(faces), -1, dtype=int)
    adjacent[owners[j]] = owners[j - 1] // 6
    adjacent[owners[j - 1]] = owners[j] // 6
    return adjacent.reshape(-1, 6)


def _flag_flow(cfg, meta, fields):
    """Show the entire cylinder and beam section in the resolved channel."""
    nx, nz = cfg["elements"]
    ids = np.arange((nx + 1) * 2 * (nz + 1)).reshape(nx + 1, 2, nz + 1)
    section = np.vstack(
        [np.r_[ids[:, j, -1], ids[-1, j, -2:0:-1], ids[::-1, j, 0]] for j in range(2)]
    )
    out = dict(
        section=section.tolist(),
        blend=0.5,
        origin=meta["astra"]["origin"],
        dx=meta["astra"]["dx"],
        span=meta["span_m"],
        cylinder=[0.2, 0.2, 0.05],
        diameter=0.1,
        y=0,
        fields=[],
    )
    u, p = fields["velocity"], fields["pressure"]
    if cfg["kind"] == "flag":
        u, p = u[None], p[None]
    vort = np.gradient(u[..., 0], out["dx"], axis=2) - np.gradient(u[..., 2], out["dx"], axis=1)
    for label, unit, value in [
        ("Spanwise vorticity", "s⁻¹", vort),
        ("Gauge pressure", "Pa", p),
        ("Speed", "m/s", np.linalg.norm(u, axis=-1)),
    ]:
        out["fields"].append(
            dict(
                label=label,
                unit=unit,
                diverging=label != "Speed",
                values=_array(value),
                limit=float(np.quantile(abs(value), 0.995)),
            )
        )
    return out


def _bore_fields(out, a):
    """Reference-plane values at quadrilateral centers, from the actual bore solution."""
    stations = a["bore_stations"]
    points = a["bore_points"]
    pressure = a["bore_pressure"]
    mid = len(stations) // 2
    section = stations[mid]
    xy = points[section, :2]
    weights = a["bore_weights"]
    mean = pressure[:, section] @ weights
    quads = a["bore_quads"]

    def add(label, values, coords, axes, plane):
        out["fields"].append(
            dict(
                label=label,
                unit="Pa",
                diverging=True,
                values=_array(values),
                limit=float(np.quantile(abs(values), 0.995)),
                bore=_array(1000 * coords),
                axes=axes,
                plane=plane,
            )
        )

    diff = pressure[:, section] - mean[:, None]
    add(
        "Liquid · pressure variation",
        diff[:, quads].mean(axis=-1),
        xy[quads],
        ["x", "y"],
        f"Deviation from mean at z = {1000 * points[section[0], 2]:g} mm",
    )
    line = np.flatnonzero(np.isclose(xy[:, 1], 0, rtol=0, atol=1e-10 * np.ptp(xy[:, 0])))
    ids = stations[:, line[np.argsort(xy[line, 0])]]
    faces = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(
        -1, 4
    )
    add(
        "Liquid · axial pressure",
        pressure[:, faces].mean(axis=-1),
        points[faces][:, :, [2, 0]],
        ["z", "x"],
        "Longitudinal section at y = 0",
    )


def _chamber_fields(flow, cfg, meta, fields, folder):
    """Keep native chamber stations and their actual per-frame occupancy."""
    from .pockets import Pocket

    count = len(fields["step"])
    for raw in cfg.get("pockets", ()):
        p = Pocket(**raw)
        if not p.filled:
            continue
        k = p.name
        info = meta["pockets"][k]
        if not info["filled"] or info["cells"] != raw["cells"]:
            raise ValueError(f"chamber {k} does not match the run")
        with np.load(folder / f"pocket-{k}.npz", allow_pickle=False) as a:
            if not np.array_equal(a["step"], fields["step"]):
                raise ValueError(f"chamber {k} frames do not match the solid")
            pressure = a["pressure_Pa"]
            velocity = a["velocity_m_s"]
            if p.lattice:
                mask = a["active"]
                dx, origin = float(a["dx_m"]), a["origin_m"]
                lattice = info["astra"]
                if (
                    mask.dtype != bool
                    or mask.shape != (count, *lattice["shape"])
                    or pressure.shape != mask.shape
                    or velocity.shape != (*mask.shape, 3)
                    or dx != lattice["dx"]
                    or not np.array_equal(origin, lattice["origin"])
                    or not mask.any(axis=(1, 2, 3)).all()
                ):
                    raise ValueError(f"chamber {k} lattice does not match its metadata")
                # Retain only sites that have been wetted in a stored frame.
                j, i, iz = np.nonzero(mask.any(axis=0).transpose(1, 0, 2))
                index = (slice(None), i, j, iz)
                active = mask[index]
                centers = origin[[0, 2]] + dx * np.column_stack([i, iz])
                xz = centers[:, None, :] + 0.5 * dx * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
                y = origin[1] + dx * j
                pressure, velocity = pressure[index], velocity[index]
                eddy = a["nu_sgs_m2_s"][index]
                plane = "ASTRA · active sites"
            else:
                pts, cells = a["points"], a["cells"]
                if (
                    pts.shape != (info["nodes"], 3)
                    or cells.shape != (info["elements"], 8)
                    or np.min(cells) < 0
                    or np.max(cells) >= len(pts)
                    or pressure.shape != (count, len(pts))
                    or velocity.shape != (count, len(cells), 3)
                ):
                    raise ValueError(f"chamber {k} acoustic mesh does not match its metadata")
                # Hex vertex pairs along y define the section at the cell midplane.
                corners = pts[cells]
                cut = 0.5 * (corners[:, [0, 1, 5, 4]] + corners[:, [3, 2, 6, 7]])
                order = np.argsort(cut[:, 0, 1], kind="stable")
                xz, y = cut[order][:, :, [0, 2]], cut[order, 0, 1]
                pressure = pressure[:, cells[order]].mean(axis=2)
                velocity = velocity[:, order]
                active = np.ones_like(pressure, dtype=bool)
                plane = "Acoustic · reference cells"
            stations, offsets = np.unique(y, return_index=True)
            if not np.isfinite(stations).all() or len(stations) == 0:
                raise ValueError(f"invalid span stations in {k}")
            pocket = dict(
                name=k,
                plane=plane,
                xz=_array(1000 * xz),
                y=(1000 * stations).tolist(),
                offsets=[*offsets.tolist(), len(y)],
            )
            if p.lattice:
                pocket["active"] = _array(active, "u")
            pockets = flow.setdefault("chambers", [])
            index = len(pockets)
            pockets.append(pocket)

            quantities = [
                ("gauge pressure", "Pa", pressure, True),
                ("speed", "m/s", np.linalg.norm(velocity, axis=2), False),
                ("vertical velocity", "m/s", velocity[:, :, 2], True),
            ]
            if p.lattice:
                quantities.append(("subgrid viscosity", "m²/s", eddy, False))
            for label, unit, values, signed in quantities:
                shown = np.where(active, values, 0)
                flow["fields"].append(
                    dict(
                        label=f"{k.capitalize()} · {label}",
                        unit=unit,
                        diverging=signed,
                        chamber=index,
                        axes=["x", "z"],
                        values=_array(shown),
                        limit=float(np.quantile(np.abs(shown[active]), 0.995)),
                    )
                )


def _wall_contour(points, triangles, y):
    """Trace the plane's closed intersection with the saved fluid triangles."""
    # Treat a vertex on the plane as belonging to the positive half-space.
    # The same mesh edge then has the same crossing ID in both triangles.
    left, right = triangles, np.roll(triangles, -1, axis=1)
    positive = points[:, 1] >= y
    crosses = positive[left] != positive[right]
    if not crosses.any():
        raise ValueError("flow slice misses saved fluid surface")
    edges = np.sort(np.stack((left[crosses], right[crosses]), axis=1), axis=1)
    keys, inverse = np.unique(edges, axis=0, return_inverse=True)
    p, q = points[keys[:, 0]], points[keys[:, 1]]
    t = (y - p[:, 1]) / (q[:, 1] - p[:, 1])
    xyz = p + t[:, None] * (q - p)
    adjacent = [[] for _ in keys]
    for a, b in inverse.reshape(-1, 2):
        adjacent[a].append(b)
        adjacent[b].append(a)
    if any(len(row) != 2 for row in adjacent):
        raise ValueError("fluid surface has an open or non-manifold slice")
    order = [0, adjacent[0][0]]
    while len(order) <= len(keys):
        a, b = adjacent[order[-1]]
        target = a if a != order[-2] else b
        if target == 0:
            break
        order.append(target)
    if len(order) != len(keys):
        raise ValueError("expected a single airfoil contour at the flow slice")
    return xyz[order][:, [0, 2]]


def _wall_sections(fields, y, *, extrusion=None):
    """Use the recorded CSR transfer. A displaced fluid wall can differ from the FE skin."""
    from scipy.sparse import csr_matrix

    points, wall, tri = fields["points"], fields["wall_points"], fields["wall_triangles"]
    if extrusion is not None:
        # A section-only spring model retains its physical span in the solid
        # archive. SectionTransfer uses one lattice pitch at midspan in CFD.
        span, dx = extrusion
        points = points.copy()
        points[:, 1] = 0.5 * span + (points[:, 1] / span - 0.5) * dx
    data, cols, ptr = (fields["wall_map_" + key] for key in ("data", "indices", "indptr"))
    if (
        wall.ndim != 2
        or wall.shape[1] != 3
        or not np.isfinite(wall).all()
        or tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(wall)
        or ptr.shape != (len(wall) + 1,)
        or ptr.dtype.kind not in "iu"
        or ptr[0] != 0
        or ptr[-1] != len(data)
        or (ptr[1:] <= ptr[:-1]).any()
        or data.ndim != 1
        or not np.isfinite(data).all()
        or cols.shape != data.shape
        or cols.dtype.kind not in "iu"
        or cols.min() < 0
        or cols.max() >= len(points)
    ):
        raise ValueError("invalid saved fluid wall or CSR transfer")
    transfer = csr_matrix((data, cols, ptr), shape=(len(wall), len(points)))
    if not np.allclose(transfer @ points, wall, atol=1e-12, rtol=1e-9) or not np.allclose(
        transfer @ np.ones(len(points)), 1.0, rtol=1e-9, atol=1e-12
    ):
        raise ValueError("saved wall transfer does not reproduce the surface")
    if "u" not in fields:
        return [_array(_wall_contour(wall, tri, y))]
    return [_array(_wall_contour(wall + transfer @ du, tri, y)) for du in fields["u"]]


def _flow_info(cfg, meta, fields):
    theta = meta["astra"]
    if cfg["kind"] == "crossflow":
        nr, nt, nz = cfg["shape"]
        ids = np.arange(len(fields["points"])).reshape(nr + 1, nt, nz + 1)
        s = meta["slice_z_m"] * nz / cfg["length_m"]
        j = min(nz - 1, max(0, int(s)))
        out = dict(
            section=ids[-1, :, j : j + 2].T.tolist(),
            blend=s - j,
            origin=theta["origin"],
            dx=theta["dx"],
            axis=1,
            diameter=2 * cfg["outer_m"],
            span=cfg["length_m"],
            y=meta["slice_z_m"],
            fields=[],
        )
        _flow_fields(out, fields, "vorticity_z", "Axial vorticity")
        if "bore_stations" in fields:
            for field in out["fields"]:
                field["label"] = "Gas · " + field["label"].lower()
            _bore_fields(out, fields)
        return out
    nc, ns, nt = cfg["shape"]
    map_ids = np.full((nc + 1) * (ns + 1) * (nt + 1), -1)
    map_ids[fields["node_ids"]] = np.arange(len(fields["points"]))
    ids = map_ids.reshape(nc + 1, ns + 1, nt + 1)
    span = theta["dx"] if cfg.get("periodic_span") else cfg["span_m"]
    s = meta["slice_y_m"] / span * ns
    j = min(ns - 1, max(0, int(s)))
    section = np.vstack([np.r_[ids[:, k, -1], ids[::-1, k, 0]] for k in [j, j + 1]])
    if section.min() < 0:
        raise ValueError("section skin is not continuous")
    out = dict(
        section=section.tolist(),
        blend=s - j,
        origin=theta["origin"],
        dx=theta["dx"],
        span=span,
        chord=cfg["chord_m"],
        y=meta["slice_y_m"],
        fields=[],
    )
    wall_keys = {
        "wall_points",
        "wall_triangles",
        "wall_map_data",
        "wall_map_indices",
        "wall_map_indptr",
    }
    if wall_keys <= set(fields):
        extrusion = (span, theta["dx"]) if cfg.get("section_only") else None
        out["wallSections"] = _wall_sections(fields, out["y"], extrusion=extrusion)
    elif cfg.get("skin_panels"):
        out["structuralOnly"] = True
    return _flow_fields(out, fields, "vorticity_y", "Spanwise vorticity")


def _flow_fields(out, fields, vorticity, title):
    for label, unit, name in [
        (title, "s⁻¹", vorticity),
        ("Gauge pressure", "Pa", "pressure"),
        ("Subgrid viscosity", "m²/s", "nu_sgs"),
    ]:
        a = fields[name]
        out["fields"].append(
            dict(
                label=label,
                unit=unit,
                diverging=name != "nu_sgs",
                values=_array(a),
                limit=float(np.quantile(abs(a), 0.995)),
            )
        )
    return out


def _first_frequency(meta):
    """Show the specimen's dry frequency instead of a displaced-mass basis."""
    if "mounted_frequencies_Hz" in meta:
        return ["Mounted mode 1", f"{meta['mounted_frequencies_Hz'][0]:.3g} Hz"]
    if meta.get("dry_clamped_first_Hz") is not None:
        return ["Dry mode 1", f"{meta['dry_clamped_first_Hz']:.3g} Hz"]
    return ["Basis mode 1", f"{meta['frequencies_Hz'][0]:.3g} Hz"]


def _ids(array, size, label):
    ids = np.asarray(array)
    if ids.ndim != 1 or (
        ids.size
        and (
            ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= size
            or len(np.unique(ids)) != len(ids)
        )
    ):
        raise ValueError(f"invalid original {label} IDs")
    return ids.astype(np.intp)


def _design_data(item, folder, meta, summary, history):
    """Scatter physical fields by original ID, keeping missing cells masked."""
    from .loads import _design_fields
    from .manifold import inspect

    points, cells = history["points"], history["cells"]
    n = len(cells)
    density, protected = history["density"], history["protected"]
    if density.ndim != 2 or density.shape[1] != n or protected.shape != (n,):
        raise ValueError("design history does not match the envelope")
    item["fields"] = [dict(label="Material fraction", unit="", values=_array(density))]
    with np.load(folder / "binary.npz", allow_pickle=False) as cut:
        ids = _ids(cut["cell_ids"], n, "cell")
        nodes = _ids(cut["node_ids"], len(points), "node")
        conn = cut["cells"]
        if (
            not len(ids)
            or conn.shape != (len(ids), 8)
            or conn.dtype.kind not in "iu"
            or conn.min() < 0
            or conn.max() >= len(nodes)
            or not np.array_equal(points[nodes], cut["points"])
            or not np.array_equal(cells[ids], nodes[conn])
        ):
            raise ValueError("compact design does not match the original mesh")
        kept = np.zeros(n, dtype=bool)
        kept[ids] = True
        if np.any(protected & ~kept):
            raise ValueError("cut lost protected cells")
        surface = inspect(cells[ids])
        recorded = summary.get("binary_surface", {}).get("after")
        if recorded is not None and recorded != surface:
            raise ValueError("cut boundary differs from the design report")
        item.update(
            binaryThreshold=summary.get("binary_cutoff"),
            protected=_array(protected, "u"),
            binaryIDs=_array(ids, "u"),
        )
        if "material_ids" in cut:
            laws = cut["material_ids"]
            if laws.shape != ids.shape:
                raise ValueError("cell materials do not match the cut")
            item["cutMaterials"] = laws.tolist()
        change = summary.get("binary_change_from_seed")
        if change is not None:
            added = _ids(change["added_cell_ids"], n, "added cell")
            removed = _ids(change["removed_cell_ids"], n, "removed cell")
            if not kept[added].all() or kept[removed].any() or protected[added].any():
                raise ValueError("saved changes contradict the retained design")
            previous = kept.copy()
            previous[added], previous[removed] = False, True
            item["priorIDs"] = _array(np.flatnonzero(previous), "u")

        def expand(v):
            result = np.zeros((*v.shape[:-1], n), dtype=v.dtype)
            result[..., ids] = v
            return result

        def physical(label, unit, values, aggregate, role):
            item["fields"].append(
                dict(
                    label=label,
                    unit=unit,
                    binary=True,
                    role=role,
                    bounds=[float(aggregate.max()), float(values.max())],
                    values=_array(expand(aggregate)),
                    cases=_array(expand(values)),
                )
            )

        # Legacy cuts saved one stress field. Reconstruct the others only
        # when the actual independent loads and model are available.
        if "energy_density_by_case" in cut or {"loads", "fixed", "material_ids"} <= set(cut.files):
            volume, energy, stress = _design_fields(folder, cut)
            item["recoveredFields"] = "energy_density_by_case" not in cut
            if (
                volume.shape != (len(ids),)
                or (volume <= 0).any()
                or energy.ndim != 2
                or energy.shape[1] != len(ids)
                or stress.shape != energy.shape
                or not len(energy)
                or (energy < 0).any()
                or (stress < 0).any()
                or (
                    "volume" in history
                    and not np.allclose(volume, history["volume"][ids], atol=0, rtol=1e-8)
                )
                or not np.isclose(
                    2 * np.mean(energy @ volume), summary["binary_compliance_J"], atol=0, rtol=1e-6
                )
            ):
                raise ValueError("invalid cut volume or load fields")
            steps = meta.get("steps", [])
            item["loadLabels"] = [
                f"Case {k}" + (f" · step {steps[k]}" if len(steps) == len(energy) else "")
                for k in range(len(energy))
            ]
            item["peakCase"] = _array(expand(stress.argmax(axis=0)), "u")
            physical("Peak von Mises", "Pa", stress, stress.max(axis=0), "stress")
            physical("Strain energy density", "J/m³", energy, energy.mean(axis=0), "density")
            physical(
                "Cell strain energy", "J", energy * volume, energy.mean(axis=0) * volume, "energy"
            )
        elif "peak_von_mises" in cut:
            item["fields"].append(
                dict(
                    label="Saved von Mises stress",
                    unit="Pa",
                    binary=True,
                    values=_array(expand(cut["peak_von_mises"])),
                )
            )
    item["fields"].extend(
        [
            dict(label="Cut geometry", unit="", binary=True, geometry=True),
            dict(label="Material changes", unit="", changes=True),
        ]
    )
    item["facts"] = [
        ["Design volume", f"{100 * summary['volume_fraction']:.1f}%"],
        ["Cut volume", f"{100 * summary['binary_volume_fraction']:.1f}%"],
        ["Cut mass", f"{summary['binary_mass_kg']:.4g} kg"],
        ["Cut compliance", f"{summary['binary_compliance_J']:.4g} J"],
        ["Kept cells", f"{summary['binary_cells']:,}"],
        ["Cut boundary", "Manifold" if surface["manifold"] else "Non-manifold"],
    ]
    if not surface["manifold"]:
        item["facts"].append(
            [
                "Singular edges / vertices",
                f"{len(surface['bad_edges'])} / {len(surface['split_vertices'])}",
            ]
        )
    series = item["series"][0]
    series["time"].append(len(density) - 1)
    series["y"].append(summary["final_compliance_J"])
    return np.arange(len(density))


def _vortex(item, folder, meta, summary, fields):
    """A moving lifting sheet. Keep the original four corners and signed panel fields."""
    points, cells = fields["points"], fields["cells"]
    u, times = fields["u"], fields["time_s"] * 1000.0
    lift, gamma = fields["lift_Pa"], fields["circulation_m2_s"]
    nc, ns = meta["chord_panels"], meta["span_panels"]
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or cells.shape != (nc * ns, 4)
        or not len(cells)
        or cells.dtype.kind not in "iu"
        or cells.min() < 0
        or cells.max() >= len(points)
        or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0)
    ):
        raise ValueError("vortex panels need four distinct corner IDs each")
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or u.shape != (len(times), len(points), 3)
        or lift.shape != (len(times), len(cells))
        or gamma.shape != lift.shape
    ):
        raise ValueError("vortex snapshot times, motion and panel values must agree")
    z = np.stack([d[cells, 2].mean(axis=1) for d in u]) * 1000
    variables = [
        ("Lift pressure difference", "Pa", lift),
        ("Bound circulation", "m²/s", gamma),
        ("Vertical displacement", "mm", z),
    ]
    facts = [
        ["Flow speed", f"{meta['speed_m_s']:g} m/s"],
        ["Chord", f"{meta['chord_m']:g} m"],
        ["Span shown", f"{meta['span_m']:g} m"],
        ["Wake length", f"{meta['wake_chords']:g} chords"],
    ]
    neutral, pole = summary.get("neutral"), summary.get("pole")
    if neutral:
        facts.extend(
            [
                ["Neutral speed", f"{neutral['speed_m_s']:.5g} m/s"],
                ["Neutral frequency", f"{neutral['omega_rad_s'] / (2 * np.pi):.5g} Hz"],
            ]
        )
    if pole:
        facts.extend(
            [
                ["Pole frequency", f"{pole['omega_rad_s'] / (2 * np.pi):.5g} Hz"],
                ["Pole growth rate", f"{pole['growth_per_s']:+.4g} s⁻¹"],
            ]
        )
    condition = "Thin lifting surface · attached flow"
    if neutral and summary.get("decay_to_growth_below_divergence") is False:
        condition += ". A change from decay to growth below divergence was not confirmed."
    item.update(
        points=_array(points),
        cells=_array(cells, "u"),
        u=_array(u),
        times=times.tolist(),
        peakMovement=float(np.linalg.norm(u, axis=-1).max()),
        description=f"{meta['geometry']} · {nc} × {ns} panels · "
        + ("mirrored root" if meta["mirror_root"] else "no mirror"),
        condition=condition,
        facts=facts,
        series=_history(folder / "history.csv", "vortex", times),
        fields=[
            dict(label=name, unit=unit, values=_array(values), diverging=True)
            for name, unit, values in variables
        ],
    )
    return item


def _flexible_surface(item, cfg, meta, summary, fields):
    """True-scale cross-section and panel/segment fields for the free plates."""
    sheet = cfg["kind"] in ("square-flag", "plunge")
    points, u = fields["points"], fields["u"]
    grid = meta["astra"]
    times = fields["step"] * grid["dt"]
    cells = fields["faces" if sheet else "cells"]
    if (
        len(times) == 0
        or np.any(np.diff(times) <= 0)
        or u.shape != (len(times), len(points), 3)
        or cells.ndim != 2
        or cells.shape[1] != (4 if sheet else 8)
        or not np.issubdtype(cells.dtype, np.integer)
        or np.min(cells) < 0
        or np.max(cells) >= len(points)
    ):
        raise ValueError("invalid plate geometry or frame layout")
    item.update(
        points=_array(points),
        cells=_array(cells, "u"),
        u=_array(u),
        times=times.tolist(),
        timeUnit="s",
        peakMovement=float(np.linalg.norm(u, axis=-1).max()),
    )
    flow = dict(
        origin=grid["origin"],
        dx=grid["dx"],
        fields=[],
        y=0 if sheet else meta["flow_slice_y_m"],
        span=1 if sheet else meta["width_m"],
        chord=1 if sheet else meta["width_m"],
        lengthLabel="L" if sheet else "b",
        openContour=sheet,
    )
    item["flow"] = flow

    def frame(label, unit, values, signed=False, fluid=False):
        row = dict(label=label, unit=unit, values=_array(values), diverging=signed)
        if fluid:
            if values.shape != (len(times), *grid["shape"][::2]):
                raise ValueError("inconsistent plate flow slice")
            row["limit"] = float(np.quantile(abs(values), 0.995))
            flow["fields"].append(row)
        else:
            if values.shape != (len(times), len(cells)):
                raise ValueError("inconsistent plate structural field")
            item["fields"].append(row)

    def avg(axis):
        return np.stack([d[cells, axis].mean(axis=1) for d in u])

    if cfg["kind"] == "plunge":
        p = meta["specimen"]
        m = len(np.unique(points[:, 1])) - 1
        n = len(cells) // max(1, m)
        if m < 1 or n * m != len(cells) or len(points) != (n + 1) * (m + 1):
            raise ValueError("plunge markers must form a rectangular grid")
        ids = np.arange(len(points)).reshape(n + 1, m + 1)
        lines = ids[:, [m // 2, (m + 1) // 2]].T
        if not np.allclose(points[lines, 1].mean(axis=0), p["span_m"] / 2):
            raise ValueError("plunge section is off midspan")
        flow.update(
            y=p["span_m"] / 2,
            span=p["span_m"],
            chord=p["chord_m"],
            lengthLabel="c",
            section=lines.tolist(),
            blend=0.5,
        )
        rigid = not meta["modes"]
        pulse = cfg.get("condition", "pulse") == "pulse"
        item.update(
            description=f"Prescribed root · {n} × {m} surface panels",
            condition="Pulse in still water"
            if pulse
            else f"Driven plunge · Re {meta['reference_Re']:g}",
            facts=[
                ["Response", "Rigid" if rigid else f"{meta['modes']} plate modes"],
                ["Incidence", f"{p['angle_deg']:.2f}°"],
                ["Peak relative tip", f"{1e3 * summary['peak_abs_relative_tip_m']:.3g} mm"],
                ["RMS slip", f"{1e3 * summary['rms_slip_m_s']:.3g} mm/s"],
            ],
        )
        root_z = u[:, ids[0, 0], 2]
        frame("Displacement relative to root", "mm", 1e3 * (avg(2) - root_z[:, None]), True)
        frame("Absolute displacement in z", "mm", 1e3 * avg(2), True)
        frame("Elastic energy", "J", fields["elastic_J"])
        force = fields["force"]
        frame("Mean vertical nodal force", "N", force[:, cells, 2].mean(axis=2), True)
        frame("Spanwise vorticity", "s⁻¹", fields["vorticity_y"], True, True)
        frame("Gauge pressure", "Pa", fields["pressure"], True, True)
        frame("Vertical velocity", "m/s", fields["velocity"][..., 2], True, True)
        frame("Subgrid viscosity", "m²/s", fields["nu_sgs"], False, True)
    elif sheet:
        n = cfg["plate_cells"]
        if len(cells) != n**2 or len(points) != (n + 1) ** 2:
            raise ValueError("sheet must match its square grid")
        line = np.arange(len(points)).reshape(n + 1, n + 1)[:, n // 2].tolist()
        flow.update(section=[line, line], blend=0.0)
        result = summary["measurement"]
        item.update(
            description=f"Pinned leading edge · {n} × {n} quadrilateral panels",
            condition="Thin elastic plate · Re 200",
            facts=[
                ["Fluid cells per length", str(cfg["cells_per_length"])],
                ["Largest edge turn", f"{summary['max_edge_turn_deg']:.2f}°"],
                ["Complete cycles", str(result["complete_cycles"])],
                ["Cycle comparison", "Passed" if result["passed"] else "Unmet"],
            ],
        )
        frame("Vertical displacement", "m", avg(2), True)
        frame("Streamwise displacement", "m", avg(0), True)
        frame("Bending energy", "J", fields["bending_J"])
        if "turn_correction_J" in fields:
            frame("Finite turn contribution", "J", fields["turn_correction_J"])
        frame("Membrane energy", "J", fields["membrane_J"])
        s = fields["stress_Pa"]
        sx, sy, t = np.moveaxis(s, -1, 0)
        vm = np.sqrt(sx**2 - sx * sy + sy**2 + 3 * t**2)
        frame("Larger face von Mises stress", "Pa", vm.max(axis=-1))
        frame("Spanwise vorticity", "s⁻¹", fields["vorticity_y"], True, True)
        frame("Gauge pressure", "Pa", fields["pressure"], True, True)
    else:
        n = meta["segments"]
        if len(cells) != n or len(points) != 4 * (n + 1):
            raise ValueError("blade must match its section grid")
        ids = np.arange(len(points)).reshape(2, 2, n + 1)
        contour = [np.r_[ids[0, j], ids[1, j, ::-1]].tolist() for j in range(2)]
        flow.update(section=contour, blend=0.5 + flow["y"] / flow["span"])
        item.update(
            neighbor=_array(_adjacency(cells), "i"),
            description=f"Planar bending · {n} segments · {meta['order']} angle coordinates",
            condition="Clamped blade · " + meta["bending"] + " stiffness",
            facts=[
                ["Reynolds number", f"{cfg['reynolds']:g}"],
                ["Fluid cells per width", str(cfg["cells_per_width"])],
                ["Dry mass", f"{meta['dry_mass_kg'] * 1000:.4g} g"],
                ["Geometry retries", str(summary.get("retried_steps", 0))],
            ],
        )
        frame("Streamwise displacement", "mm", avg(0) * 1000, True)
        frame("Vertical displacement", "mm", avg(2) * 1000, True)
        frame("Bending energy", "J", fields["elastic_J"])
        k = fields["curvature_per_m"]
        frame("Mean end curvature", "1/m", 0.5 * (k[:, 1:] + k[:, :-1]), True)
        mask = fields["solid_mask"]
        frame(
            "Speed",
            "m/s",
            np.where(mask, 0, np.linalg.norm(fields["velocity_m_s"], axis=-1)),
            False,
            True,
        )
        frame("Gauge pressure", "Pa", np.where(mask, 0, fields["pressure_Pa"]), True, True)
    return item


def _section_fields(item, cfg, meta, archive):
    from .sections import display_fields

    a = display_fields(cfg, meta, archive)
    item["sections"] = dict(
        station=_array(a["station"], "u"),
        layer=_array(a["layer"], "u"),
        y=a["station_mm"].tolist(),
        layers=int(a["layers"]),
    )
    for i, (label, unit) in enumerate(
        [
            ("Bending contribution Mₓ", "mN·m"),
            ("Torsion contribution Mᵧ", "mN·m"),
            ("Vertical shear contribution Fz", "mN"),
        ]
    ):
        item["fields"].append(
            dict(
                label=label,
                unit=unit,
                values=_array(a["raw"][:, :, i]),
                diverging=True,
                section=dict(
                    totals=_array(a["total"][:, :, i]),
                    layers=_array(a["grouped"][:, :, :, i]),
                ),
            )
        )


def _critical_state(item, folder, cfg, meta, summary, archive, section_forces):
    """Show the simultaneous structural solution, including a peak between stored frames."""
    from .envelope import load_envelope

    report = summary["envelope"]
    env = load_envelope(folder, archive, report)
    step = report["stress_step"]
    time_ms = 1e3 * step * meta["lattice_dt_s"]
    u, force = env["critical_u"], env["critical_force"]
    cells = archive["cells"]
    peak = env["critical_peak_von_mises"]
    density = env["critical_energy_density"]
    if (
        u.shape != archive["points"].shape
        or force.shape != u.shape
        or peak.shape != (len(cells),)
        or density.shape != peak.shape
        or not np.isfinite([u, force]).all()
        or not np.isfinite([peak, density]).all()
        or peak.min() < 0
        or density.min() < 0
        or np.any(peak > env["max_stress_Pa"])
        or np.any(density > env["max_density_J_m3"])
        or peak[int(env["critical_cell"])] != report["peak_stress_Pa"]
    ):
        raise ValueError("inconsistent structural peak state")
    series = _history(folder / "history.csv", "wing", frame_times=[time_ms])
    series.sort(key=lambda s: s["title"] != "Peak stress at each step")
    if not series or series[0]["title"] != "Peak stress at each step":
        raise ValueError("missing peak stress history")
    for s in series:
        i = int(np.argmin(abs(np.asarray(s["time"]) - time_ms)))
        if not np.isclose(s["time"][i], time_ms, rtol=1e-12, atol=1e-13):
            raise ValueError("peak time missing from history")
        if s is series[0] and (
            max(s["y"]) != s["y"][i]
            or not np.isclose(s["y"][i] * 1000, peak.max(), rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("peak stress and history disagree")
    item.update(
        title="Wing at peak stress",
        peakState=report,
        times=[time_ms],
        series=series,
        u=_array(u[None]),
        peakMovement=float(np.linalg.norm(u, axis=-1).max()),
        originalCells=_array(_ids(archive["cell_ids"], 2**32, "cell"), "u"),
        cellMaterials=archive["material_ids"].tolist(),
        facts=[
            ["Time", f"{time_ms:.5g} ms"],
            ["Peak von Mises", f"{1e-3 * peak.max():.5g} kPa"],
            ["Original cell", str(report["stress_cell_id"])],
            ["Gauss point", str(report["stress_gauss"])],
            ["Physical step", f"{step:,}"],
            ["Structural mass", f"{1e3 * meta['structural_mass_kg']:.5g} g"],
        ],
    )
    for label, unit, values in [
        ("Peak von Mises", "Pa", peak),
        ("Strain energy density", "J/m³", density),
        ("Displacement magnitude", "m", np.linalg.norm(u[cells].mean(axis=1), axis=1)),
        ("Mean nodal force magnitude", "N", np.linalg.norm(force[cells], axis=2).mean(axis=1)),
        ("Mean vertical nodal force", "N", force[cells, 2].mean(axis=1)),
        ("Peak stress over all steps", "Pa", env["max_stress_Pa"]),
        ("Mean energy density over all steps", "J/m³", env["mean_density_J_m3"]),
        ("Step of cell peak", "step", env["step_at_max"]),
    ]:
        item["fields"].append(
            dict(
                label=label,
                unit=unit,
                values=_array(values[None]),
                diverging=label == "Mean vertical nodal force",
            )
        )
    if section_forces and cfg.get("mount") is None and cfg.get("mechanics", "linear") == "linear":
        state = ChainMap({"step": [step], "u": u[None]}, archive)
        _section_fields(item, cfg, meta, state)
    return item


def model(folder, *, section_forces=False, at_peak=False):
    folder = Path(folder)
    status = _read(folder, "status.json")
    if status["status"] != "complete":
        raise ValueError(f"{folder} has no completed result")
    cfg = _read(folder, "case.json")
    meta = _read(folder, "metadata.json")
    summary = _read(folder, "summary.json")
    kind = cfg["kind"]
    if at_peak and (kind != "wing" or not cfg.get("track_extrema") or "envelope" not in summary):
        raise ValueError("--at-peak requires a wing run with track_extrema enabled")
    title = {
        "solid": "Static structure",
        "flag": "Steady channel beam",
        "flag-dynamic": "Oscillating channel beam",
        "wing": "Flexible wing",
        "beam-wing": "Bending and twisting wing",
        "vortex": "Linear vortex lattice",
        "blade": "Blade in crossflow",
        "square-flag": "Square flag in uniform flow",
        "plunge": "Plunging wing in water",
        "tube": "Fluid-loaded sleeve",
        "rigid-wing": "Fixed wing",
        "pitch": "Pitching wing",
        "hydrofoil": "Elastic hydrofoil",
        "sandwich": "Two-fluid shear transmission",
        "crossflow": "Crossflow around a liquid-filled tube",
        "sleeve-design": "Sleeve interior",
        "bracket": "Cantilever design",
        "solid-design": "Structural design",
        "wing-design": "Wing interior",
    }
    if kind not in title:
        raise ValueError(f"no 3-D fields for {kind}")
    if kind == "pitch":
        title[kind] = {"forced": "Driven pitch", "free": "Free pitch", "fixed": "Fixed pitch"}[
            cfg["pitch"]["mode"]
        ]
    if kind == "wing" and cfg.get("mount"):
        title[kind] = "Spring-mounted wing" if cfg["modes"] else "Rigid pitch and plunge"
    elif kind == "wing" and cfg.get("mechanics") == "finite":
        title[kind] = "Wing with finite strain"
    elif kind == "wing" and cfg.get("pockets"):
        title[kind] = "Wing with sealed chambers"
    elif kind == "wing" and "design_sha256" in meta:
        title[kind] = "Wing with a cut interior"
    elif kind == "wing" and isinstance(cfg.get("material"), list):
        title[kind] = "Layered wing"
    elif kind == "rigid-wing" and cfg.get("periodic_span"):
        title[kind] = "Periodic airfoil section"
    design = kind in {"bracket", "solid-design", "sleeve-design", "wing-design"}
    material = {} if kind == "vortex" else meta.get("material") or meta.get("materials", [{}])[0]
    item = dict(
        title=title[kind],
        name=folder.name,
        kind=kind,
        design=design,
        material=material.get("name", ""),
        condition=material.get("condition", ""),
        series=[]
        if at_peak or kind in ("vortex", "beam-wing")
        else _history(folder / "history.csv", kind),
        facts=[],
        fields=[],
        timeUnit="update" if design else "ms",
    )
    filename = "evolution.npz" if design else "fields.npz"
    with np.load(folder / filename, allow_pickle=False) as a:
        if kind in ("square-flag", "blade", "plunge"):
            return _flexible_surface(item, cfg, meta, summary, a)
        if kind == "vortex":
            return _vortex(item, folder, meta, summary, a)
        points, cells = a["points"], a["cells"]
        item.update(
            points=_array(points), cells=_array(cells, "u"), neighbor=_array(_adjacency(cells), "i")
        )
        if at_peak:
            return _critical_state(item, folder, cfg, meta, summary, a, section_forces)
        if kind in ("flag", "flag-dynamic"):
            steady = kind == "flag"
            item["condition"] = "Channel benchmark · plane strain"
            u = a["u"][None] if steady else a["u"]
            times = np.asarray([item["series"][0]["time"][-1]]) if steady else a["time_s"]
            item["timeUnit"] = "block" if steady else "s"
            item["u"] = _array(u)
            item["peakMovement"] = float(np.linalg.norm(u, axis=-1).max())
            item["fields"] = [
                dict(
                    label=label,
                    unit="m",
                    values=_array(np.stack([d[cells, axis].mean(axis=1) for d in u])),
                    diverging=True,
                )
                for axis, label in [(2, "Vertical displacement"), (0, "Horizontal displacement")]
            ]
            item["fields"].insert(
                0,
                dict(
                    label="Displacement magnitude",
                    unit="m",
                    values=_array(
                        np.stack([np.linalg.norm(du[cells].mean(axis=1), axis=1) for du in u])
                    ),
                ),
            )
            item["flow"] = _flag_flow(cfg, meta, a)
            item["facts"] = [
                ["Reynolds number", f"{meta['reynolds']:,.0f}"],
                ["Sites per diameter", str(cfg["cells_per_diameter"])],
                ["Beam elements", f"{len(cells):,}"],
                ["Coupling", "Steady blocks" if steady else "Every physical step"],
            ]
            if summary.get("vertical_crossing_frequency_Hz") is not None:
                item["facts"].append(
                    ["Tip frequency", f"{summary['vertical_crossing_frequency_Hz']:.4g} Hz"]
                )
        elif kind in ("rigid-wing", "pitch"):
            times = a["step"] * meta["lattice_dt_s"] * 1.0e3
            item["flow"] = _flow_info(cfg, meta, a)
            values = np.stack([np.linalg.norm(f[cells], axis=2).mean(axis=1) for f in a["force"]])
            item["fields"] = [
                dict(label="Mean nodal force magnitude", unit="N", values=_array(values))
            ]
            item["facts"] = [
                ["Reynolds number", f"{meta['reynolds']:,.0f}"],
                ["Incidence", f"{cfg['alpha_deg']:g}°"],
                ["Fluid sites", f"{np.prod(meta['astra']['shape']):,}"],
                ["Late mean lift coefficient", f"{summary['mean_CL']:.4g}"],
                ["Late mean drag coefficient", f"{summary['mean_CD']:.4g}"],
            ]
            if kind == "pitch":
                item["facts"][1][0] = "Rest angle"
                item["facts"].append(["Peak pitch", f"{summary['peak_pitch_deg']:.3g}°"])
                item["condition"] = "Exact hinge rotation"
                item["u"] = _array(a["u"])
                item["peakMovement"] = float(np.linalg.norm(a["u"], axis=-1).max())
        elif design:
            times = _design_data(item, folder, meta, summary, a)
        else:
            if "material_ids" in a and a["material_ids"].size:
                item["cellMaterials"] = a["material_ids"].tolist()
            if "cell_ids" in a:
                original = _ids(a["cell_ids"], 2**32, "cell")
                if len(original) != len(cells):
                    raise ValueError("missing original cell IDs")
                item["originalCells"] = _array(original, "u")
            u = a["u"]
            times = a["step"].astype(float)
            item["u"] = _array(u)
            item["peakMovement"] = float(np.linalg.norm(u, axis=-1).max())
            item["fields"] = []
            if "peak_von_mises" in a:
                item["fields"].extend(
                    [
                        dict(label="Peak von Mises", unit="Pa", values=_array(a["peak_von_mises"])),
                        dict(
                            label="Strain energy density",
                            unit="J/m³",
                            values=_array(a["energy_density"]),
                        ),
                    ]
                )
                if cfg.get("track_extrema"):
                    from .envelope import load_envelope

                    env = load_envelope(folder, a, summary["envelope"])
                    item["envelope"] = summary["envelope"]
                    for label, key, units in [
                        ("Peak stress over all steps", "max_stress_Pa", "Pa"),
                        ("Mean energy density over all steps", "mean_density_J_m3", "J/m³"),
                        ("Stress at the critical step", "critical_peak_von_mises", "Pa"),
                        ("Step of cell peak", "step_at_max", "step"),
                    ]:
                        item["fields"].append(
                            dict(
                                label=label,
                                unit=units,
                                values=_array(
                                    np.broadcast_to(env[key], (len(a["step"]), len(cells)))
                                ),
                            )
                        )
            else:
                loads = np.stack(
                    [np.linalg.norm(f[cells], axis=2).mean(axis=1) for f in a["force"]]
                )
                item["fields"].append(
                    dict(label="Mean nodal force magnitude", unit="N", values=_array(loads))
                )
            item["fields"] += [
                dict(
                    label="Displacement magnitude",
                    unit="m",
                    values=_array(
                        np.stack([np.linalg.norm(du[cells].mean(axis=1), axis=1) for du in u])
                    ),
                ),
            ]
            if kind == "beam-wing":
                with np.load(folder / "coordinates.npz") as sections:
                    if not np.array_equal(sections["step"], a["step"]):
                        raise ValueError("beam resultants do not match the saved frames")
                    station = sections["y"]
                    middle = points[cells, 1].mean(axis=1)
                    for label, key in (("Bending moment", "bending_Nm"), ("Torque", "torsion_Nm")):
                        values = [np.interp(middle, station, r) for r in sections[key]]
                        item["fields"].append(
                            dict(
                                label=label,
                                unit="N·m",
                                diverging=True,
                                resultant=True,
                                values=_array(values),
                            )
                        )
                    item["fields"] = item["fields"][-2:] + item["fields"][:-2]
            if (
                section_forces
                and kind == "wing"
                and cfg.get("mount") is None
                and cfg.get("mechanics", "linear") == "linear"
            ):
                _section_fields(item, cfg, meta, a)
            if kind == "tube":
                times *= cfg["dt_s"] * 1.0e6
                item.update(pressure=_array(a["pressure"]), timeUnit="µs")
                item["facts"] = [
                    ["Bore radius", f"{1000 * cfg['inner_m']:g} mm"],
                    ["Sleeve thickness", f"{1000 * (cfg['outer_m'] - cfg['inner_m']):g} mm"],
                    ["Fluid regions", "2"],
                    ["Time step", f"{1e6 * cfg['dt_s']:g} µs"],
                ]
            elif kind == "crossflow":
                times *= meta["lattice_dt_s"] * 1.0e3
                item["flow"] = _flow_info(cfg, meta, a)
                item["facts"] = [
                    ["Outer diameter", f"{2000 * cfg['outer_m']:g} mm"],
                    ["Bore diameter", f"{2000 * cfg['inner_m']:g} mm"],
                    ["Gas Reynolds number", f"{meta['reynolds']:,.0f}"],
                    ["Peak bore pressure", f"{summary['peak_bore_pressure_Pa'] * 0.001:.3g} kPa"],
                ]
            elif kind == "sandwich":
                times *= meta["dt_s"] * 1.0e3
                item.update(velocity=_array(a["fluid_velocity"]))
                layer = meta["parameters"]
                item["facts"] = [
                    ["Solid thickness", f"{1000 * layer['thickness_m']:g} mm"],
                    ["Channel depth", f"{1000 * layer['depth_m']:g} mm"],
                    ["Fluid grids", "2"],
                    ["Plate frequency", f"{layer['frequency_Hz']:g} Hz"],
                ]
            elif kind in ("wing", "beam-wing", "hydrofoil"):
                times *= meta["lattice_dt_s"] * 1.0e3
                item["flow"] = _flow_info(cfg, meta, a)
                if cfg.get("pockets"):
                    _chamber_fields(item["flow"], cfg, meta, a, folder)
                item["facts"] = [
                    ["Reynolds number", f"{meta['reynolds']:,.0f}"],
                    ["Incidence", f"{cfg['alpha_deg']:g}°"],
                    ["Fluid sites", f"{np.prod(meta['astra']['shape']):,}"],
                    ["Structural mass", f"{meta['structural_mass_kg'] * 1e3:.3g} g"],
                    _first_frequency(meta),
                    ["Flow speed", f"{cfg['speed_m_s']:g} m/s"]
                    if kind == "hydrofoil"
                    else ["Gust frequency", f"{cfg.get('gust_frequency_Hz', 0.0):g} Hz"],
                ]
            else:
                item["timeUnit"] = "load case"
                item["facts"] = [
                    ["Mass", f"{meta['mass_kg']:.4g} kg"],
                    ["Peak stress", f"{summary['peak_von_mises_Pa'] / 1e6:.3g} MPa"],
                    ["Maximum motion", f"{summary['max_displacement_m'] * 1e3:.3g} mm"],
                ]
        if kind == "beam-wing":
            item["series"] = _history(folder / "history.csv", kind, frame_times=times)
            item["facts"][1] = ["Flow speed", f"{cfg['speed_m_s']:g} m/s"]
            item["facts"].append(
                ["Peak rotation", f"{np.rad2deg(summary['max_rotation_rad']):.3g}°"]
            )
            item["description"] = (
                f"{2 * meta['beam_shapes']} beam coordinates · {len(cells):,} geometric cells"
            )
            item["facts"][3] = ["Structural mass", f"{meta['structural_mass_kg']:.4g} kg"]
            item["beamMotion"] = cfg.get("beam_motion", "linear")
            item["condition"] = (
                "Finite rotation · inextensible axis"
                if item["beamMotion"] == "rotating"
                else "Linear model · check large rotations"
                if summary["max_rotation_rad"] > 0.05
                else "Linear bending and torsion"
            )
        item["times"] = times.tolist()
    return item


def _link_designs(folders, models):
    """Match saved seeds and cut FSI runs by archive digest, never by file order."""
    designs = [i for i, m in enumerate(models) if m["design"]]
    if not designs:
        return
    evolution = {i: sha256(folders[i] / "evolution.npz") for i in designs}
    binary = {i: sha256(folders[i] / "binary.npz") for i in designs}
    groups = {i: {i} for i in designs}
    for j, current in enumerate(models):
        if not current["design"] and current["kind"] != "wing":
            continue
        meta = _read(folders[j], "metadata.json")
        if current["kind"] == "wing":
            candidates = [i for i in designs if binary[i] == meta.get("design_sha256")]
            if len(candidates) != 1:
                continue
            i = candidates[0]
            with (
                np.load(folders[i] / "binary.npz", allow_pickle=False) as cut,
                np.load(folders[j] / "fields.npz", allow_pickle=False) as flow,
            ):
                if not all(
                    np.array_equal(cut[k], flow[k]) for k in ("cells", "cell_ids", "node_ids")
                ):
                    raise ValueError("flow and design use different compact meshes")
                if not np.array_equal(cut["points"], flow["points"]):
                    # A mounted cut may have been rotated from its design
                    # incidence. Check both point clouds analytically.
                    from .wing import WingCase, _cut_at_incidence

                    cfg = _read(folders[j], "case.json")
                    if cfg.pop("kind", None) != "wing":
                        raise ValueError("expected wing to verify different compact meshes")
                    case = WingCase(**cfg)
                    mesh = _cut_at_incidence(case, folders[i], case.structural_geometry, cut)
                    if not np.array_equal(mesh.points, flow["points"]):
                        raise ValueError("flow and design use different compact meshes")
            current["designCase"] = i
            continue
        candidates = [
            i
            for i in designs
            if i != j
            and evolution[i] == meta.get("seed_sha256")
            and binary[i] == meta.get("seed_binary_sha256", binary[i])
        ]
        if len(candidates) != 1:
            continue
        i = candidates[0]
        with (
            np.load(folders[i] / "evolution.npz", allow_pickle=False) as first,
            np.load(folders[j] / "evolution.npz", allow_pickle=False) as last,
        ):
            if not all(
                np.array_equal(first[k], last[k]) for k in ("points", "cells", "protected")
            ) or not np.array_equal(first["density"][-1], last["density"][0]):
                raise ValueError("design and seed use different envelopes or starting fractions")
        with np.load(folders[i] / "binary.npz", allow_pickle=False) as cut:
            prior = _array(np.sort(cut["cell_ids"]), "u")
            if "cutMaterials" in models[i]:
                current["priorMaterials"] = {
                    str(k): m for k, m in zip(cut["cell_ids"], models[i]["cutMaterials"])
                }
        if current.get("priorIDs", prior) != prior:
            raise ValueError("saved changes disagree with the selected seed cut")
        current.update(previousCase=i, priorIDs=prior)
        merged = groups[i] | groups[j]
        for k in merged:
            groups[k] = merged
        for field in models[i]["fields"]:
            if field.get("role") == "energy":
                current["previousEnergy"] = field["values"]
    for i in designs:
        for back, link in (("previousCase", "nextCase"), ("designCase", "flowCase")):
            following = [j for j, m in enumerate(models) if m.get(back) == i]
            if len(following) == 1:
                models[i][link] = following[0]
        # Hold the colour scale fixed across verified generations. A single
        # load and an aggregate each have their own common range.
        if i == min(groups[i]) and len(groups[i]) > 1:
            fields = [f for j in groups[i] for f in models[j]["fields"] if "bounds" in f]
            for role in {f["role"] for f in fields}:
                subset = [f for f in fields if f["role"] == role]
                if len(subset) > 1:
                    bounds = np.max([f["bounds"] for f in subset], axis=0).tolist()
                    for f in subset:
                        f.update(bounds=bounds, shared=True)


def _expand(paths):
    """Expand a completed evolution into its saved physical and design runs."""
    for folder in map(Path, paths):
        if not (folder / "case.json").exists() and (folder / "comparison.json").is_file():
            stages = _read(folder, "comparison.json")
            if (
                not isinstance(stages, list)
                or not stages
                or not all(
                    isinstance(s, dict) and "active_arm" in s and "binary_cells" in s
                    for s in stages
                )
            ):
                raise ValueError("use a completed result or restoration sequence")
            for k in range(1, len(stages) + 1):
                yield folder / f"design-{k}"
            continue
        cfg = _read(folder, "case.json")
        if cfg["kind"] == "wing-reshape":
            if _read(folder, "status.json")["status"] != "complete":
                raise ValueError(f"{folder} has no completed shape sequence")
            if (folder / "flow-000").is_dir():
                yield folder / "flow-000"
            accepted = 0
            for row in _read(folder, "summary.json")["attempts"]:
                if not row["accepted"]:
                    continue
                accepted += 1
                k = row["backtrack"]
                if row["cycle"] != accepted or type(k) is not int or not 0 <= k <= 12:
                    raise ValueError("invalid accepted shape sequence")
                yield folder / f"flow-{accepted:03d}-{k:02d}"
            continue
        if cfg["kind"] != "wing-evolution":
            yield folder
            continue
        if _read(folder, "status.json")["status"] != "complete":
            raise ValueError(f"{folder} has no completed design cycle sequence")
        if (folder / "flow-000").is_dir():
            yield folder / "flow-000"
        for i in range(1, cfg["cycles"] + 1):
            yield folder / f"design-{i:03d}"
            yield folder / f"flow-{i:03d}"


def write_viewer(runs, dest, *, section_forces=False, at_peak=False):
    """Embed trusted numerical outputs as data. Do not interpolate HTML from filenames."""
    folders = list(_expand(runs))
    models = [model(folder, section_forces=section_forces, at_peak=at_peak) for folder in folders]
    if section_forces and not any("sections" in m for m in models):
        raise ValueError("include at least one clamped linear elastic wing for --section-forces")
    _link_designs(folders, models)
    write_models(models, dest)


def write_models(models, dest):
    """Render precomputed display records using only the installed scripts and styles."""
    payload = {"models": models, "sides": list(SIDES.values())}
    if not payload["models"]:
        raise ValueError("provide one or more completed runs")
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    script = Path(__file__).with_name("viewer.js").read_text(encoding="utf-8")
    page = template.replace("__TERRA_SCRIPT__", script).replace("__TERRA_PAYLOAD__", raw)
    with Path(dest).open("x", encoding="utf-8") as f:
        f.write(page)
