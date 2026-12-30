"""Salmon & Chatellier (2022) hydrofoil, in SI. See docs/hydrofoil.md.

The fluid sees a mirrored pair. The solid, its loads and the displacement
gauges refer to one specimen. In Terra axes x is downstream, y is spanwise
and z is up. Physical times in history.csv start at release.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix

from .coupling import Controls, Coupled, Region
from .interface import FlowAdapter
from .materials import Material
from .mesh import chord_stations, wing
from .output import save_json, sha256, write_vtu
from .profile import ProfileSkin, wall_archive
from .sharp import Skin, score_wall, wall_diagnostics
from .solid import Newmark, Solid
from .wing import _astra_sources, astra_module, wetted_surface

MATERIAL = Material.isotropic(3.5e9, 0.3, 2170, name="Hydrofoil, Salmon & Chatellier 2022")
DRY_HZ = {"normal": 100.0, "torsion": 440.0, "chordwise": 570.0}
STILL_HZ = 60.0
INITIAL_M = 20e-6
G = 9.80665
_REFLECT = np.array([1.0, -1.0, 1.0])
_REFLECT_Z = np.array([1.0, 1.0, -1.0])


@dataclass(frozen=True)
class Hydrofoil:
    """One fixed specimen with resolution, flow and control variants."""

    shape: tuple
    chord_m: float
    span_m: float
    alpha_deg: float
    profile: str
    modes: int
    rho_kg_m3: float
    nu_m2_s: float
    speed_m_s: float
    cells_per_chord: int
    dt_s: float
    wall: str
    net_weight: bool
    rigid_steps: int
    ramp_steps: int
    steps: int
    paired_rigid: bool
    snapshots: int
    threads: int
    controls: dict
    confinement: str = "periodic-z"
    skin_panels: int = 0
    offset_dx: float = 0.0

    def __post_init__(self):
        if (self.chord_m, self.span_m, self.alpha_deg) != (0.08, 0.14, 15):
            raise ValueError(
                "the benchmark uses an 80 mm chord, 140 mm straight span and 15 degrees"
            )
        if len(self.shape) != 3 or any(
            type(n) is not int or n < m for n, m in zip(self.shape, (8, 4, 2))
        ):
            raise ValueError("need at least 8 chord, 4 span and 2 thickness cells")
        if self.profile not in ("tutorial", "nominal") or self.wall not in ("sharp", "diffuse"):
            raise ValueError("choose tutorial or nominal profile and sharp or diffuse wall")
        if self.confinement not in ("periodic-z", "mirror-z", "still-open", "still-channel"):
            raise ValueError("invalid tunnel confinement")
        if self.confinement.startswith("still-") and self.speed_m_s:
            raise ValueError("matched outlet and channel controls require still water")
        if type(self.skin_panels) is not int or (
            self.skin_panels and (self.wall != "sharp" or self.skin_panels < self.shape[0])
        ):
            raise ValueError("skin_panels requires a sharp wall and at least the solid chord count")
        if (
            type(self.offset_dx) not in (int, float)
            or not abs(self.offset_dx) <= 0.5
            or (self.offset_dx and self.confinement != "periodic-z")
        ):
            raise ValueError("vertical grid offset must be within half a cell in periodic z")
        counts = (self.modes, self.cells_per_chord, self.snapshots, self.steps, self.threads)
        if (
            any(type(i) is not int or i < 1 for i in counts)
            or any(type(i) is not int or i < 0 for i in (self.rigid_steps, self.ramp_steps))
            or self.threads > 96
            or self.cells_per_chord % 8
            or self.ramp_steps > self.rigid_steps
            or self.snapshots > self.steps
        ):
            raise ValueError("invalid run lengths or grid, use multiples of eight cells per chord")
        if (
            (self.rho_kg_m3, self.nu_m2_s) != (1000, 1e-6)
            or self.speed_m_s not in (0, 1)
            or not 0 < self.dt_s <= self.dx * 0.1
            or type(self.net_weight) is not bool
            or type(self.paired_rigid) is not bool
        ):
            raise ValueError("check water properties, inflow, time step and control flags")
        if self.speed_m_s == 0:
            if self.rigid_steps or self.net_weight or self.paired_rigid:
                raise ValueError("still water requires no spin-up, paired flow or net weight")
        elif not self.rigid_steps:
            raise ValueError("release in moving water requires a rigid precursor")
        Controls(**self.controls)

    @property
    def dx(self):
        return self.chord_m / self.cells_per_chord

    @property
    def reference_force(self):
        # Keep the same reference speed, 1 m/s, including in still water.
        return 0.5 * self.rho_kg_m3 * self.chord_m * self.span_m

    @property
    def flow_options(self):
        h = self.dx
        width = round(0.23 / h)
        boundary = {"still-open": "open", "still-channel": "channel"}.get(
            self.confinement, "radiation"
        )
        return dict(
            shape=(
                1 + round(0.60 / h),
                2 * width,
                (2 if self.confinement == "mirror-z" else 1) * width,
            ),
            origin=(-0.12, -0.23 + h / 2, -0.115 + h / 2 + self.offset_dx * h),
            velocity=(self.speed_m_s, 0.0, 0.0),
            dx=h,
            dt=self.dt_s,
            rho=self.rho_kg_m3,
            nu=self.nu_m2_s,
            cs=0.16,
            collision="recursive",
            boundary=boundary,
            ib_iterations=4,
            ramp_steps=self.ramp_steps,
            threads=self.threads,
        )


def _section(c):
    """Nondimensional chord stations and half thickness. Use the author's
    published geometric parameters for the round tail, including its finite
    last panel. Formulas are evaluated analytically, without meshing files.
    """
    nc = c.shape[0]
    if c.profile == "nominal":
        from .mesh import naca0012

        x = chord_stations(nc)
        return x, 1.25 * naca0012(x)
    # Finite-trailing-edge NACA 0015 to x/c = 0.89. Avoid a zero-area nose.
    arc = max(2, nc // 8)
    a = np.linspace(0, np.pi / 2, nc - arc + 1)
    x = 0.0001 + (0.89 - 0.0001) * (1 - np.cos(a))
    b = 0.75 * (0.2969 * np.sqrt(x) + x * (-0.1260 + x * (-0.3516 + x * (0.2843 - 0.1015 * x))))
    theta = np.linspace(0, 20 * np.pi / 41, arc + 1)[1:]
    return np.r_[x, x[-1] + b[-1] * np.sin(theta)], np.r_[b, b[-1] * np.cos(theta)]


def specimen(c, *, rounded=True):
    """Map a wing's Hex8 connectivity onto the reconstructed hydrofoil.

    Distribute the span extension smoothly through the volume. Upper and
    lower surfaces keep the straight span. Only the end face rounds over.
    """
    mesh = wing(c.chord_m, c.span_m, c.alpha_deg, c.shape, thickness_ratio=0.15)
    x, b = _section(c)
    pivot = 0.25 * x[-1] if c.profile == "tutorial" else 0.25
    a = np.deg2rad(c.alpha_deg)
    i, j, k = np.indices(mesh.indices.shape)
    s = j / c.shape[1]
    t = np.pi * k / c.shape[2]
    z = -b[i] * np.cos(t)
    xyz = mesh.points.copy()
    xyz[mesh.indices, 0] = c.chord_m * (pivot + np.cos(a) * (x[i] - pivot) + np.sin(a) * z)
    xyz[mesh.indices, 1] = c.span_m * s
    xyz[mesh.indices, 2] = c.chord_m * (-np.sin(a) * (x[i] - pivot) + np.cos(a) * z)
    if rounded:
        xyz[mesh.indices, 1] += c.chord_m * s**6 * b[i] * np.sin(t)
    return replace(mesh, points=xyz)


def dry_solid(mesh):
    return Solid(mesh.points, mesh.cells, MATERIAL, mesh.nodes("root"), enhanced=True)


def submerged_weight(solid, water_density):
    """Nodal gravity minus hydrostatic buoyancy on the dry physical solid."""
    gravity = np.zeros_like(solid.points)
    gravity[:, 2] = -G * (1.0 - water_density / MATERIAL.density)
    return (solid.M @ gravity.ravel()).reshape(-1, 3)


class Gauges:
    """Sample material locations on the upper and lower straight-span rims."""

    def __init__(self, c, mesh):
        self.x = _section(c)[0] * c.chord_m
        self.ids = mesh.indices[:, :, [0, -1]]
        a = np.deg2rad(c.alpha_deg)
        self.normal = np.array([np.sin(a), 0, np.cos(a)])
        self.chord = np.array([np.cos(a), 0, -np.sin(a)])
        self.quarter = 0.25 * (self.x[-1] if c.profile == "tutorial" else c.chord_m)

    def displacement(self, u):
        fore, aft = u[self.ids[[0, -1], -1]].mean(axis=1)
        twist = (fore - aft) @ self.normal / np.ptp(self.x)
        return dict(
            tip_x_m=fore[0],
            tip_z_m=fore[2],
            trailing_z_m=aft[2],
            twist_deg=np.rad2deg(twist),
        )

    def profile(self, u):
        i = np.searchsorted(self.x, self.quarter)
        blend = (self.quarter - self.x[i - 1]) / (self.x[i] - self.x[i - 1])
        a, b = u[self.ids[i - 1 : i + 1], 2].mean(axis=2)
        return (1 - blend) * a + blend * b

    def character(self, u):
        """Identify a mode from motion, without using its eigenvalue.

        Split displacement along the chord at each span station into normal
        translation, chordwise translation and variation of normal motion.
        Exclude higher bending harmonics by interior sign changes.
        """
        d = u[self.ids].mean(axis=2)
        w = np.diff(self.x) / (2 * np.ptp(self.x))
        weight = np.r_[0, w] + np.r_[w, 0]
        z, x = d @ self.normal, d @ self.chord
        normal, edge = weight @ z, weight @ x
        twist = z[-1] - z[0]
        scores = dict(
            normal=np.linalg.norm(normal),
            chordwise=np.linalg.norm(edge),
            torsion=np.sqrt(weight @ np.sum((z - normal) ** 2, axis=1)),
            spanwise=np.linalg.norm(weight @ d[:, :, 1]),
        )
        label = max(scores, key=scores.get)
        series = dict(normal=normal, chordwise=edge, torsion=twist, spanwise=weight @ d[:, :, 1])[
            label
        ]
        signs = np.sign(series[abs(series) > 0.05 * np.max(abs(series))])
        return dict(
            character=label,
            interior_nodes=int(np.count_nonzero(np.diff(signs))),
            rms_fractions={key: float(q / sum(scores.values())) for key, q in scores.items()},
        )


def _wetted(mesh):
    return replace(mesh, patches={k: v for k, v in mesh.patches.items() if k != "root"})


class HydroSkin(ProfileSkin):
    """Separate fluid tessellation of the same rounded section and tip.

    Keep every straight span station. Interpolate on the adjacent chord and
    polar-angle stations, then reproduce both curved coordinates exactly by
    adding couples of opposite weights on the structural boundary. This gives
    an affine-exact motion map and its work-conjugate transpose even where
    the rounded tip extends beyond the corners of a planar structural face.
    """

    def __init__(self, c, mesh):
        nc, ns, nt = mesh.shape
        self.tip_panels = max(16, nt)
        fine = replace(c, shape=(c.skin_panels, ns, self.tip_panels), skin_panels=0)
        grid = _wetted(specimen(fine))
        skin = Skin(grid)
        self.points = mesh.points
        self.faces = np.vstack(list(mesh.patches.values()))
        self.count = skin.count
        self.triangles = skin.triangles
        i, j, k = np.unravel_index(skin.ids, grid.indices.shape)
        x, b = _section(c)
        station = _section(fine)[0][i]
        left = np.clip(np.searchsorted(x, station) - 1, 0, nc - 1)
        u = (station - x[left]) / (x[left + 1] - x[left])
        polar = k * nt / self.tip_panels
        low = np.minimum(polar.astype(int), nt - 1)
        v = polar - low
        rows = np.arange(self.count)

        def matrix(entries):
            columns, weights = zip(*entries)
            return csr_matrix(
                (np.concatenate(weights), (np.tile(rows, len(columns)), np.concatenate(columns))),
                shape=(self.count, len(self.points)),
            )

        chords = [(left, 1 - u), (left + 1, u)]
        base = matrix(
            [
                (mesh.indices[a, j, d], f * g)
                for a, f in chords
                for d, g in [(low, 1 - v), (low + 1, v)]
            ]
        )
        error = skin.reference - base @ self.points
        angle = np.deg2rad(c.alpha_deg)
        height = c.chord_m * b
        # Height pairs at either chord station change only the local normal
        # coordinate. Span pairs at the upper and lower faces change only y.
        normal = error @ np.array([np.sin(angle), 0, np.cos(angle)])
        size = normal / (2 * (height[left] ** 2 + height[left + 1] ** 2))
        span = 0.5 * error[:, 1] * ns / c.span_m
        prev = np.maximum(j - 1, 0)
        correction = []
        for a, f in chords:
            for d, sign in [(0, -1), (nt, 1)]:
                correction.extend(
                    [
                        (mesh.indices[a, j, d], sign * height[a] * size + f * span),
                        (mesh.indices[a, prev, d], -f * span),
                    ]
                )
        self.H = base + matrix(correction)
        self.H.eliminate_zeros()
        self.reference = self.H @ self.points
        if not np.allclose(self.reference, skin.reference, rtol=0, atol=1e-13) or not np.allclose(
            self.H @ np.ones(len(self.points)), 1.0, rtol=0, atol=1e-13
        ):
            raise ValueError("refined hydrofoil skin failed affine reproduction")
        self.area, self.normal = self._geometry(self.reference)


def surface(c, mesh):
    wetted = _wetted(mesh)
    if c.skin_panels:
        return HydroSkin(c, wetted)
    return Skin(wetted) if c.wall == "sharp" else wetted_surface(wetted, c.dx)


class MirrorBoundary(FlowAdapter):
    """Weld the clamp and fold reflected loads by the transpose per specimen.

    An optional second reflection about z=0.115 duplicates the whole y pair.
    Positions require an affine offset. Vector fields use the linear part.
    """

    def __init__(self, flow, skin, position, *, mirror_z=False):
        self.flow = flow
        self.count = skin.count
        self.mirror_z = mirror_z
        self.specimens = 4 if mirror_z else 2
        self.free = np.flatnonzero(skin.reference[:, 1] > 0)
        self.sharp = isinstance(skin, Skin)
        if self.sharp:
            opposite = np.arange(self.count)
            opposite[self.free] = self.count + np.arange(len(self.free))
            self.triangles = np.vstack([skin.triangles, opposite[skin.triangles[:, ::-1]]])
            if self.mirror_z:
                offset = self.count + len(self.free)
                self.triangles = np.vstack([self.triangles, self.triangles[:, ::-1] + offset])
            if flow.step == 0:
                flow.set_surface(self.positions(position), self.triangles)

    @property
    def dt(self):
        return self.flow.dt

    @property
    def step(self):
        return self.flow.step

    def reflect(self, vector):
        pair = np.vstack([vector, vector[self.free] * _REFLECT])
        return np.vstack([pair, pair * _REFLECT_Z]) if self.mirror_z else pair

    def positions(self, points):
        x = self.reflect(points)
        if self.mirror_z:
            x[len(x) // 2 :, 2] += 0.23
        return x

    def fold(self, vector):
        if self.mirror_z:
            bottom, top = np.split(vector, 2)
            vector = 0.5 * (bottom + top * _REFLECT_Z)
        result = vector[: self.count].copy()
        result[self.free] += vector[self.count :] * _REFLECT
        return 0.5 * result

    def trial(self, positions, velocities, areas):
        x, v = self.positions(positions), self.reflect(velocities)
        if self.sharp:
            load = self.flow.trial_surface(x, v)
        else:
            pair = np.r_[areas, areas[self.free]]
            load = self.flow.trial(x, v, np.tile(pair, 2) if self.mirror_z else pair)
        return self.fold(load)

    def commit(self):
        self.flow.commit()

    def rollback(self):
        self.flow.rollback()


def _probes(c):
    """Nearest midspan sites. Place the two pressure taps clear of the body."""
    xz = np.array([[-0.5, 0], [1.5, 0], [0.25, 0.25], [0.25, -0.25], [-1.5, 0], [5.5, 0]])
    points = np.insert(c.chord_m * xz, 1, 0.5 * c.span_m, axis=1)
    return np.rint((points - c.flow_options["origin"]) / c.dx).astype(int)


def _observations(flow, probes):
    sample = flow.probes(probes)
    p = sample["pressure"]
    return dict(
        upstream_z_m_s=sample["velocity"][0, 2],
        wake_z_m_s=sample["velocity"][1, 2],
        upper_p_Pa=p[2],
        lower_p_Pa=p[3],
        inlet_p_Pa=p[4],
        downstream_p_Pa=p[5],
    )


def _loads(c, totals):
    return dict(
        lift_N=totals[2],
        drag_N=totals[0],
        CL=totals[2] / c.reference_force,
        CD=totals[0] / c.reference_force,
    )


def _snapshot(i, flow, j, solid, state, force, score, mirror_z):
    """Record one span slice and extrema over the complete grid."""
    a = flow.fields()
    # The viewer displays one physical tunnel even when a second reflected
    # domain is present. Check symmetry before taking the physical slice.
    nz = flow.shape[2] // (2 if mirror_z else 1)
    u = a["velocity"][:, j, :nz]
    for axis, name in ((1, "y"), (2, "z")):
        v = np.moveaxis(a["velocity"][..., axis], axis, 0)
        planes = (0, len(v) // 2) if axis == 1 or mirror_z else (0,)
        peak = max(np.max(abs(0.5 * (v[k - 1] + v[k]))) for k in planes)
        key = f"max_{name}_seam_normal_m_s"
        score[key] = max(score.get(key, 0.0), peak)
    vort = np.gradient(u[:, :, 0], flow.dx, axis=1) - np.gradient(u[:, :, 2], flow.dx, axis=0)
    stress = solid.fields(state.u)
    speed = np.sqrt(np.einsum("...i,...i->...", a["velocity"], a["velocity"]).max())
    mean = np.mean(a["pressure"], where=~flow.solid_mask())
    for key, value in dict(
        max_lattice_mach=np.sqrt(3.0) * speed * flow.dt / flow.dx,
        peak_density_departure=np.max(abs(a["density"] / flow.rho - 1.0)),
        max_sgs_ratio=a["nu_sgs"].max() / flow.nu,
        peak_stress_Pa=stress.peak_von_mises.max(),
        peak_abs_bulk_gauge_pressure_Pa=abs(mean),
    ).items():
        score[key] = max(score.get(key, 0.0), value)
    return dict(
        step=i,
        u=state.u,
        v=state.v,
        a=state.a,
        force=force,
        peak_von_mises=stress.peak_von_mises,
        energy_density=stress.energy_density,
        vorticity_y=vort.astype("f4"),
        pressure=a["pressure"][:, j, :nz].astype("f4"),
        nu_sgs=a["nu_sgs"][:, j, :nz].astype("f4"),
        bulk_gauge_pressure_Pa=mean,
    )


def signal(y, dt):
    """Raw nonzero DFT peak and independent peak timing, without frequency priors."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or np.ptp(y) == 0:
        return dict(bin_Hz=None, peak_Hz=None, peaks_s=[])
    spectrum = abs(np.fft.rfft(y - np.mean(y)))
    k = 1 + np.argmax(spectrum[1:])
    # Reject ripples below 5% of range. Refine a smooth peak by a parabola.
    p = find_peaks(y, prominence=0.05 * np.ptp(y))[0]
    second = y[p - 1] - 2 * y[p] + y[p + 1]
    offset = np.divide(
        0.5 * (y[p - 1] - y[p + 1]), second, out=np.zeros_like(second), where=second != 0
    )
    times = dt * (1 + p + offset)
    periods = np.diff(times)
    return dict(
        bin_Hz=k / (len(y) * dt),
        bin_width_Hz=1.0 / (len(y) * dt),
        peaks_s=times,
        peak_Hz=1 / periods.mean() if len(periods) else None,
        period_cv=periods.std() / periods.mean() if len(periods) > 1 else None,
    )


def _motion_summary(c, data, dry_hz):
    z, x = data["tip_z_m"], data["tip_x_m"]
    trace = signal(z, c.dt_s)
    f = trace["peak_Hz"]
    result = dict(
        vertical=trace,
        horizontal=signal(x, c.dt_s),
        peak_abs_x_m=max(abs(x)),
        peak_abs_z_m=max(abs(z)),
        peak_edge_difference_m=max(abs(z - data["trailing_z_m"])),
        max_abs_twist_deg=max(abs(data["twist_deg"])),
        dry_first_Hz=dry_hz,
        peak_frequency_error_fraction=None if f is None else (f - STILL_HZ) / STILL_HZ,
        mean_iterations=data["iterations"].mean(),
        max_iterations=int(data["iterations"].max()),
        max_ratio=data["ratio"].max(),
        max_energy_error_J=max(abs(data["energy_error_J"])),
        max_power_gap_W=max(abs(data["coupling_power_gap_W"])),
    )
    if not c.speed_m_s:
        if f is not None:
            result.update(immersed_first_Hz=f, apparent_inertia_ratio=(dry_hz / f) ** 2 - 1)
    elif len(trace["peaks_s"]):
        t = trace["peaks_s"][0]
        i = round(t / c.dt_s) - 1
        result.update(
            first_peak_time_s=t,
            first_peak_m=z[i],
            peak_amplitude_error_fraction=z[i] / 40e-6 - 1,
            peak_time_error_fraction=t / 8e-3 - 1,
        )
    return result


def _coefficient_summary(rows):
    result = {}
    for key in ("CL", "CD"):
        y = rows[key]
        result[key] = dict(mean=y.mean(), min=y.min(), max=y.max(), std=y.std())
    return result


def _rigid(run, c, wall, skin, probes, *, reference):
    """A rigid precursor or a continuation from exactly the release checkpoint."""
    n = c.steps if reference else c.rigid_steps
    path = run.path / ("control.csv" if reference else "rigid.csv")
    totals = np.empty((n, 2))
    velocity = np.zeros_like(skin.reference)
    t0 = perf_counter()
    with path.open("w", newline="", encoding="utf-8") as stream:
        for i in range(1, n + 1):
            f = wall.trial(skin.reference, velocity, skin.area)
            wall.commit()
            row = dict(
                time_s=i * c.dt_s,
                **_loads(c, f.sum(axis=0)),
                **_observations(wall.flow, probes),
            )
            if i == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            totals[i - 1] = row["CL"], row["CD"]
            if i % 100 == 0:
                stream.flush()
                run.status("running", phase=path.stem, phase_step=i, latest=row)
    coefficients = dict(CL=totals[:, 0], CD=totals[:, 1])
    score = dict(steps=n, seconds=perf_counter() - t0, overall=_coefficient_summary(coefficients))
    if not reference and n * c.dt_s >= 2.0:
        select = (np.arange(n) + 1) * c.dt_s
        mask = (select > 1) & (select <= 2)
        score["from_1s_to_2s"] = _coefficient_summary(
            {key: y[mask] for key, y in coefficients.items()}
        )
    return skin.distribute(f), coefficients, score


def _advance(run, c, system, load, weight, probes, gauges, dry_hz):
    """Advance only accepted common-time states. Compute work with endpoint loads."""
    dynamics = system.dynamics
    solid = dynamics.solid
    mirror = system.regions[0].flow
    flow = mirror.flow
    start_step = system.step
    last = load + weight
    initial = sum(dynamics.energy(system.state))
    work = 0.0
    frames = []
    targets = set(np.linspace(1, c.steps, c.snapshots, dtype=int)) | {c.steps}
    if c.snapshots == 1:
        targets = {c.steps}
    score = {}
    rows = []
    t0 = perf_counter()
    for i in range(1, c.steps + 1):
        old = system.state
        result = system.advance(external=weight)
        state = result.state
        fluid = result.force - weight
        totals = fluid.sum(axis=0)
        moment = np.cross(solid.points + state.u, fluid).sum(axis=0)
        correction = np.zeros(3)
        if c.wall == "diffuse":
            scale = c.rho_kg_m3 / (MATERIAL.density - c.rho_kg_m3)
            correction = scale * (solid.M @ state.a.ravel()).reshape(-1, 3).sum(axis=0)
        ek, es = dynamics.energy(state)
        increment = np.sum(0.5 * (last + result.force) * (state.u - old.u))
        work += increment
        last = result.force
        diag = flow.diagnostics()
        row = dict(
            step=i,
            time_s=i * c.dt_s,
            fluid_step=start_step + i,
            iterations=len(result.history),
            ratio=result.history[-1]["ratio"],
            **gauges.displacement(state.u),
            **_loads(c, totals),
            **_observations(flow, probes),
            root_bending_Nm=moment[0],
            interior_inertia_lift_N=correction[2],
            CL_exterior_estimate=(totals[2] + correction[2]) / c.reference_force,
            CD_exterior_estimate=(totals[0] + correction[0]) / c.reference_force,
            **wall_diagnostics(diag),
            coupling_power_gap_W=result.power_defect["water"],
            ib_body_J=diag["ib_body_work"] / mirror.specimens,
            kinetic_J=ek,
            elastic_J=es,
            work_J=increment,
            energy_error_J=ek + es - initial - work,
        )
        run.record(row)
        rows.append(row)
        score_wall(score, row)
        if i in targets:
            frames.append(
                _snapshot(i, flow, probes[0, 1], solid, state, last, score, mirror.mirror_z)
            )
        if abs(i * c.dt_s - 0.008) < 0.5 * c.dt_s:
            span = np.linspace(0, c.span_m, c.shape[1] + 1)
            z = gauges.profile(state.u)
            fit = np.polynomial.Polynomial.fit(span, z, 3)(span)
            score["quarter_chord"] = dict(
                time_s=i * c.dt_s,
                span_m=span,
                vertical_m=z,
                cubic_r2=1 - np.sum((z - fit) ** 2) / np.sum((z - z.mean()) ** 2)
                if np.ptp(z)
                else None,
            )
    score["coupled_seconds"] = perf_counter() - t0
    score["trials"] = sum(row["iterations"] for row in rows)
    np.savez_compressed(
        run.path / "fields.npz",
        points=solid.points,
        cells=solid.cells,
        node_ids=np.arange(len(solid.points)),
        volume=solid.volumes,
        **wall_archive(system.regions[0].surface),
        **{key: np.array([a[key] for a in frames]) for key in frames[0]},
    )
    write_vtu(run.path / "last.vtu", solid, state.u, velocity=state.v, force=last)
    data = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    score.update(_motion_summary(c, data, dry_hz))
    score["coefficients"] = _coefficient_summary(data)
    score["exterior_estimate"] = _coefficient_summary(
        {k: data[k + "_exterior_estimate"] for k in ("CL", "CD")}
    )
    return score, data


def run_hydrofoil(config, run):
    """Run the water case and optional synchronized rigid control."""
    c = Hydrofoil(**config)
    astra = astra_module()
    mesh = specimen(c)
    gauges = Gauges(c, mesh)
    skin = surface(c, mesh)
    solid = dry_solid(mesh)
    dry_mass = solid.mass
    weight = submerged_weight(solid, c.rho_kg_m3) if c.net_weight else np.zeros_like(mesh.points)
    dry_hz, phi = solid.modes(c.modes)
    if gauges.character(phi[0])["character"] != "normal":
        raise ValueError("first mode is not normal bending")
    np.savez_compressed(run.path / "modes.npz", frequency=dry_hz, shapes=phi)

    # Uniform material. Reduce the mass of the diffuse specimen only.
    # Re-normalize the same shapes for the effective modal basis.
    ratio = 1.0
    if c.wall == "diffuse":
        ratio -= c.rho_kg_m3 / MATERIAL.density
        one = np.ones(len(mesh.cells))
        solid = solid.scaled(one, ratio * one)
    basis = dry_hz / np.sqrt(ratio), phi / np.sqrt(ratio)
    dynamics = Newmark(solid, c.dt_s, modes=basis)
    start = np.zeros_like(mesh.points)
    if not c.speed_m_s:
        start = phi[0] * (INITIAL_M / gauges.displacement(phi[0])["tip_z_m"])

    probes = _probes(c)
    checkpoint = run.path / "release.npz"
    sound = c.dx / (np.sqrt(3.0) * c.dt_s)
    mirror_z = c.confinement == "mirror-z"
    with astra.Flow(**c.flow_options) as flow:
        wall = MirrorBoundary(flow, skin, skin.reference + skin.H @ start, mirror_z=mirror_z)
        sites = flow.origin + probes * flow.dx
        run.metadata.update(
            astra_sha256=_astra_sources(astra),
            astra=flow.config,
            mirrored_specimens=wall.specimens,
            case_sha256=sha256(run.path / "case.json"),
            material=MATERIAL,
            structural_mass_kg=dry_mass,
            effective_mass_kg=solid.mass,
            submerged_force_N=weight.sum(axis=0),
            dry_clamped_first_Hz=dry_hz[0],
            frequencies_Hz=basis[0],
            reynolds=c.chord_m * c.speed_m_s / c.nu_m2_s,
            lattice_dt_s=c.dt_s,
            lattice_sound_m_s=sound,
            lattice_inflow_mach=c.speed_m_s / sound,
            acoustic_phase_60_rad=2 * np.pi * STILL_HZ * c.chord_m / sound,
            probe_xyz_m=sites,
            slice_y_m=sites[0, 1],
            reference_area_m2=c.chord_m * c.span_m,
            reference_velocity_m_s=1.0,
            modeled_chord_m=np.ptp(gauges.x),
            actual_area_coefficient_factor=c.chord_m / np.ptp(gauges.x),
            span_extent_m=mesh.points[:, 1].max(),
            release_deflection_m=gauges.displacement(start)["tip_z_m"],
        )
        if c.skin_panels:
            run.metadata.update(
                skin_panels=c.skin_panels,
                skin_tip_panels=skin.tip_panels,
                wall_vertices=skin.count,
                wall_triangles=len(skin.triangles),
                max_wall_map_row_l1=float(abs(skin.H).sum(axis=1).max()),
            )
        save_json(run.path / "metadata.json", run.metadata)
        precursor = None
        load = np.zeros_like(mesh.points)
        if c.rigid_steps:
            load, _, precursor = _rigid(run, c, wall, skin, probes, reference=False)
            save_json(run.path / "precursor.json", precursor)
            if c.paired_rigid:
                flow.save(checkpoint)
                run.metadata["release_sha256"] = sha256(checkpoint)
                np.save(run.path / "release_load.npy", load)
                run.metadata["release_load_sha256"] = sha256(run.path / "release_load.npy")
        system = Coupled(
            dynamics,
            dynamics.initial(force=weight + load, u=start),
            [Region("water", wall, skin)],
            controls=Controls(**c.controls),
            step=flow.step,
        )
        score, data = _advance(run, c, system, load, weight, probes, gauges, dry_hz[0])
        score["precursor"] = precursor
    if c.paired_rigid:
        with astra.Flow.load(checkpoint) as frozen:
            wall = MirrorBoundary(frozen, skin, skin.reference, mirror_z=mirror_z)
            _, fixed, score["control"] = _rigid(run, c, wall, skin, probes, reference=True)
            difference = {k: data[k + "_exterior_estimate"] - fixed[k] for k in ("CL", "CD")}
            score["moving_minus_rigid"] = _coefficient_summary(difference)
    return score
