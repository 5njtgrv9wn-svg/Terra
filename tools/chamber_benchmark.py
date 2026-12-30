"""Small-amplitude breathing of a sealed viscous sphere and elastic membrane.

See docs/chamber-benchmark.md for the protocol and derivation. The radial
wave calculation needs no ASTRA installation. All dimensional inputs use SI.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.special import spherical_jn

from terra import enclosed
from terra.coupling import Controls, Coupled, Region
from terra.interface import vectors
from terra.mesh import block, boundary_faces
from terra.output import save_json
from terra.solid import Newmark

CONTROLS = Controls(
    rtol=1.0e-7, displacement_atol=1.0e-14, velocity_atol=1.0e-10, force_atol=1.0e-11
)
MODES = 96
GRIDS = (6, 8, 12, 16)


@dataclass(frozen=True)
class Chamber:
    radius_m: float = 0.02
    thickness_m: float = 0.0004
    solid_density_kg_m3: float = 1000.0
    E_Pa: float = 7e6
    poisson: float = 0.30
    rho_kg_m3: float = 20.0
    sound_m_s: float = 100.0
    nu_m2_s: float = 0.01
    initial_Pa: float = 10.0

    @property
    def area(self):
        return 4 * np.pi * self.radius_m**2

    @property
    def volume(self):
        return self.area * self.radius_m / 3

    @property
    def mass(self):
        return self.area * self.solid_density_kg_m3 * self.thickness_m

    @property
    def spring(self):
        return 8 * np.pi * self.E_Pa * self.thickness_m / (1 - self.poisson)

    @property
    def bulk(self):
        return self.rho_kg_m3 * self.sound_m_s**2

    @property
    def ratio(self):
        return self.mass / (self.rho_kg_m3 * self.radius_m * self.area)

    @property
    def stiffness(self):
        return self.spring * self.radius_m / (self.bulk * self.area)

    @property
    def viscous(self):
        return self.nu_m2_s / (self.radius_m * self.sound_m_s)

    @property
    def strain(self):
        return self.initial_Pa / self.bulk

    @property
    def initial_energy(self):
        return 0.5 * self.volume * self.initial_Pa * self.strain

    @property
    def period(self):
        x = roots(self.ratio, self.stiffness, 1)[0]
        return 2 * np.pi * self.radius_m / (self.sound_m_s * x)

    def dt(self, n):
        return self.radius_m / ((n + 0.25) * np.sqrt(3) * self.sound_m_s)


@lru_cache(maxsize=8)
def roots(mu, stiffness, count):
    """One root of the lossless coupled characteristic per j1-pole interval."""

    def characteristic(x):
        return (stiffness - mu * x**2) * spherical_jn(1, x) + np.sin(x)

    left = 1e-8
    result = []
    for i in range(1, count + 1):
        right = brentq(lambda x: spherical_jn(1, x), i * np.pi, (i + 0.5) * np.pi)
        result.append(brentq(characteristic, left, right))
        left = right
    return np.array(result)


class Waves:
    """Continuous radial modes, exact in time for the retained viscous system.

    Time is scaled by R/a, displacement by R p_i / B and pressure by p_i.
    The expansion is about the initial configuration, with zero motion and
    unit uniform pressure at release. See the derivation in the protocol.
    """

    def __init__(self, c, dt, steps, modes=MODES):
        self.c = c
        self.time = dt * np.arange(steps + 1)
        x = self.x = roots(c.ratio, c.stiffness, modes)
        j0, j1, j2 = (spherical_jn(order, x) for order in range(3))
        b = self.b = c.ratio + 0.5 * (1 - j0 * j2 / j1**2)
        k = b * x**2
        # Columns are unit-wall-displacement modes. The surface contributes
        # rank one to each of the mass and stiffness forms.
        self.damping = 2 * c.viscous * (np.diag(k) - (c.stiffness + 2))
        # Translate about static equilibrium and scale both halves so the
        # lossless generator is skew symmetric, even for the highest modes.
        scale = np.sqrt(b)
        zero, freq = np.zeros_like(self.damping), np.diag(x)
        generator = np.block([[zero, freq], [-freq, -self.damping / np.outer(scale, scale)]])
        advance = expm(generator * (dt * c.sound_m_s / c.radius_m))
        states = np.zeros((steps + 1, 2 * modes))
        states[0, :modes] = -1 / np.sqrt(k)
        for old, new in zip(states[:-1], states[1:]):
            new[:] = advance @ old
        y = self.y = (states[:, :modes] - states[0, :modes]) / np.sqrt(k)
        v = self.v = states[:, modes:] / scale
        self.radius = y.sum(axis=1)
        self.speed = v.sum(axis=1)
        self.mean = 1 - 3 * self.radius
        w = x * j0 / j1
        self.trace = 1 - y @ w - 2 * c.viscous * (v @ (w - 2))
        # Use the membrane balance for the net traction. Its weak limit
        # converges much faster than the differentiated pointwise trace.
        accel = (1 + 2 * c.viscous * (c.stiffness + 2) * self.speed) * np.sum(1 / b)
        accel -= (y + 2 * c.viscous * v) @ x**2
        self.traction = c.stiffness * self.radius + c.ratio * accel
        self.traction[0] = 1.0  # exact prescribed initial pressure
        self.energy = 1 - 6 * self.radius + 3 * (v**2 @ b + y**2 @ k)
        self.membrane = 3 * (c.ratio * self.speed**2 + c.stiffness * self.radius**2)
        self.kinetic = 3 * (v**2 @ b - c.ratio * self.speed**2)
        self.compression = self.energy - self.kinetic - self.membrane

    def profile(self, radius, stride=1):
        """Return p/p_i and radial velocity divided by a p_i/B at r/R."""
        xs = np.outer(self.x, radius)
        den = spherical_jn(1, self.x)[:, None]
        return (
            1 - self.y[::stride] @ (self.x[:, None] * spherical_jn(0, xs) / den),
            self.v[::stride] @ (spherical_jn(1, xs) / den),
        )


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def relative_rms(actual, truth, origin=0.0):
    return _rms(actual - truth) / _rms(truth - origin)


def convergence(c, n, modes=MODES):
    """Double the radial basis at fixed comparison times."""
    dt = c.dt(n)
    steps = round(4 * c.period / dt)
    coarse = Waves(c, dt, steps, modes)
    fine = Waves(c, dt, steps, 2 * modes)
    r, w = np.polynomial.legendre.leggauss(80)
    r = (1 + r) / 2
    p1, u1 = coarse.profile(r)
    p2, u2 = fine.profile(r)
    weight = np.sqrt(w) * r
    return dict(
        modes=[modes, 2 * modes],
        wall=relative_rms(coarse.radius, fine.radius, 1 / (c.stiffness + 3)),
        traction=relative_rms(coarse.traction, fine.traction),
        trace=relative_rms(coarse.trace, fine.trace),
        pressure=relative_rms(p1 * weight, p2 * weight),
        velocity=relative_rms(u1 * weight, u2 * weight),
        energy_fraction_max=np.max(abs(coarse.energy - fine.energy)),
        final_loss_fraction=1 - fine.energy[-1],
    )


def sphere(c, n):
    """Cubed sphere. The reference volume and dV/dq match the continuum."""
    mesh = block((2, 2, 2), (n,) * 3, origin=(-1,) * 3)
    nodes, inverse = np.unique(boundary_faces(mesh.cells), return_inverse=True)
    faces = inverse.reshape(-1, 4)
    x = mesh.points[nodes]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    t = faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    a, b, d = x[t].transpose(1, 0, 2)
    volume = np.sum(a * np.cross(b, d)) / 6
    x *= np.cbrt(c.volume / volume)
    # enclosed.skin expects the solid-side orientation.
    return enclosed.skin(x, faces[:, [0, 3, 2, 1]])


class Membrane:
    """One membrane degree of freedom in the stock modal Newmark integrator.

    Lift the two scalars to nodal arrays. Only their projections onto shape
    enter the calculation, giving exactly the membrane mass and stiffness.
    """

    def __init__(self, c, wall, dt):
        self.points = wall.points
        self.shape = self.points / c.radius_m
        self.fixed = np.zeros_like(self.points, dtype=bool)
        self.free = np.arange(self.points.size)
        self._dual = self.shape / np.sum(self.shape**2)
        multiplier = np.full(self.points.size, 1 / np.sum(self.shape**2))
        self.M = diags(c.mass * multiplier)
        self.K = diags(c.spring * multiplier)
        frequency = np.sqrt(c.spring / c.mass) / (2 * np.pi)
        self.dynamics = Newmark(self, dt, modes=([frequency], self.shape[None] / np.sqrt(c.mass)))

    def _vector(self, field, name):
        return vectors(field, len(self.points), name).ravel()

    def position(self, field):
        return float(np.sum(self._dual * field))

    def force(self, load):
        return float(np.sum(self.shape * load))


def _frequency(times, signal, level):
    i = np.flatnonzero((signal[:-1] < level) & (signal[1:] >= level))
    if len(i) < 2:
        return None
    f = (level - signal[i]) / (signal[i + 1] - signal[i])
    t = times[i] + f * (times[i + 1] - times[i])
    return (len(t) - 1) / (t[-1] - t[0])


def _profiles(c, wave, flow):
    """Map the analytical wave to each lattice site, grouping equal radii."""
    i = np.moveaxis(np.indices(flow.shape), 0, -1)
    r = 2 * i - (np.asarray(flow.shape) - 1)
    distance, index = np.unique(np.sum(r * r, axis=-1), return_inverse=True)
    index = index.reshape(flow.shape)
    radius = np.sqrt(distance) * (flow.dx / (2 * c.radius_m))
    e = r / np.maximum(np.sqrt(distance[index])[..., None], 1)
    # A few faceted fluid sites can lie just outside the reference sphere.
    # Use the limiting solution at the boundary and count those sites.
    pressure, speed = wave.profile(np.minimum(radius, 1), stride=2)
    return index, e, radius, pressure, speed


def _profile(time, ids, radii, value, truth):
    """Compare every active shell of equal-radius sites without radial smoothing."""
    sites, group, count = np.unique(ids, return_inverse=True, return_counts=True)
    low = np.full(len(sites), np.inf)
    high = np.full(len(sites), -np.inf)
    np.minimum.at(low, group, value)
    np.maximum.at(high, group, value)
    return dict(
        time_s=time,
        r_over_R=radii[sites],
        count=count,
        reference=truth[sites],
        mean=np.bincount(group, weights=value) / count,
        low=low,
        high=high,
    )


def _fields(c, m, chamber, wave, steps):
    """Return endpoint history in SI, comparison sums and conservation checks."""
    dt = chamber.dt
    dyn = m.dynamics
    centered = chamber.time_scheme == "impulse"
    label = "stream_work_J" if centered else "endpoint_work_J"
    mesh = chamber.surface
    system = Coupled(
        dyn,
        dyn.initial(force=mesh.distribute(chamber.forces())),
        [Region("inside", chamber, mesh)],
        controls=CONTROLS,
    )
    idx, directions, radius, p_ref, u_ref = _profiles(c, wave, chamber.flow)
    p0, v0 = c.initial_Pa, c.strain * c.sound_m_s
    e0 = c.initial_energy
    load = p0 * c.area
    # Samples per step have equal weight. Only the active sites contribute.
    errors = np.zeros((3, 2))
    peaks, profiles = {}, {}
    records = []
    momentum = np.zeros(3)
    last = mesh.distribute(chamber.forces())
    work = exchange = intervention = 0.0
    cover = expose = iterations = 0
    active_range = [np.inf, 0]
    for i in range(1, steps + 1):
        old = system.state
        result = system.advance()
        new = result.state
        dq = new.u - old.u
        increment = result.work(old, last)
        work += increment
        previous_q = m.force(last)
        last = result.force
        q = m.position(new.u)
        rate = m.position(new.v)
        generalized = m.force(last)
        elastic = sum(dyn.energy(new))

        active, fields, now, stat = chamber.fields()
        diag = chamber.flow.diagnostics()
        volume = diag["fluid_volume"]
        transport = np.asarray(diag["wall_transport_impulse"])
        impulse = now - momentum + dt * last.sum(axis=0) - transport
        momentum = now
        count = stat["active_sites"]
        active_range = [min(active_range[0], count), max(active_range[1], count)]
        cover += stat["covered_sites"]
        expose += stat["uncovered_sites"]
        exchange += stat[label]
        change = stat["wall_mass_correction_kg"] * volume / (count * chamber.flow.dx**3)
        intervention += abs(change) / chamber.mass0

        p = fields["pressure"][active]
        velocity = fields["velocity"][active]
        ids = idx[active]
        p_exact = p_ref[i, ids] * p0
        u_exact = u_ref[i, ids, None] * v0 * directions[active]
        if i == round(3.25 * c.period / dt):
            u_r = np.sum(velocity * directions[active], axis=1)
            profiles["radial_velocity_m_s"] = _profile(result.time, ids, radius, u_r, u_ref[i] * v0)
        if i == round(3.5 * c.period / dt):
            profiles["pressure_Pa"] = _profile(result.time, ids, radius, p, p_ref[i] * p0)
        fluctuating = p - p.mean()
        wave_part = p_exact - p_exact.mean()
        for row, actual, exact in zip(
            errors, [p, fluctuating, velocity], [p_exact, wave_part, u_exact]
        ):
            row[0] += np.sum((actual - exact) ** 2) / count
            row[1] += np.sum(exact**2) / count
        compression = volume * (p @ p) / (2 * c.bulk * count)
        kinetic = 0.5 * volume * c.rho_kg_m3 * np.sum(velocity**2) / count
        exact_mean = c.bulk * ((1 + c.strain) * c.volume / volume - 1)
        velocity_used = (new.v + old.v) / 2 if centered else new.v
        expected = dt * (np.sum(last * velocity_used) - result.power_defect["inside"])
        work_force = generalized if centered else 0.5 * (previous_q + generalized)
        iterations += len(result.history)
        checks = dict(
            iterations=len(result.history),
            ratio=result.history[-1]["ratio"],
            mass_relative=abs(stat["mass_defect_kg"]) / chamber.mass0,
            intervention_relative=abs(change) / chamber.mass0,
            mean_pressure_gap_Pa=abs(p.mean() - exact_mean),
            impulse_relative=np.linalg.norm(impulse) / (load * dt),
            power_gap_W=abs(result.power_defect["inside"]),
            lattice_work_gap_J=abs(expected - stat[label]),
            structural_work_relative=abs(elastic - work) / e0,
            projected_work_relative=abs(increment - work_force * m.position(dq)) / e0,
            geometry_gap_m3=abs(volume - c.volume * (1 + q / c.radius_m) ** 3),
            active_outside_reference=int((radius[ids] > 1).sum()),
            mach=stat["peak_mach"],
            fallback_links=stat["fallback_links"],
        )
        for name, value in checks.items():
            peaks[name] = max(peaks.get(name, 0), value)
        records.append(
            dict(
                radius_change_m=q,
                wall_velocity_m_s=rate,
                wall_load_N=generalized,
                mean_Pa=p.mean(),
                center_Pa=p[ids.argmin()],
                membrane_J=elastic,
                compression_J=compression,
                kinetic_J=kinetic,
                total_fraction=(elastic + compression + kinetic) / e0,
            )
        )
    if not np.isfinite(errors).all() or np.any(errors[:, 1] <= 0):
        raise ValueError("field comparison has no finite reference signal")
    values = {k: np.array([r[k] for r in records]) for k in records[0]}
    return values, dict(
        max=peaks,
        active_sites_range=active_range,
        covers=cover,
        exposures=expose,
        mean_iterations=iterations / steps,
        absolute_intervention_over_mass=intervention,
        centered_work_J=work,
        lattice_work_J=exchange,
        profiles=profiles,
        field_rms_relative=dict(
            zip(
                ["pressure", "pressure_variation", "velocity"], np.sqrt(errors[:, 0] / errors[:, 1])
            )
        ),
    )


def _pressure_work(c, data):
    """Two mean-pressure work quadratures on the same measured trajectory."""
    q = data["radius_change_m"]
    p = data["mean_Pa"]
    area = c.area * (1 + q / c.radius_m) ** 2

    def exchange(pressure):
        load = pressure * area
        return 0.5 * (load[1:] + load[:-1]) @ np.diff(q) / c.initial_energy

    current = exchange(p)
    delayed = exchange(np.r_[p[0], p[:-1]])
    force = data["wall_load_N"]
    return dict(
        average_minus_interval_fraction=-0.5 * np.diff(force) @ np.diff(q) / c.initial_energy,
        current_mean_work_fraction=current,
        lagged_mean_work_fraction=delayed,
        difference_fraction=delayed - current,
    )


def _comparison(c, wave, values, diagnostics):
    t = wave.time[::2]
    p0, a0 = c.initial_Pa, c.area
    y0 = c.strain * c.radius_m
    eq = y0 / (c.stiffness + 3)
    center, _ = wave.profile([0.0])
    reference = dict(
        radius_change_m=wave.radius[::2] * y0,
        wall_velocity_m_s=wave.speed[::2] * c.strain * c.sound_m_s,
        wall_load_N=wave.traction[::2] * p0 * a0,
        mean_Pa=wave.mean[::2] * p0,
        center_Pa=center[::2, 0] * p0,
        membrane_J=wave.membrane[::2] * c.initial_energy,
        compression_J=wave.compression[::2] * c.initial_energy,
        kinetic_J=wave.kinetic[::2] * c.initial_energy,
        total_fraction=wave.energy[::2],
    )
    measured = {k: np.r_[ref[0], values[k]] for k, ref in reference.items()}
    rms = {
        k: relative_rms(values[k], ref[1:], eq if k == "radius_change_m" else 0)
        for k, ref in reference.items()
    }
    midpoint = wave.traction[1::2] * p0 * a0
    rms["wall_load_midpoint_N"] = relative_rms(values["wall_load_N"], midpoint)
    target = _frequency(t, reference["radius_change_m"], eq)
    observed = _frequency(t, measured["radius_change_m"], eq)
    ratio = observed / target - 1 if target and observed else None
    loss = 1 - measured["total_fraction"][-1]
    true_loss = 1 - reference["total_fraction"][-1]
    maxima = diagnostics["max"]
    tests = dict(
        wall=rms["radius_change_m"] < 0.05,
        traction=rms["wall_load_N"] < 0.10,
        frequency=ratio is not None and abs(ratio) < 0.02,
        dissipation=loss > 0 and abs(loss - true_loss) < 0.05,
        mass=maxima["mass_relative"] < 1e-11,
        impulse=maxima["impulse_relative"] < 1e-8,
        work=maxima["structural_work_relative"] < 1e-8,
        coupling=maxima["ratio"] <= 1,
    )
    tests.update({k: v < 0.1 for k, v in diagnostics["field_rms_relative"].items()})
    return dict(
        elapsed_periods=t[-1] / c.period,
        endpoint_rms_relative=rms,
        reference_frequency_Hz=target,
        observed_frequency_Hz=observed,
        frequency_error=ratio,
        reference_loss_fraction=true_loss,
        measured_loss_fraction=loss,
        loss_error_percentage_points=100 * (loss - true_loss),
        criteria=tests,
        mean_work_diagnostic=_pressure_work(c, measured),
        history=dict(time_s=t, reference=reference, measured=measured),
        **diagnostics,
    )


def simulate(c, n, *, steps=None, modes=MODES, scheme="endpoint"):
    """Advance one real sealed ASTRA instance. The comparison uses no fitted data."""
    from terra.wing import astra_module

    if type(n) is not int or n < 4:
        raise ValueError("a chamber requires at least four subdivisions per cube edge")
    dt = c.dt(n)
    whole = round(4 * c.period / dt)
    steps = whole if steps is None else steps
    if type(steps) is not int or not 1 <= steps <= whole:
        raise ValueError("steps must fit the four-period benchmark window")
    tau = 0.5 + c.nu_m2_s / (c.sound_m_s**2 * dt)
    opts = SimpleNamespace(dt=dt, threads=1, collision="recursive")
    pocket = SimpleNamespace(
        rho_kg_m3=c.rho_kg_m3,
        sound_m_s=c.sound_m_s,
        initial_Pa=c.initial_Pa,
        lattice=enclosed.Options(c.nu_m2_s, bulk_tau=float(tau), padding=4, time_scheme=scheme),
    )
    wall = sphere(c, n)
    membrane = Membrane(c, wall, dt)
    # Half-step analytical samples also resolve the unshifted mid-interval force.
    wave = Waves(c, dt / 2, 2 * steps, modes)
    chamber = enclosed.Enclosed(opts, pocket, wall, astra_module().Flow)
    try:
        meta = chamber.metadata()
        values, diagnostics = _fields(c, membrane, chamber, wave, steps)
    finally:
        chamber.close()
    return dict(
        n=n,
        time_scheme=scheme,
        steps=steps,
        complete_window=steps == whole,
        modes=modes,
        triangle_count=len(wall.triangles),
        corner_radius_m=np.linalg.norm(wall.points[0]),
        chamber=meta,
        **_comparison(c, wave, values, diagnostics),
    )


def study(grids=GRIDS, dry=False, scheme="both", summary_only=False):
    if not grids or len(set(grids)) != len(grids) or min(grids) < 4:
        raise ValueError("choose distinct subdivisions, all at least 4")
    c = Chamber()
    report = dict(
        parameters=asdict(c),
        controls=asdict(CONTROLS),
        fundamental_period_s=c.period,
        initial_energy_J=c.initial_energy,
        membrane_mass_kg=c.mass,
        spring_N_m=c.spring,
        radial_convergence={str(n): convergence(c, n) for n in grids},
    )
    if dry:
        return report

    from terra.wing import _astra_sources, astra_module

    report["astra_sha256"] = _astra_sources(astra_module())
    report["methods"] = {}
    methods = ("endpoint", "impulse") if scheme == "both" else (scheme,)
    for method in methods:
        cases = report["methods"][method] = {}
        for n in grids:
            start = perf_counter()
            row = cases[str(n)] = simulate(c, n, scheme=method)
            misses = [k for k, good in row["criteria"].items() if not good]
            print(
                f"{method}, n={n} ({perf_counter() - start:.2f} s): "
                f"loss {row['measured_loss_fraction']:.3%}, "
                f"missed {misses}",
                flush=True,
            )
            if n in (8, 16):
                half = replace(c, initial_Pa=0.5 * c.initial_Pa)
                small = simulate(half, n, scheme=method)
                partial = small.pop("history")["measured"]
                baseline = row["history"]["measured"]
                row["linear_scaling_rms_relative"] = {
                    name: relative_rms(2 * partial[name], baseline[name])
                    for name in ("radius_change_m", "mean_Pa", "wall_load_N")
                }
                small.pop("profiles")
                row["half_pressure"] = small
            if summary_only or n != max(grids):
                del row["history"], row["profiles"]
    return report


def plot(report, destination):
    """Render the finest matched pair directly from the archived samples."""
    from tools.figures import DARK, RED, TEAL, _heading, plt, style

    methods = report.get("methods", {})
    if set(methods) != {"endpoint", "impulse"}:
        raise ValueError("plotting requires the report for both time schemes")
    key = max(methods["endpoint"], key=int)
    cases = [methods[name][key] for name in ("endpoint", "impulse")]
    period = report["fundamental_period_s"]
    style()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.09, top=0.79, hspace=0.52, wspace=0.24)
    _heading(
        fig,
        "An elastic sphere driven by internal pressure",
        f"Sealed viscous fluid    ·    {cases[0]['steps']} coupled steps    ·    "
        f"R/h = {int(key) + 0.25:g}    ·    initial pressure {report['parameters']['initial_Pa']:g} Pa",
    )
    series = [
        ("Radial solution", DARK, "-", None),
        ("Endpoint force", RED, "--", None),
        ("Interval impulse", TEAL, "-", "o"),
    ]

    def line(ax, x, y, index):
        label, color, linestyle, marker = series[index]
        ax.plot(
            x,
            y,
            label=label,
            color=color,
            ls=linestyle,
            marker=marker,
            ms=3.6,
            mfc="white",
            markevery=max(1, len(y) // 24),
            lw=1.15 if index == 2 else 1.8,
            zorder=3 + index,
        )

    for ax, title, name, ylabel, scale in (
        (axes[0, 0], "Wall motion", "radius_change_m", "Radial displacement (µm)", 1e6),
        (
            axes[0, 1],
            "Energy in the fluid and membrane",
            "total_fraction",
            "Energy (% of initial)",
            100,
        ),
    ):
        for i, data in enumerate(cases, start=1):
            h = data["history"]
            x = np.array(h["time_s"]) / period
            if i == 1:
                line(ax, x, scale * np.array(h["reference"][name]), 0)
            line(ax, x, scale * np.array(h["measured"][name]), i)
        ax.set(title=title, xlabel="Time / first inviscid period", ylabel=ylabel, xlim=(0, x[-1]))
    for ax, title, name, ylabel, scale in (
        (axes[1, 0], "Radial velocity", "radial_velocity_m_s", "Velocity (mm/s)", 1000),
        (axes[1, 1], "Gauge pressure", "pressure_Pa", "Pressure (Pa)", 1),
    ):
        for i, data in enumerate(cases, start=1):
            prof = data["profiles"][name]
            x = prof["r_over_R"]
            if i == 1:
                line(ax, x, scale * np.array(prof["reference"]), 0)
            line(ax, x, scale * np.array(prof["mean"]), i)
            ax.fill_between(
                x,
                scale * np.array(prof["low"]),
                scale * np.array(prof["high"]),
                color=series[i][1],
                alpha=0.24,
                linewidth=0,
            )
        ax.set(
            title=f"{title} at {prof['time_s'] / period:.3f} periods",
            xlabel="Radius / reference radius",
            ylabel=ylabel,
            xlim=(0, 1),
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.885))
    fig.savefig(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grids", type=int, nargs="+", default=GRIDS)
    parser.add_argument("--scheme", choices=("both", "endpoint", "impulse"), default="both")
    parser.add_argument("--dry", action="store_true", help="only the radial convergence check")
    parser.add_argument("--summary-only", action="store_true", help="omit profiles and histories")
    parser.add_argument(
        "--plot-from", type=Path, help="plot an existing paired report without ASTRA"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new report file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.plot_from:
        plot(json.loads(args.plot_from.read_text()), args.out)
    else:
        save_json(args.out, study(args.grids, args.dry, args.scheme, args.summary_only))


if __name__ == "__main__":
    main()
