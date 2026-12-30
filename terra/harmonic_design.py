"""Frequency-selective tip response under frozen nodal loads.

A single complex linear solve and its adjoint include the inertia term that
is absent from a static compliance sensitivity. Changes in the flow and in
damping after a real cut are measured by a new coupled simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from .mesh import chord_stations
from .solid import _freeze


def phasor(t, loads, frequency):
    """Fit Im(F exp(iωt)) plus drift and mean to synchronized SI samples."""
    t, f = np.asarray(t, dtype=float), np.asarray(loads)
    if (
        t.ndim != 1
        or len(t) < 8
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or f.ndim != 3
        or f.shape[0] != len(t)
        or f.shape[-1] != 3
        or np.iscomplexobj(f)
        or not np.isfinite(f).all()
    ):
        raise ValueError("expected eight or more finite, time-ordered nodal force samples")
    design = _sample_basis(t, frequency)
    if np.linalg.cond(design) > 1e5:
        raise ValueError("samples cannot separate the sinusoid from linear drift")
    a = f.reshape(len(t), -1)
    coeff = np.linalg.pinv(design) @ a
    z = (coeff[2] + 1j * coeff[3]).reshape(f.shape[1:])
    residual = a - design @ coeff
    variation = np.linalg.norm(a - a.mean(axis=0))
    if np.linalg.norm(z) <= 1.0e-12 * np.linalg.norm(a):
        raise ValueError("no resolved harmonic in the selected load history")
    return z, dict(
        frequency_Hz=frequency,
        samples=len(t),
        cycles=(t[-1] - t[0]) * frequency,
        largest_gap_cycles=frequency * np.max(np.diff(t)),
        relative_force_residual=np.linalg.norm(residual) / variation,
        phasor_norm_N=np.linalg.norm(z),
    )


def tip_measurement(c, mesh):
    """The same vertical, thickness-averaged quarter-chord tip as tip_z_m."""
    x = chord_stations(mesh.shape[0], cosine=c.cosine)
    k = int(np.searchsorted(x, 0.25))
    wt = (0.25 - x[k - 1]) / (x[k] - x[k - 1])
    ids = mesh.indices[[k - 1, k], -1, :]
    if (ids < 0).any():
        raise ValueError("the tip measurement needs both retained stations")
    measure = np.zeros_like(mesh.points)
    measure[ids, 2] = np.array([1 - wt, wt])[:, None] / ids.shape[1]
    return measure


def _project(x, weights, step, move):
    """Keep the current weighted cell sum subject to bounds and move limits."""
    lower, upper = np.maximum(-move, -x), np.minimum(move, 1 - x)
    lo, hi = np.min(step - upper), np.max(step - lower)
    for _ in range(62):
        mid = 0.5 * (lo + hi)
        if np.clip(step - mid, lower, upper) @ weights > 0:
            lo = mid
        else:
            hi = mid
    return np.clip(step - hi, lower, upper)


@dataclass(frozen=True)
class Excitation:
    """A complex sinusoidal load, a scalar displacement probe and damping.

    beta is in seconds. For dt > 0 use the average-acceleration Newmark
    frequency response. Set dt=0 for the continuous-time equations.
    """

    load: np.ndarray
    probe: np.ndarray
    frequency: float
    beta: float
    dt: float = 0.0
    displaced_density: float = 0.0

    def __post_init__(self):
        f = np.array(self.load, dtype=complex, copy=True)
        q = np.asarray(self.probe)
        if (
            f.ndim != 2
            or f.shape[1] != 3
            or q.shape != f.shape
            or np.iscomplexobj(q)
            or not np.isfinite(f).all()
            or not np.isfinite(q).all()
            or not np.any(f)
            or not np.any(q)
        ):
            raise ValueError("finite nonzero nodal force and real displacement probe required")
        if not (
            0 < self.frequency < np.inf
            and 0 <= self.beta < np.inf
            and 0 <= self.dt
            and self.dt * self.frequency < 0.5
            and 0 <= self.displaced_density < np.inf
        ):
            raise ValueError("check excitation frequency, sampling step, damping and density")
        object.__setattr__(self, "load", _freeze(f))
        object.__setattr__(self, "probe", _freeze(np.array(q, dtype=float, copy=True)))

    @property
    def omega(self):
        w = 2 * np.pi * self.frequency
        return w if self.dt == 0 else 2 * np.tan(0.5 * w * self.dt) / self.dt

    def restrict(self, cut):
        return Excitation(
            cut.restrict(self.load.real) + 1j * cut.restrict(self.load.imag),
            cut.restrict(self.probe),
            self.frequency,
            self.beta,
            self.dt,
            self.displaced_density,
        )

    def solve(self, model, *, derivatives=None):
        """Return complex scalar response, normalized residual and optional gradient.

        derivatives is a pair of uncorrected stiffness and mass derivatives
        per unit physical cell fraction. The solid itself must have the
        matching interpolated scales and physical (dry) materials.
        """
        if self.load.shape != model.points.shape or not model.free.size:
            raise ValueError("incompatible or fully restrained harmonic system")
        model._supports()
        correction = 1 - self.displaced_density / model._rho
        if np.any(correction <= 0):
            raise ValueError("displaced fluid leaves non-positive inertia")
        if self.displaced_density:
            model = model.scaled(model._stiffness, model._mass * correction)
        w = self.omega
        kfac = 1 + 1j * w * self.beta
        free = model.free
        D = (kfac * model.K[free][:, free] - w**2 * model.M[free][:, free]).tocsc()
        f = self.load.ravel()[free]
        p = self.probe.ravel()[free]
        if not np.any(f) or not np.any(p):
            raise ValueError("force and probe must act on free coordinates")
        try:
            lu = splu(D, permc_spec="MMD_AT_PLUS_A")
        except RuntimeError as err:
            raise ValueError("singular harmonic system, check restraints and resonance") from err
        u = lu.solve(f)
        residual = np.linalg.norm(D @ u - f) / np.linalg.norm(f)
        if not np.isfinite(u).all() or not residual < 1e-5:
            raise ValueError("ill-conditioned harmonic response, inspect modal frequencies")
        r = p @ u
        if derivatives is None:
            return r, residual, None
        dk, dm = derivatives
        # d|p^T u|² = -2 Re[λᴴ (dD) u] for Dᴴ λ = p (p^T u).
        lam = lu.solve(p * r, trans="H")
        q, z = np.zeros((2, self.load.size), dtype=complex)
        q[free] = u
        z[free] = lam.conj()
        ze, qe = z[model.edofs], q[model.edofs]
        dk_term = np.einsum("ei,eij,ej->e", ze, model._ke, qe)
        dm_term = np.einsum("eic,eij,ejc->e", ze.reshape(-1, 8, 3), model._me, qe.reshape(-1, 8, 3))
        gradient = -2 * np.real(kfac * dk * dk_term - w**2 * dm * correction * dm_term)
        if not np.isfinite(gradient).all():
            raise FloatingPointError("nonfinite harmonic sensitivity")
        return r, residual, gradient

    def evaluate(self, opt, density=None, *, gradient=False):
        """The same SIMP stiffness and linear inertia used in Topology.model."""
        x = opt.density if density is None else np.asarray(density, float)
        if x.shape != opt.density.shape or not (np.all(x >= 0) and np.all(x <= 1)):
            raise ValueError("expected one physical fraction per cell in [0,1]")
        lo, p = opt.minimum, opt.penalty
        model = opt.base.scaled(lo + (1 - lo) * x**p, lo + (1 - lo) * x)
        deriv = ((1 - lo) * p * x ** (p - 1), 1 - lo) if gradient else None
        return self.solve(model, derivatives=deriv)

    def step(self, opt):
        """Projected descent with an exact directional derivative and backtracking.

        Hold dry mass or physical volume fixed. Check a filtered trial direction first.
        Fall back to the raw derivative if the filter destroys descent.
        """
        cached = getattr(opt, "_harmonic_cache", None)
        if cached and cached[0] is self and cached[1] is opt.density:
            current = cached[2]
        else:
            current = self.evaluate(opt, gradient=True)
        r, residual, g = current
        accepted = current
        x = opt.density
        active = opt.active
        volume = opt.base.volumes
        v = opt.budget.weights[active]
        cost = abs(r) ** 2
        per_cost = g[active] / v
        attempts = 0
        updated = x.copy()
        next_cost = cost
        method = "unchanged"
        for label, d in (("filtered", opt._filter @ per_cost), ("direct", per_cost)):
            scale = np.max(abs(d))
            if scale == 0:
                continue
            # Removing a constant before normalization avoids tiny steps for
            # sensitivities with a large common component at fixed cost.
            d = d - (v @ d) / v.sum()
            if np.max(abs(d)) <= 1e-13 * scale:
                continue
            step = -2 * opt.move * d / np.max(abs(d))
            direction = _project(x[active], v, step, opt.move)
            slope = direction @ g[active]
            if slope >= 0 or np.max(abs(direction)) < 1.0e-11:
                continue
            for i in range(9):
                trial = x.copy()
                alpha = 0.5**i
                trial[active] = np.clip(x[active] + alpha * direction, 0, 1)
                attempts += 1
                candidate = self.evaluate(opt, trial, gradient=True)
                value = candidate[0]
                if abs(value) ** 2 <= cost + 1.0e-4 * alpha * slope:
                    accepted = candidate
                    updated = trial
                    next_cost = abs(value) ** 2
                    method = label
                    break
            if method != "unchanged":
                break
        change = updated - x
        report = dict(
            harmonic_tip_m=abs(r),
            harmonic_next_tip_m=np.sqrt(next_cost),
            harmonic_residual=residual,
            harmonic_filtered=int(method == "filtered"),
            harmonic_accepted=int(method != "unchanged"),
            harmonic_trials=attempts,
            next_volume_fraction=updated @ volume / volume.sum(),
            max_change=np.max(abs(change)),
            added_volume=np.maximum(change, 0.0) @ volume,
            removed_volume=np.maximum(-change, 0.0) @ volume,
            **opt.budget.change(x, updated),
        )
        opt._density = _freeze(updated)
        opt._harmonic_cache = (self, opt.density, accepted)
        opt.iteration += 1
        return report


def _sample_basis(t, frequency):
    if len(t) < 8 or not np.all(np.diff(t) > 0) or not 0 < frequency < np.inf:
        raise ValueError("need eight ordered samples and a positive frequency")
    if frequency * np.ptp(t) < 2 or frequency * np.max(np.diff(t)) >= 0.5:
        raise ValueError("need two cycles below the temporal Nyquist limit of the nodal loads")
    phase = 2 * np.pi * frequency * t
    return np.column_stack(
        [np.ones_like(t), (t - t.mean()) / np.ptp(t), np.sin(phase), np.cos(phase)]
    )


def load_timing(c):
    """Identify the time support of the forces held in the wing archive."""
    schemes = {getattr(c, "outer_time_scheme", "endpoint")}
    schemes.update(
        getattr(p.lattice, "time_scheme", "endpoint") for p in getattr(c, "pockets", ()) if p.filled
    )
    if getattr(c, "root_pulse", None) is not None:
        schemes.add("endpoint")
    if not schemes <= {"endpoint", "impulse"}:
        raise ValueError("unknown load timing")
    return "mixed" if len(schemes) > 1 else next(iter(schemes))


def _equivalent_endpoint(increment, frequency, dt):
    """Invert the Newmark endpoint average for a single resolved harmonic."""
    phase = np.pi * frequency * dt
    factor = np.cos(phase) * np.exp(-1j * phase)
    if not 0 < phase < np.pi / 2 or abs(factor) <= np.sqrt(np.finfo(float).eps):
        raise ValueError("force frequency too close to the time-step Nyquist limit")
    return increment / factor


_RULE = "newmark-increment-v1"


class LoadProjection:
    """Accumulate only four nodal coefficients and the force norm.

    The fit uses every accepted step in the last half of a clamped, driven
    calculation. Original snapshot intervals may be too long to avoid aliasing.
    """

    def __init__(self, c, shape):
        self.first = c.steps // 2 + 1
        self.last = c.steps
        self.frequency = c.gust_frequency_Hz
        self.dt = c.dt
        self.timing = load_timing(c)
        t = np.arange(self.first, self.last + 1) * self.dt
        self.q, self.r = np.linalg.qr(_sample_basis(t, self.frequency))
        if np.linalg.cond(self.r) > 1e5:
            raise ValueError("cannot separate harmonic load from linear drift")
        self.values = np.zeros((4, *shape))
        self.norm = 0.0
        self.count = 0

    @classmethod
    def start(cls, c, step, shape):
        if (
            c.mount is not None
            or c.mechanics != "linear"
            or c.gust_cycles
            or not c.gust_amplitude_m_s
        ):
            return None
        n = c.steps - c.steps // 2
        interval = c.gust_frequency_Hz * c.dt
        if step > c.steps // 2 or n < 8 or interval >= 0.5 or (n - 1) * interval < 2:
            return None
        return cls(c, shape)

    def add(self, i, f, *, work_force=None):
        if i < self.first:
            return
        if self.timing != "endpoint":
            if work_force is None:
                raise ValueError("need the accepted increment force for impulse loads")
            f = work_force
        elif work_force is not None:
            raise ValueError("unexpected impulse for an endpoint load")
        if i != self.first + self.count or i > self.last or f.shape != self.values.shape[1:]:
            raise ValueError("inconsistent accepted load history")
        self.values += self.q[self.count, :, None, None] * f
        self.norm += np.sum(f * f)
        self.count += 1

    def result(self):
        if self.count != len(self.q):
            raise ValueError("incomplete accepted load history")
        weights = np.linalg.solve(self.r, self.values.reshape(4, -1))
        z = (weights[2] + 1j * weights[3]).reshape(self.values.shape[1:])
        variation = max(0.0, self.norm - np.sum(self.values[0] ** 2))
        residual = max(0.0, self.norm - np.sum(self.values**2))
        extra = {}
        if self.timing != "endpoint":
            extra = dict(load_rule=_RULE, increment_load_N=z)
            z = _equivalent_endpoint(z, self.frequency, self.dt)
        return dict(
            load_N=z,
            **extra,
            frequency_Hz=self.frequency,
            dt_s=self.dt,
            first_step=self.first,
            last_step=self.last,
            samples=self.count,
            residual_squared_N2=residual,
            variation_squared_N2=variation,
            sum_squared_N2=self.norm,
        )


def check_target(c, frequency, first):
    if (
        isinstance(frequency, bool)
        or not isinstance(frequency, (int, float))
        or not 0 < frequency < 0.5 / c.dt
        or c.mechanics != "linear"
        or c.mount is not None
    ):
        raise ValueError("response_Hz needs a positive resolved frequency on a linear clamped wing")
    start = max(first, 1)
    if c.steps - start + 1 < 8 or (c.steps - start) * c.dt * frequency < 2:
        raise ValueError("response_Hz needs eight samples covering two cycles")


def from_source(c, mesh, source, loads, steps, nodes, first, frequency):
    """Prefer every accepted step when the stored projection exactly matches."""
    import json

    from .output import sha256

    check_target(c, frequency, first)
    timing = load_timing(c)
    meta = json.loads((source / "metadata.json").read_text())
    path = source / "harmonic-load.npz"
    if path.is_file() and first == c.steps // 2 + 1 and frequency == c.gust_frequency_Hz:
        with np.load(path, allow_pickle=False) as saved:
            z = saved["load_N"]
            if z.dtype.kind not in "fci" or z.shape != (len(nodes), 3):
                raise ValueError("invalid harmonic load phasor")
            if "load_rule" in saved:
                if (
                    timing == "endpoint"
                    or saved["load_rule"].shape
                    or saved["load_rule"].item() != _RULE
                    or "increment_load_N" not in saved
                ):
                    raise ValueError("mismatched harmonic load timing")
                interval = saved["increment_load_N"]
                if (
                    interval.dtype.kind not in "fci"
                    or interval.shape != z.shape
                    or not np.isfinite(interval).all()
                    or not np.allclose(
                        z, _equivalent_endpoint(interval, frequency, c.dt), rtol=1e-11, atol=1e-16
                    )
                ):
                    raise ValueError("inconsistent equivalent endpoint load")
            elif timing == "mixed":
                raise ValueError("mixed harmonic load timing missing, rerun the coupled wing")
            elif timing == "impulse":
                # Earlier pure-impulse archives stored the interval force itself.
                z = _equivalent_endpoint(z, frequency, c.dt)
            if (
                any(
                    saved[key].shape
                    or saved[key].dtype.kind not in "iuf"
                    or not np.isfinite(saved[key])
                    for key in (
                        "first_step",
                        "last_step",
                        "samples",
                        "frequency_Hz",
                        "dt_s",
                        "variation_squared_N2",
                        "sum_squared_N2",
                        "residual_squared_N2",
                    )
                )
                or saved["first_step"] != first
                or saved["dt_s"] != c.dt
                or saved["last_step"] != c.steps
                or saved["samples"] != c.steps - first + 1
                or saved["frequency_Hz"] != frequency
                or not np.isfinite(z).all()
                or saved["variation_squared_N2"] <= 0
                or saved["residual_squared_N2"] < 0
                or saved["sum_squared_N2"] <= 0
                or np.linalg.norm(z) <= 1.0e-12 * np.sqrt(saved["sum_squared_N2"])
            ):
                raise ValueError("invalid or mismatched harmonic load archive")
            force = np.zeros(mesh.points.shape, complex)
            force[nodes] = z
            fit = dict(
                frequency_Hz=frequency,
                samples=int(saved["samples"]),
                cycles=(c.steps - first) * c.dt * frequency,
                largest_gap_cycles=c.dt * frequency,
                phasor_norm_N=np.linalg.norm(z),
                source="accepted endpoints" if timing == "endpoint" else "accepted increments",
                load_sha256=sha256(path),
                relative_force_residual=float(
                    np.sqrt(saved["residual_squared_N2"] / saved["variation_squared_N2"])
                ),
            )
    else:
        if timing != "endpoint":
            with np.load(source / "fields.npz", allow_pickle=False) as fields:
                if "increment_force" in fields:
                    saved_steps = fields["step"]
                    if saved_steps.ndim != 1 or saved_steps.dtype.kind not in "iu":
                        raise ValueError("invalid impulse snapshot clock")
                    ids = np.searchsorted(saved_steps, steps)
                    if (
                        not np.array_equal(fields["node_ids"], nodes)
                        or np.any(saved_steps[1:] <= saved_steps[:-1])
                        or (ids >= len(saved_steps)).any()
                        or not np.array_equal(saved_steps[ids], steps)
                    ):
                        raise ValueError("inconsistent impulse snapshot mapping")
                    increments = fields["increment_force"]
                    if (
                        increments.dtype.kind not in "fiu"
                        or increments.shape != (len(saved_steps), len(nodes), 3)
                        or not np.isfinite(increments).all()
                    ):
                        raise ValueError("inconsistent impulse snapshot shape")
                    loads = np.zeros_like(loads, dtype=float)
                    loads[:, nodes] = increments[ids]
                elif timing == "mixed":
                    raise ValueError("mixed increment forces missing, rerun the coupled wing")
        force, fit = phasor(steps * c.dt, loads, frequency)
        fit["source"] = "saved fields"
        if timing != "endpoint":
            force = _equivalent_endpoint(force, frequency, c.dt)
            fit["phasor_norm_N"] = np.linalg.norm(force)
            fit["source"] = "saved increments"
    if timing != "endpoint":
        fit.update(load_timing=timing, load_rule=_RULE)
    fit["rayleigh_s"] = meta["rayleigh_s"]
    load = Excitation(
        force,
        tip_measurement(c, mesh),
        frequency,
        meta["rayleigh_s"],
        c.dt,
        c.rho_kg_m3 if c.displaced_mass else 0.0,
    )
    return load, fit


def measured(path, frequency, first):
    """Independent comparison with the actual motion, using all accepted samples."""
    from .response import harmonic

    data = np.loadtxt(
        path / "history.csv",
        delimiter=",",
        skiprows=1,
        usecols=_columns(path, ["step", "time_s", "tip_z_m"]),
        ndmin=2,
    )
    d = data[data[:, 0] >= first]
    return harmonic(d[:, 1], d[:, 2], frequency)["amplitude"]


def _columns(path, names):
    with (path / "history.csv").open() as f:
        cols = f.readline().strip().split(",")
    return [cols.index(k) for k in names]
