"""One dry, constant-mass thickness step under fixed nodal forces.

The loads are in global components on the active structural nodes. Neither
aeroelastic load redistribution nor a change of topology is part of this
step. See docs/shape-method.md for the derivative and acceptance tests.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np

from . import pockets
from . import solid_hex as hex8
from .layup import clamped_wing, physical_density
from .wing import WingCase

_EPS = np.finfo(float).eps


def _number(key, value):
    if not isinstance(value, bool) and isinstance(value, Real):
        try:
            number = float(value)
        except OverflowError:
            number = np.inf
        if np.isfinite(number):
            return number
    raise ValueError(f"{key} must be a finite real number")


def _controls(case, lower, upper, move, max_jump, fixed):
    if not isinstance(case, WingCase) or (
        case.mount is not None
        or case.section_only
        or case.mechanics != "linear"
        or case.material is None
    ):
        raise ValueError("shape design requires a clamped 3-D linear elastic WingCase")
    lower, upper = _number("lower", lower), _number("upper", upper)
    if not 0 < lower < upper or upper * case.thickness_ratio >= 1:
        raise ValueError("require 0 < lower < upper and upper * thickness_ratio < 1")
    move = _number("move", move)
    if move <= 0:
        raise ValueError("move must be positive")
    n = case.shape[1] + 1
    spec = case.section_thickness_scale
    s = np.ones(n) if spec is None else np.array(spec, dtype=float)
    if s.shape != (n,) or not np.all((s >= lower) & (s <= upper)):
        raise ValueError("initial station scales must lie within the specified bounds")
    if max_jump is not None:
        max_jump = _number("max_jump", max_jump)
        if max_jump < 0:
            raise ValueError("max_jump must be nonnegative or None")
        if np.max(abs(np.diff(s))) > max_jump + 128 * _EPS * np.max(s):
            raise ValueError("initial station scales exceed max_jump")
    if not isinstance(fixed, (tuple, list, np.ndarray)) or np.ndim(fixed) != 1:
        raise ValueError("fixed must be a list of station indices")
    pinned = np.zeros(n, dtype=bool)
    for j in fixed:
        if isinstance(j, bool) or not isinstance(j, Integral) or not 0 <= j < n or pinned[j]:
            raise ValueError(f"fixed needs unique integer station indices in [0, {n - 1}]")
        pinned[j] = True
    return s, pinned, lower, upper, move, max_jump


def _model(case):
    mesh = pockets.carve(case, case.structural_geometry)
    solid = clamped_wing(case, mesh)
    rho = physical_density(solid)
    if case.displaced_mass and np.any(rho <= case.rho_kg_m3):
        raise ValueError("co-moving correction requires a solid heavier than the fluid")
    return mesh, solid, rho


def validate(case, *, lower=0.70, upper=1.30, move=0.10, max_jump=0.30, fixed=()):
    """Check the controls, compact reference geometry and materials without a solve."""
    _controls(case, lower, upper, move, max_jump, fixed)
    _model(case)


def _station_map(mesh, scales):
    # The two skin nodes bracketing any surviving node are retained even
    # after a pocket removes intermediate material and compacts numbering.
    logical = np.arange(len(mesh.points)) if mesh.node_ids is None else mesh.node_ids
    i, j, k = np.unravel_index(logical, mesh.indices.shape)
    upper, lower = mesh.indices[i, j, -1], mesh.indices[i, j, 0]
    if (upper < 0).any() or (lower < 0).any():
        raise ValueError("shape design requires intact outer skins")
    factor = (k / mesh.shape[2] - 0.5) / scales[j]
    dx = (mesh.points[upper] - mesh.points[lower]) * factor[:, None]
    return j, dx


def _rates(x, dx, right, stiffness, weights, enhanced):
    """Return dlog(det J) and dB at fixed internal amplitudes, one end at a time."""
    xt = (x - x.mean(axis=1, keepdims=True)).swapaxes(1, 2)
    grad = hex8._DN @ np.linalg.inv(xt[:, None] @ hex8._DN)
    if enhanced:
        dn0 = hex8._SIGNS / 8
        j0 = xt @ dn0
        inv0 = np.linalg.inv(j0)
        g0 = dn0 @ inv0
        if enhanced == "centered":
            volume = weights.sum(axis=1, keepdims=True)
            mean = (weights @ hex8.GAUSS) / volume
            centered = hex8.GAUSS[None] - mean[:, None]
            h = centered[..., None] * inv0[:, None]
        else:
            h = hex8.GAUSS[None, :, :, None] * inv0[:, None]
            h *= (np.linalg.det(j0)[:, None] / weights)[:, :, None, None]
        H = hex8._strain(h)
        weighted = weights[:, :, None, None] * stiffness[:, None]
        amplitudes = -np.linalg.solve(
            hex8._integrate(H, H, weighted),
            hex8._integrate(H, hex8._strain(grad), weighted),
        )

    for end in (~right, right):
        dt = (dx * end[:, :, None]).swapaxes(1, 2)
        rate = dt[:, None] @ grad
        tr = np.trace(rate, axis1=-2, axis2=-1)
        db = hex8._strain(-grad @ rate)
        if enhanced:
            rate0 = dt @ g0
            if enhanced == "centered":
                # Moving either station changes the volume-weighted mean of
                # the parent coordinates, even at fixed Gauss abscissas.
                dmean = np.einsum("eq,eqi->ei", weights * tr, centered) / volume
                dh = -dmean[:, None, :, None] * inv0[:, None] - h @ rate0[:, None]
            else:
                dilation = np.trace(rate0, axis1=-2, axis2=-1)[:, None] - tr
                dh = h * dilation[:, :, None, None] - h @ rate0[:, None]
            # The missing d(amplitudes) term contracts to zero by the
            # equilibrium of the nine element-internal virtual strains.
            db += hex8._strain(dh) @ amplitudes[:, None]
        yield tr, db


def _scatter(station, values, n):
    return np.bincount(station, weights=values, minlength=n)


def _integrals(solid, displacements, stations, dx, n, differentiate):
    """Sum element energies and compliance derivatives across this load batch."""
    energy = np.zeros(n)
    gradient = np.zeros(n)
    for start in range(0, len(solid.cells), 64):
        group = slice(start, start + 64)
        cells = solid.cells[group]
        left = stations[cells[:, 0]]
        u = displacements[:, cells]
        # Remove rigid translations to limit cancellation near a thin tip.
        u -= u.mean(axis=2, keepdims=True)
        v = u.transpose(1, 2, 3, 0).reshape(len(cells), 1, 24, -1)
        strain = solid._b[group] @ v
        d, w = solid._d[group], solid._weights[group]
        stress = d[:, None] @ strain
        work = (strain * stress).sum(axis=(2, 3))
        # Elastic energy is half the work. Split it equally across the cell's two ends.
        share = (w * work).sum(axis=1) / 4
        energy += _scatter(left, share, n) + _scatter(left + 1, share, n)
        if differentiate:
            right = stations[cells] == left[:, None] + 1
            rates = _rates(solid.points[cells], dx[cells], right, d, w, solid.enhanced)
            for side, (trace, db) in enumerate(rates):
                change = work * trace + 2 * ((db @ v) * stress).sum(axis=(2, 3))
                gradient -= _scatter(left + side, (w * change).sum(axis=1), n)
    return energy, gradient


@dataclass
class _Analysis:
    compliance: float
    samples: np.ndarray
    energy: np.ndarray
    gradient: np.ndarray
    mass: float
    mass_gradient: np.ndarray


def _analyze(case, s, loads, *, differentiate):
    mesh, solid, rho = _model(case)
    if (
        loads.ndim != 3
        or len(loads) == 0
        or loads.shape[1:] != mesh.points.shape
        or loads.dtype.kind not in "iuf"
        or not np.isfinite(loads).all()
    ):
        raise ValueError("loads must be finite real (samples, active nodes, 3) nodal forces")
    j, dx = _station_map(mesh, s)
    left = j[mesh.cells[:, 0]]
    mass_per_scale = rho * solid.volumes / (s[left] + s[left + 1])
    dm = _scatter(left, mass_per_scale, len(s)) + _scatter(left + 1, mass_per_scale, len(s))
    if not np.all(dm > 0) or not np.isclose(s @ dm, solid.mass, rtol=1e-12, atol=0):
        raise ArithmeticError("invalid dry mass attribution")

    energy = np.zeros_like(s)
    gradient = np.zeros_like(s)
    samples = np.empty(len(loads))
    for start in range(0, len(loads), 24):
        batch = loads[start : start + 24]
        fields = np.empty((len(batch), *mesh.points.shape))
        for i, load in enumerate(batch):
            fields[i] = solid.static(load)
            samples[start + i] = np.sum(load * fields[i])
        e, g = _integrals(solid, fields, j, dx, len(s), differentiate)
        energy += e
        gradient += g
    energy /= len(samples)
    gradient /= len(samples)
    c = float(np.mean(samples))
    if (
        not np.isfinite(samples).all()
        or not np.isfinite(gradient).all()
        or not np.isclose(c, 2 * energy.sum(), rtol=1e-5, atol=0)
        or np.any(samples < 0)
    ):
        raise ArithmeticError("inconsistent frozen-load virtual work")
    return _Analysis(c, samples, energy, gradient, solid.mass, dm)


def _project(s, dm, g, pinned, lower, upper, move, max_jump):
    """Mass-weighted projection onto the intersection of all feasible changes."""
    zero = np.zeros_like(s)
    free = ~pinned
    if np.count_nonzero(free) < 2 or max_jump == 0:
        return zero, 0
    weights = dm / dm[free].sum()
    weights[pinned] = 0.0
    benefit = -g / dm
    offset = benefit - weights @ benefit
    offset[pinned] = 0.0
    amplitude = np.max(abs(offset))
    if amplitude <= 128 * _EPS * np.max(abs(benefit[free])):
        return zero, 0
    x = (offset / amplitude) * min(move, upper - lower)
    low, high = np.maximum(-move, lower - s), np.minimum(move, upper - s)
    low[pinned] = high[pinned] = 0.0

    # Four projections in Dykstra's algorithm. Each adjacent-pair projection
    # moves the lighter station farther and never moves a pinned endpoint.
    pairs = []
    if max_jump is not None:
        for first in (0, 1):
            i = np.arange(first, len(s) - 1, 2)
            i = i[free[i] | free[i + 1]]
            fraction = dm[i + 1] / (dm[i] + dm[i + 1])
            fraction = np.where(pinned[i], 0.0, np.where(pinned[i + 1], 1.0, fraction))
            pairs.append((i, fraction))
    corrections = [zero.copy() for _ in range(2 + len(pairs))]
    tol = 32 * _EPS * max(s)
    # A long chain of active jumps propagates information by neighbor
    # averaging. Its slowest mode needs O(n^2) sweeps to decay.
    limit = max(10_000, min(200_000, 16 * len(s) ** 2))
    for iteration in range(1, limit + 1):
        change = 0.0
        for k, p in enumerate(corrections):
            y = x + p
            if k == 0:
                z = y - free * (weights @ y)
            elif k == 1:
                z = np.clip(y, low, high)
            else:
                i, fraction = pairs[k - 2]
                gap = (s[i] + y[i]) - (s[i + 1] + y[i + 1])
                excess = gap - np.clip(gap, -max_jump, max_jump)
                z = y.copy()
                z[i] -= fraction * excess
                z[i + 1] += (1 - fraction) * excess
            change = max(change, float(np.max(abs(x - z))))
            corrections[k] = y - z
            x = z
        if change <= tol:
            x = np.clip(x, low, high)
            if abs(dm @ x) <= 128 * _EPS * (dm @ s) and (
                max_jump is None or np.max(abs(np.diff(s + x))) <= max_jump + 2 * tol
            ):
                return x, iteration
    raise ArithmeticError(f"station projection failed to converge within {limit} sweeps")


def _search(case, loads, s, delta, initial, lower, upper):
    slope = float(initial.gradient @ delta)
    tol = 1e-10 * initial.compliance
    if slope >= -tol:
        return s, initial, "stationary", 0.0, []
    trials = []
    for backtracks in range(13):
        a = 0.5**backtracks
        candidate = np.clip(s + a * delta, lower, upper)
        new = replace(case, section_thickness_scale=tuple(candidate.tolist()))
        result = _analyze(new, candidate, loads, differentiate=False)
        if not np.isclose(result.mass, initial.mass, rtol=1e-12, atol=0.0):
            raise ArithmeticError("trial shape changed total physical dry mass")
        trials.append(dict(factor=a, compliance_J=result.compliance, mass_kg=result.mass))
        if initial.compliance - result.compliance >= max(tol, -1e-4 * a * slope):
            return candidate, result, "improved", a, trials
    return s, initial, "line_search_exhausted", 0.0, trials


def step(case, loads, *, lower=0.70, upper=1.30, move=0.10, max_jump=0.30, fixed=()):
    """Redistribute wing thickness at constant physical dry mass.

    Loads in N must have shape (samples, active nodes, 3) on the original
    clamped solid after any permanent pockets. The objective is the mean
    of f.T @ u in J over samples. Each sample uses full dry linear statics.
    Use the returned after list as the next WingCase.section_thickness_scale.
    A new coupled run is needed to evaluate the updated aerodynamic loads.
    """
    s, pinned, lower, upper, move, max_jump = _controls(case, lower, upper, move, max_jump, fixed)
    f = np.asarray(loads)
    start = _analyze(case, s, f, differentiate=True)
    dm, g = start.mass_gradient, start.gradient
    delta, sweeps = _project(s, dm, g, pinned, lower, upper, move, max_jump)
    after, end, status, factor, trials = _search(case, f, s, delta, start, lower, upper)
    fraction = 1 - end.compliance / start.compliance if start.compliance else 0.0
    change = after - s
    stations = [
        dict(
            index=i,
            span_m=float(case.span_m * i / (len(s) - 1)),
            fixed=bool(pinned[i]),
            before=float(s[i]),
            after=float(after[i]),
            mass_before_kg=float(dm[i] * s[i]),
            mass_after_kg=float(end.mass_gradient[i] * after[i]),
            mass_change_kg=float(dm[i] * change[i]),
            benefit_J_per_kg=float(-g[i] / dm[i]),
            gradient_J=float(g[i]),
            energy_before_J=float(start.energy[i]),
            energy_after_J=float(end.energy[i]),
        )
        for i in range(len(s))
    ]
    return dict(
        status=status,
        before=s.tolist(),
        after=after.tolist(),
        mass_before_kg=start.mass,
        mass_after_kg=end.mass,
        compliance_before_J=start.compliance,
        compliance_after_J=end.compliance,
        sample_compliance_before_J=start.samples.tolist(),
        sample_compliance_after_J=end.samples.tolist(),
        relative_improvement=fraction,
        gradient_J=g.tolist(),
        mass_gradient_kg=dm.tolist(),
        predicted_change_J=float(g @ change),
        redistributed_kg=float(dm @ np.maximum(0, change)),
        projection_sweeps=sweeps,
        line_search_factor=factor,
        trials=trials,
        stations=stations,
    )
