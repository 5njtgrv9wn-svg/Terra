"""Implicit partitioned coupling at a common physical time.

Fluids implement a transaction. trial() always starts from the committed
state, validates the candidate and returns integrated forces ON THE SOLID.
rollback() discards all candidates. commit() is a no-fail buffer swap.
The structural trial is a pure function of the same starting state and load.
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Integral, Real
from typing import Optional, Protocol

import numpy as np
from scipy.sparse import csr_matrix

from .acoustics import Duct
from .cavity import Cavity
from .enclosed import Enclosed
from .interface import FlowAdapter, Interface, vectors
from .sharp import LinkBoundary
from .solid import State


class Flow(Protocol):
    dt: float
    step: int

    def trial(self, positions, velocities, areas) -> np.ndarray: ...
    def rollback(self) -> None: ...
    def commit(self) -> None: ...


@dataclass(frozen=True)
class Region:
    """One independent fluid domain. Group all its wall faces in one Interface."""

    name: str
    flow: Flow
    surface: Interface


@dataclass(frozen=True)
class Controls:
    max_iter: int = 40
    rtol: float = 1e-6
    displacement_atol: float = 1e-12  # m
    velocity_atol: float = 1e-9  # m/s
    force_atol: float = 1e-10  # N/marker
    omega: float = 0.75
    omega_min: float = 0.01
    omega_max: float = 1.0

    def __post_init__(self):
        if type(self.max_iter) is not int or self.max_iter < 2:
            raise ValueError("at least two iterations are required to check the loads")
        if (
            not all(np.isfinite(v) and v > 0 for v in vars(self).values())
            or not (self.omega_min <= self.omega <= self.omega_max <= 2)
            or self.rtol >= 1
        ):
            raise ValueError("invalid tolerances or relaxation bounds")


class ConvergenceError(RuntimeError):
    def __init__(self, step, history):
        self.step = step
        self.history = history
        super().__init__(
            f"FSI step {step} failed after {len(history)} trials, "
            f"last tolerance ratio {history[-1]['ratio']:.5g}. No step accepted."
        )


@dataclass(frozen=True)
class Accepted:
    step: int
    time: float
    state: object
    force: np.ndarray
    marker_forces: dict
    history: list
    power_defect: dict  # W, includes the last finite motion mismatch
    interval_change: Optional[np.ndarray] = None

    def work_force(self, last):
        """Nodal force conjugate to the displacement increment.

        This averages endpoint loads and counts each new fluid impulse
        per second exactly once, even when several clocks are represented.
        """
        pair = last + self.force
        if self.interval_change is not None:
            pair = pair + self.interval_change
        return 0.5 * pair

    def work(self, old, last):
        """Signed structural work for mixed endpoint and interval loads."""
        return np.sum(self.work_force(last) * (self.state.u - old.u))


def _linf(a):
    return float(np.max(np.abs(a)))


def _owner(flow):
    return getattr(flow, "terra_transaction_owner", flow)


def _valid_dt(dt):
    return isinstance(dt, Real) and not isinstance(dt, bool) and isfinite(dt) and dt > 0


def _same_dt(dt, other):
    return _valid_dt(other) and isclose(dt, other, rel_tol=1e-12)


def _accepted_state(state, dynamics):
    """Detach one structural time station from reusable participant scratch."""
    if type(state) is State:
        saved = State(*(np.array(x, copy=True) for x in (state.u, state.v, state.a)))
        arrays = (saved.u, saved.v, saved.a)
    else:
        # Preserve generalized coordinates and any nested state (e.g. shell
        # geometry). A custom state may hold references to the model itself.
        memo = {id(dynamics): dynamics, id(dynamics.solid): dynamics.solid}
        saved = deepcopy(state, memo)
        arrays = (v for k, v in memo.items() if isinstance(v, np.ndarray) and id(v) != k)
    for a in arrays:
        a.setflags(write=False)
    return saved


def _same_acoustic_wall(bound, surface):
    """Match the stored acoustic trace to the structural wall in marker order."""
    if bound is None:
        return False
    if bound is surface:
        return True
    # The pressure solver precomputes its area vectors and marker indices.
    # Matching geometry alone can still load the wrong coincident nodes.
    return (
        np.array_equal(bound.reference, surface.reference)
        and np.array_equal(bound.area, surface.area)
        and np.array_equal(bound.normal, surface.normal)
        and bound.H.shape == surface.H.shape
        and (csr_matrix(bound.H) != csr_matrix(surface.H)).nnz == 0
    )


def _check_acoustic_start(region, u):
    """Check every acoustic pressure DOF, allowing roundoff in volume strain."""
    fluid = region.flow
    swept = fluid._sweep(region.surface.H @ u)
    volume = fluid.area * fluid.dz if isinstance(fluid, Duct) else fluid._weights
    if np.any(np.abs(swept - fluid._swept) > 32 * np.finfo(float).eps * volume):
        raise ValueError(
            f"initial wall displacement mismatch on {region.name}, "
            "initialize the fluid with d0=surface.H @ state.u"
        )


def _ratio(error, a, b, tol, rtol):
    return _linf(error) / (tol + rtol * max(_linf(a), _linf(b)))


def _aitken(omega, last, current, controls):
    if last is None:
        return omega
    d = current - last
    denominator = np.sum(d * d)
    if denominator <= np.finfo(float).tiny:
        return omega
    new = -omega * np.sum(last * d) / denominator
    return min(controls.omega_max, max(controls.omega_min, float(new)))


class Coupled:
    """Advance one solid and any number of independent fluids together.

    At construction, `step` is the number of accepted steps, including any
    rigid fluid spin-up. Dynamics must expose .dt, .solid.points and
    trial(state, force). `state` has u, v, a arrays of shape (n_nodes, 3).
    Supply `predictor_force` at construction for an implicit structural
    predictor using the last accepted total load, including after restart.
    """

    def __init__(
        self,
        dynamics,
        state,
        regions,
        *,
        controls=Controls(),
        step=0,
        validate_displacement=None,
        predictor_force=None,
    ):
        if not _valid_dt(dynamics.dt):
            raise ValueError("invalid time step")
        if type(step) is not int or step < 0:
            raise ValueError("invalid starting step")
        self.dt = float(dynamics.dt)
        self.dynamics = dynamics
        self.step = step
        self.controls = controls
        self.regions = tuple(regions)
        self.state = state
        self._n = len(dynamics.solid.points)
        self._validate(state)
        self._predictor_force = (
            None
            if predictor_force is None
            else vectors(predictor_force, self._n, "predictor force").copy()
        )
        # A geometric constraint must be a pure check. It may reject either a
        # proposed wall or the converged structural endpoint before any commit.
        self.validate_displacement = validate_displacement
        if validate_displacement is not None:
            validate_displacement(state.u)
        names = set()
        solvers = set()
        self._owners = tuple(_owner(r.flow) for r in self.regions)
        if not self.regions:
            raise ValueError("coupling requires at least one fluid")
        for r, owner in zip(self.regions, self._owners):
            identities = {id(r.flow), id(owner)}
            if not r.name or r.name in names or owner is None or solvers & identities:
                raise ValueError("distinct region names and fluid instances required")
            names.add(r.name)
            solvers.update(identities)
            if not np.array_equal(r.surface.points, dynamics.solid.points):
                raise ValueError("interface must use the same structural nodes")
            if isinstance(r.flow, Enclosed) and r.surface is not r.flow.surface:
                raise ValueError(f"use the interior solver's triangular wall for region {r.name}")
            if isinstance(r.flow, (Duct, Cavity)) and not _same_acoustic_wall(
                r.flow.surface, r.surface
            ):
                raise ValueError(f"use the acoustic solver's wall mapping for region {r.name}")
        self._impulse = tuple(
            r
            for r in self.regions
            if isinstance(r.flow, (Enclosed, LinkBoundary)) and r.flow.time_scheme == "impulse"
        )
        if self._impulse and not callable(getattr(self.dynamics, "trial_interval", None)):
            raise ValueError("impulse exchange requires a structural trial_interval method")
        self._check_clocks()

    def _validate(self, state):
        for key in ("u", "v", "a"):
            vectors(getattr(state, key), self._n, key)

    def _check_clocks(self):
        if not _same_dt(self.dt, self.dynamics.dt):
            raise ValueError("clock mismatch on structural dynamics")
        for r, owner in zip(self.regions, self._owners):
            if _owner(r.flow) is not owner:
                raise ValueError(f"fluid transaction owner changed on {r.name}")
            # Some built-in wall adapters cache dt. Check the actual grid too.
            flow = r.flow
            while True:
                step = flow.step
                if (
                    not _same_dt(self.dt, flow.dt)
                    or not isinstance(step, Integral)
                    or isinstance(step, bool)
                    or step != self.step
                ):
                    raise ValueError(f"clock mismatch on {r.name}")
                if not isinstance(flow, FlowAdapter):
                    break
                flow = flow.flow
            # At later steps the fluid owns its exact last wall iterate,
            # which can differ from the accepted solid by the FSI tolerance.
            if self.step == 0 and isinstance(r.flow, (Duct, Cavity)):
                _check_acoustic_start(r, self.state.u)

    @property
    def time(self):
        return self.step * self.dt

    def advance(self, external=None):
        """Solve t[n+1] with optional prescribed nodal force evaluated at t[n+1].

        Failed steps, including a single fluid refusing its candidate, leave
        *all* solvers at t[n]. A participant's commit must never do numerical
        work, validation or I/O. These belong in its reversible trial phase.
        """
        self._check_clocks()
        ext = (
            np.zeros((self._n, 3))
            if external is None
            else vectors(external, self._n, "external forces")
        )
        try:
            result = self._iterate(ext)
            # A mutable custom state can even rebind u, v or a. Keep a
            # separate record for the next step, sharing read-only arrays.
            committed = copy(result.state)
            predictor = None if self._predictor_force is None else result.force.copy()
            if self.validate_displacement is not None:
                self.validate_displacement(result.state.u)
            self._check_clocks()
        except BaseException:
            for region in self.regions:
                region.flow.rollback()
            raise
        for region in self.regions:
            region.flow.commit()
        self.step, self.state = result.step, committed
        self._predictor_force = predictor
        return result

    def _iterate(self, ext):
        c, old, dt = self.controls, self.state, self.dt
        # Both predictors preserve the average-acceleration kinematic
        # relation. Relax displacement and velocity with the same weight.
        if self._predictor_force is None:
            v = old.v + dt * old.a
            u = old.u + (dt / 2) * (old.v + v)
        else:
            # High modes excited by an initial pressure jump can make a
            # constant-acceleration extrapolation geometrically inadmissible.
            guess = self.dynamics.trial(old, self._predictor_force)
            self._validate(guess)
            # A pure predictor can return old itself or reuse trial scratch.
            # Aitken relaxation below must write only to our own buffers.
            u = np.array(guess.u, dtype=float, copy=True)
            v = np.array(guess.v, dtype=float, copy=True)
        omega = c.omega
        history = []
        prev_r, previous = None, {}
        # The new interval force replaces the last one at the start of
        # this step only. A failed or repeated trial never shifts the load history.
        held = {r.name: (r.surface.H @ old.v, r.flow.forces()) for r in self._impulse}
        for it in range(1, c.max_iter + 1):
            if self.validate_displacement is not None:
                self.validate_displacement(u)
            total = ext.copy()
            forces = {}
            for r in self.regions:
                wall = r.surface.wall(u, v)
                # Linearized domains can use H u directly. This preserves
                # the small change of volume near a pressure zero crossing.
                incremental = getattr(r.flow, "trial_displacement", None)
                if r.name in held:
                    mean_velocity = 0.5 * (held[r.name][0] + wall.velocity)
                    force = r.flow.trial(wall.position, mean_velocity, wall.area)
                elif incremental is None:
                    force = r.flow.trial(wall.position, wall.velocity, wall.area)
                else:
                    force = incremental(r.surface.H @ u, wall.velocity, wall.area)
                f = vectors(force, r.surface.count, "fluid reactions").copy()
                total += r.surface.distribute(f)
                forces[r.name] = f
            interval_change = None
            if held:
                interval_change = np.zeros_like(total)
                for r in self._impulse:
                    interval_change += r.surface.distribute(forces[r.name] - held[r.name][1])
                new = self.dynamics.trial_interval(old, total, interval_change)
            else:
                new = self.dynamics.trial(old, total)
            self._validate(new)
            du, dv = new.u - u, new.v - v
            residual, errors = [], {}
            worst = 0.0
            for r in self.regions:
                H = r.surface.H
                ru, rv = H @ du, H @ dv
                # Scale displacement with this step's motion, not the static offset.
                um = H @ (u - old.u)
                vm = H @ v
                f = forces[r.name]
                ratio_u = _ratio(ru, um, um + ru, c.displacement_atol, c.rtol)
                ratio_v = _ratio(rv, vm, vm + rv, c.velocity_atol, c.rtol)
                ratio_f = None
                if it > 1:
                    prev = previous[r.name]
                    ratio_f = _ratio(f - prev, f, prev, c.force_atol, c.rtol)
                worst = max(worst, ratio_u, ratio_v, ratio_f or 0.0)
                errors[r.name] = {
                    "u_m": _linf(ru),
                    "v_m_s": _linf(rv),
                    "f_N": None if it == 1 else _linf(f - prev),
                    "ratio_u": ratio_u,
                    "ratio_v": ratio_v,
                    "ratio_f": ratio_f,
                }
                residual.extend(((2 / dt * ru).ravel(), rv.ravel()))
            current = np.concatenate(residual)
            if not np.isfinite(worst) or not np.isfinite(current).all():
                raise FloatingPointError("nonfinite coupled residual")
            omega = _aitken(omega, prev_r, current, c)
            history.append({"iteration": it, "omega": omega, "ratio": worst, "regions": errors})
            if it >= 2 and worst <= 1:
                power = {
                    r.name: float(np.sum(forces[r.name] * (r.surface.H @ dv)))
                    * (0.5 if r.name in held else 1.0)
                    for r in self.regions
                }
                return Accepted(
                    self.step + 1,
                    (self.step + 1) * dt,
                    _accepted_state(new, self.dynamics),
                    total,
                    forces,
                    history,
                    power,
                    interval_change,
                )
            u += omega * du
            v += omega * dv
            prev_r, previous = current, forces
        raise ConvergenceError(self.step + 1, history)
