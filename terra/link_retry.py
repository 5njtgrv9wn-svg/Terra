"""Optional event handling for an oscillating sharp-wall classification.

A discrete change of the fluid cell set can make the endpoint map discontinuous.
Try the unmodified equation first. If its final trials repeatedly cross a grid
event, retry the same physical step with one fixed geometry for ray casting.
The fluid still uses the current velocity iterate. A separate geometric error
bound must pass before the only commit. The following step starts in exact mode.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .coupling import ConvergenceError, Coupled
from .output import save_json
from .sharp import LinkBoundary

# An absolute per-coordinate bound in fractions of one *fluid* spacing.
MAX_GAP_DX = 1.0e-5
_TOPOLOGY = ("links", "solid_sites", "covered_sites", "uncovered_sites", "fallback_links")


class EventBoundary(LinkBoundary):
    """Retain the recent, already checked positions and trial topology counts."""

    def __init__(self, flow, skin, *, time_scheme="endpoint", previous=None):
        super().__init__(flow, skin, time_scheme=time_scheme, previous=previous)
        self.reset()

    def reset(self):
        self.fixed = None
        self.positions = deque(maxlen=12)
        self.signatures = deque(maxlen=12)

    def trial(self, positions, velocities, areas):
        if self.fixed is not None:
            return super().trial(self.fixed, velocities, areas)
        force = super().trial(positions, velocities, areas)
        diag = self.flow.diagnostics()
        self.positions.append(positions.copy())
        self.signatures.append(tuple(int(diag[k]) for k in _TOPOLOGY))
        return force

    def recurrent(self):
        """Require a return to a previous classification, not a single crossing."""
        visited = set()
        previous = None
        for s in self.signatures:
            if s != previous and s in visited:
                return True
            visited.add(s)
            previous = s
        return False


class EventCoupled(Coupled):
    """One optional sharp wing retry after a complete rollback of all participants."""

    def _iterate(self, ext):
        step = super()._iterate(ext)
        region = self.regions[0]
        wall = region.flow
        if wall.fixed is None:
            return step
        # This code runs inside Coupled.advance's reversible phase. A
        # discrepancy in the rerun invalidates *every* participant's trial.
        expected = region.surface.reference + region.surface.H @ step.state.u
        delta = wall.fixed - expected
        gap_dx = float(np.max(np.abs(delta)) / wall.flow.dx)
        f = step.marker_forces[region.name]
        self.retry.update(
            retry_iterations=len(step.history),
            retry_ratio=step.history[-1]["ratio"],
            geometry_gap_dx=gap_dx,
            location_work_bound_J=float(np.sum(np.abs(delta * f))),
            moment_defect_Nm=float(np.linalg.norm(np.cross(delta, f).sum(axis=0))),
            power_defect_W=step.power_defect[region.name],
        )
        if not np.isfinite(gap_dx) or gap_dx > MAX_GAP_DX:
            raise ValueError(f"sharp-wall retry mismatch {gap_dx:.5g} exceeds {MAX_GAP_DX:g} dx")
        return step

    def advance(self, external=None, *, path=None):
        region = self.regions[0]
        wall = region.flow
        # Only the exterior may freeze its ray-casting geometry. Every other
        # region rolls back and repeats the full implicit pressure exchange.
        from .cavity import Cavity
        from .enclosed import Enclosed

        if not isinstance(wall, EventBoundary) or any(
            not isinstance(r.flow, (Cavity, Enclosed)) for r in self.regions[1:]
        ):
            raise TypeError("event recovery requires one sharp wing boundary")
        self.retry = None
        wall.reset()
        try:
            return super().advance(external)
        except ConvergenceError as exc:
            if not wall.recurrent():
                raise
            late = exc.history[-len(wall.signatures) :]
            index = min(
                range(len(late)),
                key=lambda i: late[i]["regions"][region.name]["u_m"],
            )
            wall.fixed = wall.positions[index]
            self.retry = dict(
                step=exc.step,
                rejected_iterations=len(exc.history),
                selected_iteration=late[index]["iteration"],
                signatures=[dict(zip(_TOPOLOGY, sig)) for sig in wall.signatures],
                rejected=exc.history,
                gap_limit_dx=MAX_GAP_DX,
                accepted=False,
            )
        try:
            result = super().advance(external)
        except Exception as exc:
            self.retry["error"] = str(exc)
            if path is not None:
                save_json(path / f"retry-{self.retry['step']:08d}.json", self.retry)
            raise
        self.retry["accepted"] = True
        if path is not None:
            save_json(path / f"retry-{result.step:08d}.json", self.retry)
        return result

    def record(self, row, score):
        record = self.retry or {}
        row["discarded_trials"] = record.get("rejected_iterations", 0)
        for name in ("geometry_gap_dx", "location_work_bound_J", "moment_defect_Nm"):
            row[name] = record.get(name, 0.0)
            score["max_" + name] = max(score.get("max_" + name, 0.0), row[name])
        score["retried_steps"] = score.get("retried_steps", 0) + int(bool(record))
        score["discarded_trials"] = score.get("discarded_trials", 0) + row["discarded_trials"]
