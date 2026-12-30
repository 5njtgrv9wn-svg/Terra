"""Mechanical excitation of the spring support, independent of inlet flow."""

from __future__ import annotations

import math

import numpy as np


def parse(case):
    given = case.root_pulse
    if given is None:
        return None
    if case.mount is None:
        raise ValueError("root_pulse applies to the moving spring support")
    fields = {"start_s", "duration_s", "down_N", "nose_up_Nm"}
    if (
        not isinstance(given, dict)
        or set(given) - fields
        or not {"start_s", "duration_s"} <= set(given)
    ):
        raise ValueError("specify start_s, duration_s and down_N or nose_up_Nm in root_pulse")
    values = {"down_N": 0.0, "nose_up_Nm": 0.0, **given}
    if not all(type(v) in (float, int) and np.isfinite(v) for v in values.values()):
        raise ValueError("root_pulse parameters must be finite numbers")
    if values["start_s"] < 0 or values["duration_s"] < 4 * case.dt * (1 - 1e-13):
        raise ValueError("root_pulse requires a nonnegative start and at least four time steps")
    if not values["down_N"] and not values["nose_up_Nm"]:
        raise ValueError("provide a nonzero root_pulse load")
    return {k: float(v) for k, v in values.items()}


class SupportPulse:
    """Fixed vertical nodal loads with given resultant and reference moment.

    The two constraints are imposed exactly on the root plane. Minimum
    Euclidean norm distributes the load over the entire mount. The elastic
    modes vanish there. Under rotation these are dead loads in global z.
    """

    def __init__(self, case, mesh):
        p = case.root_pulse
        self.dt = case.dt
        self.start = p["start_s"]
        self.duration = p["duration_s"]
        nodes = mesh.indices[:, 0, :].ravel()
        if np.any(nodes < 0) or len(np.unique(nodes)) != len(nodes):
            raise ValueError("the root pulse requires a complete root section")
        self.pivot = np.array([case.mount["x_ea"] * case.chord_m, 0.0, 0.0])
        x = (mesh.points[nodes, 0] - self.pivot[0]) / case.chord_m
        mapping = np.vstack((-np.ones_like(x), -x))
        target = np.array([p["down_N"], p["nose_up_Nm"] / case.chord_m])
        self.peak = np.zeros_like(mesh.points)
        self.peak[nodes, 2] = mapping.T @ np.linalg.solve(mapping @ mapping.T, target)
        self.peak.setflags(write=False)

    def amplitude(self, step):
        s = (step * self.dt - self.start) / self.duration
        return math.sin(math.pi * s) ** 2 if 0 < s < 1 else 0.0

    def load(self, step):
        return self.amplitude(step) * self.peak

    def observe(self, result, points, old, external):
        """Return the work of the external actuator over this accepted step."""
        last = self.load(result.step - 1)
        work = 0.5 * np.sum((external + last) * (result.state.u - old.u))
        arm = points + result.state.u - self.pivot
        return last, dict(
            pulse_fraction=self.amplitude(result.step),
            pulse_down_N=-external[:, 2].sum(),
            pulse_nose_up_Nm=-np.dot(arm[:, 0], external[:, 2]),
            pulse_work_J=work,
        )
