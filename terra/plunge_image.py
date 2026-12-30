"""Root-plane reflection for a half-wing sensitivity in periodic water.

The physical sheet occupies 0 < y <= s. Reflect its material motion into
the same fluid. A symmetric solution has no normal velocity at the root.
The projection does not enforce symmetry on the fluid state itself, so
measure departure from reflection symmetry in loads and saved sections.
"""

import numpy as np

from .interface import FlowAdapter, vectors

REFLECTION = np.array([1.0, -1.0, 1.0])
IMAGE_HISTORY = ("image_even_N", "image_odd_N", "image_half_lift_split_N", "image_work_defect_J")
IMAGE_FIELDS = ("image_velocity", "image_pressure", "root_velocity_y")


def root_index(case):
    """Return twice the exact root index, allowing a plane between two sites."""
    _, ny, _ = case.flow_options["shape"]
    j = -2 * case.flow_options["origin"][1] / case.dx
    if abs(j - round(j)) > 1.0e-10:
        raise ValueError(
            "a reflected root must pass through a grid layer or halfway between layers"
        )
    if ny * case.dx <= 2 * case.plate.span_m + 1.0e-10 * case.dx:
        raise ValueError("reflected wing tips touch or overlap their periodic neighbors")
    return int(round(j))


class RootImage(FlowAdapter):
    """Map one reversible fluid trial to one independent half of the structure."""

    def __init__(self, flow, case):
        self.flow = flow
        self.dt, self.dx, self.shape = flow.dt, flow.dx, flow.shape
        self.j2 = root_index(case)
        self._pending = self._accepted = None

    @property
    def step(self):
        return self.flow.step

    def trial(self, positions, velocities, areas):
        try:
            return self._trial(positions, velocities, areas)
        except BaseException:
            self.rollback()
            raise

    def _trial(self, positions, velocities, areas):
        self._pending = None
        n = len(areas)
        x = vectors(positions, n, "physical marker positions")
        v = vectors(velocities, n, "physical marker velocities")
        if np.any(x[:, 1] <= 0) or np.any(x[:, 1] >= self.shape[1] * self.dx / 2):
            raise ValueError("a reflected marker left its open half-domain")
        both = self.flow.trial(
            np.concatenate((x, x * REFLECTION)),
            np.concatenate((v, v * REFLECTION)),
            np.concatenate((areas, areas)),
        )
        # The force on the independent structural half is the adjoint of
        # the paired velocity map, divided by two for the paired structure.
        plus, minus = both[:n], both[n:] * REFLECTION
        even = 0.5 * (plus + minus)
        odd = 0.5 * (plus - minus)
        diag = dict(self.flow.diagnostics())
        diag["ib_body_work"] *= 0.5
        diag["ib_fluid_energy_change"] *= 0.5
        diag.update(
            force=tuple(even.sum(axis=0)),
            image_even_N=np.linalg.norm(even),
            image_odd_N=np.linalg.norm(odd),
            image_half_lift_split_N=odd[:, 2].sum(),
            image_work_defect_J=diag["ib_body_work"] - self.dt * np.sum(even * v),
        )
        self._pending = diag
        return even

    def diagnostics(self):
        data = self._pending if self._pending is not None else self._accepted
        if data is None:
            raise RuntimeError("no reflected trial or committed diagnostics available")
        return dict(data)

    def commit(self):
        self.flow.commit()
        self._accepted, self._pending = self._pending, None

    def rollback(self):
        self.flow.rollback()
        self._pending = None

    def probes(self, indices):
        return self.flow.probes(indices)

    def image_fields(self):
        """Raw partner velocities, pressure, and signed normal velocity at y=0."""
        nx, ny, nz = self.shape
        i, k = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
        idx = np.column_stack((i.ravel(), np.zeros(i.size, dtype=int), k.ravel()))

        def layers(js):
            values = []
            for j in sorted(set(js)):
                idx[:, 1] = j % ny
                values.append(self.probes(idx))
            return values

        partner = layers([self.j2 - (ny - 1) // 2, self.j2 - ny // 2])
        root = layers([self.j2 // 2, (self.j2 + 1) // 2])
        return dict(
            image_velocity=np.mean([r["velocity"] for r in partner], axis=0).reshape(nx, nz, 3),
            image_pressure=np.mean([r["pressure"] for r in partner], axis=0).reshape(nx, nz),
            root_velocity_y=np.mean([r["velocity"][:, 1] for r in root], axis=0).reshape(nx, nz),
        )


def image_report(c, history, frames):
    """Integrated force parity plus sampled velocity and pressure differences."""
    even = np.linalg.norm(history["image_even_N"])
    odd = np.linalg.norm(history["image_odd_N"])
    if even == 0 and odd:
        raise ValueError("reflected marker forces contain no symmetric component")
    peak_v = peak_p = leak = 0.0
    for frame in frames:
        dv = frame["velocity"] - frame["image_velocity"] * REFLECTION
        dp = frame["pressure"] - frame["image_pressure"]
        peak_v = max(peak_v, np.linalg.norm(dv, axis=-1).max())
        peak_p = max(peak_p, abs(dp).max())
        leak = max(leak, abs(frame["root_velocity_y"]).max())
    return dict(
        force_odd_over_even=odd / even if even else 0.0,
        peak_half_lift_split_CL=np.max(abs(history["image_half_lift_split_N"])) / c.lift_unit_N,
        peak_fold_work_error_J=np.max(abs(history["image_work_defect_J"])),
        sampled_peak_velocity_defect_U=peak_v / c.reference_speed_m_s,
        sampled_peak_pressure_defect_Cp=peak_p / (0.5 * c.rho_kg_m3 * c.reference_speed_m_s**2),
        sampled_peak_root_normal_U=leak / c.reference_speed_m_s,
    )
