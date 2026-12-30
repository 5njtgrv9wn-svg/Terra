"""Time-resolved load paths at all eight integration points of each Hex8.

Storage is proportional to the mesh size. No nonlinear trial is sampled.
Cell peak times can differ. Only the separate critical state is simultaneous.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .output import sha256
from .solid_hex import von_mises


class CellEnvelope:
    def __init__(self, solid, ids=None):
        self.solid = solid
        n = len(solid.cells)
        self.ids = np.arange(n) if ids is None else np.asarray(ids)
        if (
            self.ids.shape != (n,)
            or self.ids.dtype.kind not in "iu"
            or self.ids.min() < 0
            or np.unique(self.ids).size != n
        ):
            raise ValueError("supply one unique original ID per cell")
        self.start = self.last = None
        self.previous = None
        self.integral = np.zeros(n)
        self.high_density = np.zeros(n)
        self.vm = np.full(n, -np.inf)
        self.steps = np.zeros(n, dtype=np.int64)
        self.gauss = np.zeros(n, dtype=np.int8)
        self.critical = None

    def observe(self, step, u, load, *, elastic=None, finite=None):
        """Add exactly one accepted endpoint. Returns the current critical location."""
        if type(step) is not int or step < 1 or (self.last is not None and step != self.last + 1):
            raise ValueError("step numbers must be positive and consecutive")
        solid = self.solid
        elastic = u if elastic is None else elastic
        if finite is None:
            eps, stress, weights = solid.gauss(elastic)
            energy = 0.5 * np.einsum("eqi,eqi,eq->e", stress, eps, weights)
        else:
            q = finite.gauss(u)
            stress = q.cauchy[..., [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
            energy = q.energy
        vm = von_mises(stress)
        if not np.isfinite(vm).all() or not np.isfinite(energy).all() or np.any(energy < 0):
            raise ValueError("invalid cell stress or strain energy")
        density = energy / solid.volumes
        peak = vm.max(axis=1)
        if self.start is None:
            self.start = step
        else:
            self.integral += 0.5 * (density + self.previous)
        self.previous = density
        self.last = step
        np.maximum(self.high_density, density, out=self.high_density)
        changed = peak > self.vm
        self.steps[changed] = step
        self.gauss[changed] = vm.argmax(axis=1)[changed]
        self.vm[changed] = peak[changed]
        k = int(peak.argmax())
        observation = dict(
            cell_stress_Pa=float(peak[k]),
            stress_cell_id=int(self.ids[k]),
            stress_gauss=int(vm[k].argmax()),
            cell_energy_J=float(energy.sum()),
        )
        if self.critical is None or peak[k] > self.critical["stress_Pa"]:
            self.critical = dict(
                step=step,
                cell=k,
                cell_id=int(self.ids[k]),
                stress_Pa=float(peak[k]),
                gauss=observation["stress_gauss"],
                stress_components_Pa=stress[k, observation["stress_gauss"]].copy(),
                u=np.array(u, copy=True),
                u_elastic=np.array(elastic, copy=True),
                force=np.array(load, copy=True),
                peak_von_mises=peak.copy(),
                energy_density=density.copy(),
            )
        return observation

    def write(self, directory):
        if self.start is None:
            raise ValueError("no accepted endpoints")
        state = self.critical
        count = self.last - self.start + 1
        mean = self.integral / (count - 1) if count > 1 else self.previous
        np.savez_compressed(
            Path(directory) / "envelope.npz",
            cell_ids=self.ids,
            first_step=self.start,
            last_step=self.last,
            mean_density_J_m3=mean,
            max_density_J_m3=self.high_density,
            max_stress_Pa=self.vm,
            step_at_max=self.steps,
            gauss_at_max=self.gauss,
            **{"critical_" + k: v for k, v in state.items()},
        )
        return dict(
            first_step=self.start,
            last_step=self.last,
            archive_sha256=sha256(Path(directory) / "envelope.npz"),
            accepted_steps=count,
            peak_stress_Pa=state["stress_Pa"],
            stress_cell_id=state["cell_id"],
            stress_step=state["step"],
            stress_gauss=state["gauss"],
            mean_cell_energy_J=float(mean @ self.solid.volumes),
        )


def load_envelope(folder, data, report):
    """Check compact ordering, step coverage and consistency with saved frames."""
    path = Path(folder) / "envelope.npz"
    if "archive_sha256" in report and sha256(path) != report["archive_sha256"]:
        raise ValueError("inconsistent per-step cell envelope checksum")
    with np.load(path, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    cells = data["cell_ids"]
    volume = data["volume"]
    stress, mean = a["max_stress_Pa"], a["mean_density_J_m3"]
    times, gauss = a["step_at_max"], a["gauss_at_max"]
    i, j = report["first_step"], report["last_step"]
    k = int(a["critical_cell"])
    if (
        not np.array_equal(a["cell_ids"], cells)
        or (int(a["first_step"]), int(a["last_step"])) != (i, j)
        or report["accepted_steps"] != j - i + 1
        or i < 1
        or i > j
        or data["step"][0] != i
        or data["step"][-1] != j
        or any(x.shape != cells.shape for x in (times, gauss, mean, stress, a["max_density_J_m3"]))
        or not np.all(np.isfinite(stress))
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(a["max_density_J_m3"]))
        or np.min(stress) < 0
        or np.min(mean) < 0
        or np.any(mean > a["max_density_J_m3"] * (1 + 1e-10))
        or times.dtype.kind not in "iu"
        or np.min(times) < i
        or np.max(times) > j
        or gauss.dtype.kind not in "iu"
        or np.min(gauss) < 0
        or np.max(gauss) > 7
        or not (0 <= k < len(cells))
        or not (cells[k] == a["critical_cell_id"] == report["stress_cell_id"])
        or not (times[k] == a["critical_step"] == report["stress_step"])
        or not (gauss[k] == a["critical_gauss"] == report["stress_gauss"])
        or not (stress.max() == stress[k] == a["critical_stress_Pa"] == report["peak_stress_Pa"])
        or not np.isclose(
            von_mises(a["critical_stress_components_Pa"]), stress[k], rtol=1e-11, atol=1e-12
        )
        or not np.isclose(mean @ volume, report["mean_cell_energy_J"], rtol=1e-11, atol=1e-20)
        or np.any(data["peak_von_mises"].max(axis=0) > stress * (1 + 1e-10) + 1e-10)
        or np.any(data["energy_density"].max(axis=0) > a["max_density_J_m3"] * (1 + 1e-10) + 1e-15)
    ):
        raise ValueError("inconsistent per-step cell envelope")
    return a
