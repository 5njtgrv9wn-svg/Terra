"""Elastic design with a volume or dry mass budget and frozen nodal loads.

The objective is a weighted sum of static compliances. Change the loads
between steps to reanalyse a new flow. The derivatives inside a step hold
these loads fixed. See docs/topology.md for interpolation and limitations.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .budget import Budget
from .mesh import SIDES
from .solid import Solid, _array, _freeze, _restrained


def _mask(values, size, name):
    if values is None:
        return np.zeros(size, dtype=bool)
    a = np.asarray(values)
    if a.shape != (size,) or a.dtype != bool:
        raise ValueError(f"{name} must be a Boolean mask of length {size}")
    return a.copy()


def _kernel(centres, volume, radius):
    """Normalized cone kernel on active cells, weighted by physical volume."""
    tree = cKDTree(centres)
    dist = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    dist.data = np.maximum(0.0, 1.0 - dist.data / radius) * volume[dist.col]
    h = dist.tocsr()
    h.eliminate_zeros()
    return sparse.diags(1.0 / h.sum(axis=1).A1) @ h


def _redistribute(x, score, seed, weights, target, move):
    """Solve the scalar OC resource multiplier with two-sided move limits."""
    lower, upper = np.maximum(x - move, 0.0), np.minimum(x + move, 1.0)
    if target <= lower @ weights:
        return lower
    if not np.isfinite(score).all() or score.max() <= 0.0:
        raise ValueError("design cells have no finite positive compliance sensitivity")
    direction = seed * np.sqrt(score / score.max())
    cap = np.where(direction > 0.0, upper, lower)
    if cap @ weights <= target:
        return cap

    # Candidate fractions grow monotonically with lambda**(-1/2).
    def candidate(scale):
        return np.clip(direction * scale, lower, upper)

    lo, hi = 0.0, 1.0
    while candidate(hi) @ weights < target:
        hi *= 2.0
    for _ in range(65):
        mid = (lo + hi) * 0.5
        if candidate(mid) @ weights <= target:
            lo = mid
        else:
            hi = mid
    return candidate(lo)


def face_graph(cells):
    """Return a symmetric CSR graph of full-face neighbors with unit weights."""
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 8 or cells.dtype.kind not in "iu":
        raise ValueError("cells must be an (m,8) array of integer Hex8 node indices")
    if not len(cells):
        return sparse.csr_matrix((0, 0))
    keys = np.sort(cells, axis=1)
    if (cells < 0).any() or (np.diff(keys, axis=1) == 0).any():
        raise ValueError("nonnegative distinct nodes required within every cell")
    if len(np.unique(keys, axis=0)) != len(cells):
        raise ValueError("repeated cell in face graph")
    faces = cells[:, list(SIDES.values())].reshape(-1, 4)
    _, index, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if count.max() > 2:
        raise ValueError("non-manifold face in selected design")
    ordered = np.argsort(index.ravel())
    owners = ordered // 6
    last = np.cumsum(count)[count == 2] - 1
    # A common face must traverse the same loop in opposite directions.
    # Unordered vertex sets alone also connect overlapping or twisted cells.
    if len(last):
        left, right = faces[ordered[last - 1]], faces[ordered[last]]
        start = np.argmax(right == left[:, :1], axis=1)
        opposite = (start[:, None] - np.arange(4)) % 4
        if not np.array_equal(left, np.take_along_axis(right, opposite, axis=1)):
            raise ValueError("inconsistent winding on a shared Hex8 face")
    graph = sparse.csr_matrix(
        (np.ones(len(last)), (owners[last - 1], owners[last])), shape=(len(cells),) * 2
    )
    graph = graph + graph.T
    graph.data.fill(1.0)
    return graph


def _parts(cells):
    """Label components using full shared faces, excluding point/edge hinges."""
    return sparse.csgraph.connected_components(face_graph(cells), directed=False)


@dataclass(frozen=True)
class Binary:
    """A compact, full-material model and maps back to the design domain."""

    solid: Solid
    nodes: np.ndarray
    cells: np.ndarray
    dropped: np.ndarray
    original_nodes: int

    def restrict(self, load):
        """Map one or several nodal force vectors, rejecting any lost load."""
        f = np.asarray(load, dtype=float)
        if f.shape[-2:] != (self.original_nodes, 3) or not np.isfinite(f).all():
            raise ValueError("use a finite load array in original node order")
        removed = np.ones(self.original_nodes, dtype=bool)
        removed[self.nodes] = False
        if np.any(f[..., removed, :]):
            raise ValueError("a loaded node was removed, protect load cells or lower threshold")
        return f[..., self.nodes, :]

    def expand(self, values):
        """Pad compact nodal results with zeros at removed nodes."""
        values = np.asarray(values)
        if values.shape[-2:] != (len(self.nodes), 3):
            raise ValueError("use values in compact node order")
        out = np.zeros(values.shape[:-2] + (self.original_nodes, 3), dtype=values.dtype)
        out[..., self.nodes, :] = values
        return out


class Topology:
    """SIMP compliance optimization on an arbitrary conforming Hex8 mesh.

    Choose volume_fraction, mass_fraction or mass_limit_kg. All charge
    protected solid. Mass uses the uncut body excluding permanent voids.
    filter_radius uses the same units as the mesh. minimum is the stiffness
    and mass ratio of void to full material. It is not a minimum fraction.
    """

    def __init__(
        self,
        model,
        volume_fraction=None,
        filter_radius=None,
        *,
        mass_fraction=None,
        mass_limit_kg=None,
        solid=None,
        void=None,
        move=0.2,
        penalty=3.0,
        minimum=1.0e-6,
        initial_density=None,
    ):
        if (
            filter_radius is None
            or not np.isfinite([filter_radius, move, penalty, minimum]).all()
            or filter_radius <= 0.0
            or not 0.0 < move <= 1.0
            or penalty < 1.0
            or not 0.0 < minimum < 1.0
        ):
            raise ValueError("invalid filter radius, move, penalty or floor")
        if np.any(model._mass != 1.0) or np.any(model._stiffness != 1.0):
            raise ValueError("use an unscaled Solid and supply densities separately")
        self.base = model
        self.filter_radius = float(filter_radius)
        self.move, self.penalty, self.minimum = float(move), float(penalty), float(minimum)
        self.solid = _freeze(_mask(solid, len(model.cells), "solid"))
        self.void = _freeze(_mask(void, len(model.cells), "void"))
        if np.any(self.solid & self.void):
            raise ValueError("solid and void masks overlap")
        self.active = _freeze(~(self.solid | self.void))
        volume = model.volumes
        self.budget = Budget.from_cells(
            volume, model._rho, self.void, volume_fraction, mass_fraction, mass_limit_kg
        )
        self.volume_fraction = None if self.budget.is_mass else self.budget.fraction
        self.mass_fraction = self.budget.fraction if self.budget.is_mass else None
        self.mass_limit_kg = self.budget.limit if self.budget.is_mass else None
        budget = self.budget.available(self.solid)
        if not self.active.any():
            raise ValueError("no design cells")
        self._total = volume.sum()
        self._active_cost = self.budget.weights[self.active]
        self._budget = min(budget, self._active_cost.sum())
        centres = model.points[model.cells[self.active]].mean(axis=1)
        # Integrate the spatial filter over physical volume even when the
        # sensitivity being smoothed is measured per kg of retained solid.
        self._filter = _kernel(centres, volume[self.active], self.filter_radius)
        self.seed(initial_density)

    @property
    def density(self):
        return self._density

    @property
    def design(self):
        return self.density

    def seed(self, initial_density=None):
        """Initialize uniformly or exactly resume from feasible cell fractions."""
        if initial_density is None:
            initial_density = self._budget / self._active_cost.sum()
        if np.isscalar(initial_density):
            x = np.full(len(self.base.cells), initial_density, dtype=float)
            x[self.solid], x[self.void] = 1.0, 0.0
        else:
            x = _array(initial_density, self.base.volumes.shape, "initial density").copy()
        if (
            not np.isfinite(x).all()
            or (x < 0.0).any()
            or (x > 1.0).any()
            or (x[self.solid] != 1.0).any()
            or (x[self.void] != 0.0).any()
        ):
            raise ValueError("density must be in [0,1] and respect protected masks")
        if x[self.active] @ self._active_cost > self._budget + 1.0e-12 * self.budget.reference:
            raise ValueError(f"initial density exceeds {self.budget.kind} budget")
        self._density = _freeze(x)
        self.iteration = 0

    def model(self):
        """Build the current continuous design, including weak surrogate void."""
        floor = self.minimum
        return self.base.scaled(
            floor + (1.0 - floor) * self.density**self.penalty, floor + (1.0 - floor) * self.density
        )

    def _analyse(self, loads, weights):
        loads = np.asarray(loads, dtype=float)
        if loads.ndim == 2:
            loads = loads[None]
        if loads.ndim != 3 or not len(loads) or loads.shape[1:] != self.base.points.shape:
            raise ValueError("loads must have shape (n,3) or (cases,n,3)")
        if weights is None:
            weights = np.ones(len(loads))
        weights = _array(weights, (len(loads),), "load weights")
        if (weights < 0.0).any() or weights.max() == 0.0:
            raise ValueError("need nonnegative weights and at least one positive weight")
        model = self.model()
        compliance = []
        quadratic = np.zeros_like(self.density)
        for force, weight in zip(loads, weights):
            u = model.static(force)
            compliance.append(float((force * u).sum()))
            ue = u.ravel()[model.edofs]
            quadratic += weight * np.einsum("ei,eij,ej->e", ue, model._ke, ue)
        if not np.isfinite(quadratic).all():
            raise FloatingPointError("nonfinite element energy")
        report = {
            "iteration": self.iteration,
            "compliance": float(weights @ compliance),
            "load_compliances": compliance,
            "volume_fraction": float(self.density @ model.volumes / self._total),
            "mass": float(self.density @ (model._rho * model.volumes)),
        }
        if self.budget.is_mass:
            report["mass_fraction"] = report["mass"] / self.budget.reference
        return report, np.maximum(0.0, quadratic)

    def evaluate(self, loads, weights=None):
        """Evaluate the current fractions without taking a design step."""
        return self._analyse(loads, weights)[0]

    def gradient(self, loads, weights=None):
        """Unfiltered fixed-load derivative d(compliance)/d(density)."""
        _, quadratic = self._analyse(loads, weights)
        return (
            -self.penalty * (1.0 - self.minimum) * self.density ** (self.penalty - 1.0) * quadratic
        )

    def step(self, loads, weights=None):
        """Solve on the current design, record it, then redistribute material."""
        report, quadratic = self._analyse(loads, weights)
        active = self.active
        x = self.density[active]
        # Probe an infinitesimal amount of material in an emptied cell. Both
        # the ordinary SIMP derivative at zero (p>1) and the multiplicative OC
        # update at zero would otherwise prevent any later regrowth.
        probe = np.maximum(x, 1.0e-3)
        benefit = (
            self.penalty
            * (1.0 - self.minimum)
            * probe ** (self.penalty - 1.0)
            * quadratic[active]
            / self._active_cost
        )
        score = (self._filter @ (probe * benefit)) / probe
        candidate = self.density.copy()
        candidate[active] = _redistribute(
            x, score, probe, self._active_cost, self._budget, self.move
        )
        delta = candidate - self.density
        volume = self.base.volumes
        report.update(
            next_volume_fraction=float(candidate @ volume / self._total),
            max_change=float(np.abs(delta).max()),
            added_volume=float(np.maximum(delta, 0.0) @ volume),
            removed_volume=float(np.maximum(-delta, 0.0) @ volume),
            **self.budget.change(self.density, candidate),
        )
        self._density = _freeze(candidate)
        self.iteration += 1
        return report

    def binary(self, threshold=0.5):
        """Remove weak cells and unsupported debris, preserving protected cells.

        Only full shared faces connect parts. Each kept part must suppress all
        rigid motions through its supports. Use Binary.restrict for each load.
        """
        if not np.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0,1]")
        return self.cut(self.density >= threshold)

    def cut(self, kept):
        """Build a full-material subset from a Boolean mask, pruning unsupported debris.

        This checks the prescribed solid and void regions. Check the resulting
        physical volume separately, as for a thresholded design.
        """
        kept = _mask(kept, len(self.base.cells), "kept")
        if np.any(self.solid & ~kept):
            raise ValueError("cut removes protected solid cells")
        if np.any(self.void & kept):
            raise ValueError("cut includes permanent void cells")
        selected = np.flatnonzero(kept)
        if not len(selected):
            raise ValueError("empty cell selection")
        model = self.base
        count, labels = _parts(model.cells[selected])
        keep = np.zeros(len(selected), dtype=bool)
        for part in range(count):
            match = labels == part
            ids = np.unique(model.cells[selected[match]])
            if _restrained(model.points[ids], model.fixed[ids]):
                keep[match] = True
        dropped = selected[~keep]
        if self.solid[dropped].any():
            raise ValueError("protected cells lack a continuous path to sufficient supports")
        cells = selected[keep]
        if not len(cells):
            raise ValueError("no supported face-connected component remains")
        nodes, indices = np.unique(model.cells[cells], return_inverse=True)
        axes = None if model.orientations is None else model.orientations[cells]
        compact = Solid(
            model.points[nodes],
            indices.reshape(-1, 8),
            [model.materials[c] for c in cells],
            model.fixed[nodes],
            orientations=axes,
            enhanced=model.enhanced,
        )
        return Binary(compact, _freeze(nodes), _freeze(cells), _freeze(dropped), len(model.points))
