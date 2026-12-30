"""Small-amplitude 3-D acoustics on a conforming Hex8 volume.

Velocity is the gradient of a potential. Pressure is minus density times
the potential rate, including its spatially uniform part. Wall motion and
pressure forces use transposes of the same reference surface integral.
See docs/cavity.md for the time discretization, work and volume identities.
"""

from itertools import product

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .interface import Interface, vectors
from .manifold import inspect as inspect_boundary
from .mesh import SIDES
from .solid_hex import _check_geometry, _shape


def wet_surface(solid_points, solid_faces):
    """Solid interface with four Gauss points per outward bilinear quad."""
    xi = (1 + np.array([-1.0, 1.0]) / np.sqrt(3.0)) / 2
    i, j, k = np.indices((len(solid_faces), 2, 2)).reshape(3, -1)
    quad = np.column_stack((i, xi[j], xi[k], np.full(len(i), 0.25)))
    return Interface(solid_points, solid_faces, quadrature=quad)


def _cyclic(faces):
    """Rotate every face to start at its smallest ID, preserving winding."""
    columns = (faces.argmin(axis=1)[:, None] + np.arange(4)) % 4
    return np.take_along_axis(faces, columns, axis=1)


def _boundary(cells):
    faces = cells[:, list(SIDES.values())].reshape(-1, 4)
    _, first, group, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    group = group.ravel()
    if np.any(count > 2):
        raise ValueError("non-manifold fluid face")
    faces = _cyclic(faces)
    second = np.flatnonzero(np.arange(len(group)) != first[group])
    if not np.array_equal(faces[second][:, [0, 3, 2, 1]], faces[first[group[second]]]):
        raise ValueError("inconsistent winding at internal fluid face")
    # A shared pressure DOF at a pinched edge or corner would transmit waves
    # across a zero-area opening, even on an otherwise face-connected mesh.
    if not inspect_boundary(cells)["manifold"]:
        raise ValueError(
            "non-manifold fluid boundary: connect cells through complete faces "
            "or use distinct fluid node IDs at edge and corner contacts"
        )
    return faces[first[count == 1]]


def _mesh(points, cells):
    x = vectors(points, len(points), "fluid points").copy()
    c = np.asarray(cells)
    if c.ndim != 2 or c.shape[1] != 8 or not len(c) or c.dtype.kind not in "iu":
        raise ValueError("fluid cells must be nonempty (m, 8) integer connectivity")
    if c.min() < 0 or c.max() >= len(x) or np.unique(c).size != len(x):
        raise ValueError("invalid fluid node ID or unused node")
    ordered = np.sort(c, axis=1)
    if (np.diff(ordered, axis=1) == 0).any() or len(np.unique(ordered, axis=0)) != len(c):
        raise ValueError("duplicate fluid cell or repeated corner")
    return x, c.astype(np.intp)


def _operators(points, cells):
    # det(J) is triquadratic. Order three integrates even the consistent
    # N_i*N_j*det(J) mass exactly on warped trilinear cells.
    xi, weights = np.polynomial.legendre.leggauss(3)
    N, dN = _shape(np.array(list(product(xi, repeat=3))))
    w = np.prod(list(product(weights, repeat=3)), axis=1)
    volume = np.empty(len(cells))
    gradients = np.empty((len(cells), 8, 3))
    mass = np.empty((len(cells), 8, 8))
    stiffness = np.empty_like(mass)
    for start in range(0, len(cells), 256):
        batch = slice(start, start + 256)
        x = points[cells[batch]]
        x -= x.mean(axis=1, keepdims=True)
        _check_geometry(x, start)
        jac = x.swapaxes(-1, -2)[:, None] @ dN
        dv = np.linalg.det(jac) * w
        grad = dN @ np.linalg.inv(jac)
        volume[batch] = dv.sum(axis=1)
        gradients[batch] = np.einsum("eq,eqij->eij", dv, grad) / volume[batch, None, None]
        mass[batch] = N.T @ (dv[:, :, None] * N)
        stiffness[batch] = np.einsum("eq,eqij->eij", dv, grad @ grad.swapaxes(-1, -2))

    row = np.broadcast_to(cells[:, :, None], mass.shape).ravel()
    col = np.broadcast_to(cells[:, None, :], mass.shape).ravel()

    def assemble(a):
        values = 0.5 * (a + a.swapaxes(-1, -2))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite fluid element matrix")
        return sparse.coo_matrix((values.ravel(), (row, col)), shape=(len(points),) * 2).tocsr()

    return assemble(mass), assemble(stiffness), volume, gradients


def _trace(points, boundary, surface, wet_faces):
    """Return B, corresponding fluid corners and nodes eligible for ports."""
    if surface is None:
        if wet_faces is not None:
            raise ValueError("wet_faces requires a solid surface")
        return sparse.csr_matrix((len(points), 0)), np.empty((0, 4), int), np.unique(boundary)

    target = surface.points[surface.faces]
    tol = 128 * np.finfo(float).eps * np.max(np.abs(points))
    if wet_faces is None:
        nodes = np.unique(boundary)
        distance, index = cKDTree(points[nodes]).query(target, k=2)
        if np.any(distance[..., 1] <= tol):
            raise ValueError("ambiguous coincident fluid nodes, specify wet_faces")
        ids = nodes[index[..., 0]]
    else:
        ids = np.asarray(wet_faces)
        if (
            ids.shape != surface.faces.shape
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(points)
        ):
            raise ValueError("wet_faces must supply four fluid node IDs per solid quad")
        ids = ids.astype(np.intp)
    if not np.allclose(points[ids], target, atol=tol, rtol=0):
        raise ValueError("wet fluid vertices must coincide in solid corner order")
    # Outward fluid winding is opposite to outward solid winding.
    dry = np.ones(len(boundary), dtype=bool)
    lookup = {tuple(f): i for i, f in enumerate(boundary[:, [0, 3, 2, 1]])}
    for face in _cyclic(ids):
        i = lookup.get(tuple(face))
        if i is None or not dry[i]:
            raise ValueError("wet faces must be distinct boundary quads facing into the fluid")
        dry[i] = False
    trace = wet_surface(points, ids)
    if (
        not np.array_equal(trace.face_ids, surface.face_ids)
        or not np.allclose(trace.reference, surface.reference, atol=tol, rtol=0)
        or not np.allclose(trace.area, surface.area, rtol=1e-10, atol=0)
    ):
        raise ValueError("use wet_surface for 2 x 2 Gauss quadrature in matching order")
    # Area vectors point out of the fluid. Marker forces are already
    # integrated when Interface.distribute applies the solid trace transpose.
    da = -surface.area[:, None] * surface.normal
    flux = sparse.csr_matrix(
        (da.ravel(), np.arange(da.size), np.arange(0, da.size + 1, 3)),
        shape=(surface.count, da.size),
    )
    B = (trace.H.T @ flux).tocsr()
    B.eliminate_zeros()
    return B, ids, np.unique(boundary[dry])


def _field(value, count, name):
    values = np.broadcast_to(np.asarray(value, dtype=float), (count,))
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {name}")
    return values.copy()


class Cavity:
    """Inviscid compressible interior fluid in SI, with a fixed reference mesh.

    Supply a solid wet_surface and conforming fluid boundary quads. Use
    distinct node IDs across sealed contacts, even at coincident points. If
    specified, wet_faces are fluid IDs ordered like surface.faces. Otherwise
    match vertices by position. Uncoupled faces default to rigid walls.
    For a standalone rigid cavity omit surface and call trial() then commit().

    pressure_bc is a sequence of (fluid node IDs, pressure) pairs. Each
    pressure can be a scalar, one value per node, a function of time returning
    either, or None for a sealed end. Pressure data take precedence over p0
    on those nodes. All time functions must be deterministic across trials.

    p0 and phi0 are scalar or nodal initial fields. For an initial solid
    displacement u0 supply d0=surface.H @ u0 in metres. Initial pressure
    must already include the effect of any initial change in volume.
    """

    def __init__(
        self,
        points,
        cells,
        surface=None,
        *,
        dt,
        rho,
        speed,
        wet_faces=None,
        p0=0.0,
        phi0=0.0,
        d0=None,
        pressure_bc=(),
    ):
        for value in (dt, rho, speed):
            if (
                np.asarray(value).dtype.kind not in "iuf"
                or np.ndim(value)
                or not 0 < value < np.inf
            ):
                raise ValueError("dt, density and sound speed must be finite and positive")
        self.dt, self.rho, self.speed = float(dt), float(rho), float(speed)
        self.bulk = self.rho * self.speed * self.speed
        self.surface, self.step, self.balance = surface, 0, {}
        self.points, self.cells = _mesh(points, cells)
        n = len(self.points)
        self.B, self.wet_faces, available = _trace(
            self.points, _boundary(self.cells), surface, wet_faces
        )
        self._BT = self.B.T.tocsr()
        self._ports = []
        constrained = np.zeros(n, dtype=bool)
        for nodes, value in pressure_bc:
            if value is None:
                continue
            ids = np.asarray(nodes)
            if (
                ids.ndim != 1
                or not len(ids)
                or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != len(ids)
                or not np.isin(ids, available).all()
                or constrained[ids].any()
            ):
                raise ValueError("pressure requires distinct nodes on non-wet boundary faces")
            constrained[ids] = True
            if not callable(value):
                value = _field(value, len(ids), "pressure boundary")
            self._ports.append((ids.astype(np.intp), value))
        self._fixed = np.flatnonzero(constrained)
        self._free = np.flatnonzero(~constrained)

        self.M, self.K, self.volumes, self._grad = _operators(self.points, self.cells)
        self.volume = float(self.volumes.sum())
        self._weights = np.asarray(self.M.sum(axis=1)).ravel()
        _, self._group = sparse.csgraph.connected_components(self.M, directed=False)
        self._vol = np.bincount(self._group, weights=self._weights)
        self._anchor = np.unique(self._group, return_index=True)[1]
        for a in (self.points, self.cells, self.wet_faces, self.volumes):
            a.setflags(write=False)

        # One symmetric positive definite pressure-increment system. The
        # consistent mass keeps the physical uniform pressure mode free.
        a = 0.5 * self.dt * self.speed
        if not np.isfinite([self.bulk, a * a]).all() or self.bulk == 0:
            raise ValueError("unrepresentable acoustic properties or time step")
        A = self.M + (a * a) * self.K
        self._rows = A[self._fixed]
        self._coupling = self._rows[:, self._free].T.tocsr()
        if len(self._free):
            free = A if not len(self._fixed) else A[self._free][:, self._free]
            try:
                self._solve = splu(free.tocsc(), permc_spec="MMD_AT_PLUS_A").solve
            except RuntimeError as exc:
                raise ValueError("singular acoustic system, check mesh, speed and dt") from exc
        self._p = _field(p0, n, "initial pressure")
        self._prescribe(self._p, 0.0)
        self._phi = self._center(_field(phi0, n, "initial potential"))
        self._swept = np.zeros(n) if d0 is None else self._sweep(d0)
        self._energy = self._energies(self._p, self._phi)
        self._candidate = None

    def _prescribe(self, p, time):
        for ids, bc in self._ports:
            p[ids] = _field(bc(time) if callable(bc) else bc, len(ids), "pressure boundary")

    def _center(self, values):
        # Subtract an anchor first so a uniform field gives exactly zero.
        shifted = values - values[self._anchor[self._group]]
        mean = np.bincount(self._group, weights=self._weights * shifted) / self._vol
        return shifted - mean[self._group]

    def _sweep(self, displacement):
        d = vectors(displacement, self.B.shape[1] // 3, "wall displacement")
        swept = self.B @ d.ravel()
        if not np.isfinite(swept).all() or np.any(
            np.abs(np.bincount(self._group, weights=swept)) >= self._vol
        ):
            raise ValueError("wall volume change outside linear cavity model")
        return swept

    @property
    def pressure(self):
        """Accepted nodal gauge pressure in Pa, including the mean."""
        return self._p.copy()

    @property
    def potential(self):
        """Accepted nodal potential in m²/s, zero volume mean per component."""
        return self._phi.copy()

    @property
    def velocity(self):
        """Volume-averaged particle velocity per cell, in m/s."""
        return np.einsum("ei,eij->ej", self._phi[self.cells], self._grad)

    @property
    def volume_change(self):
        """Linearized volume swept by all moving walls in m³, positive outwards."""
        return float(self._swept.sum())

    def _energies(self, p, phi):
        compression = 0.5 / self.bulk * (p @ (self.M @ p))
        kinetic = 0.5 * self.rho * (phi @ (self.K @ phi))
        if not np.isfinite([compression, kinetic]).all():
            raise FloatingPointError("nonfinite acoustic energy")
        return float(compression), float(kinetic)

    def energy(self):
        """Accepted compression plus kinetic energy, in joules."""
        return sum(self._energy)

    @property
    def mean_pressure(self):
        """Volume-weighted gauge pressure of the accepted state, in Pa."""
        return float(self._weights @ self._p / self.volume)

    def checkpoint(self):
        """Copy the last accepted state, including the exact swept-volume vector."""
        return dict(
            step=self.step,
            pressure=self.pressure,
            potential=self.potential,
            swept=self._swept.copy(),
        )

    def restore(self, *, step, pressure, potential, swept, expected_step=None):
        """Restore onto the same discretization after checking the caller's clock.

        Domain, fluid properties, step size and boundary laws belong to the
        enclosing case signature. Do not recompute swept volume from the
        accepted displacement. The final wall iterate can differ from it
        by the coupling tolerance.
        """
        clock = np.asarray(step)
        if (
            clock.ndim
            or clock.dtype.kind not in "iu"
            or clock < 0
            or (expected_step is not None and clock != expected_step)
        ):
            raise ValueError("cavity clock mismatch")
        values = [np.asarray(q, dtype=float) for q in (pressure, potential, swept)]
        if any(q.shape != self._p.shape or not np.isfinite(q).all() for q in values):
            raise ValueError("invalid cavity state vector")
        p, phi, swept = [q.copy() for q in values]
        if np.any(np.abs(np.bincount(self._group, weights=swept)) >= self._vol):
            raise ValueError("invalid restored cavity volume")
        check = p.copy()
        self._prescribe(check, int(clock) * self.dt)
        if not np.array_equal(p, check):
            raise ValueError("incompatible cavity pressure boundary")
        energy = self._energies(p, phi)
        self._p, self._phi, self._swept, self._energy = p, phi, swept, energy
        self.step, self.balance, self._candidate = int(clock), {}, None

    def forces(self):
        """Accepted integrated force on the solid in N per marker."""
        return (self._BT @ self._p).reshape(-1, 3)

    def trial(self, positions=None, velocities=None, areas=None):
        self._candidate = None
        d = positions
        if self.surface is not None:
            d = vectors(positions, self.surface.count, "wall position") - self.surface.reference
        return self.trial_displacement(d, velocities, areas)

    def trial_displacement(self, displacement, velocities, areas):
        """Stage an endpoint from the last accepted state, using reference area.

        Displacement is relative to the reference wall. The increment since
        the accepted step gives the time-integrated normal velocity exactly.
        """
        self._candidate = None
        if self.surface is None and displacement is velocities is areas is None:
            swept = self._swept
        else:
            m = self.B.shape[1] // 3
            vectors(velocities, m, "wall velocity")
            a = np.asarray(areas, dtype=float)
            if a.shape != (m,) or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError("expected positive wall areas")
            swept = self._sweep(displacement)
        dt = self.dt
        ds = swept - self._swept
        # Only gradients see the centered pressure. Keep the unprojected
        # pressure increment to recover compression of a sealed volume.
        predictor = self._phi - (0.5 * dt / self.rho) * self._center(self._p)
        rhs = self.bulk * (dt * (self.K @ predictor) - ds)
        free, fixed = self._free, self._fixed
        p = self._p.copy()
        self._prescribe(p, (self.step + 1) * dt)
        dp = p - self._p
        if len(free):
            b = rhs if not len(fixed) else rhs[free] - self._coupling @ dp[fixed]
            dp[free] = self._solve(b)
            p[free] += dp[free]
        mid = 0.5 * (p + self._p)
        phi = self._center(self._phi - (dt / self.rho) * self._center(mid))
        energy = self._energies(p, phi)
        # Constrained-row reaction is the outflow volume at each port DOF.
        # Include swept wall terms even at nodes on a shared end rim.
        actual_dp = p - self._p
        outflow = (rhs[fixed] - self._rows @ actual_dp) / self.bulk
        ends = -float(mid[fixed] @ outflow)
        wall = -float(mid @ ds)
        change = sum(energy) - self.energy()
        volume = float(ds.sum())
        mass_defect = (self._weights @ actual_dp) / self.bulk + volume + outflow.sum()
        balance = dict(
            change_J=change,
            ends_J=ends,
            wall_J=wall,
            drag_J=0.0,
            defect_J=change - ends - wall,
            compression_J=energy[0],
            kinetic_J=energy[1],
            wall_volume_m3=volume,
            end_outflow_m3=float(outflow.sum()),
            mass_defect_m3=float(mass_defect),
        )
        forces = (self._BT @ p).reshape(-1, 3)
        if not np.isfinite(list(balance.values())).all() or not np.isfinite(forces).all():
            raise FloatingPointError("nonfinite acoustic trial")
        self._candidate = p, phi, swept, energy, balance
        return forces

    def commit(self):
        if self._candidate is None:
            raise RuntimeError("no candidate cavity state")
        self._p, self._phi, self._swept, self._energy, self.balance = self._candidate
        self.step += 1
        self._candidate = None

    def rollback(self):
        self._candidate = None
