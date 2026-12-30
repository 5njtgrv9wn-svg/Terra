"""Independent small-strain elasticity, free vibration and transient dynamics.

SI throughout. Node fields have shape (n, 3), with translation components
x, y, z. Cell fields follow the given VTK hexahedron connectivity. The global
matrix ordering is node-major. See docs/solid.md for conventions and limits.
"""

from copy import copy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh, splu

from . import solid_hex as hex8
from .materials import Material


@dataclass(frozen=True)
class State:
    """A complete time station. Newmark.trial never changes its inputs."""

    u: np.ndarray
    v: np.ndarray
    a: np.ndarray


@dataclass(frozen=True)
class ElementForces:
    """Element contributions to internal nodal demand, in N per Hex8 corner."""

    elastic: np.ndarray
    damping: np.ndarray
    inertia: np.ndarray

    @property
    def total(self):
        return self.elastic + self.damping + self.inertia


@dataclass(frozen=True)
class Fields:
    """Cell-mean stress and strain, stress invariants and integrated energies."""

    stress: np.ndarray
    strain: np.ndarray
    principal: np.ndarray
    von_mises: np.ndarray
    peak_von_mises: np.ndarray
    energy: np.ndarray
    energy_density: np.ndarray


def _array(value, shape, name):
    x = np.asarray(value, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return x


def _freeze(x):
    x.setflags(write=False)
    return x


def _constraints(fixed, n):
    f = np.asarray(fixed)
    if f.dtype == bool and f.shape == (n, 3):
        return f.copy()
    mask = np.zeros((n, 3), dtype=bool)
    if f.dtype == bool and f.shape == (n,):
        mask[f] = True
    elif f.ndim == 1 and (f.size == 0 or f.dtype.kind in "iu"):
        if f.size and (f.min() < 0 or f.max() >= n):
            raise ValueError("fixed node index out of range")
        mask[f.astype(np.intp)] = True
    else:
        raise ValueError("fixed must be node IDs or a Boolean node or DOF mask")
    return mask


def _restrained(points, fixed):
    """Do the constrained translations suppress all six rigid-body motions?"""
    xyz = points[fixed.any(axis=1)]
    if len(xyz) < 3 or fixed.sum() < 6:
        return False
    xyz = xyz - xyz.mean(axis=0)
    xyz /= np.abs(xyz).max() or 1.0
    # Translation basis I and angular basis e_i cross x.
    modes = np.empty((len(xyz), 3, 6))
    modes[:, :, :3] = np.eye(3)
    modes[:, :, 3:] = np.cross(np.eye(3), xyz[:, None]).swapaxes(1, 2)
    return np.linalg.matrix_rank(modes[fixed[fixed.any(axis=1)]]) == 6


def _properties(material, orientations, count):
    materials = (material,) * count if isinstance(material, Material) else tuple(material)
    if len(materials) != count:
        raise ValueError("provide one material or one material per cell")
    local = np.empty((count, 6, 6))
    rho = np.empty(count)
    cache = {}
    for i, mat in enumerate(materials):
        if not isinstance(mat, Material):
            raise TypeError("expected a Material or sequence of Material objects")
        if id(mat) not in cache:
            d = _array(mat.stiffness(), (6, 6), "material stiffness")
            if not np.allclose(d, d.T, rtol=1.0e-10) or np.linalg.eigvalsh(d)[0] <= 0.0:
                raise ValueError("material stiffness must be symmetric positive definite")
            if not np.isfinite(mat.density) or mat.density <= 0.0:
                raise ValueError("material density must be positive")
            cache[id(mat)] = 0.5 * (d + d.T)
        local[i], rho[i] = cache[id(mat)], mat.density
    axes = None
    if orientations is not None:
        axes = np.asarray(orientations, dtype=float)
        if axes.shape == (3, 3):
            axes = np.broadcast_to(axes, (count, 3, 3))
        axes = _array(axes, (count, 3, 3), "orientations").copy()
        if (
            not np.allclose(axes.swapaxes(1, 2) @ axes, np.eye(3), rtol=0.0, atol=1.0e-9)
            or (np.linalg.det(axes) < 0.0).any()
        ):
            raise ValueError("material axes must be orthonormal and right handed")
        _freeze(axes)
    return materials, axes, hex8.rotate_stiffness(local, axes), rho


def _assemble(blocks, indices, scale, size):
    row = np.broadcast_to(indices[:, :, None], blocks.shape).ravel()
    col = np.broadcast_to(indices[:, None, :], blocks.shape).ravel()
    values = (blocks * scale[:, None, None]).ravel()
    a = sparse.coo_matrix((values, (row, col)), shape=(size, size)).tocsr()
    a.eliminate_zeros()
    return a


def _factor(matrix):
    try:
        lu = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")
    except RuntimeError as exc:
        raise ValueError("singular system, check connectivity and supports") from exc
    pivot = np.abs(lu.U.diagonal())
    if not np.isfinite(pivot).all() or pivot.min() < 32 * np.finfo(float).eps * pivot.max():
        raise ValueError("ill-conditioned system, check mesh, materials and supports")
    return lu.solve


class Solid:
    """Eight-node elastic bricks with consistent mass and homogeneous supports."""

    def __init__(self, points, cells, material, fixed, *, orientations=None, enhanced=True):
        x = np.array(points, dtype=float, copy=True)
        c = np.asarray(cells)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("points must be a finite (n, 3) array")
        if c.ndim != 2 or c.shape[1] != 8 or not len(c) or c.dtype.kind not in "iu":
            raise ValueError("cells must be nonempty (m, 8) integer connectivity")
        if c.min() < 0 or c.max() >= len(x) or np.unique(c).size != len(x):
            raise ValueError("out-of-range cell index or unused node")
        canonical = np.sort(c, axis=1)
        if (np.diff(canonical, axis=1) == 0).any() or len(np.unique(canonical, axis=0)) != len(c):
            raise ValueError("repeated cell or repeated node within a cell")
        self.points = _freeze(x)
        self.cells = _freeze(c.astype(np.intp))
        self.fixed = _freeze(_constraints(fixed, len(x)))
        self.free = _freeze(np.flatnonzero(~self.fixed.ravel()))
        self.edofs = _freeze((3 * self.cells[:, :, None] + np.arange(3)).reshape(-1, 24))
        self.enhanced = hex8.strain_mode(enhanced)
        self.materials, self.orientations, self._d, self._rho = _properties(
            material, orientations, len(c)
        )
        self._ke, self._me, self._b, self._weights = hex8.integrate(
            self.points, self.cells, self._d, self._rho, self.enhanced
        )
        self.volumes = _freeze(self._weights.sum(axis=1))
        self._assemble(np.ones(len(c)), np.ones(len(c)))

    def _assemble(self, stiffness, mass):
        self._stiffness = _freeze(stiffness)
        self._mass = _freeze(mass)
        self.mass = float((self._rho * mass) @ self.volumes)
        n = len(self.points)
        self.K = _assemble(self._ke, self.edofs, stiffness, 3 * n)
        m = _assemble(self._me, self.cells, mass, n)
        self.M = sparse.kron(m, sparse.eye(3), format="csr")
        self._static = None

    def scaled(self, stiffness, mass):
        """New model with positive multipliers relative to full materials."""
        k = _array(stiffness, self.volumes.shape, "stiffness scale")
        m = _array(mass, self.volumes.shape, "mass scale")
        if (k <= 0.0).any() or (m <= 0.0).any():
            raise ValueError("matrix scale factors must be positive")
        other = copy(self)
        other._assemble(k.copy(), m.copy())
        return other

    def _vector(self, field, name):
        return _array(field, self.points.shape, name).ravel()

    def _supports(self):
        if not _restrained(self.points, self.fixed):
            raise ValueError("supports leave an unconstrained rigid-body mode")
        graph = sparse.coo_matrix(
            (
                np.ones(7 * len(self.cells)),
                (np.repeat(self.cells[:, 0], 7), self.cells[:, 1:].ravel()),
            ),
            shape=(len(self.points),) * 2,
        )
        count, groups = sparse.csgraph.connected_components(graph, directed=False)
        if count > 1:
            for group in range(count):
                sel = groups == group
                if not _restrained(self.points[sel], self.fixed[sel]):
                    raise ValueError("at least one disconnected part lacks supports")

    def static(self, force):
        """Solve for displacement in m under one set of nodal forces in N."""
        f = self._vector(force, "force")
        u = np.zeros_like(f)
        if len(self.free):
            if self._static is None:
                self._supports()
                self._static = _factor(self.K[self.free][:, self.free])
            u[self.free] = self._static(f[self.free])
        return u.reshape(-1, 3)

    def element_forces(self, u, v=None, a=None, alpha=0.0, beta=0.0):
        """Return local Ku, Cv, Ma vectors before assembly, shape (cells,8,3).

        These are signed contributions to virtual work. Scatter-add them
        through `cells` and subtract applied nodal forces to recover the
        residual, including support reactions. C = alpha M + beta K.
        """
        if any(np.ndim(x) or not np.isfinite(x) or x < 0 for x in (alpha, beta)):
            raise ValueError("use finite nonnegative Rayleigh coefficients")

        def stiffness(x):
            return (np.einsum("eij,ej->ei", self._ke, x) * self._stiffness[:, None]).reshape(
                -1, 8, 3
            )

        def mass(x):
            return (self._me @ x.reshape(-1, 8, 3)) * self._mass[:, None, None]

        elastic = stiffness(self._vector(u, "u")[self.edofs])
        damping = np.zeros_like(elastic)
        if v is not None:
            vel = self._vector(v, "v")[self.edofs]
            if alpha:
                damping += alpha * mass(vel)
            if beta:
                damping += beta * stiffness(vel)
        inertia = np.zeros_like(elastic) if a is None else mass(self._vector(a, "a")[self.edofs])
        return ElementForces(elastic, damping, inertia)

    def residual(self, u, force, v=None, a=None, alpha=0.0, beta=0.0):
        """Full nodal imbalance Ku + (alpha M + beta K)v + Ma - f, in N."""
        res = self.K @ self._vector(u, "u") - self._vector(force, "force")
        if v is not None:
            vel = self._vector(v, "v")
            res += alpha * (self.M @ vel) + beta * (self.K @ vel)
        if a is not None:
            res += self.M @ self._vector(a, "a")
        return res.reshape(-1, 3)

    def reactions(self, u, force, v=None, a=None, alpha=0.0, beta=0.0):
        """Support-on-structure forces in N, zero on free DOFs."""
        return np.where(self.fixed, self.residual(u, force, v, a, alpha, beta), 0.0)

    def gauss(self, u):
        """Return strain, stress, volume weights at eight points per cell."""
        ue = self._vector(u, "u")[self.edofs]
        strain = np.einsum("eqij,ej->eqi", self._b, ue)
        stress = (strain @ self._d.swapaxes(1, 2)) * self._stiffness[:, None, None]
        return strain, stress, self._weights.copy()

    def fields(self, u):
        """Integrate local energy before averaging stress or strain."""
        strain, stress, w = self.gauss(u)
        energy = 0.5 * np.einsum("eqi,eqi,eq->e", stress, strain, w)
        peak = hex8.von_mises(stress).max(axis=1)
        avg = w / self.volumes[:, None]
        stress = np.einsum("eq,eqi->ei", avg, stress)
        strain = np.einsum("eq,eqi->ei", avg, strain)
        return Fields(
            stress,
            strain,
            hex8.principal(stress),
            hex8.von_mises(stress),
            peak,
            energy,
            energy / self.volumes,
        )

    def modes(self, count):
        """Return positive dry frequencies (Hz) and mass-normalized mode shapes."""
        n = len(self.free)
        if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= n:
            raise ValueError(f"mode count must be an integer in [1, {n}]")
        self._supports()
        k, m = (a[self.free][:, self.free] for a in (self.K, self.M))
        if n <= 120 or count == n:
            eigval, vec = linalg.eigh(k.toarray(), m.toarray(), subset_by_index=(0, count - 1))
        else:
            v0 = np.random.default_rng(0).standard_normal(n)
            eigval, vec = eigsh(k, k=count, M=m, sigma=0.0, which="LM", v0=v0)
        if not np.all(np.isfinite(eigval) & (eigval > 0.0)):
            raise ValueError("nonpositive eigenvalue, check constraints and connectivity")
        order = np.argsort(eigval)
        vec = vec[:, order]
        sign = np.sign(vec[np.argmax(np.abs(vec), axis=0), np.arange(count)])
        shapes = np.zeros((count, self.points.size))
        shapes[:, self.free] = (vec * sign).T
        return np.sqrt(eigval[order]) / (2 * np.pi), shapes.reshape(count, -1, 3)


class Newmark:
    """Average-acceleration integration with rollback-safe endpoint trials.

    alpha (1/s) and beta (s) are the Rayleigh damping coefficients. The
    integration parameters gamma=1/2 and beta_Newmark=1/4 are fixed.
    """

    def __init__(self, solid, dt, *, alpha=0.0, beta=0.0, modes=None):
        if (
            not np.isfinite([dt, alpha, beta]).all()
            or dt <= 0.0
            or min(alpha, beta) < 0.0
            or len(solid.free) == 0
        ):
            raise ValueError("need dt > 0, nonnegative damping and at least one free DOF")
        self.solid, self.dt = solid, float(dt)
        self.alpha, self.beta = float(alpha), float(beta)
        self.frequencies = None
        if modes is None:
            free = solid.free
            self._k, self._m = (a[free][:, free] for a in (solid.K, solid.M))
            self._c = alpha * self._m + beta * self._k
            self._solve = _factor(self._m + 0.5 * dt * self._c + 0.25 * dt**2 * self._k)
            self._solve_mass = None
        else:
            if isinstance(modes, Integral):
                modes = solid.modes(modes)
            freq, shapes = modes
            freq = np.array(freq, dtype=float, copy=True)
            if freq.ndim != 1 or not freq.size or not np.isfinite(freq).all() or (freq <= 0).any():
                raise ValueError("positive modal frequencies in Hz required")
            shapes = _array(shapes, (len(freq),) + solid.points.shape, "mode shapes")
            phi = shapes.reshape(len(freq), -1).T.copy()
            if phi[solid.fixed.ravel()].any():
                raise ValueError("mode shapes must vanish at supports")
            mass_phi = solid.M @ phi
            omega2 = (2.0 * np.pi * freq) ** 2
            if not np.allclose(phi.T @ mass_phi, np.eye(len(freq)), atol=1.0e-7, rtol=1.0e-7):
                raise ValueError("mode shapes must be mass-orthonormal")
            dynamic = (solid.K @ phi)[solid.free]
            target = mass_phi[solid.free] * omega2
            if np.any(
                np.linalg.norm(dynamic - target, axis=0) > 1.0e-5 * np.linalg.norm(target, axis=0)
            ):
                raise ValueError("modal basis does not match this solid")
            self.frequencies = _freeze(freq)
            self._phi = np.ascontiguousarray(phi.T)
            self._mass_phi = np.ascontiguousarray(mass_phi.T)
            self._k = omega2
            self._c = alpha + beta * omega2
            self._effective = 1.0 + 0.5 * dt * self._c + 0.25 * dt**2 * omega2

    def _reduce(self, x, name):
        vec = self.solid._vector(x, name)
        if name != "force" and vec[self.solid.fixed.ravel()].any():
            raise ValueError(f"{name} violates supports")
        if self.frequencies is None:
            return vec[self.solid.free]
        op = self._phi if name == "force" else self._mass_phi
        return np.einsum("ij,j->i", op, vec)

    def _expand(self, q):
        if self.frequencies is None:
            x = np.zeros(self.solid.points.size)
            x[self.solid.free] = q
        else:
            x = np.einsum("ij,i->j", self._phi, q)
        return x.reshape(-1, 3)

    def _rhs(self, force, u, v):
        f = self._reduce(force, "force")
        if self.frequencies is None:
            return f - self._k @ u - self._c @ v
        return f - self._k * u - self._c * v

    def initial(self, force=None, u=None, v=None):
        """Project initial data if reduced and enforce equilibrium at t=0."""
        zero = np.zeros_like(self.solid.points)
        du = self._reduce(zero if u is None else u, "u")
        dv = self._reduce(zero if v is None else v, "v")
        rhs = self._rhs(zero if force is None else force, du, dv)
        if self.frequencies is None and rhs.any():
            if self._solve_mass is None:
                self._solve_mass = _factor(self._m)
            rhs = self._solve_mass(rhs)
        return State(self._expand(du), self._expand(dv), self._expand(rhs))

    def trial(self, state, force):
        """Propose a single physical step under total endpoint nodal load."""
        h = 0.5 * self.dt
        v = self._reduce(state.v, "v")
        vp = v + h * self._reduce(state.a, "a")
        up = self._reduce(state.u, "u") + h * (v + vp)
        rhs = self._rhs(force, up, vp)
        a = self._solve(rhs) if self.frequencies is None else rhs / self._effective
        return State(self._expand(up + h * h * a), self._expand(vp + h * a), self._expand(a))

    def trial_interval(self, state, force, interval_change):
        """Apply the new interval impulse per second at both Newmark endpoints.

        The saved start acceleration balances the preceding interval load.
        Replace just that part with the current load at the start. The end
        acceleration balances the new interval load plus all endpoint forces.
        This yields the centered momentum equation without recursively
        constructing alternating fictitious endpoint loads.
        """
        rhs = self._reduce(interval_change, "force")
        if self.frequencies is None:
            if self._solve_mass is None:
                self._solve_mass = _factor(self._m)
            rhs = self._solve_mass(rhs)
        start = State(state.u, state.v, state.a + self._expand(rhs))
        return self.trial(start, force)

    def energy(self, state):
        """Kinetic and elastic energy, in J."""
        v = self.solid._vector(state.v, "v")
        u = self.solid._vector(state.u, "u")
        return 0.5 * float(v @ (self.solid.M @ v)), 0.5 * float(u @ (self.solid.K @ u))
