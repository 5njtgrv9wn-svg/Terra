"""Trilinear brick quadrature and material-axis transformations for Terra.

Only reference geometry enters the small-strain operators. Shears are
engineering strains in the order xy, yz, xz. All routines operate on batches.
"""

from itertools import product

import numpy as np

_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
)
GAUSS = _SIGNS / np.sqrt(3.0)
_SAMPLE = np.array(list(product((-1.0, 0.0, 1.0), repeat=3)))
# At t=0, 1/2, 1 the middle quadratic Bernstein coefficient is
# 2 f(1/2) - [f(0)+f(1)]/2. Apply this map separately in all three axes.
_BERNSTEIN = np.array([[1.0, 0.0, 0.0], [-0.5, 2.0, -0.5], [0.0, 0.0, 1.0]])
_TENSOR_INDEX = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])


def _shape(xi):
    """Return N[q, node] and dN[q, node, parent dimension]."""
    axis = 1.0 + xi[:, None, :] * _SIGNS
    derivative = np.roll(axis, 1, axis=2) * np.roll(axis, -1, axis=2) * _SIGNS / 8.0
    return np.prod(axis, axis=2) / 8.0, derivative


N, _DN = _shape(GAUSS)
_DCHECK = _shape(_SAMPLE)[1]
_XI3, _W3 = np.polynomial.legendre.leggauss(3)
_N3, _DN3 = _shape(np.array(list(product(_XI3, repeat=3))))
_WEIGHTS3 = np.prod(list(product(_W3, repeat=3)), axis=1)


def rotate_stiffness(local, axes):
    """D_global = T.T D_local T by work conjugacy.

    Columns of axes are local unit vectors in global coordinates. T maps
    global engineering strain to local engineering strain. Stress therefore
    transforms by the transpose in the reverse direction.
    """
    if axes is None:
        return local
    strain_basis = np.eye(6)[:, _TENSOR_INDEX]
    strain_basis[3:] *= 0.5
    q = axes[:, None]
    rotated = q.swapaxes(-1, -2) @ strain_basis @ q
    transform = rotated[:, :, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
    transform[:, :, 3:] *= 2.0
    return transform @ local @ transform.swapaxes(-1, -2)


def _positive(coeff, tol, depth=0):
    """Bound a triquadratic Jacobian on a sub-cube by convexity."""
    if coeff.min() > tol:
        return True
    if coeff[::2, ::2, ::2].min() <= tol or depth == 6:
        return False
    pieces = [coeff]
    for axis in range(3):
        parts = []
        for block in pieces:
            a, b, c = np.moveaxis(block, axis, 0)
            ab, bc = 0.5 * (a + b), 0.5 * (b + c)
            mid = 0.5 * (ab + bc)
            parts.extend((np.stack([a, ab, mid], axis), np.stack([mid, bc, c], axis)))
        pieces = parts
    return all(_positive(piece, tol, depth + 1) for piece in pieces)


def _check_geometry(x, offset, *, all_determinants=False):
    """Certify each cell and return its centre Jacobian and determinant samples."""
    jac = x.swapaxes(-1, -2)[:, None] @ _DCHECK
    det = np.linalg.det(jac)
    if not np.isfinite(det).all():
        raise ValueError("nonfinite element Jacobian")
    scale = np.prod(np.linalg.norm(jac, axis=2), axis=2).max(axis=1)
    tol = 256 * np.finfo(float).eps * scale
    bad = np.flatnonzero(det.min(axis=1) <= tol)
    if bad.size:
        raise ValueError(f"nonpositive or singular Jacobian in cell {offset + bad[0]}")
    b = det.reshape(-1, 3, 3, 3)
    for axis in (1, 2, 3):
        b = np.moveaxis(np.moveaxis(b, axis, -1) @ _BERNSTEIN.T, -1, axis)
    for cell in np.flatnonzero(b.min(axis=(1, 2, 3)) <= tol):
        if not _positive(b[cell], tol[cell]):
            raise ValueError(f"cannot establish positive Jacobian in cell {offset + cell}")
    return jac[:, 13], det if all_determinants else det[:, 13]


def _mass_quadratic(samples):
    """Detect quadratic terms of det(J) on the existing 3 by 3 by 3 grid."""
    grid = samples.reshape(-1, 3, 3, 3)
    tol = 256 * np.finfo(float).eps * samples.max(axis=1)
    quadratic = np.zeros(len(samples), dtype=bool)
    for axis in (1, 2, 3):
        # Second differences on all nine parallel lines vanish exactly
        # when the triquadratic determinant is affine along this axis.
        delta = np.diff(grid, n=2, axis=axis)
        quadratic |= np.max(np.abs(delta), axis=(1, 2, 3)) > tol
    return quadratic


def _consistent_mass(x, det, samples):
    """Scalar unit-density mass, using the lowest exact tensor rule per cell."""
    mass = N.T @ (det[:, :, None] * N)
    higher = _mass_quadratic(samples)
    if np.any(higher):
        # N_i N_j det(J) can be quartic in any of the three coordinates.
        jac = x[higher].swapaxes(-1, -2)[:, None] @ _DN3
        dv = np.linalg.det(jac) * _WEIGHTS3
        mass[higher] = _N3.T @ (dv[:, :, None] * _N3)
    return mass


def _strain(grad):
    """Map a batch of basis gradients to symmetric engineering strains."""
    size = 3 * grad.shape[-2]
    b = np.zeros(grad.shape[:-2] + (6, size))
    for i in range(3):
        b[..., i, i::3] = grad[..., i]
    for component, (i, j) in enumerate(((0, 1), (1, 2), (0, 2)), 3):
        b[..., component, i::3] = grad[..., j]
        b[..., component, j::3] = grad[..., i]
    return b


def _integrate(left, right, weighted_d):
    return (left.swapaxes(-1, -2) @ (weighted_d @ right)).sum(axis=1)


def strain_mode(value):
    """Canonical small-strain brick enhancement, shared by archives and live models."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value == "centered":
        return "centered"
    raise ValueError("enhanced must be a Boolean scalar or the string 'centered'")


def _elements(x, d, rho, enhanced, offset):
    x = x - x.mean(axis=1, keepdims=True)  # retain precision for translated grids
    jac0, samples = _check_geometry(x, offset, all_determinants=True)
    det0 = samples[:, 13]
    jac = x.swapaxes(-1, -2)[:, None] @ _DN
    det = np.linalg.det(jac)
    b = _strain(_DN @ np.linalg.inv(jac))
    weighted_d = det[:, :, None, None] * d[:, None]
    if enhanced:
        # Both choices have zero volume-averaged strain on a distorted cell.
        # Centering retains an unscaled linear bending mode on extrusions,
        # even if section thickness varies across a chordwise strip.
        if enhanced == "centered":
            mean = (det @ GAUSS) / det.sum(axis=1, keepdims=True)
            q = GAUSS[None] - mean[:, None]
            grad = q[..., None] * np.linalg.inv(jac0)[:, None]
        else:
            grad = GAUSS[None, :, :, None] * np.linalg.inv(jac0)[:, None]
            grad *= (det0[:, None] / det)[:, :, None, None]
        h = _strain(grad)
        internal = np.linalg.solve(_integrate(h, h, weighted_d), _integrate(h, b, weighted_d))
        b -= h @ internal[:, None]
    ke = _integrate(b, b, weighted_d)
    me = _consistent_mass(x, det, samples) * rho[:, None, None]
    return 0.5 * (ke + ke.swapaxes(1, 2)), me, b, det


def integrate(points, cells, stiffness, density, enhanced):
    """Cache element matrices, strain recovery operators and volume weights."""
    count = len(cells)
    k = np.empty((count, 24, 24))
    m = np.empty((count, 8, 8))  # vector mass = m tensor I3
    b = np.empty((count, 8, 6, 24))
    w = np.empty((count, 8))
    for start in range(0, count, 256):
        group = slice(start, start + 256)
        k[group], m[group], b[group], w[group] = _elements(
            points[cells[group]], stiffness[group], density[group], enhanced, start
        )
    return k, m, b, w


def principal(stress):
    """Principal normal stresses from largest to smallest, in Pa."""
    return np.linalg.eigvalsh(stress[..., _TENSOR_INDEX])[..., ::-1]


def von_mises(stress):
    """J2 equivalent stress, in Pa."""
    x, y, z, xy, yz, xz = np.moveaxis(stress, -1, 0)
    return np.sqrt(
        0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) + 3.0 * (xy**2 + yz**2 + xz**2)
    )
