"""Verify dry modes and replay archived force patterns as harmonic excitations.

Use a span-ordered band factor for the eigensolve and a second, complex LU
for all free degrees of freedom. No evolving flow or inertia correction
enters either dry solve.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.linalg.lapack import zgbsv
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh

from terra.harmonic_design import tip_measurement
from terra.layup import clamped_wing, physical_density
from terra.mesh import skin
from terra.output import save_json, sha256
from terra.solid_hex import strain_mode
from terra.wing_cut import archived_cut
from tools.mass_budget import _json, _match, _source, audit

ORDERS = (1, 4, 10, 20, 36)
CUT_PROBE_HZ = 278.135  # Fixed after observing the dry 97% mass cut.


def _order(mesh, solid):
    ids = np.arange(len(mesh.points)) if mesh.node_ids is None else mesh.node_ids
    i, j, k = np.unravel_index(ids, tuple(d + 1 for d in mesh.shape))
    by_span = np.lexsort((k, i, j))
    dof = np.arange(mesh.points.size).reshape(-1, 3)[by_span]
    return dof[~solid.fixed[by_span]]


def _width(a):
    i, j = a.nonzero()
    return int(np.max(np.abs(i - j)))


def _defects(k, m, w2, v):
    mass = m @ v
    ortho = float(np.max(np.abs(v.T @ mass - np.eye(len(w2)))))
    target = mass * w2
    error = np.linalg.norm(k @ v - target, axis=0) / np.linalg.norm(target, axis=0)
    if not (np.isfinite(w2).all() and (w2 > 0).all() and ortho < 1e-8 and error.max() < 1e-5):
        raise ValueError(f"inconsistent modes, residual {error.max()}, mass defect {ortho}")
    return dict(max_relative_residual=float(error.max()), max_mass_orthogonality_error=ortho)


def _modes(k, m, count, loads):
    """Mass-normalized Ritz pairs with a real banded Cholesky inverse of K."""
    n = k.shape[0]
    if not 0 < count < n:
        raise ValueError("invalid dry mode count")
    a = k.tocoo()
    keep = a.row >= a.col
    shift = a.row[keep] - a.col[keep]
    band = np.zeros((int(max(shift)) + 1, n), order="F")
    band[shift, a.col[keep]] = a.data[keep]
    factor = cholesky_banded(band, lower=True, overwrite_ab=True)

    def solve(b):
        return cho_solve_banded((factor, True), b, check_finite=False)

    inv = LinearOperator(k.shape, matvec=solve, dtype=float)
    v0 = np.random.default_rng(0).standard_normal(n)
    w2, v = eigsh(k, k=count, M=m, sigma=0.0, which="LM", OPinv=inv, v0=v0)
    order = np.argsort(w2)
    w2, v = w2[order], v[:, order]
    return w2, v, _defects(k, m, w2, v), solve(loads)


def _direct(k, m, loads, frequency, beta):
    """Direct linear solve for Im(U exp(iωt)) under proportional damping."""
    omega = 2 * np.pi * frequency
    width = max(_width(k), _width(m))
    size = 3 * width + 1
    if size * k.shape[0] * 16 > 110 * 1024**2:
        raise ValueError("complex band exceeds study allocation")
    # LAPACK reserves width additional rows for fill from row interchanges.
    band = np.zeros((size, k.shape[0]), dtype=complex, order="F")
    for op, c in ((k, 1 + 1j * omega * beta), (m, -(omega**2))):
        x = op.tocoo()
        band[2 * width + x.row - x.col, x.col] += c * x.data
    rhs = np.array(loads, dtype=complex, order="F", copy=True)
    lu, piv, u, info = zgbsv(width, width, band, rhs, overwrite_ab=True, overwrite_b=True)
    if info:
        raise ValueError(f"failed direct dynamic solve (LAPACK status {info})")
    del lu, piv, band
    ku = k @ u
    residual = ku * (1 + 1j * omega * beta) - omega**2 * (m @ u) - loads
    error = np.linalg.norm(residual, axis=0) / np.linalg.norm(loads, axis=0)
    work = -np.pi * np.imag((loads.conj() * u).sum(axis=0))
    loss = np.pi * omega * beta * np.real((u.conj() * ku).sum(axis=0))
    if not (error.max() < 1e-5 and np.allclose(work, loss, rtol=1.0e-6, atol=0)):
        raise ValueError(
            f"inconsistent dry response, residual {error.max()}, work {work}, loss {loss}"
        )
    return u, error, work


def _metric(s, weights):
    """Consistent mass from a subset of bricks or a changed inertia density."""
    n = len(s.points)
    rows = np.repeat(s.cells, 8, axis=1)
    cols = np.tile(s.cells, (1, 8))
    sums = sparse.coo_matrix(
        ((weights[:, None, None] * s._me).ravel(), (rows.ravel(), cols.ravel())), shape=(n, n)
    ).tocsr()
    return sparse.kron(sums, sparse.eye(3), format="csr")


def _match_modes(reference, test, metric, count=10):
    """Maximum total MAC with distinct test modes on the same physical support."""
    a, b = reference[:, :count], test
    ma, mb = metric @ a, metric @ b
    da, db = (ma * a).sum(axis=0), (mb * b).sum(axis=0)
    if b.shape[1] < count or a.shape[1] != count or not (da > 0).all() or not (db > 0).all():
        raise ValueError("insufficient comparable mode shapes")
    mac = (a.T @ mb) ** 2 / da[:, None] / db
    if mac.max() > 1 + 1.0e-9:
        raise ValueError("inconsistent mode overlap")
    _, cols = linear_sum_assignment(-mac)
    best = mac[np.arange(count), cols]
    first_six = mac[:6, :6].copy()
    mac[np.arange(count), cols] = -1.0
    return dict(
        rank=cols + 1,
        mac=best,
        next_best_mac=mac.max(axis=1),
        test_shell_mass_share=db[cols],
        leading_mac=first_six,
    )


def _directions(alpha_deg, m, v):
    """Kinetic energy fractions along the chord, span and section normal."""
    a = np.deg2rad(alpha_deg)
    axes = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    states = v.reshape(-1, 3, v.shape[1])
    shares = {}
    for name, e in zip(("chord", "span", "normal"), axes):
        component = np.einsum("j,njk->nk", e, states)
        shares[name] = (component * (m[::3, ::3] @ component)).sum(axis=0)
    _match(sum(shares.values()), np.ones(v.shape[1]), "directional modal mass")
    return shares


def _modal(w2, v, forces, omega, beta, u0):
    """Two reduced approximations, with and without the static flexibility of omitted modes."""
    p = v.T @ forces
    g = 1 + 1j * omega * beta
    basis = v @ (p / ((w2 * g - omega**2)[:, None]))
    projected = v @ (p / w2[:, None])
    return basis, basis + (u0 - projected) / g


def _response(k, m, f, probe, w2, v, static, frequency, beta):
    u, error, work = _direct(k, m, f, frequency, beta)
    tip = probe @ u

    def relative(q, ref):
        return float(np.linalg.norm(q - ref) / np.linalg.norm(ref))

    def size(x):
        return float(np.sqrt(np.vdot(x, m @ x).real))

    norm = size(u)
    convergence = []
    for r in ORDERS:
        trial, corrected = _modal(w2[:r], v[:, :r], f, 2 * np.pi * frequency, beta, static)
        convergence.append(
            dict(
                modes=r,
                tip_error=relative(probe @ trial, tip),
                displacement_error=size(trial - u) / norm,
                corrected_tip_error=relative(probe @ corrected, tip),
                corrected_displacement_error=size(corrected - u) / norm,
            )
        )
    return dict(
        frequency_Hz=frequency,
        rayleigh_s=beta,
        tip_amplitudes_m=np.abs(tip),
        tip_phase_deg=np.angle(tip, deg=True),
        rms_of_tip_amplitudes_m=float(np.linalg.norm(tip) / np.sqrt(len(tip))),
        input_work_per_cycle_J=work,
        max_relative_residual=float(error.max()),
        truncation=convergence,
    )


def _check_archived(c, s, source, meta, k, free):
    """The original FSI basis used a density reduction that varies through thickness."""
    effective = _metric(s, 1.0 - c.rho_kg_m3 / physical_density(s))
    _match(effective.sum() / 3, meta["effective_mass_kg"], "effective mass")
    with np.load(source / "modes.npz") as data:
        freq = data["frequency"]
        modes = data["shapes"]
    _match(freq, meta["frequencies_Hz"], "stored frequencies")
    if modes.shape != (c.modes, *s.points.shape) or np.any(modes[:, s.fixed]):
        raise ValueError("incorrect archived modal basis or root support")
    basis = modes.reshape(c.modes, -1).T
    defects = _defects(k, effective[free][:, free], (2 * np.pi * freq) ** 2, basis[free])
    return dict(frequencies_Hz=freq, corrected_mass_kg=meta["effective_mass_kg"], **defects), basis


def _solve_case(c, full, source, cuts, key, loads, original, meta):
    uncut = key == "uncut"
    folder = cuts / key
    if uncut:
        mesh = full
        nodes = np.arange(len(full.points))
    else:
        with np.load(folder / "binary.npz") as z:
            mesh = archived_cut(c, full, folder, z)
        nodes = mesh.node_ids
    s = clamped_wing(c, mesh)
    s._supports()
    _match(s.mass, original["mass_kg"], "assembled dry mass")
    _match(s.M.sum() / 3, s.mass, "consistent matrix integral")
    with np.load((source / "fields.npz") if uncut else folder / "binary.npz") as z:
        if not np.array_equal(s.orientations, z["orientations"]) or not np.array_equal(
            [a.id for a in s.materials], z["material_ids"]
        ):
            raise ValueError("inconsistent cell material or orientation")
        if not uncut and (
            not np.array_equal(s.fixed, z["fixed"])
            or strain_mode(z["enhanced"].item()) != s.enhanced
        ):
            raise ValueError("changed clamp or element formulation")
    free = _order(mesh, s)
    k, m = (a[free][:, free] for a in (s.K, s.M))
    f = loads[:, nodes].reshape(len(loads), -1).T[free]
    probe = tip_measurement(c, mesh).ravel()[free]
    record = dict(mass_kg=s.mass, free_dofs=len(free))
    metric = stored = None
    if uncut:
        metric = _metric(s, skin(mesh.shape))
        _match(metric.sum() / 3, original["protected_mass_kg"], "common shell mass")
        record["archived_effective"], stored = _check_archived(c, s, source, meta, k, free)
    del s
    w2, v, record["dry"], u0 = _modes(k, m, ORDERS[-1], f)
    freq = np.sqrt(w2) / (2 * np.pi)
    shapes = np.zeros((full.points.size, len(w2)))
    global_ids = (3 * nodes[:, None] + np.arange(3)).ravel()
    shapes[global_ids[free]] = v
    if uncut:
        _match(freq[0], meta["dry_clamped_first_Hz"], "uncut dry frequency")
        record["archived_effective"]["to_dry"] = _match_modes(stored, shapes, metric)
    static = (u0 * f).sum(axis=0)
    _match(static, original["case_compliance_J"], "recomputed compliance")
    captured = np.cumsum(np.sum((v.T @ f) ** 2, axis=1) / w2) / static.sum()
    if captured[-1] > 1 + 1.0e-7:
        raise ValueError("captured compliance exceeds full-space compliance")
    beta = c.zeta_first / (np.pi * freq[0])
    record.update(
        frequencies_Hz=freq,
        rayleigh_s=beta,
        kinetic_fractions=_directions(c.alpha_deg, m, v[:, :12]),
        static_tip_m=probe @ u0,
        static_compliance_captured=captured[np.array(ORDERS) - 1],
    )
    cases = [
        ("gust_rate", c.gust_frequency_Hz, beta),
        ("cut_probe", CUT_PROBE_HZ, beta),
        ("uncut_first", meta["dry_clamped_first_Hz"], beta),
    ]
    if not uncut:
        cases.append(("cut_probe_fixed_beta", CUT_PROBE_HZ, meta["rayleigh_s"]))
        cases.append(("uncut_first_fixed_beta", meta["dry_clamped_first_Hz"], meta["rayleigh_s"]))
    else:
        _match(beta, meta["rayleigh_s"], "dry stiffness damping")
    for label, frequency, b in cases:
        record[label] = _response(k, m, f, probe, w2, v, u0, frequency, b)
    return record, shapes, metric


def report(source, cuts):
    """Generate a dry experiment using the exact material masks and archived load vectors."""
    source, cuts = Path(source), Path(cuts)
    data = audit(source, cuts)
    c = _source(source)
    meta = _json(source, "metadata")
    full = c.structural_geometry
    with np.load(source / "fields.npz") as z:
        loads = z["force"][-3:]
    cases, shapes = {}, {}
    metric = None
    for name, spec in {"uncut": data["envelope"], **data["cuts"]}.items():
        cases[name], shapes[name], common = _solve_case(
            c, full, source, cuts, name, loads, spec, meta
        )
        if name == "uncut":
            metric = common
            cases[name]["shell_mass_share"] = (
                shapes[name][:, :10] * (metric @ shapes[name][:, :10])
            ).sum(axis=0)
        else:
            cases[name]["from_uncut"] = _match_modes(shapes["uncut"], shapes[name], metric)
    return dict(
        scope="Independent sinusoidal replays of three fixed source loads. Dry full-tensor FE.",
        source_fields_sha256=data["source_fields_sha256"],
        source_case_sha256=data["source_case_sha256"],
        source_modes_sha256=sha256(source / "modes.npz"),
        cut_sha256={name: row["sha256"]["binary.npz"] for name, row in data["cuts"].items()},
        steps=data["steps"],
        force_norm_N=np.linalg.norm(loads.reshape(len(loads), -1), axis=1),
        first_mode_damping_ratio=c.zeta_first,
        modal_orders=list(ORDERS),
        shell_mass_kg=metric.sum() / 3,
        volume_from_mass=_match_modes(shapes["mass"], shapes["volume"], metric),
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="completed uncut composite wing")
    parser.add_argument("cuts", type=Path, help="the two output folders from tools.mass_budget")
    parser.add_argument("--out", type=Path, required=True, help="new results JSON")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    result = report(args.source, args.cuts)
    save_json(args.out, result)
    for name, row in result["cases"].items():
        print(name, "first five dry frequencies (Hz)", row["frequencies_Hz"][:5])


if __name__ == "__main__":
    main()
