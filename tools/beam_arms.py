"""Resolve measured changes in cantilever force arms, spatial loads and inertia.

The two runs must be a matched linear / rotating pair from the beam study.
No ASTRA binary or new flow solution is required. See docs/beam-arms.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from terra.beam_rotation import RotatingBeam
from terra.beam_wing import BeamDynamics, _stations
from terra.output import save_json, sha256
from tools.beam_angles import BANDS, _pair
from tools.beam_replay import accepted_record
from tools.beam_study import _close, _test_specimen

# Overlapping intervals are intentional. The early subdivisions distinguish
# the first appreciable torsional load from the subsequent phase drift.
INTERVALS = ((0.0, 0.1), (0.1, 0.25), *BANDS)
BACKGROUND = (0.175, 0.25)


def _window(t, interval):
    lo, hi = interval
    mask = (t > lo + 1e-12) & (t <= hi + 1e-12)
    if mask.sum() < 2:
        raise ValueError(f"need at least two samples in ({lo}, {hi}]")
    return mask


def _project(J, f):
    return np.einsum("inc,nc->i", J, f)


class Arms:
    """Independent cross-product form of the virtual velocities and accelerations.

    The linear beam supplies the basis and reference consistent volume mass.
    Integrate separately from the root to each target in material coordinates.
    No finite-rotation solver methods enter this calculation.
    """

    def __init__(self, d):
        x, y, self.z = d.solid.points.T
        self.xi = x - d.beam.axis
        self.row = np.searchsorted(d.y, y)
        self.d = d
        k = d.count
        self.P = d.theta[self.row, k:]
        self.B = d.slope[self.row]
        nodes, w = np.polynomial.legendre.leggauss(32)
        dry_y = (1 + nodes) * d.beam.span / 2
        self.mass = w * (d.beam.line_mass * d.beam.span / 2)
        self.dry = slice(len(d.y), None)
        stations = np.r_[d.y, dry_y]
        _, twist, self.slope, _, _ = _stations(stations, d.beam, k)
        self.twist = twist[:, k:]
        self.weights = weights = stations[:, None] * w / 2
        points = stations[:, None] * (1 + nodes) / 2
        self.inner = b = _stations(points.ravel(), d.beam, k)[2].reshape(*points.shape, k)
        self.gram = np.einsum("sg,sgi,sgj->sij", weights, b, b)[: len(d.y)]

    def tangent(self, force):
        """Hessian of the work of a constant spatial load at rest, by force direction."""
        fx, fy, fz = force.T
        P, B = self.P, self.B
        k = self.d.count
        result = np.zeros((3, 2 * k, 2 * k))
        gx, gy, gz = result
        gx[k:, k:] = -P.T @ (P * (self.xi * fx)[:, None])
        gy[:k, :k] = -np.einsum("s,sij->ij", np.bincount(self.row, weights=fy), self.gram)
        gy[:k, k:] = -B.T @ (P * (self.xi * fy)[:, None])
        gy[k:, :k] = gy[:k, k:].T
        gz[k:, k:] = -P.T @ (P * (self.z * fz)[:, None])
        gz[:k, :k] = -B.T @ (B * (self.z * fz)[:, None])
        return result

    def frame(self, q, v, a):
        """Wet Jacobian, Cartesian acceleration and generalized dry inertia."""
        k, beam = self.d.count, self.d.beam
        B, P = self.slope, self.twist
        beta, theta = B @ q[:k], P @ q[k:]
        sb, cb = np.sin(beta), np.cos(beta)
        st, ct = np.sin(theta), np.cos(theta)
        tangent = np.column_stack((np.zeros(len(B)), cb, -sb))
        up = np.column_stack((np.zeros(len(B)), sb, cb))
        chord = np.column_stack((ct, -sb * st, -cb * st))
        normal = np.column_stack((st, sb * ct, cb * ct))

        # The virtual angular velocity is -ex * delta_beta + t * delta_theta.
        W = np.zeros((2 * k, len(B), 3))
        W[:k, :, 0] = -B.T
        W[k:] = P.T[:, :, None] * tangent
        omega = np.einsum("i,isc->sc", v, W)
        alpha = np.einsum("i,isc->sc", a, W) - up * ((B @ v[:k]) * (P @ v[k:]))[:, None]

        # Integrate the varying tangent, retaining the centripetal term.
        b = self.inner @ q[:k]
        s, c = self.weights * np.sin(b), self.weights * np.cos(b)
        Jr = np.zeros_like(W)
        Jr[:k, :, 1] = -np.einsum("sg,sgi->is", s, self.inner)
        Jr[:k, :, 2] = -np.einsum("sg,sgi->is", c, self.inner)
        ar = np.einsum("i,isc->sc", a, Jr)
        speed2 = (self.inner @ v[:k]) ** 2
        ar[:, 1] -= np.sum(c * speed2, axis=1)
        ar[:, 2] += np.sum(s * speed2, axis=1)

        def rotation(rows, radius):
            w = omega[rows]
            return np.cross(W[:, rows], radius), np.cross(alpha[rows], radius) + np.cross(
                w, np.cross(w, radius)
            )

        i = self.row
        Jp, ap = rotation(i, self.xi[:, None] * chord[i] + self.z[:, None] * normal[i])
        g = self.dry
        Jd, ad = rotation(g, chord[g])
        # Dry line integral about the mass axis, including its polar inertia.
        Jg = Jr[:, g] + beam.offset * Jd
        ag = ar[g] + beam.offset * ad
        dry = _project(Jg, self.mass[:, None] * ag)
        dry += beam.radius**2 * _project(Jd, self.mass[:, None] * ad)
        return Jr[:, i] + Jp, ar[i] + ap, dry


def _read(folder, motion):
    c, b, n, zeta, rec = accepted_record(folder, motion=motion)
    _test_specimen(c)
    if c.outer_time_scheme != "endpoint" or b.compression_g != 0:
        raise ValueError("expected endpoint loads without a preload")
    q, v, a = (rec[k] for k in ("q", "qv", "qa"))
    if any(np.any(rec[k][0]) for k in ("q", "qv", "qa", "Q")):
        raise ValueError("expected an initially quiescent beam")
    _close(np.diff(q, axis=0), (v[:-1] + v[1:]) * (c.dt / 2), "position step", atol=5e-15)
    _close(np.diff(v, axis=0), (a[:-1] + a[1:]) * (c.dt / 2), "velocity step", atol=5e-13)
    cls = BeamDynamics if motion == "linear" else RotatingBeam
    d = cls(c, c.structural_geometry, b, n, zeta)
    _close(rec["M_displaced"], d.M_displaced, "displaced inertia")
    with np.load(folder / "fields.npz") as f, np.load(folder / "coordinates.npz") as s:
        step = f["step"]
        if (
            step.ndim != 1
            or step.dtype.kind != "i"
            or len(step) < 2
            or step[0] != 1
            or step[-1] != c.steps
            or np.any(np.diff(step) <= 0)
        ):
            raise ValueError("expected ordered frames covering the whole release")
        _close(s["step"], step, "force clock", rtol=0)
        _close(s["phi"], d.phi, "reference basis")
        _close(f["points"], d.solid.points, "force locations")
        _close(f["cells"], d.solid.cells, "force mesh", rtol=0)
        rec["step"] = step
        for key in ("force", "a") if motion == "rotating" else ("force",):
            x = f[key]
            if x.shape != (len(step), *d.solid.points.shape) or not np.isfinite(x).all():
                raise ValueError(f"invalid field {key}")
            rec[key] = x
    # An axial force at z=0 has zero linear virtual work, yet contributes
    # to the tangent. Check the spatial resultants as well as the projection.
    keys = (
        "step",
        "time_s",
        "drag_N",
        "side_N",
        "lift_N",
        "twist_deg",
        "tip_z_m",
        "max_rotation_rad",
        "inlet_m_s",
        "gust_m_s",
        "ratio",
    )
    with (folder / "history.csv").open() as stream:
        header = next(stream).strip().split(",")
        hist = np.loadtxt(stream, delimiter=",", usecols=[header.index(k) for k in keys])
    if hist.shape != (c.steps, len(keys)) or not np.isfinite(hist).all() or max(hist[:, -1]) > 1:
        raise ValueError("expected a complete accepted history")
    _close(hist[:, 0], np.arange(1, c.steps + 1), "steps", rtol=0)
    _close(hist[:, 1], rec["t"][1:], "history time")
    _close(hist[step - 1, 2:5], rec["force"].sum(axis=1), "spatial resultant", atol=1e-10)
    rec["tip"] = np.vstack(((0.0, 0.0), np.column_stack((np.deg2rad(hist[:, 5]), hist[:, 6]))))
    rec["rotation"] = np.r_[0.0, hist[:, 7]]
    rec["inlet"] = hist[:, 8:10].copy()
    return d, rec


def _inertia(d, right):
    """Move the nonlinear excess inertia to the load side on every accepted step.

    Evaluate the mass operator directly. Inferring this term from the measured
    imbalance would make the tip reconstruction insensitive to a corrupt Q.
    """
    q, v, a, Q = (right[k] for k in ("q", "qv", "qa", "Q"))
    correction = np.empty_like(q)
    for i, (x, u, w) in enumerate(zip(q, v, a)):
        mass, bias = d.inertia(x, u)
        correction[i] = (d.M - mass) @ w - bias
    inertia = a @ d.M.T - correction
    spring, damper = q @ d.K.T, v @ d.C.T
    residual = inertia + spring + damper - Q
    scale = abs(inertia) + abs(spring) + abs(damper) + abs(Q)
    if np.any(abs(residual) > 2e-11 + 2e-11 * scale):
        raise ValueError("rotating generalized forces fail equilibrium")
    return correction, np.max(abs(residual))


def _frame_terms(arms, left, right, inertia):
    """Separate exact changes on saved wet frames. Follow signs on the load side."""
    d = arms.d
    rows = []
    for j, i in enumerate(right["step"]):
        q, v, a = (right[k][i] for k in ("q", "qv", "qa"))
        J, acc, dry = arms.frame(q, v, a)
        _close(acc, right["a"][j], "spatial acceleration", atol=2e-10)
        f0, f1 = left["force"][j], right["force"][j]
        _close(_project(d.phi, f0), left["Q"][i], "linear nodal loads", atol=2e-12)
        _close(_project(J, f1), right["Q"][i], "rotating nodal loads", atol=2e-12)
        displaced = np.zeros_like(q)
        if d.M_displaced.any():
            displaced = _project(J, (d.solid.fluid_inertia @ acc.ravel()).reshape(-1, 3))
        dry_delta = d.dry_M @ a - dry
        fluid_delta = displaced - d.M_displaced @ a
        # Two identical endpoint differences with opposite assignment of
        # the cross term (J-phi)^T (f1-f0). Their mean is symmetric.
        arm_xyz = np.einsum("inc,nc->ci", J - d.phi, f1)
        arm = arm_xyz.sum(axis=0)
        other = _project(J - d.phi, f0)
        force = _project(d.phi, f1 - f0)
        reverse = _project(J, f1 - f0)
        delta = right["Q"][i] - left["Q"][i]
        _close(arm + force, delta, "force split", atol=4e-12)
        _close(other + reverse, delta, "reverse split", atol=4e-12)
        first = arms.tangent(f1).sum(axis=0) @ q
        rows.append(
            dict(
                arm=arm,
                arm_x=arm_xyz[0],
                arm_y=arm_xyz[1],
                arm_z=arm_xyz[2],
                spatial=force,
                arm_at_linear_load=other,
                spatial_on_rotated=reverse,
                midpoint_arm=0.5 * (arm + other),
                midpoint_spatial=0.5 * (force + reverse),
                first_order_arm=first,
                higher_order_arm=arm - first,
                dry_inertia=dry_delta,
                displaced_inertia=fluid_delta,
                inertia=dry_delta + fluid_delta,
                raw_change=delta,
            )
        )
    terms = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    _close(terms["inertia"], inertia[right["step"]], "effective inertia", atol=3e-10)
    return terms


def _background(arms, t, force, interval):
    """Constant spatial forces measured in one stated averaging interval."""
    mask = _window(t, interval)
    f = np.mean(force[mask], axis=0)
    d, k = arms.d, arms.d.count
    G = arms.tangent(f)
    _close(G, G.transpose(0, 2, 1), "symmetric work Hessian", atol=1e-12)
    # The station's twist basis enters twice. Once for the measured
    # rotation, once for the virtual rotation that defines the moment.
    parts = {}
    for name, side in (("forward", arms.xi < 0), ("aft", arms.xi >= 0)):
        axial = f[side, 0]
        weight = arms.P[side, 0] ** 2
        parts[name] = dict(
            force_x_N=axial.sum(),
            tangent_Nm=-(weight * axial) @ arms.xi[side],
        )
    _close(sum(p["tangent_Nm"] for p in parts.values()), G[0, k, k], "axial torque")
    return G, dict(
        interval_s=interval,
        samples=mask.sum(),
        first_s=t[mask][0],
        last_s=t[mask][-1],
        force_N=f.sum(axis=0),
        axial_by_side_of_spar=parts,
        torsion_1_K_Nm=d.K[k, k],
        torsion_1_tangent_xyz_Nm=G[:, k, k],
        torsion_1_tangent_over_K=G[:, k, k].sum() / d.K[k, k],
        axial_torsion_1_over_K=G[0, k, k] / d.K[k, k],
        eigenvalues_relative_to_K=linalg.eigvalsh(G.sum(axis=0), d.K),
        tangent_xyz_Nm=G,
    )


def _modes(M, K, G):
    """Scale check on the constant reference operator, without a fluid response."""
    values, basis = linalg.eigh(K, M)
    r = len(M) // 2
    if min(values) <= 0 or np.any(K[:r, r:]):
        raise ValueError("expected positive, separate bending and twist stiffness blocks")

    def frequencies(w2):
        # Preserve nonpositive eigenvalues explicitly. A negative one has
        # no real oscillation frequency, even for this undamped operator.
        return dict(
            squared_omega_s2=w2,
            frequency_Hz=[np.sqrt(x) / (2 * np.pi) if x >= 0 else None for x in w2],
        )

    def shifted(g):
        w2, modes = linalg.eigh(K - g, M)
        return dict(
            **frequencies(w2),
            same_index_overlap_squared=np.diag(basis.T @ M @ modes) ** 2,
            tangent_over_K_in_reference_basis=np.diag(basis.T @ g @ basis) / values,
        )

    twist = basis[r:]
    return dict(
        reference=frequencies(values),
        reference_twist_energy_fraction=np.sum(twist * (K[r:, r:] @ twist), axis=0) / values,
        axial_only=shifted(G[0]),
        all_directions=shifted(G.sum(axis=0)),
    )


def _tip_terms(M, C, K, dt, tip, forces):
    """Map additive recorded inputs to their parts of the same tip trajectory.

    A zero-initial-state discrete Green operator. Columns sum to the
    measured difference when their sum is M delta_a + C delta_v + K delta_q.
    """
    r = len(M)
    n, coordinates, terms = forces.shape
    if coordinates != r or not n or np.any(forces[0]):
        raise ValueError("expected zero initial forcing in each coordinate")
    # First-order form of the constant reference operator. The trapezoidal
    # identity is exact for the accepted coordinate and velocity increments.
    A = np.zeros((2 * r, 2 * r))
    A[:r, r:] = np.eye(r)
    A[r:] = -linalg.solve(M, np.hstack((K, C)), assume_a="pos")
    B = np.zeros((2 * r, r))
    B[r:] = linalg.solve(M, np.eye(r), assume_a="pos")
    H = (dt / 2) * A
    inverse = linalg.solve(np.eye(2 * r) - H, np.hstack((np.eye(2 * r) + H, (dt / 2) * B)))
    S, L = inverse[:, : 2 * r], inverse[:, 2 * r :]
    response = np.zeros((n, *tip.shape[:-1], terms))
    x = np.zeros((2 * r, terms))
    for i in range(1, n):
        x = S @ x + L @ (forces[i] + forces[i - 1])
        response[i] = tip @ x[:r]
    return response


def _tip_map(arms, left, right):
    """Tip twist and quarter-chord height. Only height has a nonlinear observation."""
    d, q = arms.d, right["q"]
    xi = 0.25 * d.beam.chord - d.beam.axis
    tip = np.stack((d.theta[-1], -d.h[-1] - xi * d.theta[-1]))
    theta, beta = q @ d.theta[-1], q[:, : d.count] @ d.slope[-1]
    extra = xi * (theta - np.cos(beta) * np.sin(theta))
    for i in range(0, len(q), 1024):
        block = slice(i, i + 1024)
        b = q[block, : d.count] @ arms.slope[arms.dry].T
        extra[block] += (b - np.sin(b)) @ (arms.mass / d.beam.line_mass)
    rotating = q @ tip.T
    rotating[:, 1] += extra
    _close(right["tip"], rotating, "rotating tip", atol=1e-12)
    _close(left["tip"], left["q"] @ tip.T, "linear tip", atol=1e-12)
    return tip, extra


def _response(arms, left, right, inertia, G, alternatives):
    """Fixed-reference transfers. The residual load contains all other effects."""
    d, q = arms.d, right["q"]
    terms = np.empty((*q.shape, 4 + len(alternatives)))
    axial = q @ G[0].T
    other = q @ (G[1] + G[2]).T
    terms[:, :, 0], terms[:, :, 1] = axial, other
    terms[:, :, 2] = right["Q"] - left["Q"] - axial - other
    terms[:, :, 3] = inertia
    for i, g in enumerate(alternatives.values(), 4):
        terms[:, :, i] = q @ g[0].T
    tip, extra = _tip_map(arms, left, right)
    parts = _tip_terms(d.M, d.C, d.K, d.dt, tip, terms)
    measured = right["tip"] - left["tip"]
    gap = parts[:, :, :4].sum(axis=2) - measured
    gap[:, 1] += extra
    _close(gap, np.zeros_like(gap), "tip reconstruction", rtol=0, atol=2e-10)
    # Move G delta_q to the left. Then the arm input is G qL and the
    # *same* measured remaining load and inertia close the new split.
    # The sum is invariant but the projections need not be.
    terms[:, :, 0] = left["q"] @ G[0].T
    terms[:, :, 1] = left["q"] @ (G[1] + G[2]).T
    shifted = _tip_terms(d.M, d.C, d.K - G.sum(axis=0), d.dt, tip, terms[:, :, :4])
    shifted_gap = shifted.sum(axis=2) - measured
    shifted_gap[:, 1] += extra
    _close(
        shifted_gap, np.zeros_like(shifted_gap), "shifted tip reconstruction", rtol=0, atol=2e-10
    )
    # The spatially fixed tangent is conservative. Work on an open
    # interval reduces exactly to the endpoint of a quadratic form.
    work = np.sum(0.5 * (axial[1:] + axial[:-1]) * np.diff(q, axis=0))
    target = 0.5 * (q[-1] @ axial[-1] - q[0] @ axial[0])
    _close(work, target, "axial work identity", atol=2e-12)
    keys = ("mean_axial", "mean_other", "remaining_load", "inertia", *alternatives)

    def components(values):
        labels = keys[: values.shape[-1]]
        return (
            dict(zip(labels, np.rad2deg(values[:, 0].T))),
            dict(zip(labels, values[:, 1].T), tip_map=extra),
        )

    twist, z = components(parts)
    twist2, z2 = components(shifted)
    motions = dict(
        tip_twist_deg=(np.rad2deg(measured[:, 0]), twist, twist2),
        tip_z_m=(measured[:, 1], z, z2),
    )
    return motions, dict(
        peak_tip_reconstruction_error_rad=max(abs(gap[:, 0])),
        peak_shifted_tip_error_rad=max(abs(shifted_gap[:, 0])),
        peak_height_reconstruction_error_m=max(abs(gap[:, 1])),
        peak_shifted_height_error_m=max(abs(shifted_gap[:, 1])),
        mean_axial_work_J=work,
        mean_axial_endpoint_J=target,
    )


def _stats(target, parts):
    """Signed projections on the total. Large cancelling terms are allowed."""
    scale = np.sum(target**2)
    return dict(
        rms=np.sqrt(scale / len(target)),
        terms={
            k: dict(
                rms=np.sqrt(np.sum(value**2) / len(target)),
                signed_projection=np.sum(value * target) / scale if scale else None,
            )
            for k, value in parts.items()
        },
    )


def _report(d, right, interval, terms, motions):
    t, steps = right["t"], right["step"]
    mask = _window(t[steps], interval)
    clock = _window(t, interval)
    take = {k: x[mask] for k, x in terms.items()}
    effective = take["raw_change"] + take["inertia"]
    # The dual norm avoids dependence on coordinate scaling across modes.
    L = linalg.cholesky(d.K, lower=True)

    def dual(a):
        return linalg.solve_triangular(L, a.T, lower=True).T

    report = dict(
        interval_s=interval,
        frames=mask.sum(),
        frame_limits_s=t[steps][mask][[0, -1]],
        accepted_steps=clock.sum(),
        max_rotation_rad=max(right["rotation"][clock]),
        first_torsion_Nm=_stats(effective[:, d.count], {k: v[:, d.count] for k, v in take.items()}),
        first_bending_Nm=_stats(effective[:, 0], {k: v[:, 0] for k, v in take.items()}),
        all_dual_sqrt_J=_stats(dual(effective), {k: dual(v) for k, v in take.items()}),
    )
    for label, (measured, parts, shifted) in motions.items():
        report[label] = _stats(measured[clock], {k: v[clock] for k, v in parts.items()})
        report["shifted_" + label] = _stats(
            measured[clock], {k: v[clock] for k, v in shifted.items()}
        )
    return report


def compare(linear, rotating):
    """Audit two releases using their common structural basis and native step clock."""
    folders = (Path(linear), Path(rotating))
    cases = [json.loads((p / "case.json").read_text()) for p in folders]
    _pair(*cases)
    meta = [json.loads((p / "metadata.json").read_text()) for p in folders]
    if not meta[0].get("astra_sha256") or meta[0]["astra_sha256"] != meta[1].get("astra_sha256"):
        raise ValueError("matched branches require a common ASTRA build")
    _, left = _read(folders[0], "linear")
    d, right = _read(folders[1], "rotating")
    for key in ("step", "t", "dry_M", "M_displaced", "C", "K", "inlet"):
        _close(left[key], right[key], key, rtol=0)
    t, step = right["t"], right["step"]
    times = t[step]
    arms = Arms(d)

    base = left["qa"] @ d.M.T + left["qv"] @ d.C.T + left["q"] @ d.K.T - left["Q"]
    _close(base, np.zeros_like(base), "linear equilibrium", atol=1e-10)
    inertia, residual = _inertia(d, right)
    terms = _frame_terms(arms, left, right, inertia)
    G, reference = _background(arms, times, left["force"], BACKGROUND)
    other = {}
    sensitivity = {}
    for name, record, interval in (
        ("axial_wider", left, (0.10, 0.25)),
        ("axial_later", left, (0.25, 0.40)),
        ("axial_rotating", right, BACKGROUND),
    ):
        other[name], sensitivity[name] = _background(arms, times, record["force"], interval)
    motions, checks = _response(arms, left, right, inertia, G, other)
    checks.update(
        peak_linear_residual_Nm=np.max(abs(base)),
        peak_rotating_residual_Nm=residual,
        peak_frame_inertia_error_Nm=np.max(abs(terms["inertia"] - inertia[step])),
    )
    terms["mean_arm"] = right["q"][step] @ G.sum(axis=0).T
    terms["mean_arm_error"] = terms["mean_arm"] - terms["arm"]
    names = (
        "case.json",
        "status.json",
        "metadata.json",
        "fields.npz",
        "coordinates.npz",
        "history.csv",
    )
    return dict(
        case=cases[1],
        astra_sha256=meta[0]["astra_sha256"],
        analysis_sha256=sha256(Path(__file__)),
        inputs=[dict(run=p.name, sha256={k: sha256(p / k) for k in names}) for p in folders],
        checks=checks,
        background=reference,
        undamped_effective_modes=_modes(d.M, d.K, G),
        alternatives=sensitivity,
        intervals=[_report(d, right, w, terms, motions) for w in INTERVALS],
        frames=dict(
            step=step,
            time_s=times,
            first_torsion_Nm={k: v[:, d.count] for k, v in terms.items()},
            **{
                name: dict(
                    delta=measured[step],
                    terms={k: v[step] for k, v in parts.items()},
                    shifted_terms={k: v[step] for k, v in shifted.items()},
                )
                for name, (measured, parts, shifted) in motions.items()
            },
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("linear", type=Path)
    p.add_argument("rotating", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new report file")
    save_json(a.out, compare(a.linear, a.rotating))


if __name__ == "__main__":
    main()
