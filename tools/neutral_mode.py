"""A prescribed Molyneux cantilever path from Terra's finite-wing neutral pole.

The reusable reference uses a positive time exponent and one radian of
complex tip twist. The work study scales this shape to 0.05 degrees.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from terra.beam_wing import beam_case
from terra.output import save_json, sha256

CASE = Path(__file__).resolve().parents[1] / "cases/beam-wing.json"
PANELS = (12, 24)
WAKE = 20
TIP_DEG = 0.05


def _wing(m, n, wake_chords=WAKE):
    config = json.loads(CASE.read_text())
    if config.pop("kind") != "beam-wing":
        raise ValueError("expected the aft-mass beam-wing case")
    c, beam, count, damping = beam_case(config)
    if (
        count != 4
        or damping != 0
        or c.beam_motion != "linear"
        or not np.isclose((beam.axis + beam.offset) / beam.chord, 0.5)
    ):
        raise ValueError("expected the undamped four-shape aft-mass cantilever")
    return beam.wing(
        m=m,
        n=n,
        wake_chords=wake_chords,
        mirror=False,
        count=count,
        rho=c.rho_kg_m3,
        damping=damping,
    )


def _mode(wing):
    # Follow the branch identified by the independent reduced-frequency
    # scan in molyneux_study. Neither tunnel speed nor frequency is imposed.
    pole = wing.neutral(27.0, 45.0)
    u, s = pole.speed_m_s, 1j * pole.omega_rad_s
    D = wing.dynamic_stiffness(u, s)
    scale = wing.scale
    _, singular, vh = np.linalg.svd(scale[:, None] * D * scale)
    if singular[-1] > 1e-9 or singular[-2] < 1e-6:
        raise ArithmeticError("expected one isolated neutral mode")
    q = scale * vh[-1].conj()  # right null vector in physical coordinates
    if abs(wing.tip_p @ q) <= 1e-10 * np.linalg.norm(q):
        raise ArithmeticError("cannot normalize a mode of negligible tip twist")
    q /= wing.tip_p @ q
    # Remove the last roundoff in the tip rotation on its dominant term.
    k = np.argmax(abs(wing.tip_p * q))
    q[k] += (1 - wing.tip_p @ q) / wing.tip_p[k]
    Q = wing.aero(u, s) @ q
    if not np.linalg.norm(D @ q) <= 1e-9 * np.linalg.norm(Q):
        raise ArithmeticError("unresolved neutral equation")
    return pole, q, Q


def _values(pole, q, Q):
    return dict(
        speed_m_s=pole.speed_m_s,
        frequency_Hz=pole.omega_rad_s / (2 * np.pi),
        q_real=q.real.tolist(),
        q_imag=q.imag.tolist(),
        Q_real=Q.real.tolist(),
        Q_imag=Q.imag.tolist(),
    )


def reference():
    """Return a JSON-ready 12 x 24 neutral mode for Re(q exp(+i omega t)).

    In Beam.strips order the four semichord-scaled bending coordinates
    precede four nose-up twist coordinates. Q is fluid-on-wing in J per
    unit generalized coordinate. Multiply q and Q by tip amplitude in rad.
    """
    return _values(*_mode(_wing(*PANELS)))


def work(q, Q, omega, tip_rad):
    """Continuous integral of real force against displacement over one cycle.

    Both phasors are per radian at the tip. Positive work adds energy to
    the wing. The complex power coefficient multiplies exp(+2i omega t).
    """
    q, Q = np.asarray(q), np.asarray(Q)
    if (
        q.ndim != 1
        or not q.size
        or q.size % 2
        or q.shape != Q.shape
        or not np.isfinite([q, Q]).all()
        or not 0 < omega < np.inf
        or not 0 < tip_rad < np.inf
    ):
        raise ValueError(
            "expected matching finite phasors and positive frequency and tip amplitude"
        )
    parts = np.pi * tip_rad**2 * np.imag(q.conj() * Q)
    half = len(parts) // 2
    mean = omega * parts.sum() / (2 * np.pi)
    second = 0.5j * omega * tip_rad**2 * (q @ Q)
    return dict(
        cycle_J=float(parts.sum()),
        bending_J=float(parts[:half].sum()),
        torsion_J=float(parts[half:].sum()),
        coordinate_J=parts.tolist(),
        mean_power_W=float(mean),
        power_2omega_real_W=float(second.real),
        power_2omega_imag_W=float(second.imag),
        min_power_W=float(mean - abs(second)),
        max_power_W=float(mean + abs(second)),
    )


def _pressure(wing, u, omega, q):
    """Independent full bound-circulation solve for three derivative choices.

    Sum the wake influence on the trailing-edge columns before solving.
    Do not use the usual condensed wake, circulation LU or force matrices.
    """
    g = wing.grid
    m, n = g.m, g.n
    step = g.dx / u
    phase = omega * step
    newmark = 2j * np.tan(phase / 2) / step
    lag = np.exp(-1j * phase)
    bdf2 = (3 - 4 * lag + lag**2) / (2 * step)
    A = np.array(g.influence(0, m), dtype=complex, order="F")
    for j in range(0, g.steps, m):
        w = g.influence(m + j, m + j + m).reshape(m * n, m, n)
        shift = np.exp(-1j * phase * np.arange(j + 1, j + m + 1))
        A[:, -n:] += np.einsum("ijk,j->ik", w, shift)
    angle, motion = u * (wing.P @ q), wing.V @ q
    rhs = angle[:, None] + motion[:, None] * np.array([newmark, 1j * omega])
    gamma = linalg.solve(A, rhs, overwrite_a=True)

    def project(i, rate):
        bound = gamma[:, i]
        jump = bound.copy()
        jump[n:] -= bound[:-n]
        # Positive pressure jump lifts the wing and opposes virtual heave.
        return -wing.rho * g.dy * (u * (wing.front.T @ jump) + g.dx * rate * (wing.V.T @ bound))

    return project(0, bdf2), project(1, bdf2), project(1, 1j * omega)


def _sample(m, n, wake_chords, u, omega, q, peak):
    """Hold the motion fixed. No new neutral solve on a changed grid."""
    wing = _wing(m, n, wake_chords)
    Q = wing.aero(u, 1j * omega) @ q
    direct, continuous_v, continuous = _pressure(wing, u, omega, q)
    error = np.linalg.norm(Q - direct) / np.linalg.norm(Q)
    if not error < 1e-10:
        raise ArithmeticError("bound pressure and condensed load disagree")
    return dict(
        m=m,
        n=n,
        wake_chords=wake_chords,
        dt_s=wing.grid.dx / u,
        direct_relative_error=error,
        Q_real=Q.real.tolist(),
        Q_imag=Q.imag.tolist(),
        discrete=work(q, Q, omega, peak),
        analytic_velocity=work(q, continuous_v, omega, peak),
        analytic_derivatives=work(q, continuous, omega, peak),
    )


def _verify(wing, pole, q, Q, peak):
    """Check real power, endpoint work and the structural equations at all phases."""
    omega, u = pole.omega_rad_s, pole.speed_m_s
    dt = wing.grid.dx / u
    delta = omega * dt
    newmark = 2 * np.tan(delta / 2) / dt
    phases = np.arange(128) * (2 * np.pi / 128)
    cycle = work(q, Q, omega, peak)
    W = np.array(cycle["coordinate_J"])
    P0 = cycle["mean_power_W"]
    P2 = complex(cycle["power_2omega_real_W"], cycle["power_2omega_imag_W"])

    def primitive(phi):
        return (P0 * phi + (P2 * np.expm1(2j * phi)).imag / 2) / omega

    def at(phi):
        # Use explicit cos and sin here to test the complex sign convention.
        cosine = peak * np.cos(phi[:, None])
        sine = peak * np.sin(phi[:, None])
        x = cosine * q.real - sine * q.imag
        v = -newmark * (sine * q.real + cosine * q.imag)
        f = cosine * Q.real - sine * Q.imag
        E = 0.5 * np.sum(x * (x @ wing.K) + v * (v @ wing.M), axis=1)
        return x, v, f, E

    x, v, f, E = at(phases)
    y, w, g, F = at(phases + delta)
    dx = y - x
    step = 0.5 * (g + f) * dx
    continuous_v = (omega / newmark) * v
    power = continuous_v * f
    powers = power.sum(axis=1)
    kinetic_rate = -omega * newmark * (x @ wing.M)
    dry_rate = np.sum(continuous_v * (x @ wing.K) + v * kinetic_rate, axis=1)
    residual = x @ (wing.K - newmark**2 * wing.M) + v @ wing.C - f
    phase_power = P0 + (P2 * np.exp(2j * phases)).real
    # An actual cycle spans a noninteger number of time steps. Average over
    # starting phase instead of rounding the period or artificially closing it.
    endpoint = step.mean(axis=0) * (2 * np.pi / delta)
    expected = W * np.sinc(delta / np.pi)
    signed = power.mean(axis=0) * (2 * np.pi / omega)
    exact = primitive(phases + delta) - primitive(phases)
    defects = dict(
        equilibrium=np.linalg.norm(residual) / np.linalg.norm(f),
        newmark_displacement=np.max(abs(dx - 0.5 * dt * (v + w))) / np.max(abs(dx)),
        newmark_velocity=np.max(abs(w - v + 0.5 * dt * newmark**2 * (x + y))) / np.max(abs(w - v)),
        instantaneous_power=np.max(abs(phase_power - powers)) / np.max(abs(powers)),
        dry_energy_rate=np.max(abs(dry_rate - powers)) / np.max(abs(powers)),
        signed_coordinate_work=np.max(abs(W - signed)) / np.max(abs(W)),
        endpoint_coordinate_work=np.max(abs(expected - endpoint)) / np.max(abs(W)),
        step_energy=np.max(abs(step.sum(axis=1) - (F - E))) / np.max(E),
        neutral_step_integral=np.max(abs(step.sum(axis=1) - exact)) / np.max(abs(exact)),
    )
    if not np.all(np.array(list(defects.values())) < 1e-9):
        raise ArithmeticError("neutral energy or power check failed")
    growth = [wing.pole(u * r, omega).growth_per_s for r in (0.99, 1.01)]
    divergence = wing.divergence()
    if not growth[0] < 0 < growth[1] or (divergence is not None and u >= divergence):
        raise ArithmeticError("expected an oscillatory decay-to-growth crossing below divergence")
    phases_report = [
        dict(
            phase_deg=float(np.rad2deg(phases[j])),
            tip_twist_deg=np.rad2deg(x[j] @ wing.tip_p),
            tip_down_m=x[j] @ wing.tip_h,
            power_W=powers[j],
            bending_power_W=power[j, : wing.r // 2].sum(),
            torsion_power_W=power[j, wing.r // 2 :].sum(),
            work_from_zero_J=primitive(phases[j]),
        )
        for j in range(0, len(phases), len(phases) // 8)
    ]
    return dict(
        dt_s=dt,
        period_s=2 * np.pi / omega,
        steps_per_cycle=2 * np.pi / delta,
        omega_rad_s=omega,
        newmark_omega_rad_s=newmark,
        tip_down_real_m_per_rad=(wing.tip_h @ q).real,
        tip_down_imag_m_per_rad=(wing.tip_h @ q).imag,
        growth_at_99_and_101_percent_per_s=growth,
        divergence_m_s=divergence,
        continuous_work=cycle,
        endpoint_coordinate_J=endpoint,
        samples=phases_report,
        relative_defects=defects,
    )


def _trend(rows):
    """Describe a joint grid/time trend at fixed wake length and n = 2m.

    Pairwise intercepts assume W(m) = W_inf + a/m. This is a diagnostic
    assumption for the tested sequence, without a bound on other errors.
    """
    W = {r["m"]: r["discrete"]["cycle_J"] for r in rows if r["n"] == 2 * r["m"]}
    lo, hi = W[12] - W[6], W[24] - W[12]
    return dict(
        apparent_order_6_12_24=np.log2(lo / hi) if lo * hi > 0 else None,
        linear_in_inverse_m_intercepts_J={
            f"{a}_{b}": (b * W[b] - a * W[a]) / (b - a) for a, b in ((6, 12), (12, 24), (18, 24))
        },
    )


def study():
    """Re-evaluate one prescribed path at identical speed, frequency and amplitude."""
    wing = _wing(*PANELS)
    pole, q, Q = _mode(wing)
    peak = np.deg2rad(TIP_DEG)
    fixed = (pole.speed_m_s, pole.omega_rad_s, q, peak)
    panels = [(6, 12), (6, 24), (12, 12), PANELS, (24, 24), (12, 48), (18, 36), (24, 48)]
    checks = _verify(wing, pole, q, Q, peak)
    rows = [_sample(m, n, WAKE, *fixed) for m, n in panels]
    return dict(
        case_sha256=sha256(CASE),
        reference=_values(pole, q, Q),
        reference_panels=PANELS,
        wake_chords=WAKE,
        mirror=False,
        peak_tip_deg=TIP_DEG,
        checks=checks,
        fixed_path_panels=rows,
        joint_refinement=_trend(rows),
        fixed_path_wake=[_sample(*PANELS, wake, *fixed) for wake in (10, 40)],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new JSON path for checks and grid comparisons")
    args = parser.parse_args(argv)
    if args.out is None:
        print(json.dumps(reference(), indent=2, allow_nan=False))
        return
    if args.out.exists():
        parser.error("choose a new output path")
    report = study()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report)
    print(args.out)


if __name__ == "__main__":
    main()
