"""Dry checks for the nonlinear transient operator. No fluid solver required.

Run python -m terra.finite_transient for JSON. Add --csm3 for the ten-second
Turek–Hron gravity benchmark in several reduced spaces.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.special import ellipj, ellipk

from .finite_csm import model
from .finite_dynamics import FiniteNewmark
from .materials import Material
from .mesh import block
from .solid import Solid

# Turek and Hron, Table 11, tip A in m, frequency in Hz.
# https://riemann.mathematik.uni-dortmund.de/papers/TurekHron2006.pdf
REFERENCE = {
    "midrange_m": [-0.014305, -0.063607],
    "amplitude_m": [0.014305, 0.065160],
    "frequency_Hz": 1.0995,
}


def extension(steps, *, modes=None):
    """Nonlinear axial release of one brick, with an exact semidiscrete solution."""
    cube = block((1.0, 1.0, 1.0), (1, 1, 1))
    free_end = cube.nodes("x+")
    fixed = np.ones_like(cube.points, dtype=bool)
    fixed[free_end, 0] = False
    law = Material.isotropic(250.0, 0.0, 1.0)
    solid = Solid(cube.points, cube.cells, law, fixed, enhanced=False)
    maximum = 1.25
    rate = 1.5 * law.E / law.density
    omega = maximum * np.sqrt(rate / 2)
    parameter = 2.0 - 2.0 / maximum**2
    period = 2.0 * ellipk(parameter) / omega
    dt = period / steps
    dyn = FiniteNewmark(solid, dt, modes=modes)
    force = np.zeros_like(cube.points)
    state = dyn.initial(u=cube.points * [maximum - 1, 0, 0])
    energy0 = sum(dyn.energy(state))
    amplitude, speed, energies = [], [], []
    for _ in range(steps):
        state = dyn.trial(state, force)
        amplitude.append(1 + state.u[free_end, 0].mean())
        speed.append(state.v[free_end, 0].mean())
        energies.append(sum(dyn.energy(state)))
    # dn''=(2-m)dn - 2 dn³, NIST DLMF eq. 22.13.15, m=k².
    t = np.arange(1, steps + 1) * dt
    sn, cn, dn, _ = ellipj(omega * t, parameter)
    return dict(
        steps=steps,
        modes=modes,
        dt_s=float(dt),
        exact_period_s=float(period),
        max_stretch_error=float(np.max(np.abs(amplitude - maximum * dn))),
        max_velocity_error_m_s=float(np.max(np.abs(speed + maximum * omega * parameter * sn * cn))),
        peak_relative_energy_error=float(np.max(np.abs(np.array(energies) / energy0 - 1))),
    )


def bending(steps=80):
    """A bending pulse on one mesh isolates the effect of modal truncation."""
    mesh = block((0.30, 0.04, 0.02), (12, 1, 2))
    mat = Material.isotropic(1.4e6, 0.35, 1000.0)
    solid = Solid(mesh.points, mesh.cells, mat, mesh.nodes("x-"), enhanced=False)
    tip = mesh.nodes("x+")
    hz, shapes = solid.modes(4)
    dt = 1.0 / (hz[0] * steps)
    peak = np.zeros_like(mesh.points)
    peak[tip, 2] = -0.16 / len(tip)
    rows = []
    for count, enrich in ((None, 0), (1, 0), (1, 1), (4, 0), (4, 1)):
        modes = None if count is None else (hz[:count], shapes[:count])
        dyn = FiniteNewmark(solid, dt, modes=modes, enrich=enrich)
        state = dyn.initial()
        history = []
        for k in range(1, steps + 1):
            state = dyn.trial(state, peak * np.sin(np.pi * k / steps) ** 2)
            history.append(state.u[tip].mean(axis=0)[[0, 2]])
        xy = np.array(history)
        if count is None:
            reference = xy
        rows.append(
            dict(
                modes=count,
                enrich=enrich,
                dimension=len(solid.free) if count is None else len(dyn.basis),
                min_xz_m=xy.min(axis=0).tolist(),
                relative_trace_error_xz=(
                    np.linalg.norm(xy - reference, axis=0) / np.linalg.norm(reference, axis=0)
                ).tolist(),
            )
        )
    return dict(steps=steps, dt_s=float(dt), first_Hz=float(hz[0]), runs=rows)


def _last_period(t, tip):
    """Last cycle bounded by interpolated downward crossings of the y midrange."""
    y = tip[:, 1]
    late = y[len(y) // 2 :]
    level = 0.5 * (late.min() + late.max())
    ix = np.flatnonzero((y[:-1] > level) & (y[1:] <= level))
    if len(ix) < 3:
        raise RuntimeError("insufficient cycles in CSM3")
    crossing = t[ix] + (t[ix + 1] - t[ix]) * (y[ix] - level) / (y[ix] - y[ix + 1])
    start, stop = crossing[-2:]
    time = np.r_[start, t[(t > start) & (t < stop)], stop]
    motion = np.stack([np.interp(time, t, values) for values in tip.T], axis=1)
    hi, lo = motion.max(axis=0), motion.min(axis=0)
    return dict(
        midrange_m=(0.5 * (hi + lo)).tolist(),
        amplitude_m=(0.5 * (hi - lo)).tolist(),
        frequency_Hz=float(1 / (stop - start)),
        mean_frequency_Hz=float((len(crossing) - 1) / (crossing[-1] - crossing[0])),
        last_period_s=[float(start), float(stop)],
        samples=np.column_stack((time, motion)).tolist(),
    )


def csm3(shape=(140, 8), dt=0.005, modes=4, enrich=2, *, trace=False):
    """Ten seconds of undamped motion after gravity is applied at rest."""
    finite, force, tip = model("CSM1", shape)
    steps = round(10.0 / dt)
    dyn = FiniteNewmark(finite.solid, dt, modes=modes, enrich=enrich)
    state = dyn.initial(force=force)
    history = np.zeros((steps + 1, 2))
    imbalance = peak_work = depth_error = 0.0
    for k in range(1, steps + 1):
        state = dyn.trial(state, force)
        history[k] = state.u[tip, :2].mean(axis=0)
        layers = state.u.reshape(-1, 2, 3)
        depth_error = max(depth_error, np.max(np.abs(layers[:, 0] - layers[:, 1])))
        kinetic, potential = dyn.energy(state)
        work = state.u.ravel() @ force.ravel()
        imbalance = max(imbalance, abs(kinetic + potential - work))
        peak_work = max(peak_work, abs(work))
    if depth_error > 1.0e-10:
        raise RuntimeError("CSM3 solution lost through-depth symmetry")
    result = _last_period(np.arange(steps + 1) * dt, history)
    if not trace:
        del result["samples"]
    result.update(
        shape=list(shape),
        dt_s=dt,
        modes=modes,
        enrich=enrich,
        reduced_dimension=len(dyn.basis),
        max_depth_mismatch_m=float(depth_error),
        peak_energy_defect_over_peak_work=float(imbalance / peak_work),
        error_pct={
            key: (100.0 * (np.asarray(result[key]) / target - 1.0)).tolist()
            for key, target in REFERENCE.items()
        },
    )
    return result


def study(*, include_csm3=False):
    """Return analytical and model-reduction checks, with optional CSM3."""
    report = {
        "extension": [extension(n) for n in (24, 48, 96, 192)],
        "modal_extension": extension(96, modes=1),
        "bending": bending(),
    }
    if include_csm3:
        report["CSM3"] = dict(
            reference=REFERENCE,
            sample_columns=["time_s", "tip_x_m", "tip_y_m"],
            runs=[
                csm3((35, 2)),
                csm3((70, 4)),
                csm3(enrich=1),
                csm3(),
                csm3(modes=8),
                csm3(dt=0.0025, trace=True),
            ],
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csm3", action="store_true")
    print(json.dumps(study(include_csm3=parser.parse_args().csm3), indent=2, allow_nan=False))
