"""Velocity, density and SGS measurements on periodic spanwise lines.

The spectra below describe *sampled* velocity. They do not measure the
energy of the unresolved scales. No turbulence isotropy is assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Wake:
    """Store fixed-grid lines at three downstream stations and seven heights."""

    def __init__(self, c):
        opts = c.flow_options
        nx, ny, nz = opts["shape"]
        if ny < 8:
            raise ValueError("wake measurements require a three-dimensional domain")
        x0, y0, z0 = opts["origin"]
        self.x = np.rint((np.array([1.25, 1.75, 2.50]) * c.chord_m - x0) / c.dx).astype(int)
        # Resolve half-cell ties consistently, including odd multiples at n=8.
        z = (np.arange(-3, 4) * c.chord_m / 8 - z0) / c.dx
        self.z = np.floor(z + 0.5 + 1e-10).astype(int)
        if self.x[-1] > nx - 3 or self.z[0] < 1 or self.z[-1] > nz - 2 or min(np.diff(self.z)) < 1:
            raise ValueError("increase resolution and clearance for distinct wake lines")
        self.indices = np.stack(np.meshgrid(self.x, np.arange(ny), self.z, indexing="ij"), axis=-1)
        self.coords = dict(
            x_m=self.x * c.dx + x0, y_m=np.arange(ny) * c.dx + y0, z_m=self.z * c.dx + z0
        )
        self.interval = c.wake_interval
        self.steps, self.traces = [], []

    def observe(self, flow):
        if flow.step % self.interval:
            return
        data = flow.probes(self.indices.reshape(-1, 3))
        trace = np.column_stack([data["velocity"], data["density"], data["nu_sgs"]])
        self.steps.append(flow.step)
        self.traces.append(trace.reshape(self.indices.shape[:-1] + (5,)).astype(np.float32))

    def write(self, folder):
        if not self.steps:
            return
        np.savez_compressed(
            Path(folder) / "wake.npz",
            step=self.steps,
            samples=np.asarray(self.traces),
            **self.coords,
        )


def _fit(t, forced_hz):
    x = (t - t.mean()) / np.ptp(t)
    columns = [np.ones_like(x), x]
    if forced_hz:
        if forced_hz * np.ptp(t) < 2 or forced_hz * np.max(np.diff(t)) >= 0.5:
            raise ValueError("wake data need at least two resolved forcing cycles")
        a = (2 * np.pi * forced_hz) * t
        columns.extend([np.sin(a), np.cos(a)])
    q, r = np.linalg.qr(np.column_stack(columns))
    if np.linalg.cond(r) > 1e10:
        raise ValueError("wake samples cannot separate trend from forcing")
    return q


def line_statistics(t, samples, c, forced_hz):
    """One station at (time,y,z,channel), equal weights on sites and times."""
    a = np.asarray(samples, dtype=np.float64)
    n, ny, nz, _ = a.shape
    if n != len(t) or not np.isfinite(a).all():
        raise ValueError("missing or nonfinite wake samples")
    u = a[..., :3] / c["speed_m_s"]
    densities = a[..., 3] / c["rho_kg_m3"]
    ratio = a[..., 4] / c["nu_m2_s"]
    mean = u.mean(axis=0)
    centred = u - mean
    rms = np.sqrt(np.mean(centred**2, axis=(0, 1, 2)))
    q = _fit(t, forced_hz)
    coef = q.T @ centred.reshape(n, -1)
    trend = np.sum(coef[1] ** 2) / (2 * n * ny * nz)
    coherent = np.sum(coef[2:] ** 2) / (2 * n * ny * nz)
    residual = centred - (q @ coef).reshape(centred.shape)
    # A one-sided Fourier series normalized for Parseval. The mean and,
    # for even lengths, Nyquist bins occur exactly once.
    energy = np.zeros(ny // 2 + 1)
    for i in range(0, n, 32):
        fhat = np.fft.rfft(residual[i : i + 32], axis=1, norm="forward")
        energy += np.sum(np.abs(fhat) ** 2, axis=(0, 2, 3)) / (2 * n * nz)
    energy[1 : 1 + (ny - 1) // 2] *= 2
    actual = 0.5 * np.sum(rms**2)
    leftover = float(energy.sum())
    total = trend + coherent + leftover
    if abs(total - actual) > 2e-12 * max(actual, 1e-16):
        raise ArithmeticError("projected wake energy does not close")
    return dict(
        mean_speed_ratio=float(np.mean(np.linalg.norm(mean, axis=-1))),
        mean_streamwise_ratio=float(mean[..., 0].mean()),
        fluctuation_rms_over_U=rms.tolist(),
        max_abs_relative_density_change=float(np.max(abs(densities - 1))),
        sgs_to_molecular=dict(
            mean=float(ratio.mean()), p95=float(np.quantile(ratio, 0.95)), peak=float(ratio.max())
        ),
        fluctuation_energy_over_U2=float(actual),
        drift_energy_over_U2=float(trend),
        fundamental_after_drift_over_U2=float(coherent),
        residual_energy_over_U2=leftover,
        residual_by_spanwise_mode_over_U2=energy.tolist(),
        span_varying_fraction=float(energy[1:].sum() / leftover) if leftover > 1e-24 else None,
        short_wave_fraction=float(energy[(ny + 3) // 4 :].sum() / leftover)
        if leftover > 1e-24
        else None,
        decomposition_error=float(total - actual),
    )


def analyze_wake(folder, after=None):
    """Report sensitivity of measured wake content, in convective units."""
    p = Path(folder)
    c = json.loads((p / "case.json").read_text())
    if (
        json.loads((p / "status.json").read_text())["status"] != "complete"
        or c["kind"] not in ("wing", "rigid-wing", "pitch")
        or not (p / "wake.npz").exists()
    ):
        raise ValueError("use a completed 3-D wing case with wake_interval enabled")
    dt = json.loads((p / "metadata.json").read_text())["lattice_dt_s"]
    with np.load(p / "wake.npz", allow_pickle=False) as data:
        ts = data["step"] * dt
        if (
            len(ts) < 2
            or not np.isfinite(ts).all()
            or not np.all(np.diff(data["step"]) == c["wake_interval"])
        ):
            raise ValueError("insufficient or nonuniform wake samples")
        start = (ts[0] + ts[-1]) / 2 if after is None else float(after)
        t = ts[ts >= start]
        if len(t) < 16:
            raise ValueError("need 16 or more wake samples in the selected window")
        f = c.get("gust_frequency_Hz", 0) if c.get("gust_amplitude_m_s") else 0.0
        if c.get("pitch", {}).get("mode") == "forced":
            from .pitch import Pitch

            h = Pitch(**c["pitch"])
            unit = c["chord_m"] / c["speed_m_s"]
            f = 1 / (unit * h.reduced_speed)
            hold = round(h.hold_chords * unit / dt) * dt
            if t[0] < hold + h.rise_cycles / f:
                raise ValueError("choose a wake window after the pitch transition")
        cutoff = c.get("gust_cycles", 0) / f if f and c.get("gust_cycles") else np.inf
        if t[0] >= cutoff:
            f = 0.0
        elif t[-1] > cutoff:
            raise ValueError("choose a wake window after the pulse")
        y = data["y_m"]
        values = data["samples"][-len(t) :]
        rows = []
        for i, x in enumerate(data["x_m"]):
            rows.append(
                dict(x_over_c=float(x / c["chord_m"]), **line_statistics(t, values[:, i], c, f))
            )
        return dict(
            window_s=[float(t[0]), float(t[-1])],
            samples=len(t),
            sample_interval_s=c["wake_interval"] * dt,
            ramp_in_window=bool(t[0] < dt * c["ramp_steps"]),
            span_sites=len(y),
            box_width_over_c=float((y[1] - y[0]) * len(y) / c["chord_m"]),
            z_over_c=(data["z_m"] / c["chord_m"]).tolist(),
            removed_fundamental_Hz=f,
            stations=rows,
            interpretation="Resolved spanwise velocity spectrum after removing local time means, "
            "linear trends and any imposed fundamental. Short waves have at most four sites "
            "per wavelength. The residual includes coherent shedding and numerical errors.",
        )
