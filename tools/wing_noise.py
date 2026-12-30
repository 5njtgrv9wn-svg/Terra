"""Look for load energy near the numerical time-step limit, with stationary controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.study import _case
from tools.exterior_study import matrix
from tools.free_wing import AFTER
from tools.grid_phase import close, history, read_json
from tools.load_spectrum import late_signals, spectrum
from tools.wing_matrix import variant


def inputs():
    for _, c, _ in matrix([16], [6], models=["roma", "roma-wale"]):
        wale = c.get("sgs") == "wale"
        label = "wale" if wale else "smag"
        # Same gust, duration, spatial grid and outputs in each control.
        for name, rigid, half, pulse in [
            ("fixed", True, False, True),
            ("fixed-quiet", True, False, False),
            ("fixed-slow", True, True, True),
            ("quiet", False, False, False),
            ("slow", False, True, True),
        ]:
            if not wale and name != "fixed":
                continue
            cfg = variant(c, rigid=rigid, slower=half)
            if not pulse:
                cfg.update(gust_amplitude_m_s=0.0, gust_cycles=0)
            yield "noise-" + label + "-" + name, cfg


def common_band(cd, dt):
    """Measure 8–10 kHz on (0.30, 1.00] at the native rate and on the coarse clock."""
    a = np.asarray(cd, float)
    stride = round(50e-6 / dt) if np.isfinite(dt) and dt > 0 else 0
    if (
        a.ndim != 1
        or not np.isfinite(a).all()
        or stride not in (1, 2)
        or not np.isclose(dt * stride, 50e-6, rtol=0, atol=1e-14)
        or len(a) != 20000 * stride
    ):
        raise ValueError("expected the full 1 s record with 25 or 50 microsecond steps")
    late = a[round(AFTER / dt) :]
    n = len(late)
    # Exactly 0.7 s. Use integer indices to include both band edges.
    lo, hi = round(8000 * n * dt), round(10000 * n * dt)
    ps = abs(np.fft.rfft(late - late.mean()) / n) ** 2
    ps[1:-1] *= 2
    return dict(
        rms_8_to_10_kHz=np.sqrt(ps[lo : hi + 1].sum()),
        rms_above_10_kHz=np.sqrt(ps[hi + 1 :].sum()),
        coarse_clock_high_rms=[
            spectrum(late[j::stride], 50e-6)["rms_above_80pct_Nyquist"] for j in range(stride)
        ],
    )


def bursts(cd, dt, width=0.020):
    """Use equal physical intervals to locate intermittent alternation in drag."""
    a = np.asarray(cd, float)
    if not (0 < dt < width < np.inf and a.ndim == 1 and np.isfinite(a).all()):
        raise ValueError("invalid drag series or clock")
    n = round(width / dt)
    if (
        n < 16
        or len(a) == 0
        or len(a) % n
        or n % 2
        or not np.isclose(n * dt, width, rtol=0, atol=1e-13)
    ):
        raise ValueError("need whole blocks of an even number of samples")
    rows = []
    for i, block in enumerate(a.reshape(-1, n)):
        s = spectrum(block, dt)
        alternating = 0.5 * (block[::2].mean() - block[1::2].mean())
        high = s["rms_above_80pct_Nyquist"]
        if abs(alternating) > high + 1e-13:
            raise ValueError("alternating component exceeds the high band")
        rows.append(
            dict(
                start_s=i * n * dt,
                end_s=(i + 1) * n * dt,
                rms=s["rms"],
                high_rms=high,
                odd_minus_even_half=alternating,
                lag_one=s["lag_one"],
            )
        )
    # Keep opposite sample parities on the original clock, not just a smoothed trace.
    i = int(np.argmax([row["high_rms"] for row in rows]))
    return dict(
        length=n,
        blocks=rows,
        strongest=i,
        time_s=dt * (np.arange(n) + i * n + 1),
        CD=a[i * n : (i + 1) * n],
    )


def record(root, name, cfg, reference):
    path = root / name
    if read_json(path / "case.json") != cfg:
        raise ValueError("different physical inputs for " + name)
    state = read_json(path / "status.json")
    c = _case(cfg)
    meta = read_json(path / "metadata.json")
    for key in ("source_sha256", "astra_sha256"):
        if not meta[key] or reference.setdefault(key, meta[key]) != meta[key]:
            raise ValueError("inconsistent code versions")
    if meta.get("restart_step", 0) or meta["astra"] != json.loads(json.dumps(c.flow_options)):
        raise ValueError("expected the complete run and matching solver options")
    if state["status"] == "failed" and state.get("error"):
        return dict(
            settings=cfg,
            failed=state["error"],
            samples=state["samples"],
            status_sha256=sha256(path / "status.json"),
        )
    if state["status"] != "complete" or state["samples"] != c.steps:
        raise ValueError("unfinished flow")
    x, digest = history(path, c.steps, c.dt)
    scale = c.chord_m * c.span_m * c.rho_kg_m3 * c.speed_m_s**2 * 0.5
    close(scale * x["CD"], x["drag_N"], "drag normalization")
    close(scale * x["CL"], x["lift_N"], "lift normalization")
    close(x["gust_m_s"][x["time_s"] >= AFTER], 0, "inlet transverse speed")
    close(x["inlet_m_s"][x["time_s"] >= AFTER], c.speed_m_s, "inlet speed")
    if not c.gust_amplitude_m_s:
        close(x["gust_m_s"], 0, "quiet vertical inlet")
    if cfg["kind"] == "wing" and not np.all((0 <= x["ratio"]) & (x["ratio"] <= 1)):
        raise ValueError("unconverged motion")
    if abs(c.steps * c.dt - 1) > 1.0e-12 or abs(c.ramp_steps * c.dt - 0.04) > 1.0e-12:
        raise ValueError("changed physical duration")
    # Keep the actual alternation near the end of the run. Include every time step.
    tail = {k: x[k][-128:] for k in ["time_s", "CD", "CL", "wake_z_m_s"]}
    peaks = read_json(path / "summary.json")
    return dict(
        settings=cfg,
        history_sha256=digest,
        summary_sha256=sha256(path / "summary.json"),
        metadata_sha256=sha256(path / "metadata.json"),
        channels=late_signals(x, c.dt),
        bursts=bursts(x["CD"], c.dt),
        common_band=common_band(x["CD"], c.dt),
        tail=tail,
        sampled_maxima={
            k: peaks[k] for k in ["max_lattice_mach", "peak_density_departure", "max_sgs_ratio"]
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", type=Path)
    mode.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    base = [(name, cfg) for name, cfg, _ in matrix([16], [6], models=["roma", "roma-wale"])]
    if a.generate:
        if a.out:
            ap.error("use --generate alone")
        a.generate.mkdir(parents=True, exist_ok=False)
        for name, cfg in list(inputs()) + base:
            save_json(a.generate / (name + ".json"), cfg)
        return
    if not a.out or a.out.exists():
        ap.error("supply a new output path")
    ref = {}
    rows = {name: record(a.runs, name, cfg, ref) for name, cfg in list(inputs()) + base}
    save_json(a.out, dict(after_s=AFTER, source=ref, runs=rows))


if __name__ == "__main__":
    main()
