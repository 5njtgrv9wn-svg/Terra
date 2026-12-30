"""Reproduce a rejected AGREE WALE step without scoring the failed run.

Keep all accepted loads, plus a standard read-only checkpoint of the
last committed state on rejection. A separate raw-moment calculation
tests the next unrestricted pull against ASTRA's predictor bounds.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.wing import _astra_sources
from tools import agree_analysis as report
from tools import agree_closure as ctl
from tools import agree_contact as wall
from tools import agree_data as ag
from tools import agree_orbit as driver

SAMPLES = (
    *driver.CHECKS,
    "peak_nu_ratio",
    "beta_mean",
    "beta_max",
    "beta_over_001",
    "beta_over_01",
)
REJECTION = "WALE predictor outside low-Mach limits. Inspect dt/dx, grid resolution and loads"
ODD = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ]
)
D = np.vstack(([0, 0, 0], np.stack([ODD, -ODD], axis=1).reshape(-1, 3)))


def incoming(state):
    """Macroscopic fields and deviatoric central stress on a span-one grid."""
    if state.ndim != 4 or state.shape[0] != 20 or state.shape[2] != 1:
        raise ValueError("unexpected D3Q19 archive")
    f = np.stack(
        [np.roll(a[:, 0], (int(x), int(z)), axis=(0, 1)) for a, (x, _, z) in zip(state, D)]
    )
    rho = f.sum(axis=0)
    j = np.einsum("qij,qk->ijk", f, D)
    velocity = j / rho[..., None]
    second = np.einsum("qij,qk,ql->ijkl", f, D, D, optimize=True)
    stress = second - j[..., None] * velocity[..., None, :]
    trace = np.trace(stress, axis1=-2, axis2=-1)
    stress -= np.eye(3) * (trace / 3)[..., None, None]
    return rho, np.linalg.norm(velocity, axis=-1), np.linalg.norm(stress, axis=(-2, -1))


def failed_pull(path, mask, c):
    """Do not treat end planes, old cut links or inactive sites as fluid."""
    opt = c.options()
    with np.load(path, allow_pickle=False) as saved:
        p = saved["surface_points"]
        info = json.loads(saved["metadata"].item())["last"]
        rho, speed, stress = incoming(saved["state"])
    n = len(p) // 4
    cut = [
        wall.contact_rule(xz, c.h, opt["origin"], mask)
        for xz in (p[:n, ::2], p[2 * n : 3 * n, ::2][::-1])
    ]
    if (
        sum(len(g.sites) for g in cut) != info["sites"]
        or sum(g.native_links for g in cut) != info["links"]
    ):
        raise ValueError("candidate predictor mask mismatch")
    test = ~mask[:, 0]
    test[[0, -1]] = False
    for g in cut:
        test[g.sites[:, 0], g.sites[:, 2]] = False
    bad = test & ~((rho > 0.5) & (rho < 1.5) & (speed < 0.2) & (stress < 1))
    summary = dict(
        min_density_ratio=rho[test].min(),
        max_density_ratio=rho[test].max(),
        max_lattice_speed=speed[test].max(),
        max_stress_norm=stress[test].max(),
        bad_sites=int(bad.sum()),
    )
    if bad.any():
        # First in x,z order. Several sites can exceed a bound simultaneously.
        x, z = np.argwhere(bad)[0]
        point = np.array(opt["origin"]) + c.h * np.array([x, 0, z])
        sites = np.vstack([g.sites for g in cut])
        summary["first"] = dict(
            index=[int(x), 0, int(z)],
            point_m=point,
            density_ratio=rho[x, z],
            lattice_speed=speed[x, z],
            stress_norm=stress[x, z],
            nearest_contact_cells=np.linalg.norm(sites - [x, 0, z], axis=1).min(),
        )
    return summary


def sample(flow, c, hybrid):
    row = driver.checks(c, flow)
    active = ~flow.solid_mask()
    active[[0, -1]] = False
    peak = flow.fields()["nu_sgs"][active].max() / ag.NU
    extra = (0.0,) * 4
    if hybrid:
        beta = flow.hrr_weights()[active]
        if not np.all((beta >= 0) & (beta <= 1)):
            raise ValueError("invalid stress-blend weight")
        extra = (beta.mean(), beta.max(), (beta > 0.001).mean(), (beta > 0.01).mean())
    return (*row, peak, *extra)


def trace(astra, c, ref, source, path, *, hybrid=False):
    """Run the exact baseline motion, changing only the selected stress blend."""
    if c != driver.Case("orbit", 40, "tunnel", c.pilot):
        raise ValueError("expected the unshifted nominal 40/c orbit")
    opt = ctl.options(c, "wale")
    if hybrid:
        opt["hrr"] = "defect"
    mesh = driver.Section(c, ref.vertices)
    angle, rate = driver.waveform(c, ref)
    path = Path(path)
    path.mkdir(exist_ok=False, parents=True)
    history = np.empty((c.steps, len(driver.HISTORY)))
    samples = []
    meta = dict(
        completed=False,
        case=asdict(c),
        flow=opt,
        history_columns=driver.HISTORY,
        sample_columns=SAMPLES,
        source_sha256=ag.HASHES,
        reference_series_sha256=source["series_sha256"],
        driver_sha256=source["driver_sha256"],
        astra_sha256=_astra_sources(astra),
        trace_sha256=sha256(__file__),
    )
    save_json(path / "meta.json", meta)
    with astra.Flow(**opt) as flow:
        p, _ = mesh.state(angle[0], rate[0])
        flow.set_surface(p, mesh.faces, periodic_y=True)
        start = time.perf_counter()
        for step in range(1, c.steps + 1):
            p, v = mesh.state(angle[step], rate[step])
            try:
                force = flow.trial_surface(p, v)
            except RuntimeError as error:
                if flow.step != step - 1 or "outside low-Mach limits" not in str(error):
                    raise
                file = path / "last-accepted.npz"
                flow.save(file)
                mask = flow.solid_mask()
                meta.update(
                    first_rejected_step=step,
                    error=str(error),
                    checkpoint_sha256=sha256(file),
                )
                break
            flow.commit()
            history[step - 1] = driver.loads(
                c, p, force, angle[step], rate[step], flow.diagnostics()
            )
            if step % 100 == 0:
                samples.append(sample(flow, c, hybrid))
            if step % 5000 == 0:
                print(f"{step}/{c.steps} steps, {time.perf_counter() - start:.1f} s", flush=True)
        elapsed = time.perf_counter() - start
        if flow.step % 100:
            samples.append(sample(flow, c, hybrid))
        history = history[: flow.step]
    if len(history) == 0 or not np.isfinite(history).all() or not np.isfinite(samples).all():
        raise ArithmeticError("invalid prefix")
    if "first_rejected_step" in meta:
        meta["rejected_pull"] = failed_pull(file, mask, c) if meta["error"] == REJECTION else None
    np.savez(path / "series.npz", history=history, samples=np.asarray(samples))
    meta.update(
        accepted=len(history),
        elapsed_s=elapsed,
        completed=len(history) == c.steps,
        projected_s=elapsed * c.production_steps / len(history),
        series_sha256=sha256(path / "series.npz"),
    )
    save_json(path / "meta.json", meta)
    print(
        f"{path} accepted {len(history)}/{c.steps}, {elapsed:.1f} s, projection {meta['projected_s']:.1f} s"
    )
    return meta


def load(path, c, base, prior):
    """Verify the prefix and its alignment with the prescribed motion."""
    m = json.loads((path / "meta.json").read_text())
    hybrid = m["flow"].get("hrr") == "defect"
    opt = ctl.options(c, "wale")
    if hybrid:
        opt["hrr"] = "defect"
    accepted = m["accepted"]
    if (
        c.pilot
        or m["case"] != asdict(c)
        or m["flow"] != json.loads(json.dumps(opt))
        or m["source_sha256"] != ag.HASHES
        or m["driver_sha256"] != base["driver_sha256"]
        or m["reference_series_sha256"] != base["series_sha256"]
        or m["series_sha256"] != sha256(path / "series.npz")
        or m["history_columns"] != list(driver.HISTORY)
        or m["sample_columns"] != list(SAMPLES)
        or not 1 <= accepted <= c.steps
        or m["completed"] != (accepted == c.steps)
    ):
        raise ValueError("inconsistent WALE record")
    if not m["completed"] and (
        "outside low-Mach limits" not in m["error"]
        or m["first_rejected_step"] != accepted + 1
        or m["checkpoint_sha256"] != sha256(path / "last-accepted.npz")
    ):
        raise ValueError("inconsistent WALE rejection")
    steps = np.unique(np.r_[np.arange(100, accepted, 100), accepted])
    with np.load(path / "series.npz", allow_pickle=False) as raw:
        hist, fields = raw["history"], raw["samples"]
    if (
        hist.shape != (accepted, len(driver.HISTORY))
        or fields.shape != (len(steps), len(SAMPLES))
        or not np.isfinite(hist).all()
        or not np.isfinite(fields).all()
        or not np.array_equal(fields[:, 0], steps)
    ):
        raise ValueError("invalid prefix sampling")
    h = dict(zip(driver.HISTORY, hist.T))
    for key in ("angle_rad", "rate_rad_s", "links", "covered", "uncovered"):
        if not np.array_equal(h[key], prior[key][:accepted]):
            raise ValueError(f"motion mismatch in {key}")
    return m, h, dict(zip(SAMPLES, fields.T))


def failure_record(path, m):
    """Report a rejected trace without promoting it to a complete run."""
    keys = (
        "first_rejected_step",
        "accepted",
        "error",
        "rejected_pull",
        "checkpoint_sha256",
        "series_sha256",
        "trace_sha256",
        "astra_sha256",
    )
    if m["completed"] or m["case"]["pilot"]:
        raise ValueError("expected the full-command rejection")
    with np.load(path / "series.npz", allow_pickle=False) as raw:
        samples = raw["samples"]
    return dict({key: m[key] for key in keys}, last_accepted=dict(zip(SAMPLES, samples[-1])))


def main():
    import astra_les as astra

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("failed", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--data", type=Path, default=ag.DATA)
    args = p.parse_args()
    ref = ag.reference(args.data)
    c, base = report.checked(args.baseline, ref)[:2]
    failed = json.loads((args.failed / "meta.json").read_text())
    if (
        failed["completed"]
        or failed["case"] != asdict(c)
        or failed["model"] != "wale"
        or failed["baseline_series_sha256"] != base["series_sha256"]
        or failed["flow"] != json.loads(json.dumps(ctl.options(c, "wale")))
        or failed["instrument_sha256"] != ctl.provenance(astra, base)
        or any(failed[k] != base[k] for k in ("source_sha256", "driver_sha256", "astra_sha256"))
    ):
        raise ValueError("expected the same build, motion and uncompleted WALE settings")
    trace(astra, c, ref, base, args.destination)


if __name__ == "__main__":
    main()
