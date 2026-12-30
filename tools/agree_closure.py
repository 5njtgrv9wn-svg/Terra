"""Separate AGREE matched-trajectory SGS diagnostic, one worker, no network.

Use 'run BASELINE OUTPUT --model smagorinsky' and repeat with --model wale
on a different output. The reference run must use the unmodified production
driver, ASTRA binary and actuation. 'compare' requires an exact Smagorinsky
replay. --pilot uses the short timing startup and cannot enter a comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.wing import _astra_sources
from tools import agree_analysis as report
from tools import agree_contact as wall
from tools import agree_data as ag
from tools import agree_orbit as driver

MODELS = ("smagorinsky", "wale")
RINGS = ("contact", "ring1", "ring2")
METHODS = ("total", "contact", "near", "far", "extrapolated")
COEFFICIENTS = ("CL", "CD", "CM_quarter")
STATS = ("mean", "median", "p90", "p99", "maximum")
BINS = np.r_[0.0, np.logspace(-8, 6, 113)]
PHASES = 256


def options(c, model):
    if (
        model not in MODELS
        or c.name not in ("orbit", "static4")
        or c.n not in (40, 80)
        or c.domain != ("tunnel" if c.moving else "wide")
        or c.registration
        or c.harmonics != 5
        or c.lattice_speed != 0.05
    ):
        raise ValueError("expected the baseline 40/c or 80/c static4 or orbit and an SGS model")
    opts = c.options()
    if model == "wale":
        opts.update(sgs="wale", cw=0.5, cs=0.0)
    return opts


def sample_steps(c):
    """One pressure schedule for both closures. Use right endpoints."""
    if c.pilot:
        return np.arange(8, c.steps + 1, 8)
    if not c.moving:
        interval = c.n // 2
        return np.arange((c.hold // interval + 1) * interval, c.steps + 1, interval)
    return (
        c.steps
        - 6 * c.period
        + np.rint(c.period * np.arange(1, 6 * PHASES + 1) / PHASES).astype(int)
    )


def primary(c, row):
    """Take the original body's total reaction, matching its pressure survey."""
    values = dict(zip(driver.HISTORY, row))
    result = np.array([values[k] for k in COEFFICIENTS])
    if c.tunnel:
        qx, qz = driver.quarter(values["angle_rad"]) / ag.CHORD
        cl, cd, cm = (values["mirror_d" + k] for k in ("CL", "CD", "CM"))
        result += 0.5 * np.array([cl, cd, cm + qx * cl - qz * cd])
    return result


class Survey:
    """Read-only post-commit sampling. Reuse the static contour and maps."""

    def __init__(self, c, flow, xz, angle, pressure_rule=None):
        mask = flow.solid_mask()
        self.contact = wall.contact_rule(xz, c.h, flow.origin, mask)
        self.sites, self.split = wall.layers(self.contact, mask)
        self.pressure = pressure_rule or driver.pressure_rule(
            xz, driver.quarter(angle), c.h, flow.origin, mask
        )
        self.counts = wall.pressure_counts(self.contact, self.pressure, mask.shape[2])

    def observe(self, c, flow, angle, diag, row):
        self.contact.require_counts(diag, 2 if c.tunnel else 1)
        rings = flow.probes(self.sites)
        direct = wall.contact_loads(
            c, angle, self.contact, rings["pressure"][: len(self.contact.sites)]
        )
        vals = flow.probes(self.pressure[0])["pressure"]
        near, far, extrap = wall.pressure_layers(c, self.pressure, vals)
        loads = np.stack([primary(c, row), direct, near, far, extrap])
        ratios = np.split(rings["nu_sgs"] / ag.NU, self.split)
        return loads, ratios


def statistics(values):
    if not len(values) or np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("invalid modeled viscosity")
    return np.array([values.mean(), *np.percentile(values, [50, 90, 99]), values.max()])


def distribution(samples):
    """Equal mass per site per snapshot. Exact quantiles, compact histogram."""
    values = np.concatenate(samples)
    summary = dict(zip(STATS, statistics(values)))
    counts = np.histogram(values, bins=np.r_[BINS, np.inf])[0]
    if counts.sum() != len(values):
        raise ArithmeticError("incomplete viscosity histogram")
    return dict(
        summary,
        count=len(values),
        zero_count=int((values == 0).sum()),
        above_one=float((values > 1).mean()),
        above_hundred=float((values > 100).mean()),
        histogram=counts,
    )


def reconcile(c, angles, loads):
    """Pressure estimates use the same pitch and sampling times as total force."""
    if loads.shape != (len(angles), len(METHODS), 3):
        raise ValueError("mismatched loads and angles")
    output = {}
    for i, name in enumerate(METHODS):
        cl, cd, cm = loads[:, i].T
        result = dict(mean=dict(zip(COEFFICIENTS, loads[:, i].mean(axis=0))))
        if name != "total":
            result["mean_total_minus_pressure"] = dict(
                zip(COEFFICIENTS, (loads[:, 0] - loads[:, i]).mean(axis=0))
            )
        if c.moving:
            ea = sum(report.components(angles, cl, cd, cm).values())
            result["sampled_cycle_work_J"] = [
                ag.TORQUE * ag.closed_work(a, m)
                for a, m in zip(angles.reshape(6, PHASES), ea.reshape(6, PHASES))
            ]
        output[name] = result
    return output


def exact_replay(prior, arrays):
    """Compare all committed arrays, including signs of zero."""
    with np.load(prior, allow_pickle=False) as archive:
        if set(archive.files) != set(arrays):
            raise ValueError("unexpected baseline archive")
        for key, value in arrays.items():
            old = archive[key]
            if (
                old.dtype != value.dtype
                or old.shape != value.shape
                or not np.array_equal(old.view(np.uint64), value.view(np.uint64))
            ):
                raise ValueError(f"baseline replay mismatch in {key}")


def provenance(astra, baseline):
    if _astra_sources(astra) != baseline["astra_sha256"]:
        raise ValueError("use the ASTRA build of the baseline")
    expected = {p.name: sha256(p) for p in (Path(ag.__file__), Path(driver.__file__))}
    if expected != baseline["driver_sha256"]:
        raise ValueError("baseline source mismatch")
    return {p.name: sha256(p) for p in (Path(__file__), Path(wall.__file__), Path(report.__file__))}


def run(baseline, destination, model, *, pilot=False, data=ag.DATA):
    import astra_les as astra

    baseline, destination = Path(baseline), Path(destination)
    ref = ag.reference(data)
    # Release old time-series buffers before opening the next fluid grid.
    c, prior = report.checked(baseline, ref)[:2]
    instruments = provenance(astra, prior)
    c = replace(c, pilot=pilot)
    opts = options(c, model)
    mesh = driver.Section(c, ref.vertices)
    angle, rate = driver.waveform(c, ref)
    schedule = sample_steps(c)
    meta = dict(
        completed=False,
        case=asdict(c),
        model=model,
        flow=opts,
        baseline_series_sha256=prior["series_sha256"],
        instrument_sha256=instruments,
        astra_sha256=prior["astra_sha256"],
        driver_sha256=prior["driver_sha256"],
        source_sha256=ag.HASHES,
    )
    destination.mkdir(exist_ok=False, parents=True)
    save_json(destination / "meta.json", meta)
    history = np.empty((c.steps, len(driver.HISTORY)))
    pressure, checks = [], []
    sgs = {k: [] for k in RINGS}
    values, counts = [], []
    samples = set(map(int, schedule))
    with astra.Flow(**opts) as flow:
        p, _ = mesh.state(angle[0], rate[0])
        flow.set_surface(p, mesh.faces, periodic_y=True)
        n = len(ref.vertices)
        if not c.moving:
            rule = driver.pressure_rule(
                p[:n, ::2], driver.quarter(angle[0]), c.h, flow.origin, flow.solid_mask()
            )
            survey = Survey(c, flow, p[:n, ::2], angle[0], rule)
        began = time.perf_counter()
        for step in range(1, c.steps + 1):
            p, v = mesh.state(angle[step], rate[step])
            forces = flow.trial_surface(p, v)
            flow.commit()
            diag = flow.diagnostics()
            row = driver.loads(c, p, forces, angle[step], rate[step], diag)
            history[step - 1] = row
            if not c.moving and step % (c.n // 2) == 0:
                pressure.append(driver.pressure_sample(c, flow, rule))
            if step % (10 * c.n) == 0 or step == c.steps:
                checks.append(driver.checks(c, flow))
            if step in samples:
                if c.moving:
                    survey = Survey(c, flow, p[:n, ::2], angle[step])
                loads, ratios = survey.observe(c, flow, angle[step], diag, row)
                values.append(loads)
                counts.append(survey.counts)
                for k, r in zip(RINGS, ratios):
                    sgs[k].append(r)
            if step % 5000 == 0:
                print(f"{step}/{c.steps} steps, {time.perf_counter() - began:.1f} s", flush=True)
        elapsed = time.perf_counter() - began
    meta.update(
        elapsed_s=elapsed,
        steps=c.steps,
        production_projection_s=elapsed * c.production_steps / c.steps,
    )
    if pilot:
        save_json(
            destination / "meta.json",
            dict(
                meta,
                completed=True,
                timing_snapshots=len(schedule),
                first_counts=dict(zip(wall.COUNT_COLUMNS, counts[0])),
            ),
        )
        return
    arrays = dict(
        history=history,
        pressure=np.asarray(pressure).reshape(-1, len(driver.PRESSURE)),
        checks=np.asarray(checks),
    )
    if not all(np.isfinite(arr).all() for arr in arrays.values()) or not np.isfinite(values).all():
        raise ArithmeticError("nonfinite SGS study outputs")
    if model == "smagorinsky":
        exact_replay(baseline / "series.npz", arrays)
        meta["exact_replay"] = True
    else:
        np.savez(destination / "series.npz", **arrays)
        meta["series_sha256"] = sha256(destination / "series.npz")
    hist = dict(zip(driver.HISTORY, history.T))
    fields = dict(zip(driver.CHECKS, arrays["checks"].T))
    meta["checks"] = report.diagnostics(c, hist, fields)
    if c.moving:
        meta["orbit"] = report.orbit(c, ref, hist)[0]
    else:
        pres = dict(zip(driver.PRESSURE, arrays["pressure"].T))
        meta["static"] = report.static(c, ref, hist, pres)
        scores = arrays["pressure"][pres["step"] > c.hold]
        if (
            not np.array_equal(scores[:, 0], schedule)
            or not np.array_equal(scores[:, 1:4], np.asarray(values)[:, 4])
            or not np.array_equal(scores[:, 4:7], np.asarray(values)[:, 2])
        ):
            raise ValueError("pressure survey changed baseline quadrature")
    summary = {k: distribution(rows) for k, rows in sgs.items()}
    stats = np.stack([[statistics(r) for r in sgs[k]] for k in RINGS], axis=1)
    sizes = np.column_stack([[len(r) for r in sgs[k]] for k in RINGS])
    np.savez_compressed(
        destination / "survey.npz",
        steps=schedule,
        angles=angle[schedule],
        loads=np.asarray(values),
        counts=np.asarray(counts),
        sizes=sizes,
        stats=stats,
    )
    meta.update(
        completed=True,
        survey_sha256=sha256(destination / "survey.npz"),
        snapshots=len(schedule),
        count_columns=wall.COUNT_COLUMNS,
        methods=METHODS,
        coefficients=COEFFICIENTS,
        stats=STATS,
        rings=RINGS,
        histogram_lower_edges=BINS,
        nu_sgs_over_nu=summary,
        projections=reconcile(c, angle[schedule], np.asarray(values)),
        mean_unique_counts=dict(zip(wall.COUNT_COLUMNS, np.mean(counts, axis=0))),
    )
    save_json(destination / "meta.json", meta)


def _same_statistics(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same_statistics(value, b[k]) for k, value in a.items())
        )
    return np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=5e-13, atol=5e-13)


def paired(paths):
    """Only match where all sampling geometries and baseline checks agree."""
    rows = {}
    for path in map(Path, paths):
        meta = json.loads((path / "meta.json").read_text())
        c = driver.Case(**meta["case"])
        model = meta["model"]
        if c.pilot or not meta["completed"] or model in rows:
            raise ValueError("incomplete, duplicate or timing-only closure result")
        if meta["flow"] != json.loads(json.dumps(options(c, model))) or meta[
            "survey_sha256"
        ] != sha256(path / "survey.npz"):
            raise ValueError("invalid closure settings or survey digest")
        if model == "smagorinsky" and meta.get("exact_replay") is not True:
            raise ValueError("absent exact baseline replay")
        if model == "wale" and meta["series_sha256"] != sha256(path / "series.npz"):
            raise ValueError("inconsistent WALE history")
        rows[model] = (path, meta)
    if set(rows) != set(MODELS):
        raise ValueError("need both closures")
    (p, a), (q, b) = (rows[k] for k in MODELS)
    for key in (
        "case",
        "source_sha256",
        "baseline_series_sha256",
        "instrument_sha256",
        "astra_sha256",
        "driver_sha256",
        "count_columns",
        "rings",
        "histogram_lower_edges",
    ):
        if a[key] != b[key]:
            raise ValueError(f"paired mismatch in {key}")
    with (
        np.load(p / "survey.npz", allow_pickle=False) as first,
        np.load(q / "survey.npz", allow_pickle=False) as second,
    ):
        for key in ("steps", "angles", "counts", "sizes"):
            if not np.array_equal(first[key], second[key]):
                raise ValueError(f"unmatched survey {key}")
        if not np.array_equal(first["steps"], sample_steps(c)):
            raise ValueError("invalid sampling schedule")
        for name, archive in zip(MODELS, (first, second)):
            meta = rows[name][1]
            if meta["snapshots"] != len(archive["steps"]):
                raise ValueError("missing closure samples")
            if not _same_statistics(
                reconcile(c, archive["angles"], archive["loads"]), meta["projections"]
            ):
                raise ValueError("mismatched pressure summary")
            for i, ring in enumerate(RINGS):
                count = archive["sizes"][:, i].sum()
                data = meta["nu_sgs_over_nu"][ring]
                if count != data["count"] or sum(data["histogram"]) != count:
                    raise ValueError("inconsistent SGS distribution counts")
    differences = {}
    for key in METHODS:
        one, two = (m["projections"][key] for m in (a, b))
        delta = {k: two["mean"][k] - one["mean"][k] for k in COEFFICIENTS}
        if c.moving:
            delta["mean_sampled_work_J"] = np.mean(two["sampled_cycle_work_J"]) - np.mean(
                one["sampled_cycle_work_J"]
            )
        differences[key] = delta
    models = {}
    for name, (_, record) in rows.items():
        models[name] = {
            key: value
            for key, value in record.items()
            if key not in ("elapsed_s", "production_projection_s")
        }
    return dict(models=models, wale_minus_smagorinsky=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("run")
    measure.add_argument("baseline", type=Path)
    measure.add_argument("destination", type=Path)
    measure.add_argument("--data", type=Path, default=ag.DATA)
    measure.add_argument("--model", choices=MODELS, required=True)
    measure.add_argument("--pilot", action="store_true")
    compare = commands.add_parser("compare")
    compare.add_argument("paths", type=Path, nargs=2)
    compare.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.baseline, args.destination, args.model, pilot=args.pilot, data=args.data)
    else:
        save_json(args.summary, paired(args.paths))


if __name__ == "__main__":
    main()
