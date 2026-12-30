"""Validate sampled force work against every step in longer prescribed orbits.

Each --pair supplies an original four-cycle report directory and a matching
longer --directional run. Establish a common history before comparing any
frames. See docs/orbit-dense.md for the sign convention and timing checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import beam_orbit_audit as audit
from tools import orbit_forces as sparse
from tools.beam_orbit import SETTLE, TAU, checked_model
from tools.beam_study import _close


def _pack(w):
    """x, y, z and resultant; each carries bending, torsion and net work."""
    return {
        **{k: sparse._entry(v) for k, v in zip(sparse.AXES, w)},
        "all": sparse._entry(w.sum(axis=0)),
    }


def _stats(values):
    # Form every cycle total before taking extrema. Individual axes can
    # peak in different cycles, so extrema must never be added together.
    by_cycle = np.concatenate((values, values.sum(axis=1, keepdims=True)), axis=1)
    result = {}
    for name, op in (("mean", np.mean), ("minimum", np.min), ("maximum", np.max)):
        result[name] = {
            k: sparse._entry(v) for k, v in zip((*sparse.AXES, "all"), op(by_cycle, axis=0))
        }
    return result


def _projection(mode, n, K, loads, D, target):
    raw = loads.mean(axis=0)
    fields = sparse.account(mode, n, K, raw.sum(axis=0), raw, D, target)
    return dict(
        native_minus_vortex=fields["difference"],
        native_minus_vortex_by_axis={k: fields["difference_terms"][k] for k in sparse.AXES},
        relative_force_error=fields["compliance_difference_over_reference"],
        signed_projection={k: fields["compliance_signed_projection"][k] for k in sparse.AXES},
    )


def _group(periods, mode, n, K, raw, sampled, D, target):
    native = sparse.work(mode, raw + D, n)
    estimates = sparse.work(mode, sampled + D, n)
    missed = native - estimates
    # A mean of signed errors can hide variation in both directions.
    return dict(
        periods=periods,
        native=_stats(native),
        sampled=_stats(estimates),
        missed=_stats(missed),
        rms_missed_J={
            k: sparse._entry(w)
            for k, w in zip(
                (*sparse.AXES, "all"),
                np.sqrt(
                    np.mean(
                        np.concatenate((missed, missed.sum(axis=1, keepdims=True)), axis=1) ** 2,
                        axis=0,
                    )
                ),
            )
        },
        projection=_projection(mode, n, K, raw, D, target),
    )


def _frames(folder, d, axis):
    """Use each archive's actual indices on the same all-step directional record."""
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        steps, forces = z["step"], z["node_force_N"]
    if (
        steps.dtype.kind != "i"
        or steps[0] != 1
        or steps[-1] > len(axis)
        or np.any(np.diff(steps) <= 0)
    ):
        raise ValueError("invalid nodal steps")
    recorded = sparse.project(d.phi, forces)
    _close(recorded, axis[steps - 1], "cross-run nodal force components", atol=1e-11)
    return steps, recorded, float(np.max(abs(recorded - axis[steps - 1])))


def _sample(frame_data, first, n):
    steps, load, _ = frame_data
    take = (steps >= first) & (steps <= first + n)
    t = steps[take] - first
    if len(t) != sparse.INTERVALS + 1 or t[0] != 0 or t[-1] != n:
        raise ValueError("expected 16 nodal intervals with both endpoints")
    return t, sparse.harmonic(t, load[take])


def _cycle(mode, n, K, target, D, q, dense, entry, samples, repeat):
    """Direct trapezoids on recorded q increments, then an independent harmonic check."""
    if dense.shape != (n + 1, 3, len(mode)):
        raise ValueError("missing native directional samples")
    t, estimate = samples
    t_long, alternative = repeat
    raw = sparse.harmonic(np.arange(n + 1), dense)
    _close(raw.sum(axis=0), audit._complex(entry, "raw"), "full directional load")
    dx = np.diff(q, axis=0)
    direct = sparse._families(np.sum(0.5 * (dense[1:] + dense[:-1]) * dx[:, None, :], axis=0))
    _close(direct, sparse.work(mode, raw, n), "direct Cartesian work", atol=1e-13)
    native = direct + sparse.work(mode, D, n)
    _close(
        native.sum(axis=0),
        np.array([entry["exterior"][k] for k in sparse.FAMILIES]),
        "all-step work on matched orbit",
    )
    fitted = sparse.work(mode, estimate + D, n)
    # Difference of the native and sparse work estimates by finite-cycle bin.
    pairs, jump = sparse.alias_terms(t, dense)
    _close(pairs.sum(axis=0) + jump, raw - estimate, "Cartesian sampling spectrum", atol=1e-11)
    bins = sparse.work(mode, pairs, n)
    aliases = {}
    for i, k in enumerate(sparse.AXES):
        powers = bins[:, i]
        top = np.argsort(-abs(powers).max(axis=1))[:3]
        aliases[k] = dict(
            leading_bins={str(j): sparse._entry(powers[j]) for j in top},
            other_bins=sparse._entry(powers.sum(axis=0) - powers[top].sum(axis=0)),
        )
    scale = sparse._norm(K, target)
    error = {k: sparse._norm(K, g) / scale for k, g in zip(sparse.AXES, raw - estimate)}
    return (
        dict(
            period=entry["period"],
            step_offset=t,
            repeat_minus_sample_steps=t_long - t,
            native=_pack(native),
            sampled=_pack(fitted),
            missed=_pack(native - fitted),
            repeat_minus_sampled=_pack(sparse.work(mode, alternative - estimate, n)),
            missed_force_over_reference=error,
            endpoint_jump=_pack(sparse.work(mode, jump, n)),
            harmonic_contributions=aliases,
        ),
        raw,
        estimate,
    )


def _raw_record(long, config, summary):
    path = long / "direction.npz"
    if sha256(path) != summary["direction_sha256"]:
        raise ValueError("direction archive checksum mismatch")
    with np.load(path, allow_pickle=False) as z:
        axis = z["Q_axis_Nm"]
    if (
        axis.shape != (config["beam"]["steps"], 3, 8)
        or axis.dtype.kind != "f"
        or not np.isfinite(axis).all()
    ):
        raise ValueError("expected finite all-step directional forces")
    if np.any(axis[:, 0, :4]) or np.any(axis[:, 1, 4:]):
        raise ValueError("nonzero x-bending or y-torsion violates the linear beam map")
    return axis


def compare(short, long, ref):
    short, long = Path(short), Path(long)
    prefix = audit.common_prefix(short, long)
    initial, early_source = sparse.analyze(short, ref)
    full, repeat_source = audit.completed(long, ref)
    config = full["settings"]
    n, count = config["steps_per_period"], config["periods_scored"]
    if initial["settings"]["periods_scored"] != 4 or count < 8:
        raise ValueError("need four scored cycles followed by a repeat with at least eight")
    ref = json.loads((long / "metadata.json").read_text())["reference"]
    _, d, _ = checked_model(config, ref)
    amp = np.deg2rad(config["angle_deg"])
    mode = amp * audit._complex(ref, "q")
    target = amp * audit._complex(ref, "Q")
    D = -((TAU * ref["frequency_Hz"]) ** 2) * (sparse.mass_blocks(d) @ mode)
    axis = _raw_record(long, config, full["summary"])
    early = _frames(short, d, axis)
    later = _frames(long, d, axis)
    with np.load(long / "motion.npz", allow_pickle=False) as z:
        q = z["q"]
    rows, forces, sampled = [], [], []
    for i, entry in enumerate(full["cycles"]):
        start = (i + SETTLE) * n
        # The driver rounds the frame clock over the entire run. Extending it
        # can move the original sparse times by a native step.
        repeat = _sample(later, start, n)
        sample = _sample(early, start, n) if i < 4 else repeat
        row, raw, fit = _cycle(
            mode,
            n,
            d.K,
            target,
            D,
            q[start : start + n + 1],
            axis[start - 1 : start + n],
            entry,
            sample,
            repeat,
        )
        if i < 4:
            check = initial["cycles"][i]
            for k in sparse.FAMILIES:
                _close(row["native"]["all"][k], check["all_corrected"][k], "prefix work")
                _close(
                    row["missed"]["all"][k],
                    check["difference_terms"]["unassigned"][k],
                    "unassigned sparse work",
                )
                for a in sparse.AXES:
                    _close(
                        row["sampled"][a][k],
                        check["sampled_corrected"][a][k],
                        "original sampled work",
                    )
        row["sample_source"] = "original" if i < 4 else "repeat"
        rows.append(row)
        forces.append(raw)
        sampled.append(fit)
    periods = np.array([r["period"] for r in rows])
    groups = {}
    for name, take in (
        ("first_four", slice(4)),
        ("last_four", slice(-4, None)),
        ("all", slice(None)),
    ):
        groups[name] = _group(
            periods[take],
            mode,
            n,
            d.K,
            np.asarray(forces[take]),
            np.asarray(sampled[take]),
            D,
            target,
        )
    return dict(
        original=short.name,
        settings=config,
        prefix=prefix,
        original_inputs=initial["inputs"],
        repeat_inputs={
            **full["sha256"],
            "motion": full["summary"]["motion_sha256"],
            "direction": full["summary"]["direction_sha256"],
        },
        original_projection_error_Nm=early[2],
        repeat_projection_error_Nm=later[2],
        displaced=_pack(sparse.work(mode, D, n)),
        vortex=sparse._entry(sparse.work(mode, target, n)),
        groups=groups,
        cycles=rows,
    ), dict(original=early_source, repeat=repeat_source)


def report(pairs):
    from tools.neutral_mode import reference

    ref = reference()
    sources = None
    runs = {}
    for short, long in pairs:
        key = Path(long).name
        if key in runs:
            raise ValueError("duplicate directional run")
        row, code = compare(short, long, ref)
        if not all(all(v.values()) for v in code.values()) or (
            sources is not None and sources != code
        ):
            raise ValueError("expected consistent original and repeat builds")
        sources = code
        runs[key] = row
    if not runs:
        raise ValueError("need one or more orbit pairs")
    return dict(
        reference=ref,
        source=sources,
        runs=runs,
        analysis_sha256=sha256(Path(__file__)),
        sparse_audit_sha256=sha256(Path(sparse.__file__)),
        orbit_audit_sha256=sha256(Path(audit.__file__)),
    )


def tables(result):
    """Means and ranges in μJ, retaining the signs of the missed work."""

    def number(value):
        return "0" if abs(value) < 5e-10 else f"{1e6 * value:+.3f}"

    def cell(group, axis, family):
        mean, lo, hi = (number(group[k][axis][family]) for k in ("mean", "minimum", "maximum"))
        return f"{mean} [{lo}, {hi}]"

    def line(*items):
        return "| " + " | ".join(items) + " |"

    fields = (
        ("x", "torsion_J"),
        ("y", "bending_J"),
        ("z", "bending_J"),
        ("z", "torsion_J"),
        ("all", "total_J"),
    )
    parts = []
    for what in ("native", "missed"):
        rows = [
            line("Orbit", "Cycles", "x torsion", "y bending", "z bending", "z torsion", "Net"),
            line("---", "---", *(["---:"] * len(fields))),
        ]
        for key, record in result["runs"].items():
            for window in ("first_four", "last_four"):
                group = record["groups"][window]
                periods = group["periods"]
                rows.append(
                    line(
                        key,
                        f"{periods[0]}–{periods[-1]}",
                        *(cell(group[what], a, k) for a, k in fields),
                    )
                )
        parts.append("\n".join(rows))
    return "\n\n".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pair",
        action="append",
        nargs=2,
        type=Path,
        metavar=("ORIGINAL", "DIRECTIONAL"),
        required=True,
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output")
    result = report(a.pair)
    save_json(a.out, result)
    print(tables(result))


if __name__ == "__main__":
    main()
