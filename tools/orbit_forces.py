"""Resolve Cartesian work on completed prescribed cantilever orbits.

The generalized history supplies the exact discrete cycle work. Nodal force
fields exist at just 16 intervals per period. Never assign their sampling
error to a spatial direction. See docs/orbit-forces.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from terra.output import save_json, sha256
from tools import beam_orbit_audit as audit
from tools.beam_orbit import TAU, checked_model
from tools.beam_study import _close

AXES = ("x", "y", "z")
FAMILIES = ("bending_J", "torsion_J", "total_J")
WARNING = 0.05
INTERVALS = 16


def project(phi, nodal):
    """Generalized load from each Cartesian force component, in N m."""
    phi, nodal = map(np.asarray, (phi, nodal))
    if (
        phi.ndim != 3
        or nodal.ndim != 3
        or phi.shape[1:] != nodal.shape[1:]
        or phi.shape[2] != 3
        or not np.isfinite(nodal).all()
    ):
        raise ValueError("need matching finite three-component nodal forces and basis")
    return np.einsum("tnc,inc->tci", nodal, phi)


def mass_blocks(d):
    """Consistent reference fluid inertia by Cartesian direction."""
    blocks = np.zeros((3, len(d.K), len(d.K)))
    if d.M_displaced.any():
        M = d.solid.fluid_inertia
        for j in range(3):
            basis = d.phi[:, :, j]
            blocks[j] = basis @ (M[j::3, j::3] @ basis.T)
    _close(blocks.sum(axis=0), d.M_displaced, "directional displaced inertia")
    _close(blocks, blocks.transpose(0, 2, 1), "symmetric displaced inertia")
    return blocks


def harmonic(steps, values):
    """Fit the constant and fundamental of actual interval endpoint averages.

    Include both ends separately. At a uniform clock this is exactly the
    full-history endpoint-pair projection of beam_orbit_audit.conjugate,
    including in the presence of drift or nonharmonic content.
    """
    t, x = map(np.asarray, (steps, values))
    if (
        t.ndim != 1
        or len(t) < 7
        or t.dtype.kind != "i"
        or t[0] != 0
        or not np.all(np.diff(t) > 0)
        or 2 * max(np.diff(t)) >= t[-1]
        or not x.ndim
        or len(x) != len(t)
        or not np.isrealobj(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite values on an increasing integer cycle clock from zero")
    phase = TAU * t / t[-1]
    A = np.column_stack((np.ones(len(t)), np.cos(phase), -np.sin(phase)))
    w = np.sqrt(np.diff(phase))[:, None]
    y = x.reshape(len(t), -1)
    fit, _, rank, singular = np.linalg.lstsq(w * (A[:-1] + A[1:]), w * (y[:-1] + y[1:]), rcond=None)
    if rank != 3 or singular[0] > 1e6 * singular[-1]:
        raise ValueError("insufficient phase coverage")
    return (fit[1] + 1j * fit[2]).reshape(x.shape[1:])


def _families(work):
    mid = work.shape[-1] // 2
    return np.stack(
        (work[..., :mid].sum(axis=-1), work[..., mid:].sum(axis=-1), work.sum(axis=-1)), axis=-1
    )


def work(mode, force, n):
    """Native endpoint work in bending, torsion, total, for one or more phasors."""
    return _families((n / 2 * np.sin(TAU / n)) * np.imag(mode.conj() * force))


def _entry(values):
    return dict(zip(FAMILIES, values))


def _phasor(values):
    return dict(real=values.real, imag=values.imag)


def _white(K, force):
    return solve_triangular(np.linalg.cholesky(K), force.T, lower=True).T


def _norm(K, force):
    return np.linalg.norm(_white(K, force))


def _high_fraction(K, force):
    """Fraction of the demeaned load variance at and above the sparse Nyquist.

    One full native period, omitting its duplicate phase at the end. Include
    both frequency signs. A start/end mismatch can leak into the high bins.
    """
    f = _white(K, force[:-1])
    f = f - f[0]  # ensure exactly constant histories have exactly zero variance
    amplitude = np.fft.rfft(f - f.mean(axis=0), axis=0)
    energy = np.sum(abs(amplitude) ** 2, axis=1)
    energy[0] = 0
    if len(f) % 2 == 0:
        energy[-1] *= 0.5
    return float(energy[INTERVALS // 2 :].sum() / energy.sum()) if energy.sum() else None


def alias_terms(t, dense):
    """Resolve the native minus sampled phasor by Fourier bin and endpoint jump.

    The last endpoint may differ from the first. For the periodic part, fold
    the last weight into the first, then pair positive and negative frequencies.
    A Nyquist bin in an even-length cycle appears only once.
    """
    n = len(dense) - 1
    if t[-1] != n or dense.ndim < 2:
        raise ValueError("clock must include the last native endpoint")
    weights = (2 / n) * np.exp((-1j * TAU / n) * np.arange(n + 1))
    weights[0] = (1 - 1j * np.tan(np.pi / n)) / n
    weights[-1] = weights[0].conjugate()
    weights[t] -= harmonic(t, np.eye(len(t)))
    jump = weights[-1] * (dense[-1] - dense[0])
    weights[0] += weights[-1]
    # No conjugation here. The functional maps real loads to a complex phasor.
    transform = np.fft.ifft(weights[:-1]).reshape((n,) + (1,) * (dense.ndim - 1))
    bins = transform * np.fft.fft(dense[:-1], axis=0)
    pairs = bins[: n // 2 + 1].copy()
    pairs[1 : (n + 1) // 2] += bins[: n // 2 : -1]
    return pairs, jump


def _aliases(mode, t, dense, raw):
    pairs, jump = alias_terms(t, dense)
    measured = raw - harmonic(t, dense[t])
    _close(pairs.sum(axis=0) + jump, measured, "sampling error by harmonic", atol=1e-11)
    bins = work(mode, pairs, t[-1])
    top = np.argsort(-abs(bins).max(axis=1))[:4]
    return dict(
        native_minus_sampled=_entry(work(mode, measured, t[-1])),
        endpoint_jump=_entry(work(mode, jump, t[-1])),
        leading_bins={str(i): _entry(bins[i]) for i in top},
        other_bins=_entry(bins.sum(axis=0) - bins[top].sum(axis=0)),
    )


def account(mode, n, K, raw, sampled, displaced, target):
    """Bookkeep the measured discrepancy without guessing a missing direction."""
    if sampled.shape != displaced.shape or sampled.shape != (3, len(mode)):
        raise ValueError("expected three generalized load phasors")
    full = raw + displaced.sum(axis=0)
    gap = full - target
    residual = raw - sampled.sum(axis=0)
    corrected = sampled + displaced
    parts = np.vstack((corrected, residual))
    # The mean-plane vortex model uses vertical virtual motion exclusively.
    parts[2] -= target
    _close(parts.sum(axis=0), gap, "Cartesian phasor difference")
    _close(work(mode, displaced, n)[:, 2], np.zeros(3), "closed-path mass work", atol=1e-15)
    _close(work(mode, parts, n).sum(axis=0), work(mode, gap, n), "Cartesian cycle work")
    scale = _norm(K, target)
    if scale == 0:
        raise ValueError("expected nonzero vortex forcing")
    delta = _white(K, gap)
    size = np.linalg.norm(delta)
    keys = (*AXES, "unassigned")
    scores = {k: None for k in keys}
    if size > 1e-12 * scale:
        values = (_white(K, parts) @ delta.conj()).real / size**2
        _close(values.sum(), 1.0, "signed compliance projections", atol=1e-10)
        scores = dict(zip(keys, values))
    return dict(
        all_raw=_entry(work(mode, raw, n)),
        all_corrected=_entry(work(mode, full, n)),
        vortex=_entry(work(mode, target, n)),
        difference=_entry(work(mode, gap, n)),
        sampled_raw={k: _entry(v) for k, v in zip(AXES, work(mode, sampled, n))},
        displaced={k: _entry(v) for k, v in zip(AXES, work(mode, displaced, n))},
        sampled_corrected={k: _entry(v) for k, v in zip(AXES, work(mode, corrected, n))},
        difference_terms={k: _entry(v) for k, v in zip(keys, work(mode, parts, n))},
        difference_terms_Nm={k: _phasor(v) for k, v in zip(keys, parts)},
        all_raw_Nm=_phasor(raw),
        compliance_signed_projection=scores,
        compliance_difference_over_reference=size / scale,
        compliance_unassigned_over_reference=_norm(K, residual) / scale,
    )


def sampling(mode, K, t, directions, dense, raw, sampled, target):
    """Stress the sparse work estimate on the same period in three ways."""
    n = t[-1]
    full_work = work(mode, raw, n)
    unassigned = full_work - work(mode, sampled.sum(axis=0), n)
    coarse = []
    aliases = {"saved": _aliases(mode, t, dense, raw)}
    # Both subsets retain the two actual endpoints. Their interior frames
    # alternate. The second has two half-length edge intervals.
    for subset in (np.arange(0, len(t), 2), np.r_[0, 1 : len(t) - 1 : 2, len(t) - 1]):
        trial = harmonic(t[subset], directions[subset])
        coarse.append(work(mode, trial - sampled, n))
        name = "even" if subset[1] == 2 else "odd"
        aliases[name] = _aliases(mode, t[subset], dense, raw)
    offsets = []
    for fraction in (0.25, 0.5, 0.75):
        k = np.rint(n * (np.arange(INTERVALS) + fraction) / INTERVALS).astype(int)
        ids = np.r_[0, k, n]
        offsets.append(work(mode, harmonic(ids, dense[ids]) - raw, n))
    upper = _high_fraction(K, dense)
    scale = abs(work(mode, target, n)[0])
    if scale == 0:
        raise ValueError("expected nonzero reference bending work")
    indicators = dict(
        work_closure=max(abs(unassigned)) / scale,
        split_frames=np.max(np.abs(coarse)) / scale,
        shifted_clock=np.max(np.abs(offsets)) / scale,
        force_closure=_norm(K, raw - sampled.sum(axis=0)) / _norm(K, target),
        high_variance=upper,
    )
    return dict(
        nominal_phase_error_deg=(t / n - np.linspace(0, 1, len(t))) * 360,
        split_frame_differences_J=coarse,
        shifted_clock_errors_J=offsets,
        sampling_error_by_frequency=aliases,
        indicators=indicators,
        warnings=[
            k
            for k, v in indicators.items()
            if v is not None and (v >= WARNING if k == "high_variance" else v > WARNING)
        ],
    )


def _nodal_work(phi, nodal, q, directional):
    """Check the actual coarse trapezoid directly by directional virtual work."""
    avg = (nodal[1:] + nodal[:-1]) / 2
    dq = np.diff(q, axis=0)
    by_family = []
    for family in np.array_split(np.arange(phi.shape[0]), 2):
        dx = np.einsum("ti,inc->tnc", dq[:, family], phi[family])
        by_family.append(np.sum(dx * avg, axis=(0, 1)))
    totals = np.array([*by_family, np.sum(by_family, axis=0)]).T
    generalized = (directional[1:] + directional[:-1]) / 2
    check = _families(np.sum(generalized * dq[:, None, :], axis=0))
    _close(check, totals, "directional nodal work", atol=1e-15)
    return {k: _entry(v) for k, v in zip(AXES, totals)}


def analyze(folder, ref):
    """Check the original run first, then add a directional sampling audit."""
    result, sources = audit.completed(folder, ref)
    meta = json.loads((folder / "metadata.json").read_text())
    ref = meta["reference"]
    cfg = result["settings"]
    _, d, _ = checked_model(cfg, ref)
    n = cfg["steps_per_period"]
    amp = np.deg2rad(cfg["angle_deg"])
    mode = amp * audit._complex(ref, "q")
    target = amp * audit._complex(ref, "Q")
    omega = TAU * ref["frequency_Hz"]
    displaced = -(omega**2) * (mass_blocks(d) @ mode)
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        steps, q, nodal = (z[k] for k in ("step", "q", "node_force_N"))
    if steps.dtype.kind != "i":
        raise ValueError("expected integer nodal step indices")
    history = audit._history(folder, cfg["beam"]["steps"])
    force = np.column_stack([history[f"Q{i}_Nm"] for i in range(len(mode))])
    directional = project(d.phi, nodal)
    _close(directional.sum(axis=1), force[steps - 1], "directional forces", atol=1e-11)
    if np.any(directional[:, 0, : d.count]) or np.any(directional[:, 1, d.count :]):
        raise ValueError("expected only torsion from x forces and only bending from y")
    rows, raw_cycles, sampled_cycles = [], [], []
    for entry in result["cycles"]:
        last = entry["period"] * n
        first = last - n
        take = (first <= steps) & (steps <= last)
        t = steps[take] - first
        if len(t) != INTERVALS + 1 or t[0] != 0 or t[-1] != n:
            raise ValueError(
                f"need {INTERVALS} nodal intervals including both native cycle endpoints"
            )
        dense = force[first - 1 : last]
        raw = harmonic(np.arange(n + 1), dense)
        _close(raw, audit._complex(entry, "raw"), "native load phasor")
        _close(raw + displaced.sum(axis=0), audit._complex(entry, "exterior"), "mass return")
        sampled = harmonic(t, directional[take])
        _close(sampled.sum(axis=0), harmonic(t, dense[t]), "sampled phasor", atol=1e-11)
        row = account(mode, n, d.K, raw, sampled, displaced, target)
        for key in FAMILIES:
            _close(row["all_corrected"][key], entry["exterior"][key], "native cycle work")
            _close(row["vortex"][key], entry["vortex"][key], "reference work")
        row.update(
            period=entry["period"],
            step=steps[take],
            coarse_raw_trapezoid=_nodal_work(d.phi, nodal[take], q[steps[take]], directional[take]),
            sampling=sampling(mode, d.K, t, directional[take], dense, raw, sampled, target),
        )
        raw_cycles.append(raw)
        sampled_cycles.append(sampled)
        rows.append(row)
    mean = account(
        mode,
        n,
        d.K,
        np.mean(raw_cycles, axis=0),
        np.mean(sampled_cycles, axis=0),
        displaced,
        target,
    )
    return dict(
        settings=cfg,
        inputs={**result["sha256"], "motion": result["summary"]["motion_sha256"]},
        cycles=rows,
        mean=mean,
        cycles_with_warnings=[r["period"] for r in rows if r["sampling"]["warnings"]],
        max_indicators={
            k: max(
                (v for r in rows if (v := r["sampling"]["indicators"][k]) is not None),
                default=None,
            )
            for k in rows[0]["sampling"]["indicators"]
        },
    ), sources


def report(folders):
    from tools.neutral_mode import reference

    ref = reference()
    records, builds = {}, None
    for folder in map(Path, folders):
        if folder.name in records:
            raise ValueError("duplicate run name")
        row, source = analyze(folder, ref)
        if not all(source.values()) or (builds is not None and builds != source):
            raise ValueError("expected common solver and driver sources")
        builds = source
        records[folder.name] = row
    if not records:
        raise ValueError("need at least one completed orbit")
    return dict(
        reference=ref,
        runs=records,
        source=builds,
        analysis_sha256=sha256(Path(__file__)),
        orbit_audit_sha256=sha256(Path(audit.__file__)),
        warning_threshold=WARNING,
    )


def tables(result):
    """Markdown tables of mean work, signed phasor projections and sampling checks."""

    def micro(x):
        return "0" if abs(x) < 5e-11 else f"{1e6 * x:+.4f}"

    def percent(x):
        if x is None:
            return "—"
        if 0 < abs(x) < 1e-5:
            return "<0.001%" if x > 0 else ">−0.001%"
        return f"{100 * x:.3f}%" if abs(x) < 1e-4 else f"{100 * x:.2f}%"

    def line(*items):
        return "| " + " | ".join(items) + " |"

    rows = [
        line(
            "Orbit",
            "Work (μJ)",
            "x",
            "y",
            "z",
            "Unassigned",
            "All",
            "UVLM",
            "All − UVLM",
            "z − UVLM",
        ),
        line("---", "---", *(["---:"] * 8)),
    ]
    for name, run in result["runs"].items():
        entry = run["mean"]
        for k in FAMILIES:
            pieces = [entry["sampled_corrected"][a][k] for a in AXES]
            pieces.append(entry["difference_terms"]["unassigned"][k])
            pieces.extend(entry[s][k] for s in ("all_corrected", "vortex", "difference"))
            pieces.append(entry["difference_terms"]["z"][k])
            rows.append(line(name, k[:-2].capitalize(), *map(micro, pieces)))
    rows += [
        "",
        line("Orbit", "Gap / UVLM", "x", "y", "z − UVLM", "Unassigned"),
        line("---", *(["---:"] * 5)),
    ]
    for name, run in result["runs"].items():
        entry = run["mean"]
        score = entry["compliance_signed_projection"]
        rows.append(
            line(
                name,
                percent(entry["compliance_difference_over_reference"]),
                *(percent(score[k]) for k in (*AXES, "unassigned")),
            )
        )
    rows += [
        "",
        line(
            "Orbit",
            "Work",
            "Split frames",
            "Shifted clock",
            "Force",
            "High variance",
            "Warned cycles",
        ),
        line("---", *(["---:"] * 5), "---"),
    ]
    for name, run in result["runs"].items():
        warnings = ", ".join(map(str, run["cycles_with_warnings"])) or "none"
        metrics = run["max_indicators"]
        keys = ("work_closure", "split_frames", "shifted_clock", "force_closure", "high_variance")
        rows.append(line(name, *(percent(metrics[k]) for k in keys), warnings))
    return "\n".join(rows)


def plot_data(result):
    """Recheck the component sums and clock before labeling the study figure."""
    from tools.beam_orbit import SETTLE, setup

    rows = {}
    for record in result["runs"].values():
        cfg = record["settings"]
        b = cfg["beam"]
        wall = "sharp" if b.get("wall") == "sharp" else b.get("marker_kernel", "roma")
        if wall in rows or cfg != setup(result["reference"], wall, 16, 0.05):
            raise ValueError("plot requires unique, matched 16/c standard orbits")
        periods = [c["period"] for c in record["cycles"]]
        if periods != list(range(SETTLE + 1, SETTLE + 1 + cfg["periods_scored"])):
            raise ValueError("incomplete orbit clock")
        samples = []
        for cycle in [*record["cycles"], record["mean"]]:
            by_axis = cycle["difference_terms"]
            parts = np.array([[by_axis[k][v] for v in FAMILIES] for k in (*AXES, "unassigned")])
            diff = np.array([cycle["all_corrected"][v] - cycle["vortex"][v] for v in FAMILIES])
            _close(parts[:, :2].sum(axis=1), parts[:, 2], "partition net")
            _close(parts.sum(axis=0), diff, "Cartesian work sum")
            _close(np.array([parts[0, 0], parts[1, 1]]), np.zeros(2), "inactive directions")
            samples.append(parts)
        _close(np.mean(samples[:-1], axis=0), samples[-1], "orbit mean")
        rows[wall] = np.array(samples) * 1e6
    if not rows:
        raise ValueError("no orbits to plot")
    return rows


def render(result, path):
    """Two scales for mean contributions and one for the unresolved work."""
    from tools.figures import BLUE, DARK, RED, TEAL, _heading, _save, plt, style

    data = plot_data(result)
    labels = {
        "roma": ("Roma", BLUE, "o"),
        "sharp": ("Sharp", RED, "s"),
        "bao5": ("Bao 5", TEAL, "^"),
    }
    walls = [w for w in labels if w in data]
    names = [labels[w][0] for w in walls]
    means = np.array([data[w][-1] for w in walls])
    style()
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(13, 5.35), gridspec_kw={"width_ratios": [0.92, 1.08, 1.1]}
    )
    fig.subplots_adjust(left=0.083, right=0.966, top=0.71, bottom=0.218, wspace=0.35)
    _heading(
        fig,
        "Where the work differs from the neutral vortex model",
        "Prescribed cantilever motion    ·    16 cells per chord    ·    0.05° peak tip twist    ·    periods 4–7",
    )
    y = np.arange(len(walls))
    for j, (ax, bending, twist, names_bt, heading) in enumerate(
        (
            (
                left,
                means[:, 1, 0],
                means[:, 0, 1],
                ("Spanwise, bend", "Streamwise, twist"),
                "Horizontal forces",
            ),
            (
                middle,
                means[:, 2, 0],
                means[:, 2, 1],
                ("Bending", "Torsion"),
                "Vertical force minus vortex",
            ),
        )
    ):
        span = max(bending.max(), twist.max(), 0) - min(bending.min(), twist.min(), 0)
        ax.axvline(0, color=DARK, lw=0.8)
        ax.grid(False, axis="y")
        for offset, val, lab, color in (
            (-0.17, bending, names_bt[0], TEAL),
            (0.17, twist, names_bt[1], BLUE),
        ):
            ax.barh(y + offset, val, height=0.27, color=color, label=lab)
            for k, x in enumerate(val):
                ax.text(
                    x + np.copysign(span * 0.02, x),
                    k + offset,
                    f"{x:+.3f}" if j == 0 else f"{x:+.2f}",
                    va="center",
                    ha="left" if x >= 0 else "right",
                    fontsize=8.7,
                )
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.margins(x=0.32 if j == 0 else 0.23, y=0.08)
        ax.set_title(heading, loc="left", y=1.13)
        ax.set_xlabel("Mean work per cycle (μJ)")
    right.axhline(0, color=DARK, lw=0.8)
    for wall in walls:
        label, color, marker = labels[wall]
        right.plot([4, 5, 6, 7], data[wall][:-1, 3, 2], marker=marker, label=label, color=color)
    right.set_xticks([4, 5, 6, 7])
    right.margins(x=0.08, y=0.13)
    right.set_title("Unassigned net work", loc="left", y=1.13)
    right.set_ylabel("All steps − estimate (μJ)")
    right.set_xlabel("Period since startup")
    for ax in (left, middle, right):
        ax.legend(
            ncols=3 if ax == right else 2,
            fontsize=8,
            loc="lower left",
            bbox_to_anchor=(-0.04, 1.005),
            columnspacing=1.0,
            handlelength=1.55,
        )
    fig.text(
        0.06,
        0.048,
        "The two bar charts use different scales. Each estimate uses 16 sampled intervals per period. "
        "The unassigned work is measured against all 3,316 intervals.",
        fontsize=9.0,
        color=DARK,
    )
    _save(fig, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--out", type=Path)
    p.add_argument("--read", type=Path, help="print or plot an existing report")
    p.add_argument("--plot", type=Path, help="new figure for standard 16/c runs")
    a = p.parse_args()
    if a.plot and (a.plot.exists() or a.plot == a.out):
        p.error("choose a separate, new plot path")
    if a.read:
        if a.runs or a.out:
            p.error("--read takes no run directories or --out")
        result = json.loads(a.read.read_text())
    else:
        if not a.runs or not a.out or a.out.exists():
            p.error("supply run directories and a new --out path")
        result = report(a.runs)
        save_json(a.out, result)
    if a.plot:
        render(result, a.plot)
    print(tables(result))


if __name__ == "__main__":
    main()
