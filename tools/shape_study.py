"""Check a wing thickness study and plot the response after each reanalysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra import pockets
from terra.design import saved_wing_loads
from terra.layup import clamped_wing, physical_density
from terra.output import numeric_history, save_json, sha256
from terra.reshape import _check_snapshots, _decide, _options, _wing
from terra.study import section_resolution


def _read(root, stem):
    return json.loads((root / (stem + ".json")).read_text())


def _close(value, target, name):
    if np.shape(value) != np.shape(target) or not np.allclose(value, target, rtol=1e-9, atol=1e-16):
        raise ValueError(f"inconsistent {name}")


def _solve(solid, loads):
    """Compute compliance from internal work and check applied virtual work."""
    energy, gaps, relative = [], [], []
    for force in loads:
        u = solid.static(force)
        internal = 2 * sum(solid.fields(u).energy)
        work = np.sum(u * force)
        # Integrating B u at the quadrature points and assembling K before
        # the solve accumulate roundoff differently for thin, distorted cells.
        gap = abs(internal - work)
        if not np.isclose(internal, work, rtol=1e-8, atol=1e-16):
            raise ValueError("inconsistent virtual work")
        gaps.append(gap)
        relative.append(gap / max(abs(work), 1e-16))
        energy.append(work)
    return float(np.mean(energy)), max(gaps), max(relative)


def _measure(path, case, opt, metrics, info, reference, old=None):
    if _read(path, "case") != case or _read(path, "status")["status"] != "complete":
        raise ValueError("inconsistent flow case or status")
    for key, filename in [
        ("fields", "fields.npz"),
        ("history", "history.csv"),
        ("metadata", "metadata.json"),
    ]:
        if sha256(path / filename) != info[f"{key}_sha256"]:
            raise ValueError(f"changed {key}")
    c = _wing(case)
    meta, summary = _read(path, "metadata"), _read(path, "summary")
    if meta["restart_step"] != 0 or "design_sha256" in meta or reference != meta["astra_sha256"]:
        raise ValueError("unexpected restart, topology or solver build")
    h = numeric_history(path / "history.csv")
    if not np.array_equal(h["step"], np.arange(1, c.steps + 1)) or np.any(
        (h["ratio"] < 0) | (h["ratio"] > 1)
    ):
        raise ValueError("accepted wing clock or coupling residuals failed")
    _close(h["time_s"], h["step"] * c.dt, "flow time")
    full = c.structural_geometry
    mesh = pockets.carve(c, full)
    solid = clamped_wing(c, mesh)
    loads, active, ids, steps = saved_wing_loads(c, full, path, opt.first)
    _check_snapshots(c, path, mesh, h, summary)
    if not np.array_equal(steps, info["sample_steps"]) or not np.array_equal(
        active, ~pockets.masks(c)[0]
    ):
        raise ValueError("changed sampling window or body")
    loads = loads[:, ids]
    dry = solid.volumes @ physical_density(solid)
    _close(dry, meta["structural_mass_kg"], "metadata mass")
    J, gap, rel = _solve(solid, loads)
    for name, val in (
        ("mass_kg", dry),
        ("compliance_J", J),
        ("peak_tip_m", max(abs(h["tip_z_m"]))),
        ("max_ratio", max(h["ratio"])),
        ("peak_twist_deg", max(abs(h["twist_deg"]))),
        ("mean_lift_N", h["lift_N"][opt.first - 1 :].mean()),
        ("mean_drag_N", h["drag_N"][opt.first - 1 :].mean()),
        ("peak_stress_Pa", summary["peak_stress_Pa"]),
        ("stress_step", summary["stress_step"]),
        ("stress_cell_id", summary["stress_cell_id"]),
    ):
        _close(val, metrics[name], name)
    frozen = J
    if old is not None:
        frozen, erg, err = _solve(solid, old)
        rel = max(rel, err)
        gap = max(gap, erg)
        _close(frozen, metrics["frozen_compliance_J"], "frozen-load compliance")
        _close(np.linalg.norm(loads - old), metrics["load_change_N"], "force change")
    profile = (
        np.ones(c.shape[1] + 1)
        if c.section_thickness_scale is None
        else np.asarray(c.section_thickness_scale)
    )
    res = section_resolution(c, fluid=True)
    thick = res.get(
        "station_max_thickness_cells", np.full(len(profile), res["max_thickness_cells"])
    )
    thin = res.get(
        "station_chord_fraction_thinner_than_3_cells",
        np.full(len(profile), res["chord_fraction_thinner_than_3_cells"]),
    )
    chambers = {}
    for p in c.pockets:
        if p.filled:
            chambers[p.name] = dict(
                volume_m3=meta["pockets"][p.name]["volume_m3"],
                peak_Pa=summary["pockets"][p.name]["peak_Pa"],
                power_gap_W=summary["pockets"][p.name]["power_gap_W"],
                max_ratio=summary["pockets"][p.name]["ratio"],
            )
    j = np.unique(
        np.r_[
            np.linspace(0, c.steps - 1, min(c.steps, 451), dtype=int),
            np.argmax(abs(h["tip_z_m"])),
            np.argmax(abs(h["twist_deg"])),
            summary["stress_step"] - 1,
        ]
    )
    vals = {
        k: metrics[k]
        for k in (
            "peak_tip_m",
            "peak_twist_deg",
            "peak_stress_Pa",
            "stress_step",
            "stress_cell_id",
            "mean_lift_N",
            "mean_drag_N",
            "max_ratio",
        )
    }
    diag = {
        k: summary[k]
        for k in (
            "max_energy_error_J",
            "max_joint_defect_J",
            "max_lattice_mach",
            "max_sgs_ratio",
            "peak_density_departure",
            "max_work_decomposition_error_J",
            "min_separation_ratio",
            "total_covered_sites",
            "total_uncovered_sites",
            "max_fallback_fraction",
            "retried_steps",
        )
        if k in summary
    }
    return dict(
        **vals,
        **diag,
        mass_kg=dry,
        compliance_J=J,
        frozen_compliance_J=frozen,
        virtual_work_gap_J=gap,
        virtual_work_relative=rel,
        station_scale=profile,
        section_cells=thick,
        thin_chord_fraction=thin,
        dry_Hz=meta["dry_clamped_first_Hz"],
        chambers=chambers,
        trace={k: h[k][j] for k in ("time_s", "tip_z_m", "twist_deg", "lift_N")},
        history_sha256=info["history_sha256"],
        fields_sha256=info["fields_sha256"],
    ), loads


def audit(root, source=None):
    """Reread saved analyses only. No flow shared library is required."""
    cfg = _read(root, "case")
    if cfg["kind"] != "wing-reshape" or _read(root, "status")["status"] != "complete":
        raise ValueError("expected a completed wing-reshape run")
    case = cfg["wing"]
    opt = _options(_wing(case), cfg["design"], cfg["cycles"])
    info = _read(root, "metadata")
    summary = _read(root, "summary")
    if info["source_external"] != (source is not None):
        raise ValueError("supply the original source exactly when it was external")
    path = root / "flow-000" if source is None else source
    astra = _read(path, "metadata")["astra_sha256"]
    base, old = _measure(path, case, opt, summary["initial"], info, astra)
    records = [dict(**base, cycle=0, backtrack=0, moved_kg=0.0, accepted=True)]
    prev = base
    accepted = 0
    k = 0
    total = 0.0
    current_name = None if source is not None else "flow-000"
    for row in summary["attempts"]:
        cycle = accepted + 1
        name = f"flow-{cycle:03d}-{k:02d}"
        if (
            (row["cycle"], row["backtrack"], row["flow"]) != (cycle, k, name)
            or k > opt.backtracks
            or cycle > cfg["cycles"]
        ):
            raise ValueError("invalid trial sequence")
        if row["source_flow"] != current_name:
            raise ValueError("trial used an unexpected parent")
        if row != _read(root, f"decision-{cycle:03d}-{k:02d}"):
            raise ValueError("decision disagrees with summary")
        proposal = _read(root, f"proposal-{cycle:03d}")
        if proposal["fields_sha256"] != prev["fields_sha256"] or proposal["status"] != "improved":
            raise ValueError("proposal did not start from the last accepted run")
        _close(proposal["before"], prev["station_scale"], "starting shape")
        delta = (np.asarray(proposal["after"]) - prev["station_scale"]) * 0.5**k
        profile = prev["station_scale"] + delta
        _close(profile, row["section_thickness_scale"], "candidate profile")
        _close(row["fraction"], 0.5**k, "trial fraction")
        _close(row["prior_compliance_J"], prev["compliance_J"], "prior compliance")
        dm = np.asarray(proposal["mass_gradient_kg"]) * delta
        _close(dm, row["mass_change_kg"], "station mass transfer")
        moved = np.maximum(dm, 0).sum()
        _close(moved, row["moved_kg"], "added mass")
        _close(moved, -np.minimum(dm, 0).sum(), "removed mass")
        candidate = dict(case, section_thickness_scale=row["section_thickness_scale"])
        data, loads = _measure(root / name, candidate, opt, row, row, astra, old)
        _close(data["mass_kg"], base["mass_kg"], "constant dry mass")
        failures = _decide(opt, base, prev, data)
        if failures != row["failed_checks"] or bool(row["accepted"]) != (not failures):
            raise ValueError("acceptance criteria do not reproduce the decision")
        records.append(
            dict(
                **data,
                cycle=cycle,
                backtrack=k,
                accepted=not failures,
                moved_kg=moved,
                failed=failures,
            )
        )
        if failures:
            k += 1
        else:
            total += moved
            accepted += 1
            current_name = name
            case, old, prev = candidate, loads, data
            k = 0
    if (
        case != _read(root, "final-wing")
        or accepted != summary["completed_cycles"]
        or summary["final_flow"] != current_name
        or len(summary["attempts"]) != _read(root, "status")["samples"]
        or (k > 0 and (k != opt.backtracks + 1 or summary["stop_reason"] != "no_acceptable_trial"))
        or (accepted == cfg["cycles"]) != (summary["stop_reason"] == "cycles_completed")
    ):
        raise ValueError("final retained design mismatch")
    _close(total, summary["total_moved_kg"], "total transfer")
    for key, val in summary["final"].items():
        if key in prev:
            _close(val, prev[key], key)
    return dict(
        config=cfg,
        initial_flow_external=source is not None,
        astra_sources=astra,
        objective=opt.objective,
        completed_cycles=accepted,
        stop_reason=summary["stop_reason"],
        sample_steps=info["sample_steps"],
        total_moved_kg=total,
        records=records,
    )


def plot(data, dest):
    """Compare the actual retained history with baseline and rejected cases."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    records = data["records"]
    x = np.arange(len(records))
    labels = ["Start"] + [
        str(r["cycle"])
        + (f" (1/{2 ** r['backtrack']})" if r["backtrack"] else "")
        + ("" if r["accepted"] else " ×")
        for r in records[1:]
    ]
    base = records[0]
    final = max(i for i, r in enumerate(records) if r["accepted"])
    ink = "#182f43"
    teal = "#007768"
    sand = "#ac491e"
    pale = "#d8e1e6"
    colors = [
        ink if not i else sand if not r["accepted"] else teal if i == final else "#6a9494"
        for i, r in enumerate(records)
    ]
    span = np.linspace(0, 1, len(base["station_scale"]))
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.6))
    fig.subplots_adjust(left=0.087, right=0.966, bottom=0.116, top=0.814, hspace=0.54, wspace=0.29)
    mass = base["mass_kg"] * 1000
    fig.text(
        0.045, 0.938, "Wing thickness under changing loads", weight="bold", fontsize=19, color=ink
    )
    fig.text(
        0.046,
        0.893,
        f"Dry mass {mass:.5g} g   ·   Accepted changes {data['completed_cycles']}   ·   Coupled trials {len(records) - 1}",
        fontsize=11,
        color=ink,
    )
    for ax, title in zip(
        axs.flat,
        [
            "Section thickness relative to the input",
            "Static compliance under regular loads",
            "Vertical displacement at the tip",
            "Changes in the coupled response",
        ],
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=11.4, color=ink, pad=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(pale)
        ax.tick_params(length=0, colors=ink, labelsize=9, pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", color=pale, lw=0.65)
        ax.set_axisbelow(True)
        ax.margins(y=0.16)
    ax = axs[0, 0]
    ax.axhline(1, lw=1, color=ink)
    for i, r in enumerate(records[1:], 1):
        ratio = np.asarray(r["station_scale"]) / np.asarray(base["station_scale"])
        ax.plot(
            span,
            ratio,
            color=colors[i],
            ls="-" if r["accepted"] else "--",
            lw=2.2 if i == final else 1.05,
            marker="o" if i == final else None,
            ms=3.7,
        )
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["Root", "25%", "50%", "75%", "Tip"])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax = axs[0, 1]
    for i, r in enumerate(records):
        ax.vlines(
            i, r["frozen_compliance_J"] * 1e6, r["compliance_J"] * 1e6, color=colors[i], lw=1.3
        )
    ax.scatter(
        x, [r["compliance_J"] * 1e6 for r in records], s=46, c=colors, label="New loads", zorder=4
    )
    if len(records) > 1:
        ax.scatter(
            x[1:],
            [r["frozen_compliance_J"] * 1e6 for r in records[1:]],
            s=41,
            facecolors="white",
            edgecolors=colors[1:],
            label="Prior loads",
            zorder=3,
        )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.45, len(x) - 0.55)
    ax.set_ylabel("Compliance (µJ)", color=ink, fontsize=9.7)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="best")
    ax = axs[1, 0]
    idx = [0, final or len(records) - 1] if len(records) > 1 else [0]
    for i in idx:
        r = records[i]
        tr = r["trace"]
        ax.plot(
            np.asarray(tr["time_s"]) * 1000,
            np.asarray(tr["tip_z_m"]) * 1000,
            color=colors[i],
            lw=1.6,
            label="Input" if not i else "Retained" if final else "Last rejected",
        )
    ax.set_xlabel("Time (ms)", color=ink, fontsize=9.7)
    ax.set_ylabel("Displacement (mm)", color=ink, fontsize=9.7)
    ax.set_xlim(0, base["trace"]["time_s"][-1] * 1000)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="best")
    ax = axs[1, 1]
    ax.axhline(0, color=ink, lw=0.8)
    for key, title, marker, color in [
        ("peak_tip_m", "Peak tip", "o", teal),
        ("peak_stress_Pa", "Peak stress", "s", ink),
        ("mean_lift_N", "Mean lift", "^", "#af6413"),
    ]:
        if base[key] > 0:
            ax.plot(
                x,
                [100 * (r[key] / base[key] - 1) for r in records],
                color=color,
                marker=marker,
                ms=5.5,
                lw=1.3,
                label=title,
            )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.14, len(x) - 0.86)
    ax.set_ylabel("Change from input (%)", color=ink, fontsize=9.7)
    ax.legend(frameon=False, fontsize=8.4, ncol=3, loc="best")
    caption = "Trials follow the simulation order. A cross marks a rejected shape. Each fresh solve starts at time zero."
    if all(r["accepted"] for r in records):
        caption = "Each trial starts at time zero with new wall geometry. Static compliance uses the same scheduled steps throughout."
    fig.text(0.046, 0.021, caption, color=ink, fontsize=9.3)
    fig.savefig(dest, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    if args.out.exists() or (
        args.plot and (args.plot.exists() or args.out.resolve() == args.plot.resolve())
    ):
        p.error("choose unused output filenames")
    data = audit(args.run, args.source)
    save_json(args.out, data)
    if args.plot:
        plot(data, args.plot)
    for r in data["records"]:
        print(
            f"{r['cycle']:2d} {r['backtrack']:2d} {r['accepted']!s:5} {r['mass_kg'] * 1000:.8f} g "
            f"{r['compliance_J'] * 1e6:.6g} µJ {r['peak_tip_m'] * 1000:.6g} mm "
            f"{r['peak_stress_Pa'] * 0.001:.6g} kPa {r['mean_lift_N']:.6g} N"
        )


if __name__ == "__main__":
    main()
