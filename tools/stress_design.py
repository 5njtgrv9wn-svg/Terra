"""Optimize a clamped physical wing cut using frozen surface loads."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from terra.mesh import chord_stations
from terra.output import save_json, sha256
from terra.panel_audit import _case, audit
from terra.stress_design import StressControls, run_design
from terra.wing import WingCase
from terra.wing_clearance import retained

DEFAULT = Path(__file__).resolve().parents[1] / "cases/wing-stress.json"


def evidence(source, seed, out, controls, checks=()):
    """Read a completed search. Repeat both endpoint analyses by sparse LU."""
    case, _ = _case(out, "wing-design")
    cfg, _ = _case(source, "wing")
    c = WingCase(**cfg)
    meta = json.loads((out / "metadata.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    if (
        meta["case"] != cfg
        or meta["load_sha256"] != sha256(source / "fields.npz")
        or meta["seed_binary_sha256"] != sha256(seed / "binary.npz")
        or meta["seed_sha256"] != sha256(seed / "evolution.npz")
        or case["stress_search"] != dict(asdict(controls), steps=list(controls.steps))
        or len(checks) != len(summary["checks"])
    ):
        raise ValueError("search inputs disagree with existing design")
    fit = meta["harmonic_fit"]
    if "load_sha256" in fit and fit["load_sha256"] != sha256(source / "harmonic-load.npz"):
        raise ValueError("harmonic load archive changed")
    for folder, row in zip(checks, summary["checks"]):
        _case(folder, "wing")
        if row["fields_sha256"] != sha256(folder / "fields.npz") or row["case_sha256"] != sha256(
            folder / "case.json"
        ):
            raise ValueError("supply the original check histories in order")

    # Store complete cut geometry as the protected set plus original active IDs.
    protected = retained(c.shape, case.get("spars", ()), case.get("ribs", ()))
    with np.load(out / "evolution.npz", allow_pickle=False) as data:
        fixed = data["protected"]
        extra = np.flatnonzero(fixed & ~protected)
        if not fixed[protected].all() or fixed.sum() != meta["protected_cells"]:
            raise ValueError("lost protected material")
        history = data["density"][1:]
        if not np.isin(history, [0, 1]).all() or len(history) != summary["moves"] + 1:
            raise ValueError("expected binary physical history")

    endpoints = {}
    for name, path, index in (("seed", seed, 0), ("cut", out, -1)):
        result = audit(source, path, pressure_Pa=640)
        points = result["snapshots"]
        stress = np.array([r["static"]["peak_stress"]["von_mises_Pa"] for r in points])
        info = summary["all_snapshots"][index]
        if (
            [r["step"] for r in points] != meta["steps"]
            or not np.isclose(stress.max(), info["peak_stress_Pa"], rtol=1e-6)
            or not np.isclose(
                result["static"]["minimum"]["ratio"], info["min_separation_ratio"], rtol=1e-6
            )
        ):
            raise ValueError("sparse static screen disagrees with search")
        mask = history[index].astype(bool)
        with np.load(path / "binary.npz", allow_pickle=False) as data:
            if not mask[fixed].all() or not np.array_equal(data["cell_ids"], np.flatnonzero(mask)):
                raise ValueError("design history disagrees with exported cell IDs")
            if name == "cut":
                banded = data["peak_von_mises_by_case"].max(axis=1)
                if not np.allclose(stress, banded, atol=1e-5, rtol=1e-6):
                    raise ValueError("sparse replay disagrees with archived frame stresses")
        endpoints[name] = dict(
            binary_sha256=result["design_binary_sha256"],
            active_cell_ids=np.flatnonzero(mask & ~fixed),
            static=result["static"],
            uniform=result["uniform"],
            peak_by_frame_Pa=stress,
        )
    return dict(
        method="physical exchanges, linear full-space statics, frozen accepted loads",
        wing=cfg,
        source_fields_sha256=meta["load_sha256"],
        seed_evolution_sha256=meta["seed_sha256"],
        case=case,
        dt_s=c.dt,
        steps=meta["steps"],
        harmonic_fit=fit,
        protected_cells=meta["protected_cells"],
        extra_protected_cell_ids=extra,
        summary=summary,
        sparse_replay=endpoints,
        cut_max_sparse_banded_difference_Pa=np.max(
            abs(endpoints["cut"]["peak_by_frame_Pa"] - banded)
        ),
    )


def plot(report, path):
    """Draw a real core layer and the sparse static replay from the portable report."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    c, case = WingCase(**report["wing"]), report["case"]
    nc, ns, nt = c.shape
    layer = (nt - 1) // 2
    fixed = retained(c.shape, case.get("spars", ()), case.get("ribs", ()))
    fixed[report["extra_protected_cell_ids"]] = True
    ends = report["sparse_replay"]
    colors = ["#f0f4f7", "#233d58", "#8babc5", "#ce543b", "#00816c"]
    labels = ["Void", "Protected", "Retained core", "Removed", "Regrown"]
    fig = plt.figure(figsize=(11.5, 7.2))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.98,
        top=0.856,
        bottom=0.10,
        hspace=0.53,
        wspace=0.10,
        height_ratios=[1, 1.10],
    )
    fig.text(
        0.085,
        0.956,
        f"Core supports at fixed mass   ·   section through layer {layer}",
        fontsize=16,
        weight="bold",
        color=colors[1],
    )
    patches = [Patch(facecolor=k, label=v) for k, v in zip(colors, labels)]
    fig.legend(
        handles=patches,
        ncol=5,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.945),
        handlelength=1.4,
        columnspacing=1.3,
    )
    for idx, (name, title) in enumerate((("seed", "Before"), ("cut", "After"))):
        other = "cut" if idx == 0 else "seed"
        ids = np.asarray(ends[name]["active_cell_ids"], dtype=int)
        cells = fixed.astype(int)
        cells[ids] = 2
        cells[np.setdiff1d(ids, ends[other]["active_cell_ids"])] = 3 + idx
        ax = fig.add_subplot(grid[0, idx])
        ax.pcolormesh(
            np.linspace(0, 1, ns + 1),
            chord_stations(nc, cosine=c.cosine),
            cells.reshape(c.shape)[:, :, layer],
            cmap=ListedColormap(colors),
            vmin=0,
            vmax=4,
            linewidth=0.35,
            edgecolors="white",
        )
        ax.set(xlim=(0, 1), ylim=(1, 0), xlabel="Span fraction from root")
        if idx == 0:
            ax.set_ylabel("Chord fraction from nose")
        else:
            ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=colors[1])
        ax.spines[:].set_visible(False)

    ax = fig.add_subplot(grid[1, :])
    ax.set_title(
        "Peak von Mises stress under each frozen load",
        loc="left",
        fontsize=14,
        weight="bold",
        color=colors[1],
        pad=11,
    )
    times = np.array(report["steps"]) * report["dt_s"] * 1000
    if c.ramp_steps:
        ax.axvspan(0, c.ramp_steps * report["dt_s"] * 1000, color="#f5eada", label="Inlet ramp")
    for idx, (key, label) in enumerate((("seed", "Before"), ("cut", "After"))):
        y = np.array(ends[key]["peak_by_frame_Pa"]) * 1e-3
        ax.plot(
            times,
            y,
            "o-",
            color=colors[idx + 3],
            lw=1.6,
            ms=3,
            label=f"{label}   {y.max():.2f} kPa peak",
        )
    target = case["stress_search"]["target_Pa"] / 1000
    if target:
        ax.axhline(target, lw=1.2, ls="--", color=colors[1], label=f"Target   {target:g} kPa")
    ax.set(
        xlim=(0, times[-1]),
        ylim=(0, None),
        xlabel="Time of applied snapshot (ms)",
        ylabel="Static stress (kPa)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e0e6eb")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=1, edgecolor="none")
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="completed wing run")
    p.add_argument("--seed", type=Path, required=True, help="completed physical wing-design")
    p.add_argument(
        "--check", type=Path, action="append", default=[], help="additional matched wing run"
    )
    p.add_argument("--case", type=Path, default=DEFAULT, help="stress search controls")
    p.add_argument("--out", type=Path, required=True, help="new design directory")
    p.add_argument("--existing", action="store_true", help="audit a completed design in --out")
    p.add_argument("--report", type=Path, help="verify using sparse solves and export JSON")
    p.add_argument("--figure", type=Path, help="plot verified static stresses and a core layer")
    args = p.parse_args(argv)
    try:
        cfg = json.loads(args.case.read_text())
        if cfg.pop("kind") != "wing-stress":
            raise ValueError("expected a wing-stress case")
        control = StressControls(**cfg)
        if not args.existing:
            result = run_design(args.source, args.seed, args.out, control, checks=args.check)
        if args.existing or args.report or args.figure:
            report = evidence(args.source, args.seed, args.out, control, args.check)
            result = report["summary"]
            if args.report:
                save_json(args.report, report)
            if args.figure:
                plot(report, args.figure)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error(str(exc))
    start, end = result["all_snapshots"][0], result["all_snapshots"][-1]
    print(f"{result['moves']} exchanges, {result['binary_mass_kg'] * 1000:.6g} g")
    print(
        f"Static peak {start['peak_stress_Pa'] / 1000:.3f} → {end['peak_stress_Pa'] / 1000:.3f} kPa"
    )
    print(f"Use --design {args.out} for the coupled replay.")


if __name__ == "__main__":
    main()
