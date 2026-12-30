"""Tie three overlapping, independently checked comparisons to the same five releases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools.repair_feedback import changes, match_motion

LABELS = {
    "initial": "Original hollow wing",
    "automatic": "Automatic supports",
    "repair": "Whole posts",
    "six": "Six forward cells",
    "filled": "Six cells with trapped air",
}


def combine(first, second, filled, dry):
    """Require common sources, mass budgets and exact intermediate trajectories."""
    for k in ("common", "seed_binary_sha256", "gap_target"):
        if first[k] != second[k]:
            raise ValueError(f"the repair comparisons differ in {k}")
    if any(
        first[t][k] != second[t][k] for t in ("runs", "traces") for k in ("initial", "automatic")
    ):
        raise ValueError("the two references must be identical")
    for k in ("runs", "traces"):
        if second[k]["repair"] != filled[k]["dry"]:
            raise ValueError("the air-filled pair uses a different dry trajectory")
    if (
        first["cut_binary_sha256"] == second["cut_binary_sha256"]
        or filled["common"]["design_sha256"] != second["cut_binary_sha256"]
        or filled["dry_source_sha256"] != second["common"]["source_sha256"]
        or any(
            filled["common"][key] != second["common"][key]
            for key in ("astra_sha256", "lattice_dt_s")
        )
    ):
        raise ValueError("inconsistent geometry, fluid library or structural source")
    cuts = {}
    for key, data in (("repair", first), ("six", second)):
        name = data["cut_binary_sha256"]
        options = [dry, *dry.get("layer_options", {}).values()]
        found = [d for d in options if d["cut_binary_sha256"] == name]
        if len(found) != 1:
            raise ValueError("expected one dry geometry record")
        trial = {
            k: v
            for k, v in found[0].items()
            if k not in ("motion", "layer_options", "pressure_sweep")
        }
        if match_motion(dry, trial) != data["dry"] or trial["change"] != data["change"]:
            raise ValueError("dry result disagrees with the held design")
        cuts[key] = {
            k: data[k] for k in ("cut_binary_sha256", "gap_met", "change", "changes", "differences")
        }
    shared = {
        k: dict(first[k], six=second[k]["repair"], filled=filled[k]["filled"])
        for k in ("runs", "traces")
    }
    rows = shared["runs"]
    filled_row = rows["filled"]
    if (
        set(rows) != set(LABELS)
        or len({r["history_sha256"] for r in rows.values()}) != len(LABELS)
        or rows["six"]["mass_kg"] != filled_row["mass_kg"]
        or rows["six"]["cell_count"] != filled_row["cell_count"]
        or set(filled_row["chambers"]) != set(filled["trapped"]) | {"front", "aft"}
        or not filled["trapped"]
    ):
        raise ValueError("expected distinct releases and one air-filled twin")
    for key, row in rows.items():
        t = shared["traces"][key]
        peak = row["peak"]
        i = int(np.argmax(t["cell_stress_Pa"]))
        if (
            row["steps"] != peak["accepted_steps"]
            or row["steps"] != rows["initial"]["steps"]
            or t["step"][i] != peak["stress_step"]
            or t["cell_stress_Pa"][i] != peak["peak_stress_Pa"]
            or np.max(np.abs(t["tip_z_m"])) != row["peak_tip_m"]
            or min(t["min_separation_ratio"]) != row["min_separation"]
            or row["max_ratio"] > 1
            or (key in ("repair", "six") and row["mass_kg"] > rows["automatic"]["mass_kg"])
        ):
            raise ValueError(f"invalid physical history, mass budget or peak in {key}")
    return dict(
        **shared,
        common=first["common"],
        seed_binary_sha256=first["seed_binary_sha256"],
        gap_target=first["gap_target"],
        cuts=cuts,
        gas={
            k: filled[k]
            for k in ("settings", "trapped", "pilots", "filled_source_sha256", "differences")
        },
        comparisons={
            name: {
                ref: changes(rows[name], rows[ref])
                for ref in ("initial", "automatic", "six")
                if name != ref
            }
            for name in ("automatic", "repair", "six", "filled")
        },
    )


def table(data):
    lines = [
        "| Layout | Mass (g) | Peak stress (kPa) | Time (ms) | Cell | Peak tip (mm) | Least spacing ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, name in LABELS.items():
        d = data["runs"][k]
        p = d["peak"]
        lines.append(
            f"| {name} | {1e3 * d['mass_kg']:.6f} | {1e-3 * p['peak_stress_Pa']:.3f} | "
            f"{1e3 * d['peak_stress_s']:.3f} | {p['stress_cell_id']} | "
            f"{1e3 * d['peak_tip_m']:.4f} | {d['min_separation']:.6f} |"
        )
    return "\n".join(lines)


def plot(data, dest):
    from tools import figures as f

    f.style()
    fig, ax = f.plt.subplots(2, 2, figsize=(12.4, 8.5))
    fig.subplots_adjust(left=0.093, right=0.953, bottom=0.106, top=0.765, hspace=0.59, wspace=0.28)
    f._heading(
        fig,
        "Where does a lighter wing carry the load?",
        "Two pressurized chambers and an exterior gust   /   80 ms of coupled motion   /   stress at all integration points",
    )
    colors = dict(zip(LABELS, ("#697e99", f.RED, f.GOLD, f.BLUE, f.TEAL)))
    for k, name in LABELS.items():
        r, t = data["runs"][k], data["traces"][k]
        time = 1000 * np.asarray(t["time_s"])
        args = dict(color=colors[k], label=name, linewidth=1.6, ls="--" if k == "repair" else "-")
        ax[0, 0].plot(time, np.asarray(t["cell_stress_Pa"]) / 1000, **args)
        ax[0, 0].plot(
            1000 * r["peak_stress_s"], r["peak"]["peak_stress_Pa"] / 1000, "o", c=colors[k], ms=5
        )
        ax[0, 1].plot(time, 1000 * np.asarray(t["tip_z_m"]), **args)
        if k in ("six", "filled"):
            for label, ls in (("front", "-"), ("aft", "--")):
                ax[1, 0].plot(
                    time,
                    np.asarray(t[label + "_mean_Pa"]) / 1000,
                    label=f"{label} · {('trapped' if k == 'filled' else 'empty')}",
                    color=colors[k],
                    ls=ls,
                    lw=1.5,
                )
    t = data["traces"]["filled"]
    for name in data["gas"]["trapped"]:
        ax[1, 1].plot(1e3 * np.asarray(t["time_s"]), t[name + "_mean_Pa"], label=name)
    for a, title, ylabel, end in zip(
        ax.ravel(),
        (
            "First stress peak",
            "Vertical motion at the tip",
            "Viscous chamber pressures",
            "Pressure in each extra air space",
        ),
        (
            "Peak von Mises stress (kPa)",
            "Displacement (mm)",
            "Mean gauge pressure (kPa)",
            "Mean gauge pressure (Pa)",
        ),
        (16, 80, 16, 80),
    ):
        a.set_title(title, loc="left")
        a.set(xlabel="Time (ms)", ylabel=ylabel, xlim=(0, end))
        a.axhline(0, color="#738996", lw=0.65)
    ax[1, 0].legend(fontsize=7.9, ncol=2, loc="best")
    ax[1, 1].legend(fontsize=8.2, ncol=2, loc="best")
    handles, _ = ax[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        list(LABELS.values()),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.878),
        ncol=5,
        fontsize=9.4,
        columnspacing=1.55,
    )
    fig.text(
        0.065,
        0.024,
        "Only the last layout contains air in all five extra spaces. Markers show peaks found before thinning the traces.",
        fontsize=9,
        color="#496579",
    )
    f._save(fig, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--pairs", type=Path, nargs=3, metavar=("POSTS", "SIX", "AIR"))
    choice.add_argument("--study", type=Path)
    p.add_argument("--dry", type=Path, default=Path("docs/studies/sealed-repair.json"))
    p.add_argument("--out", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    if a.pairs:
        if not a.out or a.out.exists():
            p.error("provide a new output path for the combined record")
        data = combine(*(json.loads(path.read_text()) for path in (*a.pairs, a.dry)))
        data["dry_sha256"] = sha256(a.dry)
        data["pair_sha256"] = [sha256(path) for path in a.pairs]
        save_json(a.out, data)
    else:
        data = json.loads(a.study.read_text())
        if a.out or data["dry_sha256"] != sha256(a.dry):
            p.error("use a matching dry archive and no --out to replot")
    print(table(data))
    if a.plot:
        plot(data, a.plot)


if __name__ == "__main__":
    main()
