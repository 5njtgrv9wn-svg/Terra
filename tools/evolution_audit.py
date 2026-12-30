"""Check a multi-cycle wing redesign against its full-density initial state.

python tools/evolution_audit.py runs/growth --source runs/gust --out runs/audit
The optional --plot flag adds a load path, cutout map and matched tip history.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from terra import pockets
from terra.budget import Budget
from terra.layup import clamped_wing, physical_density
from terra.mesh import chord_stations, skin
from terra.output import save_json, sha256
from terra.wing import WingCase
from terra.wing_clearance import retained


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def _topology(shape, ids, volume):
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) != len(np.unique(ids))
        or np.any(ids < 0)
        or np.any(ids >= np.prod(shape))
    ):
        raise ValueError("invalid physical cell IDs")
    active = np.zeros(shape, dtype=bool)
    active.ravel()[ids] = True
    if not active.ravel()[skin(shape)].all():
        raise ValueError("a protected surface cell is absent")
    count = label(active)[1]
    if count != 1:
        raise ValueError("disconnected solid")
    pockets, n = label(~active)
    sizes = np.bincount(pockets.ravel(), weights=volume)
    return active, dict(
        isolated_cavities=n,
        void_volumes_m3=np.sort(sizes[1:])[::-1],
        binary_cells=len(ids),
        volume_fraction=float(volume[active.ravel()].sum() / volume.sum()),
    )


def _check(folder, key, path):
    if read(folder, "metadata").get(key) != sha256(path):
        raise ValueError(f"{key} does not match the prior output in {folder.name}")


def _peak_cases(c, full, folder, first, regular):
    """Rebuild the event at its own step on each physical design."""
    from terra.design import saved_wing_loads
    from terra.peak_load import augment

    batch = saved_wing_loads(c, full, folder, first)
    if not np.array_equal(batch[3], regular):
        raise ValueError("regular snapshot clocks changed between cycles")
    return augment(c, full, folder, batch, True)


def audit(growth, source=None):
    growth = Path(growth)
    source = Path(source) if source else growth / "flow-000"
    recipe = read(growth, "case")
    if recipe["kind"] != "wing-evolution" or read(growth, "status")["status"] != "complete":
        raise ValueError("need a completed wing-evolution run")
    wing = recipe["wing"]
    meta = read(growth, "metadata")
    steps = meta["steps"]
    shape = tuple(wing["shape"])
    c = WingCase(**{k: v for k, v in wing.items() if k != "kind"})
    void, walls = pockets.masks(c)
    design_cfg = recipe["design"]
    protected = retained(shape, design_cfg.get("spars", ()), design_cfg.get("ribs", ())) | walls
    if read(source, "case") != wing or read(source, "status")["status"] != "complete":
        raise ValueError("need the initial unmodified simulation")
    _check(growth, "initial_fields_sha256", source / "fields.npz")
    with np.load(source / "fields.npz") as data:
        full = c.structural_geometry
        p, cells = full.points, full.cells
        envelope = clamped_wing(c, full)
        volume = envelope.volumes
        density = physical_density(envelope)
        mass = volume * density
        del envelope
        initial_volume = float(volume[~void].sum())
        initial_mass = float(mass[~void].sum())
        controls = design_cfg["design"]
        budget = Budget.from_cells(
            volume,
            density,
            void,
            controls.get("volume_fraction"),
            controls.get("mass_fraction"),
            controls.get("mass_limit_kg"),
        )
        budget.verify_record(protected, meta.get("mass_budget"))
        if not np.allclose(
            [meta["initial_mass_kg"], read(source, "metadata")["structural_mass_kg"]],
            initial_mass,
            rtol=1e-10,
            atol=0,
        ):
            raise ValueError("inconsistent mass for the initial physical solid")
        keep = np.isin(data["step"], steps)
        if not (
            np.array_equal(data["cell_ids"], np.flatnonzero(~void))
            and np.array_equal(data["points"], p[data["node_ids"]])
            and np.array_equal(data["node_ids"][data["cells"]], cells[~void])
            and np.allclose(data["volume"], volume[~void], rtol=1e-12, atol=0)
            and np.array_equal(data["step"][keep], steps)
        ):
            raise ValueError("reference IDs or load samples differ")
        energy = np.zeros(len(volume))
        energy[~void] = data["energy_density"][keep].mean(axis=0) * volume[~void]
        if not np.isfinite(energy).all() or energy.sum() <= 0:
            raise ValueError("no finite positive strain energy")
    include = design_cfg.get("include_global_peak", False)
    if include:
        first = design_cfg.get("first_step", c.steps // 2 + 1)
        loads, static, event = _peak_cases(c, full, source, first, steps)
        if (
            event != meta["initial_global_peak"]
            or not np.array_equal(static, meta["initial_static_steps"])
            or len(static) != meta["load_case_count"]
        ):
            raise ValueError("inconsistent initial peak loads")
        if event["added"]:
            with np.load(source / "envelope.npz", allow_pickle=False) as env:
                energy[~void] = (
                    len(steps) * energy[~void] + env["critical_energy_density"] * volume[~void]
                ) / len(static)
    old = ~void.reshape(shape)
    previous = source
    summaries = read(growth, "summary")["history"]
    states, changes = [], []
    for j in range(1, recipe["cycles"] + 1):
        design, g = growth / f"design-{j:03d}", growth / f"flow-{j:03d}"
        if any(read(f, "status")["status"] != "complete" for f in (design, g)):
            raise ValueError("cycle incomplete")
        if read(g, "case") != wing or read(design, "case") != recipe["design"]:
            raise ValueError("inconsistent cycle configuration")
        _check(design, "load_sha256", previous / "fields.npz")
        if j > 1:
            _check(design, "seed_sha256", growth / f"design-{j - 1:03d}" / "evolution.npz")
        _check(g, "design_sha256", design / "binary.npz")
        with np.load(g / "fields.npz") as fields, np.load(design / "binary.npz") as binary:
            nodes = fields["node_ids"]
            ids = fields["cell_ids"]
            if not (
                np.array_equal(ids, binary["cell_ids"])
                and np.array_equal(p[nodes], fields["points"])
                and np.array_equal(cells[ids], nodes[fields["cells"]])
            ):
                raise ValueError("the replay used a different physical mesh")
            active, record = _topology(shape, ids, volume)
            pockets.validate_cut(c, ids)
            if not active.ravel()[protected].all():
                raise ValueError("the replay lost a mandatory wall or web")
        new = np.flatnonzero(active & ~old)
        gone = np.flatnonzero(old & ~active)
        row = summaries[j - 1]
        if include:
            config = read(design, "metadata")
            if (
                event != config["global_peak"]
                or config["snapshot_steps"] != steps
                or not np.array_equal(static, config["steps"])
                or row["sampled_loads"] != len(static)
                or row["prior_peak_step"] != event["step"]
                or row["prior_peak_added"] != event["added"]
            ):
                raise ValueError("inconsistent peak load set")
            with (
                np.load(design / "evolution.npz", allow_pickle=False) as batch,
                np.load(design / "binary.npz", allow_pickle=False) as cut,
            ):
                if not np.array_equal(batch["final_loads"], loads) or not np.array_equal(
                    cut["loads"], loads[:, nodes]
                ):
                    raise ValueError("static loads do not match the previous dynamic history")
            record.update(design_steps=static, global_peak=event)
            loads, static, event = _peak_cases(c, full, g, first, steps)
            if (
                row["updated_loads"] != len(static)
                or row["updated_peak_step"] != event["step"]
                or row["updated_peak_added"] != event["added"]
            ):
                raise ValueError("inconsistent updated global peak")
            record.update(updated_steps=static, updated_peak=event)
        if (
            len(gone) != row["removed"]
            or len(new) != row["regrown"]
            or abs(record["volume_fraction"] - row["volume_fraction"]) > 1e-10
        ):
            raise ValueError("unexpected mesh changes")
        gr = read(g, "metadata")
        actual_mass = float(mass[ids].sum())
        if budget.is_mass:
            budget.verify_record(protected, read(design, "metadata").get("mass_budget"))
            record["mass_fraction"] = actual_mass / initial_mass
            if not budget.within(ids) or not np.isclose(
                record["mass_fraction"], row.get("mass_fraction", np.nan), rtol=1e-10, atol=0
            ):
                raise ValueError("physical design exceeds or disagrees with dry mass budget")
        elif record["volume_fraction"] > budget.fraction + 1e-10:
            raise ValueError("physical design exceeds envelope volume budget")
        if not np.allclose(
            [gr["structural_mass_kg"], row["mass_kg"], row["removed_kg"], row["regrown_kg"]],
            [actual_mass, actual_mass, mass[gone].sum(), mass[new].sum()],
            rtol=1e-10,
            atol=0,
        ):
            raise ValueError("mass change disagrees with the physical cell IDs")
        record.update(
            cycle=j,
            volume_m3=float(volume[ids].sum()),
            fraction_of_initial_solid_volume=float(volume[ids].sum() / initial_volume),
            mass_saving_fraction=1.0 - actual_mass / initial_mass,
            baseline_energy_fraction_removed=float(energy[~active.ravel()].sum() / energy.sum()),
            mass_kg=gr["structural_mass_kg"],
            first_dry_Hz=gr["dry_clamped_first_Hz"],
            peak_tip_m=row["peak_tip_m"],
            same_history_as_prior=sha256(g / "history.csv") == sha256(previous / "history.csv"),
            removed_ids=gone,
            regrown_ids=new,
            compliance_ratio_to_full_at_new_loads=row["new_under_updated_loads_J"]
            / row["full_under_updated_loads_J"],
        )
        changes.append(record)
        states.append(active)
        previous, old = g, active
    report = dict(
        sampled_steps=steps,
        include_global_peak=include,
        protected_cells=int(skin(shape).sum()),
        reserved_cells=int(protected.sum()),
        pocket_cells=int(void.sum()),
        cells=int(np.prod(shape)),
        initial_mean_energy_J=energy.sum(),
        envelope_volume_m3=float(volume.sum()),
        **(budget.mass_record(protected) if budget.is_mass else {"volume_cap_m3": budget.limit}),
        initial_solid_volume_m3=initial_volume,
        initial_solid_fraction=float(initial_volume / volume.sum()),
        initial_mass_kg=meta["initial_mass_kg"],
        initial_dry_Hz=read(source, "metadata")["dry_clamped_first_Hz"],
        initial_peak_tip_m=meta["initial_tip_m"],
        cycles=changes,
        interpretation="Equal weights on saved full-density states used in design. Cell IDs are zero-based. Void components use face connectivity.",
    )
    return report, dict(
        source=source,
        final=previous,
        wing=wing,
        states=states,
        energy=energy.reshape(shape),
        volume=volume.reshape(shape),
        initial_volume=(volume * ~void).reshape(shape),
    )


def plot(report, data, path):
    if __package__:
        from tools import figures as f
    else:
        import figures as f
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.ticker import PercentFormatter

    f.style()
    fig = plt.figure(figsize=(11.6, 8.5))
    wing = data["wing"]
    nx, ny, nz = wing["shape"]
    edges = chord_stations(nx, cosine=wing.get("cosine", 1.0))
    span = np.linspace(0, 1, ny + 1)
    last = report["cycles"][-1]
    f._heading(
        fig,
        "What changed inside the wing?",
        f"All {report['protected_cells']} skin cells retained    /    {len(report['sampled_steps'])} regular snapshots"
        + (" and global peak" if report.get("include_global_peak") else "")
        + f"    /    {len(data['states'])} coupled redesigns",
    )
    e = data["energy"].sum(axis=2) / data["initial_volume"].sum(axis=2)
    active = data["states"][-1]
    count = active.sum(axis=2) / nz
    cmap = LinearSegmentedColormap.from_list("matter", ["#e1edef", "#5aa7a7", "#064d54"])
    for i, (title, field, norm, palette, unit) in enumerate(
        [
            (
                "Strain energy density before cutting",
                e,
                LogNorm(vmin=e.min(), vmax=e.max()),
                "magma",
                "Mean over thickness and saved states  (J/m³)",
            ),
            (
                "Material retained after the final cut",
                count,
                f.colors.Normalize(0.0, 1.0),
                cmap,
                "Remaining fraction through the thickness",
            ),
        ]
    ):
        x = 0.08 + i * 0.49
        a = fig.add_axes([x, 0.52, 0.383, 0.283])
        a.grid(False)
        im = a.pcolormesh(
            span,
            edges,
            field,
            cmap=palette,
            norm=norm,
            edgecolors=(1.0, 1.0, 1.0, 0.32),
            linewidth=0.38,
        )
        a.set_title(title, loc="left", fontsize=12)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], labels=["Root", "25%", "50%", "75%", "Tip"])
        a.set_yticks([0, 0.5, 1], labels=["LE", "50%", "TE"])
        a.set_ylim(1, 0)
        a.spines[["bottom", "left"]].set_visible(False)
        a.tick_params(length=0, pad=5)
        if i == 1:
            for sign, color, symbol, name in [
                (1, f.BLUE, "+", "Regrown"),
                (-1, f.RED, "x", "Removed"),
            ]:
                delta = active.astype(int) - data["states"][0]
                u, v = np.where(np.any(delta == sign, axis=2))
                if not len(u):
                    continue
                a.scatter(
                    (v + 0.5) / ny,
                    (edges[u] + edges[u + 1]) / 2,
                    s=100,
                    lw=3.9,
                    c="white",
                    marker=symbol,
                )
                a.scatter(
                    (v + 0.5) / ny,
                    (edges[u] + edges[u + 1]) / 2,
                    s=100,
                    lw=1.9,
                    c=color,
                    marker=symbol,
                    label=name,
                )
            if np.any(active != data["states"][0]):
                a.legend(
                    loc="upper center",
                    ncol=2,
                    columnspacing=1.2,
                    bbox_to_anchor=(0.5, -0.535),
                    borderaxespad=0.0,
                    handletextpad=0.12,
                    title=None,
                    fontsize=9.5,
                )
        bar = fig.add_axes([x, 0.452, 0.383, 0.015])
        cb = fig.colorbar(im, cax=bar, orientation="horizontal", label=unit)
        if i == 1:
            cb.ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        cb.outline.set_visible(False)
    a = fig.add_axes([0.08, 0.087, 0.620, 0.214])
    for j, (name, tag, col) in enumerate(
        [("source", "Full wing", f.BLUE), ("final", "Final wing", f.RED)]
    ):
        trace = f.history(data[name])
        a.plot(
            1000 * trace["time_s"],
            1000 * trace["tip_z_m"],
            c=col,
            label=tag,
            lw=1.5,
            ls="--" if j else "-",
        )
    a.set_title("Response to the same gust", loc="left", fontsize=12)
    a.margins(x=0)
    a.set(xlabel="Time  (ms)", ylabel="Tip travel  (mm)")
    a.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.773, 1.0))
    for y, caption, v in [
        (
            0.288,
            "Structural mass",
            f"{report['initial_mass_kg'] * 1e3:.2f} → {last['mass_kg'] * 1e3:.2f} g",
        ),
        (
            0.205,
            "First dry frequency",
            f"{report['initial_dry_Hz']:.1f} → {last['first_dry_Hz']:.1f} Hz",
        ),
        (
            0.122,
            "Peak tip travel",
            f"{report['initial_peak_tip_m'] * 1e3:.3f} → {last['peak_tip_m'] * 1e3:.3f} mm",
        ),
    ]:
        fig.text(0.755, y, caption, color="#496579", fontsize=10.5)
        fig.text(0.755, y - 0.036, v, weight="bold", fontsize=13.5)
    f._save(fig, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("growth", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    report, data = audit(args.growth, args.source)
    args.out.mkdir(exist_ok=False, parents=True)
    save_json(args.out / "audit.json", report)
    if args.plot:
        plot(report, data, args.out / "evolution.png")


if __name__ == "__main__":
    main()
