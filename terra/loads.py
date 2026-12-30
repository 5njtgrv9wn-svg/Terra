"""Locate load paths from physical cell energy on an existing solution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _volume_share(density, volume, target):
    """Smallest fraction of volume carrying target of the integrated energy.

    Assume uniform density in each cell. The last cell is partially counted,
    making the result invariant to a cell split at constant energy density.
    """
    order = np.argsort(-density)
    energy = density[order] * volume[order]
    if energy.sum() <= 0:
        return None
    cumulative = np.r_[0.0, np.cumsum(energy)]
    j = np.searchsorted(cumulative, target * cumulative[-1]) - 1
    alpha = (target * cumulative[-1] - cumulative[j]) / energy[j]
    return float((volume[order[:j]].sum() + alpha * volume[order[j]]) / volume.sum())


def _coverage(path, cfg, data, selected):
    """Fraction of full static work represented by the retained normal modes."""
    from .layup import clamped_wing
    from .mesh import compact_mesh
    from .wing import WingCase

    if cfg["kind"] != "wing" or cfg.get("mount") or not cfg["modes"]:
        raise ValueError("modal coverage requires a clamped, reduced wing")
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    mesh = compact_mesh(c.structural_geometry, data["node_ids"], data["cell_ids"])
    if not np.array_equal(mesh.points, data["points"]) or not np.array_equal(
        mesh.cells, data["cells"]
    ):
        raise ValueError("wing mesh mismatch")
    solid = clamped_wing(c, mesh)
    with np.load(path / "modes.npz", allow_pickle=False) as modes:
        prefix = "ritz_" if c.enrich else ""
        freq, phi = modes[prefix + "frequency"], modes[prefix + "shapes"]
    w2 = (2 * np.pi * freq) ** 2
    # Only the static stiffness enters this ratio. The effective-mass modes
    # are stiffness-orthogonal with diagonal omega^2 in this normalization.
    energies = []
    for step, f in zip(data["step"][selected], data["force"][selected]):
        work = (f * solid.static(f)).sum()
        reduced = np.einsum("ij,kij->k", f, phi) ** 2 / w2
        if work > 0:
            energies.append((int(step), float(work), float(reduced.sum())))
    if not energies:
        return None
    steps, full, kept = map(np.asarray, zip(*energies))
    ratio = kept / full
    valid = full > full.max() * 1.0e-8
    i = np.flatnonzero(valid)[np.argmin(ratio[valid])]
    return dict(
        modes=len(freq),
        aggregate_work_fraction=kept.sum() / full.sum(),
        minimum_fraction=ratio[i],
        minimum_at_step=int(steps[i]),
        nonnegligible_snapshots=int(valid.sum()),
        note="Static compliance projection, omitting tiny loads from the minimum. "
        "Check time response, local stresses and additional modes separately.",
    )


def _design_fields(path, data):
    """Load independent static responses of the compact full-material design."""
    if "energy_density_by_case" in data:
        return data["volume"], data["energy_density_by_case"], data["peak_von_mises_by_case"]
    # Older files only include stress for the maximum-compliance case. A
    # different case may have the worst local stress. Reanalyse them all.
    from .solid_archive import archive_solid, nodal_loads

    meta = json.loads((path / "metadata.json").read_text())
    solid = archive_solid(data, old_metadata=meta)
    loads = nodal_loads(data["loads"], solid)
    energy = np.empty((len(loads), len(solid.cells)))
    stress = np.empty_like(energy)
    for i, f in enumerate(loads):
        state = solid.fields(solid.static(f))
        energy[i], stress[i] = state.energy_density, state.peak_von_mises
    return solid.volumes, energy, stress


def _summarize(data, material, volume, energy, stress, weights, steps=None):
    cells, points = data["cells"], data["points"]
    original = data.get("cell_ids", np.arange(len(cells)))
    protected = data.get("protected")
    if (
        not len(cells)
        or not len(weights)
        or energy.shape != (len(weights), len(cells))
        or stress.shape != energy.shape
        or volume.shape != (len(cells),)
        or material.shape != volume.shape
        or original.shape != volume.shape
        or not np.isfinite(volume).all()
        or (volume <= 0).any()
        or not np.isfinite(energy).all()
        or (energy < 0).any()
        or not np.isfinite(stress).all()
        or (stress < 0).any()
    ):
        raise ValueError("invalid stored cell volumes, IDs or elastic fields")
    mean = weights @ energy
    total = mean @ volume
    aggregate = {}
    for key in np.unique(material):
        keep = material == key
        value = mean[keep] @ volume[keep]
        aggregate[str(key)] = dict(
            volume_m3=volume[keep].sum(),
            mean_elastic_J=value,
            energy_fraction=value / total if total > 0 else None,
        )

    def locate(j):
        peak = int(stress[:, j].argmax())
        item = dict(
            cell=int(j),
            original_cell=int(original[j]),
            material=str(material[j]),
            center_m=points[cells[j]].mean(axis=0),
            mean_density_J_m3=mean[j],
            mean_energy_J=mean[j] * volume[j],
            peak_von_mises_Pa=stress[peak, j],
        )
        if steps is None:
            item["stress_peak_case_zero_based"] = peak
        else:
            item["stress_peak_step"] = int(steps[peak])
        if protected is not None:
            item["protected"] = bool(protected[j])
        return item

    result = dict(
        mean_elastic_J=total,
        mean_energy_by_material=aggregate,
        volume_for_half_energy=_volume_share(mean, volume, 0.5),
        volume_for_90pct_energy=_volume_share(mean, volume, 0.9),
        highest_mean_density=locate(mean.argmax()) if total > 0 else None,
        highest_average_energy=locate((mean * volume).argmax()) if total > 0 else None,
        highest_stress=locate(stress.max(axis=0).argmax()) if stress.max() > 0 else None,
    )
    if steps is None:
        result.update(
            load_cases_zero_based=np.arange(len(weights)),
            case_elastic_J=energy @ volume,
            note="Compact full-material solid. Equal weights on independent static responses "
            "to the final sampled loads. Reference volumes.",
        )
    else:
        result.update(
            snapshot_steps=steps,
            note="Reference volumes. Trapezoidal time average across saved states only.",
        )
    result["note"] += " Low energy under these cases alone is insufficient for cell removal."
    return result


def load_path(folder, first_step=0, modes=False, *, all_steps=False):
    path = Path(folder)
    cfg = json.loads((path / "case.json").read_text())
    design = cfg["kind"] in ("bracket", "solid-design", "sleeve-design", "wing-design")
    if json.loads((path / "status.json").read_text())["status"] != "complete" or (
        not design
        and cfg["kind"] not in ("solid", "tube", "wing", "sandwich", "crossflow", "hydrofoil")
    ):
        raise ValueError("use a completed design, static or moving solid case")
    if all_steps:
        if not cfg.get("track_extrema") or cfg["kind"] != "wing":
            raise ValueError("--all-steps requires a wing run with track_extrema enabled")
        if first_step or modes:
            raise ValueError(
                "the cell envelope covers the whole run. Omit --first-step and --modes"
            )
        from .envelope import load_envelope

        summary = json.loads((path / "summary.json").read_text())["envelope"]
        with np.load(path / "fields.npz", allow_pickle=False) as data:
            a = load_envelope(path, data, summary)
            result = _summarize(
                data,
                data["material_ids"],
                data["volume"],
                a["mean_density_J_m3"][None, :],
                a["max_stress_Pa"][None, :],
                np.ones(1),
                np.array([0]),
            )
        result.pop("snapshot_steps")
        result.update(
            first_step=summary["first_step"],
            last_step=summary["last_step"],
            accepted_steps=summary["accepted_steps"],
            note="All accepted endpoints in this segment. Trapezoidal time mean of elastic "
            "energy per reference volume. Each peak has its own step and integration point. "
            "Low energy alone is insufficient for cell removal.",
        )
        for key in ["highest_stress", "highest_mean_density", "highest_average_energy"]:
            if result[key] is not None:
                j = result[key]["cell"]
                result[key].update(
                    stress_peak_step=int(a["step_at_max"][j]),
                    stress_peak_gauss=int(a["gauss_at_max"][j]),
                )
        return result
    if design:
        if first_step or modes:
            raise ValueError("design loads are independent cases. Omit --first-step and --modes")
        with np.load(path / "binary.npz", allow_pickle=False) as data:
            volume, energy, stress = _design_fields(path, data)
            weights = np.ones(len(energy)) / len(energy)
            return _summarize(data, data["material_ids"], volume, energy, stress, weights)
    if cfg["kind"] == "wing" and cfg.get("mount") and cfg["modes"] == 0:
        raise ValueError("rigid apparatus has no elastic stress or energy distribution")
    if first_step < 0:
        raise ValueError("first_step must be nonnegative")
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        saved = data["step"]
        if saved.ndim != 1 or not np.isfinite(saved).all() or (saved[1:] <= saved[:-1]).any():
            raise ValueError("snapshots must be ordered")
        selected = saved >= first_step
        steps = saved[selected]
        if not len(steps):
            raise ValueError("window contains no stored snapshots")
        if len(steps) == 1:
            weights = np.ones(1)
        else:
            interval = np.diff(steps)
            weights = 0.5 * (np.r_[0.0, interval] + np.r_[interval, 0.0]) / (steps[-1] - steps[0])
        volume = data["volume"]
        if cfg["kind"] == "hydrofoil" and "material_ids" not in data:
            meta = json.loads((path / "metadata.json").read_text())
            material = np.full(len(volume), meta["material"]["id"])
        else:
            material = data["material_ids"]
        result = _summarize(
            data,
            material,
            volume,
            data["energy_density"][selected],
            data["peak_von_mises"][selected],
            weights,
            steps,
        )
        if modes:
            result["static_coverage"] = _coverage(path, cfg, data, selected)
    return result
