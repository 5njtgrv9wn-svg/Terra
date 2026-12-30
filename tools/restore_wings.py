"""Recover the two physical meshes from the archived, numbered cells.

This creates geometry-only inputs for --design. Neither the design history nor
the original forces or a completed solve can be inferred from the cell IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.mesh import compact_mesh
from terra.output import save_json, sha256
from terra.wing import WingCase
from terra.wing_clearance import retained
from terra.wing_cut import validate_topology

DEFAULT = Path(__file__).resolve().parents[1] / "docs" / "studies" / "manifold-screen.json"


def added(mask, ids):
    if not isinstance(ids, list) or not all(type(i) is int and 0 <= i < len(mask) for i in ids):
        raise ValueError("invalid original cell IDs")
    if len(set(ids)) != len(ids) or mask[ids].any():
        raise ValueError("duplicate original cell IDs")
    out = mask.copy()
    out[ids] = True
    return out


def reconstruct(record):
    case = WingCase(**record["wing"])
    settings = record["case"]
    parent = case.structural_geometry
    fixed = retained(case.shape, settings.get("spars", ()), settings.get("ribs", ()))
    fixed = added(fixed, record["extra_protected_cell_ids"])
    if fixed.sum() != record["protected_cells"]:
        raise ValueError("wrong protected cell set")
    result = []
    for name in ("seed", "cut"):
        ids = np.flatnonzero(added(fixed, record["sparse_replay"][name]["active_cell_ids"]))
        mesh = compact_mesh(parent, np.unique(parent.cells[ids]), ids)
        validate_topology(mesh.cells)
        result.append(mesh)
    seed, cut = result
    info = record["summary"]
    diff = info["binary_change_from_seed"]
    if (
        len(cut.cells) != info["binary_cells"]
        or not np.array_equal(
            np.setdiff1d(cut.cell_ids, seed.cell_ids), sorted(diff["added_cell_ids"])
        )
        or not np.array_equal(
            np.setdiff1d(seed.cell_ids, cut.cell_ids), sorted(diff["removed_cell_ids"])
        )
    ):
        raise ValueError("stored exchanges disagree with the recovered wing")
    return result


def write(folder, archive=DEFAULT):
    archive = Path(archive)
    data = json.loads(archive.read_text())
    meshes = reconstruct(data)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    first = None
    for name, source, mesh in zip(("harmonic", "stress"), ("seed", "cut"), meshes):
        dest = folder / name
        dest.mkdir()
        np.savez_compressed(
            dest / "binary.npz",
            points=mesh.points,
            cells=mesh.cells,
            node_ids=mesh.node_ids,
            cell_ids=mesh.cell_ids,
        )
        meta = dict(
            case=data["wing"],
            geometry_only=True,
            study_sha256=sha256(archive),
            original_binary_sha256=data["sparse_replay"][source]["binary_sha256"],
        )
        if first is None:
            first = sha256(dest / "binary.npz")
        else:
            meta["seed_binary_sha256"] = first
        save_json(dest / "metadata.json", meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write(args.out, args.archive)


if __name__ == "__main__":
    main()
