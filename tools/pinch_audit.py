"""Sensitivity of archived Hex8 designs to zero-width joins.

Usage follows docs/pinch.md. This is an offline diagnostic. It leaves each
saved mesh intact and does not prescribe a corrected topology.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import csgraph

from terra.harmonic_design import Excitation, from_source
from terra.mesh import boundary_faces
from terra.output import _json, sha256
from terra.solid import Solid
from terra.solid_archive import archive_solid, nodal_loads
from terra.topology import face_graph


def _edges(cells):
    """Return exterior edges with a number of incident boundary faces other than two."""
    faces = boundary_faces(cells)
    pairs = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2)
    edges, counts = np.unique(np.sort(pairs.reshape(-1, 2)), axis=0, return_counts=True)
    return edges[counts != 2]


def separate(cells, nodes):
    """Duplicate a vertex once per disconnected local face-connected fan.

    Keep every full face exactly. Only cells incident to the vertex itself
    may connect fans. An alternate route around the rest of the body does
    not put material in the missing local quadrants.
    """
    cells = np.asarray(cells)
    graph = face_graph(cells)
    if not len(cells) or cells.max() >= nodes:
        raise ValueError("invalid compact connectivity")
    if csgraph.connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("audit requires a single face-connected body")
    incident = [[] for _ in range(nodes)]
    for j, cell in enumerate(cells):
        for i in cell:
            incident[i].append(j)
    neighbours = graph.tolil().rows
    separated = np.array(cells, dtype=np.intp, copy=True)
    original = list(range(nodes))
    pairs = []
    for node, ids in enumerate(incident):
        if not ids:
            raise ValueError("unused compact node")
        rest = set(ids)
        copies = []
        while rest:
            root = min(rest)
            rest.remove(root)
            pending = [root]
            if copies:
                vertex = len(original)
                original.append(node)
            else:
                vertex = node
            copies.append(vertex)
            while pending:
                current = pending.pop()
                separated[current, cells[current] == node] = vertex
                following = rest.intersection(neighbours[current])
                rest.difference_update(following)
                pending.extend(following)
        pairs.extend(combinations(copies, 2))
    original = np.asarray(original, dtype=np.intp)
    if not np.array_equal(original[separated], cells) or (face_graph(separated) != graph).nnz:
        raise RuntimeError("split altered face connectivity or element geometry")
    return separated, original, np.asarray(pairs, dtype=np.intp).reshape(-1, 2)


@dataclass
class _Released:
    solid: Solid
    original: np.ndarray
    pairs: np.ndarray

    @property
    def contacts(self):
        return np.unique(self.pairs)

    def extend(self, field):
        """Copy geometry or zero-loaded channels without duplicating a force."""
        if np.any(field[..., self.original[self.contacts], :]):
            raise ValueError(
                "a split node has applied load or a probe, side assignment is ambiguous"
            )
        return field[..., self.original, :]


def _release(solid):
    """Rebuild with identical element laws, volume, supports and order."""
    if np.any(solid._stiffness != 1) or np.any(solid._mass != 1):
        raise ValueError("use an unscaled, full-material cut")
    cells, original, pairs = separate(solid.cells, len(solid.points))
    copies = original[len(solid.points) :]
    if np.any(solid.fixed[copies]):
        raise ValueError("a split node is restrained, support side is ambiguous")
    model = Solid(
        solid.points[original],
        cells,
        solid.materials,
        solid.fixed[original],
        orientations=solid.orientations,
        enhanced=solid.enhanced,
    )
    if not (
        np.array_equal(model.volumes, solid.volumes)
        and np.array_equal(model._ke, solid._ke)
        and np.array_equal(model._me, solid._me)
    ):
        raise ValueError("expected an unscaled solid with unchanged element matrices")
    return _Released(model, original, pairs)


def _check_static(model, f, u):
    residual = model.residual(u, f)
    norm = np.linalg.norm(f[~model.fixed])
    defect = np.linalg.norm(residual[~model.fixed]) / max(norm, np.finfo(float).tiny)
    state = model.fields(u)
    compliance = np.sum(u * f)
    if not (
        defect <= 1.0e-6
        and np.isclose(
            2 * state.energy_density @ model.volumes, compliance, rtol=1.0e-6, atol=1.0e-17
        )
    ):
        raise ValueError("static equilibrium or strain energy check failed")
    return compliance, defect, state.peak_von_mises


def _static(model, loads, original, cell_ids):
    result = dict(peak_Pa=-1.0, max_displacement_m=-1.0, max_relative_residual=0.0)
    compliance, peaks, displacements = [], [], []
    for i, f in enumerate(loads):
        u = model.static(f)
        displacements.append(u)
        work, error, vm = _check_static(model, f, u)
        result["max_relative_residual"] = max(result["max_relative_residual"], error)
        compliance.append(work)
        peaks.append(vm.max())
        if vm.max() > result["peak_Pa"]:
            result.update(peak_Pa=vm.max(), stress_case=i, stress_cell_id=cell_ids[vm.argmax()])
        norm = np.linalg.norm(u, axis=1)
        if norm.max() > result["max_displacement_m"]:
            result.update(
                max_displacement_m=norm.max(),
                displacement_case=i,
                displacement_node_id=original[norm.argmax()],
            )
    j = int(np.argmax(compliance))
    result.update(
        mean_compliance_J=np.mean(compliance),
        compliance_case=j,
        displacement_at_max_compliance_m=np.linalg.norm(displacements[j], axis=1).max(),
        compliance_J=np.asarray(compliance),
        peak_by_case_Pa=np.asarray(peaks),
    )
    return result, np.stack(displacements)


def _transmission(release, u, us, loads, node_ids):
    """The unbalanced branch force under the tied motion, and the relative opening after release."""
    if not len(release.pairs):
        return None
    owner = release.original
    a, b = release.pairs.T
    gap = np.linalg.norm(us[:, a] - us[:, b], axis=2)
    case, j = np.unravel_index(gap.argmax(), gap.shape)
    result = dict(
        max_relative_motion_m=gap[case, j],
        motion_case=case,
        motion_node_id=node_ids[owner[a[j]]],
        peak_branch_N=-1.0,
        max_join_residual_N=0.0,
    )
    at = release.contacts
    for i, (load, disp) in enumerate(zip(loads, u)):
        # Duplicated sites have no prescribed forces or constraints. Their
        # cancelled forces are exactly the reactions enforcing the tie.
        r = release.solid.residual(disp[owner], load[owner])[at]
        total = np.zeros_like(disp)
        np.add.at(total, owner[at], r)
        error = np.linalg.norm(total, axis=1).max()
        result["max_join_residual_N"] = max(error, result["max_join_residual_N"])
        force = np.linalg.norm(r, axis=1)
        if force.max() > result["peak_branch_N"]:
            result.update(
                peak_branch_N=force.max(),
                branch_case=i,
                branch_node_id=node_ids[owner[at[force.argmax()]]],
            )
    return result


def _modes(model):
    hz, shapes = model.modes(3)
    residual = []
    for f, x in zip(hz, shapes):
        force = (model.K @ x.ravel())[model.free]
        inertia = (2 * np.pi * f) ** 2 * (model.M @ x.ravel())[model.free]
        residual.append(np.linalg.norm(force - inertia) / np.linalg.norm(inertia))
    if not np.max(residual) <= 1.0e-5:
        raise ValueError("dry mode residual too large")
    return dict(frequency_Hz=hz, max_relative_modal_residual=max(residual))


def _vibration(model, first, force, probe, excitation, damping):
    beta = damping / (np.pi * first)
    drive = Excitation(
        force, probe, excitation.frequency, beta, excitation.dt, excitation.displaced_density
    )
    tip, defect, _ = drive.solve(model)
    return dict(tip_m=abs(tip), relative_residual=defect, rayleigh_s=beta)


def _read(path, name):
    return json.loads((path / f"{name}.json").read_text(encoding="utf-8"))


def _completed(path):
    if _read(path, "status")["status"] != "complete":
        raise ValueError("use completed Terra runs only")
    return _read(path, "case")


def _ids(ids, n, extent):
    if (
        ids.shape != (n,)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= extent
        or len(np.unique(ids)) != n
    ):
        raise ValueError("invalid original node or cell IDs")
    return ids


def _on_cut(loaded, nodes):
    present = np.zeros(loaded.shape[-2], bool)
    present[nodes] = True
    if loaded.shape[-1] != 3 or np.any(loaded[..., ~present, :]):
        raise ValueError("cut would drop a prescribed force or measurement")
    return loaded[..., nodes, :]


def audit(folder, common=None):
    """Use an archived design's loads, or one common intact-wing record."""
    path = Path(folder)
    cfg = _completed(path)
    meta = _read(path, "metadata")
    with (
        np.load(path / "binary.npz", allow_pickle=False) as d,
        np.load(path / "evolution.npz", allow_pickle=False) as e,
    ):
        solid = archive_solid(d, old_metadata=meta)
        x, c = e["points"], e["cells"]
        nodes = _ids(d["node_ids"], len(solid.points), len(x))
        cells = _ids(d["cell_ids"], len(solid.cells), len(c))
        if not (
            np.array_equal(x[nodes], solid.points) and np.array_equal(c[cells], nodes[solid.cells])
        ):
            raise ValueError("inconsistent original geometry")
        if common is None:
            loads = nodal_loads(d["loads"], solid)
        else:
            model, full, force, drive = common
            from terra.wing import WingCase

            if (
                cfg["kind"] != "wing-design"
                or WingCase(**meta["case"]) != model
                or not np.array_equal(full.points, x)
                or not np.array_equal(full.cells, c)
            ):
                raise ValueError("comparison needs the same wing case and envelope")
            loads = nodal_loads(_on_cut(force, nodes), solid)
    # The stiffness and density must still match the laws used to create the archive.
    provenance = meta["material"]
    laws = provenance.get("materials") or {provenance["id"]: provenance}
    for law in {m.id: m for m in solid.materials}.values():
        if (
            law.id not in laws
            or laws[law.id]["si"]["density"] != law.density
            or not np.allclose(
                laws[law.id]["stiffness_Pa"], law.stiffness(), rtol=1.0e-11, atol=1.0e-8
            )
        ):
            raise ValueError("material law changed since the archived solve")
    release = _release(solid)
    imposed = release.extend(loads)
    source = release.original
    tied, u = _static(solid, loads, nodes, cells)
    free, us = _static(release.solid, imposed, nodes[source], cells)
    tied.update(_modes(solid))
    free.update(_modes(release.solid))
    # Releasing multipoint constraints enlarges the admissible kinematic
    # space. Compliance cannot fall and ordered natural frequencies cannot rise.
    if np.any(free["compliance_J"] + 1.0e-17 < (1 - 1.0e-6) * tied["compliance_J"]) or np.any(
        free["frequency_Hz"] > (1 + 1.0e-6) * tied["frequency_Hz"]
    ):
        raise ValueError("release violated a variational bound")
    if common is None:
        prior = _read(path, "summary")
        if not np.isclose(
            tied["mean_compliance_J"], prior["binary_compliance_J"], atol=1.0e-17, rtol=1.0e-6
        ):
            raise ValueError("cannot reproduce original compliance")
    else:
        f = _on_cut(drive.load, nodes)
        probe = _on_cut(drive.probe, nodes)
        tied["harmonic"] = _vibration(
            solid, tied["frequency_Hz"][0], f, probe, drive, model.zeta_first
        )
        free["harmonic"] = _vibration(
            release.solid,
            free["frequency_Hz"][0],
            release.extend(f),
            release.extend(probe),
            drive,
            model.zeta_first,
        )
    return dict(
        kind=cfg["kind"],
        binary_sha256=sha256(path / "binary.npz"),
        cells=len(solid.cells),
        nodes=len(nodes),
        load_cases=len(loads),
        dry_mass_kg=solid.mass,
        volume_m3=solid.volumes.sum(),
        nonmanifold_edge_node_ids=nodes[_edges(solid.cells)],
        duplicated_node_ids=nodes[source[len(nodes) :]],
        remaining_nonmanifold_edges=len(_edges(release.solid.cells)),
        transmission=_transmission(release, u, us, loads, nodes),
        tied=tied,
        released=free,
    )


def compare(wing, seed, cut):
    """Apply identical static and harmonic forcing from a clamped full wing."""
    from terra.wing import WingCase

    source = Path(wing)
    cfg = _completed(source)
    if cfg.pop("kind") != "wing":
        raise ValueError("supply a full clamped wing")
    case = WingCase(**cfg)
    if (
        _read(source, "status")["samples"] != case.steps
        or case.mount is not None
        or case.mechanics != "linear"
        or case.pockets
    ):
        raise ValueError("expected a complete linear wing without pockets or a mount")
    full = case.structural_geometry
    with np.load(source / "fields.npz", allow_pickle=False) as f:
        steps, loads, nodes = f["step"], f["force"], f["node_ids"]
        if (
            not np.array_equal(f["points"], full.points)
            or not np.array_equal(f["cells"], full.cells)
            or not np.array_equal(nodes, np.arange(len(full.points)))
            or steps.ndim != 1
            or steps.dtype.kind not in "iu"
            or not len(steps)
            or steps[0] < 1
            or loads.shape != (len(steps), len(nodes), 3)
            or not np.isfinite(loads).all()
            or steps[-1] != case.steps
            or (steps[1:] <= steps[:-1]).any()
        ):
            raise ValueError("inconsistent full-wing loads")
    first = case.steps // 2 + 1
    use = steps >= first
    drive, fit = from_source(
        case, full, source, loads[use], steps[use], nodes, first, case.gust_frequency_Hz
    )
    common = case, full, loads, drive
    return dict(
        fields_sha256=sha256(source / "fields.npz"),
        steps=steps,
        fit=fit,
        harmonic_frequency_Hz=drive.frequency,
        dt_s=drive.dt,
        zeta_first=case.zeta_first,
        seed=audit(seed, common),
        cut=audit(cut, common),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "designs", type=Path, nargs="*", help="designs under their own archived forces"
    )
    parser.add_argument(
        "--compare",
        nargs=3,
        type=Path,
        metavar=("WING", "SEED", "CUT"),
        help="two designs under the same full-wing loads",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.designs and not args.compare:
        parser.error("supply a design or --compare")
    report = dict(
        purpose="Offline linear sensitivity at fixed cells and loads. No physical repair or flow replay.",
        indices="Zero-based case and original node or cell IDs. Frequencies are dry and sorted.",
        designs=[audit(d) for d in args.designs],
    )
    if args.compare:
        report["comparison"] = compare(*args.compare)
    with args.out.open("x", encoding="utf-8") as stream:
        print(json.dumps(report, default=_json, allow_nan=False, indent=2), file=stream)


if __name__ == "__main__":
    main()
