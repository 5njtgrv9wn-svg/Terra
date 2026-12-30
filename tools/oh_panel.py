"""Dry modal study of the two graphite/epoxy cantilevers in K. Oh (1994).

Keep the published spectra out of the model. Mesh, laminate, material and
clamp dimensions define the eigenproblem. See docs/oh-panel.md.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh

from terra.materials import Material, Source
from terra.mesh import block
from terra.output import save_json
from terra.solid import Solid

IN = 0.0254
LBF = 0.45359237 * 9.80665
MSI = 1e6 * LBF / IN**2
THESIS = "https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content"
THESIS_SHA256 = "71a437ac6f8410ba8afec1102fd69f67109a5d5e3d36a2d1f74edff18f97d9c3"
HANDLE = "https://hdl.handle.net/10919/39144"


def ply():
    """Oh Table 4.1. Orthotropic constants from separate material specimens."""
    inputs = (
        ("density", 1.460e-4, "lbf s^2/in^4"),
        ("E1", 22.14, "Msi"),
        ("E2", 1.281, "Msi"),
        ("E3", 1.165, "Msi"),
        ("nu12", 0.297, "1"),
        ("nu23", 0.485, "1"),
        ("nu13", 0.297, "1"),
        ("G12", 0.765, "Msi"),
        ("G23", 0.668, "Msi"),
        ("G13", 0.765, "Msi"),
    )
    source = Source(
        tuple(k for k, _, _ in inputs),
        "K. Oh (1994), PhD dissertation, Virginia Tech",
        THESIS + "#page=67",
        "Table 4.1, also Table 3.1. Anderson (1993) properties from the same cure.",
        inputs,
    )
    return Material(
        density=inputs[0][1] * LBF / IN**4,
        axes=tuple(v * (MSI if unit == "Msi" else 1.0) for _, v, unit in inputs[1:]),
        name="Graphite/epoxy of the Virginia Tech cantilever plates",
        id="oh-1994",
        family="Carbon composite",
        condition="Ply law for the two symmetric test laminates",
        basis="Oh, Table 4.1",
        sources=(source,),
    )


@dataclass(frozen=True)
class Panel:
    width_in: float
    length_in: float
    thickness_in: float
    outer_to_mid_deg: tuple[int, ...]

    def angles(self):
        """Angles from width +x to length +y, bottom face to top face."""
        return np.array(self.outer_to_mid_deg + self.outer_to_mid_deg[::-1], dtype=float)

    @property
    def dimensions(self):
        return IN * np.array([self.width_in, self.length_in, self.thickness_in])


PANELS = {
    "quasi": Panel(6.870, 11.50, 0.138, (90, 30, -30, -30, 30, 90)),
    "angle": Panel(6.859, 11.51, 0.139, (-75, 75, 75, -75, 75, -75)),
}


def bending_stiffness(panel, *, restrained=False):
    """Integrate D (N m) with plane stress or with zero thickness strain."""
    e1, e2, _, nu12, _, _, g12, _, _ = ply().axes
    q = np.linalg.inv([[1 / e1, -nu12 / e1, 0], [-nu12 / e1, 1 / e2, 0], [0, 0, 1 / g12]])
    if restrained:
        # ε33 = 0 instead of σ33 = 0. This is a diagnostic, never a
        # constraint on the physical faces in the modal calculation.
        q = ply().stiffness()[np.ix_([0, 1, 3], [0, 1, 3])]
    a = np.deg2rad(panel.angles())
    z = np.linspace(-0.5, 0.5, len(a) + 1) * panel.dimensions[2]
    d = np.zeros((3, 3))
    for m, n, moment in zip(np.cos(a), np.sin(a), np.diff(z**3) / 3):
        t = np.array(
            [[m * m, n * n, m * n], [n * n, m * m, -m * n], [-2 * m * n, 2 * m * n, m * m - n * n]]
        )
        d += moment * (t.T @ q @ t)
    return d


def build(panel, nx, ny, *, branch="full", angle_offset=0.0, subdivisions=1):
    """Conforming plies, clamped through the complete root section at y=0."""
    if branch not in {"full", "flexure", "extension"}:
        raise ValueError("unknown symmetry branch")
    size = panel.dimensions
    theta = np.repeat(panel.angles() + angle_offset, subdivisions)
    if branch != "full":
        # Exploit reflection symmetry of the stacking sequence about z=0.
        theta = theta[len(theta) // 2 :]
        size[2] *= 0.5
    z0 = -size[2] / 2 if branch == "full" else 0.0
    mesh = block(size, (nx, ny, len(theta)), origin=(0, 0, z0))
    fixed = np.zeros_like(mesh.points, dtype=bool)
    fixed[mesh.nodes("y-")] = True
    if branch == "flexure":
        fixed[mesh.nodes("z-"), :2] = True
    elif branch == "extension":
        fixed[mesh.nodes("z-"), 2] = True
    angles = np.deg2rad(theta)
    axes = np.zeros((len(theta), 3, 3))
    axes[:, 0, 0] = axes[:, 1, 1] = np.cos(angles)
    axes[:, 1, 0] = np.sin(angles)
    axes[:, 0, 1] = -axes[:, 1, 0]
    axes[:, 2, 2] = 1
    layer = np.unravel_index(mesh.cells[:, 0], mesh.indices.shape)[2]
    return mesh, Solid(mesh.points, mesh.cells, ply(), fixed, orientations=axes[layer])


@dataclass(frozen=True)
class Spectrum:
    hz: np.ndarray
    normal_mass: np.ndarray
    probes: np.ndarray  # [mode, across, along, xyz] at Oh's 35 hammer sites
    relative_residual: np.ndarray
    mass_defect: float
    mass: float


def _probes(mesh, shapes):
    """Bilinear trace on the +z face, in the numbering of Fig. 3.1."""
    xy = mesh.points[mesh.indices[:, :, -1]]
    x = IN * (0.406 + 1.5 * np.arange(5))
    y = IN * (1.613 + 1.6 * np.arange(7))

    def weights(pos, nodes):
        q = np.interp(pos, nodes, np.arange(len(nodes)), left=np.nan, right=np.nan)
        if not np.isfinite(q).all():
            raise ValueError("hammer grid outside the free panel")
        return np.maximum(1 - abs(q[:, None] - np.arange(len(nodes))), 0)

    a = weights(x, xy[:, 0, 0])
    b = weights(y, xy[0, :, 1])
    surface = shapes[:, mesh.indices[:, :, -1]]
    return np.einsum("ai,bj,nijk->nabk", a, b, surface, optimize=True)


def _band_modes(mesh, solid, count):
    """Solve the unmodified Terra matrices in span order to bound factor memory."""
    nodes = mesh.indices.transpose(1, 0, 2).ravel()
    dof = 3 * nodes[:, None] + np.arange(3)
    free = dof[~solid.fixed[nodes]]
    k, m = (a[free][:, free] for a in (solid.K, solid.M))
    lower = k.tocoo()
    keep = lower.row >= lower.col
    row = lower.row[keep] - lower.col[keep]
    band = np.zeros((1 + row.max(), len(free)), order="F")
    band[row, lower.col[keep]] = lower.data[keep]
    del lower, keep, row
    factor = cholesky_banded(band, lower=True, overwrite_ab=True)

    def inverse(b):
        return cho_solve_banded((factor, True), b, check_finite=False)

    v0 = np.random.default_rng(0).standard_normal(len(free))
    inv = LinearOperator(k.shape, matvec=inverse, dtype=float)
    w2, v = eigsh(k, k=count, M=m, sigma=0.0, which="LM", OPinv=inv, v0=v0)
    if not (w2 > 0).all():
        raise ArithmeticError("nonpositive dry eigenvalue")
    order = np.argsort(w2)
    u = np.zeros((count, mesh.points.size))
    u[:, free] = v[:, order].T
    return np.sqrt(w2[order]) / (2 * np.pi), u.reshape(count, -1, 3)


def solve(panel, nx, ny, *, branch, **options):
    """Check consistent mass and free-DOF eigenpair residuals for one solve."""
    mesh, solid = build(panel, nx, ny, branch=branch, **options)
    if branch == "full":
        hz, shapes = solid.modes(14)
    else:
        hz, shapes = _band_modes(mesh, solid, 4 if branch == "extension" else 14)
    v = shapes.reshape(len(hz), -1).T
    mv = solid.M @ v
    target = mv * (2 * np.pi * hz) ** 2
    residual = (solid.K @ v - target)[solid.free]
    error = np.linalg.norm(residual, axis=0) / np.linalg.norm(target[solid.free], axis=0)
    defect = float(np.max(abs(v.T @ mv - np.eye(len(hz)))))
    share = (v[2::3] * mv[2::3]).sum(axis=0)
    factor = 1 if branch == "full" else 2
    mass = factor * solid.mass
    if (
        not error.max() < 1e-5
        or not defect < 1e-8
        or not np.isclose(mass, panel.dimensions.prod() * ply().density, rtol=1e-11, atol=0)
        or not np.all((-1e-10 <= share) & (share <= 1 + 1e-10))
    ):
        raise ArithmeticError("inconsistent modes, check residuals, normalization and mass")
    # Extend the half-model modes to unit full-panel modal mass before sampling.
    return Spectrum(hz, share, _probes(mesh, shapes) / np.sqrt(factor), error, defect, mass)


def split(panel, nx, ny, **options):
    """Merge complementary midplane parity classes in increasing frequency."""
    a = solve(panel, nx, ny, branch="flexure", **options)
    b = solve(panel, nx, ny, branch="extension", **options)
    order = np.argsort(np.r_[a.hz, b.hz])[:14]
    if np.count_nonzero(order >= len(a.hz)) == len(b.hz):
        raise ArithmeticError("increase the number of in-plane modes")

    def merge(key):
        return np.concatenate([getattr(a, key), getattr(b, key)])[order]

    return Spectrum(
        merge("hz"),
        merge("normal_mass"),
        merge("probes"),
        merge("relative_residual"),
        max(a.mass_defect, b.mass_defect),
        a.mass,
    )


def mac(a, b):
    """Squared cosine on the common xyz sample grid, comparing numerical shapes only."""

    def unit(s):
        values = s.probes.reshape(len(s.hz), -1)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    return (unit(a) @ unit(b).T) ** 2


# EMA columns of Oh (1994), Table 4.2. No measured spectrum is passed to a solve.
OBSERVED_HZ = {
    "quasi": (
        42.792,
        145.75,
        275.11,
        489.68,
        734.66,
        798.03,
        1001.4,
        1110.4,
        1507.1,
        None,
        1679.8,
        1733.9,
    ),
    "angle": (
        58.920,
        132.52,
        342.78,
        410.16,
        492.53,
        826.88,
        910.18,
        1036.9,
        1135.7,
        1370.7,
        1503.3,
        1715.6,
    ),
}
GRIDS = ((5, 8), (9, 15), (12, 20), (15, 25))  # cells across width, along free length


def tracking(baseline, variant):
    """Track shapes from a numerical baseline without using the observed peaks."""
    similarity = mac(baseline, variant)
    row, col = linear_sum_assignment(-similarity)
    return dict(
        tracked_mode=col + 1,
        sample_mac=similarity[row, col],
        change_pct=100 * (variant.hz[col] / baseline.hz - 1),
    )


def compare(name, spectrum):
    """Preserve source order within the observed transverse branch, including gaps."""
    measured = OBSERVED_HZ[name]
    in_plane = np.flatnonzero(spectrum.normal_mass < 0.5)
    transverse_ids = np.flatnonzero(spectrum.normal_mass >= 0.5)
    if len(transverse_ids) < sum(x is not None for x in measured):
        raise ValueError("insufficient transverse modes")
    transverse = iter(transverse_ids)
    if name == "quasi" and len(in_plane) == 0:
        raise ValueError("missing first in-plane mode")
    rows = []
    for number, obs in enumerate(measured, 1):
        j = int(in_plane[0] if obs is None else next(transverse))
        f = spectrum.hz[j]
        probe = spectrum.probes[j]
        peak = np.linalg.norm(probe, axis=-1).max()
        z = probe[:, :, 2]
        row = dict(
            source_row=number,
            observed_Hz=obs,
            computed_Hz=f,
            computed_mode=j + 1,
            normal_modal_mass_fraction=spectrum.normal_mass[j],
            laser_5Z_ratio=abs(z[0, 4]) / peak,
            largest_hammer_ratio=np.max(abs(z)) / peak,
            across_grid_reflection=float(np.sum(z * z[::-1]) / np.sum(z**2)) if z.any() else None,
            status="ordered",
        )
        if obs is None:
            row.update(status="no observed in-plane mode")
        elif name == "quasi" and number in (11, 12):
            # Source flags a shape interchange between its shell and EMA. Do
            # not decide by looking for the smaller frequency difference.
            other = measured[11] if number == 11 else measured[10]
            row.update(
                status="ambiguous",
                difference_in_table_order_pct=100 * (f / obs - 1),
                difference_in_reverse_order_pct=100 * (f / other - 1),
            )
        else:
            row["signed_error_pct"] = 100 * (f / obs - 1)
        rows.append(row)
    return rows


def _summary(rows):
    d = np.array([r["signed_error_pct"] for r in rows if r["status"] == "ordered"])
    return {
        "ordered_peaks": len(d),
        "median_absolute_error_pct": float(np.median(abs(d))),
        "largest_absolute_error_pct": float(np.max(abs(d))),
    }


def _samples(spectrum, rows):
    """Normalize each vector mode once, then take only its normal projection."""
    result = {}
    for row in rows:
        shape = spectrum.probes[row["computed_mode"] - 1]
        z = shape[:, :, 2]
        scale = np.linalg.norm(shape, axis=-1).max()
        # Sign convention fixes only the arbitrary global eigenvector sign.
        result[str(row["computed_mode"])] = z / scale * (-1 if z[-1, -1] < 0 else 1)
    return result


def case(name):
    panel = PANELS[name]
    runs = [split(panel, *g) for g in GRIDS]
    full = solve(panel, *GRIDS[0], branch="full")
    cross = tracking(full, runs[0])
    if (
        np.max(abs(cross["change_pct"])) > 1e-4
        or np.min(cross["sample_mac"]) < 0.99999
        or not np.array_equal(cross["tracked_mode"], np.arange(1, 15))
    ):
        raise ArithmeticError("parity reduction disagrees with full 3-D modes")
    variations = {}
    for label, specimen, options in (
        ("free_length_plus_1pct", replace(panel, length_in=1.01 * panel.length_in), {}),
        ("thickness_plus_1pct", replace(panel, thickness_in=1.01 * panel.thickness_in), {}),
        ("all_plies_plus_1deg", panel, {"angle_offset": 1.0}),
        ("two_elements_per_ply", panel, {"subdivisions": 2}),
    ):
        varied = split(specimen, *GRIDS[1], **options)
        variations[label] = tracking(runs[1], varied)
    series = []
    for grid, run in zip(GRIDS, runs):
        series.append(
            dict(
                xy_cells=grid,
                frequencies_Hz=run.hz,
                max_relative_residual=float(run.relative_residual.max()),
                mass_orthogonality_defect=run.mass_defect,
                **({"from_finest": tracking(runs[-1], run)} if run is not runs[-1] else {}),
            )
        )
    rows = compare(name, runs[-1])
    return dict(
        specimen=asdict(panel),
        dimensions_m=panel.dimensions,
        mass_kg=runs[-1].mass,
        D_plane_stress_Nm=bending_stiffness(panel),
        D_zero_thickness_strain_Nm=bending_stiffness(panel, restrained=True),
        grids=series,
        full_vs_split=dict(
            xy_cells=GRIDS[0],
            max_absolute_relative_shift=float(np.max(abs(cross["change_pct"])) / 100),
            minimum_sample_mac=float(np.min(cross["sample_mac"])),
            max_relative_residual=float(full.relative_residual.max()),
        ),
        sensitivity=dict(xy_cells=GRIDS[1], **variations),
        observations=rows,
        score=_summary(rows),
        normalized_w_at_hammer_grid_by_mode=_samples(runs[-1], rows),
    )


def study():
    return dict(
        source=dict(
            author="Kyoyul Oh",
            year=1994,
            title="A theoretical and experimental study of modal interactions in metallic and laminated composite plates",
            record=HANDLE,
            document=THESIS,
            document_sha256=THESIS_SHA256,
            tables=["3.1", "3.2", "4.1", "4.2"],
        ),
        material=ply().as_dict(),
        panels={name: case(name) for name in PANELS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="JSON result path")
    path = parser.parse_args().out
    result = study()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, result)
    for key, data in result["panels"].items():
        score = data["score"]
        print(
            f"{key}  {score['ordered_peaks']} ordered modes, median |error| "
            f"{score['median_absolute_error_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
