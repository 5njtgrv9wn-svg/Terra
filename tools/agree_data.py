"""Pinned, local reference inputs for the AGREE v2 section benchmark.

Download is explicitly opt-in. See docs/agree.md for attribution and units.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.interpolate import BPoly, CubicSpline

from terra.output import save_json, sha256

DATA = Path("runs/agree/raw")
DOI = "10.5281/zenodo.21827701"
UIUC = "https://m-selig.web.engr.illinois.edu/ads/coord/naca643418.dat"
GUIDE = "Experimental Database of Gust Induced Stall Flutter_v2.pdf"
HASHES = {
    "guide.pdf": "f9156fb4c14fb9670e1c476a9f0ef48b294cc398bbd14c088e2e34846d2a825a",
    "aero_std.dat": "e802494317764a5c62700a0240da06b83f93b5f840fc77465ccbc5041be546cb",
    "cm_upstroke.dat": "5f84b0636561dcf6a3e4433c827516e83bd7a2a88eb6e0b976db1b41575ddbec",
    "cm_downstroke.dat": "bdedd6531b57095b14a8c8cbeecc97e124305a8e771e859d41ef498f3ec56aa9",
    "naca643418.dat": "50fe41471882170b56e3dd862548b7ce4f176d6b583e611c3855242cf73ec8e8",
}

# SI. AGREE v2 guide Tables 1 and 2, Section 3.
CHORD, SPAN, WIDTH = 0.5, 1.37, 1.80
EA = (0.35, 0.016)  # Fraction of chord, positive up from the chord line
SPEED, Q, RE, STATIC_RE = 17.9, 187.0, 580_000, 500_000
RHO, NU = 2 * Q / SPEED**2, SPEED * CHORD / RE
STATIC_U = STATIC_RE * NU / CHORD
INERTIA, DAMPING, STIFFNESS, ZERO_DEG = 0.728, 5.71, 254.0, 16.6
FREQ = 3.5  # documented LCO frequency under manual excitation
OMEGA = 2 * np.pi * FREQ
TORQUE = Q * CHORD**2 * SPAN
STATIC_TARGETS = (4, 16, 20)
LE_RADIUS, LE_SLOPE = 0.02208, 0.168  # NACA Report 824, 64_3-418


def _urls(name):
    if name == "naca643418.dat":
        return (UIUC,)
    quoted = quote(GUIDE if name == "guide.pdf" else name)
    return (
        f"https://zenodo.org/api/records/21827701/files/{quoted}/content",
        f"https://zenodo.org/records/21827701/files/{quoted}?download=1",
    )


def verify(directory, *, download=False):
    root = Path(directory)
    for name, digest in HASHES.items():
        path = root / name
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f"SHA256 mismatch at {path}. Retain separately for inspection.")
            continue
        if not download:
            raise FileNotFoundError(f"{path} missing. See python -m tools.agree_data --help")
        root.mkdir(parents=True, exist_ok=True)
        for url in _urls(name):
            reply = subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "180",
                    "--proto",
                    "=https",
                    url,
                ],
                capture_output=True,
                check=False,
            )
            if reply.returncode == 0 and hashlib.sha256(reply.stdout).hexdigest() == digest:
                with path.open("xb") as out:
                    out.write(reply.stdout)
                break
        else:
            raise OSError(f"No verified copy of {name} downloaded. Check {_urls(name)}")


def geometry(table, subdivisions=4):
    """Interpolate the paired NACA stations and keep every input knot exactly.

    x,z are normalized to c. The unique vertices go CCW in x,z, starting at
    the closed trailing edge. Signed sqrt(station) resolves the round nose.
    """
    if table.shape != (51, 2) or not np.isfinite(table).all():
        raise ValueError("expected the 51 NACA 64(3)-418 points")
    if not isinstance(subdivisions, int) or subdivisions < 1:
        raise ValueError("expected positive integer subdivisions")
    upper, lower = table[25::-1], table[25:]
    s = (upper[:, 0] + lower[:, 0]) / 2
    if (
        not np.array_equal(table[[0, 25, -1]], [[1, 0], [0, 0], [1, 0]])
        or not np.all(np.diff(s) > 0)
        or not np.all(upper[1:-1, 1] > lower[1:-1, 1])
    ):
        raise ValueError("unexpected surface ordering or open NACA profile")
    t = np.sqrt(s)
    u = np.linspace(t[:-1], t[1:], subdivisions, endpoint=False, axis=1).ravel()
    m = LE_SLOPE
    normal = np.array([-m, 1.0])
    tangent = normal * np.sqrt(2 * LE_RADIUS / np.linalg.norm(normal))

    def side(points, d1):
        curve = CubicSpline(t, points, bc_type=((1, d1), "natural"))
        # Match the tabulated leading radius and the value, tangent and
        # curvature of the rest of the curve at station 0.5 percent chord.
        nose = BPoly.from_derivatives(
            t[:2], [[points[0], d1, [2.0, 2.0 * m]], [curve(t[1], k) for k in range(3)]]
        )
        values = curve(u)
        values[:subdivisions] = nose(u[:subdivisions])
        values[::subdivisions] = points[:-1]
        return values

    top, bottom = side(upper, tangent), side(lower, -tangent)
    if np.any(top[1:, 1] <= bottom[1:, 1]):
        raise ValueError("NACA interpolation crossed surfaces")
    return np.vstack((upper[-1], top[::-1], bottom[1:]))


def shape_checks(vertices, table):
    """Check source interpolation, signed area, and vertical thickness."""
    n = len(vertices)
    nz = n // 2
    top = vertices[nz::-1]
    bottom = np.vstack((vertices[nz:], vertices[0]))
    x, z = vertices.T
    area = (x @ np.roll(z, -1) - z @ np.roll(x, -1)) / 2
    # The upper nose can extend slightly ahead of the chord origin.
    first = np.argmin(top[:, 0])
    left_to_right = top[first:]
    chord_sites = np.linspace(0, 1, 2001)
    depth = np.interp(chord_sites, *left_to_right.T) - np.interp(chord_sites, *bottom.T)
    if (
        not np.all(np.diff(left_to_right[:, 0]) > 0)
        or not np.all(np.diff(top[: first + 1, 0]) < 0)
        or not np.all(np.diff(bottom[:, 0]) > 0)
        or np.any(depth[1:-1] <= 0)
        or not 0.178 < depth.max() < 0.182
        or not 0.11 < area < 0.14
        or not np.array_equal(vertices[:: n // 50], table[:-1])
    ):
        raise ValueError("NACA geometry consistency check failed")
    return dict(
        vertices=n,
        area_c2=float(area),
        min_x_c=float(x.min()),
        depth_c=float(depth.max()),
        max_depth_x_c=float(chord_sites[depth.argmax()]),
        source_points_retained=50,
    )


def closed_work(angle, cm):
    """Trapezoidal integral of Cm dα in acquisition order, angle in radians."""
    a, m = np.asarray(angle), np.asarray(cm)
    if a.shape != m.shape or a.ndim != 1 or a.size < 3:
        raise ValueError("expected matching one-dimensional loop coordinates")
    return float(0.5 * ((m + np.roll(m, -1)) @ (np.roll(a, -1) - a)))


def fit_angle(angle, harmonics=5):
    """Complex exponential coefficients, including the mean, in radians."""
    if harmonics not in (1, 5) or len(angle) <= 2 * harmonics:
        raise ValueError("use one or five harmonics on a sufficiently long cycle")
    coeff = 2 * np.fft.rfft(angle)[: harmonics + 1] / len(angle)
    coeff[0] *= 0.5
    return coeff


def evaluate(coeff, phase):
    """Evaluate α, dα/dt and d²α/dt² at nominal constant phase rate."""
    k = np.arange(len(coeff))
    base = np.exp(1j * np.asarray(phase)[..., None] * k) * coeff
    return tuple((base @ (1j * OMEGA * k) ** p).real for p in (0, 1, 2))


def static_rows(table):
    """Nearest requested stations on the initial increasing branch only."""
    split = np.where(np.diff(table[:, 0]) <= 0)[0]
    increasing = table[: split[0] + 1] if len(split) else table
    result = {}
    for target in STATIC_TARGETS:
        row = increasing[np.argmin(abs(increasing[:, 0] - target))]
        if abs(row[0] - target) > 0.3:
            raise ValueError(f"No compatible static reference for {target} deg")
        result[target] = row
    return result


@dataclass(frozen=True)
class Reference:
    vertices: np.ndarray
    shape: dict
    static: dict
    angle: np.ndarray
    cm: np.ndarray
    n_up: int

    def report(self):
        phase = 2 * np.pi * np.arange(len(self.angle)) / len(self.angle)
        fits = {}
        for nh in (5, 1):
            coeff = fit_angle(self.angle, nh)
            angle, rate, accel = evaluate(coeff, phase)
            rhs = (
                INERTIA * accel + DAMPING * rate + STIFFNESS * (angle - np.deg2rad(ZERO_DEG))
            ) / TORQUE
            fits[nh] = dict(
                angle_rms_residual_deg=np.rad2deg(np.mean((angle - self.angle) ** 2) ** 0.5),
                max_residual_deg=np.rad2deg(abs(angle - self.angle).max()),
                fundamental_deg=np.rad2deg(abs(coeff[1])),
                damping_loss_J=DAMPING * np.mean(rate**2) / FREQ,
                eq1_cm_rms_mismatch=np.mean((rhs - self.cm) ** 2) ** 0.5,
                eq1_cm_correlation=np.corrcoef(rhs, self.cm)[0, 1],
            )
        work = closed_work(self.angle, self.cm)
        return dict(
            doi=DOI,
            airfoil=UIUC,
            sha256=HASHES,
            geometry=self.shape,
            static_angle_CL_CDpressure_CMquarter={k: v.tolist() for k, v in self.static.items()},
            dynamic=dict(
                up_rows=self.n_up,
                down_rows=len(self.angle) - self.n_up,
                min_deg=np.rad2deg(self.angle.min()),
                max_deg=np.rad2deg(self.angle.max()),
                mean_deg=np.rad2deg(self.angle.mean()),
                torque_scale_Nm=TORQUE,
                loop_area=work,
                loop_J=TORQUE * work,
                fits=fits,
            ),
            rho_kg_m3=RHO,
            nu_m2_s=NU,
            static_m_s=STATIC_U,
            dry_Hz=np.sqrt(STIFFNESS / INERTIA) / (2 * np.pi),
        )


def reference(directory=DATA, *, download=False):
    verify(directory, download=download)

    def load(name, rows, cols):
        data = np.loadtxt(Path(directory) / name, skiprows=1)
        if data.shape != (rows, cols) or not np.isfinite(data).all():
            raise ValueError(f"unexpected table in {name}")
        return data

    table = load("naca643418.dat", 51, 2)
    vertices = geometry(table)
    up = load("cm_upstroke.dat", 294, 2)
    down = load("cm_downstroke.dat", 295, 2)
    angle, cm = np.vstack((up, down)).T
    return Reference(
        vertices,
        shape_checks(vertices, table),
        static_rows(load("aero_std.dat", 77, 4)),
        np.deg2rad(angle),
        cm,
        len(up),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch absent authors' files from Zenodo v2 and the UIUC coordinates",
    )
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report = reference(args.data, download=args.download).report()
    if args.summary:
        save_json(args.summary, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
