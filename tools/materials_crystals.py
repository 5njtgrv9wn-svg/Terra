"""Rebuild the optional DFT table from the pinned matminer 0.4.2 source archive.

See docs/materials.md. No network requests, archive extraction or execution
of third-party code. The default operation compares against the shipped CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

SHA256 = "355792330e20b121cae1492e6e8b4bcae4cf5fc5fa30d44241ef680fb809030c"
SOURCE = "matminer-0.4.2/matminer/datasets/elastic_tensor.csv"
DATA = Path(__file__).resolve().parents[1] / "terra" / "data"
MODULI = ("K_Reuss", "K_VRH", "K_Voigt", "G_Reuss", "G_VRH", "G_Voigt")
COLUMNS = ("material_id", "formula", "space_group", "atoms", "volume") + MODULI


def _records(archive):
    raw = Path(archive).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected the unmodified PyPI matminer-0.4.2.tar.gz archive")
    with (
        tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as package,
        io.TextIOWrapper(package.extractfile(SOURCE), encoding="utf-8") as f,
    ):
        next(f)  # citation above the CSV header
        yield from csv.DictReader(f)


def _cell(row, symbols):
    """Match the published volume to the same POSCAR that gives the site counts."""
    lines = row["poscar"].splitlines()
    factor = float(lines[1])
    cell = np.array([line.split() for line in lines[2:5]], dtype=float)
    if factor <= 0 or cell.shape != (3, 3):
        raise ValueError("Invalid POSCAR scale or lattice")
    volume = abs(np.linalg.det(factor * cell))
    # The archive truncates the cell coordinates to six decimal places.
    if not math.isclose(volume, float(row["volume"]), rel_tol=1.0e-5):
        return None, "cell volume mismatch"
    names = lines[5].split()
    counts = [int(n) for n in lines[6].split()]
    if (
        len(names) != len(counts)
        or min(counts) <= 0
        or sum(counts) != int(row["nsites"])
        or len(set(names)) != len(names)
    ):
        return None, "inconsistent site counts"
    # The pinned source includes the element label on every Direct coordinate
    # line. Check the entire list so a shifted species count cannot alter mass.
    sites = Counter(line.split()[-1] for line in lines[8:] if line.strip())
    if sites != dict(zip(names, counts)):
        return None, "inconsistent site labels"
    if not symbols.issuperset(names):
        return None, "no standard atomic weight"
    return " ".join(f"{s}:{n}" for s, n in zip(names, counts)), None


def _screen(row):
    """Check the source tensor and the reported isotropic estimates independently."""
    c = np.asarray(json.loads(row["elastic_tensor"]), dtype=float)
    if (
        c.shape != (6, 6)
        or not np.isfinite(c).all()
        or not np.allclose(c, c.T, rtol=1.0e-7, atol=1.0e-8)
    ):
        return "invalid elastic tensor"
    c = (c + c.T) / 2
    eig = np.linalg.eigvalsh(c)
    if eig[0] <= 0:
        return "unstable elastic tensor"
    # Conservative selection policy for this table, applied to the archived
    # engineering-shear representation. This is not a crystal stability theorem.
    if eig[0] < 0.01 * eig[-1]:
        return "small relative stiffness eigenvalue"
    s = np.linalg.inv(c)

    def parts(a):
        return np.trace(a[:3, :3]), a[0, 1] + a[1, 2] + a[2, 0], np.trace(a[3:, 3:])

    # de Jong et al. (2015), Table 1. Original tensor and moduli are in GPa.
    diag, cross, shear = parts(c)
    kv = (diag + 2 * cross) / 9
    gv = (diag - cross + 3 * shear) / 15
    diag, cross, shear = parts(s)
    kr = 1 / (diag + 2 * cross)
    gr = 15 / (4 * (diag - cross) + 3 * shear)
    if min(kr, gr, float(row["K_Reuss"]), float(row["G_Reuss"])) <= 2:
        return "small Reuss bound"
    k, g = (kv + kr) / 2, (gv + gr) / 2
    nu = (3 * k - 2 * g) / (6 * k + 2 * g)
    expected = (kr, k, kv, gr, g, gv, nu)
    raw = [float(row[key]) for key in MODULI + ("poisson_ratio",)]
    if not np.isfinite(raw).all() or not np.allclose(expected, raw, rtol=1.0e-6, atol=1.0e-8):
        return "tensor and aggregate values outside precision tolerance"
    return None


def build(archive):
    with (DATA / "atomic_weights.csv").open(encoding="utf-8", newline="") as f:
        symbols = {r["symbol"] for r in csv.DictReader(f)}
    seen, excluded = set(), Counter()
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in _records(archive):
        key = row["material_id"]
        if key in seen or not key.startswith("mp-"):
            raise ValueError(f"Duplicate or invalid MP identifier {key}")
        seen.add(key)
        atoms, reason = _cell(row, symbols)
        reason = reason or _screen(row)
        if reason:
            excluded[reason] += 1
            continue
        row["atoms"] = atoms
        writer.writerow({k: row[k] for k in COLUMNS})
    if len(seen) != 1181:
        raise ValueError("Incomplete source file")
    return out.getvalue().encode("utf-8"), excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true", help="replace terra/data/crystals.csv")
    args = parser.parse_args()
    data, excluded = build(args.archive)
    output = DATA / "crystals.csv"
    print(f"Selected {1181 - sum(excluded.values())} of 1181 phases")
    for reason, count in sorted(excluded.items()):
        print(f"{count:4d}  {reason}")
    if args.write:
        output.write_bytes(data)
    elif output.read_bytes() != data:
        raise SystemExit("Rebuilt CSV differs from the packaged data")


if __name__ == "__main__":
    main()
