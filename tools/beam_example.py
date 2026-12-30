"""Build an offline playback of an audited cantilever release without running ASTRA."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from terra.beam_wing import BeamDynamics, beam_case
from terra.output import sha256
from terra.viewer import model, write_models
from tools.peak_example import values

ROOT = Path(__file__).resolve().parents[1] / "docs" / "studies"
CASE = "cantilever-roma-100-16-small"
SERIES = {
    "Tip twist": "peak_twist_deg",
    "Tip displacement": "peak_tip_m",
    "Clamp bending moment": "peak_clamp_flexure_Nm",
    "Clamp torque": "peak_clamp_torsion_Nm",
    "Lift coefficient": None,
    "Upstream vertical velocity": None,
}


def _digest(item):
    packed = json.dumps(item, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def pack(folder, record):
    if record["status"] != "complete":
        raise ValueError("only complete releases may be played")
    checksums = record["sha256"]
    if {f: sha256(folder / f) for f in checksums} != checksums:
        raise ValueError("source files differ from the audited release")
    result = model(folder)
    series = {x["title"]: x for x in result["series"]}
    result["series"] = [series[k] for k in SERIES]
    result["name"] = "NACA 0012 surrogate"
    result["description"] = "Free response · " + result["description"]
    # Preserve all frames and the original grid. A full terra view also
    # includes pressure, subgrid viscosity and mean nodal force magnitude.
    result["fields"] = [x for x in result["fields"] if x.get("resultant") or x["unit"] == "m"]
    result["flow"]["fields"] = result["flow"]["fields"][:1]
    return dict(files=checksums, display=result, sha256=_digest(result))


def checked(payload, record):
    """Verify clocks, root fixity, signs, force maps and exact history extrema."""
    m = payload["display"]
    if (
        record.get("status") != "complete"
        or payload["files"] != record["sha256"]
        or _digest(m) != payload["sha256"]
        or m["kind"] != "beam-wing"
        or [s["title"] for s in m["series"]] != list(SERIES)
        or [s["label"] for s in m["fields"]]
        != ["Bending moment", "Torque", "Displacement magnitude"]
        or len(m["flow"]["fields"]) != 1
        or m["flow"]["fields"][0]["label"] != "Spanwise vorticity"
    ):
        raise ValueError("display differs from the recorded cantilever")
    config = dict(record["case"])
    config.pop("kind")
    c, beam, n, ratio = beam_case(config)
    mesh = c.structural_geometry
    dyn = BeamDynamics(c, mesh, beam, n, ratio)
    flow = values(m["flow"]["fields"][0]["values"])
    steps = np.union1d([c.steps], np.linspace(1, c.steps, min(c.steps, c.snapshots), dtype=int))
    times = 1000 * c.dt * steps
    u = values(m["u"])
    nx, _, nz = c.flow_options["shape"]
    if (
        flow.shape != (len(steps), nx, nz)
        or not np.isfinite(flow).all()
        or u.shape != (len(steps), *mesh.points.shape)
        or not np.array_equal(values(m["points"]), mesh.points.astype("f4"))
        or not np.array_equal(values(m["cells"]), mesh.cells)
        or np.any(u[:, mesh.indices[:, 0, :], :])
        or not np.allclose(times, m["times"], atol=1e-9, rtol=1e-12)
    ):
        raise ValueError("incorrect frames, flow sampling or root constraint")
    # Reconstruct the generalized state from the displayed surface motion.
    # All quantities here use viewer precision. The full audit uses doubles.
    basis = dyn.phi.reshape(2 * n, -1)
    coords = np.linalg.lstsq(basis.T, u.reshape(len(steps), -1).T, rcond=None)[0].T
    recovered = coords @ basis
    if not np.allclose(recovered, u.reshape(recovered.shape), atol=1e-10, rtol=2e-6):
        raise ValueError("motion outside the beam basis")
    y = mesh.points[mesh.cells, 1].mean(axis=1)
    for field, result in zip(m["fields"][:2], dyn.sections(coords)):
        expected = np.stack([np.interp(y, dyn.y, row) for row in result.T])
        if not field.get("diverging") or not np.allclose(
            values(field["values"]), expected, rtol=1e-5, atol=1e-10 + 3e-5 * np.max(abs(expected))
        ):
            raise ValueError("inconsistent section forces")
    for s in m["series"]:
        t = np.asarray(s["time"])
        x = np.asarray(s["y"])
        if x.shape != t.shape or not np.isfinite(x).all() or np.any(np.diff(t) <= 0):
            raise ValueError("invalid chart samples")
        index = np.searchsorted(t, times - 1e-9)
        if np.any(index >= len(t)) or not np.allclose(t[index], times, rtol=0, atol=1e-8):
            raise ValueError("chart time misses a frame")
        key = SERIES[s["title"]]
        if key:
            peak = record["summary"][key] * (1000 if key == "peak_tip_m" else 1)
            if not np.isclose(abs(x).max(), peak, atol=1e-13, rtol=1e-10):
                raise ValueError("incorrect history extrema")
        if s["title"] == "Tip twist" and not np.allclose(
            x[index], np.degrees(coords @ dyn.theta[-1]), atol=1e-7, rtol=1e-5
        ):
            raise ValueError("chart and rendered twist disagree")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", type=Path, default=ROOT / "beam-wing.json")
    ap.add_argument("--archive", type=Path, default=ROOT / "beam-motion.json")
    ap.add_argument("--pack", type=Path, help="directory of runs to archive")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    row = json.loads(args.audit.read_text())["runs"][CASE]
    if args.pack:
        data = pack(args.pack / CASE, row)
        checked(data, row)
        with args.archive.open("x") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    page = checked(json.loads(args.archive.read_text()), row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_models([page], args.out)


if __name__ == "__main__":
    main()
