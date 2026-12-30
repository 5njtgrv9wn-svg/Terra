"""Independently check FE acoustics and evidence linking the two builds."""

import numpy as np
import pytest

from terra.mesh import block
from terra.output import save_json
from tools.trapped_feedback import modes, prefix


def test_rigid_cube_modes_consistent_mass():
    mesh = block((1.0, 1.0, 1.0), (2, 2, 2))
    # Three nodes on the unit interval, consistent linear elements, insulated ends.
    # The separable discrete eigenvalues are 0, 12 and 48. Only one mean is free.
    spectrum = np.array([0, 12, 48])
    lam = sum(np.meshgrid(spectrum, spectrum, spectrum))
    expected = 343 * np.sqrt(np.sort(lam.ravel())[1:]) / (2 * np.pi)
    actual = modes(mesh.points, mesh.cells, 343)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    both = np.vstack((mesh.points, mesh.points + [2, 0, 0]))
    cells = np.vstack((mesh.cells, mesh.cells + len(mesh.points)))
    with pytest.raises(ValueError, match="uniform pressure"):
        modes(both, cells, 343)


def test_prefix_is_exact_and_must_be_on_the_correct_build(tmp_path):
    full, pilot = tmp_path / "full", tmp_path / "pilot"
    full.mkdir()
    pilot.mkdir()
    cfg = dict(steps=5, snapshots=3, speed_m_s=4)
    meta = dict(source_sha256="a")
    save_json(pilot / "case.json", dict(cfg, steps=2, snapshots=1))
    save_json(pilot / "status.json", dict(status="complete", samples=2))
    save_json(pilot / "metadata.json", meta)
    path = pilot / "history.csv"
    path.write_bytes(b"step,lift_N\r\n1,0\r\n2,0.03\r\n")
    (full / "history.csv").write_bytes(path.read_bytes() + b"3,0.04\r\n4,0.04\r\n5,0.03\r\n")
    assert prefix(full, pilot, cfg, meta)["steps"] == 2
    with pytest.raises(ValueError, match="software"):
        prefix(full, pilot, cfg, dict(source_sha256="b"))
    with pytest.raises(ValueError, match="mismatched"):
        prefix(full, pilot, dict(cfg, speed_m_s=6), meta)
    path.write_bytes(path.read_bytes().replace(b"0.03", b"0.030"))
    with pytest.raises(ValueError, match="reproduce"):
        prefix(full, pilot, cfg, meta)
