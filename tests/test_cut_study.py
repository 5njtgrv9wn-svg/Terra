"""Recover the published physical layouts without rerunning a design search."""

import json

import numpy as np
import pytest

from terra.cli import read_case
from terra.mesh import skin
from terra.output import sha256
from terra.study import dry_model
from terra.vortex import FiniteWing
from terra.wing import WingCase
from tools.cut_flight import BASE, case, commands
from tools.design_stability import release, verify_designs
from tools.restore_wings import DEFAULT, reconstruct, write


def test_mesh_conversion_and_study_from_zero(tmp_path):
    write(tmp_path / "cuts")
    h, s = [tmp_path / "cuts" / k for k in ("harmonic", "stress")]
    verify_designs(h, s)
    with pytest.raises(ValueError, match="not made"):
        verify_designs(s, h)
    original = json.loads(DEFAULT.read_text())
    assert (
        sha256(h / "binary.npz")
        == json.loads((s / "metadata.json").read_text())["seed_binary_sha256"]
    )
    for model, key in [(h, "seed"), (s, "cut")]:
        item = json.loads((model / "metadata.json").read_text())
        assert item["geometry_only"]
        assert item["original_binary_sha256"] == original["sparse_replay"][key]["binary_sha256"]
        with np.load(model / "binary.npz") as data:
            assert data["cells"].shape == (1090, 8)
            assert len(np.unique(data["cells"])) == len(data["points"])
    details = {}
    _, modes, _, mass, y, _, clamped = dry_model(read_case(BASE), design=s, metadata=details)
    assert mass == pytest.approx(0.01848744375)
    assert clamped == pytest.approx(65.1539853, rel=1e-5)
    assert details["rig"]["x_cg"] == pytest.approx(0.45307383)
    wing = FiniteWing.from_sections(modes, y, 4, 8, 15)
    p = wing.neutral(11, 65)
    assert p.speed_m_s == pytest.approx(11.1869854, rel=1e-5)
    for scale in (0.98, 1.02):
        q = wing.pole(p.speed_m_s * scale, p.omega_rad_s)
        r = release(wing, q)
        assert r["late"]["growth_per_s"] == pytest.approx(q.growth_per_s, abs=2e-5)
        assert r["max_relative_energy_error"] < 1e-10


def test_check_cell_ids_before_reconstruction():
    archive = json.loads(DEFAULT.read_text())
    ids = archive["sparse_replay"]["seed"]["active_cell_ids"]
    ids.append(ids[-1])
    with pytest.raises(ValueError, match="duplicate"):
        reconstruct(archive)
    ids.pop()
    archive["summary"]["binary_change_from_seed"]["added_cell_ids"].clear()
    with pytest.raises(ValueError, match="exchanges"):
        reconstruct(archive)


def test_reconstruction_and_stability_reject_a_floating_core(tmp_path):
    wing = read_case(BASE)
    wing.pop("kind")
    wing.update(shape=[7, 7, 7])
    mask = skin(wing["shape"])
    center = np.ravel_multi_index((3, 3, 3), wing["shape"])
    record = dict(
        wing=wing,
        case={},
        extra_protected_cell_ids=[],
        protected_cells=int(mask.sum()),
        sparse_replay={k: dict(active_cell_ids=[int(center)]) for k in ("seed", "cut")},
    )
    with pytest.raises(ValueError, match="face-connected"):
        reconstruct(record)
    mask[center] = True
    cells = WingCase(**wing).structural_geometry.cells[mask]
    np.savez(tmp_path / "binary.npz", cells=cells, cell_ids=np.flatnonzero(mask))
    with pytest.raises(ValueError, match="face-connected"):
        verify_designs(tmp_path, tmp_path / "other")


def test_design_sweep_uses_matched_physical_clocks(tmp_path):
    out = tmp_path / "inputs"
    rows = list(commands(out, tmp_path, tmp_path / "cuts", [16, 24], [6, 9], 1))
    assert len(rows) == 36
    assert sum("--design" in cmd for cmd in rows) == 16
    for n in [16, 24]:
        for u in [6, 9]:
            g = case(n, u)
            dt = g["lattice_speed"] * g["chord_m"] / n / u
            assert dt * g["steps"] == pytest.approx(1.0)
            assert dt * g["ramp_steps"] == pytest.approx(0.04)
            assert g["shape"] == [12, 20, 6]
            assert g["mount"]["mass_reference"] == "uncut"
            assert not g["displaced_mass"]


def test_cut_response_plot_uses_unique_matched_controls():
    from tools.cut_response import grouped

    study = json.loads((DEFAULT.parent / "cut-response.json").read_text())
    rows = grouped(study)
    assert len(rows) == 12
    assert all(rows[k]["fit"]["direction"] == "decay" for k in rows if k[2] == 6)
    assert rows["stress", 24, 9]["fit"]["direction"] == "uncertain"
    study["runs"]["extra"] = rows["stress", 24, 9]
    with pytest.raises(ValueError, match="duplicate"):
        grouped(study)
    study["runs"].clear()
    with pytest.raises(ValueError, match="both speeds"):
        grouped(study)
