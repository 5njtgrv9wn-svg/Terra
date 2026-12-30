"""Shape, modal identification and mirrored hydrofoil transfer checks."""

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from terra.cli import execute
from terra.hydrofoil import (
    INITIAL_M,
    MATERIAL,
    G,
    Gauges,
    Hydrofoil,
    MirrorBoundary,
    dry_solid,
    signal,
    specimen,
    submerged_weight,
    surface,
)


def config(**overrides):
    base = Path(__file__).resolve().parents[1] / "cases" / "hydrofoil.json"
    return dict(json.loads(base.read_text(encoding="utf-8")), **overrides)


def case(**overrides):
    c = config(**overrides)
    c.pop("kind")
    return Hydrofoil(**c)


def test_dimensions_and_invalid_arms():
    c = case()
    opts = c.flow_options
    assert opts["shape"] == (121, 92, 46)
    assert c.reference_force == pytest.approx(5.6)
    assert c.steps * c.dt_s == pytest.approx(0.05)
    assert c.rigid_steps * c.dt_s == pytest.approx(2.0)
    assert c.dx == pytest.approx(0.005)
    np.testing.assert_allclose(opts["origin"], [-0.12, -0.2275, -0.1125])
    with pytest.raises(ValueError, match="multiples"):
        replace(c, cells_per_chord=18)
    with pytest.raises(ValueError, match="still water"):
        replace(c, speed_m_s=0)
    with pytest.raises(ValueError, match="rigid precursor"):
        replace(c, rigid_steps=0, ramp_steps=0)
    with pytest.raises(ValueError, match="profile"):
        replace(c, profile="unrecognized")
    with pytest.raises(ValueError, match="benchmark"):
        replace(c, alpha_deg=14)
    with pytest.raises(ValueError, match="still water"):
        replace(c, confinement="still-channel")


def test_round_tip_and_gauges():
    c = case()
    mesh = specimen(c)
    g = Gauges(c, mesh)
    assert np.ptp(g.x) == pytest.approx(0.07276236, abs=1e-8)
    assert mesh.points[:, 1].max() == pytest.approx(0.146, abs=3e-5)
    tip = mesh.points[mesh.indices[:, -1]]
    np.testing.assert_allclose(tip[:, [0, -1], 1], c.span_m)
    # Each section of the tip is a semicircle bridging the two outer skins.
    centres = 0.5 * (tip[:, 0] + tip[:, -1])
    r = np.linalg.norm(tip - centres[:, None, :], axis=2)
    np.testing.assert_allclose(r, np.broadcast_to(r[:, :1], r.shape), atol=2e-17)

    u = mesh.points[:, 1, None] * g.normal
    np.testing.assert_allclose(g.profile(u), g.normal[2] * np.linspace(0, c.span_m, c.shape[1] + 1))
    assert g.displacement(u)["tip_z_m"] == pytest.approx(g.normal[2] * c.span_m)
    # A positive infinitesimal rotation about +y raises the leading edge.
    rotation = np.cross([0, 0.002, 0], mesh.points)
    assert g.displacement(rotation)["twist_deg"] == pytest.approx(np.rad2deg(0.002))


def test_dry_modes_by_shape_and_gravity():
    c = case(shape=[12, 16, 2])
    mesh = specimen(c)
    solid = dry_solid(mesh)
    probe = Gauges(c, mesh)
    hz, phi = solid.modes(4)
    characteristics = [probe.character(mode) for mode in phi]
    assert [x["character"] for x in characteristics] == ["normal", "torsion", "chordwise", "normal"]
    assert [x["interior_nodes"] for x in characteristics] == [0, 0, 0, 1]
    np.testing.assert_allclose(hz, [103.210, 464.193, 566.240, 629.088], rtol=2e-5)
    np.testing.assert_array_equal(phi[:, mesh.nodes("root")], 0)
    weight = submerged_weight(solid, c.rho_kg_m3)
    expected = -G * solid.volumes.sum() * (MATERIAL.density - c.rho_kg_m3)
    np.testing.assert_allclose(weight.sum(axis=0), [0, 0, expected])
    assert probe.displacement(solid.static(weight))["tip_z_m"] < 0


@pytest.mark.parametrize("wall", ["sharp", "diffuse"])
@pytest.mark.parametrize("mirror_z", [False, True])
def test_mirrored_transfer_and_welded_skin(wall, mirror_z):
    c = case(shape=[10, 8, 4], wall=wall)
    mesh = specimen(c)
    skin = surface(c, mesh)
    boundary = MirrorBoundary(SimpleNamespace(step=1), skin, skin.reference, mirror_z=mirror_z)
    reflected = boundary.positions(skin.reference)
    count = 4 if mirror_z else 2
    if mirror_z:
        a, b = np.split(reflected, 2)
        np.testing.assert_allclose(a[:, 2] + b[:, 2], 0.23)
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
    rng = np.random.default_rng(3573)
    velocity = rng.normal(size=mesh.points.shape)
    velocity[mesh.nodes("root")] = 0
    load = rng.normal(size=reflected.shape)
    nodal = skin.distribute(boundary.fold(load))
    assert np.sum(nodal * velocity) == pytest.approx(
        np.sum(load * boundary.reflect(skin.H @ velocity)) / count
    )
    axes = [0] if mirror_z else [0, 2]
    np.testing.assert_allclose(nodal.sum(axis=0)[axes], load.sum(axis=0)[axes] / count)
    if wall == "sharp":
        # Every directed edge occurs once, including seams at the weld.
        tri = boundary.triangles
        edges = np.vstack([tri[:, [i, (i + 1) % 3]] for i in range(3)])
        assert len(np.unique(edges, axis=0)) == len(edges)
        assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))
        a, b, d = reflected[tri].transpose(1, 0, 2)
        areas = np.cross(b - a, d - a) / 2
        np.testing.assert_allclose(areas.sum(axis=0), 0, atol=1e-15)
        assert np.sum(areas * a) / (3 * count) == pytest.approx(
            dry_solid(mesh).volumes.sum(), rel=0.01
        )
    else:
        assert len(reflected) == count * skin.count


def test_timing_is_distinct_from_short_spectrum_bins():
    t = np.arange(1, 1001) * 50e-6
    values = 0.008 - 2e-5 * np.cos(2 * np.pi * 63.7 * t)
    report = signal(values, 50e-6)
    assert report["bin_Hz"] == pytest.approx(60)
    assert report["bin_width_Hz"] == pytest.approx(20)
    assert report["peak_Hz"] == pytest.approx(63.7, rel=1e-6)
    assert report["peaks_s"][0] == pytest.approx(0.5 / 63.7, rel=1e-6)
    assert signal(np.zeros_like(t), 50e-6)["peak_Hz"] is None
    assert signal(values[:5], 50e-6)["peak_Hz"] is None


def test_control_matrix_preserves_physical_durations_and_acoustic_speed():
    from tools.hydrofoil import configurations

    arms = configurations(5)
    assert arms["moving"] == config(threads=5)
    for phase, duration in [("still", 0.1), ("moving", 0.05)]:
        for suffix in ("-8", "", "-24", "-half-dt"):
            raw = arms[phase + suffix]
            c = Hydrofoil(**{k: v for k, v in raw.items() if k != "kind"})
            assert c.steps * c.dt_s == pytest.approx(duration)
            assert c.rigid_steps * c.dt_s == pytest.approx(2 * c.speed_m_s)
            assert c.dt_s / c.dx == pytest.approx(0.005 if suffix == "-half-dt" else 0.01)
            assert c.threads == (1 if suffix == "-8" else 5)


def test_audit_crossings_and_dft_scaling():
    from tools.hydrofoil import _crossings, _spectrum

    dt = 50e-6
    t = np.arange(1, 2001) * dt
    z = 2e-5 * np.sin(2 * np.pi * 60 * t)
    crossing = _crossings(t, z)
    assert 1 / np.diff(crossing).mean() == pytest.approx(60, rel=1e-6)
    coeff = _spectrum(9 + z, dt)
    assert coeff["dominant_Hz"] == 60
    assert coeff["amplitude_60_Hz"] == pytest.approx(2e-5)
    assert coeff["amplitude_280_Hz"] < 1e-12


def test_comparison_rejects_pilots_and_short_histories(tmp_path):
    from tools.hydrofoil import compare, configurations

    arms = configurations()
    path = tmp_path / "case.json"
    path.write_text(json.dumps(arms["pilot-still"]))
    with pytest.raises(ValueError, match="must match still"):
        compare(tmp_path, tmp_path, tmp_path)
    path.write_text(json.dumps(arms["still"]))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":14}')
    with pytest.raises(ValueError, match="incomplete history"):
        compare(tmp_path, tmp_path, tmp_path)


@pytest.mark.parametrize("n", [24, 32])
def test_matching_refined_comparisons(tmp_path, n):
    from tools.hydrofoil import compare, configurations

    cfg = configurations()
    folders = []
    for label in (f"still-{n}", f"still-{n}-half-dt", f"moving-{n}"):
        p = tmp_path / label
        p.mkdir()
        folders.append(p)
        record = cfg[label]
        (p / "case.json").write_text(json.dumps(record))
        (p / "status.json").write_text(json.dumps(dict(status="complete", samples=record["steps"])))
        data = dict(immersed_first_Hz=54.6, dry_first_Hz=101.9, peak_frequency_error_fraction=-0.09)
        if "moving" in label:
            data.update(
                precursor=dict(from_1s_to_2s=dict(CL=dict(mean=0.39), CD=dict(mean=0.20))),
                vertical=dict(bin_Hz=60, peak_Hz=55.2),
                peak_amplitude_error_fraction=0.10,
                peak_time_error_fraction=0.25,
            )
        (p / "summary.json").write_text(json.dumps(data))
    q = compare(*folders, level=n)
    assert q["checks"] == dict(
        still_frequency=True,
        still_time_step=True,
        rigid_lift=False,
        rigid_drag=True,
        peak_height=True,
        peak_time=False,
        motion_frequency=True,
    )
    with pytest.raises(ValueError, match="matched levels"):
        compare(*folders, level=8)
    with pytest.raises(ValueError, match="must match still"):
        compare(*folders)
    with pytest.raises(ValueError, match="half-dt"):
        compare(folders[0], folders[0], folders[2], level=n)


def require_astra():
    astra = pytest.importorskip("astra_les")
    if not hasattr(astra.Flow, "trial_surface"):
        pytest.skip("need ASTRA with sharp link boundaries")
    return astra


def tiny(**options):
    baseline = config(
        shape=[8, 8, 2],
        cells_per_chord=8,
        steps=4,
        snapshots=2,
        rigid_steps=5,
        ramp_steps=3,
        threads=1,
    )
    return dict(baseline, **options)


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["sharp", "diffuse"])
def test_still_release_and_viewer(tmp_path, wall):
    require_astra()
    from terra.viewer import model
    from tools.hydrofoil import audit

    raw = tiny(
        wall=wall, net_weight=False, speed_m_s=0, rigid_steps=0, ramp_steps=0, paired_rigid=False
    )
    path = tmp_path / "still"
    summary = execute(raw, path)
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata["release_deflection_m"] == pytest.approx(INITIAL_M)
    assert metadata["effective_mass_kg"] / metadata["structural_mass_kg"] == pytest.approx(
        1 if wall == "sharp" else 1 - 1000 / MATERIAL.density
    )
    assert 0 < summary["peak_abs_z_m"] < INITIAL_M
    assert summary["max_ratio"] <= 1
    assert summary["max_energy_error_J"] < 1e-14
    assert ("total_links" in summary) == (wall == "sharp")
    assert ("max_slip_rms_m_s" in summary) == (wall == "diffuse")
    with np.load(path / "fields.npz") as data:
        assert data["pressure"].shape == (2, 61, 23)
        assert np.isfinite(data["bulk_gauge_pressure_Pa"]).all()
    view = model(path)
    assert len(view["times"]) == 2
    assert view["flow"]["y"] == pytest.approx(metadata["slice_y_m"])
    diagnostics = audit(path)
    assert diagnostics["samples"] == 4
    assert 0 < diagnostics["plate_strip"]["frequency_Hz"] < summary["dry_first_Hz"]
    assert "crossing_Hz" not in diagnostics


@pytest.mark.astra
def test_paired_rigid_from_same_state(tmp_path):
    astra = require_astra()
    path = tmp_path / "moving"
    raw = tiny()
    report = execute(raw, path)
    assert report["control"]["steps"] == raw["steps"]
    assert report["max_ratio"] <= 1
    with (path / "control.csv").open() as stream:
        control = list(csv.DictReader(stream))
    with (path / "history.csv").open() as stream:
        active = list(csv.DictReader(stream))
    assert int(active[0]["fluid_step"]) == raw["rigid_steps"] + 1
    assert active[0]["time_s"] == control[0]["time_s"]
    assert len(active) == len(control) == raw["steps"]
    c = Hydrofoil(**{k: v for k, v in raw.items() if k != "kind"})
    skin = surface(c, specimen(c))
    with astra.Flow.load(path / "release.npz") as fluid:
        wall = MirrorBoundary(fluid, skin, skin.reference)
        assert fluid.step == raw["rigid_steps"]
        initial = np.load(path / "release_load.npy")
        np.testing.assert_allclose(
            initial.sum(axis=0)[[0, 2]],
            np.array(fluid.diagnostics()["force"])[[0, 2]] / 2,
            atol=1e-12,
        )
        f = wall.trial(skin.reference, np.zeros_like(skin.reference), skin.area)
        wall.rollback()
        assert fluid.step == raw["rigid_steps"]
        assert f[:, 2].sum() == pytest.approx(float(control[0]["lift_N"]), abs=1e-12)


@pytest.mark.astra
@pytest.mark.parametrize(
    "control,mode",
    [("still-open", "open"), ("still-channel", "channel"), ("mirror-z", "radiation")],
)
def test_still_wall_controls(tmp_path, control, mode):
    require_astra()
    raw = tiny(
        speed_m_s=0,
        net_weight=False,
        rigid_steps=0,
        ramp_steps=0,
        paired_rigid=False,
        confinement=control,
    )
    path = tmp_path / "run"
    report = execute(raw, path)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["astra"]["boundary"] == mode
    assert report["max_lattice_mach"] < 0.1
    assert meta["mirrored_specimens"] == (4 if control == "mirror-z" else 2)
    assert report["max_y_seam_normal_m_s"] < 1e-8
    if control == "mirror-z":
        assert report["max_z_seam_normal_m_s"] < 1e-8
        assert meta["astra"]["shape"][2] == 46
    with np.load(path / "fields.npz") as data:
        assert data["pressure"].shape == (2, 61, 23)


@pytest.mark.astra
@pytest.mark.parametrize("control", ["periodic-z", "mirror-z"])
def test_release_reuses_precursor_and_matches_fresh_run(tmp_path, control):
    require_astra()
    from tools.hydrofoil import audit, release

    baseline = tmp_path / "baseline"
    branch = tmp_path / "branch"
    fresh = tmp_path / "fresh"
    cfg = tiny(confinement=control)
    execute(cfg, baseline)
    release(baseline, branch)
    execute(dict(cfg, net_weight=False), fresh)
    assert audit(branch)["motion_change_CL"] == pytest.approx(
        audit(fresh)["motion_change_CL"], rel=1e-9, abs=1e-11
    )
    assert (branch / "control.csv").read_bytes() == (fresh / "control.csv").read_bytes()
    with np.load(branch / "fields.npz") as a, np.load(fresh / "fields.npz") as b:
        for key in ("u", "force", "pressure"):
            np.testing.assert_allclose(a[key], b[key], atol=2e-12, rtol=1e-11)
    with pytest.raises(ValueError, match="submerged weight"):
        release(branch, tmp_path / "invalid")
    # Guard against a changed geometry even if the case hash were missing.
    meta = json.loads((baseline / "metadata.json").read_text())
    meta.pop("case_sha256")
    (baseline / "metadata.json").write_text(json.dumps(meta))
    (baseline / "case.json").write_text(json.dumps(dict(cfg, profile="nominal")))
    with pytest.raises(ValueError, match="geometry|basis|modes"):
        release(baseline, tmp_path / "invalid")
    (baseline / "case.json").write_text(json.dumps(cfg))
    with (baseline / "release.npz").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        release(baseline, tmp_path / "invalid")
