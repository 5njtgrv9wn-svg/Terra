import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from terra.flutter import elastic_wing
from terra.output import Run
from terra.wing import WingCase, build_wing, run_wing


def case():
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "cases" / "wing-small.json").read_text()
    )
    config.pop("kind")
    return config


def test_outlet_diagnostics(tmp_path):
    from terra.study import estimate

    cfg = dict(
        case(), kind="wing", boundary="open", gust_amplitude_m_s=0.01, gust_frequency_Hz=37.5
    )
    open_box = estimate(cfg)
    sound = cfg["speed_m_s"] / (np.sqrt(3) * cfg["lattice_speed"])
    length = open_box["dx_m"] * (open_box["shape"][0] - 1)
    assert open_box["axial_quarter_wave_Hz"] == pytest.approx(sound / (4 * length))
    assert open_box["gust_to_quarter_wave_ratio"] == pytest.approx(37.5 * 4 * length / sound)
    radiation = dict(cfg, boundary="radiation")
    radiating = estimate(radiation)
    assert "axial_quarter_wave_Hz" not in radiating
    _, ny, nz = open_box["shape"]
    assert radiating["native_grid_bytes"] == open_box["native_grid_bytes"] + 64 * ny * nz
    (tmp_path / "case.json").write_text(json.dumps(cfg))
    (tmp_path / "status.json").write_text('{"status":"complete","samples":10,"elapsed_s":2}')
    with pytest.raises(ValueError, match="pilot"):
        estimate(radiation, tmp_path)
    with pytest.raises(ValueError, match="boundary"):
        estimate(dict(cfg, boundary="bad"))


def test_mass_and_modal_projection():
    config = case()
    config.update(alpha_deg=0.0, shape=[6, 9, 3])
    c = WingCase(**config)
    mesh, surface, solid = build_wing(c)
    assert (solid.mass / solid.volumes.sum()) == pytest.approx(
        solid.materials[0].density - c.rho_kg_m3
    )
    assert np.linalg.norm(surface.pressure(1.0).sum(axis=0)) < 1e-15
    modes = solid.modes(5)
    strips = elastic_wing(mesh, modes, c.rho_kg_m3, chord=c.chord_m)
    assert strips.M[0, 0] > 1
    assert strips.state_matrix(7.0).shape == (20, 20)
    assert asdict(c)["modes"] == 6


def test_section_metrics_separate_solid_and_fluid_refinement():
    from dataclasses import replace

    from terra.study import section_resolution

    c = WingCase(**case())
    coarse = section_resolution(c)
    assert coarse["chord_fraction_thinner_than_3_cells"] == pytest.approx(1)
    assert coarse["relative_area_error"] < 0
    fine = section_resolution(replace(c, shape=(32, 12, 4)))
    assert abs(fine["relative_area_error"]) < 0.1 * abs(coarse["relative_area_error"])
    refined = section_resolution(replace(c, cells_per_chord=64))
    assert 0 < refined["chord_fraction_thinner_than_3_cells"] < 1
    assert refined["section_area_m2"] == coarse["section_area_m2"]
    _, _, solid = build_wing(c)
    assert solid.volumes.sum() == pytest.approx(coarse["section_area_m2"] * c.span_m)


@pytest.mark.parametrize("name", ["wing", "wing-composite"])
def test_damping_uses_dry_specimen_and_screen(name):
    from terra.study import screen
    from terra.wing import _dry_frequency

    raw = json.loads((Path(__file__).resolve().parents[1] / "cases" / (name + ".json")).read_text())
    raw.update(shape=[5, 6, 6], alpha_deg=0.0, modes=3)
    s = screen(raw, 1.0, 2.0, 2)
    raw.pop("kind")
    c = WingCase(**raw)
    _, _, solid = build_wing(c)
    f = _dry_frequency(c, solid, solid.modes(3)[0][0])
    assert f == pytest.approx(s["dry_clamped_first_Hz"], rel=1e-6)
    assert 2 * c.zeta_first / (2 * np.pi * f) == pytest.approx(s["rayleigh_s"], rel=1e-6)


def test_interior_inertia_resultants_and_sign():
    from dataclasses import replace

    from terra.wing import _displaced_inertia

    c = WingCase(**case())
    mesh, _, solid = build_wing(c)
    D = _displaced_inertia(c, solid)
    assert _displaced_inertia(replace(c, displaced_mass=False), solid) is None
    acc = np.ones_like(mesh.points) * [0.3, 1.0, -4.0]
    np.testing.assert_allclose((D @ acc.ravel())[:3], solid.volumes.sum() * c.rho_kg_m3 * acc[0])
    # Random acceleration on a layered specimen. Compare with the exact
    # difference of physical and effective mass matrices.
    c = replace(
        c,
        shape=[5, 6, 4],
        material=[
            {"material": name, "angle_deg": 0.0}
            for name in ["t300-weave", "rohacell-31", "rohacell-31", "t300-weave"]
        ],
    )
    mesh, _, solid = build_wing(c)
    _, _, dry = build_wing(replace(c, displaced_mass=False))
    acc = np.random.default_rng(45).standard_normal(mesh.points.shape)
    fluid = ((dry.M - solid.M) @ acc.ravel()).reshape(-1, 3)
    moment = np.cross(mesh.points - [0.25 * c.chord_m, 0, 0], fluid).sum(axis=0)
    np.testing.assert_allclose(
        _displaced_inertia(c, solid) @ acc.ravel(), np.r_[fluid.sum(axis=0), moment], rtol=1e-8
    )


@pytest.mark.astra
def test_restart_and_rollback(tmp_path, monkeypatch):
    pytest.importorskip("astra_les")
    cfg = case()
    cfg.update(steps=24, snapshots=2, checkpoint_every=12, ramp_steps=10, threads=1)

    def solve(name, settings, source=None):
        path = tmp_path / name
        with Run(path, settings) as run:
            score = run_wing(settings, run, restart=source)
            assert score["max_ratio"] <= 1.0
            assert score["peak_tip_m"] > 0.0
        return path

    whole = solve("all", cfg)
    first = solve("part", dict(cfg, steps=12))
    second = solve("rest", cfg, first / "restart")
    for key in ("u", "v", "a", "force", "pressure", "nu_sgs"):
        with np.load(whole / "fields.npz") as a, np.load(second / "fields.npz") as b:
            np.testing.assert_array_equal(a[key][-1], b[key][-1])
    with pytest.raises(ValueError, match="incompatible"):
        solve("bad", dict(cfg, alpha_deg=2.0), first / "restart")
    with monkeypatch.context() as m:
        m.setattr("terra.wing._RESTART_SCHEME", -1)
        with pytest.raises(ValueError, match="incompatible"):
            solve("other_scheme", cfg, first / "restart")
    (first / "restart" / "000000012-solid.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        solve("corrupt", cfg, first / "restart")


@pytest.mark.astra
def test_rigid_baseline_and_mounted_restart(tmp_path):
    astra = pytest.importorskip("astra_les")
    from terra.cli import execute
    from terra.study import estimate

    settings = case()
    settings.update(steps=12, snapshots=2, ramp_steps=5, threads=1)
    fixed = dict(settings, kind="rigid-wing")
    for key in ("material", "controls", "modes", "zeta_first"):
        fixed.pop(key)
    result = execute(fixed, tmp_path / "rigid")
    size = estimate(fixed)
    assert size["native_grid_bytes"] == astra.Flow.grid_bytes(size["shape"], size["boundary"])
    assert result["mean_CD"] != 0 and np.isfinite(result["mean_CL"])
    two = execute(dict(fixed, steps=2), tmp_path / "two")
    assert "change_CL" not in two and two["ramp_in_window"]
    settings.update(
        alpha_deg=0.0,
        checkpoint_every=6,
        kind="wing",
        mount=dict(
            x_ea=0.4,
            x_cg=0.45,
            radius_b=0.5,
            mass_ratio=20.0,
            plunge_Hz=6.4,
            pitch_Hz=16.0,
            damping=0.002,
        ),
    )
    execute(settings, tmp_path / "whole")
    from terra.response import analyze

    diagnostic = analyze(tmp_path / "whole", after=0.0)
    assert sum(diagnostic["work_by_coordinate_J"].values()) == pytest.approx(
        diagnostic["fluid_work_J"], abs=1e-20
    )
    mounted = np.genfromtxt(tmp_path / "whole" / "history.csv", delimiter=",", names=True)
    np.testing.assert_allclose(mounted["generalized_plunge_J"], -0.04 * mounted["lift_N"])
    w = diagnostic["interface_work"]
    assert w["max_projection_gain_J"] < 1.0e-12
    assert w["projection_change_J"] < 0.0
    corrected = w["endpoint_body_J"] + w["corrected_velocity_J"]
    assert w["time_quadrature_difference_J"] + corrected == pytest.approx(
        diagnostic["fluid_work_J"], abs=1e-18
    )
    execute(dict(settings, steps=6), tmp_path / "half")
    execute(settings, tmp_path / "rest", restart=tmp_path / "half" / "restart")
    with (tmp_path / "whole" / "history.csv").open() as f:
        rows = f.readlines()
    with (tmp_path / "rest" / "history.csv").open() as f:
        other = f.readlines()
    assert "pitch_deg" in rows[0]
    # Energy is measured relative to the segment's starting state.
    for a, b in zip(rows[-6:], other[1:]):
        np.testing.assert_allclose(
            np.fromstring(a, sep=",")[:-1], np.fromstring(b, sep=",")[:-1], rtol=1e-11, atol=1.0e-16
        )


def test_wing_layup_mass_and_rotation():
    c = json.loads(
        (Path(__file__).resolve().parents[1] / "cases" / "wing-composite.json").read_text()
    )
    c.pop("kind")
    c.update(shape=[5, 6, 6])
    mesh, _, solid = build_wing(WingCase(**c))
    rho = (1430.0 * 2 + 48.0 * 4) / 6
    assert solid.mass / solid.volumes.sum() == pytest.approx(rho - c["rho_kg_m3"])
    t = np.radians(c["alpha_deg"])
    np.testing.assert_allclose(solid.orientations[0, :, 0], [0.0, 1.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(
        solid.orientations[1, :, 0], [-np.cos(t), 0.0, np.sin(t)], atol=1e-14
    )
    assert solid.materials[-1].id == "t300-weave"
    assert solid.materials[-2].id == "nomex-eca-r-48"
    assert mesh.shape == (5, 6, 6)
    with pytest.raises(ValueError, match="through-thickness"):
        build_wing(WingCase(**dict(c, material=c["material"][:-1])))


def test_viewer_reports_physical_dry_mode_or_support_mode():
    from terra.viewer import _first_frequency

    meta = dict(frequencies_Hz=[73.2])
    assert _first_frequency(meta) == ["Basis mode 1", "73.2 Hz"]
    meta["dry_clamped_first_Hz"] = 71.73738
    assert _first_frequency(meta) == ["Dry mode 1", "71.7 Hz"]
    meta["mounted_frequencies_Hz"] = [4.108]
    assert _first_frequency(meta) == ["Mounted mode 1", "4.11 Hz"]
    meta.update(frequencies_Hz=[], dry_clamped_first_Hz=None)
    assert _first_frequency(meta) == ["Mounted mode 1", "4.11 Hz"]
