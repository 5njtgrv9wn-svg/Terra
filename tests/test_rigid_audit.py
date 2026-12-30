"""Manufactured inputs for the Pandi–Mittal postprocessor. No fluid runs."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.rigid_audit import (
    check_fields,
    cycles,
    history,
    method,
    moments,
    section_upwash,
    selected,
    skin_checks,
    skin_volume,
    spectrum,
    validate,
)


def config():
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "cases" / "section.json").read_text())


def test_quarter_spectrum_noninteger_cycles():
    dt = 12 / 6400
    t = np.arange(6400) * dt
    psi = 2 * np.pi * 8.7 * t / 12 + 0.2
    x = np.column_stack([0.61 + 0.12 * np.sin(psi), 0.25 + 0.03 * np.sin(2 * psi)])
    s = spectrum(x, x, np.cos(psi), 3 * t + np.sin(psi), dt, 1.0, True)
    assert s["shared_peak"]
    assert (s["CL_bin"], s["wake_bin"], s["CD_bin"]) == (9, 9, 17)
    assert s["St"] == pytest.approx(0.75)
    assert s["St_crossing"] == pytest.approx(8.7 / 12)
    assert s["complete"] >= 7
    np.testing.assert_allclose(
        moments(x) + s["whole_cycles_minus_quarter"],
        [0.61, 0.25, 0.12 / np.sqrt(2), 0.03 / np.sqrt(2)],
        atol=7e-7,
    )
    mismatch = spectrum(x, x, np.sin(2 * psi), np.sin(psi), dt, 1.0, True)
    assert not mismatch["shared_peak"]
    assert cycles(np.zeros_like(x), dt) == {"complete": 0}


def test_protocol_and_reference_area():
    c = config()
    meta = {
        "reference_area_m2": 0.08 * 0.005,
        "astra": dict(
            dx=0.005,
            dt=4e-5,
            rho=1.2,
            nu=0.0006,
            shape=[145, 1, 80],
            cs=0,
            origin=[-0.2, 0.0025, -0.1975],
            velocity=[7.5, 0, 0],
            boundary="radiation",
            collision="recursive",
            ramp_steps=1600,
            ib_iterations=6,
        ),
    }
    assert validate(c, meta, "section") == pytest.approx((0.08, 7.5, 0.0004, 4e-5))
    assert (
        method(dict(c, wall="sharp", lattice_speed=0.03, steps=25600), "section")
        == "sharp Ulat 0.03"
    )
    with pytest.raises(ValueError, match="geometry"):
        validate(dict(c, cs=0.1), meta, "section")
    with pytest.raises(ValueError, match="duration"):
        validate(dict(c, steps=12799), meta, "section")
    with pytest.raises(ValueError, match="disagree"):
        validate(c, dict(meta, reference_area_m2=0.08 * 0.2), "section")


def test_nodal_sum_end_faces_and_torque(tmp_path):
    # Two pairs of nodes, duplicated one unit along the span. Only the
    # nonzero load contributes 2*0.0595 + 3*(0.25-0.0005) about the pivot.
    c = dict(chord_m=1, steps=1, alpha_deg=0, periodic_span=True)
    points = [[x, y, z] for y in (0, 1) for x in (0.0005, 0.997) for z in (0.0595, -0.0595)]
    loads = np.zeros((1, 8, 3))
    loads[0, 0] = [2, 0, 3]
    h = dict(lift_N=np.array([3]), drag_N=np.array([2]), CM=np.array([0.8675]))
    f = tmp_path / "fields.npz"
    data = dict(step=[1], points=points, force=loads)
    np.savez(f, **data, faces=[[0, 4, 6, 2]])
    assert check_fields(f, h, c, 1, 1)["max_nodal_CM_error"] < 1e-15
    with pytest.raises(ValueError, match="reactions"):
        check_fields(f, dict(h, CM=-h["CM"]), c, 1, 1)
    np.savez(f, **data, faces=[[0, 1, 3, 2]])
    with pytest.raises(ValueError, match="tip"):
        check_fields(f, h, c, 1, 1)


def test_select_completed_controls_and_check_time(tmp_path):
    for name, status in [
        ("pilot-section-16", "complete"),
        ("link-section-96", "running"),
        ("link-section-64", "complete"),
    ]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "case.json").write_text(json.dumps(config()))
        (directory / "status.json").write_text(json.dumps({"status": status}))
    assert [p.name for p in selected(tmp_path, "section")] == ["link-section-64"]
    p = tmp_path / "history.csv"
    p.write_text(
        "step,time_s,lift_N,drag_N,CL,CD,CM,wake_z_m_s,upper_p_Pa,links,fallback_links,upstream_z_m_s,volume_m3,wall_mass_error_kg,wall_mass_correction_kg\n"
        "1,0.1,1,2,3,4,5,6,7,8,0,1,1,0,0\n2,0.2,1,2,3,4,5,6,7,8,0,1,1,0,0\n"
    )
    c = dict(steps=2, wall="sharp")
    with pytest.raises(ValueError, match="sampling"):
        history(p, c, 0.2)
    np.testing.assert_array_equal(history(p, c, 0.1)["lift_N"], [1, 1])


def test_periodic_row_sums_images_and_restores_upstream_flow():
    # Explicit sum of Biot–Savart velocities for symmetric image pairs.
    h, d, cl = 5, 0.75, 0.647
    images = np.arange(1, 50001)
    velocity = cl / (4 * np.pi) * (1 / d + 2 * np.sum(d / (d * d + (h * images) ** 2)))
    assert section_upwash(h, cl) == pytest.approx(velocity - cl / (4 * h), abs=1e-7)
    assert section_upwash(h, cl, distance=100 * h) == pytest.approx(0, abs=1e-12)
    assert section_upwash(1e7, cl) == pytest.approx(cl / (4 * np.pi * d), rel=1e-6)


@pytest.mark.parametrize("periodic", [True, False])
def test_independent_skin_volume_and_transfer(periodic):
    points = np.array(
        [[x, y, z] for y in (0, 1) for x, z in ((0, 0), (1, 0), (1, 0.25), (0, 0.25))]
    )
    quads = np.array([[i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4] for i in range(4)])
    tri = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    if not periodic:
        tri = np.vstack((tri, [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]))
    assert skin_volume(points + [2, 3, 4], tri) == pytest.approx(0.25)
    f = dict(
        points=points,
        wall_points=points,
        wall_triangles=tri,
        wall_map_data=np.ones(8),
        wall_map_indices=np.arange(8),
        wall_map_indptr=np.arange(9),
    )
    c = dict(chord_m=1, alpha_deg=0, periodic_span=periodic, skin_panels=2)
    h = dict(volume_m3=np.full(3, 0.25))
    assert skin_checks(f, c, h, 1)["map_position_error_m"] == 0
    with pytest.raises(ValueError, match="volume"):
        skin_checks(f, c, dict(volume_m3=[0.22]), 1)
    with pytest.raises(ValueError, match="rigid"):
        skin_checks(dict(f, wall_map_data=np.zeros(8)), c, h, 1)


def test_distinguish_experimental_wall_and_local_refinement():
    c = config()
    label = method(c, "section")
    v = dict(c, surface_scheme="cut_volume")
    w = dict(c, fine_box=[[12, 0, 12], [144, 0, 68]])
    assert len({label, method(v, "section"), method(w, "section")}) == 3
    for trial in [v, w]:
        with pytest.raises(ValueError, match="metadata"):
            validate(trial, {"astra": {}}, "section")


def test_mass_variants_require_both_source_digests():
    from tools.rigid_audit import MASS_CONTROLS

    c = dict(config(), wall="sharp")
    labels = set()
    for (surface, flow), name in MASS_CONTROLS.items():
        pair = {"surface.h": surface, "flow.cpp": flow}
        label = method(c, "section", pair)
        assert name in label
        labels.add(label)
        assert method(c, "section", {"surface.h": surface}) == method(c, "section")
        assert method(c, "section", {"flow.cpp": flow}) == method(c, "section")
    assert len(labels) == 3
