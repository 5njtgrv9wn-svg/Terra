"""Full-space panel checks use synthetic structural archives and no flow solve."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from terra.layup import clamped_wing
from terra.mesh import compact_mesh, skin
from terra.panel_audit import PanelAudit, audit
from terra.profile import sharp_skin, wall_archive
from terra.solid_archive import material_arrays
from terra.wing import WingCase, build_wing
from tools.panel_audit import main


def case(**kwargs):
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-sharp.json").read_text())
    cfg.pop("kind")
    cfg.update(shape=[5, 5, 4], steps=9, ramp_steps=2, wake_interval=0, snapshots=3)
    return WingCase(**{**cfg, **kwargs})


def model(c, *, hollow=False):
    full = c.structural_geometry
    mask = skin(full.shape) if hollow else np.ones(len(full.cells), bool)
    mesh = compact_mesh(full, np.unique(full.cells[mask]), np.flatnonzero(mask))
    return PanelAudit(mesh, sharp_skin(mesh, c), clamped_wing(c, mesh))


def write(folder, c, p, **updates):
    folder.mkdir(exist_ok=True)
    m, s = p.mesh, p.solid
    arrays = dict(node_ids=m.node_ids, cell_ids=m.cell_ids, points=m.points, cells=m.cells)
    source = folder.name == "source"
    if source:
        cfg = dict(kind="wing", **asdict(c))
        blank = np.zeros((3, *m.points.shape))
        arrays.update(
            faces=p.surface.faces,
            material_ids=np.array([mat.id for mat in s.materials]),
            step=[1, 5, 9],
            force=blank,
            u=blank,
            **wall_archive(p.surface),
        )
        if s.orientations is not None:
            arrays["orientations"] = s.orientations
    else:
        cfg = dict(kind="wing-design")
        arrays.update(fixed=s.fixed, **material_arrays(s))
    (folder / "case.json").write_text(json.dumps(cfg))
    (folder / "status.json").write_text('{"status":"complete","samples":9}')
    name = "fields.npz" if source else "binary.npz"
    np.savez(folder / name, **{**arrays, **updates})
    return folder


@pytest.mark.parametrize(
    "options", [dict(), dict(wall="diffuse", thickness_ratio=0.16), dict(skin_panels=28)]
)
def test_pressure_work_closure_and_full_stress(options):
    p = PanelAudit(*build_wing(case(**options)))
    m, s, f = p.mesh, p.solid, p.unit_load
    a, b, c = p.surface.reference[p.surface.triangles].transpose(1, 0, 2)
    volume = np.sum(a * np.cross(b, c)) / 6
    # Virtual work of an infinitesimal uniform expansion is -p dV.
    assert volume > 0
    assert np.sum(f * m.points) == pytest.approx(-3 * volume, rel=1e-13)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-16)
    np.testing.assert_allclose(np.cross(m.points, f).sum(0), 0, atol=1e-16)
    critical = p.pressure(10)["closure_Pa"]
    assert critical > 0
    assert p.pressure(critical)["minimum"]["ratio"] == pytest.approx(0)
    assert p.static(1.15 * critical * f)["ratio"] == pytest.approx(-0.15, abs=1e-7)
    report = p.pressure(55)
    u = s.static(55 * f)
    assert report["minimum"]["ratio"] == pytest.approx(p.guard(u))
    peak = s.fields(u).peak_von_mises
    assert report["peak_stress"]["von_mises_Pa"] == pytest.approx(peak.max())
    assert report["peak_stress"]["cell_id"] == peak.argmax()
    for bad in (0, -1, True, np.inf, np.nan):
        with pytest.raises(ValueError, match="pressure"):
            p.pressure(bad)


def test_extrapolated_profile_can_control_even_with_ordered_columns(tmp_path):
    c = case(skin_panels=64)
    p = model(c, hollow=True)
    u = np.zeros((3, *p.mesh.points.shape))
    angle = np.deg2rad(c.alpha_deg)
    u[1, p.mesh.indices[-2, 2, -1]] = 0.005 * np.array([np.sin(angle), 0, np.cos(angle)])
    assert p.guard.ratios(u[1]).min() == 1
    with pytest.raises(ValueError, match="profile"):
        p.guard(u[1])
    source = write(tmp_path / "source", c, p, u=u)
    report = audit(source)
    assert not report["positive_clearance"]
    assert report["source_motion"]["first_nonpositive_step"] == 5
    assert report["source_motion"]["minimum"]["kind"] == "profile"
    assert report["static"]["minimum"]["ratio"] == 1
    assert report["target_nodes"] == len(p.mesh.points)
    write(source, c, p, wall_points=p.surface.reference + 0.001)
    with pytest.raises(ValueError, match="wall_points"):
        audit(source)


def test_uniaxial_stress_and_transverse_contraction():
    p = model(case(alpha_deg=0), hollow=True)
    mat = p.solid.materials[0]
    strain = 3e-4
    # Kinematic patch test, with Poisson contraction in both transverse axes.
    u = p.mesh.points * np.array([strain, -mat.nu * strain, -mat.nu * strain])
    result = p.response(u)
    assert result["ratio"] == pytest.approx(1 - mat.nu * strain, abs=1e-13)
    assert result["peak_stress"]["von_mises_Pa"] == pytest.approx(mat.E * strain, rel=1e-11)


def test_full_to_cut_loads_keep_startup_and_original_ids(tmp_path):
    layers = [dict(material="rohacell-31", angle_deg=a) for a in (0, 45, -45, 0)]
    c = case(material=layers)
    dense, cut = model(c), model(c, hollow=True)
    q = cut.pressure(10)["closure_Pa"]
    force = np.array([1.20, 0.25, 0.01])[:, None, None] * q * dense.unit_load
    source = write(tmp_path / "source", c, dense, force=force)
    design = write(tmp_path / "design", c, cut)
    r = audit(source, design)
    assert r["uniform"]["pressure_Pa"] == 0.5 * c.rho_kg_m3 * c.speed_m_s**2
    assert [v["step"] for v in r["snapshots"]] == [1, 5, 9]
    assert [v["static"]["ratio"] for v in r["snapshots"]] == pytest.approx([-0.2, 0.75, 0.99])
    assert r["source_motion"]["minimum"]["ratio"] == 1
    assert r["static"]["first_nonpositive_step"] == 1
    assert not r["positive_clearance"]
    lo, hi = r["static"]["minimum"]["node_ids"]
    assert lo < hi and hi - lo > 1
    assert lo in cut.mesh.node_ids and hi in cut.mesh.node_ids
    response = cut.solid.static(force[0, cut.mesh.node_ids])
    peak = cut.solid.fields(response).peak_von_mises
    measured = r["static"]["peak_stress"]
    assert measured["cell_id"] == cut.mesh.cell_ids[peak.argmax()]
    assert measured["von_mises_Pa"] == pytest.approx(peak.max())
    assert measured["step"] == 1
    assert np.ravel_multi_index(measured["cell_ijk"], c.shape) == measured["cell_id"]


def test_regrown_core_cli_and_no_overwrite(tmp_path):
    c = case()
    cut, dense = model(c, hollow=True), model(c)
    source = write(tmp_path / "source", c, cut, force=np.stack([cut.unit_load] * 3))
    design = write(tmp_path / "design", c, dense)
    path = tmp_path / "report.json"
    argv = [str(source), "--design", str(design), "--pressure-pa", "2", "--out", str(path)]
    main(argv)
    r = json.loads(path.read_text())
    assert r["positive_clearance"]
    assert r["source_nodes"] < r["target_nodes"]
    assert r["uniform"]["pressure_Pa"] == 2
    assert r["static"]["minimum"]["ratio"] == pytest.approx(dense.pressure(1)["minimum"]["ratio"])
    with pytest.raises(SystemExit):
        main(argv)
    assert json.loads(path.read_text()) == r


def test_restart_schedule_and_motion_provenance(tmp_path):
    c = case()
    dense = model(c)
    u = np.zeros((3, *dense.mesh.points.shape))
    u[2, dense.mesh.indices[2, 3, -1], 2] = 1e-6
    source = write(tmp_path / "source", c, dense, step=[4, 6, 9], u=u)
    (source / "status.json").write_text('{"status":"complete","samples":6}')
    r = audit(source)
    assert [row["step"] for row in r["snapshots"]] == [4, 6, 9]
    assert r["source_motion"]["peak_stress"]["step"] == 9
    assert r["source_motion"]["peak_stress"]["von_mises_Pa"] == pytest.approx(
        dense.solid.fields(u[2]).peak_von_mises.max()
    )
    assert r["static"]["peak_stress"]["von_mises_Pa"] == 0


def test_malformed_archives_are_rejected_before_use(tmp_path):
    c = case()
    dense, cut = model(c), model(c, hollow=True)
    m = dense.mesh
    source = write(tmp_path / "source", c, dense)
    design = write(tmp_path / "design", c, cut)
    force = np.zeros((3, *m.points.shape))
    omitted = np.setdiff1d(m.node_ids, cut.mesh.node_ids)
    force[0, omitted[0], 2] = 1e-16
    for bad in (
        dict(force=force),
        dict(step=[5, 5, 9]),
        dict(step=[1, 5]),
        dict(force=force[0]),
        dict(u=np.full_like(force, np.nan)),
        dict(u=np.ones_like(force)),
        dict(node_ids=m.node_ids[::-1]),
        dict(cells=m.cells[::-1]),
        dict(points=m.points + 1e-6),
        dict(faces=dense.surface.faces[::-1]),
    ):
        write(source, c, dense, **bad)
        with pytest.raises(ValueError):
            audit(source, design)
    write(source, c, dense)
    for bad in (
        dict(cell_ids=cut.mesh.cell_ids[::-1]),
        dict(fixed=~cut.solid.fixed),
        dict(enhanced=not cut.solid.enhanced),
        dict(protected=np.zeros(len(cut.mesh.cells), dtype=bool)),
        dict(material_ids=np.repeat("other", len(cut.mesh.cells))),
    ):
        write(design, c, cut, **bad)
        with pytest.raises(ValueError):
            audit(source, design)
    for folder in (design, source):
        write(design, c, cut)
        (folder / "status.json").write_text('{"status":"failed"}')
        with pytest.raises(ValueError, match="completed"):
            audit(source, design)
