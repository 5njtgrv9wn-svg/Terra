"""Physical exchanges, direct reference solves and native design replay checks."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label

from terra import viewer
from terra.harmonic_design import tip_measurement
from terra.layup import clamped_wing
from terra.mesh import compact_mesh, skin
from terra.output import save_json, sha256
from terra.panel_audit import audit
from terra.sharp import Skin
from terra.solid_archive import material_arrays
from terra.stress_design import StressControls, _proposals, _solve, run_design
from terra.wing import WingCase, build_wing
from terra.wing_clearance import retained
from tools.stress_design import main


def specimen(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "cases/wing-sharp.json").read_text())
    cfg.update(shape=[6, 10, 4], snapshots=17)
    source, seed = tmp_path / "source", tmp_path / "seed"
    source.mkdir()
    seed.mkdir()
    save_json(source / "case.json", cfg)
    cfg.pop("kind")
    c = WingCase(**cfg)
    full = c.structural_geometry
    # Two posts near the root. The pressure couple acts at midspan.
    protected = skin(full.shape)
    keep = protected.reshape(full.shape).copy()
    keep[2, 1] = keep[3, 2] = True
    ids = np.flatnonzero(keep)
    m = compact_mesh(full, np.unique(full.cells[ids]), ids)
    cut = clamped_wing(c, m)
    save_json(
        seed / "case.json",
        dict(
            kind="wing-design",
            # These two diagonal posts intentionally meet at an edge.
            design=dict(
                volume_fraction=0.95, filter_radius_m=0.006, iterations=1, boundary="audit"
            ),
        ),
    )
    save_json(seed / "status.json", dict(status="complete"))
    np.savez(
        seed / "binary.npz",
        points=m.points,
        cells=m.cells,
        node_ids=m.node_ids,
        cell_ids=m.cell_ids,
        fixed=cut.fixed,
        protected=protected[ids],
        **material_arrays(cut),
    )
    np.savez(
        seed / "evolution.npz",
        points=full.points,
        cells=full.cells,
        protected=protected,
        density=keep.reshape(1, -1).astype(float),
    )
    step = np.linspace(1, c.steps, c.snapshots, dtype=int)
    probe = tip_measurement(c, full)
    loads = 1e-4 * np.sin(2 * np.pi * c.gust_frequency_Hz * c.dt * step)[:, None, None] * probe
    normal = np.array([np.sin(np.deg2rad(c.alpha_deg)), 0, np.cos(np.deg2rad(c.alpha_deg))])
    lo, hi = full.indices[3, 5, [0, -1]]
    loads[1, lo] += 0.05 * normal
    loads[1, hi] -= 0.05 * normal
    save_json(source / "status.json", dict(status="complete", samples=c.steps))
    save_json(source / "metadata.json", dict(rayleigh_s=6e-5))
    np.savez(
        source / "fields.npz",
        points=full.points,
        cells=full.cells,
        faces=Skin(full).faces,
        node_ids=np.arange(len(full.points)),
        cell_ids=np.arange(len(full.cells)),
        material_ids=np.repeat(c.material, len(full.cells)),
        force=loads,
        step=step,
        u=np.zeros_like(loads),
    )
    np.savez(
        source / "harmonic-load.npz",
        load_N=(1e-4 * probe).astype(complex),
        dt_s=c.dt,
        frequency_Hz=c.gust_frequency_Hz,
        first_step=c.steps // 2 + 1,
        last_step=c.steps,
        samples=c.steps // 2,
        variation_squared_N2=1e-4,
        residual_squared_N2=0.0,
        sum_squared_N2=1e-4,
    )
    return c, source, seed


def historical_cut(c, path):
    with pytest.warns(RuntimeWarning, match="Historical audit.*non-manifold"):
        return build_wing(c, path)


def test_banded_matches_direct_full_and_cut(tmp_path):
    c, _, seed = specimen(tmp_path)
    rng = np.random.default_rng(718)
    for design in (None, seed):
        mesh, _, solid = build_wing(c) if design is None else historical_cut(c, design)
        f = rng.standard_normal((4, *mesh.points.shape))
        f[-1] = 0
        u, residual = _solve(mesh, solid, f)
        assert residual < 1e-8
        independent = np.stack([solid.static(load) for load in f])
        assert np.linalg.norm(u - independent) / np.linalg.norm(u) < 1e-8
        assert not u[:, solid.fixed].any()


def test_proposals_respect_webs_load_pads_and_late_cell_energy():
    shape = (8, 11, 6)
    p = retained(shape, [6], [4]).reshape(shape)
    p[3, 1, 1] = True
    mask = p.copy()
    mask[3, 1:4] = True
    # The destination is partially full and the donor must receive this stack.
    mask[3, 7, [1, 4]] = True
    peak = np.zeros(shape)
    peak[0, 9, 0] = 100
    work = np.ones(shape)
    work[3, 2] = 0.2
    locked = np.zeros(shape[:2], bool)
    options = list(_proposals(mask, p, locked, peak, work, 0.75))
    assert len(options) == 1
    move, out = options[0]
    assert move == (3, 2, 7)
    assert np.array_equal(out[3, 2], mask[3, 7])
    assert out[p].all() and label(out)[1] == 1
    assert np.array_equal(mask.sum(axis=1), out.sum(axis=1))
    locked[3, 2:4] = True
    assert not list(_proposals(mask, p, locked, peak, work, 0.75))


def test_physical_search_archive_and_replay(tmp_path):
    c, source, seed = specimen(tmp_path)
    out = tmp_path / "result"
    config = tmp_path / "control.json"
    save_json(config, dict(kind="wing-stress", steps=[500, 4500, 6500], max_moves=2))
    args = ["--case", str(config), "--seed", str(seed), "--source", str(source), "--out", str(out)]
    main(args)
    summary = json.loads((out / "summary.json").read_text())
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["seed_binary_sha256"] == sha256(seed / "binary.npz")
    assert meta["seed_sha256"] == sha256(seed / "evolution.npz")
    assert 0 < summary["moves"] <= 2
    start, end = summary["all_snapshots"][0], summary["all_snapshots"][-1]
    assert end["peak_stress_Pa"] < start["peak_stress_Pa"]
    check = audit(source, out)
    assert check["positive_clearance"]
    assert check["static"]["peak_stress"]["von_mises_Pa"] == pytest.approx(
        end["peak_stress_Pa"], rel=1e-8
    )
    with np.load(out / "evolution.npz") as data:
        a = data["density"][1:].reshape(-1, *c.shape)
        assert np.isin(a, [0, 1]).all()
        assert np.all(a.sum(2) == a[0].sum(1))
        for mask in a:
            assert mask.ravel()[data["protected"]].all()
            assert label(mask)[1] == 1
    old_mesh, _, old = historical_cut(c, seed)
    load = build_wing if summary["binary_surface"]["after"]["manifold"] else historical_cut
    new_mesh, _, new = load(c, out)
    assert new.mass == pytest.approx(old.mass, rel=1e-12)
    assert not np.array_equal(old_mesh.cell_ids, new_mesh.cell_ids)
    assert (out / "binary.vtu").is_file() and (out / "binary.obj").is_file()
    item = viewer.model(out)
    assert len(item["loadLabels"]) == c.snapshots
    assert len(item["series"][0]["time"]) == summary["moves"] + 2
    report = tmp_path / "screen.json"
    digest = sha256(out / "binary.npz")
    main([*args, "--existing", "--report", str(report)])
    data = json.loads(report.read_text())
    assert sha256(out / "binary.npz") == data["sparse_replay"]["cut"]["binary_sha256"] == digest
    assert data["cut_max_sparse_banded_difference_Pa"] < 1e-4
    assert len(data["sparse_replay"]["cut"]["peak_by_frame_Pa"]) == c.snapshots
    save_json(config, dict(kind="wing-stress", steps=[500, 5000], max_moves=2))
    with pytest.raises(SystemExit):
        main([*args, "--existing", "--report", str(report)])


def test_reject_omitted_loads_and_missing_windows(tmp_path):
    _, source, seed = specimen(tmp_path)
    with pytest.raises(ValueError, match="both halves"):
        run_design(source, seed, tmp_path / "early", StressControls([500, 1000]))
    with np.load(source / "fields.npz") as f:
        arrays = dict(f)
    with np.load(seed / "binary.npz") as d:
        omitted = np.setdiff1d(arrays["node_ids"], d["node_ids"])
    arrays["force"][1, omitted[0], 2] = 1e-12
    np.savez(source / "fields.npz", **arrays)
    with pytest.raises(ValueError, match="exterior"):
        run_design(source, seed, tmp_path / "lost", StressControls([500, 4500]))
    for invalid in ([], [1], [1, 1], [1.0, 2], [True, 5]):
        with pytest.raises(ValueError):
            StressControls(invalid)


def test_check_histories_and_preexisting_target(tmp_path):
    _, source, seed = specimen(tmp_path)
    alternative = tmp_path / "alternative"
    shutil.copytree(source, alternative)
    cfg = json.loads((alternative / "case.json").read_text())
    cfg["modes"] = 0
    save_json(alternative / "case.json", cfg)
    control = StressControls([500, 4500], target_Pa=1e9)
    out = tmp_path / "unchanged"
    result = run_design(source, seed, out, control, checks=[alternative])
    assert result["moves"] == result["candidates"] == 0
    assert result["target_met"]
    assert result["checks"][0]["modes"] == 0
    assert result["checks"][0]["cut"] == result["checks"][0]["seed"]
    with np.load(seed / "binary.npz") as old, np.load(out / "binary.npz") as new:
        np.testing.assert_array_equal(old["cell_ids"], new["cell_ids"])
    cfg["gust_amplitude_m_s"] *= 2
    save_json(alternative / "case.json", cfg)
    with pytest.raises(ValueError, match="same wing and gust"):
        run_design(source, seed, tmp_path / "mismatch", control, checks=[alternative])


def test_reject_over_budget_and_bad_protection(tmp_path):
    c, source, seed = specimen(tmp_path)
    control = StressControls([500, 4500])
    cfg = json.loads((seed / "case.json").read_text())
    v = clamped_wing(c, c.structural_geometry).volumes
    with np.load(seed / "binary.npz") as data:
        kept = data["cell_ids"]
    # The budget accommodates the protected skin but only half of the two posts.
    cfg["design"]["volume_fraction"] = (v[skin(c.shape)].sum() + v[kept].sum()) / (2 * v.sum())
    save_json(seed / "case.json", cfg)
    with pytest.raises(ValueError, match="exceeds volume budget"):
        run_design(source, seed, tmp_path / "budget", control)
    cfg["design"]["volume_fraction"] = 0.95
    cfg["spars"] = [2]
    save_json(seed / "case.json", cfg)
    with pytest.raises(ValueError, match="reserved webs"):
        run_design(source, seed, tmp_path / "lost_web", control)


def test_reject_unrepaired_historical_seed(tmp_path):
    _, source, seed = specimen(tmp_path)
    cfg = json.loads((seed / "case.json").read_text())
    del cfg["design"]["boundary"]
    (seed / "case.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="non-manifold stress seed"):
        run_design(source, seed, tmp_path / "out", StressControls((500, 4500)))
