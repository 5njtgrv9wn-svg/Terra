"""Interior sharp grids, pressure work, rejection and synchronized restart."""

import base64
import json
import zlib
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra import pockets
from terra.cli import execute
from terra.coupling import Controls, ConvergenceError, Coupled
from terra.enclosed import Enclosed
from terra.response import analyze
from terra.solid import Newmark
from terra.study import estimate
from terra.viewer import model
from terra.wing import WingCase, build_wing
from tools.pocket_check import inputs


def unpack(a):
    buf = zlib.decompress(base64.b64decode(a["z"]))
    return np.frombuffer(buf, dtype="<" + a["type"] + "4").reshape(a["shape"])


def configuration(count=2):
    cfg = inputs()
    cfg.update(
        steps=8,
        ramp_steps=4,
        snapshots=8,
        lattice_speed=0.0015,
        link_retry=True,
        checkpoint_every=4,
    )
    for p in cfg["pockets"][:count]:
        p["lattice"] = dict(nu_m2_s=1.5e-5, cs=0.16, padding=4)
    return cfg


def test_sizing_three_astra_regions_and_mixed_model():
    base = estimate(dict(configuration(0), kind="wing"))
    one = estimate(dict(configuration(1), kind="wing"))
    two = estimate(dict(configuration(), kind="wing"))
    assert tuple(two["sealed_lattices"]) == ("front", "aft")
    assert base["structural_cells"] == two["structural_cells"]
    assert two["pocket_cells"] == 0 < one["pocket_cells"] < base["pocket_cells"]
    assert two["native_grid_bytes"] > one["native_grid_bytes"] > base["native_grid_bytes"]
    for n in ("front", "aft"):
        item = two["sealed_lattices"][n]
        pocket = next(p for p in configuration()["pockets"] if p["name"] == n)
        assert item["dx_m"] == pytest.approx(pocket["sound_m_s"] * two["dt_s"] * np.sqrt(3.0))
        assert item["sites"] == np.prod(item["shape"])
    assert two["peak_checkpoint_disk_bytes"] == 2 * (
        two["checkpoint_populations_bytes"] + two["pocket_checkpoint_bytes"]
    )


@pytest.mark.parametrize(
    "lattice",
    [
        {},
        dict(nu_m2_s=-1),
        dict(nu_m2_s=0.01, cs=2),
        dict(nu_m2_s=0.02, padding=2),
        dict(nu_m2_s=0.02, bulk_tau=0.5),
        dict(nu_m2_s=0.02, mass_rule="unknown"),
        dict(nu_m2_s=0.02, time_scheme="unknown"),
        dict(nu_m2_s=0.02, mass_rule="reference", bulk_tau=0.75),
        None,
    ],
)
def test_reject_invalid_lattice_parameters(lattice):
    c = configuration()
    p = c["pockets"][0]
    if lattice is None:
        p.update(filled=False, initial_Pa=0)
    else:
        p["lattice"] = lattice
    with pytest.raises(ValueError, match="lattice"):
        WingCase(**c)


def require_interior():
    astra = pytest.importorskip("astra_les")
    if not hasattr(astra.Flow, "interior_mass"):
        pytest.skip("requires interior support")


@pytest.mark.astra
@pytest.mark.parametrize("timing", ["endpoint", "impulse"])
def test_rejection_rolls_back_two_independent_lattices(timing):
    require_interior()
    cfg = configuration()
    for chamber in cfg["pockets"]:
        chamber["lattice"]["time_scheme"] = timing
    c = WingCase(**cfg)
    mesh, _, solid = build_wing(c)
    with ExitStack() as stack:
        regions = pockets.regions(c, mesh, resources=stack)
        assert all(isinstance(r.flow, Enclosed) for r in regions)
        assert len({id(r.flow.flow) for r in regions}) == 2
        load = sum(pockets.force(r) for r in regions)
        dyn = Newmark(solid, c.dt)
        old = dyn.initial(force=load)
        controls = Controls(
            max_iter=2, rtol=1e-12, omega=0.20, velocity_atol=1.0e-16, force_atol=1.0e-17
        )
        with pytest.raises(ValueError, match="triangular wall"):
            Coupled(dyn, old, [replace(regions[0], surface=regions[1].surface)])
        solver = Coupled(dyn, old, regions, controls=controls, predictor_force=load)
        check = [r.flow.flow.fields() for r in regions]
        with pytest.raises(ConvergenceError):
            solver.advance()
        assert solver.step == 0 and solver.state is old
        for r, before in zip(regions, check):
            assert r.flow.step == 0 and r.flow.pending is None
            for k, a in r.flow.flow.fields().items():
                assert_array_equal(a, before[k])
        assert_array_equal(load, sum(pockets.force(r) for r in regions))
        solver.controls = replace(
            controls, rtol=1e-6, max_iter=60, omega=0.9, velocity_atol=1.0e-8, force_atol=1.0e-9
        )
        out = solver.advance()
        assert solver.step == out.step == 1 == regions[0].flow.step == regions[1].flow.step


@pytest.mark.astra
@pytest.mark.parametrize(
    "count,timing", [(1, "endpoint"), (2, "endpoint"), (1, "impulse"), (2, "impulse")]
)
def test_outer_and_pocket_restarts_and_work(tmp_path, count, timing):
    require_interior()
    cfg = dict(configuration(count), kind="wing")
    if count == 2 and timing == "impulse":
        cfg["outer_time_scheme"] = "impulse"
    for chamber in cfg["pockets"][:count]:
        chamber["lattice"]["time_scheme"] = timing
    full, start, tail = [tmp_path / s for s in ["direct", "begin", "tail"]]
    report = execute(cfg, full)
    flow = model(full)["flow"]
    assert len(flow["chambers"]) == 2
    for i, name in enumerate(["front", "aft"]):
        chamber = flow["chambers"][i]
        assert chamber["name"] == name
        assert len(chamber["offsets"]) == len(chamber["y"]) + 1
        assert np.all(np.diff(chamber["y"]) > 0)
        assert np.all(np.diff(chamber["offsets"]) > 0)
        pressure, speed, *rest = [f for f in flow["fields"] if f.get("chamber") == i]
        assert not speed["diverging"] and pressure["diverging"]
        with np.load(full / f"pocket-{name}.npz") as d:
            if i < count:
                assert rest[-1]["unit"] == "m²/s"
                j, x, z = np.nonzero(d["active"].any(axis=0).transpose(1, 0, 2))
                valid = d["active"][:, x, j, z]
                assert_array_equal(unpack(chamber["active"]), valid)
                values = np.where(valid, d["pressure_Pa"][:, x, j, z], 0.0)
                assert_allclose(chamber["y"], (d["origin_m"][1] + np.unique(j) * d["dx_m"]) * 1e3)
                q = np.linalg.norm(d["velocity_m_s"][:, x, j, z], axis=-1)
                assert_allclose(unpack(speed["values"]), np.where(valid, q, 0), rtol=2e-7)
            else:
                assert "active" not in chamber
                cells = d["cells"]
                y = d["points"][cells][:, :, 1].mean(axis=1)
                order = np.argsort(y, kind="stable")
                values = d["pressure_Pa"][:, cells[order]].mean(axis=-1)
            assert_allclose(unpack(pressure["values"]), values, rtol=2e-7)
    sizing = estimate(dict(cfg, steps=16), full)
    assert sizing["projected_wall_s"] == pytest.approx(16 * sizing["pilot_seconds_per_step"])
    execute(dict(cfg, steps=4, snapshots=4), start)
    root = start / "restart"
    record = json.loads((root / "index.json").read_text())
    assert len(record["sha256"]) == 2 + count
    execute(dict(cfg, snapshots=4), tail, restart=root)
    stats = analyze(full, after=0)
    by_region = stats["work_by_region_J"]
    assert set(by_region) == {"outer", "front", "aft"}
    assert_allclose(sum(by_region.values()), stats["fluid_work_J"], atol=1.0e-19)
    work = stats["interface_work"]
    assert_allclose(
        work["interval_body_J" if cfg.get("outer_time_scheme") == "impulse" else "endpoint_body_J"]
        + work["corrected_velocity_J"]
        + work["time_quadrature_difference_J"],
        by_region["outer"],
        atol=1.0e-19,
    )
    assert report["max_ratio"] <= 1
    assert report["max_work_decomposition_error_J"] < 1.0e-17
    assert report["max_joint_defect_J"] < 1.0e-12
    with np.load(full / "fields.npz") as d, np.load(tail / "fields.npz") as t:
        for k in ("step", "u", "v", "a", "force", "force_outer", "peak_von_mises"):
            assert_array_equal(d[k][4:], t[k])
        total = d["force_outer"].copy()
        if timing == "impulse":
            assert_array_equal(d["increment_force"][4:], t["increment_force"])
        else:
            assert "increment_force" not in d
        for i, name in enumerate(["front", "aft"]):
            filename = "pocket-" + name + ".npz"
            with np.load(full / filename) as a, np.load(tail / filename) as b:
                assert_array_equal(a["step"], d["step"])
                for k in ("force", "pressure_Pa", "velocity_m_s"):
                    assert_array_equal(a[k][4:], b[k])
                total += a["force"]
                if i < count:
                    assert_array_equal(a["active"][4:], b["active"])
                    assert a["active"][0].any() and (~a["active"][0]).any()
                    assert report["pockets"][name]["mass_defect_kg"] < 1e-17
                    assert report["pockets"][name]["impulse_defect_Ns"] < 1e-16
        assert_allclose(total, d["force"], rtol=1e-14, atol=1e-17)
    if timing == "impulse":
        h = np.genfromtxt(full / "history.csv", names=True, delimiter=",")
        with np.load(full / "fields.npz") as fields:
            du = np.diff(fields["u"], axis=0, prepend=np.zeros_like(fields["u"][:1]))
            work = (du * fields["increment_force"]).sum(axis=(1, 2))
            assert_allclose(work, h["work_J"], atol=1e-19, rtol=1e-11)
            if count == 2:
                assert_allclose(fields["increment_force"], fields["force"], atol=1e-13)
            else:
                with np.load(full / "pocket-front.npz") as fluid:
                    endpoint = fields["force"] - fluid["force"]
                    expected = 0.5 * (endpoint[1:] + endpoint[:-1]) + fluid["force"][1:]
                    assert_allclose(fields["increment_force"][1:], expected, atol=1e-14)
        for name in ["front", "aft"][:count]:
            with np.load(full / ("pocket-" + name + ".npz")) as fields:
                work = (du * fields["force"]).sum(axis=(1, 2))
            assert_allclose(h[name + "_work_J"], work, atol=1e-19, rtol=1e-11)
            dt = h["time_s"][0]
            assert_allclose(
                work,
                h[name + "_stream_work_J"] + dt * h[name + "_power_gap_W"],
                atol=1e-18,
                rtol=1e-11,
            )
        other = json.loads(json.dumps(cfg))
        other["pockets"][0]["lattice"]["time_scheme"] = "endpoint"
        with pytest.raises(ValueError, match="incompatible restart"):
            execute(dict(other, snapshots=4), tmp_path / "wrong-scheme", restart=root)
    lattice = next(root.glob("*-inside-front.npz"))
    with lattice.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint hash"):
        execute(dict(cfg, snapshots=4), tmp_path / "invalid", restart=root)


@pytest.mark.astra
@pytest.mark.parametrize(
    "rule,tau,scheme",
    [("reference", 1.0, "endpoint"), ("volume", 0.55, "endpoint"), ("volume", 1.0, "impulse")],
)
def test_field_and_impulse_replay(tmp_path, rule, tau, scheme):
    require_interior()
    from tools.pocket_study import inspect

    cfg = dict(configuration(), kind="wing", track_extrema=True)
    for item in cfg["pockets"]:
        item["lattice"].update(mass_rule=rule, bulk_tau=tau, time_scheme=scheme)
    folder = tmp_path / "run"
    execute(cfg, folder)
    record, _, _, _ = inspect(folder, cfg)
    assert record["free_dof_residual"] < 1e-8
    for info in record["chambers"].values():
        assert info["mass_rule"] == rule and info["impulse_reconstructed"]
        assert info["max_mass_defect_kg"] < 1e-12 * info["fluid_mass_kg"]
        if rule == "volume":
            assert info["max_volume_pressure_gap_Pa"] < 1e-7
    archive = folder / "pocket-front.npz"
    with np.load(archive) as a:
        forged = dict(a)
    np.savez(archive, **dict(forged, step=forged["step"] + 1))
    with pytest.raises(ValueError, match="frames do not match"):
        model(folder)
    forged["velocity_m_s"][0] += 0.1
    np.savez(archive, **forged)
    with pytest.raises(ValueError, match="momentum"):
        inspect(folder, cfg)


def test_chamber_comparisons_keep_paired_clocks():
    from tools.enclosed_study import cases, compare

    matrix = dict(cases(extended=True, controls=True, impulse=True))
    assert matrix["duplicate"] == matrix["grid"]
    for label in ["", "-both32", "-long"]:
        reference = matrix[{"": "grid", "-both32": "both32", "-long": "grid-long"}[label]]
        expected = json.loads(json.dumps(reference))
        for chamber in expected["pockets"]:
            assert "time_scheme" not in chamber["lattice"]
            chamber["lattice"]["time_scheme"] = "impulse"
        assert matrix["impulse" + label] == expected
    for key, run in matrix.items():
        wing = WingCase(**{k: v for k, v in run.items() if k != "kind"})
        duration = 0.08 if key.endswith("-long") else 0.004
        assert wing.dt * wing.steps == pytest.approx(duration)
        assert wing.ramp_steps * wing.dt == pytest.approx(0.016 if duration > 0.01 else 0.0016)
    assert matrix["both32"]["lattice_speed"] == matrix["grid"]["lattice_speed"]
    assert matrix["both32"]["pockets"] == matrix["half"]["pockets"]
    fine = np.zeros(8, dtype=[("time_s", float), ("tip_z_m", float)])
    fine["time_s"] = np.arange(1, 9) * 0.02
    fine["tip_z_m"] = np.arange(8)
    coarse = fine[1::2].copy()
    assert compare(fine, coarse)["tip_z_m"]["max_abs"] == 0
    coarse["tip_z_m"][2] += 0.25
    assert compare(fine, coarse)["tip_z_m"]["rms"] == 0.125
    with pytest.raises(ValueError, match="clocks"):
        compare(fine, fine[::2])
