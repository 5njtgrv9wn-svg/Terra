"""The maximum of independent cells may not occur at the same physical time."""

import base64
import csv
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from terra.cli import execute
from terra.envelope import CellEnvelope
from terra.loads import load_path
from terra.mesh import block
from terra.solid import Material, Solid
from terra.viewer import model
from terra.wing import WingCase

CASES = Path(__file__).parents[1] / "cases"


def test_two_separate_pulses_and_reference_average(tmp_path):
    m = block((2.0, 1.0, 1.0), (2, 1, 1))
    s = Solid(m.points, m.cells, Material.isotropic(70e9, 0.30, 2700), [])
    tracker = CellEnvelope(s, [21, 13])
    with pytest.raises(ValueError, match="accepted"):
        tracker.write(tmp_path)
    with pytest.raises(ValueError, match="unique"):
        CellEnvelope(s, [22, 22])
    u = np.zeros_like(s.points)
    f = np.zeros_like(s.points)
    fields = []
    for i, (a, b) in enumerate(
        [(0.0, 0.0), (0.001, 0.0), (0.001, 0.0), (0.0, 0.002), (0.0, 0.0)], 21
    ):
        x = s.points[:, 0]
        u[:, 0] = a * np.minimum(x, 1) + b * np.maximum(x - 1, 0)
        f[:] = i
        row = tracker.observe(i, u, f)
        fields.append(s.fields(u))
        assert row["cell_energy_J"] == pytest.approx(0.5 * u.ravel() @ s.K @ u.ravel(), rel=1e-12)
    report = tracker.write(tmp_path)
    assert report["stress_cell_id"] == 13 and report["stress_step"] == 24
    with np.load(tmp_path / "envelope.npz") as a:
        assert_array_equal(a["step_at_max"], [22, 24])
        assert_allclose(a["critical_force"], 24)
        assert_allclose(a["critical_peak_von_mises"], fields[3].peak_von_mises)
        assert_allclose(a["max_stress_Pa"], np.amax([v.peak_von_mises for v in fields], axis=0))
        expected = (2 * fields[1].energy_density + fields[3].energy_density) / 4
        assert_allclose(a["mean_density_J_m3"], expected)
        assert a["critical_peak_von_mises"][0] < 1e-10 * a["max_stress_Pa"][0]
    with pytest.raises(ValueError, match="consecutive"):
        tracker.observe(27, u, f)


def configuration(variant):
    filename = "wing-springs" if variant == "rotating" else "wing-small"
    c = json.loads((CASES / (filename + ".json")).read_text())
    c.update(
        shape=[6, 8, 4],
        modes=4,
        threads=1,
        steps=12,
        ramp_steps=8,
        snapshots=12,
        cells_per_chord=8,
        checkpoint_every=6,
    )
    if variant == "finite":
        c.update(mechanics="finite", enrich=2)
    if variant == "rotating":
        c["support_motion"] = "rotating"
    return c


def test_reject_rigid_or_nonnumeric_options():
    c = configuration("rotating")
    del c["kind"]
    for settings in (dict(track_extrema=True, modes=0), dict(track_extrema=1)):
        with pytest.raises(ValueError, match="track_extrema"):
            WingCase(**dict(c, **settings))


@pytest.mark.astra
@pytest.mark.parametrize("variant", ["linear", "finite", "rotating"])
def test_envelope_matches_every_stored_solution(tmp_path, variant):
    c = configuration(variant)
    all_frames = tmp_path / "all"
    sparse = tmp_path / "tracked"
    full = execute(c, all_frames)
    tracked = execute(dict(c, track_extrema=True, snapshots=2), sparse)
    with np.load(sparse / "fields.npz") as saved:
        assert tracked["snapshot_peak_stress_Pa"] == saved["peak_von_mises"].max()
    assert full["stress_samples"] == tracked["stress_samples"] == c["steps"]
    assert full["peak_stress_Pa"] == full["snapshot_peak_stress_Pa"]
    assert_allclose(full["peak_stress_Pa"], tracked["peak_stress_Pa"], rtol=1e-12)
    for key in ("peak_stress_Pa", "stress_step", "stress_cell_id"):
        assert tracked[key] == tracked["envelope"][key]
    with (all_frames / "history.csv").open() as f, (sparse / "history.csv").open() as g:
        a, b = list(csv.DictReader(f)), list(csv.DictReader(g))
        assert len(a) == len(b) == c["steps"]
        for x, y in zip(a, b):
            assert all(y[k] == v for k, v in x.items())
    with np.load(all_frames / "fields.npz") as frames, np.load(sparse / "envelope.npz") as env:
        assert_allclose(env["max_stress_Pa"], frames["peak_von_mises"].max(axis=0))
        assert_allclose(
            [float(r["cell_stress_Pa"]) for r in b], frames["peak_von_mises"].max(axis=1)
        )
        at = int(env["critical_step"]) - 1
        assert_allclose(env["critical_u"], frames["u"][at])
        assert_allclose(env["critical_force"], frames["force"][at])
        if variant == "rotating":
            assert_allclose(env["critical_u_elastic"], frames["u_elastic"][at])
        values = frames["energy_density"]
        assert_allclose(env["mean_density_J_m3"], (values[:-1] + values[1:]).mean(axis=0) / 2)
    old, new = load_path(all_frames), load_path(sparse, all_steps=True)
    for key in ["volume_for_half_energy", "volume_for_90pct_energy", "mean_elastic_J"]:
        assert_allclose(old[key], new[key])
    assert old["highest_stress"]["stress_peak_step"] == new["highest_stress"]["stress_peak_step"]
    with pytest.raises(ValueError, match="track_extrema"):
        load_path(all_frames, all_steps=True)
    assert model(sparse)["envelope"]["accepted_steps"] == 12
    with pytest.raises(ValueError, match="track_extrema"):
        model(all_frames, at_peak=True)
    display = model(sparse, at_peak=True, section_forces=variant == "linear")
    assert "flow" not in display and display["peakState"]["stress_step"] == at + 1
    assert display["times"] == pytest.approx([1e3 * float(b[at]["time_s"])])
    assert display["series"][0]["title"] == "Peak stress at each step"
    assert max(display["series"][0]["y"]) == pytest.approx(float(b[at]["cell_stress_Pa"]) * 1e-3)

    def unpack(field):
        return np.frombuffer(zlib.decompress(base64.b64decode(field["z"])), "<f4").reshape(
            field["shape"]
        )

    with np.load(all_frames / "fields.npz") as saved:
        assert_array_equal(unpack(display["u"])[0], saved["u"][at].astype("f"))
        for k, name in enumerate(["peak_von_mises", "energy_density"]):
            assert_array_equal(
                unpack(display["fields"][k]["values"])[0], saved[name][at].astype("f")
            )
        force = saved["force"][at][saved["cells"]]
        assert_allclose(
            unpack(display["fields"][4]["values"])[0], force[:, :, 2].mean(axis=1), rtol=1e-7
        )
    if variant == "linear":
        assert display["fields"][-1]["section"]["totals"]["shape"][0] == 1
        with pytest.raises(ValueError, match="Omit"):
            load_path(sparse, first_step=2, all_steps=True)
        part = tmp_path / "part"
        execute(dict(c, steps=6, snapshots=2), part)
        tail = tmp_path / "tail"
        execute(dict(c, track_extrema=True, snapshots=2), tail, restart=part / "restart")
        assert load_path(tail, all_steps=True)["first_step"] == 7
        assert model(tail, at_peak=True)["peakState"]["first_step"] == 7
        with np.load(tail / "envelope.npz") as a:
            bad = dict(a)
        bad["step_at_max"][0] = 1
        np.savez(tail / "envelope.npz", **bad)
        with pytest.raises(ValueError, match="inconsistent"):
            load_path(tail, all_steps=True)


def test_reconstructed_stress_invariant_and_history_mutation(tmp_path):
    from tools.envelope_audit import deviatoric_vm, history

    s = np.array([[1, 2, 3, 0, 0, 0], [4, 4, 4, 0, 0, 0], [0, 0, 0, 1, 2, 3]], float)
    assert_allclose(deviatoric_vm(s), [np.sqrt(3), 0, np.sqrt(42)])
    ref, new = tmp_path / "ref", tmp_path / "new"
    ref.mkdir()
    new.mkdir()
    (ref / "history.csv").write_text("step,elastic_J\n1,10\n2,6\n")
    path = new / "history.csv"
    path.write_text(
        "step,elastic_J,cell_stress_Pa,stress_cell_id,stress_gauss,cell_energy_J\n"
        "1,10,5,2,5,10\n2,6,9,1,7,6\n"
    )
    out = history(ref, new, 2)
    assert_array_equal(out[0], [5, 9])
    path.write_text(path.read_text().replace("2,6,", "2,5,"))
    with pytest.raises(ValueError, match="altered history"):
        history(ref, new, 2)


def test_published_peaks_match_full_precision_study(tmp_path):
    from terra.viewer import write_models
    from tools.peak_example import DEFAULT, checked

    ref = json.loads((DEFAULT.parent / "manifold-envelope.json").read_text())["runs"]
    data = json.loads(DEFAULT.read_text())
    models = checked(data, ref)
    assert [m["peakState"]["stress_cell_id"] for m in models] == [107, 1379]
    out = tmp_path / "peaks.html"
    write_models(models, out)
    assert 'id="jumpPeak"' in out.read_text()
    with pytest.raises(FileExistsError):
        write_models(models, out)
    models[0]["peakState"]["stress_step"] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        checked(data, ref)
    data.pop(next(iter(data)))
    with pytest.raises(ValueError, match="both"):
        checked(data, ref)


@pytest.mark.astra
@pytest.mark.parametrize("variant", ["linear", "finite"])
def test_design_counts_a_recorded_critical_frame_once(tmp_path, variant):
    from terra.design import saved_wing_loads
    from terra.peak_load import augment

    pytest.importorskip("astra_les")
    cfg = configuration(variant)
    cfg.update(track_extrema=True)
    root = tmp_path / "full"
    summary = execute(cfg, root)
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    mesh = c.structural_geometry
    batch = saved_wing_loads(c, mesh, root, 1)
    loads, steps, peak = augment(c, mesh, root, batch, True)
    assert peak["step"] == summary["stress_step"]
    assert not peak["added"]
    assert len(steps) == c.steps
    assert peak["weight"] == 1 / c.steps
    np.testing.assert_array_equal(loads, batch[0])

    path = root / "history.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows[peak["step"] - 1]["stress_cell_id"] = "-1"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="accepted history"):
        augment(c, mesh, root, batch, True)
