"""Check that thinning retains physical events and signed exchange with every domain."""

import json

import numpy as np
import pytest

from tools import sealed_example as sealed


def test_preserve_local_extrema_and_exact_non_extreme_events():
    i = np.arange(40000)
    anchors = np.array([1, 23456, 23457, 23458, 40000])
    values = (-1.0) ** i * ((i + 1) / 117) ** 2
    steps, sampled = sealed._decode(sealed._encode(values, anchors), anchors)
    assert len(steps) <= 2 * sealed.BUCKETS + len(anchors)
    assert set(anchors) <= set(steps)
    np.testing.assert_array_equal(sampled, values[steps - 1])
    for bucket in np.array_split(i, sealed.BUCKETS):
        local = sampled[(steps > bucket[0]) & (steps <= bucket[-1] + 1)]
        assert (local.min(), local.max()) == (values[bucket].min(), values[bucket].max())
    with pytest.raises(ValueError, match="exact peak"):
        sealed._decode(sealed._encode(values, np.array([1, len(i)])), anchors)


def _history(path):
    dt = 2e-6
    (path / "metadata.json").write_text(json.dumps({"lattice_dt_s": dt}))
    steps = np.arange(1, 1201)
    phase = steps * 0.013
    row = {
        "steps": len(steps),
        "peak": {
            "accepted_steps": len(steps),
            "stress_step": 611,
            "stress_cell_id": 482,
            "stress_gauss": 5,
            "peak_stress_Pa": 40000.0,
        },
        "peak_stress_s": 611 * dt,
        "peak_tip_step": 612,
        "peak_tip_m": 0.001,
        "peak_tip_s": 612 * dt,
        "least_gap_step": 620,
        "least_gap_s": 620 * dt,
        "min_separation": 0.725,
    }
    h = {
        "step": steps,
        "time_s": steps * dt,
        "stress_cell_id": np.where(steps == 611, 482, 45),
        "stress_gauss": np.where(steps == 611, 5, 7),
        "cell_stress_Pa": np.where(steps == 611, 40000, 700 + np.sin(phase)),
        "min_separation_ratio": np.where(steps == 620, 0.725, 0.86),
        "tip_z_m": np.where(steps == 612, -0.001, 1e-5 * np.cos(phase)),
        "twist_deg": np.cos(phase),
        "outer_work_J": np.sin(2 * phase) * 3e-9,
        "front_work_J": np.cos(phase) * 1e-9,
        "aft_work_J": -np.cos(phase) * 2e-9,
        "gas2_work_J": np.sin(phase) * 4e-12,
        "gas7_work_J": -np.cos(phase) * 8e-12,
        # An alternative quadrature of the same exchange must never be added.
        "front_stream_work_J": steps * 1e4,
        "CL": np.sin(phase),
        "root_bending_Nm": steps * 1e-6,
    }
    row["chambers"] = {}
    for j, name in enumerate(("front", "aft", "gas2", "gas7"), 1):
        p = h[name + "_mean_Pa"] = j * np.cos(j * phase)
        row["chambers"][name] = {"max_mean_Pa": p.max(), "min_mean_Pa": p.min()}
    interior = -np.cos(phase) * (1e-9 + 8e-12) + np.sin(phase) * 4e-12
    h["work_J"] = h["outer_work_J"] + interior
    work = {k: h[k + "_work_J"] for k in ("outer", *row["chambers"])}
    row["net_work_J"] = {k: v.sum() for k, v in work.items()}
    row["absolute_work_J"] = {k: abs(v).sum() for k, v in work.items()}
    return row, h, interior


def _write(path, h):
    np.savetxt(
        path / "history.csv",
        np.column_stack(tuple(h.values())),
        delimiter=",",
        header=",".join(h),
        comments="",
    )


def test_signed_work_including_extra_chambers_and_trace_alignment(tmp_path):
    row, h, interior = _history(tmp_path)
    _write(tmp_path, h)
    dt, curves = sealed._record(tmp_path, row)
    record = dict(dt_s=dt, curves=curves)
    series = {v["title"]: v for v in sealed._series(record, row, h)}
    assert len(series) == 21
    for name, expected, units in [
        ("Tip displacement", 1e3 * h["tip_z_m"], "mm"),
        ("Minimum spacing ratio", 100 * h["min_separation_ratio"], "%"),
        ("Peak stress at each step", 1e-3 * h["cell_stress_Pa"], "kPa"),
        ("Front mean pressure", h["front_mean_Pa"], "Pa"),
        ("Aft mean pressure", h["aft_mean_Pa"], "Pa"),
        ("Exterior work per step", 1e9 * h["outer_work_J"], "nJ"),
        ("Interior work per step", 1e9 * interior, "nJ"),
        ("Cumulative interior work", 1e6 * np.cumsum(interior), "µJ"),
        ("Extra air work per step", 1e12 * (h["gas2_work_J"] + h["gas7_work_J"]), "pJ"),
        ("gas7 work per step", 1e12 * h["gas7_work_J"], "pJ"),
    ]:
        curve = series[name]
        steps = np.rint(np.asarray(curve["time"]) * 1e-3 / dt).astype(int)
        assert curve["unit"] == units
        assert {1, 611, 612, 620, 1200} <= set(steps)
        np.testing.assert_allclose(curve["y"], expected[steps - 1], atol=1e-15)
    broken = dict(h, front_mean_Pa=-h["front_mean_Pa"])
    with pytest.raises(ValueError, match="front_mean_Pa study trace"):
        sealed._series(record, row, broken)
    with pytest.raises(ValueError, match="study clock"):
        sealed._series(record, row, dict(h, time_s=h["time_s"] * 1.01))
    with pytest.raises(ValueError, match="incomplete study trace"):
        sealed._series(record, row, {k: np.delete(v, 611) for k, v in h.items()})
    record["curves"]["internal_work_J"] = curves["front_work_J"]
    with pytest.raises(ValueError, match="internal work"):
        sealed._series(record, row)


@pytest.mark.parametrize(
    "key, pattern",
    [
        ("step", "from step one"),
        ("stress_cell_id", "accepted peak"),
        ("stress_gauss", "accepted peak"),
        ("gas2_work_J", "fluid regions"),
    ],
)
def test_bad_channel_or_partial_record_is_rejected(tmp_path, key, pattern):
    row, h, _ = _history(tmp_path)
    h[key][610] += 1
    _write(tmp_path, h)
    with pytest.raises(ValueError, match=pattern):
        sealed._record(tmp_path, row)


def test_mismatched_input_does_not_load_or_export(tmp_path):
    row = {"folder": tmp_path.name}
    for filename in sealed.FILES:
        src = tmp_path / filename
        src.write_bytes(b"unreadable")
        row[src.stem + "_sha256"] = sealed.sha256(src)
    (tmp_path / "envelope.npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="does not match"):
        sealed._pack_one(tmp_path, row, "initial")
    for name in ("..", "../other", r"C:\other", "/other"):
        with pytest.raises(ValueError, match="basename"):
            sealed._inputs(dict(row, folder=name))


def test_missing_small_pressure_work_between_anchors(tmp_path):
    row, h, _ = _history(tmp_path)
    # Omit 0.01 pJ at a non-extreme sample with the same event values.
    h["work_J"][20] -= 1e-14
    _write(tmp_path, h)
    with pytest.raises(ValueError, match="all chambers and exterior"):
        sealed._record(tmp_path, row)


def test_published_five_wings_are_portable(tmp_path, monkeypatch):
    audit = json.loads(sealed.AUDIT.read_text(encoding="utf-8"))
    raw = json.loads(sealed.DEFAULT.read_text(encoding="utf-8"))
    models = sealed.checked(raw, audit["runs"], audit["traces"])
    assert [len(m["series"]) for m in models] == [15, 15, 15, 15, 27]
    for m, key in zip(models, sealed.NAMES):
        ref = audit["runs"][key]
        peak = m["peakState"]
        assert peak == ref["peak"]
        assert "flow" not in m
        assert len(m["times"]) == 1
        i = np.flatnonzero(sealed.values(m["originalCells"]) == peak["stress_cell_id"]).item()
        stress = sealed.values(m["fields"][0]["values"])[0]
        assert stress[i] == stress.max() == np.float32(peak["peak_stress_Pa"])
        for s in m["series"]:
            assert len(s["time"]) <= 2 * sealed.BUCKETS + 5
            np.testing.assert_allclose(min(abs(np.array(s["time"]) - m["times"][0])), 0, atol=1e-12)
    page = tmp_path / "sealed.html"
    monkeypatch.setattr("sys.argv", ["tools.sealed_example", "--out", str(page)])
    sealed.main()
    text = page.read_text(encoding="utf-8")
    assert 'id="jumpPeak"' in text and 'id="spanStation"' in text
    assert all(label in text for label in ("gas104", "gas163", "gas589", "gas649", "gas871"))
    assert "<script src" not in text
    with pytest.raises(SystemExit):
        sealed.main()


def test_reject_altered_ids_and_wrong_section_totals():
    audit = json.loads(sealed.AUDIT.read_text(encoding="utf-8"))
    raw = json.loads(sealed.DEFAULT.read_text(encoding="utf-8"))
    row = audit["runs"]["initial"]
    record = raw["initial"]
    m = record["display"]
    m["facts"][0][1] = "old time"
    with pytest.raises(ValueError, match="inconsistent sealed"):
        sealed.checked(raw, audit["runs"])
    m["facts"] = sealed._facts(row)
    m["peakState"]["stress_cell_id"] = -1
    with pytest.raises(ValueError, match="original IDs"):
        sealed._structure(m, dict(row, peak=m["peakState"]))
    m["peakState"] = row["peak"]
    sections = [f["section"] for f in m["fields"] if "section" in f]
    sections[0]["totals"] = sections[-1]["totals"]
    with pytest.raises(ValueError, match="section actions"):
        sealed._structure(m, row)
