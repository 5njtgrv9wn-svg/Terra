"""Compact evidence retains all accepted steps and the original case."""

import csv
import gzip
import json

import pytest

from terra.output import Run, save_json
from tools.inputs import extract
from tools.traces import trace


def test_compact_timeseries_preserves_steps_and_full_time_precision(tmp_path):
    root = tmp_path / "time-record"
    cfg = {"kind": "wing", "material": "custom"}
    with Run(root, cfg) as out:
        for i in range(1, 6):
            out.record(dict(step=i, time_s=i / 3, CL=1 / (i + 1), ignored=2 * i))
    archive = tmp_path / "time-record.csv.gz"
    report = trace(root, archive)
    assert report["samples"] == 5
    assert report["channels"] == ["step", "time_s", "CL"]
    with gzip.open(archive, "rt") as f:
        rows = list(csv.DictReader(f))
    assert [float(row["time_s"]) for row in rows] == [i / 3 for i in range(1, 6)]
    assert [float(row["CL"]) for row in rows] == pytest.approx(
        [1 / (i + 1) for i in range(1, 6)], rel=1e-7
    )
    assert report == trace(root, tmp_path / "copy.csv.gz")
    save_json(tmp_path / "test.json", dict(case=cfg, summary={}))
    assert extract(tmp_path / "recover", [tmp_path / "test.json"]) == 1
    assert json.loads((tmp_path / "recover/test.json").read_text()) == cfg
    with pytest.raises(FileExistsError):
        extract(tmp_path / "recover", [tmp_path / "test.json"])


def test_reject_skipped_time_steps(tmp_path):
    root = tmp_path / "gap"
    with Run(root, dict(kind="wing")) as out:
        out.record(dict(step=1, time_s=0.01))
        out.record(dict(step=3, time_s=0.03))
    with pytest.raises(ValueError, match="sequence"):
        trace(root, tmp_path / "invalid.csv.gz")
    assert not (tmp_path / "invalid.csv.gz").exists()


def test_evolution_extracts_both_inputs_and_recipe(tmp_path, capsys):
    from tools.collect import record

    wing = dict(kind="wing", modes=3, speed_m_s=10)
    design = dict(kind="wing-design", design=dict(volume_fraction=0.8))
    cfg = dict(kind="wing-evolution", wing=wing, design=design, cycles=2)
    root = tmp_path / "study"
    with Run(root, cfg) as out:
        out.metadata.update(initial_fields_sha256="1" * 64, initial_tip_m=0.001)
        save_json(root / "summary.json", {"completed_cycles": 2})
        save_json(root / "rates.json", {"optional": True})
    evidence = record(root)
    assert "rates.json" not in evidence["hashes"]
    assert "summary.json" in evidence["hashes"]
    assert evidence["initial_fields_sha256"] == "1" * 64
    saved = tmp_path / "archive.json"
    save_json(saved, evidence)
    folder = tmp_path / "recover"
    assert extract(folder, [saved]) == 2
    assert json.loads((folder / "archive-wing.json").read_text()) == wing
    assert json.loads((folder / "archive-design.json").read_text()) == design
    assert "--cycles 2" in capsys.readouterr().out
    for combo in ([saved, folder / "archive-design.json"], [folder / "archive-design.json", saved]):
        save_json(folder / "archive-design.json", dict(case=design))
        with pytest.raises(ValueError, match="duplicate"):
            extract(tmp_path / "duplicate", combo)


def test_check_compact_trace_against_source(tmp_path):
    from tools.traces import load_trace

    work = tmp_path / "job"
    archive = tmp_path / "traces"
    archive.mkdir()
    (tmp_path / "results").mkdir()
    with Run(work, {"kind": "wing"}) as out:
        for i in range(3):
            out.record(dict(step=i + 1, time_s=0.25 * (i + 1), CL=2 * i))
    path = archive / "job.csv.gz"
    entry = trace(work, path)
    save_json(archive / "index.json", {path.name: entry})
    record = dict(
        execution=json.loads((work / "status.json").read_text()),
        hashes={"history.csv": entry["source_sha256"]},
    )
    save_json(tmp_path / "results/job.json", record)
    result, data = load_trace(tmp_path, "job")
    assert result == record
    assert data["CL"].tolist() == [0, 2, 4]
    with pytest.raises(ValueError, match="label"):
        load_trace(tmp_path, "../job")
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="archive checksum"):
        load_trace(tmp_path, "job")


def test_public_wing_histories_are_linked_to_their_records():
    from pathlib import Path

    from tools.traces import load_trace

    docs = Path(__file__).resolve().parents[1] / "docs"
    index = json.loads((docs / "traces" / "index.json").read_text())
    assert len(index) >= 3
    for label in index:
        record, data = load_trace(docs, label.removesuffix(".csv.gz"))
        assert data["time_s"][-1] == pytest.approx(record["lattice_dt_s"] * record["case"]["steps"])
        assert "CL" in data
