from copy import deepcopy

import pytest

from terra.output import save_json, sha256
from tools.hrr_wing import comparisons, summarize


def test_defect_weight_is_only_input_change():
    for n in [16, 24]:
        for wall in ["roma", "bao5", "sharp"]:
            (key, base, a), (name, changed, b) = comparisons([n], [wall])
            assert base["sgs"] == "wale" and base["collision"] == "recursive"
            assert "hrr" not in base
            assert changed == dict(base, hrr="defect")
            assert name == key + "-hrr" and a == b == 0


def pair(root, peak=0.1):
    x = root / "a-hrr"
    x.mkdir()
    file = x / "summary.json"
    save_json(file, dict(peak_mean_hrr_weight=0.01, max_hrr_weight=peak))

    def raw(f):
        return dict(
            status="complete",
            settings={} if f == 1 else {"hrr": "defect"},
            spectra={
                k: dict(rms_above_80pct_Nyquist=f * v)
                for k, v in zip(("CL", "CD", "CM"), (0.0, 0.004, 0.0008))
            },
            mean_CD=0.2 * f,
            rms_CL=0.004 * f,
            summary_sha256=sha256(file),
        )

    return {"runs": {"a": raw(1.0), "a-hrr": raw(0.3)}}


def test_summary_is_audited_and_ratios_exclude_failed_pairs(tmp_path):
    data = pair(tmp_path)
    q = summarize(data, tmp_path)["pairs"]["a"]
    assert q["both_complete"] and q["CL_high_rms_ratio"] is None
    assert q["CD_high_rms_ratio"] == pytest.approx(0.3)
    assert q["change_mean_CD"] == pytest.approx(-0.14)
    data["runs"]["a"]["status"] = "failed"
    assert "change_mean_CD" not in summarize(data, tmp_path)["pairs"]["a"]
    data["runs"]["a-hrr"]["summary_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="changed"):
        summarize(data, tmp_path)


def test_guard_activation_and_pair_controls(tmp_path):
    data = pair(tmp_path, 1.01)
    with pytest.raises(ValueError, match="invalid sampled"):
        summarize(data, tmp_path)
    for defect in [None, dict(hrr="defect", lattice_speed=0.04)]:
        q = deepcopy(data)
        if defect:
            q["runs"]["a-hrr"]["settings"] = defect
        else:
            del q["runs"]["a-hrr"]
        with pytest.raises(ValueError, match="unmatched"):
            summarize(q, tmp_path)


def test_moving_stress_public_comparison():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs"
    result = json.loads((root / "studies" / "moving-stress.json").read_text())
    table = (root / "moving-stress.md").read_text()
    assert result["after_s"] == 0.3
    assert len(result["runs"]) == 8
    assert len(result["pairs"]) == 4
    for name, cfg, _ in comparisons([16, 24], ["bao5", "roma"]):
        row = result["runs"][name]
        assert row["settings"] == cfg
        n = cfg["cells_per_chord"]
        wall = "Bao five-point" if "bao5" in name else "Roma"
        blend = "On" if "hrr" in cfg else "Off"
        line = next(r for r in table.splitlines() if r.startswith(f"| {n} | {wall} | {blend} |"))
        if row["status"] == "failed":
            assert "bao5" in name and "hrr" not in cfg
            assert f"Stopped after {row['accepted']:,} of {cfg['steps']:,}" in line
            assert "fit" not in row
            continue
        values = [v.strip() for v in line.split("|")[4:-1]]
        assert float(values[0]) == pytest.approx(row["mean_CD"], abs=5e-6)
        assert float(values[1]) == pytest.approx(
            row["spectra"]["CD"]["rms_above_80pct_Nyquist"], rel=0.005
        )
        assert float(values[2]) == pytest.approx(row["rms_CL"], abs=5e-6)
        assert float(values[3]) == pytest.approx(
            row["fit"]["windows"]["full"]["pitch"]["growth_per_s"], abs=0.0005
        )
        assert values[4].lower() == row["fit"]["direction"]
