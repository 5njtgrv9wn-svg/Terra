"""Post-pulse estimates must separate modes, windows and unlike studies."""

import json
from pathlib import Path

import numpy as np
import pytest

from terra.sweep import _window, brackets, cycles, evaluate, sweep


def _signals(g):
    t = np.arange(4096) / 2048.0
    y = 0.01 * np.exp(g * t) * np.cos(2 * np.pi * 5.5 * t - 0.5) + 0.2 + 0.0003 * t
    return t, y


@pytest.mark.parametrize("g", [-0.64, 0.72])
def test_independent_peaks_and_shifted_windows(g):
    from terra.response import pencil

    t, y = _signals(g)
    windows = {}
    for name, j in (("full", 0), ("late", 1024)):
        poles = pencil(t[j:], {"pitch_deg": y[j:], "plunge_m": 0.002 * y[j:]})
        w = windows[name] = _window(t[j:], y[j:], poles)
        assert w["crests"]["growth_per_s"] == pytest.approx(g, abs=0.001)
        assert w["crests"]["frequency_Hz"] == pytest.approx(5.5, abs=0.005)
        assert w["pitch"]["growth_per_s"] == pytest.approx(g, abs=1e-7)
    row = evaluate(windows)
    assert row["direction"] == ("growth" if g > 0 else "decay")
    windows["late"]["pitch"]["growth_per_s"] *= -1
    assert evaluate(windows)["direction"] == "uncertain"
    assert cycles(t, np.ones_like(t)) is None


def test_changes_do_not_jump_across_missing_or_unrelated_branches():
    def row(u, sign, rate, hz=5.0):
        return {
            "speed_m_s": u,
            "direction": sign,
            "windows": {"full": {"pitch": {"growth_per_s": rate, "frequency_Hz": hz}}},
        }

    a, b = row(4, "decay", -1), row(7, "growth", 2)
    assert brackets([a, b])[0]["secant_m_s"] == 5.0
    assert not brackets([a, row(6, "uncertain", 0), b])
    assert not brackets([a, row(6, "growth", 1, 7.0)])


def test_guard_mismatched_resolution_library_speed_and_pulse(tmp_path):
    params = json.loads((Path(__file__).parents[1] / "cases" / "wing-springs.json").read_text())
    folders = [tmp_path / s for s in ("slow", "fast")]
    for p in folders:
        p.mkdir()
        (p / "case.json").write_text(json.dumps(params))
        (p / "metadata.json").write_text('{"material":"a","astra_sha256":{"flow.cpp":"sha"}}')
    with pytest.raises(ValueError, match="one run"):
        sweep(folders)
    b = dict(params, speed_m_s=18, steps=60000, ramp_steps=2400, cells_per_chord=32)
    (folders[1] / "case.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="mismatched"):
        sweep(folders)
    b.update(cells_per_chord=16)
    (folders[1] / "case.json").write_text(json.dumps(dict(b, support_motion="rotating")))
    with pytest.raises(ValueError, match="mismatched"):
        sweep(folders)
    (folders[1] / "case.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="two transit"):
        sweep(folders, after=0.17)
    (folders[1] / "metadata.json").write_text(
        '{"material":"a","astra_sha256":{"flow.cpp":"other"}}'
    )
    with pytest.raises(ValueError, match="mismatched"):
        sweep(folders)
    (folders[1] / "case.json").write_text(json.dumps(dict(b, gust_cycles=0)))
    with pytest.raises(ValueError, match="finite pulse"):
        sweep(folders)


def test_never_combine_distinct_mounted_designs(tmp_path):
    from tools.cut_flight import case

    folders = [tmp_path / "a", tmp_path / "b"]
    for p, u, signature in zip(folders, [6, 9], ["a", "b"]):
        p.mkdir()
        (p / "case.json").write_text(json.dumps(case(16, u)))
        (p / "metadata.json").write_text(
            json.dumps(dict(design_sha256=signature * 64, material="foam", astra_sha256={}))
        )
    with pytest.raises(ValueError, match="mismatched"):
        sweep(folders)
    (folders[1] / "metadata.json").write_bytes((folders[0] / "metadata.json").read_bytes())
    with pytest.raises(ValueError, match="two transit"):
        sweep(folders, after=0.18)
    (folders[0] / "metadata.json").write_text('{"design_sha256":"not-a-digest"}')
    with pytest.raises(ValueError, match="digest"):
        sweep(folders)


def test_observables_can_select_opposite_modal_trends():
    from terra.response import pencil

    t, bending = _signals(-1.2)
    torsion = 0.01 * np.exp(0.45 * t) * np.cos(2 * np.pi * 15.2 * t)
    channels = dict(
        pitch_deg=torsion + 0.08 * bending,
        plunge_m=0.001 * (bending - 0.1 * torsion),
        tip_z_m=0.001 * (0.2 * bending + torsion),
    )
    w = _window(t, channels["pitch_deg"], pencil(t, channels))
    for key, target, rate in [
        ("joint", 15.2, 0.45),
        ("tip_joint", 15.2, 0.45),
        ("plunge_joint", 5.5, -1.2),
    ]:
        row = w[key][-1]
        assert row["frequency_Hz"] == pytest.approx(target, abs=0.001)
        assert row["growth_per_s"] == pytest.approx(rate, abs=0.001)
        assert set(row["channel_norms"]) == set(channels)


def test_published_release_tables_use_post_pulse_peaks():
    from tools.sweep_tables import baseline, render

    docs = Path(__file__).parents[1] / "docs"
    study = json.loads((docs / "studies/free-wing.json").read_text())
    sharp = json.loads((docs / "studies/sharp-mount.json").read_text())
    text = (docs / "sweep.md").read_text()
    assert render(text, study, sharp) == text
    row = next(r for r in study["runs"].values() if r["tag"] == "rec-rad-spring-5.5-24")
    assert row["fit"]["peak_abs_pitch_deg"] > row["signals"]["pitch_deg"]["peak"]
    row["fit"]["peak_abs_pitch_deg"] = 99.0
    assert render(text, study, sharp) == text
    row["signals"]["pitch_deg"]["peak"] = 98.0
    assert "98.000" in baseline(study)
    with pytest.raises(ValueError, match="wall"):
        baseline(study, sharp=True)
