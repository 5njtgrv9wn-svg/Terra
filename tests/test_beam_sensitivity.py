"""Publication checks for the five shared sharp-wall releases, without a fluid build."""

import json

import numpy as np
import pytest

from terra.output import sha256
from tools import beam_sensitivity as report


def read(suffix):
    return json.loads((report.STUDIES / f"beam-{suffix}.json").read_text())


@pytest.fixture
def studies():
    return [read(k) for k in ("grid", "clock", "tracking-grids", "tracking-clocks")]


def test_published_tables_are_generated_from_the_archived_histories(capsys):
    report.main([])
    grid, clock, rms = capsys.readouterr().out.strip().split("\n\n")
    grid_doc, clock_doc = [
        (report.STUDIES.parent / f"beam-{k}.md").read_text() for k in ("grid", "clock")
    ]
    assert grid in grid_doc and rms in grid_doc and clock in clock_doc
    assert "| B24 | 1401 | 295.6 / 622.6 / 600.6 | 802.6 | 41.47 / 112.9 / 333.3 |" in rms
    assert "| U16-24 | 2.295 | 0.9964 / 0.8157 / 0.5824 |" in rms
    assert all("figures/beam-sensitivity.png" in doc for doc in (grid_doc, clock_doc))


def test_reversal_on_native_clocks_and_box_ambiguity(studies):
    grid, clock, _, _ = studies
    rows = report.compare(*studies)
    assert [r["screen"] for r in rows.values()] == [
        "uncertain",
        "decay",
        "growth",
        "uncertain",
        "uncertain",
    ]
    assert clock["comparisons"]["u16-16 / u16-24"]["samples"] == 16380
    assert clock["comparisons"]["u16-24 / u24-24"]["samples"] == 49140
    assert rows["U16-24"]["dt_us"] == rows["U24"]["dt_us"]
    assert max(rows["U16-24"]["rates"]) < 0 < min(rows["U24"]["rates"])
    assert rows["U16"]["errors_pct"][0] > 20 > rows["U16-24"]["errors_pct"][0]
    assert rows["B16"]["errors_pct"][1] == pytest.approx(20.00832, abs=1e-5)
    b = rows["B24"]
    assert min(b["rates"]) < 0 < max(b["rates"]) and min(b["errors_pct"]) > 27
    assert b["summary"]["total_covered_sites"] == 1370
    assert b["summary"]["total_uncovered_sites"] == 1439
    assert b["summary"]["total_fallback_links"] == 9
    assert not any(c["joint"] for c in grid["runs"]["grid-beam-90-24-box"]["checks"]["checks"])
    for name, row in rows.items():
        s = row["summary"]
        assert s["retried_steps"] == 0
        if name != "B24":
            assert s["total_covered_sites"] == s["total_uncovered_sites"] == 0
        if name.startswith("B"):
            n = s["grid_synchronizations"]
            assert n * 2 == round(1.5e6 / row["dt_us"])
            interface = grid["runs"][f"grid-beam-90-{name[1:]}-box"]["grid"]
            for k, stat in interface.items():
                assert stat["peak"] == s["max_abs_" + k]
                if k.startswith("grid_flux"):
                    assert stat["mean"] * n == pytest.approx(s["sum_" + k])


def test_linked_work_uses_the_same_modes(studies):
    rows = report.compare(*studies)
    for kind, archive in (("grids", "mode-work"), ("clocks", "mode-work-clocks")):
        work = read(archive)
        assert work["tracking_sha256"] == sha256(report.STUDIES / f"beam-tracking-{kind}.json")
        for k, r in work["grids"].items():
            if k in rows:
                assert r["nominal"]["growth_per_s"] == pytest.approx(rows[k]["nominal"])
    old, new = [work["grids"][k]["nominal"]["fitted"] for k in ("U16-24", "U24")]
    assert (new["total_W"] - old["total_W"]) * 1e9 == pytest.approx(7.754, abs=0.0005)


def test_effect_of_shared_window_endpoints_is_small(studies):
    """Remove only the sampled boundary value from the following sum of squares."""
    grid, clock, grid_modes, _ = studies
    changes = []
    for label, row in report.compare(*studies).items():
        if label not in ("U16-24", "U24", "B24"):
            continue
        if label == "U16-24":
            run = clock["runs"]["u16-24"]
        else:
            run = grid["runs"][grid_modes["inputs"][label]["folder"]]
        trace = run["trace"]
        t = run["dt_s"] * np.arange(1, run["case"]["steps"] + 1)
        for i, (a, b) in enumerate(report.WINDOWS[1:], 1):
            n = np.count_nonzero((t > a) & (t <= b + 1e-12))
            (endpoint,) = t[(t > a) & (t <= a + 1e-12)]
            idx = trace["time_s"].index(endpoint)
            for field in ("tip_z_m", "twist_deg"):
                ratio = trace[field][idx] / row[field][i]
                changes.append(abs(np.sqrt((n - ratio**2) / (n - 1)) - 1))
    assert max(changes) == pytest.approx(2.886e-5, abs=1e-9)


@pytest.mark.parametrize("change", ["source", "alias", "clock", "hash", "screen", "fit", "rms"])
def test_mixed_or_incomplete_records_are_rejected(studies, change):
    grid, clock, gm, cm = studies
    if change == "source":
        clock["source"] = {}
    elif change == "alias":
        clock["runs"]["u16-16"]["pilot"]["steps"] += 1
    elif change == "clock":
        clock["comparisons"]["u16-24 / u24-24"]["matched"] = False
    elif change == "hash":
        cm["inputs"]["U16-24"]["sha256"]["coordinates.npz"] = "other"
    elif change == "screen":
        grid["runs"]["grid-beam-90-24-box"]["checks"]["direction"] = "growth"
    elif change == "fit":
        gm["sweeps"].pop()
    elif change == "rms":
        pair = clock["comparisons"]["u16-24 / u24-24"]
        pair["windows"][1]["fields"]["twist_deg"]["other_rms"] *= 1.01
    with pytest.raises(ValueError):
        report.compare(*studies)


def test_figure_keeps_all_poles_and_tip_windows(studies, tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image

    rows = report.compare(*studies)
    fig = report.figure(rows)
    left, right = fig.axes
    rates = [c.get_offsets()[:, 0] for c in left.collections if len(c.get_offsets()) == 18]
    np.testing.assert_allclose(rates, [r["rates"] for r in rows.values()])
    errors = [c.get_offsets()[0, 0] for c in right.collections]
    np.testing.assert_allclose(errors, np.concatenate([r["errors_pct"] for r in rows.values()]))
    out = tmp_path / "plot.png"
    fig.savefig(out, dpi=80)
    for path in (out, report.STUDIES.parent / "figures/beam-sensitivity.png"):
        with Image.open(path) as im:
            assert im.width > 2 * im.height
            for x in (0.2, 0.58):
                panel = im.crop(
                    (im.width * x, im.height * 0.2, im.width * (x + 0.3), im.height * 0.76)
                )
                assert panel.convert("L").getextrema()[0] < 130
    with pytest.raises(SystemExit):
        report.main(["--out", str(out)])
