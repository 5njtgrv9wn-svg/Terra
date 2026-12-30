"""Keep the standalone comparison tied to the accepted release archive."""

import copy
import json

import pytest

from tools import beam_explorer as explorer


@pytest.fixture(scope="module")
def raw():
    return json.loads(explorer.ARCHIVE.read_text())


@pytest.fixture
def release(raw):
    return copy.deepcopy(raw["runs"]["cantilever-sharp-90-16-small"])


def test_embedded_metrics_reproduce_the_screen(tmp_path):
    study = explorer.ARCHIVE
    target = tmp_path / "sub" / "release.html"
    explorer.write(study, target)
    html = target.read_text()
    data = json.loads(
        html.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    )
    assert data["sha"] == explorer.sha256(study)
    assert "__TERRA_DATA__" not in html and "<script src=" not in html
    assert "default-src 'none'" in html
    g = json.loads(study.with_name("beam-growth.json").read_text())
    assert g["study_sha256"] == data["sha"]
    assert len(data["runs"]) + data["failed"] == len(g["runs"])
    for row in data["runs"]:
        hits = [
            r
            for r in g["runs"].values()
            if (r["wall"], r["level"], r["speed_m_s"]) == (row["wall"], row["level"], row["speed"])
        ]
        assert len(hits) == 1
        ref = hits[0]
        assert (
            row["direction"] == ref["direction"]
            and row["twistDirection"] == ref["twist"]["direction"]
        )
        for w, c in zip(row["windows"], ref["checks"]):
            for field in ("twist", "energy", "tip"):
                assert w[field] == c[field + "_per_s"]
    with pytest.raises(ValueError, match="new HTML"):
        explorer.write(study, target)
    with pytest.raises(ValueError, match="new HTML"):
        explorer.write(study, target.with_suffix(".json"))


@pytest.mark.parametrize(
    "kind", ["skip", "above", "incomplete", "peak", "negative", "nan", "clock", "fraction"]
)
def test_malformed_trace_is_rejected(release, kind):
    fields = release["trace"]
    if kind == "skip":
        fields["time_s"][5] = fields["time_s"][4]
    if kind == "above":
        fields["time_s"][-1] *= 1.1
    if kind == "incomplete":
        fields["clamp_flexure_Nm"].pop()
    if kind == "peak":
        fields["twist_deg"][4] = 1.0e6
    if kind == "negative":
        fields["mechanical_J"][4] = -1.0e-4
    if kind == "nan":
        fields["CL"][4] = float("nan")
    if kind == "clock":
        release["dt_s"] = 0
    if kind == "fraction":
        fields["time_s"][3] += 1.0e-8
    with pytest.raises(ValueError):
        explorer.checked_trace(release)


def test_escape_and_duplicate_filter(tmp_path, monkeypatch, raw):
    single = copy.deepcopy(raw)
    k = "cantilever-sharp-90-16-small"
    single["runs"] = {k: single["runs"][k]}
    p = tmp_path / "one.json"
    p.write_text(json.dumps(single))
    with pytest.raises(ValueError, match="two or more"):
        explorer.payload(p)
    single["runs"]["dupe"] = single["runs"][k]
    p.write_text(json.dumps(single))
    with pytest.raises(ValueError, match="repeated|duplicate"):
        explorer.payload(p)
    injected = "</script><script>document.location.replace('outside')</script>"
    monkeypatch.setattr(explorer, "payload", lambda *a: dict(failed=0, runs=[], source=injected))
    out = p.with_suffix(".html")
    explorer.write(p, out)
    assert injected not in out.read_text()
