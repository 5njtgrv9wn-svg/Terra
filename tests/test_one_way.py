"""The diagnostic must feed every load into the receiver without changing the fixed wall."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.cli import execute
from terra.solid import Newmark
from terra.wing import _markers
from tools.one_way import Receiver, control, integrate, run


def case(**kw):
    config = json.loads((Path(__file__).parents[1] / "cases" / "wing-small.json").read_text())
    config.update(steps=20, ramp_steps=12, threads=1, checkpoint_every=0, snapshots=3)
    return dict(config, **kw)


def test_generalized_replay_against_production_newmark():
    c, _ = control(case(steps=67))
    receiver = Receiver(c)
    solver = Newmark(receiver.solid, c.dt, beta=receiver.beta, modes=(receiver.hz, receiver.phi))
    rng = np.random.default_rng(313)
    state = solver.initial()
    tips = _markers(c, c.structural_geometry)
    ref = []
    with pytest.raises(ValueError, match="all"):
        receiver.response()
    for k in range(c.steps):
        load = rng.normal(size=state.u.shape) * 0.001
        state = solver.trial(state, load)
        receiver.observe(k + 1, load)
        ref.append([*tips(state.u), *solver.energy(state)])
    result = receiver.response()
    got = np.array(
        [
            result["tip_z_m"],
            result["twist_deg"],
            result["kinetic_J"].sum(axis=1),
            result["elastic_J"].sum(axis=1),
        ]
    ).T
    assert_allclose(got, ref, rtol=1e-8, atol=1e-14)
    with pytest.raises(ValueError, match="exactly one"):
        receiver.observe(c.steps, load)


def test_modal_controls():
    for values in [case(modes=0), case(mechanics="finite"), dict(kind="tube")]:
        with pytest.raises(ValueError):
            control(values)
    for arg in [0, -1, np.nan]:
        with pytest.raises(ValueError):
            integrate(np.ones((20, 1)), 0.1, [3], 0.01, arg)
    # A transient from sinusoidal drive must balance the work on each mode.
    t = np.arange(1, 401) * 0.001
    load = np.c_[np.sin(18 * t), np.cos(217 * t)]
    r = integrate(load, 0.001, [4, 30], 0.002, 0.92)
    assert_allclose(
        np.cumsum(r["work_J"] - r["loss_J"], axis=0), r["elastic_J"] + r["kinetic_J"], atol=1e-15
    )


@pytest.mark.astra
@pytest.mark.parametrize("sharp", [False, True])
def test_passive_receiver_preserves_flow(tmp_path, sharp):
    cfg = case(wall="sharp" if sharp else "diffuse", displaced_mass=not sharp)
    c, fixed = control(cfg)
    base, observed = tmp_path / "rigid", tmp_path / "observed"
    execute(fixed, base)
    run(cfg, observed)
    assert (base / "history.csv").read_bytes() == (observed / "history.csv").read_bytes()
    with np.load(observed / "response.npz") as a, np.load(base / "fields.npz") as saved:
        assert a["modal_load"].shape == (c.steps, c.modes)
        assert_allclose(
            a["modal_load"][saved["step"] - 1],
            np.einsum("ijk,tjk->ti", a["modes"], saved["force"]),
            atol=1e-14,
        )
        assert ("effective_tip_z_m" in a) is not sharp
        assert abs(a["dry_tip_z_m"]).max() > 0


def test_receiver_rejects_changed_fixed_signals(tmp_path):
    from tools.feedback import match_history

    orig = tmp_path / "raw.csv"
    new = tmp_path / "trial.csv"
    header = "step,time_s,CL,CM,CD,root_bending_Nm\n"
    lines = header + "1,.01,1,2,3,4\n2,.02,3,1,1,0\n"
    orig.write_text(lines)
    new.write_text(lines)
    assert match_history(orig, new, 2) == 6
    new.write_text(lines.replace(".02,3", ".02,4"))
    with pytest.raises(ValueError, match="step 2"):
        match_history(orig, new, 2)


@pytest.mark.astra
def test_one_way_audit_matches_independent_full_flow_outputs(tmp_path):
    from terra.output import sha256
    from tools.feedback import compare

    config = case(steps=40, snapshots=4)
    c, fixed = control(config)
    base, observed, moving = [tmp_path / k for k in ("rigid", "observed", "moving")]
    execute(fixed, base)
    execute(config, moving)
    run(config, observed)

    def record(folder):
        meta = json.loads((folder / "metadata.json").read_text())
        return dict(
            run=folder.name,
            case=json.loads((folder / "case.json").read_text()),
            source_sha256=meta["astra_sha256"],
            sha256={"history.csv": sha256(folder / "history.csv")},
            dry_Hz=meta.get("dry_clamped_first_Hz"),
        )

    actual = record(moving)
    y = np.genfromtxt(moving / "history.csv", delimiter=",", names=True)["tip_z_m"][20:]
    actual.update(
        peaks=dict(tip_z_m=dict(std=y.std())),
        common={},
        halves=dict(tip_z_m=[dict(std=x.std()) for x in np.array_split(y, 2)]),
    )
    study = dict(items={"test": actual, "test-rigid": record(base)})
    data = compare(tmp_path, study, "test", observed)
    assert data["steps"] == c.steps
    assert data["identical_nodal_frames"] == 4
    assert data["relative_projection_error"] < 1e-12
    assert data["passive"]["dry"]["moving_over_passive_rms"] > 0
    actual["source_sha256"] = {}
    with pytest.raises(ValueError, match="build"):
        compare(tmp_path, study, "test", observed)
