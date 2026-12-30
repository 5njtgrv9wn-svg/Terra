"""Only a repeated classification jump is eligible for one bounded retry."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.coupling import Controls, ConvergenceError, Region
from terra.link_retry import MAX_GAP_DX, EventBoundary, EventCoupled
from terra.mesh import block
from terra.sharp import Skin
from terra.solid import Material, Newmark, Solid


class Crossing:
    """Independent discontinuous pressure and smooth velocity feedback."""

    dt = 0.002

    def __init__(self, dx, signatures=True, retry_failure=False):
        self.dx = dx
        self.signatures = signatures
        self.retry_failure = retry_failure
        self.step = self.rollbacks = self.calls = 0
        self.pending = False
        self.jump = True
        self.past = []

    def set_surface(self, x, triangles, periodic_y):
        self.free = x[:, 0] == 1

    def trial_surface(self, x, velocity):
        self.calls += 1
        self.pending = True
        covered = self.jump and x[self.free, 0].mean() > 1
        self.info = dict(
            links=21,
            solid_sites=10 + int(self.signatures and covered),
            covered_sites=0,
            uncovered_sites=0,
            fallback_links=0,
        )
        f = np.zeros_like(x)
        f[self.free, 0] = (-1 if covered else 1) / 4 - 0.1 * velocity[self.free, 0]
        if self.rollbacks:
            self.past.append((x.copy(), velocity.copy()))
            if self.retry_failure:
                raise RuntimeError("simulated boundary failure")
        return f

    def diagnostics(self):
        return self.info

    def commit(self):
        assert self.pending
        self.step += 1
        self.pending = False

    def rollback(self):
        self.rollbacks += 1
        self.pending = False


def setup(dx=1.0, **options):
    mesh = block((1, 1, 1), (1, 1, 1))
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[mesh.nodes("x+"), 0] = False
    f = Crossing(dx, **options)
    solid = Solid(mesh.points, mesh.cells, Material.isotropic(250, 0, 1), fixed)
    dyn = Newmark(solid, f.dt)
    skin = Skin(mesh)
    boundary = EventBoundary(f, skin)
    return EventCoupled(
        dyn,
        dyn.initial(),
        [Region("outer", boundary, skin)],
        controls=Controls(omega=1, omega_min=1, omega_max=1, max_iter=12, rtol=1e-9),
    ), f


def test_switching_recovers_after_rollback_and_resumes(tmp_path):
    system, fluid = setup()
    accepted = system.advance(path=tmp_path)
    assert fluid.step == system.step == 1
    assert fluid.rollbacks == 1 and not fluid.pending
    log = json.loads((tmp_path / "retry-00000001.json").read_text())
    assert log["accepted"] and log["rejected_iterations"] == 12
    assert 0 < log["geometry_gap_dx"] < MAX_GAP_DX
    assert log["retry_ratio"] <= 1
    assert accepted.history[-1]["regions"]["outer"]["ratio_f"] <= 1
    # The frozen position is a previous ray-casting geometry. Force is
    # coupled at the final endpoint velocity, not inherited from that trial.
    assert len(fluid.past) > 2
    assert all(np.array_equal(x, fluid.past[0][0]) for x, v in fluid.past)
    assert not np.array_equal(fluid.past[-1][1], fluid.past[0][1])
    i = fluid.free
    assert_allclose(fluid.past[-1][1], accepted.state.v, atol=1e-9)
    assert_allclose(
        abs(accepted.force[i, 0].sum() + 0.1 * accepted.state.v[i, 0].sum()), 1.0, atol=1e-9
    )
    fluid.jump = False
    system.advance(path=tmp_path)
    assert fluid.step == system.step == 2
    assert system.retry is None and system.regions[0].flow.fixed is None
    assert not (tmp_path / "retry-00000002.json").exists()


@pytest.mark.parametrize("reason", ["gap", "continuous", "participant"])
def test_retry_errors_never_commit(tmp_path, reason):
    system, fluid = setup(
        dx=0.001 if reason == "gap" else 1.0,
        signatures=reason != "continuous",
        retry_failure=reason == "participant",
    )
    old = system.state
    error = {"gap": ValueError, "continuous": ConvergenceError, "participant": RuntimeError}[reason]
    with pytest.raises(error):
        system.advance(path=tmp_path)
    assert old is system.state and fluid.step == system.step == 0
    assert not fluid.pending
    assert fluid.rollbacks == (1 if reason == "continuous" else 2)
    log = tmp_path / "retry-00000001.json"
    if reason == "continuous":
        assert not log.exists() and system.retry is None
    else:
        assert not json.loads(log.read_text())["accepted"]
        if reason == "gap":
            assert system.retry["geometry_gap_dx"] > MAX_GAP_DX
