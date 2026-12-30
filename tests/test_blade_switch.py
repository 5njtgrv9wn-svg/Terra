"""A sharp-link switch must never silently relax the coupling tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from terra.blade import BladeBoundary, BladeCase, _BladeCoupled, _prediction, _step
from terra.coupling import Controls, ConvergenceError, Region
from terra.sharp import Skin


class Switch:
    """An artificial force jump at a crossing, with an endpoint velocity term."""

    def __init__(self, c, amplitude, changing_links):
        self.step = self.rollbacks = 0
        self.dt, self.dx = c.dt, c.dx
        self.amplitude = amplitude
        self.changing_links = changing_links

    def set_surface(self, points, triangles, *, periodic_y):
        self.reference = points.copy()
        self.tip = points[:, 2] == points[:, 2].max()

    def trial_surface(self, positions, velocities):
        self.branch = np.mean(positions[self.tip, 0] - self.reference[self.tip, 0]) > 0
        force = np.zeros_like(velocities)
        force[self.tip, 0] = (
            (-getattr(self, "small", self.amplitude) if self.branch else self.amplitude)
            - 0.005 * velocities[self.tip, 0]
        ) / self.tip.sum()
        self.work = np.sum(force * velocities)
        self.trial_velocity = velocities.copy()
        self.trial_positions = positions.copy()
        return force

    def diagnostics(self):
        return dict(
            solid_sites=504,
            covered_sites=0,
            uncovered_sites=0,
            links=4430 + 4 * int(self.changing_links and self.branch),
            fallback_links=0,
        )

    def commit(self):
        self.step += 1

    def rollback(self):
        self.rollbacks += 1


def experiment(*, amplitude=1e-4, changing_links=True):
    c = BladeCase()
    d = c.dynamics()
    flow = Switch(c, amplitude, changing_links)
    skin = Skin(d.solid)
    wall = BladeBoundary(flow, skin)
    controls = Controls(max_iter=16, omega=1.0, omega_min=1.0, omega_max=1.0)
    system = _BladeCoupled(
        d,
        d.initial(),
        [Region("fluid", wall, skin)],
        controls=controls,
        validate_displacement=wall.validate,
    )
    return system, wall, flow


def test_second_order_prediction():
    errors = []
    t = 0.41
    state = SimpleNamespace(u=np.sin(t), v=np.cos(t), a=-np.sin(t))
    for dt in (0.02, 0.01, 0.005):
        errors.append(abs(_prediction(state, dt) - np.sin(t + dt)))
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 8.0, rtol=0.004)


@pytest.mark.parametrize("switching,geometry", [(True, "endpoint"), (False, "predict-on-switch")])
def test_no_implicit_retry_or_retry_on_stable_topology(tmp_path, switching, geometry):
    system, wall, flow = experiment(changing_links=switching)
    old = system.state
    with pytest.raises(ConvergenceError):
        _step(system, None, wall, geometry, tmp_path)
    assert system.step == flow.step == 0
    assert system.state is old and flow.rollbacks == 1
    assert not list(tmp_path.iterdir())


def test_guard_prevents_inconsistent_commit(tmp_path):
    system, wall, flow = experiment(amplitude=0.05)
    old = system.state
    with pytest.raises(ValueError, match="prediction exceeded"):
        _step(system, None, wall, "predict-on-switch", tmp_path)
    assert system.step == flow.step == 0 and flow.rollbacks == 3
    assert system.state is old
    diagnostics = json.loads((tmp_path / "retry-00000001.json").read_text())
    assert [r["rule"] for r in diagnostics["retries"]] == ["taylor", "closest"]
    assert all(r["gap_dx"] > 0.001 for r in diagnostics["retries"])


def test_rejected_predictor_never_committed(tmp_path):
    system, wall, flow = experiment(amplitude=0.0015)
    flow.small = 0.0001
    system.controls = Controls(max_iter=40, omega=0.25)
    answer, discarded = _step(system, None, wall, "predict-on-switch", tmp_path)
    assert answer.step == system.step == flow.step == 1 and flow.rollbacks == 2
    assert wall.refrozen and wall.error_dx(answer.state.u) <= 0.001 < wall.rejected_gap_dx
    assert answer.history[-1]["ratio"] <= 1
    diagnostic = json.loads((tmp_path / "retry-00000001.json").read_text())
    fail, success = diagnostic["retries"]
    assert fail["status"] == "rejected" and success["status"] == "accepted"
    assert discarded == system.controls.max_iter + len(fail["residuals"])


def test_rollback_predict_then_converge_and_check_work(tmp_path):
    system, wall, flow = experiment()
    answer, discarded = _step(system, None, wall, "predict-on-switch", tmp_path)
    assert answer.step == system.step == flow.step == 1 and flow.rollbacks == 1
    assert answer.history[-1]["ratio"] <= 1.0
    assert discarded == system.controls.max_iter
    diagnostic = json.loads((tmp_path / "retry-00000001.json").read_text())
    assert len(diagnostic["trials"]) == len(diagnostic["rejected"]) == discarded
    assert {row["links"] for row in diagnostic["trials"]} == {4430, 4434}
    np.testing.assert_array_equal(flow.trial_positions, flow.reference)
    assert 0 < wall.error_dx(answer.state.u) <= 0.001
    assert np.linalg.norm(flow.trial_velocity) > 0
    solid_power = np.sum(answer.force * answer.state.v)
    assert solid_power - flow.work == pytest.approx(answer.power_defect["fluid"], abs=1e-20)
    assert solid_power == pytest.approx(
        system.dynamics.generalized(answer.state.q, answer.force) @ answer.state.rate, abs=1e-20
    )
    # All subsequent steps start with fully iterated geometry again.
    answer, discarded = _step(system, None, wall, "endpoint", tmp_path)
    assert answer.step == 2 and discarded == 0 and wall.fixed is None
    np.testing.assert_allclose(
        flow.trial_positions, flow.reference + answer.state.u, atol=1e-11, rtol=0
    )
