"""Same-step checks with exact inertial loading and a known monolithic solution."""

from types import SimpleNamespace

import numpy as np
import pytest

from terra.acoustics import Duct
from terra.cavity import Cavity, wet_surface
from terra.coupling import Controls, ConvergenceError, Coupled, Region
from terra.interface import Interface
from terra.mesh import block
from terra.sharp import LinkBoundary, Skin
from terra.solid import Material, Newmark, Solid
from terra.span import IntegratedBoundary


class AddedMass:
    """Fluid column with unit-area independent piston at each marker."""

    def __init__(self, dt, mass):
        self.dt, self.mass, self.step = dt, mass, 0
        self.v = 0.0
        self.a = 0.0
        self.pending = None
        self.calls = 0
        self.fail = False

    def trial(self, x, v, area):
        self.calls += 1
        a = 2 / self.dt * (v - self.v) - self.a
        self.pending = v.copy(), a
        if self.fail:
            raise RuntimeError("rejected fluid trial")
        return -self.mass * a

    def rollback(self):
        self.pending = None

    def commit(self):
        self.v, self.a = self.pending
        self.step += 1
        self.pending = None


def problem(mass=2.0, dt=0.002):
    mesh = block((1, 1, 1), (1, 1, 1))
    fixed = np.ones_like(mesh.points, dtype=bool)
    fixed[mesh.nodes("x+"), 0] = False
    solid = Solid(mesh.points, mesh.cells, Material.isotropic(250, 0.0, 1.0), fixed)
    dyn = Newmark(solid, dt)
    face = mesh.surface("x+")
    return dyn, face, AddedMass(dt, mass)


def test_added_mass_exceeds_structural_mass():
    # Structural generalized mass = integral x^2 dV = 1/3. A single pass
    # with lagged pressure is unstable. Check against a single coupled matrix.
    dyn, face, fluid = problem()
    system = Coupled(
        dyn, dyn.initial(), [Region("piston", fluid, face)], controls=Controls(rtol=1e-10)
    )
    f = face.pressure(-1.0)
    u, v, a = 0.0, 0.0, 0.0
    dt = dyn.dt
    for i in range(1, 41):
        out = system.advance(f)
        update = u + dt * v + 0.25 * dt**2 * a
        anext = (1.0 - 250.0 * update) / (1.0 / 3 + fluid.mass + 0.25 * dt**2 * 250.0)
        u, v, a = update + 0.25 * dt**2 * anext, v + 0.5 * dt * (a + anext), anext
        assert out.step == fluid.step == i
        assert out.history[-1]["ratio"] <= 1.0
        assert len(out.history) >= 2
        np.testing.assert_allclose(face.H @ out.state.u, [[u, 0.0, 0.0]], atol=2e-14)
        np.testing.assert_allclose(fluid.a, [[a, 0.0, 0.0]], atol=3e-10)
        assert abs(out.power_defect["piston"]) < 1e-10
    assert fluid.calls > fluid.step


def test_all_or_none_transactions():
    dyn, face, early = problem(0.2)
    late = AddedMass(dyn.dt, 1.0)
    late.fail = True
    initial = dyn.initial()
    regions = [Region("A", early, face), Region("B", late, face)]
    system = Coupled(dyn, initial, regions)
    f = face.pressure(-1.0)
    with pytest.raises(RuntimeError, match="rejected"):
        system.advance(f)
    assert early.calls == late.calls == 1
    late.fail = False
    system.controls = Controls(max_iter=2)
    with pytest.raises(ConvergenceError) as exc:
        system.advance(f)
    assert exc.value.history[-1]["ratio"] > 1
    assert system.step == early.step == late.step == 0
    assert early.pending is None and late.pending is None
    assert system.state is initial
    system.controls = Controls()
    system.advance(f)
    assert system.step == early.step == late.step == 1
    np.testing.assert_allclose(early.v, late.v)


def test_no_repeated_solver_and_clock_mismatch():
    dyn, face, fluid = problem()
    state = dyn.initial()
    with pytest.raises(ValueError, match="distinct"):
        Coupled(dyn, state, [Region("one", fluid, face), Region("two", fluid, face)])
    fluid.dt *= 2
    with pytest.raises(ValueError, match="clock"):
        Coupled(dyn, state, [Region("one", fluid, face)])


@pytest.mark.parametrize("readonly", [False, True])
def test_rejected_predictor_can_alias_committed_state(readonly):
    dyn, face, fluid = problem(mass=0)
    initial = dyn.initial()
    if readonly:
        for a in (initial.u, initial.v, initial.a):
            a.setflags(write=False)
    trial = dyn.trial
    dyn.trial = lambda old, f: trial(old, f) if np.any(f) else old
    system = Coupled(
        dyn,
        initial,
        [Region("piston", fluid, face)],
        predictor_force=np.zeros_like(initial.u),
        controls=Controls(max_iter=2),
    )
    with pytest.raises(ConvergenceError):
        system.advance(face.pressure(-1))
    assert system.step == fluid.step == 0 and fluid.pending is None
    for a in (initial.u, initial.v, initial.a):
        np.testing.assert_array_equal(a, 0)


def test_reused_solid_scratch_detaches_before_commit_and_retry():
    dyn, face, fluid = problem(mass=0)
    initial = dyn.initial()
    force = face.pressure(-1)
    trial = dyn.trial
    expected = trial(initial, force)
    scratch = SimpleNamespace(**vars(dyn.initial()), modal=dict(q=np.zeros(1)), model=dyn.solid)

    def reused(old, f):
        state = trial(old, f)
        for field in ("u", "v", "a"):
            getattr(scratch, field)[:] = getattr(state, field)
        scratch.modal["q"][0] = f.sum()
        return scratch

    dyn.trial = reused
    system = Coupled(
        dyn,
        initial,
        [Region("piston", fluid, face)],
        predictor_force=np.zeros_like(initial.u),
        controls=Controls(omega=1),
    )
    out = system.advance(force)
    assert len(out.history) == 2
    assert type(out.state) is SimpleNamespace and out.state.model is dyn.solid
    scratch.modal["q"][:] = -100
    for a in (out.state.u, out.state.v, out.state.a, out.state.modal["q"]):
        with pytest.raises(ValueError, match="read-only"):
            a[...] = 1
    out.state.u = None
    fluid.fail = True
    with pytest.raises(RuntimeError, match="rejected"):
        system.advance()
    assert system.step == fluid.step == 1
    np.testing.assert_array_equal(system.state.modal["q"], [force.sum()])
    for field in ("u", "v", "a"):
        np.testing.assert_array_equal(getattr(system.state, field), getattr(expected, field))


@pytest.mark.parametrize("during_trial", [False, True])
def test_structural_clock_guard_before_trial_and_before_commit(during_trial):
    dyn, face, fluid = problem()
    system = Coupled(dyn, dyn.initial(), [Region("water", fluid, face)])
    if during_trial:
        trial = fluid.trial

        def drift(*args):
            dyn.dt = 2 * fluid.dt
            return trial(*args)

        fluid.trial = drift
    else:
        dyn.dt *= 2
    with pytest.raises(ValueError, match="clock mismatch on structural"):
        system.advance()
    assert fluid.calls == (2 if during_trial else 0)
    assert fluid.pending is None and fluid.step == system.step == 0


@pytest.mark.parametrize("step", [False, 0.0, np.array([0])])
def test_physical_step_requires_integer(step):
    dyn, face, fluid = problem()
    fluid.step = step
    with pytest.raises(ValueError, match="clock mismatch"):
        Coupled(dyn, dyn.initial(), [Region("water", fluid, face)])


def test_resumed_wrappers_must_own_distinct_fluid_transactions():
    dyn, _, fluid = problem()
    skin = Skin(block((1, 1, 1), (1, 1, 1)))
    fluid.step, fluid.trial_surface = 1, lambda x, v: fluid.trial(x, v, None)
    first = LinkBoundary(fluid, skin)
    config = SimpleNamespace(span_m=1.0, dx=0.2, wall="sharp")
    second = IntegratedBoundary(config, fluid, SimpleNamespace(surface=skin))
    assert first.terra_transaction_owner is second.terra_transaction_owner is fluid
    with pytest.raises(ValueError, match="distinct"):
        Coupled(dyn, dyn.initial(), [Region("A", first, skin), Region("B", second, skin)], step=1)
    assert fluid.calls == 0 and fluid.step == 1
    system = Coupled(dyn, dyn.initial(), [Region("A", second, skin)], step=1)
    fluid.dt *= 2  # IntegratedBoundary cached the previous dt.
    with pytest.raises(ValueError, match="clock mismatch"):
        system.advance()
    assert fluid.calls == 0


def test_owner_protocol_is_explicit_and_stable():
    dyn, face, first = problem()
    second = AddedMass(dyn.dt, 0)
    first.flow = second.flow = object()  # private, shared metadata
    regions = [Region("A", first, face), Region("B", second, face)]
    system = Coupled(dyn, dyn.initial(), regions)
    assert system.advance().step == 1
    first.terra_transaction_owner = second.terra_transaction_owner = object()
    with pytest.raises(ValueError, match="transaction owner changed"):
        system.advance()
    with pytest.raises(ValueError, match="distinct"):
        Coupled(dyn, system.state, regions, step=1)


def test_restart_from_nonzero_accepted_state_matches_uninterrupted_step():
    dyn, face, fluid = problem()
    initial_force = face.pressure(-0.25)
    first = Coupled(
        dyn,
        dyn.initial(force=initial_force),
        [Region("piston", fluid, face)],
        predictor_force=initial_force,
    )
    saved = first.advance(face.pressure(-1))
    dyn2, wall, fluid2 = problem()
    fluid2.step, fluid2.v, fluid2.a = saved.step, fluid.v.copy(), fluid.a.copy()
    resumed = Coupled(
        dyn2,
        saved.state,
        [Region("piston", fluid2, wall)],
        step=saved.step,
        predictor_force=saved.force,
    )
    a, b = first.advance(face.pressure(-0.5)), resumed.advance(wall.pressure(-0.5))
    assert b.step == a.step == 2 and b.time == a.time
    assert b.history == a.history
    np.testing.assert_array_equal(b.force, a.force)
    for field in ("u", "v", "a"):
        np.testing.assert_array_equal(getattr(b.state, field), getattr(a.state, field))


@pytest.mark.parametrize("model", [Duct, Cavity])
def test_acoustic_region_requires_the_bound_wall_in_marker_order(model):
    dyn, face, _ = problem()
    mesh = block((1, 1, 1), (1, 1, 1))
    liquid = block((1, 1, 1), (1, 1, 1), origin=(1, 0, 0))
    wall = wet_surface(face.points, face.faces)
    options = dict(dt=dyn.dt, rho=1.0, speed=3.0)

    def make(surface):
        if model is Duct:
            return Duct(surface, length=1, area=1, cells=1, **options)
        return Cavity(liquid.points, liquid.cells, surface, **options)

    def pair(fluid, surface):
        return Coupled(dyn, dyn.initial(), [Region("piston", fluid, surface)])

    fluid = make(wall)
    wrong = [
        wet_surface(mesh.points, mesh.patches["x-"]),
        wet_surface(face.points, face.faces[:, ::-1]),
        mesh.surface("x+", subdivision=(2, 2)),
    ]
    for other in wrong:
        assert other.count == wall.count
        with pytest.raises(ValueError, match="wall mapping for region piston"):
            pair(fluid, other)
    # Same geometry and winding, different structural numbering.
    renumbered = wet_surface(face.points[::-1], len(face.points) - 1 - face.faces)
    np.testing.assert_array_equal(renumbered.reference, wall.reference)
    with pytest.raises(ValueError, match="wall mapping"):
        pair(make(renumbered), wall)
    if model is Cavity:
        with pytest.raises(ValueError, match="wall mapping"):
            pair(make(None), wall)
    clone = wet_surface(face.points.copy(), face.faces.copy())
    assert pair(fluid, clone).advance().step == 1


def test_independent_solver_owns_its_surface_attribute():
    dyn, wall, fluid = problem()
    fluid.surface = "private third-party data"
    coupled = Coupled(dyn, dyn.initial(), [Region("custom", fluid, wall)])
    assert coupled.advance().step == 1


def test_duct_wall_checks_area_and_winding_even_at_the_same_centers():
    dyn, face, _ = problem()
    for bound, other in [
        (face, Interface(face.points, face.faces[:, ::-1])),
        (
            Interface(face.points, face.faces, quadrature=[[0, 0.2, 0.5, 0.5], [0, 0.8, 0.5, 0.5]]),
            Interface(face.points, face.faces, quadrature=[[0, 0.2, 0.5, 0.7], [0, 0.8, 0.5, 0.3]]),
        ),
    ]:
        np.testing.assert_array_equal(bound.reference, other.reference)
        np.testing.assert_array_equal(bound.H.toarray(), other.H.toarray())
        fluid = Duct(bound, dt=dyn.dt, length=1, area=1, cells=1, rho=1, speed=3)
        with pytest.raises(ValueError, match="wall mapping"):
            Coupled(dyn, dyn.initial(), [Region("acoustic", fluid, other)])


def test_motion_guard_rolls_back_converged_endpoint():
    # With zero fluid mass and full relaxation the second trial has zero
    # residual, so the next check can only be the final commit guard.
    dyn, face, fluid = problem(mass=0.0)
    state = dyn.initial()

    def reject_after_trials(u):
        # In each iteration a wall proposal precedes the fluid call. The
        # structural endpoint is checked once more after all proposals.
        if fluid.pending is not None and fluid.calls >= 2 and u.max() > 0:
            raise ValueError("clearance lost")

    motion = Coupled(
        dyn,
        state,
        [Region("outer", fluid, face)],
        controls=Controls(omega=1.0, max_iter=2),
        validate_displacement=reject_after_trials,
    )
    with pytest.raises(ValueError, match="clearance lost"):
        motion.advance(face.pressure(-1.0))
    assert motion.step == fluid.step == 0
    assert motion.state is state and fluid.pending is None
