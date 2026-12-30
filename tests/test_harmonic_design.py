"""Analytical axial response, discrete dynamics and complex design gradients."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from terra.cli import execute
from terra.harmonic_design import Excitation, LoadProjection, phasor, tip_measurement
from terra.mesh import block
from terra.solid import Material, Newmark, Solid
from terra.topology import Topology
from terra.wing import WingCase, _markers


def bar():
    mesh = block((1.2, 0.1, 0.08), (1, 1, 1))
    solid = Solid(
        mesh.points, mesh.cells, Material.isotropic(E=6e6, nu=0, density=880), mesh.nodes("x-")
    )
    p = np.zeros_like(mesh.points)
    p[mesh.nodes("x+"), 0] = 0.25
    return solid, p


def test_exact_bar_and_ramp_projection():
    s, p = bar()
    f = 7 - 3.5j
    drive = Excitation(f * p, p, 12.2, 0.0006, displaced_density=18)
    r, rel, _ = drive.solve(s)
    w = 2 * np.pi * 12.2
    k = 6e6 * 0.1 * 0.08 / 1.2
    m = (880 - 18) * 1.2 * 0.1 * 0.08 / 3
    assert r == pytest.approx(f / ((1 + 1j * w * 0.0006) * k - w * w * m), rel=2e-12)
    assert rel < 1e-12
    with pytest.raises(ValueError, match="inertia"):
        Excitation(p, p, 1.2, 0, displaced_density=880).solve(s)


def test_time_and_frequency_with_every_accepted_load():
    s, p = bar()
    # A large step makes the difference between the continuous and Newmark
    # frequency symbols measurable. Start in steady periodic motion.
    dt = 1.0 / 152
    rate = 19.0
    beta = 0.0009
    g = 13 + 1.5j
    force = p * g
    harmonic = Excitation(force, p, rate, beta, dt)
    r, rel, _ = harmonic.solve(s)
    r0, _, _ = Excitation(force, p, rate, beta).solve(s)
    assert rel < 1.0e-12 and abs(r - r0) > 0.1 * abs(r)
    dyn = Newmark(s, dt, beta=beta)
    sig = SimpleNamespace(steps=80, dt=dt, gust_frequency_Hz=rate)
    u = 4 * p * r.imag
    v = 4 * p * r.real * harmonic.omega
    state = dyn.initial(force.imag, u, v)
    monitor = LoadProjection(sig, s.points.shape)
    hist = []
    for i in range(1, 81):
        h = np.exp(1j * i * dt * rate * 2 * np.pi)
        f = (force * h).imag
        state = dyn.trial(state, f)
        np.testing.assert_allclose(state.u, 4 * p * (r * h).imag, atol=1.0e-13)
        if i >= 41:
            hist.append(f)
        monitor.add(i, f)
    record = monitor.result()
    assert record["samples"] == 40
    np.testing.assert_allclose(record["load_N"], force, atol=1e-13)
    t = np.arange(41, 81) * dt
    f, info = phasor(t, np.array(hist) + 200 * t[:, None, None] + 0.25, rate)
    np.testing.assert_allclose(f, force, atol=1e-12)
    assert info["relative_force_residual"] < 1e-12
    with pytest.raises(ValueError, match="accepted"):
        monitor.add(80, force.real)
    with pytest.raises(ValueError, match="Nyquist"):
        phasor(t, hist, 76)
    with pytest.raises(ValueError, match="two cycles"):
        phasor(t, hist, 1)
    with pytest.raises(ValueError, match="no resolved"):
        phasor(t, np.ones_like(hist), rate)


@pytest.mark.parametrize("rho", [0.0, 29.0])
def test_true_adjoint_and_descent(rho):
    m = block((0.8, 0.2, 0.2), (4, 2, 2))
    s = Solid(m.points, m.cells, Material.isotropic(E=8.0e7, nu=0.26, density=275), m.nodes("x-"))
    a = np.arange(len(m.cells)) % 4 == 0
    opt = Topology(s, 0.66, 0.17, solid=a, move=0.11)
    p = np.zeros_like(m.points)
    p[m.nodes("x+"), 2] = 1 / len(m.nodes("x+"))
    rng = np.random.default_rng(1)
    f = rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)
    exc = Excitation(f, p, 24.3, 0.0008, 0.0006, rho)
    r, res, g = exc.evaluate(opt, gradient=True)
    assert res < 1e-10
    err = []
    for i in np.flatnonzero(opt.active):
        delta = np.zeros_like(g)
        h = 1.0e-5
        delta[i] = h
        lo = exc.evaluate(opt, opt.density - delta)[0]
        hi = exc.evaluate(opt, opt.density + delta)[0]
        err.append((abs(hi) ** 2 - abs(lo) ** 2) / (2 * h) - g[i])
    assert np.linalg.norm(err) < 3e-6 * np.linalg.norm(g[opt.active])
    frac = opt.density @ s.volumes
    for _ in range(3):
        last = opt.density
        rec = exc.step(opt)
        assert abs(r) == pytest.approx(rec["harmonic_tip_m"], rel=1e-8)
        r = exc.evaluate(opt)[0]
        assert abs(r) == pytest.approx(rec["harmonic_next_tip_m"], rel=1e-8)
        assert rec["harmonic_tip_m"] > rec["harmonic_next_tip_m"]
        assert abs(last - opt.density).max() <= 0.11 + 1e-12
        assert opt.density @ s.volumes == pytest.approx(frac, rel=1e-12)
        np.testing.assert_array_equal(opt.density[a], 1.0)
    # Invalidate the accepted-response cache by seeding a different design.
    opt.seed()
    assert exc.step(opt)["harmonic_tip_m"] == pytest.approx(res_0(exc, s, a), rel=1e-8)


def res_0(exc, solid, mask):
    opt = Topology(solid, 0.66, 0.17, solid=mask)
    return abs(exc.evaluate(opt)[0])


def study():
    cfg = json.loads((Path(__file__).parents[1] / "cases" / "wing-small.json").read_text())
    # Four periods in the last half. Sixteen frames are insufficient for a
    # reliable projection on their own, so test use of every accepted step.
    cfg.update(
        steps=320,
        threads=1,
        ramp_steps=24,
        snapshots=13,
        shape=[5, 6, 4],
        modes=4,
        gust_frequency_Hz=375.0,
        displaced_mass=False,
        wall="sharp",
    )
    d = dict(
        kind="wing-design",
        response_Hz=375.0,
        design=dict(volume_fraction=0.89, iterations=2, filter_radius_m=0.004),
    )
    return dict(kind="wing-evolution", wing=cfg, design=d, cycles=1)


def test_screening_and_probe(tmp_path):
    cfg = study()
    p = dict(cfg["wing"])
    p.pop("kind")
    c = WingCase(**p)
    m = c.structural_geometry
    u = np.random.default_rng(712).normal(size=m.points.shape)
    assert np.sum(tip_measurement(c, m) * u) == pytest.approx(_markers(c, m)(u)[0], abs=1e-12)
    cfg["design"]["response_Hz"] = 10
    with pytest.raises(ValueError, match="two cycles"):
        execute(cfg, tmp_path / "early")
    assert not (tmp_path / "early" / "flow-000").exists()


@pytest.mark.astra
def test_harmonic_evolution(tmp_path):
    pytest.importorskip("astra_les")
    cfg = study()
    out = tmp_path / "evolve"
    summary = execute(cfg, out)
    row = summary["history"][0]
    assert row["coupled_harmonic_tip_m"] > 0 and row["frozen_cut_harmonic_tip_m"] > 0
    design = out / "design-001"
    data = json.loads((design / "metadata.json").read_text())
    assert data["harmonic_fit"]["source"] == "accepted endpoints"
    with (
        np.load(out / "flow-000" / "harmonic-load.npz") as z,
        np.load(design / "harmonic-input.npz") as q,
    ):
        assert z["samples"] == 160
        np.testing.assert_array_equal(q["load_N"], z["load_N"])
    # Re-selecting another window requires enough frames. Never silently
    # reuse the all-step history for a different interval.
    with pytest.raises(ValueError, match="eight|Nyquist"):
        execute(dict(cfg["design"], first_step=170), tmp_path / "sparse", source=out / "flow-000")


@pytest.mark.parametrize("fraction", [0.5, 1.0])
def test_interval_force_projected_at_newmark_endpoints(fraction):
    from terra.coupling import Accepted

    s, p = bar()
    dt = 1.0 / 76
    rate = 19.0
    beta = 0.0009
    z = (13 + 1.5j) * p
    drive = Excitation(z, p, rate, beta, dt)
    r, _, _ = drive.solve(s)
    dyn = Newmark(s, dt, beta=beta)
    # A quarter-period step makes a missed half-step shift obvious.
    avg = (1 + np.exp(-2j * np.pi * rate * dt)) / 2
    interval = fraction * avg * z
    mixed = (1 - fraction) * z + interval
    state = dyn.initial(mixed.imag, 4 * p * r.imag, 4 * p * r.real * drive.omega)
    sig = SimpleNamespace(
        steps=48,
        dt=dt,
        gust_frequency_Hz=rate,
        outer_time_scheme="impulse" if fraction == 1.0 else "endpoint",
        pockets=(SimpleNamespace(filled=True, lattice=SimpleNamespace(time_scheme="impulse")),),
    )
    monitor = LoadProjection(sig, s.points.shape)
    h = 1 + 0j
    for i in range(1, 49):
        old_phase, old = h, state
        h = np.exp(2j * np.pi * i * rate * dt)
        change = (interval * (h - old_phase)).imag
        force = (mixed * h).imag
        previous = (mixed * old_phase).imag
        state = dyn.trial_interval(old, force, change)
        np.testing.assert_allclose(state.u, 4 * p * (r * h).imag, atol=1e-13)
        outcome = Accepted(i, i * dt, state, force, {}, [], {}, change)
        fw = outcome.work_force(previous)
        np.testing.assert_allclose(fw, (avg * z * h).imag, atol=1e-12)
        assert np.sum(fw * (state.u - old.u)) == pytest.approx(
            outcome.work(old, previous), abs=1e-15
        )
        monitor.add(i, force, work_force=fw)
    record = monitor.result()
    np.testing.assert_allclose(record["increment_load_N"], avg * z, atol=1e-12)
    np.testing.assert_allclose(record["load_N"], z, atol=1e-12)
    corrected = Excitation(record["load_N"], p, rate, beta, dt).solve(s)[0]
    wrong = Excitation(mixed, p, rate, beta, dt).solve(s)[0]
    assert corrected == pytest.approx(r, rel=1e-11)
    assert abs(wrong / r - 1) > 0.3
    with pytest.raises(ValueError, match="increment"):
        LoadProjection(sig, s.points.shape).add(25, z.real)


@pytest.mark.astra
def test_interval_wing_projected_and_sampled_loads(tmp_path):
    pytest.importorskip("astra_les")
    from terra.harmonic_design import from_source

    cfg = study()
    cfg["wing"].update(outer_time_scheme="impulse", snapshots=320)
    root = tmp_path / "impulse"
    execute(cfg, root)
    path = root / "flow-000"
    design = root / "design-001"
    info = json.loads((design / "metadata.json").read_text())
    assert info["harmonic_fit"]["source"] == "accepted increments"
    assert info["harmonic_fit"]["load_timing"] == "impulse"
    c = WingCase(**{k: v for k, v in cfg["wing"].items() if k != "kind"})
    full = c.structural_geometry
    with np.load(path / "fields.npz") as fields:
        steps = fields["step"]
        nodes = fields["node_ids"]
        f = fields["force"]
        inc = fields["increment_force"]
    np.testing.assert_allclose(f, inc, atol=1e-13)
    drive, fit = from_source(c, full, path, f[160:], steps[160:], nodes, 161, c.gust_frequency_Hz)
    assert fit["load_rule"] == "newmark-increment-v1"
    with np.load(design / "harmonic-input.npz") as data:
        np.testing.assert_array_equal(data["load_N"], drive.load)
    # Independently fit all of the dense snapshots.
    (path / "harmonic-load.npz").unlink()
    sparse, fit = from_source(c, full, path, f[160:], steps[160:], nodes, 161, c.gust_frequency_Hz)
    assert fit["source"] == "saved increments"
    np.testing.assert_allclose(sparse.load, drive.load, atol=1e-13, rtol=1e-9)


def test_mixed_projection_requires_increment_data(tmp_path):
    from terra.harmonic_design import from_source

    cfg = study()["wing"]
    c = WingCase(**{k: v for k, v in cfg.items() if k != "kind"})
    mesh = c.structural_geometry
    n = len(mesh.points)
    nodes = np.arange(n)
    # Use the same clamped geometry but mark a second participant as
    # returning impulses. The pressure projection itself is tested in test_enclosed.
    proxy = SimpleNamespace(**vars(c))
    proxy.pockets = (SimpleNamespace(filled=True, lattice=SimpleNamespace(time_scheme="impulse")),)
    proxy.dt = c.dt
    steps = np.arange(c.steps // 2 + 1, c.steps + 1)
    t = steps * c.dt
    rate = c.gust_frequency_Hz
    theta = 2 * np.pi * rate * c.dt
    z = (2 + 1j) * np.ones((n, 3))
    phase = np.exp(2j * np.pi * rate * t[:, None, None])
    loads = (z * phase).imag
    inc = (z * phase * (1 + np.exp(-1j * theta)) / 2).imag
    (tmp_path / "metadata.json").write_text(json.dumps(dict(rayleigh_s=1e-5)))
    args = (proxy, mesh, tmp_path, loads, steps, nodes, steps[0], rate)
    fields = tmp_path / "fields.npz"
    base = dict(force=loads, step=steps, node_ids=nodes)
    np.savez(fields, **base)
    with pytest.raises(ValueError, match="increment forces missing"):
        from_source(*args)
    for bad in (inc.astype(complex), np.full_like(inc, np.nan), inc[:, :1]):
        np.savez(fields, **base, increment_force=bad)
        with pytest.raises(ValueError, match="impulse snapshot"):
            from_source(*args)
    np.savez(fields, **base, increment_force=inc)
    live, fit = from_source(*args)
    np.testing.assert_allclose(live.load, z, atol=1e-11)
    assert fit["load_timing"] == "mixed"
    archive = tmp_path / "harmonic-load.npz"
    np.savez(archive, load_N=z)
    with pytest.raises(ValueError, match="timing missing"):
        from_source(*args)
    projection = LoadProjection(proxy, mesh.points.shape)
    for step, f, w in zip(steps, loads, inc):
        projection.add(step, f, work_force=w)
    result = projection.result()
    np.savez(archive, **result)
    exact, fit = from_source(*args)
    assert fit["source"] == "accepted increments"
    np.testing.assert_allclose(exact.load, live.load, atol=1e-11)
    result["increment_load_N"] *= 0.8
    np.savez(archive, **result)
    with pytest.raises(ValueError, match="inconsistent equivalent"):
        from_source(*args)
