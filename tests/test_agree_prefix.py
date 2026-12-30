"""No native solver, external data or simulation required."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from terra.output import save_json, sha256
from tools import agree_closure as ctl
from tools import agree_closure_report as audit
from tools import agree_contact as wall
from tools import agree_data as ag
from tools import agree_orbit as driver
from tools import agree_prefix as prefix


def test_predictor_moment_audit_on_known_site_and_free_equilibrium():
    rng = np.random.default_rng(888)
    state = rng.uniform(0.001, 0.1, (20, 11, 1, 7))
    rho, velocity, stress = prefix.incoming(state)
    for x, z in [(1, 0), (8, 5)]:
        f = np.array([state[q, x - i, 0, z - k] for q, (i, _, k) in enumerate(prefix.D)])
        u = (f @ prefix.D) / f.sum()
        pi = (f[:, None] * (prefix.D - u)).T @ (prefix.D - u)
        pi -= np.eye(3) * np.trace(pi) / 3
        assert rho[x, z] == pytest.approx(f.sum())
        assert velocity[x, z] == pytest.approx(np.linalg.norm(u))
        assert stress[x, z] == pytest.approx(np.linalg.norm(pi))
    state[:19] = np.repeat([1 / 3, 1 / 18, 1 / 36], [1, 6, 12])[:, None, None, None]
    r, v, t = prefix.incoming(state)
    np.testing.assert_allclose(r, 1)
    np.testing.assert_allclose(v, 0, atol=1e-14)
    np.testing.assert_allclose(t, 0, atol=1e-14)


def test_hidden_spanwise_odd_stress_in_wake_without_macroscopic_speed(tmp_path):
    c = driver.Case("orbit", 20, "tunnel")
    shape = c.options()["shape"]
    # Equilibrium plus a pure xy nonequilibrium stress at three sites.
    # The middle site receives the same perturbation after streaming.
    f = np.repeat([1 / 3, 1 / 18, 1 / 36], [1, 6, 12])
    state = np.zeros((20, *shape))
    state[:19] = f[:, None, None, None]
    slope = 0.2
    state[:19, 110:113, 0, 0] += (slope / 4 * prefix.D[:, 0] * prefix.D[:, 1])[:, None]
    np.savez(tmp_path / "last-accepted.npz", state=state, surface_points=np.zeros((4, 3)))
    site = dict(index=[111, 0, 0], density_ratio=1, lattice_speed=0, stress_norm=2**0.5 * slope)
    rejected = dict(rejected_pull=dict(first=site))
    check = audit.wake_check(tmp_path, c, rejected)
    for key in ("accepted", "incoming"):
        result = check[key]
        assert result["negative_populations"] == 2
        assert result["stress_tensor"][0, 1] == pytest.approx(slope)
        assert result["spanwise_odd_stress_fraction"] == pytest.approx(1)
    assert check["first_x_index"] == 70
    assert check["wake_sites"] == 80 * 144
    assert check["accepted_wake_negative_sites"] == 3
    assert check["accepted_wake_rms_uy_over_U"] < 1e-14
    site["lattice_speed"] = 0.01
    with pytest.raises(ValueError, match="moments disagree"):
        audit.wake_check(tmp_path, c, rejected)


def test_rejected_trial_excludes_solid_and_cut_planes(tmp_path):
    c = driver.Case("orbit", 20, "tunnel")
    opt = c.options()
    xz = np.array([[15.3, 40.2], [20.2, 40.2], [20.2, 44.2], [15.3, 44.2]])
    mirror = xz + [0, 60]
    mask = np.zeros(opt["shape"], bool)
    mask[16:21, 0, 41:45] = True
    mask[16:21, 0, 101:105] = True

    def point(pair):
        return c.h * pair + np.asarray(opt["origin"])[::2]

    polygons = [point(xz), point(mirror)]
    cut = [wall.contact_rule(body, c.h, opt["origin"], mask) for body in polygons]
    meta = dict(
        last=dict(links=sum(a.native_links for a in cut), sites=sum(len(a.sites) for a in cut))
    )
    foil = np.vstack([polygons[0], polygons[0], polygons[1][::-1], polygons[1][::-1]])
    points = np.column_stack([foil[:, 0], np.zeros(len(foil)), foil[:, 1]])
    state = np.zeros((20, *opt["shape"]))
    state[:19] = np.repeat([1 / 3, 1 / 18, 1 / 36], [1, 6, 12])[:, None, None, None]
    # Shift one population into an interior point, another into a link
    # contact, another into a solid. Only the first should reject the pull.
    state[1, [30, 14, 17], 0, [50, 42, 42]] += 0.3
    file = tmp_path / "state.npz"
    np.savez(file, state=state, metadata=json.dumps(meta), surface_points=points)
    audit = prefix.failed_pull(file, mask, c)
    assert audit["bad_sites"] == 1
    assert audit["first"]["index"] == [31, 0, 50]
    assert audit["max_lattice_speed"] == pytest.approx(0.3 / 1.3)


def test_record_requires_the_matching_prefix_and_first_rejected_step(tmp_path):
    c = driver.Case("orbit", 40, "tunnel")
    base = {"series_sha256": "original", "driver_sha256": {"test": "baseline"}}
    h = np.zeros((243, len(driver.HISTORY)))
    s = np.zeros((3, len(prefix.SAMPLES)))
    s[:, 0] = [100, 200, 243]
    np.savez(tmp_path / "series.npz", history=h, samples=s)
    checkpoint = tmp_path / "last-accepted.npz"
    np.savez(checkpoint, state=np.zeros(1))
    metadata = dict(
        flow=ctl.options(c, "wale"),
        case=asdict(c),
        source_sha256=ag.HASHES,
        driver_sha256=base["driver_sha256"],
        reference_series_sha256=base["series_sha256"],
        series_sha256=sha256(tmp_path / "series.npz"),
        checkpoint_sha256=sha256(checkpoint),
        error=prefix.REJECTION,
        completed=False,
        first_rejected_step=244,
        accepted=243,
        history_columns=driver.HISTORY,
        sample_columns=prefix.SAMPLES,
    )
    meta = tmp_path / "meta.json"
    prior = dict(zip(driver.HISTORY, h.T.copy()))
    save_json(meta, metadata)
    _, _, fields = prefix.load(tmp_path, c, base, prior)
    np.testing.assert_array_equal(fields["step"], [100, 200, 243])
    with pytest.raises(ValueError, match="record"):
        prefix.load(tmp_path, replace(c, pilot=True), base, prior)
    prior["angle_rad"][-1] += 0.1
    with pytest.raises(ValueError, match="angle"):
        prefix.load(tmp_path, c, base, prior)
    prior["angle_rad"][-1] = 0
    save_json(meta, dict(metadata, first_rejected_step=243))
    with pytest.raises(ValueError, match="rejection"):
        prefix.load(tmp_path, c, base, prior)
    save_json(meta, metadata)
    np.savez(checkpoint, state=np.ones(1))
    with pytest.raises(ValueError, match="rejection"):
        prefix.load(tmp_path, c, base, prior)
