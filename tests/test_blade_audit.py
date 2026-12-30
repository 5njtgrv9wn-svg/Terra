"""The published comparisons must be reproducible from signed SI rows and saved frames."""

import numpy as np
import pytest

from terra.blade_beam import BladeDynamics
from tools.blade_audit import (
    F0,
    TARGET,
    B,
    H,
    L,
    U,
    _bending,
    _cuts,
    _flow_inputs,
    _frames,
    _observables,
    _rebuild,
    _tip_crossings,
    _wall_geometry,
    audit,
)
from tools.blade_plot import _label


def test_independent_reconstruction_and_work():
    d = BladeDynamics(0.0003125)
    rng = np.random.default_rng(444)
    q = rng.normal(size=(3, d.order)) * 0.055
    rate = rng.normal(size=(3, d.order)) * 1.25
    x = d.solid.points
    f = rng.normal(size=(len(q), *x.shape)) * 0.0001
    states = [d.initial(load, angle, speed) for angle, speed, load in zip(q, rate, f)]
    u = np.array([s.u for s in states])
    v = np.array([s.v for s in states])
    du, dv = _rebuild(x, d.station * L, q, rate)
    np.testing.assert_allclose(u, du, atol=2e-12)
    np.testing.assert_allclose(v, dv, atol=2e-12)
    tip = u[:, d.solid.nodes("z+")].mean(axis=1)
    p = np.array([d.generalized(s.q, load) @ s.rate for s, load in zip(states, f)])
    gap = np.array([1.0, -1.0, -2.0]) * 2.0e-9
    t = np.arange(1, 4)
    h = dict(
        time_s=d.dt * t,
        tip_x_m=tip[:, 0],
        tip_z_m=tip[:, 2],
        elastic_J=np.array([d.energy(s)[1] for s in states]),
        kinetic_J=np.array([d.energy(s)[0] for s in states]),
        root_bending_Nm=np.array([d.root_moment(s.q) for s in states]),
        tip_angle_rad=q[:, 0],
        drag_N=f[:, :, 0].sum(axis=1),
        side_N=f[:, :, 1].sum(axis=1),
        vertical_N=f[:, :, 2].sum(axis=1),
        fluid_moment_y_Nm=np.cross(x + u + [0, 0, L / 2], f).sum(axis=1)[:, 1],
        ib_body_J=(p - gap) * d.dt,
        coupling_power_gap_W=gap,
    )
    history = np.rec.fromarrays(list(h.values()), names=list(h))
    fields = dict(
        step=t,
        time_s=d.dt * t,
        points=x,
        q=q,
        rate=rate,
        alpha=np.array([s.alpha for s in states]),
        station_m=d.station * L,
        elastic_J=np.array([d.fields(i)[1] for i in q]),
        u=u,
        v=v,
        body_force_N=np.zeros_like(x),
        force=f,
    )
    result = _frames(fields, history, d.dt, d.EI)
    assert result["max_endpoint_power_error_W"] < 1.0e-15
    assert result["max_virtual_work_residual_Nm"] < 2.0e-14
    alpha = fields["alpha"].copy()
    alpha[-1, 0] += 1.0
    with pytest.raises(ValueError, match="virtual work"):
        _frames(dict(fields, alpha=alpha), history, d.dt, d.EI)
    history["coupling_power_gap_W"] *= -1
    with pytest.raises(ValueError, match="endpoint power"):
        _frames(fields, history, d.dt, d.EI)


def test_bending_partition():
    # Under a pure moment each quarter carries equal bending energy. Under a
    # transverse end load the small-deflection moment is proportional to 1-s/L.
    q = np.array([[1.0, 0.0], [0.5, -0.5 / np.sqrt(3)]])
    shares = _bending(q, 2 * L, np.linspace(0, L, 5))
    np.testing.assert_allclose(shares[0], np.full(4, 0.25), atol=1.0e-15)
    assert shares[1].sum() == pytest.approx(1 / 3)
    assert shares[1, :2].sum() / shares[1].sum() == pytest.approx(7 / 8)


def test_volume_of_extruded_circular_polygon_and_wall_balance():
    # A constant curvature strip has n equal circular sectors truncated to
    # straight chords. Its mesh volume is exactly sinc(theta/n) times B H L.
    n = 8
    theta = 0.7
    radius = L / theta
    x = np.array(
        [
            [a, y, z]
            for a in [-H / 2, H / 2]
            for y in [-B / 2, B / 2]
            for z in np.linspace(-L / 2, L / 2, n + 1)
        ]
    )
    angle = theta * (x[:, 2] + L / 2) / L
    deformed = x.copy()
    deformed[:, 0] = radius - (radius - x[:, 0]) * np.cos(angle)
    deformed[:, 2] = (radius - x[:, 0]) * np.sin(angle) - L / 2
    fields = dict(step=np.array([1, 2]), points=x, u=np.stack([np.zeros_like(x), deformed - x]))
    # Derive the mask in polar coordinates, independent of the audit ray direction.
    dx = B / 8
    astra = dict(shape=(97, 64, 88), origin=(-0.03, -0.039375, -0.054375))
    xx = astra["origin"][0] + dx * np.arange(97)[:, None]
    zz = astra["origin"][2] + dx * np.arange(88)[None, :]
    straight = (np.abs(xx) < H / 2) & (np.abs(zz) < L / 2)
    polar = np.arctan2(zz + L / 2, radius - xx)
    sector = theta / n
    mid = (np.floor(polar / sector) + 0.5) * sector
    radial = np.hypot(zz + L / 2, radius - xx) * np.cos(polar - mid) / np.cos(0.5 * sector)
    bent = (polar > 0) & (polar < theta) & (np.abs(radial - radius) < H / 2)
    fields["solid_mask"] = np.stack([straight, bent])
    volume = B * H * L
    ratio = np.sin(theta / n) / (theta / n)
    rows = dict(
        volume_m3=[volume, volume * ratio],
        geometry_error_dx=[0.0, 0.0],
        solid_sites=[320.0, 8 * bent.sum()],
        covered_sites=[0.0, 8 * (bent & ~straight).sum()],
        uncovered_sites=[0.0, 8 * (straight & ~bent).sum()],
        wall_mass_error_kg=[0.0, 2.0e-7],
        wall_mass_correction_kg=[0.0, -2.0e-7],
    )
    h = np.rec.fromarrays(list(rows.values()), names=list(rows))

    def inspect():
        return _wall_geometry(fields, h, dx, 1, astra)

    out = inspect()
    assert out["max_frame_mesh_volume_fraction_change"] == pytest.approx(1 - ratio)
    assert out["initial_site_volume_over_reference"] == pytest.approx(0.625)
    assert out["late_cover_and_exposure_count"] == 8 * (bent != straight).sum()
    assert out["max_wall_mass_closure_error_kg"] == 0
    assert out["cut_mask_differences"] == 0
    fields["solid_mask"][0] = np.roll(straight, 1, axis=0)
    with pytest.raises(ValueError, match="interior mask"):
        inspect()
    fields["solid_mask"][0] = straight
    h["solid_sites"][0] -= 1
    with pytest.raises(ValueError, match="three-dimensional occupancy"):
        inspect()
    h["solid_sites"][0] += 1
    # A submitted geometry may differ from the structure by the stored gap.
    h["volume_m3"][-1] += 1e-11
    with pytest.raises(ValueError, match="submitted volume"):
        inspect()
    h["geometry_error_dx"][-1] = 1e-5
    inspect()
    h["covered_sites"][-1] += 1
    with pytest.raises(ValueError, match="site occupancy"):
        inspect()
    h["covered_sites"][-1] -= 1
    h["wall_mass_correction_kg"][-1] *= -1
    with pytest.raises(ValueError, match="wall mass correction"):
        inspect()


def test_density_signs_and_velocity_masks_by_window():
    # Unit acoustic speed, density scale 1000. Never sample solid sites.
    met = dict(astra=dict(dx=np.sqrt(3), dt=1, shape=(2, 4, 2)), flow_slice_y_m=0.125)
    p = np.array(
        [[[1.0, 0.0], [0.0, 1.0]], [[40.0, 50.0], [60.0, np.nan]], [[1.0, -4.0], [0.0, np.nan]]]
    )
    v = np.zeros(p.shape + (3,))
    v[1, 1, 1] = np.nan
    v[2, 0, 1, 0] = 0.11
    data = dict(step=np.arange(1, 4), pressure_Pa=p, velocity_m_s=v, solid_mask=np.isnan(p))
    late, ramp = _cuts(data, met, 3, 2)
    assert late["max_Mach"] == pytest.approx(0.11)
    assert late["max_density_departure"] == pytest.approx(0.004)
    assert late["signed_density_min_at_peak"] == pytest.approx(-0.004)
    assert ramp["snapshots"] == 2
    assert ramp["peak_density_step"] == 2
    assert ramp["signed_density_min_at_peak"] == pytest.approx(0.04)
    assert ramp["signed_density_mean_at_peak"] == pytest.approx(0.05)
    assert ramp["signed_density_max_at_peak"] == pytest.approx(0.06)
    assert _cuts(data, met, 3, 0)[1] is None
    p[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="fluid fields"):
        _cuts(data, met, 3, 2)


def test_signed_sensors_and_window_independence():
    n = 2
    steps = np.arange(1, 51)
    fluid = np.ones(len(steps))
    fluid[:10] = 0
    data = dict(
        step=steps,
        time_s=steps / n * B / U,
        time_widths=steps / n,
        drag_N=F0 * TARGET["CD"] * fluid,
        tip_x_m=TARGET["dx_over_b"] * B * fluid,
        tip_z_m=-TARGET["drop_over_b"] * B * fluid,
        **{k: v * fluid for k, v in TARGET.items()},
    )
    h = np.rec.fromarrays(list(data.values()), names=list(data))
    out = _observables(h, n, 10)
    assert out["mean_signed_z_mm"] == pytest.approx(-6.7)
    assert out["mean_signed_x_mm"] == pytest.approx(23.4)
    assert out["mean_drag_mN"] == pytest.approx(6.528)
    assert out["adjacent_means_stable"] and out["first_step"] == 31
    with pytest.raises(ValueError, match="post-ramp"):
        _observables(h[:-1], n, 10)
    h["tip_z_m"][29] *= 2
    with pytest.raises(ValueError, match="drop_over_b"):
        _observables(h, n, 10)
    h["drop_over_b"][29] *= 2
    a = _observables(h, n, 10)
    assert not a["adjacent_means_stable"]
    assert a["relative_mean_drift"]["drop_over_b"] == pytest.approx(0.05)


def test_incomplete_run_excluded(tmp_path):
    (tmp_path / "case.json").write_text('{"kind":"blade"}')
    (tmp_path / "status.json").write_text('{"status":"failed"}')
    with pytest.raises(ValueError, match="completed"):
        audit(tmp_path)


def test_box_placement_and_imposed_half_cosine():
    h = dict(step=np.array([1, 2, 4]), inlet_m_s=np.array([0.5 * U * (1 - 2**-0.5), U / 2, U]))
    base = dict(ramp_steps=4)
    inputs = _flow_inputs(base, h, 8, 0.0003125)
    assert inputs["shape"] == (97, 64, 88)
    np.testing.assert_allclose(inputs["origin"], [-0.03, -0.039375, -0.054375])
    shifted = _flow_inputs(dict(base, offset_dx=[0, 0, 0.25]), h, 8, 0.0003125)
    np.testing.assert_allclose(shifted["origin"] - inputs["origin"], [0, 0, 0.0003125])
    larger = _flow_inputs(dict(base, box="reference"), h, 8, 0.0003125)
    assert larger["shape"] == (169, 128, 136)
    np.testing.assert_allclose(larger["origin"], [-0.05, -0.079375, -0.084375])
    with pytest.raises(ValueError, match="inlet velocity"):
        _flow_inputs(dict(ramp_steps=0), h, 8, 0.0003125)
    h["inlet_m_s"][:] = U
    _flow_inputs(dict(ramp_steps=0), h, 8, 0.0003125)


def test_domain_labels_keep_each_offset():
    label = _label(dict(box="reference", offset_dx=[0, -0.125, 0.25]))
    assert "larger box" in label
    assert r"-0.125\,\Delta y" in label
    assert r"+0.25\,\Delta z" in label


def test_signed_tip_graze_excludes_retries_and_occupancy_changes():
    n = 6
    sign = np.array([-1, 1, -1, 1, -1, 1])
    a = np.arange(n) * 0.02
    data = dict(
        step=np.arange(1, n + 1),
        tip_angle_rad=a,
        tip_z_m=1.0e-7 * sign - 0.001 * np.sin(a),
        predicted_geometry=np.array([0, 0, 0, 1, 0, 0]),
        geometry_error_dx=np.zeros(n),
        covered_sites=[0, 0, 0, 0, 0, 1],
        uncovered_sites=np.zeros(n),
        solid_sites=np.ones(n) * 500,
        links=4000 + 24 * sign,
        drag_N=(1 + 0.025 * sign) * F0,
    )
    h = np.rec.fromarrays(list(data.values()), names=list(data))
    out = _tip_crossings(h, 0.0, B / 8, 0)
    assert out["exact_crossings_without_occupancy_change"] == out["matching_changes"] == 2
    assert out["mean_signed_CD_jump"] == pytest.approx(0.05)
    assert out["first_plane_z_m"] == pytest.approx(0.025)
    h["geometry_error_dx"][1] = 1.0e-4
    assert _tip_crossings(h, 0.0, B / 8, 0)["matching_changes"] == 0
