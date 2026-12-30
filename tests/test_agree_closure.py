"""Pure geometry, analytic pressure, sampling and replay tests. No CFD."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from terra.output import save_json, sha256
from tools import agree_closure as ctl
from tools import agree_closure_report as report
from tools import agree_contact as wall
from tools import agree_data as ag
from tools import agree_orbit as driver


def rectangle(thin=False):
    case = driver.Case("static4", 40, "wide")
    opts = case.options()
    origin = np.array(opts["origin"])
    xmax = 155.85 if thin else 187.30
    corners = np.array([[155.35, 236.2], [xmax, 236.2], [xmax, 245.7], [155.35, 245.7]])
    xz = origin[::2] + case.h * corners
    mask = np.zeros(opts["shape"], bool)
    mask[156 : int(xmax) + 1, 0, 237:246] = True
    return case, xz, origin, mask


@pytest.mark.parametrize("thin", [True, False])
def test_projected_links_affine_pressure_bias_and_thin_crossings(thin):
    c, xz, origin, mask = rectangle(thin)
    cut = wall.contact_rule(xz, c.h, origin, mask)
    sites = (origin + c.h * cut.sites)[:, ::2]
    assert cut.native_links > len(cut.sites)
    assert not np.any(mask[tuple(cut.sites.T)])
    assert bool(mask.sum() == 0) == thin
    np.testing.assert_allclose(cut.coeff.sum(axis=0), 0, atol=1e-13)
    # Along each direction an obstructed chord spans the number of interior
    # lattice nodes plus ONE interval between the two exterior donors. This
    # predicts the exact raw-contact pressure bias for an affine field.
    grad = np.array([0.31, -1.74])
    expected = np.zeros(2)
    for d, beta, n in zip(wall.AXES, wall.BETA, cut.directed):
        assert n % 2 == 0
        expected -= c.h**2 * beta * (mask.sum() + n / 2) * d * (grad @ d)
    pressure = 1.7 + sites @ grad
    net = pressure @ cut.coeff
    np.testing.assert_allclose(net[:2], expected[::-1], atol=1e-13)
    at_site = pressure[:, None] * cut.coeff[:, :2]
    assert net[2] == pytest.approx(sites[:, 1] @ at_site[:, 1] - sites[:, 0] @ at_site[:, 0])
    cut.require_counts(dict(sites=2 * len(cut.sites), links=2 * cut.native_links, step=1), 2)
    with pytest.raises(ValueError, match="cut mismatch"):
        cut.require_counts(dict(sites=0, links=cut.native_links, step=2), 1)


def test_layers_exclude_interiors_and_are_disjoint():
    c, xz, origin, mask = rectangle()
    cut = wall.contact_rule(xz, c.h, origin, mask)
    sites, split = wall.layers(cut, mask)
    assert not mask[tuple(sites.T)].any()
    assert len(sites) == len(np.unique(sites, axis=0))
    assert np.array_equal(sites[: split[0]], cut.sites)
    assert 0 < split[0] < split[1] < len(sites)


def test_readonly_pressure_survey_and_original_projection_agree():
    c, xz, origin, mask = rectangle()

    class Fields:
        step = 90

        def solid_mask(self):
            return mask

        def probes(self, sites):
            x, _, z = (origin + c.h * sites).T
            return dict(pressure=41 - 1.5 * x + 0.3 * z, nu_sgs=ag.NU * (2 + x + z))

    flow = Fields()
    flow.origin = origin
    angle = 0.11
    survey = ctl.Survey(c, flow, xz, angle)
    active = survey.contact
    diag = dict(sites=len(active.sites), links=active.native_links)
    row = np.zeros(len(driver.HISTORY))
    forces, ratios = survey.observe(c, flow, angle, diag, row)
    raw = driver.pressure_sample(c, flow, survey.pressure)
    np.testing.assert_array_equal(forces[4], raw[1:4])
    np.testing.assert_array_equal(forces[2], raw[4:])
    np.testing.assert_allclose(forces[4], 2.5 * forces[2] - 1.5 * forces[3], atol=1e-12)
    assert all(np.min(q) > 0 for q in ratios)
    assert len(ratios[0]) == len(active.sites)
    assert survey.counts[0] < survey.counts[-1] <= sum(survey.counts[[0, 2, 3]])


def test_local_naca_contact_geometry_matches_40_if_present():
    if not ag.DATA.is_dir():
        pytest.skip("optional verified geometry absent")
    c = driver.Case("static4", 40, "wide")
    ref = ag.reference()
    opt = c.options()
    p, _ = driver.Section(c, ref.vertices).state(np.deg2rad(ref.static[4][0]), 0)
    xz = p[: len(ref.vertices), ::2]
    # Independent vertical line winding to reconstruct occupancy.
    poly = (xz - np.array(opt["origin"])[::2]) / c.h + wall.TIE
    x, z = poly.T
    end, top = np.roll(poly, -1, axis=0).T
    mask = np.zeros(opt["shape"], bool)
    for i in range(int(x.min()), int(x.max()) + 1):
        select = (i >= np.minimum(x, end)) & (i < np.maximum(x, end))
        heights = z[select] + (i - x[select]) * (top - z)[select] / (end - x)[select]
        mask[i, 0, :] = np.searchsorted(np.sort(heights), np.arange(mask.shape[2])) % 2 != 0
    cut = wall.contact_rule(xz, c.h, opt["origin"], mask)
    rule = driver.pressure_rule(
        xz, driver.quarter(np.deg2rad(ref.static[4][0])), c.h, opt["origin"], mask
    )
    assert wall.pressure_counts(cut, rule, mask.shape[2]).tolist() == [
        100,
        454,
        201,
        208,
        69,
        4,
        114,
        326,
    ]
    projected = report.affine_response(c, ref)
    assert projected["occupied"] == 180
    assert projected["sites"] == 100 and projected["links"] == 454
    np.testing.assert_allclose(
        projected["normalized_force_tensor_xz"],
        [[1.10725753, 0.0055548], [0.0055548, 1.2220568]],
        atol=1e-8,
        rtol=0,
    )


def test_histogram_includes_zero_and_overflow():
    values = np.array([0, 0.1, 1.0, 5.0, 1e8])
    result = ctl.distribution([values[:2], values[2:]])
    assert sum(result["histogram"]) == 5
    assert result["histogram"][-1] == 1
    assert result["zero_count"] == 1
    assert result["median"] == 1
    assert result["above_one"] == 0.4
    assert result["above_hundred"] == 0.2
    with pytest.raises(ValueError):
        ctl.statistics(np.array([-1.0]))


def test_distance_uses_panel_interiors_vertices_and_closing_edge():
    box = np.array([[0, 0], [5, 0], [5, 2], [0, 2]])
    points = np.array([[3, -0.5], [8, 6], [-1, 1], [2, 2]])
    np.testing.assert_allclose(report.distance_to_contour(points, box), [0.5, 5, 1, 0])
    with pytest.raises(ValueError, match="degenerate"):
        report.distance_to_contour(points, np.vstack([box, box[0]]))


def test_contact_overlap_and_viscosity_weights():
    raw = np.array([[100, 454, 201, 208, 69, 4, 114, 326]])
    overlap = report.counts(raw)
    assert overlap["all_three"]["max"] == 4
    assert overlap["contact_only"]["mean"] == 31
    assert overlap["near_only"]["min"] == 22
    raw[0, -1] += 1
    with pytest.raises(ValueError, match="overlap"):
        report.counts(raw)
    values = [np.array([0.0, 1.0]), np.array([0.0, 2.0, 5.0])]
    data = {k: ctl.distribution(values) for k in ctl.RINGS}
    assert data["contact"]["mean"] == 1.6
    sizes = np.array([[len(row)] * 3 for row in values])
    sampled = np.array([[ctl.statistics(row)] * 3 for row in values])
    report.check_statistics(sizes, sampled, data)
    data["contact"]["histogram"][7] += 1
    with pytest.raises(ValueError, match="contact"):
        report.check_statistics(sizes, sampled, data)
    data["contact"]["histogram"][7] -= 1
    data["ring2"]["mean"] = np.mean(sampled[:, 2, 0])
    with pytest.raises(ValueError, match="ring2"):
        report.check_statistics(sizes, sampled, data)


def test_pressure_work_splits_primary_and_sampled_reaction():
    case = driver.Case("orbit", 40, "tunnel")
    phase = 2 * np.pi * (np.arange(1, case.steps + 1) - case.steps) / case.period
    angle = 0.24 + 0.05 * np.sin(phase)
    # Independent quadrature term on the primary foil and its opposite
    # on the mirror. A component at 255/rev aliases into the 256 samples.
    primary = 0.02 * np.cos(phase) + 0.01 * np.cos((ctl.PHASES - 1) * phase)
    zeros = np.zeros_like(angle)
    h = dict(
        angle_rad=angle,
        CL=zeros,
        CD=zeros,
        mirror_dCL=zeros,
        mirror_dCD=zeros,
        CM_ea=zeros,
        mirror_dCM=2 * primary,
    )
    chosen = ctl.sample_steps(case) - 1
    sample = np.column_stack((zeros, zeros, primary))[chosen]
    result = report.temporal_check(case, h, sample, angle[chosen])
    target = ag.TORQUE * np.pi * 0.05
    np.testing.assert_allclose(result["full_cycle_J"], 0)
    np.testing.assert_allclose(result["primary_minus_averaged_J"], target * 0.02, rtol=2e-6)
    np.testing.assert_allclose(result["sample_minus_primary_J"], target * 0.01, rtol=0.004)
    with pytest.raises(ValueError, match="reaction"):
        report.temporal_check(case, h, -sample, angle[chosen])


@pytest.mark.parametrize("n", [40, 80])
def test_closure_changes_no_case_data_and_uses_fixed_windows(n):
    c = driver.Case("static4", n, "wide")
    smag, wale = (ctl.options(c, model) for model in ctl.MODELS)
    assert smag == c.options() and smag["cs"] == 0.16
    assert wale == dict(smag, cs=0.0, cw=0.5, sgs="wale")
    steps = ctl.sample_steps(c)
    assert len(steps) == 800 and steps[0] > c.hold and steps[-1] <= c.steps
    with pytest.raises(ValueError):
        ctl.options(replace(c, n=20), "wale")
    motion = driver.Case("orbit", n, "tunnel")
    phase_steps = ctl.sample_steps(motion).reshape(6, -1)
    assert phase_steps.shape == (6, 256)
    assert phase_steps[-1, -1] == motion.steps
    assert np.all(np.diff(phase_steps, axis=0) == motion.period)


def test_primary_reaction_and_control_work():
    c = driver.Case("orbit", 40, "tunnel")
    state = dict(
        angle_rad=0.26,
        CL=1.0,
        CD=0.05,
        CM_quarter=-0.03,
        mirror_dCL=-0.2,
        mirror_dCD=0.1,
        mirror_dCM=0.04,
    )
    row = [state.get(key, 0.0) for key in driver.HISTORY]
    qx, qz = driver.quarter(0.26) / ag.CHORD
    np.testing.assert_allclose(ctl.primary(c, row), [0.9, 0.1, -0.01 - 0.1 * qx - 0.05 * qz])
    phase = 2 * np.pi * np.arange(6 * ctl.PHASES) / ctl.PHASES
    angle = 0.2 + 0.05 * np.sin(phase)
    loads = np.zeros((len(angle), 5, 3))
    loads[:, 0, 2] = 0.1 * np.cos(phase)
    score = ctl.reconcile(c, angle, loads)
    expected = ag.TORQUE * np.pi * 0.05 * 0.1
    np.testing.assert_allclose(score["total"]["sampled_cycle_work_J"], expected, rtol=2e-4)
    assert score["contact"]["sampled_cycle_work_J"] == [0] * 6


def test_replay_checks_bits(tmp_path):
    file = tmp_path / "test.npz"
    data = dict(history=np.array([0.0, 2.0]), pressure=np.zeros((0, 7)))
    np.savez(file, **data)
    ctl.exact_replay(file, data)
    with pytest.raises(ValueError, match="mismatch"):
        ctl.exact_replay(file, dict(data, history=np.array([-0.0, 2.0])))


def test_paired_rejects_condition_or_sampling_drift(tmp_path):
    case = driver.Case("static4", 40, "wide")
    steps = ctl.sample_steps(case)
    angles = np.full(len(steps), 0.073)
    paths = []
    for i, model in enumerate(ctl.MODELS):
        path = tmp_path / model
        paths.append(path)
        path.mkdir()
        values = np.full((len(steps), 5, 3), 0.25 * i)
        np.savez(path / "series.npz", history=np.zeros(2))
        np.savez(
            path / "survey.npz",
            steps=steps,
            angles=angles,
            loads=values,
            sizes=np.ones((len(steps), 3), int),
            counts=np.ones((len(steps), 8), int),
        )
        meta = dict(
            completed=True,
            exact_replay=True,
            case=asdict(case),
            model=model,
            flow=ctl.options(case, model),
            series_sha256=sha256(path / "series.npz"),
            survey_sha256=sha256(path / "survey.npz"),
            source_sha256=ag.HASHES,
            baseline_series_sha256="same",
            instrument_sha256={},
            astra_sha256={},
            driver_sha256={},
            count_columns=wall.COUNT_COLUMNS,
            rings=ctl.RINGS,
            histogram_lower_edges=ctl.BINS,
            snapshots=len(steps),
            projections=ctl.reconcile(case, angles, values),
            nu_sgs_over_nu={k: ctl.distribution([np.ones(len(steps))]) for k in ctl.RINGS},
        )
        save_json(path / "meta.json", meta)
    assert ctl.paired(paths)["wale_minus_smagorinsky"]["total"]["CD"] == 0.25
    meta["projections"]["near"]["mean"]["CD"] = 0.0
    save_json(path / "meta.json", meta)
    with pytest.raises(ValueError, match="pressure summary"):
        ctl.paired(paths)
    meta["baseline_series_sha256"] = "different"
    save_json(path / "meta.json", meta)
    with pytest.raises(ValueError, match="baseline_series"):
        ctl.paired(paths)
