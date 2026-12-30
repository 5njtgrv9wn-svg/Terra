"""Independent boundary, power and time-stepping checks for tools/layers.py."""

import json
from inspect import signature

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.shear import _marker_options
from tools.layers import (
    DRIVER,
    G_STAR,
    RHO,
    SHEET_PA,
    Case,
    H,
    Stokes,
    W,
    _fit,
    _mobility,
    _velocities,
    compare,
    convergence,
    discrete,
    discrete_budget,
    errors,
    main,
    mobility_bias,
)


@pytest.mark.parametrize("case", [Case("shear", 16), Case("sandwich", 8)])
def test_continuum_boundary_conditions_and_power(case):
    ref = Stokes(case)
    u, traction, fluid = ref.mode()
    solid = ref.solid(np.array([0, H]))
    if case.sheet:
        liq = case.liquids[0]
        k, q = W * np.sqrt(RHO / G_STAR), np.sqrt(1j * W / liq.nu)
        load = 2j * W * liq.viscosity * q * np.tanh(q * case.depth / 2)
        wall = SHEET_PA / (G_STAR * k / np.tan(k * H) + load)
        assert_allclose(u[[0, -1]], [0, wall], rtol=1e-11)
        assert_allclose(traction, [-load * wall], rtol=1e-11)
        ends = ref.fluid(0, np.array([0, case.depth]))
        assert_allclose(ends[:, 0], 1j * W * wall, rtol=1e-11)
        assert_allclose(ends[0, 1] - ends[1, 1] + SHEET_PA, solid[1, 1])
    else:
        assert_allclose(fluid[-1], [0, DRIVER], atol=1e-14)
        assert_allclose(traction, [-solid[0, 1], solid[1, 1]])
        for j, sign in enumerate([-1, 1]):
            assert_allclose(traction[j], sign * ref.fluid(j, np.array([0]))[0, 1])
    assert_allclose(fluid[0], 1j * W * u[case.walls], rtol=1e-11)
    power = ref.energy()
    assert power["supply_W"] > power["damping_W"] > 0
    assert abs(power["total_residual_W"]) < 1e-11 * power["supply_W"]
    assert abs(power["solid_residual_W"]) < 1e-11 * power["supply_W"]


@pytest.mark.parametrize("case", [Case("shear", 32), Case("sandwich", 12)])
def test_fourier_reduction_against_real_space_streaming(case):
    """Recover the two post-step moments directly from streamed plane groups."""
    for liq in case.liquids:
        planes, projected = _mobility(case, liq, "roma")
        jump = np.arange(1, planes.shape[1] + 1) * (0.3 - 0.4j)
        u = planes @ jump
        phi = np.exp(1j * W * case.dt)
        keep = 1 - 1 / (0.5 + 3 * liq.nu * case.dt / case.dx**2)
        shift = np.roll(np.eye(len(u)), 1, axis=0)
        stress = np.linalg.solve(
            phi * np.eye(len(u)) - keep * (shift + shift.T) / 2,
            keep * (shift - shift.T) @ u / 6,
        )
        stay = 2 * u / 3
        up = np.roll(u / 6 + stress / 2, 1)
        down = np.roll(u / 6 - stress / 2, -1)
        forcing = np.zeros_like(u)
        forcing[:: case.n] = jump
        spread = (np.roll(forcing, 1) + 4 * forcing + np.roll(forcing, -1)) / 6
        assert_allclose(stay + up + down + phi * spread, phi * u, atol=1e-12)
        assert_allclose(keep * (up - down), phi * stress, atol=1e-12)
        fine = (np.roll(u, 1) + 4 * u + np.roll(u, -1)) / 6
        assert_allclose(projected @ jump, fine[:: case.n])


@pytest.mark.parametrize("case", [Case("shear", 64), Case("sandwich", 16)])
def test_discrete_coupled_steady_limit_refines(case):
    finer = Case(case.kind, case.n * 2)
    coarse = errors(case, discrete(case), Stokes(case).mode())
    fine = errors(finer, discrete(finer), Stokes(finer).mode())
    assert fine["solid"] < 0.6 * coarse["solid"]
    for liq in case.liquids:
        for key in ("wall", "traction", "velocity"):
            assert fine[liq.name][key] < 0.6 * coarse[liq.name][key]


def test_first_harmonic_phase_and_dc_offset():
    phases = 2 * np.pi * np.arange(1, 257) / 256
    signal = np.column_stack([np.cos(phases + 1.2), np.sin(phases)])
    assert_allclose(_fit(signal + [0.03, -0.5]), [np.exp(1.2j), -1j], atol=1e-15)


def test_wall_velocity_includes_startup_motion():
    v = np.sin(np.arange(401) / 11) * np.linspace(0, 1, 401)
    dt = 1.0e-4
    u = dt / 2 * np.cumsum(v[1:] + v[:-1])
    assert_allclose(_velocities(u, dt), v[1:], atol=1e-13)


@pytest.mark.parametrize(
    ("kind", "n"), [("shear", 16), ("shear", 128), ("sandwich", 8), ("sandwich", 32)]
)
@pytest.mark.parametrize("kernel", ["roma", "linear"])
def test_steady_projection_and_predictor_budget(kind, n, kernel):
    c = Case(kind, n, marker_kernel=kernel)
    power = discrete_budget(c, discrete(c))
    assert power["supply_W"] > power["damping_W"] > 0
    assert abs(power["residual_W"]) < 1e-10 * power["supply_W"]
    for fluid in c.liquids:
        side = power[fluid.name]
        assert side["projection_loss_W"] > 0
        assert side["recovered_traction_error"] < 1e-10
        assert side["unsupported_impulse_fraction"] < 1e-10


@pytest.mark.parametrize("case", [Case("shear", 2048), Case("sandwich", 1024)])
@pytest.mark.parametrize(
    ("kernel", "offset"), [("roma", 0), ("linear", 0), ("linear", 0.25), ("linear", 0.5)]
)
def test_leading_bias_in_plane_mobility(case, kernel, offset):
    # A scalar FFT of the plane response needs no 3-D lattice allocations.
    for liq in case.liquids:
        bias = mobility_bias(case, liq, kernel, offset)
        assert abs(complex(bias["real"], bias["imag"]) - bias["limit"]) < 0.005


def test_marker_kernel_legacy_compatibility():
    def earlier(shape):
        return shape

    def updated(shape, marker_kernel="roma"):
        return shape, marker_kernel

    assert _marker_options(earlier, "roma") == {}
    assert _marker_options(updated, "linear") == {"marker_kernel": "linear"}
    assert _marker_options(updated, "roma") == {"marker_kernel": "roma"}
    with pytest.raises(RuntimeError, match="updated ASTRA"):
        _marker_options(earlier, "linear")
    with pytest.raises(ValueError, match="marker_kernel"):
        _marker_options(updated, "unknown")


@pytest.mark.astra
def test_half_cell_oscillating_plane_mobility():
    """Measure the complex velocity per applied shear stress at half a cell."""
    astra = pytest.importorskip("astra_les")
    if "marker_kernel" not in signature(astra.Flow).parameters:
        pytest.skip("earlier ASTRA wrapper supports only the Roma kernel")
    c = Case("shear", 16, marker_kernel="linear")
    liq = c.liquids[0]
    _, response = _mobility(c, liq, "linear", 0.5)
    expected = c.dt / (liq.rho * c.dx) * response[0, 0]
    xy = np.mgrid[:4, :4].reshape(2, -1).T * c.dx
    positions = np.column_stack([xy, np.full(len(xy), c.dx / 2)])
    target = np.zeros_like(positions)
    area = np.full(len(xy), c.dx**2)

    def measure(amplitude):
        stresses = np.empty(c.samples)
        # Start at rest. Decay of the slowest Stokes mode over 19.5 s is < 4e-11.
        with astra.Flow(
            (4, 4, c.n),
            c.dx,
            c.dt,
            liq.rho,
            liq.nu,
            boundary="periodic",
            cs=0,
            ib_iterations=1,
            marker_kernel="linear",
        ) as fluid:
            for i in range(40 * c.samples):
                phase = (i + 1) * W * c.dt
                positions[:, 0] = xy[:, 0] + amplitude / W * np.sin(phase)
                target[:, 0] = amplitude * np.cos(phase)
                load = fluid.trial(positions, target, area)
                fluid.commit()
                stresses[i % c.samples] = -load[:, 0].sum() / area.sum()
        return amplitude / _fit(stresses)

    # The Fourier model is linearized. Halving the speed should remove
    # three quarters of the leading finite-amplitude error in mobility.
    large, small = measure(5e-4), measure(2.5e-4)
    assert_allclose(small, expected, rtol=1e-8)
    assert abs(small - expected) < 0.3 * abs(large - expected)
    assert_allclose((4 * small - large) / 3, expected, rtol=1e-10)


def test_convergence_uses_matching_kernels_only():
    runs = [
        dict(kind="shear", n=64, periods=8, marker_kernel=k, full_solid_error=v, continuum_error={})
        for k, v in [("roma", 0.2), ("linear", 0.05)]
    ]
    baseline = dict(
        shear=[
            dict(
                planes=32,
                full_solid_error=0.4,
                wall_complex_error=0.4,
                stress_error=0.4,
                fluid_velocity_error=0.4,
            )
        ]
    )
    for entry in runs:
        entry["continuum_error"] = dict(fluid=dict(wall=0.2, traction=0.2, velocity=0.2))
    orders = convergence(runs, baseline)
    assert orders["shear"]["roma"][0]["order"]["solid"] == pytest.approx(1)
    assert not orders["shear"]["linear"]


@pytest.mark.astra
@pytest.mark.parametrize("kernel", ["roma", "linear"])
def test_completed_archives_and_discrete_response(tmp_path, kernel):
    astra = pytest.importorskip("astra_les")
    if kernel == "linear" and "marker_kernel" not in signature(astra.Flow).parameters:
        pytest.skip("earlier ASTRA wrapper supports only the Roma kernel")
    main(["run", str(tmp_path), "--shear", "16", "--sandwich", "8", "--marker-kernel", kernel])
    suffix = "-linear" if kernel == "linear" else ""
    runs = [tmp_path / f"layer-{name}{suffix}-{n}" for name, n in [("shear", 16), ("sandwich", 8)]]
    out = tmp_path / "results.json"
    main(["compare", *map(str, runs), "--out", str(out), "--replay"])
    sheet, solid = json.loads(out.read_text())["runs"]
    for row in [sheet, solid]:
        assert row["marker_kernel"] == kernel
        assert max(row["history_relative_l2"].values()) < 1e-6
        assert row["departure_from_discrete"]["solid"] < 1e-3
        assert row["solid_departure_from_plane_mean"] < 1e-7
        assert row["full_solid_error"] == pytest.approx(row["continuum_error"]["solid"])
        for liq in Case(row["kind"], row["n"]).liquids:
            for error in row["departure_from_discrete"][liq.name].values():
                assert error < 1e-3
    assert solid["snapshots"]["defect_over_peak_sampled_energy"] < 1e-10
    # A postprocessor must reject incomplete runs even with all files present.
    status = runs[0] / "status.json"
    complete = status.read_text()
    try:
        status.write_text('{"status":"running"}')
        with pytest.raises(ValueError, match="completed"):
            compare(runs[0])
    finally:
        status.write_text(complete)
