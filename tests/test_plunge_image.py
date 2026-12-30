"""A reflected half-wing must preserve work and disclose loss of symmetry."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from terra.output import Run, save_json
from terra.plunge import Plunge, _sample, _track, estimate_plunge
from terra.plunge_added import influence
from terra.plunge_image import IMAGE_HISTORY, RootImage, image_report, root_index
from tools.plunge_audit import check_fields, read
from tools.plunge_inertia import mobility, roma
from tools.plunge_plot import protocol, reflected_pairs


class Water:
    """Known raw pairs and trigonometric fields even or odd about the root."""

    def __init__(self, c, forces=None, leak=0.0):
        self.step = 0
        self.shape = c.flow_options["shape"]
        self.dx, self.dt = c.dx, c.dt
        self.center = root_index(c) / 2
        self.leak = leak
        self.forces = forces
        self.pending = None

    def trial(self, positions, velocities, areas):
        self.pending = (positions, velocities, areas)
        return self.forces if self.forces is not None else np.zeros_like(positions)

    def diagnostics(self):
        work = 0.0 if self.forces is None else self.dt * np.sum(self.forces * self.pending[1])
        return dict(
            ib_body_work=work, ib_fluid_energy_change=-2 * abs(work), slip_rms=0.0, slip_max=0.0
        )

    def commit(self):
        assert self.pending is not None
        self.step += 1
        self.pending = None

    def rollback(self):
        self.pending = None

    def probes(self, idx):
        theta = 2 * np.pi * (idx[:, 1] - self.center) / self.shape[1]
        return dict(
            velocity=np.column_stack(
                [np.cos(theta), np.sin(theta) + self.leak, 0.4 * np.cos(3 * theta)]
            ),
            pressure=2 * np.cos(2 * theta) + self.leak * np.sin(theta),
            nu_sgs=np.zeros_like(theta),
        )


def test_reflection_sign_work_commit_and_rollback():
    c = Plunge(root_image=True)
    x = np.array([[0.02, 0.04, -0.01], [0.07, 0.10, 0.02]])
    v = np.array([[0.03, 0.01, 0.40], [-0.02, 0.25, 0.06]])
    a = np.array([0.3, 0.4])
    loads = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [-3.0, -5.0, 2.0]])
    raw = Water(c, loads)
    image = RootImage(raw, c)
    f = image.trial(x, v, a)
    np.testing.assert_allclose(raw.pending[0], np.vstack([x, x * [1, -1, 1]]))
    np.testing.assert_allclose(raw.pending[1], np.vstack([v, v * [1, -1, 1]]))
    np.testing.assert_allclose(raw.pending[2], np.r_[a, a])
    np.testing.assert_allclose(f, [[4.0, -3.0, 6.0], [0.5, 5.0, 4.0]])
    diag = image.diagnostics()
    assert diag["image_half_lift_split_N"] == pytest.approx(-1.0)
    assert diag["ib_body_work"] == pytest.approx(c.dt * np.sum(f * v))
    assert diag["ib_fluid_energy_change"] == pytest.approx(
        -abs(c.dt * np.sum(loads * raw.pending[1]))
    )
    assert abs(diag["image_work_defect_J"]) < 1.0e-17
    assert diag["image_odd_N"] > 0
    image.commit()
    assert image.step == 1 and image.diagnostics() == diag
    raw.forces = loads * 3
    image.trial(x, v, a)
    assert image.diagnostics()["ib_body_work"] == pytest.approx(3 * diag["ib_body_work"])
    image.rollback()
    assert image.step == 1 and image.diagnostics() == diag and raw.pending is None
    image.trial(x, v, a)
    with pytest.raises(ValueError, match="half-domain"):
        image.trial(x * [1.0, -1.0, 1.0], v, a)
    assert raw.pending is None and image.diagnostics() == diag


@pytest.mark.parametrize("n", [6, 8])
@pytest.mark.parametrize("leak", [0.0, 0.01])
def test_plane_leakage_and_paired_probe_parity(n, leak):
    c = Plunge(root_image=True, cells_per_chord=n)
    image = RootImage(Water(c, leak=leak), c)
    d = c.dynamics()
    f = image.trial(
        d.surface.reference, np.ones_like(d.surface.reference), np.ones(d.surface.count)
    )
    assert np.all(f == 0)
    frame = dict(**_sample(image), **image.image_fields())
    h = {k: np.array([image.diagnostics()[k]]) for k in IMAGE_HISTORY}
    report = image_report(c, h, [frame])
    # Biases with the wrong parity survive at y=0. The slice difference sees
    # the full difference between the odd partner and its reflected velocity.
    np.testing.assert_allclose(frame["root_velocity_y"], leak, atol=1.0e-15)
    assert report["sampled_peak_root_normal_U"] == pytest.approx(
        leak / c.reference_speed_m_s, abs=1.0e-13
    )
    assert report["sampled_peak_velocity_defect_U"] == pytest.approx(
        2 * leak / c.reference_speed_m_s, abs=1.0e-13
    )
    if leak:
        assert report["sampled_peak_pressure_defect_Cp"] > 0
    else:
        assert report["sampled_peak_pressure_defect_Cp"] < 1.0e-14


def test_pressure_image_matches_explicit_pair_and_vortex_panels():
    x = np.array([[3.0, 6.1, 3.5], [5.1, 8.25, 2.6], [2.0, 8.9, 3.0]])
    shape = (10, 12, 11)
    m = len(x)
    nodes, J = roma(x, np.zeros(3), 1.0, shape)
    image = mobility(nodes, J, shape, image_index=9)
    copies = x.copy()
    copies[:, 1] = 9 - x[:, 1]
    both, Q = roma(np.vstack([x, copies]), np.zeros(3), 1.0, shape)
    full = mobility(both, Q, shape).reshape(6 * m, 6 * m)
    T = np.zeros((3, 2 * m, 3, m))
    for k, sign in enumerate([1.0, -1.0, 1.0]):
        T[k, :m, k] = np.eye(m)
        T[k, m:, k] = np.eye(m) * sign
    U = T.reshape(6 * m, 3 * m)
    np.testing.assert_allclose(image.reshape(3 * m, 3 * m), 0.5 * U.T @ full @ U, atol=1.0e-14)
    # A unit normal potential jump is even across the root plane.
    rows = 3
    fold = np.kron(np.eye(2), np.vstack([np.eye(rows)[::-1], np.eye(rows)]))
    A = influence(2, 2 * rows, 0.03, 0.02)
    np.testing.assert_allclose(
        0.5 * fold.T @ A @ fold, influence(2, rows, 0.03, 0.02, mirror=1), atol=1.0e-13
    )


def test_geometry_guard_archive_and_timing(tmp_path):
    with pytest.raises(ValueError, match="halfway"):
        Plunge(root_image=True, specimen={"span_m": 0.149})
    with pytest.raises(ValueError, match="touch"):
        Plunge(root_image=True, box=(2, 5, 3, 4))
    c = Plunge(
        root_image=True,
        cells_per_chord=6,
        wall_cells=(6, 10),
        order=(2, 3),
        modes=4,
        steps=15,
        snapshots=3,
    )
    case = dict(kind="plunge", **asdict(c))
    path = tmp_path / "pilot"
    with Run(path, case) as run:
        run.metadata.update(
            astra=c.flow_options,
            specimen=asdict(c.plate),
            prescribed=asdict(c.motion),
            dt_s=c.dt,
            reference_force_N=c.lift_unit_N,
            dry_Hz=c.dynamics().plate.Hz[: c.modes],
            astra_sha256={},
            root_image=dict(
                twice_root_index=root_index(c), half_markers=c.markers // 2, plane_y_m=0.0
            ),
        )
        summary = _track(c, run, c.dynamics(), Water(c))
        save_json(path / "summary.json", summary)
    h = np.genfromtxt(path / "history.csv", delimiter=",", names=True)
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        checks = check_fields(c, h, data)
    assert checks["root_image"] == summary["root_image"]
    assert checks["root_image"]["sampled_peak_root_normal_U"] < 1.0e-13
    with pytest.raises(ValueError, match="short pilot"):
        read(path)
    assert read(path, allow_pilot=True)["signals"] is None
    report = estimate_plunge(case, pilot=path)
    assert report["markers"] == summary["markers"] == 120
    assert (
        report["raw_frame_bytes"] > estimate_plunge(dict(case, root_image=False))["raw_frame_bytes"]
    )
    with pytest.raises(ValueError, match="pilot mismatch"):
        estimate_plunge(dict(case, root_image=False), pilot=path)


def test_image_inputs_change_only_root_boundary():
    cases = Path(__file__).resolve().parents[1] / "cases"
    base = protocol()
    controls = {}
    images = []
    for stem, key in [("pulse", "pulse-grip"), ("wing", "wing-grip"), ("rigid", "rigid")]:
        data = json.loads((cases / ("plunge-" + stem + "-image.json")).read_text())
        assert data.pop("kind") == "plunge"
        c = Plunge(**data)
        assert c.root_image and c.markers == 768
        expected = base[key, 360]
        assert c.reference_speed_m_s == pytest.approx(expected.reference_speed_m_s, rel=1.0e-14)
        assert (
            replace(c, root_image=False, reference_speed_m_s=expected.reference_speed_m_s)
            == expected
        )
        controls[key, 360] = dict(
            case=asdict(replace(c, root_image=False)), astra_sha256={"flow": "same"}
        )
        images.append(
            dict(
                case=data,
                astra_sha256={"flow": "same"},
                signals={"cycles": [0] * 10},
                summary={"root_image": {"force_odd_over_even": 0.0}},
            )
        )
        if stem == "wing":
            pilot = json.loads((cases / "plunge-image-pilot.json").read_text())
            pilot.pop("kind")
            assert replace(c, steps=480, snapshots=9) == Plunge(**pilot)
    assert set(reflected_pairs(controls, images)) == {"pulse-grip", "wing-grip", "rigid"}
    images[1]["case"]["ib_iterations"] = 3
    with pytest.raises(ValueError, match="differs"):
        reflected_pairs(controls, images)
    images[1]["case"]["ib_iterations"] = 6
    images[0]["astra_sha256"]["flow"] = "other"
    with pytest.raises(ValueError, match="different ASTRA"):
        reflected_pairs(controls, images)
