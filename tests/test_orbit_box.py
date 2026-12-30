"""Prescribed cantilever motion must stay on the fine grid through every phase."""

import json

import numpy as np
import pytest

from terra.output import Run
from terra.refinement import _CHANNELS
from tools.beam_orbit import box_margin, checked_model, setup, solve, trajectory
from tools.beam_orbit_audit import _history
from tools.neutral_mode import reference
from tools.refined_pair import grid_diagnostics

BOX = [[10, 4, 10], [68, 90, 36]]


def test_margin_over_whole_path_including_pilot():
    ref = reference()
    cfg = setup(ref, "sharp", 16, 0.05, pilot=True, fine_box=BOX)
    c, d, m = checked_model(cfg, ref)
    n = cfg["steps_per_period"]
    q, _, _ = trajectory(ref, 0.05, n, 3 * n)
    x = (m.points - c.flow_options["origin"]) / c.dx
    lo, hi = np.array(BOX)
    margin = box_margin(c, d, m, ref, 0.05)
    assert margin > 10 and c.steps < n
    samples = []
    for value in q[2 * n :: 65]:
        pos = x + np.einsum("k,kij->ij", value, d.phi) / c.dx
        samples.append(np.minimum(pos - lo, hi - pos).min())
    assert 0 <= min(samples) - margin < 1e-6
    cfg["beam"]["fine_box"][1][1] = 88
    with pytest.raises(ValueError, match="entire orbit"):
        checked_model(cfg, ref)
    assert BOX[1][1] == 90
    with pytest.raises(ValueError, match="integer triplets"):
        setup(ref, "sharp", 16, 0.05, fine_box=[[1, 2, 3.5], [3, 4, 5]])


def test_sync_count_peaks_and_signed_transfers():
    x = np.array([0, 2, 0, -1, 0])
    h = dict(grid_sync=np.array([0, 1, 0, 1, 0]), step=np.arange(1, 6))
    s = dict(grid_synchronizations=2)
    for k in _CHANNELS.values():
        h[k] = x.copy()
        s["max_abs_" + k] = 2
        if k.startswith("grid_flux"):
            s["sum_" + k] = 1
    assert grid_diagnostics(h, s)["grid_flux_x_Ns"]["mean"] == 0.5
    with pytest.raises(ValueError, match="flux total"):
        grid_diagnostics(h, dict(s, sum_grid_flux_x_Ns=-1))
    with pytest.raises(ValueError, match="count"):
        grid_diagnostics(h, dict(s, grid_synchronizations=3))
    h["grid_velocity_max_m_s"][2] = 1
    with pytest.raises(ValueError, match="unaccounted"):
        grid_diagnostics(h, s)


@pytest.mark.astra
@pytest.mark.parametrize("wall", ["sharp", "roma"])
def test_boxed_motion_uses_synchronized_diagnostics(tmp_path, wall):
    pytest.importorskip("astra_les")
    pytest.importorskip("refined_les")
    ref = reference()
    cfg = setup(ref, wall, 16, 0.05, pilot=True, fine_box=BOX)
    cfg["beam"].update(steps=5, snapshots=2)
    p = tmp_path / "pilot"
    with Run(p, cfg) as run:
        solve(cfg, ref, run)
    data = json.loads((p / "summary.json").read_text())
    assert data["motion_margin_dx"] > 10
    assert data["grid_synchronizations"] == 2
    assert grid_diagnostics(_history(p, 5), data)["grid_pressure_max_Pa"]["peak"] > 0
    assert json.loads((p / "metadata.json").read_text())["astra"]["fine_box"] == BOX
