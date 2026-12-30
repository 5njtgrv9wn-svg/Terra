"""A design change has to be evaluated under the same loads as its reference."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.peak_design import costs, equal, settings


def test_keep_the_same_budget_and_supports():
    event = json.loads((Path(__file__).parents[1] / "cases/wing-global-peak.json").read_text())
    regular = event.copy()
    del regular["include_global_peak"]
    assert settings(regular, event) == 8001
    for bad in (dict(regular, first_step=1), dict(regular, spars=[8, 10]), event):
        with pytest.raises(ValueError, match="only inclusion"):
            settings(bad, event)
    with pytest.raises(ValueError, match="only inclusion"):
        settings(regular, dict(event, include_global_peak=1))


def test_early_load_and_regular_load_means_are_separate():
    c = costs(np.array([10.0, 1.0, 3.0]), np.array([3, 5, 20]), np.array([5, 20]), 3)
    assert c["regular_mean_J"] == 2
    assert c["event_J"] == 10
    assert c["combined_mean_J"] == pytest.approx(14 / 3)
    assert c["event_share"] == pytest.approx(10 / 14)
    with pytest.raises(ValueError, match="loads"):
        equal([1, 3], [3, 1], "loads")


@pytest.mark.parametrize(
    "steps,values",
    [
        ([5, 20], [1, 3]),
        ([3, 3, 5, 20], [1, 1, 2, 3]),
        ([3, 5, 20], [1, -2, 3]),
        ([3, 5, 20], [1, 2, np.nan]),
        ([3, 20, 5], [1, 2, 3]),
        ([3, 5, 10, 20], [1, 2, 3, 4]),
        ([3, 5, 20], [1, 2]),
    ],
)
def test_unequal_load_sets(steps, values):
    with pytest.raises(ValueError, match="distinct"):
        costs(np.asarray(values), np.asarray(steps), np.array([5, 20]), 3)
