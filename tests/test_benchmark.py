from terra.benchmark import lame_study, ring_run


def test_lame():
    rows = lame_study()
    for coarse, fine in zip(rows, rows[1:]):
        assert fine["ur_L2"] < coarse["ur_L2"]
        assert fine["hoop_L2"] < coarse["hoop_L2"]
    assert rows[-1]["ur_L2"] < 0.01
    assert rows[-1]["hoop_L2"] < 0.01


def test_two_sided_tube():
    case = ring_run(2, 24, 48, cycles=2)
    assert case["seed_modal_assurance"] > 0.99
    assert case["spatial_error"] < 0.02
    assert case["relative_energy_error"] < 1e-6
    assert case["displacement_error"] < 1e-6
    assert case["max_ratio"] <= 1.0
