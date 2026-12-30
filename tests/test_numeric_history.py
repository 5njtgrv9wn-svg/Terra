import numpy as np
import pytest

from terra.output import numeric_history


def test_wide_numeric_history(tmp_path):
    path = tmp_path / "history.csv"
    names = ["step", "time_s", *(f"gas{i}_work_J" for i in range(260))]
    values = np.random.default_rng(819).normal(size=(20, len(names)))
    values[:, 0] = np.arange(1, len(values) + 1)
    np.savetxt(path, values, delimiter=",", header=",".join(names), comments="", newline="\r\n")
    record = numeric_history(path)
    assert record.dtype.names == tuple(names)
    assert record.nbytes == values.nbytes
    np.testing.assert_array_equal(record.view(float).reshape(values.shape), values)
    np.testing.assert_array_equal(record, np.genfromtxt(path, names=True, delimiter=","))


@pytest.mark.parametrize(
    "bad",
    [
        "a,a\n1,2\n",
        "a,,c\n1,2,3\n",
        "a,b\n1\n",
        "a,b\n1,2,3\n",
        "a,b\n1,nan\n",
        "a,b\n1,2#bad\n",
    ],
)
def test_invalid_history(tmp_path, bad):
    path = tmp_path / "history.csv"
    path.write_text(bad)
    with pytest.raises(ValueError):
        numeric_history(path)
