from __future__ import annotations

import numpy as np

from src.fuzzy.membership import triangular, trapezoidal


def test_triangular_shoulder_shapes_behave_as_expected() -> None:
    x = np.array([0.0, 0.1, 0.3, 0.45, 0.8, 1.0])
    low = triangular(x, 0.0, 0.0, 0.45)
    high = triangular(x, 0.55, 1.0, 1.0)

    assert np.isclose(low[0], 1.0)
    assert low[1] > low[2] > low[3]
    assert np.isclose(low[-1], 0.0)

    assert np.isclose(high[0], 0.0)
    assert high[-1] == 1.0
    assert high[-2] > high[2]


def test_trapezoidal_membership_is_bounded() -> None:
    x = np.linspace(0.0, 1.0, 101)
    values = trapezoidal(x, 0.0, 0.0, 0.2, 0.45)

    assert np.all(values >= 0.0)
    assert np.all(values <= 1.0)
    assert np.isclose(values[0], 1.0)
