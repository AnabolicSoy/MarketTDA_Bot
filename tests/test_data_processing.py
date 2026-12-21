import pytest

import dataProcessingModule as dpm


def test_standard_deviation():
    assert dpm.computeStandardDeviation([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2)


def test_euclidian_distance():
    assert dpm.EuclidianDistance([0, 0], [3, 4]) == pytest.approx(5)


def test_price_delta():
    rows = [[0, 0, 0, "100"], [0, 0, 0, "110"], [0, 0, 0, "99"]]
    assert dpm.InterUnitPriceDelta_01(rows) == pytest.approx([0.1, -0.1])
