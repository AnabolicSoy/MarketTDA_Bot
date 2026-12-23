"""Model inputs that describe the recent range ('V') and the time of the predicted candle ('T')."""
from datetime import datetime, timezone

import numpy as np
import pytest

import dataSourceHandler as dsh
import NeuralNetModule as nnm

HOUR = 60 * 60 * 1000
START = int(datetime(2026, 1, 5, tzinfo=timezone.utc).timestamp() * 1000)  # a monday, 00:00 UTC
WINDOWS = (1, 3, 6, 24, 168)


@pytest.fixture(autouse=True)
def models_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(nnm, "fileAdress", str(tmp_path) + "/")


def fill_candles(ranges, step=HOUR, interval="1h", columns=10):
    """One candle per range (DHL, the first indicator); the other indicators are constant."""
    raw, processed = f"rawData_{interval}_s", f"proc_Ord0_Data_{interval}_s"
    dsh.DeleteLibrary_SQL(raw)
    dsh.DeleteLibrary_SQL(processed)
    dsh.AddData2DArray_SQL(raw, [[1, 1, 1, 1, 1, 1, 1, START + i * step] for i in range(len(ranges))])
    dsh.AddData2DArray_SQL(processed, [[float(r)] + [100.0] * (columns - 1) for r in ranges])


def test_range_input_averages_the_last_candles_with_the_current_one():
    ranges = np.random.default_rng(0).uniform(100, 103, 200)
    fill_candles(ranges)
    table = nnm.LoadInputTable("1h", ["V"])
    assert table.shape == (200, 5)
    for row in (167, 199):
        assert table[row] == pytest.approx([ranges[row + 1 - n:row + 1].mean() for n in WINDOWS])


def test_range_input_is_undefined_until_there_are_enough_candles():
    fill_candles(np.full(170, 101.0))
    finite = np.isfinite(nnm.LoadInputTable("1h", ["V"]))
    assert [int(np.argmax(column)) for column in finite.T] == [n - 1 for n in WINDOWS]


def test_range_input_does_not_change_with_later_candles():
    ranges = np.random.default_rng(1).uniform(100, 103, 200)
    fill_candles(ranges[:180])
    before = nnm.LoadInputTable("1h", ["V"])
    fill_candles(ranges)
    assert np.array_equal(nnm.LoadInputTable("1h", ["V"])[:180], before, equal_nan=True)


def test_time_input_marks_the_hour_and_weekday_of_the_next_candle():
    fill_candles(np.full(7 * 24, 101.0))
    table = nnm.LoadInputTable("1h", ["T"])
    assert table.shape == (7 * 24, 24 + 7)
    assert (table.sum(axis=1) == 2).all()
    hour, weekday = table[:, :24].argmax(axis=1), table[:, 24:].argmax(axis=1)
    assert (hour[0], weekday[0]) == (1, 0)          # monday 00:00 predicts monday 01:00
    assert (hour[23], weekday[23]) == (0, 1)        # monday 23:00 predicts tuesday 00:00
    assert (hour[-1], weekday[-1]) == (0, 0)        # sunday 23:00 predicts monday 00:00


@pytest.mark.parametrize("interval, step, columns, expected", [
    ("1d", 24 * HOUR, 16, (0, 1)),         # monday predicts tuesday
    ("15m", HOUR // 4, 8, (0, 0)),         # monday 00:00 predicts monday 00:15
])
def test_time_input_follows_the_model_interval(interval, step, columns, expected):
    fill_candles(np.full(3, 101.0), step, interval, columns)
    first = nnm.LoadInputTable(interval, ["T"])[0]
    assert (first[:24].argmax(), first[24:].argmax()) == expected


def test_trained_model_predicts_the_range_of_the_next_hour():
    """The range only depends on the hour, so only the time of the predicted candle can explain it."""
    hours = np.arange(24 * 60 + 9)                  # the last candle opens at 08:00, the predicted one at 09:00
    by_hour = 101 + np.random.default_rng(2).permutation(24) / 10
    fill_candles(by_hour[hours % 24])
    nnm.keras.utils.set_random_seed(0)
    nnm.CreateNewModel("m", [16], "relu", "1h", ["V", "T"], 0, ["DHL"], "adam", "mse", "0.01")
    nnm.TrainModel("m", 60, 32, 10)
    assert nnm.PredictNextCandle("m")["DHL"] == pytest.approx(by_hour[9], abs=0.1)
