import os
import shutil
import warnings

import numpy as np
import pytest

import dataSourceHandler as dsh
import NeuralNetModule as nnm

COLS = {"1d": 16, "1h": 10, "15m": 8}
ORD0_1H = ["DHL", "DOC", "DHO", "DLC", "DV", "DVM8", "DTMR", "DTMRMA8", "DP", "DTC"]


@pytest.fixture(autouse=True)
def clean_models():
    yield
    for name in os.listdir("NN"):
        shutil.rmtree(os.path.join("NN", name))


def fill(table, rows):
    dsh.DeleteLibrary_SQL(table)
    dsh.AddData2DArray_SQL(table, [list(row) for row in rows])


def numbered(count, cols, offset=0):
    """Every cell identifies its own row and column: row * 100 + column."""
    return [[offset + row * 100 + col for col in range(cols)] for row in range(count)]


def fill_processed(rows):
    """Processed 1h indicators, with one raw candle per row as after Process All Data."""
    fill("proc_Ord0_Data_1h_s", rows)
    fill("rawData_1h_s", numbered(len(rows), len(dsh.cursor.execute("PRAGMA table_info(rawData_1h_s)").fetchall())))


def create(name="m", neurons=(4,), interval="1h", types=("P0",), history=0, outputs=("DP",),
           activation="relu", optimizer="adam", loss="mse", rate="0.01"):
    return nnm.CreateNewModel(name, list(neurons), activation, interval, list(types), history,
                              list(outputs), optimizer, loss, rate)


def saved(name="m"):
    return np.load(f"NN/{name}/Input_Data.npy"), np.load(f"NN/{name}/Output_Data.npy")


def predictable_candles(count=400, seed=0, target="DP"):
    """The next target value is a linear function of the current DV; everything else is noise."""
    rng = np.random.default_rng(seed)
    rows = rng.normal(100, 1, (count, 10))
    rows[1:, ORD0_1H.index(target)] = 100 + 0.5 * (rows[:-1, ORD0_1H.index("DV")] - 100)
    return rows.tolist()


# ---- CreateNewModel

def test_history_holds_the_previous_candles():
    fill("proc_Ord0_Data_1h_s", numbered(6, 10))
    fill("secondOrderDelta_1h_s", numbered(6, 4, offset=5000))
    create(types=("P0", "S"), history=1)
    x, y = saved()
    p0, s = numbered(6, 10), numbered(6, 4, offset=5000)
    assert x[0].tolist() == p0[1] + s[1] + p0[0] + s[0]
    assert len(x) == len(y) == 4
    assert y[0, 0] == p0[2][8]


def test_hidden_layers_use_the_requested_sizes():
    fill("proc_Ord0_Data_1h_s", numbered(6, 10))
    create(neurons=(7, 5, 3))
    model = nnm.keras.models.load_model("NN/m/modelData.keras")
    assert [layer.units for layer in model.layers] == [7, 5, 3, 1]


def test_only_the_output_layer_is_linear():
    fill("proc_Ord0_Data_1h_s", numbered(6, 10))
    create(neurons=(7, 5))
    model = nnm.keras.models.load_model("NN/m/modelData.keras")
    assert [layer.activation.__name__ for layer in model.layers] == ["relu", "relu", "linear"]


@pytest.mark.parametrize("interval, dp, dtc", [("1d", 14, 15), ("1h", 8, 9), ("15m", 6, 7)])
def test_outputs_come_from_the_named_columns(interval, dp, dtc):
    rows = numbered(5, COLS[interval])
    fill(f"proc_Ord0_Data_{interval}_s", rows)
    create(interval=interval, outputs=("DTC", "DP"))
    assert saved()[1].tolist() == [[row[dtc], row[dp]] for row in rows[1:]]


@pytest.mark.parametrize("bad", [None, float("inf")])
def test_samples_with_invalid_values_are_skipped(bad):
    rows = numbered(8, 10)
    rows[3][5] = bad
    fill("proc_Ord0_Data_1h_s", rows)
    create(history=1)
    x, y = saved()
    # Row 3 is in the window of samples 3 and 4; DVM8 is not an output
    assert x[:, 0].tolist() == [100, 200, 500, 600]
    assert y[:, 0].tolist() == [208, 308, 608, 708]


def test_valid_sample_index_gives_the_current_candle_of_each_sample():
    table = np.array(numbered(8, 10), dtype=float)
    table[3, 5] = np.nan
    assert nnm.ValidSampleIndex(table, table[:, [8]], 1).tolist() == [1, 2, 5, 6]


def test_raw_candles_use_only_price_and_volume_columns():
    # rawData_* may also hold the candle time, which is not an indicator
    columns = dsh.cursor.execute("PRAGMA table_info(rawData_1h_s)").fetchall()
    rows = numbered(4, len(columns))
    fill("rawData_1h_s", rows)
    fill("proc_Ord0_Data_1h_s", numbered(4, 10))
    create(types=("R",))
    assert saved()[0].tolist() == [row[:7] for row in rows[:3]]


def test_new_model_loads_without_warnings():
    fill("proc_Ord0_Data_1h_s", numbered(6, 10))
    create(neurons=(7, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nnm.keras.models.load_model("NN/m/modelData.keras")


@pytest.mark.parametrize("options", [{"optimizer": "nope"}, {"types": ("XX",)}, {"outputs": ("XX",)},
                                     {"activation": "nope"}, {"loss": "nope"}, {"rate": "nope"}])
def test_invalid_settings_leave_no_model_folder(options):
    fill("proc_Ord0_Data_1h_s", numbered(6, 10))
    with pytest.raises(ValueError):
        create(**options)
    assert os.listdir("NN") == []


# ---- TrainModel

def test_split_is_ordered_70_15_15():
    train, val, test = nnm.SplitByTime(200)
    rows = list(range(200))
    assert (len(rows[train]), len(rows[val]), len(rows[test])) == (140, 30, 30)
    assert rows[train] + rows[val] + rows[test] == rows


def test_normalization_is_computed_on_the_training_part_only():
    rows = np.array(predictable_candles(201))
    rows[150:] += 1000
    fill("proc_Ord0_Data_1h_s", rows.tolist())
    create()
    nnm.TrainModel("m", 1, 32, 5)
    x, y = saved()
    norm = np.load("NN/m/normalization.npz")
    np.testing.assert_allclose(norm["inputMean"], x[:140].mean(axis=0))
    np.testing.assert_allclose(norm["inputStd"], x[:140].std(axis=0))
    np.testing.assert_allclose(norm["outputMean"], y[:140].mean(axis=0))
    np.testing.assert_allclose(norm["outputStd"], y[:140].std(axis=0))


def test_training_stops_early_and_keeps_the_best_weights():
    fill("proc_Ord0_Data_1h_s", np.random.default_rng(1).normal(100, 1, (200, 10)).tolist())
    create(neurons=(32,))
    history = nnm.TrainModel("m", 500, 32, 5)
    assert len(history["val_loss"]) < 500
    x, y = saved()
    norm = np.load("NN/m/normalization.npz")
    _, val, _ = nnm.SplitByTime(len(x))
    model = nnm.keras.models.load_model("NN/m/modelData.keras")
    loss = model.evaluate((x[val] - norm["inputMean"]) / norm["inputStd"],
                          (y[val] - norm["outputMean"]) / norm["outputStd"], verbose=0)
    assert loss == pytest.approx(min(history["val_loss"]), rel=1e-3)


@pytest.mark.parametrize("before", ["nothing", "interrupted", "trained"])
def test_only_a_model_without_its_training_is_trained(before, monkeypatch):
    """The script trains the missing models. One that was interrupted has its folder, but not the end of the training."""
    fill_processed(predictable_candles(100))
    if before != "nothing":
        create()
    if before == "trained":
        nnm.TrainModel("m", 1, 32, 5)
    trained = []
    monkeypatch.setattr(nnm, "TrainModel", lambda name, *settings: trained.append(name))
    nnm.TrainMissingModel("m", "1h", ["P0"], 0, "DP")
    assert os.path.exists("NN/m/modelData.keras")
    assert trained == ([] if before == "trained" else ["m"])


# ---- PredictNextCandle

def test_prediction_uses_the_latest_candles_in_original_units():
    rows = predictable_candles()
    fill_processed(rows)
    create(neurons=(16,), history=1, rate="0.03")
    nnm.TrainModel("m", 40, 32, 10)
    rows.append([100.0] * 10)
    rows[-1][ORD0_1H.index("DV")] = 101.5
    fill_processed(rows)
    assert nnm.PredictNextCandle("m")["DP"] == pytest.approx(100.75, abs=0.2)


def test_prediction_rejects_invalid_latest_candle():
    rows = predictable_candles(100)
    fill_processed(rows)
    create()
    nnm.TrainModel("m", 1, 32, 5)
    rows[-1][0] = None
    fill_processed(rows)
    with pytest.raises(ValueError):
        nnm.PredictNextCandle("m")


def test_prediction_requires_a_trained_model():
    fill_processed(predictable_candles(100))
    create()
    with pytest.raises(ValueError):
        nnm.PredictNextCandle("m")


def test_prediction_rejects_processed_data_older_than_the_candles():
    rows = predictable_candles(100)
    fill_processed(rows)
    create()
    nnm.TrainModel("m", 1, 32, 5)
    fill("proc_Ord0_Data_1h_s", rows[:-1])
    with pytest.raises(ValueError, match="Clear and Process Raw Data"):
        nnm.PredictNextCandle("m")


# ---- EvaluateModel

def test_evaluation_compares_against_both_baselines_on_the_test_part():
    fill("proc_Ord0_Data_1h_s", predictable_candles())
    create(neurons=(16,), rate="0.03")
    nnm.TrainModel("m", 40, 32, 10)
    result = nnm.EvaluateModel("m")
    _, y = saved()
    actual = y[nnm.SplitByTime(len(y))[2], 0]
    assert result["noChange"]["mae"] == pytest.approx(np.mean(np.abs(actual - 100)))
    assert result["noChange"]["direction"] is None  # it never points up or down
    assert result["linear"]["mae"] == pytest.approx(0, abs=1e-6)
    assert result["linear"]["direction"] == 100
    assert result["linear"]["mae"] < result["model"]["mae"] < result["noChange"]["mae"]
    assert result["model"]["direction"] > 85


def test_range_is_compared_with_the_range_of_the_current_candle():
    # The current range is not among these inputs
    fill_processed(numbered(40, 10))
    fill("secondOrderDelta_1h_s", numbered(40, 4, offset=5000))
    create(types=("S",), outputs=("DHL",))
    nnm.TrainModel("m", 1, 32, 5)
    # DHL grows by exactly 100 from each candle to the next
    assert nnm.EvaluateModel("m")["noChange"] == {"mae": 100, "direction": None}


def test_range_evaluation_scores_error_and_direction():
    fill_processed(predictable_candles(target="DHL"))
    create(neurons=(16,), outputs=("DHL",), rate="0.03")
    nnm.TrainModel("m", 40, 32, 10)
    result = nnm.EvaluateModel("m")
    assert result["linear"]["mae"] == pytest.approx(0, abs=1e-6)
    assert result["linear"]["direction"] == 100
    assert result["linear"]["mae"] < result["model"]["mae"] < result["noChange"]["mae"]
    assert result["model"]["direction"] > 85


def ranges_by_hour(count=1200, seed=0):
    """DHL depends on the hour only, except for rare spikes; returns the size of each spike."""
    rng = np.random.default_rng(seed)
    spikes = np.where(rng.random(count) < 0.15, 5.0, 0.0)
    rows = np.full((count, 10), 100.0)
    rows[:, 0] = 101 + rng.permutation(24)[np.arange(count) % 24] / 10 + spikes
    fill("proc_Ord0_Data_1h_s", rows.tolist())
    fill("rawData_1h_s", [[1] * 7 + [i * 3_600_000] for i in range(count)])
    return spikes


def test_range_evaluation_includes_the_formula_whatever_the_model_inputs():
    spikes = ranges_by_hour()
    fill("secondOrderDelta_1h_s", np.random.default_rng(1).normal(size=(1200, 4)).tolist())
    create(types=("S",), outputs=("DHL",))
    nnm.TrainModel("m", 1, 256, 5)
    result = nnm.EvaluateModel("m")
    test = nnm.SplitByTime(1199)[2]
    # Its first input is the range of the candle before the predicted one
    assert np.array_equal(np.load("NN/m/Formula_Data.npy")[:, 0], np.load("NN/m/Current_Data.npy")[:, 0])
    # Least absolute error ignores the spikes, so they are all that is left
    assert result["formula"]["mae"] == pytest.approx(spikes[1:][test].mean(), abs=0.02)
    assert result["formula"]["mae"] < result["linear"]["mae"]


def test_formula_is_fitted_on_the_training_part_only():
    ranges_by_hour()
    create(outputs=("DHL",))
    nnm.TrainModel("m", 1, 256, 5)
    before = nnm.EvaluateModel("m")["formula"]
    y = np.load("NN/m/Output_Data.npy")
    y[nnm.SplitByTime(len(y))[1]] += 50
    np.save("NN/m/Output_Data.npy", y)
    assert nnm.EvaluateModel("m")["formula"] == before


def test_formula_is_empty_without_enough_candles_or_without_its_array():
    ranges_by_hour(100)
    create(outputs=("DHL",))
    nnm.TrainModel("m", 1, 256, 5)
    assert nnm.EvaluateModel("m")["formula"] is None
    os.remove("NN/m/Formula_Data.npy")  # models created before it was saved
    assert nnm.EvaluateModel("m")["formula"] is None


def test_evaluation_needs_a_price_or_range_output():
    fill("proc_Ord0_Data_1h_s", numbered(40, 10))
    create(outputs=("DV",))
    nnm.TrainModel("m", 1, 32, 5)
    with pytest.raises(ValueError, match="DP or DHL"):
        nnm.EvaluateModel("m")


# ---- PredictNextDay

def rising_candles(ranges):
    """1h candles with these ranges, in % of the low; each one starts where the previous one ended. 01/01/1970 was a thursday."""
    high = 100 * np.cumprod(1 + np.array(ranges) / 100)
    fill("proc_Ord0_Data_1h_s", [[100.0 + x] + [100.0] * 9 for x in ranges])
    fill("rawData_1h_s", [[1, float(y), float(y / (1 + x / 100)), 1, 1, 1, 1, i * 3_600_000] for i, (x, y) in enumerate(zip(ranges, high))])


@pytest.mark.parametrize("hours, sunday, monday, tuesday", [(53 * 24 - 12, 12, 12, 0), (53 * 24, 0, 24, 0), (54 * 24, 0, 0, 24)])
def test_next_day_is_the_range_of_the_24_hours_ahead(hours, sunday, monday, tuesday):
    rising_candles([0.2 if (x // 24 + 3) % 7 == 0 else 0.1 for x in range(hours)])  # twice as much on mondays
    assert nnm.PredictNextDay() == pytest.approx(100 * 1.001 ** (sunday + tuesday) * 1.002 ** monday, abs=0.1)


def test_next_day_needs_50_days():
    rising_candles([0.1] * 1199)
    assert nnm.PredictNextDay() is None


def test_next_day_is_never_negative():
    # Ranges that shrink to nothing: the next step of the line is below zero
    rising_candles(np.linspace(0.5, 0, 1200).tolist())
    assert nnm.PredictNextDay() == 100


def test_next_day_rejects_processed_data_older_than_the_candles():
    rising_candles([0.1] * 1200)
    dsh.AddData2DArray_SQL("rawData_1h_s", [[1] * 7 + [1200 * 3_600_000]])
    with pytest.raises(ValueError, match="Clear and Process Raw Data"):
        nnm.PredictNextDay()


# ---- PredictRunningHour

def running_hour(*candles):
    """One 1h candle at 00:00, so the predicted one starts at 01:00, and the closed 15m candles ( high, low, close ) from there on.
    The hour before has other prices. All of them are stored as text, as Binance sends them."""
    fill("rawData_1h_s", [[1] * 7 + [0]])
    fill("rawData_15m_s", [["1", str(high), str(low), str(close), "1", 1, "1", i * 900_000]
                           for i, (high, low, close) in enumerate([(300, 100, 200)] * 4 + list(candles))])


def test_hour_that_is_not_running_yet_has_nothing_to_add():
    running_hour()
    assert nnm.PredictRunningHour(101) is None


def test_running_hour_joins_the_prediction_with_what_already_happened():
    running_hour((101, 100.2, 100.4), (100.9, 100, 100.8))  # a range of 1 % so far, with the price 0.1984 % below its top
    low, predicted, high = nnm.PredictRunningHour(102)
    assert low == pytest.approx(101)
    assert predicted == pytest.approx(100 + 0.33 * 2 + 0.97 * 1 - 0.53 * 0.1984, abs=1e-4)
    assert high == pytest.approx(100 + 0.51 * 2 + 1.16 * 1 - 0.59 * 0.1984, abs=1e-4)


@pytest.mark.parametrize("closed", [1, 2, 3])
def test_running_hour_is_never_below_what_already_happened(closed):
    running_hour(*[(102, 100, 101)] * closed)
    low, predicted, high = nnm.PredictRunningHour(100.2)  # less than the 2 % that already happened
    assert low == pytest.approx(102)
    assert low <= predicted <= high


@pytest.mark.parametrize("closed", [1, 2, 3])
def test_running_hour_grows_more_with_the_price_next_to_the_end_of_its_range(closed):
    def predict(price):
        running_hour(*[(101, 100, price)] * closed)
        return nnm.PredictRunningHour(101)

    _, middle, middle_high = predict(100.5)
    for price in (101, 100):
        _, predicted, high = predict(price)
        assert predicted > middle and high > middle_high


def test_running_hour_ignores_the_candles_of_other_hours():
    running_hour(*[(101, 100, 100.5)] * 4, (300, 100, 200))  # the hour is over and the 1h candles are old, its range is known
    assert nnm.PredictRunningHour(105) == pytest.approx([101] * 3)


# ---- ReportModel

def test_report_shows_the_evaluation_and_the_prediction(capsys):
    fill_processed(predictable_candles(100))
    create()
    nnm.TrainModel("m", 1, 32, 5)
    capsys.readouterr()
    nnm.ReportModel("m")
    out = capsys.readouterr().out
    assert "noChange" in out
    assert "m {'DP': " in out


def test_report_says_which_candle_is_predicted(capsys):
    fill("proc_Ord0_Data_1h_s", predictable_candles(100))
    start = 1_767_571_200_000  # 05/01/2026 00:00 UTC
    fill("rawData_1h_s", [[1] * 7 + [start + i * 3_600_000] for i in range(100)])
    create()
    nnm.TrainModel("m", 1, 32, 5)
    capsys.readouterr()
    nnm.ReportModel("m")
    assert "for the candle of 2026-01-09 04:00 UTC" in capsys.readouterr().out


def test_report_without_candles_gives_the_reason():
    fill_processed(predictable_candles(100))
    create()
    nnm.TrainModel("m", 1, 32, 5)
    dsh.DeleteLibrary_SQL("proc_Ord0_Data_1h_s")
    dsh.DeleteLibrary_SQL("rawData_1h_s")
    with pytest.raises(ValueError, match="not enough candles"):
        nnm.ReportModel("m")


def test_report_without_the_sample_arrays_still_predicts(capsys):
    # They are not in git, so a fresh clone only has the trained model
    fill_processed(predictable_candles(100))
    create()
    nnm.TrainModel("m", 1, 32, 5)
    for name in ("Input", "Output", "Current"):
        os.remove(f"NN/m/{name}_Data.npy")
    capsys.readouterr()
    nnm.ReportModel("m")
    out = capsys.readouterr().out
    assert "can not be evaluated" in out
    assert "m {'DP': " in out
