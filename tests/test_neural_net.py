import glob
import os
import runpy
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

import dataSourceHandler as dsh
import NeuralNetModule as nnm

# keras is imported inside the tests that need it: it takes seconds, and the others run without it

COLS = {"1d": 16, "1h": 10, "15m": 8}
ORD0_1H = ["DHL", "DOC", "DHO", "DLC", "DV", "DVM8", "DTMR", "DTMRMA8", "DP", "DTC"]


@pytest.fixture(autouse=True)
def models_folder(tmp_path, monkeypatch):
    """A folder of models for each test: what one leaves behind does not reach the next ones."""
    os.mkdir(tmp_path / "NN")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nnm, "fileAdress", str(tmp_path) + "/NN/")


@pytest.fixture
def short_training(monkeypatch):
    """One cycle instead of up to 200, for the tests where it does not matter what the network learns."""
    train = nnm.TrainModel
    monkeypatch.setattr(nnm, "TrainModel", lambda name, maxCycles, batchSize, patience: train(name, 1, 32, 5))


def fill(table, rows):
    dsh.DeleteLibrary_SQL(table)
    dsh.AddData2DArray_SQL(table, [list(row) for row in rows])


def numbered(count, cols, offset=0):
    """Every cell identifies its own row and column: row * 100 + column."""
    return [[offset + row * 100 + col for col in range(cols)] for row in range(count)]


def fill_processed(rows, interval="1h"):
    """Processed indicators, with one raw candle per row as after Process All Data."""
    fill(f"proc_Ord0_Data_{interval}_s", rows)
    fill(f"rawData_{interval}_s", numbered(len(rows), len(dsh.cursor.execute(f"PRAGMA table_info(rawData_{interval}_s)").fetchall())))


def create(name="m", neurons=(4,), interval="1h", types=("P0",), history=0, outputs=("DP",),
           activation="relu", optimizer="adam", loss="mse", rate="0.01"):
    return nnm.CreateNewModel(name, list(neurons), activation, interval, list(types), history,
                              list(outputs), optimizer, loss, rate)


def saved(name="m"):
    return np.load(f"NN/{name}/Input_Data.npy"), np.load(f"NN/{name}/Output_Data.npy")


def predictable_candles(count=400, seed=0, target="DP"):
    """The next target value is a linear function of the current DV; everything else is noise.
    The spread of inputs and output is not 1, so that a wrong normalization shows."""
    rng = np.random.default_rng(seed)
    rows = rng.normal(100, 3, (count, 10))
    rows[1:, ORD0_1H.index(target)] = 100 + 0.5 * (rows[:-1, ORD0_1H.index("DV")] - 100)
    return rows.tolist()


def test_program_opens_and_predicts_without_loading_tensorflow(tmp_path):
    # It takes seconds, and only the training needs it
    os.mkdir(tmp_path / "SQLite")
    code = ("import sys, The_Market_Oracle as app; app.nnm.fileAdress = sys.argv[1]; "
            "print(app.nnm.PredictSamples('DHL_1h_V', app.np.full((3, 36), 100.0)).shape, "
            "[x for x in ('tensorflow', 'keras') if x in sys.modules])")
    project = os.path.dirname(nnm.__file__)
    result = subprocess.run([sys.executable, "-c", code, project + "/NN/"], cwd=tmp_path, capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONPATH": project})
    assert result.stdout.splitlines()[-1] == "(3, 1) []"


# ---- CreateNewModel

def test_history_holds_the_previous_candles():
    fill_processed(numbered(6, 10))
    fill("secondOrderDelta_1h_s", numbered(6, 4, offset=5000))
    create(types=("P0", "S"), history=1)
    x, y = saved()
    p0, s = numbered(6, 10), numbered(6, 4, offset=5000)
    assert x[0].tolist() == p0[1] + s[1] + p0[0] + s[0]
    assert len(x) == len(y) == 4
    assert y[0, 0] == p0[2][8]


def test_model_keeps_its_settings():
    fill_processed(numbered(6, 10))
    create(neurons=(7, 5), history=1, outputs=("DP", "DV"), activation="tanh", loss="mae", rate="0.02")
    assert nnm.ReadMetaData("m") == {
        "neuronStructure_Array": [7, 5], "actFunc": "tanh", "modelTimeInerval": "1h", "dataType_Array": ["P0"],
        "regressionMod": 1, "outputIndex_Array": ["DP", "DV"], "optimizer_": "adam", "loss_": "mae", "learningRate": "0.02"}


def test_hidden_layers_use_the_requested_sizes():
    import keras
    fill_processed(numbered(6, 10))
    create(neurons=(7, 5, 3))
    model = keras.models.load_model("NN/m/modelData.keras")
    assert [layer.units for layer in model.layers] == [7, 5, 3, 1]


def test_only_the_output_layer_is_linear():
    import keras
    fill_processed(numbered(6, 10))
    create(neurons=(7, 5))
    model = keras.models.load_model("NN/m/modelData.keras")
    assert [layer.activation.__name__ for layer in model.layers] == ["relu", "relu", "linear"]


@pytest.mark.parametrize("interval, dp, dtc", [("1d", 14, 15), ("1h", 8, 9), ("15m", 6, 7)])
def test_outputs_come_from_the_named_columns(interval, dp, dtc):
    rows = numbered(5, COLS[interval])
    fill_processed(rows, interval)
    create(interval=interval, outputs=("DTC", "DP"))
    assert saved()[1].tolist() == [[row[dtc], row[dp]] for row in rows[1:]]


@pytest.mark.parametrize("bad", [None, float("inf")])
def test_samples_with_invalid_values_are_skipped(bad):
    rows = numbered(8, 10)
    rows[3][5] = bad
    fill_processed(rows)
    create(history=1)
    x, y = saved()
    # Row 3 is in the window of samples 3 and 4; DVM8 is not an output
    assert x[:, 0].tolist() == [100, 200, 500, 600]
    assert y[:, 0].tolist() == [208, 308, 608, 708]


def test_valid_sample_index_gives_the_current_candle_of_each_sample():
    table = np.array(numbered(8, 10), dtype=float)
    table[3, 5] = np.nan
    assert nnm.ValidSampleIndex(table, table[:, [8]], 1).tolist() == [1, 2, 5, 6]


def test_sample_with_an_invalid_output_is_skipped():
    table = np.array(numbered(8, 10), dtype=float)
    outputs = table[:, [8]].copy()
    outputs[3] = np.nan
    assert nnm.ValidSampleIndex(table, outputs, 1).tolist() == [1, 3, 4, 5, 6]


@pytest.mark.parametrize("types", [("P0",), ("P0", "C"), ("V", "T")])
@pytest.mark.parametrize("count", [0, 1])
def test_model_needs_at_least_one_valid_sample(types, count):
    fill("proc_Ord0_Data_1h_s", numbered(1, 10))
    fill("rawData_1h_s", [[1] * 7 + [0]])
    if count == 0:
        dsh.DeleteLibrary_SQL("proc_Ord0_Data_1h_s")
        dsh.DeleteLibrary_SQL("rawData_1h_s")
    with pytest.raises(ValueError, match="no valid samples, import more days"):
        create(types=types)


def test_model_rejects_inputs_and_outputs_of_different_candles():
    fill_processed(numbered(6, 10))
    fill("secondOrderDelta_1h_s", numbered(5, 4))
    with pytest.raises(ValueError, match="processed data does not match the candles"):
        create(types=("S",))


def test_raw_candles_use_only_price_and_volume_columns():
    # rawData_* may also hold the candle time, which is not an indicator
    columns = dsh.cursor.execute("PRAGMA table_info(rawData_1h_s)").fetchall()
    rows = numbered(4, len(columns))
    fill("rawData_1h_s", rows)
    fill("proc_Ord0_Data_1h_s", numbered(4, 10))
    create(types=("R",))
    assert saved()[0].tolist() == [row[:7] for row in rows[:3]]


def test_distances_to_the_15m_candles_are_an_input_of_1h_only():
    fill("nestedVertexComputation_1h_15min_s", numbered(4, 3))
    fill_processed(numbered(4, 10))
    create(types=("N",))
    assert saved()[0].tolist() == numbered(3, 3)
    with pytest.raises(ValueError, match="not available for 15m : N"):
        nnm.LoadInputTable("15m", ["N"])


def test_new_model_loads_without_warnings():
    import keras
    fill_processed(numbered(6, 10))
    create(neurons=(7, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keras.models.load_model("NN/m/modelData.keras")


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
    rows[:, 0] = 7  # constant, as the hour of the candle in a daily model
    rows[150:] += 1000
    fill_processed(rows.tolist())
    create()
    nnm.TrainModel("m", 1, 32, 5)
    x, y = saved()
    norm = nnm.LoadNormalization("m")
    np.testing.assert_allclose(norm["inputMean"], x[:140].mean(axis=0))
    assert norm["inputStd"][0] == 1  # and not a division by zero
    np.testing.assert_allclose(norm["inputStd"][1:], x[:140, 1:].std(axis=0))
    np.testing.assert_allclose(norm["outputMean"], y[:140].mean(axis=0))
    np.testing.assert_allclose(norm["outputStd"], y[:140].std(axis=0))


def test_training_stops_early_and_keeps_the_best_weights():
    import keras
    fill_processed(np.random.default_rng(1).normal(100, 1, (200, 10)).tolist())
    create(neurons=(32,))
    history = nnm.TrainModel("m", 500, 32, 5)
    assert len(history["val_loss"]) < 500
    x, y = saved()
    norm = nnm.LoadNormalization("m")
    _, val, _ = nnm.SplitByTime(len(x))
    model = keras.models.load_model("NN/m/modelData.keras")
    loss = model.evaluate((x[val] - norm["inputMean"]) / norm["inputStd"],
                          (y[val] - norm["outputMean"]) / norm["outputStd"], verbose=0)
    assert loss == pytest.approx(min(history["val_loss"]), rel=1e-3)


def test_training_does_not_see_the_test_part():
    import keras
    fill_processed(predictable_candles(100))
    create()
    with open("NN/m/modelData.keras", "rb") as f:
        untrained = f.read()
    x, y = saved()
    _, _, test = nnm.SplitByTime(len(x))
    weights = []
    for change in (0, 50):
        x[test] += change
        y[test] += change
        np.save("NN/m/Input_Data", x)
        np.save("NN/m/Output_Data", y)
        with open("NN/m/modelData.keras", "wb") as f:
            f.write(untrained)
        keras.utils.set_random_seed(0)
        nnm.TrainModel("m", 3, 16, 5)
        weights.append(np.concatenate([part.ravel() for kernel, bias, _ in nnm.ReadLayers("NN/m/modelData.keras") for part in (kernel, bias)]))
    assert weights[0].tolist() == weights[1].tolist()


def test_missing_model_is_trained_the_same_way_every_time(monkeypatch, short_training):
    fill_processed(predictable_candles(100))
    monkeypatch.setattr(nnm, "minimumDays", 0)
    for name in ("first", "second"):
        nnm.TrainMissingModel(name, "1h", ["P0"], 0, "DP")
    assert nnm.PredictNextCandle("first") == nnm.PredictNextCandle("second")
    assert nnm.ReadMetaData("first")["loss_"] == "mae"  # the error that the evaluation shows


@pytest.mark.parametrize("before", ["nothing", "interrupted", "trained"])
def test_only_a_model_without_its_training_is_trained(before, monkeypatch):
    """The script trains the missing models. One that was interrupted has its folder, but not the end of the training."""
    fill_processed(predictable_candles(100))
    if before != "nothing":
        create()
    if before == "trained":
        nnm.TrainModel("m", 1, 32, 5)
    monkeypatch.setattr(nnm, "minimumDays", 0)
    trained = []
    monkeypatch.setattr(nnm, "TrainModel", lambda name, *settings: trained.append(name))
    nnm.TrainMissingModel("m", "1h", ["P0"], 0, "DP")
    assert os.path.exists("NN/m/modelData.keras")
    assert trained == ([] if before == "trained" else ["m"])


@pytest.mark.parametrize("stopped", ["Output_Data", "Input_Data", "Current_Data", "modelData", "trained modelData", "normalization"])
def test_model_stopped_while_a_file_was_written_is_finished_by_the_next_run(stopped, monkeypatch, short_training):
    """Closed in the middle of any file, the program leaves half of it. The next run has to end with a trained model."""
    import keras
    fill_processed(predictable_candles(100))
    monkeypatch.setattr(nnm, "minimumDays", 0)
    file, skip = stopped.split()[-1], stopped.startswith("trained")

    def stop_at(save, place):
        def write(*args, **kwargs):
            nonlocal skip
            path = str(args[place])
            if file not in path:
                return save(*args, **kwargs)
            if skip:
                skip = False
                return save(*args, **kwargs)
            with open(path, "wb") as f:
                f.write(b"half")
            raise KeyboardInterrupt
        return write

    train = lambda: nnm.TrainMissingModel("m", "1h", ["P0"], 0, "DP")
    with monkeypatch.context() as patch:
        patch.setattr(np, "save", stop_at(np.save, 0))
        patch.setattr(np, "savez", stop_at(np.savez, 0))
        patch.setattr(keras.Sequential, "save", stop_at(keras.Sequential.save, 1))
        with pytest.raises(KeyboardInterrupt):
            train()
    train()
    assert np.isfinite(nnm.PredictNextCandle("m")["DP"])


@pytest.mark.parametrize("count, trains", [(47, False), (48, True)])
def test_model_is_not_trained_with_too_few_days(count, trains, monkeypatch):
    """It would never be trained again, however many candles are imported later."""
    monkeypatch.setattr(nnm, "minimumDays", 2)
    monkeypatch.setattr(nnm, "TrainModel", lambda name, *settings: None)
    fill_processed(predictable_candles(count))
    if trains:
        nnm.TrainMissingModel("m", "1h", ["P0"], 0, "DP")
    else:
        with pytest.raises(ValueError, match="import at least 2 days"):
            nnm.TrainMissingModel("m", "1h", ["P0"], 0, "DP")
    assert os.path.exists("NN/m") == trains


def test_new_model_does_not_replace_one_that_exists():
    fill_processed(predictable_candles(100))
    create()
    nnm.TrainModel("m", 1, 32, 5)
    before = nnm.PredictNextCandle("m")
    create(neurons=(9,))
    assert nnm.ReadMetaData("m")["neuronStructure_Array"] == [4]
    assert nnm.PredictNextCandle("m") == before
    os.remove("NN/m/modelData.keras")
    create(neurons=(9,))
    assert not os.path.exists("NN/m/modelData.keras")  # a new network does not fit the old normalization


# ---- PredictNextCandle

def test_prediction_uses_the_latest_candles_in_original_units():
    rows = predictable_candles()
    fill_processed(rows)
    create(neurons=(16,), history=1, rate="0.03")
    nnm.TrainModel("m", 5, 8, 5)
    rows.append([100.0] * 10)
    rows[-1][ORD0_1H.index("DV")] = 104.5
    fill_processed(rows)
    assert nnm.PredictNextCandle("m")["DP"] == pytest.approx(102.25, abs=0.6)


@pytest.mark.parametrize("name", [
        "DP_1h", "DHL_1h", "DHL_1h_V", "DHL_1h_Q", "DHL_15m_V"])
def test_models_of_the_project_predict_the_same_as_keras(name, monkeypatch):
    import keras
    monkeypatch.setattr(nnm, "fileAdress", os.path.dirname(nnm.__file__) + "/NN/")
    norm = nnm.LoadNormalization(name)
    x = np.random.default_rng(0).normal(norm["inputMean"], norm["inputStd"], (200, len(norm["inputMean"])))
    model = keras.models.load_model(nnm.fileAdress + name + "/modelData.keras")
    expected = model.predict((x - norm["inputMean"]) / norm["inputStd"], verbose=0) * norm["outputStd"] + norm["outputMean"]
    np.testing.assert_allclose(nnm.PredictSamples(name, x), expected, rtol=0, atol=1e-5)


def dense(units, activation="relu", **options):
    import keras
    return keras.layers.Dense(units, activation, **options)


def normalization():
    import keras
    return keras.layers.LayerNormalization()


def in_a_line(*layers):
    import keras
    return keras.Sequential([keras.Input((6,)), *layers])


def same_layer_twice():
    import keras
    x, layer = keras.Input((6,)), dense(6)
    return keras.Model(x, dense(1, "linear")(layer(layer(x))))


@pytest.mark.parametrize("network", [
    lambda: in_a_line(dense(5), dense(4), dense(2, "linear")),
    lambda: in_a_line(dense(5, "tanh"), dense(3, "softmax")),
    lambda: in_a_line(dense(5, use_bias=False), dense(1, "linear")),
    lambda: in_a_line(dense(5), normalization(), dense(1, "linear")),
    same_layer_twice,
], ids=["as in the program", "other activations", "without bias", "another layer", "same layer twice"])
def test_any_network_predicts_the_same_as_keras(network):
    model, rng = network(), np.random.default_rng(0)
    model.set_weights([rng.normal(size=weights.shape) for weights in model.get_weights()])
    os.mkdir("NN/m")
    model.save("NN/m/modelData.keras")
    x = rng.normal(size=(50, 6))
    np.testing.assert_allclose(nnm.RunNetwork("m", x), model.predict(x, verbose=0), rtol=0, atol=1e-5)


def test_prediction_rejects_invalid_latest_candle():
    rows = predictable_candles(100)
    fill_processed(rows)
    create()
    nnm.TrainModel("m", 1, 32, 5)
    rows[-1][0] = None
    fill_processed(rows)
    with pytest.raises(ValueError):
        nnm.PredictNextCandle("m")


@pytest.mark.parametrize("count, message", [(100, "not enough candles, import more days"), (200, "invalid values")])
def test_prediction_says_when_more_candles_are_needed(count, message):
    """The longest mean of the V input needs 168 candles: with fewer, none of the candles is wrong."""
    ranges_by_hour(300)
    create(types=("V", "T"), outputs=("DHL",))
    nnm.TrainModel("m", 1, 32, 5)
    ranges_by_hour(count)
    if count == 200:
        dsh.cursor.execute("UPDATE proc_Ord0_Data_1h_s SET DHL = NULL WHERE rowid = (SELECT max(rowid) FROM proc_Ord0_Data_1h_s)")
    with pytest.raises(ValueError, match=message):
        nnm.PredictNextCandle("m")


@pytest.mark.parametrize("types", [["P0", "S"], ["V", "T"]])
def test_training_says_when_the_candles_were_never_processed(types):
    """More days would not help: the candles are there, only "Add Raw Data" was used."""
    fill("rawData_1h_s", [[1, 101, 100, 1, 1, 1, 1, i * 3_600_000] for i in range(300)])
    for table in ("proc_Ord0_Data_1h_s", "secondOrderDelta_1h_s"):
        dsh.DeleteLibrary_SQL(table)
    with pytest.raises(ValueError, match="processed data does not match the candles"):
        nnm.BuildSamples("1h", types, 0, ["DHL"])


@pytest.mark.parametrize("share", [0, 0.5])
@pytest.mark.parametrize("file, read", [("metaData.txt", nnm.ReadMetaData), ("normalization.npz", nnm.LoadNormalization)])
def test_damaged_file_of_a_model_is_named(tmp_path, file, read, share):
    """The window goes on with the other intervals only after a ValueError."""
    fill_processed(numbered(20, 10))
    create()
    np.savez("NN/m/normalization.npz", **dict.fromkeys(["inputMean", "inputStd", "outputMean", "outputStd"], np.ones(10)))
    read("m")
    path = tmp_path / "NN" / "m" / file
    whole = path.read_bytes()
    path.write_bytes(whole[:int(len(whole) * share)])
    with pytest.raises(ValueError, match=f"{file} is damaged : m, delete the folder of the model and run"):
        read("m")


@pytest.mark.parametrize("damage", ["missing", "empty", "half", "changed"])
def test_damaged_network_is_named(tmp_path, damage):
    """Keras says that the file is not there, also when it is, or predicts with the damaged weights."""
    fill_processed(numbered(20, 10))
    create()
    nnm.RunNetwork("m", np.zeros((1, 10)))
    path = tmp_path / "NN" / "m" / "modelData.keras"
    whole = path.read_bytes()
    half = len(whole) // 2
    path.write_bytes({"empty": b"", "half": whole[:half], "changed": whole[:half] + bytes(255 - x for x in whole[half:half + 200]) + whole[half + 200:]}.get(damage, b""))
    if damage == "missing":
        path.unlink()
    with pytest.raises(ValueError, match="modelData.keras is missing or damaged : m, delete the folder of the model and run"):
        nnm.RunNetwork("m", np.zeros((1, 10)))


@pytest.mark.parametrize("file, read", [("modelData.keras", lambda name: nnm.RunNetwork(name, np.zeros((1, 10)))),
                                        ("normalization.npz", nnm.LoadNormalization)])
def test_damage_in_the_list_of_the_file_is_named_too(tmp_path, file, read):
    """The end of a zip lists its parts: a wrong name or way to compress there gives other errors than a wrong value."""
    fill_processed(numbered(20, 10))
    create()
    np.savez("NN/m/normalization.npz", **dict.fromkeys(["inputMean", "inputStd", "outputMean", "outputStd"], np.ones(10)))
    path = tmp_path / "NN" / "m" / file
    whole = path.read_bytes()
    entry = whole.rindex(b"PK\x01\x02")  # of the last part
    for position, value in [(entry + 10, 8), (entry + 10, 12), (entry + 10, 14), (entry + 10, 99), (entry + 46, 0)]:
        path.write_bytes(whole[:position] + bytes([value]) + whole[position + 1:])
        with pytest.raises(ValueError, match=f"{file} is .*damaged : m, delete the folder of the model and run"):
            read("m")


@pytest.mark.parametrize("error, shown, message", [(PermissionError, ValueError, "is in use by another program : m, try again"),
                                                   (MemoryError, MemoryError, "no memory")])
@pytest.mark.parametrize("file, read", [("modelData.keras", lambda name: nnm.RunNetwork(name, np.zeros((1, 10)))),
                                        ("normalization.npz", nnm.LoadNormalization)])
def test_file_that_only_can_not_be_opened_now_is_not_called_damaged(monkeypatch, file, read, error, shown, message):
    """The advice for a damaged file deletes the model, and this one can be fine."""
    fill_processed(numbered(20, 10))
    create()
    np.savez("NN/m/normalization.npz", inputMean=np.zeros(10))

    def busy(*args, **kwargs):
        raise error("no memory")

    monkeypatch.setattr(nnm.zipfile, "ZipFile", busy)
    monkeypatch.setattr(nnm.np, "load", busy)
    with pytest.raises(shown, match=message):
        read("m")


def test_network_whose_training_diverged_makes_no_prediction():
    """Not a range of zero, what the limit at 100 makes of a missing value."""
    ranges_by_hour(300)
    create(types=("V", "T"), outputs=("DHL",), loss="mse", rate="1e30")
    nnm.TrainModel("m", 3, 32, 5)
    with pytest.raises(ValueError, match="network gives invalid values : m, delete the folder of the model"):
        nnm.PredictNextCandle("m")


def test_training_rejects_indicators_that_are_twice_in_the_tables():
    """As after two windows that processed at the same time: old candles would be tested as if they were new."""
    fill_processed(numbered(20, 10))
    fill("secondOrderDelta_1h_s", numbered(20, 4))
    assert len(nnm.BuildSamples("1h", ["P0", "S"], 1, ["DP"])[0]) == 18
    dsh.AddData2DArray_SQL("proc_Ord0_Data_1h_s", numbered(20, 10))
    dsh.AddData2DArray_SQL("secondOrderDelta_1h_s", numbered(20, 4))
    with pytest.raises(ValueError, match="processed data does not match the candles"):
        nnm.BuildSamples("1h", ["P0", "S"], 1, ["DP"])


def test_missing_model_is_named():
    """The window goes on with the other intervals only after a ValueError."""
    with pytest.raises(ValueError, match="model is missing : m, run python NeuralNetModule.py"):
        nnm.ReadMetaData("m")


@pytest.mark.parametrize("left", ["modelData.keras", "normalization.npz"])
def test_model_without_its_description_must_be_deleted_first(tmp_path, left):
    """NeuralNetModule.py does not write over a network that is there, running it is not enough."""
    os.mkdir(tmp_path / "NN" / "m")
    (tmp_path / "NN" / "m" / left).touch()
    with pytest.raises(ValueError, match="metaData.txt is missing : m, delete the folder of the model and run"):
        nnm.ReadMetaData("m")


def test_model_of_the_project_without_its_normalization_says_what_to_do(monkeypatch, capsys, short_training):
    """It comes without the sample arrays, so it can not be trained again as an interrupted one."""
    monkeypatch.setattr(nnm, "minimumDays", 1)
    fill_processed(predictable_candles())
    create()
    settings = ("1h", ["P0"], 0, "DP")
    with pytest.raises(ValueError, match="model is not trained : m, run python"):
        nnm.LoadNormalization("m")
    for x in glob.glob("NN/m/*.npy"):
        os.remove(x)
    message = "normalization.npz is missing : m, delete the folder of the model and run python NeuralNetModule.py"
    with pytest.raises(ValueError, match=message):
        nnm.LoadNormalization("m")
    assert nnm.ReportModels({"m": settings}) == ["m"]
    assert message in capsys.readouterr().out
    shutil.rmtree("NN/m")
    assert nnm.ReportModels({"m": settings}) == []


@pytest.mark.parametrize("file, content", [("Input_Data", b""), ("Output_Data", None), ("Output_Data", b""), ("Current_Data", None),
                                           ("Current_Data", b"\x93NUMPY"), ("Formula_Data", b"")])
def test_missing_or_damaged_samples_do_not_stop_the_next_models(capsys, file, content):
    ranges_by_hour(300)
    create(types=("V", "T"), outputs=("DHL",))
    nnm.TrainModel("m", 1, 32, 5)
    shutil.copytree("NN/m", "NN/next")
    os.remove(f"NN/m/{file}.npy")
    if content is not None:
        with open(f"NN/m/{file}.npy", "wb") as f:
            f.write(content)
    settings = ("1h", ["V", "T"], 0, "DHL")
    assert nnm.ReportModels({"m": settings, "next": settings}) == ["m"]
    assert f"m : {file}.npy is missing or damaged : m, delete the folder of the model and run" in capsys.readouterr().out


def test_samples_in_use_by_another_program_are_not_damaged(monkeypatch):
    def refuse(path):
        raise PermissionError(path)
    monkeypatch.setattr(nnm.np, "load", refuse)
    with pytest.raises(ValueError, match="Input_Data.npy is in use by another program : m, try again"):
        nnm.LoadSamples("m")


def test_training_without_keras_says_what_to_install(monkeypatch, capsys):
    """The window does not need it, so it may not be there."""
    monkeypatch.setattr(nnm, "minimumDays", 1)
    fill_processed(predictable_candles())
    monkeypatch.setitem(sys.modules, "keras", None)  # the import fails as if it was not installed
    assert nnm.ReportModels({"m": ("1h", ["P0"], 0, "DP")}) == ["m"]
    assert "m : keras is not installed, install the packages of requirements.txt first" in capsys.readouterr().out
    assert not os.path.exists("NN/m")


def test_training_says_what_windows_needs_when_tensorflow_does_not_start(monkeypatch, capsys):
    class Broken:
        def find_spec(self, name, *_):
            if name == "keras":
                raise ImportError("DLL load failed while importing _pywrap_tensorflow_internal")

    monkeypatch.setattr(nnm, "minimumDays", 1)
    fill_processed(predictable_candles())
    monkeypatch.delitem(sys.modules, "keras", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    assert nnm.ReportModels({"m": ("1h", ["P0"], 0, "DP")}) == ["m"]
    assert "install the Microsoft Visual C++ Redistributable (x64) : DLL load failed" in capsys.readouterr().out


def test_samples_that_do_not_fit_in_memory_are_not_damaged(monkeypatch):
    def fail(path):
        raise MemoryError
    monkeypatch.setattr(nnm.np, "load", fail)
    with pytest.raises(MemoryError):
        nnm.LoadSamples("m")


@pytest.mark.parametrize("quarters", [0, 299 * 4])
def test_prediction_says_when_the_15m_candles_are_missing(quarters):
    """As after an update of the 1h candles only: there are enough of them, and none is wrong."""
    def store_quarters(count):
        dsh.DeleteLibrary_SQL("rawData_15m_s")
        if count > 0:
            fill("rawData_15m_s", [[1, 101, 100, 1, 1, 1, 1, i * 900_000] for i in range(count)])

    ranges_by_hour(300)
    store_quarters(300 * 4)
    create(types=("V", "Q", "T"), outputs=("DHL",))
    nnm.TrainModel("m", 1, 32, 5)
    assert "DHL" in nnm.PredictNextCandle("m")
    store_quarters(quarters)
    with pytest.raises(ValueError, match="last 168 hours have no 15m candles, import them too"):
        nnm.PredictNextCandle("m")


@pytest.mark.parametrize("count, invalid, message", [(100, False, "not enough candles, import more days"),
                                                     (300, True, "latest candles have invalid values")])
def test_wrong_1h_candles_are_not_blamed_on_the_15m_ones(count, invalid, message):
    def store(hours):
        ranges_by_hour(hours)
        fill("rawData_15m_s", [[1, 101, 100, 1, 1, 1, 1, i * 900_000] for i in range(hours * 4)])

    store(300)
    create(types=("V", "Q", "T"), outputs=("DHL",))
    nnm.TrainModel("m", 1, 32, 5)
    store(count)
    if invalid:
        with dsh.dataBase:
            dsh.cursor.execute("UPDATE proc_Ord0_Data_1h_s SET DHL = NULL WHERE rowid = (SELECT MAX(rowid) FROM proc_Ord0_Data_1h_s)")
    with pytest.raises(ValueError, match=message):
        nnm.PredictNextCandle("m")


def test_predicted_range_is_never_negative(monkeypatch):
    fill_processed(predictable_candles(100))
    create(outputs=("DHL", "DP"))
    monkeypatch.setattr(nnm, "PredictSamples", lambda name, x: np.array([[99.8, 99.5]]))
    assert nnm.PredictNextCandle("m") == {"DHL": 100, "DP": 99.5}  # the price can go down


def test_prediction_requires_a_trained_model():
    fill_processed(predictable_candles(100))
    create()
    with pytest.raises(ValueError):
        nnm.PredictNextCandle("m")


def test_prediction_needs_the_past_candles_of_the_model():
    fill("rawData_1h_s", numbered(4, 8))
    fill("proc_Ord0_Data_1h_s", numbered(4, 10))
    create(types=("R",), history=1)
    nnm.TrainModel("m", 1, 32, 5)
    fill("rawData_1h_s", numbered(1, 8))  # without this check it would be taken as its own past
    with pytest.raises(ValueError, match="not enough candles"):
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
    fill_processed(predictable_candles())
    create(neurons=(16,), rate="0.03")
    nnm.TrainModel("m", 5, 8, 5)
    result = nnm.EvaluateModel("m")
    _, y = saved()
    actual = y[nnm.SplitByTime(len(y))[2], 0]
    assert result["noChange"]["mae"] == pytest.approx(np.mean(np.abs(actual - 100)))
    assert result["noChange"]["direction"] is None  # it never points up or down
    assert result["linear"]["mae"] == pytest.approx(0, abs=1e-6)
    assert result["linear"]["direction"] == 100
    assert result["linear"]["mae"] < result["model"]["mae"] < result["noChange"]["mae"]
    assert result["model"]["direction"] > 85
    assert "formula" not in result  # it only predicts ranges


def test_linear_regression_does_not_learn_from_the_test_part():
    fill_processed(predictable_candles(100))
    create()
    nnm.TrainModel("m", 1, 32, 5)
    y = saved()[1]
    y[nnm.SplitByTime(len(y))[2]] += 50
    np.save("NN/m/Output_Data", y)
    assert nnm.EvaluateModel("m")["linear"]["mae"] == pytest.approx(50)


def test_candles_that_did_not_move_do_not_count_in_the_direction():
    score = nnm.ScorePrediction(np.array([101, 101, 99]), np.array([100, 102, 98]), np.full(3, 100))
    assert score == {"mae": 1, "direction": 100}


def test_range_is_compared_with_the_range_of_the_current_candle():
    # The current range is not among these inputs
    fill_processed(numbered(40, 10))
    fill("secondOrderDelta_1h_s", numbered(40, 4, offset=5000))
    create(types=("S",), outputs=("DHL",))
    nnm.TrainModel("m", 1, 32, 5)
    # DHL grows by exactly 100 from each candle to the next
    assert nnm.EvaluateModel("m")["noChange"] == {"mae": 100, "direction": None}


@pytest.mark.parametrize("outputs, error", [(("DV", "DHL"), 100), (("DHL", "DP"), 2)])
def test_evaluation_finds_its_output_among_the_others(outputs, error):
    """The price comes first, and the range is compared with the current range and not with another output."""
    rows = numbered(40, 10)
    for i, row in enumerate(rows):
        row[ORD0_1H.index("DV")] = 7
        row[ORD0_1H.index("DP")] = 102 if i % 2 else 98
    fill_processed(rows)
    create(outputs=outputs)
    nnm.TrainModel("m", 1, 32, 5)
    assert nnm.EvaluateModel("m")["noChange"]["mae"] == pytest.approx(error)


def test_range_evaluation_scores_error_and_direction():
    fill_processed(predictable_candles(target="DHL"))
    create(neurons=(16,), outputs=("DHL",), rate="0.03")
    nnm.TrainModel("m", 5, 8, 5)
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


def formula_score(y):
    return nnm.EvaluateFormula("m", y, np.load("NN/m/Current_Data.npy")[:, 0])


def test_formula_is_fitted_on_the_training_part_only():
    ranges_by_hour()
    create(outputs=("DHL",))
    y = saved()[1][:, 0]
    before = formula_score(y)
    y[nnm.SplitByTime(len(y))[1]] += 50
    assert formula_score(y) == before
    y[nnm.SplitByTime(len(y))[0]] += 50
    assert formula_score(y)["mae"] > before["mae"] + 40


@pytest.mark.parametrize("count", [100, 230])
def test_formula_is_empty_without_enough_candles(count):
    # The longest mean needs 168 candles: with 230 the whole test part has it, but not the training part
    ranges_by_hour(count)
    create(outputs=("DHL",))
    assert formula_score(saved()[1][:, 0]) is None


@pytest.mark.parametrize("invalid, empty", [(slice(0, 0), False), (slice(0, 66), False), (slice(0, 67), True), (slice(90, 91), True)],
                         ids=["all valid", "4 to fit", "3 to fit", "one of the test part"])
def test_formula_needs_more_candles_than_inputs_and_a_whole_test_part(invalid, empty):
    x = np.random.default_rng(0).normal(size=(100, 3))  # the first 70 are the training part
    x[invalid, 1] = np.nan
    os.mkdir("NN/m")
    np.save("NN/m/Formula_Data", x)
    assert (nnm.EvaluateFormula("m", np.arange(100.0), np.zeros(100)) is None) == empty


def test_formula_is_empty_without_its_array():
    ranges_by_hour()
    create(outputs=("DHL",))
    os.remove("NN/m/Formula_Data.npy")  # models created before it was saved
    assert formula_score(saved()[1][:, 0]) is None


def test_least_absolute_fit_ignores_rare_spikes_and_constant_columns():
    x = np.column_stack([np.random.default_rng(0).uniform(0, 1, 300), np.full(300, 7.0)])
    y = 2 + 3 * x[:, 0]
    y[::5] += 50
    assert nnm.FitLeastAbsolute(x, y)(np.array([[0.5, 7.0]])) == pytest.approx([3.5], abs=1e-3)


def test_evaluation_needs_a_price_or_range_output():
    fill_processed(numbered(40, 10))
    create(outputs=("DV",))
    nnm.TrainModel("m", 1, 32, 5)
    with pytest.raises(ValueError, match="DP or DHL"):
        nnm.EvaluateModel("m")


# ---- PredictNextDay

def rising_candles(ranges):
    """Only 1h candles with these ranges, in % of the low; each one starts where the previous one ended. 01/01/1970 was a thursday."""
    dsh.DeleteLibrary_SQL("rawData_15m_s")
    high = 100 * np.cumprod(1 + np.array(ranges) / 100)
    fill("proc_Ord0_Data_1h_s", [[100.0 + x] + [100.0] * 9 for x in ranges])
    fill("rawData_1h_s", [[1, float(y), float(y / (1 + x / 100)), 1, 1, 1, 1, i * 3_600_000] for i, (x, y) in enumerate(zip(ranges, high))])


@pytest.mark.parametrize("hours, weekdays", [(11 * 24, {0: 1}), (11 * 24 - 6, {6: 0.25, 0: 0.75}), (12 * 24, {1: 1})])
def test_next_day_is_the_range_of_the_24_hours_ahead(hours, weekdays):
    """The weights of the weekdays are shared by the ones that the 24 hours touch, monday is 0."""
    rising_candles([0.5] * hours)
    weights = nnm.nextDayWeights
    expected = 0.5 * sum(weights["means"]) + weights["hours"][hours % 24] + sum(weights["weekdays"][x] * part for x, part in weekdays.items())
    assert nnm.PredictNextDay() == pytest.approx(100 + expected)


def test_next_day_uses_each_mean_with_its_weight():
    rising_candles([0.2] * 200 + [0.4] * 10)
    means = [0.4, 0.4, 0.4, (14 * 0.2 + 10 * 0.4) / 24, (158 * 0.2 + 10 * 0.4) / 168]
    weights = nnm.nextDayWeights  # the 18 hours of a friday that are left, and 6 of the saturday
    expected = np.dot(means, weights["means"]) + weights["hours"][18] + 0.25 * weights["weekdays"][4] + 0.75 * weights["weekdays"][5]
    assert nnm.PredictNextDay() == pytest.approx(100 + expected)


def test_next_day_is_plausible_at_every_hour_of_the_week():
    """A wrong digit in a weight would be seen: hours of 0.6% make days of about 3%."""
    predictions = []
    for hours in range(168, 2 * 168):
        rising_candles([0.6] * hours)
        predictions.append(nnm.PredictNextDay() - 100)
    assert 1.2 < min(predictions) and max(predictions) < 4.5
    assert max(abs(x - y) for x, y in zip(predictions, predictions[1:])) < 0.3  # it changes little from one hour to the next


def test_next_day_needs_a_week():
    rising_candles([0.5] * 167)
    assert nnm.PredictNextDay() is None
    rising_candles([0.5] * 168)
    assert nnm.PredictNextDay() > 100


@pytest.mark.parametrize("highest, more", [(104, 3), (100.5, 0)])
def test_large_move_of_the_running_hour_counts_in_the_next_day(highest, more):
    """The 24 hours start with that hour, and after a large move the next hours are larger too. A calm one is not over yet."""
    rising_candles([1] * 200)
    before = nnm.PredictNextDay()
    fill("rawData_15m_s", [[1, high, 100, 1, 1, 1, 1, 200 * 3_600_000 + i * 900_000] for i, high in enumerate([100.2, highest])])
    # as one more closed hour, of 4% against 1% in the others, it changes every mean
    expected = more * sum(weight / count for weight, count in zip(nnm.nextDayWeights["means"], nnm.rangeWindows))
    assert nnm.PredictNextDay() - before == pytest.approx(expected)


def test_next_day_is_never_negative():
    rising_candles([0.0] * 9 * 24)  # the weight of a saturday is below zero
    assert nnm.PredictNextDay() == 100


def test_next_day_rejects_processed_data_older_than_the_candles():
    rising_candles([0.1] * 1200)
    dsh.AddData2DArray_SQL("rawData_1h_s", [[1] * 7 + [1200 * 3_600_000]])
    with pytest.raises(ValueError, match="Clear and Process Raw Data"):
        nnm.PredictNextDay()


def test_next_day_says_when_the_latest_candles_are_invalid():
    """Not a range of zero, what the limit at 100 makes of a missing value."""
    ranges_by_hour(1300)
    dsh.cursor.execute("UPDATE proc_Ord0_Data_1h_s SET DHL = NULL WHERE rowid = (SELECT max(rowid) FROM proc_Ord0_Data_1h_s)")
    with pytest.raises(ValueError, match="latest candles have invalid values"):
        nnm.PredictNextDay()


# ---- PastRanges

def random_hours(count=200, seed=0):
    """1h candles of random ranges, each one with its four 15m candles, all of them processed."""
    rng = np.random.default_rng(seed)
    rising_candles(rng.uniform(0.2, 2, count))
    quarters = rng.uniform(0.1, 1, 4 * count)
    fill("proc_Ord0_Data_15m_s", [[100 + x] + [100] * 7 for x in quarters])
    fill("rawData_15m_s", [[1, 100 + x, 100, 100, 1, 1, 1, i * 900_000] for i, x in enumerate(quarters)])


def forget_last(interval):
    for table in (f"proc_Ord0_Data_{interval}_s", f"rawData_{interval}_s"):
        dsh.cursor.execute(f"DELETE FROM {table} WHERE rowid = (SELECT max(rowid) FROM {table})")
    if interval == "1h":
        dsh.cursor.execute(f"DELETE FROM rawData_15m_s WHERE openTime >= {nnm.NextOpenTime('1h')}")


@pytest.mark.parametrize("name, interval", [("DHL_15m_V", "15m"), ("DHL_1h_Q", "1h"), ("DHL_1h_V", "1h"), (None, "1h")])
def test_past_ranges_are_what_the_program_predicted_then(monkeypatch, name, interval):
    monkeypatch.setattr(nnm, "fileAdress", os.path.dirname(nnm.__file__) + "/NN/")
    random_hours()
    step = dsh.INTERVAL_MS[interval]
    dsh.cursor.execute(f"UPDATE rawData_{interval}_s SET close = low + (high - low) * (openTime / {step} % 5) / 4")  # from the bottom to the top
    past = nnm.PastRanges(name)
    candles = dsh.GetDataArray_SQL(f"rawData_{interval}_s", "openTime,high,low,close")
    ahead = 24 if name is None else 1
    assert len(past) == len(candles) - 167 - ahead  # the first one needs 168 candles, the last one what came after it
    for _ in range(ahead):
        forget_last(interval)
    for openTime, predicted, real, moved in past[:-7:-1]:
        assert openTime == nnm.NextOpenTime(interval)
        now = nnm.PredictNextDay() if name is None else nnm.PredictNextCandle(name)["DHL"]
        assert predicted == pytest.approx(now, abs=1e-9)
        after = [(high, low) for time, high, low, _ in candles if openTime <= time < openTime + ahead * step]
        assert len(after) == ahead
        highest, lowest = max(x for x, _ in after), min(x for _, x in after)
        assert real == pytest.approx(highest / lowest * 100)
        last_close, = [close for time, _, _, close in candles if time == openTime - step]
        assert moved == pytest.approx(max(highest / last_close, last_close / lowest) * 100)
        forget_last(interval)


def test_past_ranges_know_the_previous_candles_when_the_model_does(monkeypatch):
    random_hours()
    metaData = {"modelTimeInerval": "1h", "dataType_Array": ["V"], "regressionMod": 1, "outputIndex_Array": ["DHL"]}
    monkeypatch.setattr(nnm, "ReadMetaData", lambda name: metaData)
    monkeypatch.setattr(nnm, "PredictSamples", lambda name, X: X @ np.arange(1, X.shape[1] + 1).reshape(-1, 1))  # another weight for each input
    past = nnm.PastRanges("m")
    forget_last("1h")
    assert past[-1, :2].tolist() == pytest.approx([nnm.NextOpenTime("1h"), nnm.PredictNextCandle("m")["DHL"]])


def test_past_ranges_are_never_below_zero(monkeypatch):
    """The high is never below the low, a network does not know it."""
    random_hours()
    metaData = {"modelTimeInerval": "1h", "dataType_Array": ["V"], "regressionMod": 0, "outputIndex_Array": ["DHL"]}
    monkeypatch.setattr(nnm, "ReadMetaData", lambda name: metaData)
    monkeypatch.setattr(nnm, "PredictSamples", lambda name, X: 99.5 + np.arange(len(X)).reshape(-1, 1) % 2)
    assert nnm.PastRanges("m")[:4, 1].tolist() == [100, 100.5, 100, 100.5]


@pytest.mark.parametrize("name, lost", [("DHL_1h_V", 1), (None, 24)])
def test_past_ranges_leave_out_what_a_stop_of_the_exchange_cut(monkeypatch, name, lost):
    """The candle after it is not the next one, and 24 candles are then more than 24 hours."""
    monkeypatch.setattr(nnm, "fileAdress", os.path.dirname(nnm.__file__) + "/NN/")
    random_hours(300)
    every = nnm.PastRanges(name)
    dsh.cursor.execute(f"UPDATE rawData_1h_s SET openTime = openTime - {2 * 3_600_000} WHERE openTime < {250 * 3_600_000}")
    assert len(nnm.PastRanges(name)) == len(every) - lost


@pytest.mark.parametrize("count", [0, 1, 24, 168])
def test_past_ranges_without_enough_candles_are_none(monkeypatch, count):
    monkeypatch.setattr(nnm, "fileAdress", os.path.dirname(nnm.__file__) + "/NN/")
    random_hours(count)
    assert nnm.PastRanges("DHL_1h_Q").shape == nnm.PastRanges(None).shape == (0, 4)


# ---- PredictRunningCandle

def running_hour(*candles):
    """One 1h candle at 00:00, so the predicted one starts at 01:00, and the closed 15m candles ( high, low, close ) from there on.
    The hour before has other prices. All of them are stored as text, as Binance sends them."""
    fill("rawData_1h_s", [[1] * 7 + [0]])
    fill("rawData_15m_s", [["1", str(high), str(low), str(close), "1", 1, "1", i * 900_000]
                           for i, (high, low, close) in enumerate([(300, 100, 200)] * 4 + list(candles))])


def test_hour_that_is_not_running_yet_has_nothing_to_add():
    running_hour()
    assert nnm.PredictRunningCandle("1h", 101) is None


@pytest.mark.parametrize("closed, weights, limit_weights", [
    (1, (0.53, 0.90, -0.36), (0.79, 1.16, -0.47)),
    (2, (0.33, 0.97, -0.53), (0.51, 1.16, -0.59)),
    (3, (0.13, 1.05, -0.76), (0.28, 1.16, -0.86))])
def test_running_hour_joins_the_prediction_with_what_already_happened(closed, weights, limit_weights):
    running_hour(*[(101, 100, 100.4)] * (closed - 1), (101, 100, 100.8))  # a range of 1 % so far, with the price 0.1984 % below its top
    low, predicted, high = nnm.PredictRunningCandle("1h", 102)
    assert low == pytest.approx(101)
    assert predicted == pytest.approx(100 + np.dot(weights, (2, 1, 0.1984)), abs=1e-4)
    assert high == pytest.approx(100 + np.dot(limit_weights, (2, 1, 0.1984)), abs=1e-4)


@pytest.mark.parametrize("closed", [1, 2, 3])
def test_running_hour_is_never_below_what_already_happened(closed):
    running_hour(*[(102, 100, 101)] * closed)
    low, predicted, high = nnm.PredictRunningCandle("1h", 100.2)  # less than the 2 % that already happened
    assert low == pytest.approx(102)
    assert low <= predicted <= high


@pytest.mark.parametrize("closed", [1, 2, 3])
def test_running_hour_grows_more_with_the_price_next_to_the_end_of_its_range(closed):
    def predict(price):
        running_hour(*[(101, 100, price)] * closed)
        return nnm.PredictRunningCandle("1h", 101)

    _, middle, middle_high = predict(100.5)
    for price in (101, 100):
        _, predicted, high = predict(price)
        assert predicted > middle and high > middle_high


def test_running_hour_ignores_the_candles_of_other_hours():
    running_hour(*[(101, 100, 100.5)] * 4, (300, 100, 200))  # the hour is over and the 1h candles are old, its range is known
    assert nnm.PredictRunningCandle("1h", 105) == pytest.approx([101] * 3)


def test_running_hour_keeps_the_extremes_of_its_first_candles():
    running_hour((101, 100, 100.5), *[(100.6, 100.4, 100.5)] * 3)
    assert nnm.PredictRunningCandle("1h", 105) == pytest.approx([101] * 3)


# ---- RunningCandle with the running 15m candle

def test_next_15m_candle_counts_what_it_already_moved(monkeypatch):
    running_hour((100, 100, 100))
    monkeypatch.setattr(nnm.dsh, "runningCandle", (5 * 900_000, 101.0, 100.0, 100.8, 225_000))  # a quarter of its time: the weights of the table
    low, predicted, high = nnm.PredictRunningCandle("15m", 102)
    assert low == pytest.approx(101)
    assert predicted == pytest.approx(100 + np.dot((0.53, 0.90, -0.36), (2, 1, 0.1984)), abs=1e-4)
    assert high == pytest.approx(100 + np.dot((0.79, 1.16, -0.47), (2, 1, 0.1984)), abs=1e-4)


def test_weights_between_two_times_follow_the_square_root(monkeypatch):
    running_hour((100, 100, 100))
    monkeypatch.setattr(nnm.dsh, "runningCandle", (5 * 900_000, 101.0, 100.0, 101.0, 56_250))  # 1/16 of the time, its root is half of the one of 1/4
    assert nnm.PredictRunningCandle("15m", 102)[1:] == pytest.approx([100 + 0.765 * 2 + 0.90, 100 + 1.10 * 2 + 1.18])


def test_running_hour_also_counts_its_open_15m_candle(monkeypatch):
    running_hour((101, 100, 100.5))
    before = nnm.PredictRunningCandle("1h", 101)
    monkeypatch.setattr(nnm.dsh, "runningCandle", (5 * 900_000, 102.0, 99.0, 99.5, 450_000))
    assert nnm.RunningCandle("1h") == (102, 99, 99.5, 0.375)
    assert nnm.PredictRunningCandle("1h", 101)[0] > before[0]


@pytest.mark.parametrize("start", [4, 6])  # stored since then , or a stop of the exchange in between
def test_running_candle_that_is_not_the_next_one_does_not_count(monkeypatch, start):
    running_hour((101, 100, 100.5))
    without = nnm.PredictRunningCandle("1h", 101)
    monkeypatch.setattr(nnm.dsh, "runningCandle", (start * 900_000, 120.0, 90.0, 100.0, 450_000))
    assert nnm.PredictRunningCandle("15m", 101) is None
    assert nnm.PredictRunningCandle("1h", 101) == without


def test_running_candle_of_another_hour_does_not_count(monkeypatch):
    running_hour(*[(101, 100, 100.5)] * 4)  # the 1h candles are old, the open 15m candle is of the hour after the predicted one
    monkeypatch.setattr(nnm.dsh, "runningCandle", (8 * 900_000, 120.0, 90.0, 100.0, 450_000))
    assert nnm.PredictRunningCandle("1h", 105) == pytest.approx([101] * 3)


# ---- ReportModel

def report(capsys):
    """The words of each line that ReportModel prints."""
    capsys.readouterr()
    nnm.ReportModel("m")
    return [line.split() for line in capsys.readouterr().out.splitlines()]


def test_report_shows_the_evaluation_and_the_prediction(capsys):
    fill_processed(predictable_candles(100, target="DHL"))
    create(outputs=("DHL", "DV"))
    nnm.TrainModel("m", 1, 32, 5)
    lines = report(capsys)
    score, prediction = nnm.EvaluateModel("m"), nnm.PredictNextCandle("m")
    for method in ("model", "linear"):
        assert [method, f"{score[method]['mae']:.3f}", f"{score[method]['direction']:.1f}"] in lines
    assert ["noChange", f"{score['noChange']['mae']:.3f}", "-"] in lines  # it never says up or down
    assert score["formula"] is None and ["formula", "-", "-"] in lines  # too few candles
    assert " ".join(lines[-1]).startswith(f"m : DHL {prediction['DHL']:.3f} , DV {prediction['DV']:.3f} for the candle of")


def test_report_says_which_candle_is_predicted(capsys):
    fill("proc_Ord0_Data_1h_s", predictable_candles(100))
    start = 1_767_571_200_000  # 05/01/2026 00:00 UTC
    fill("rawData_1h_s", [[1] * 7 + [start + i * 3_600_000] for i in range(100)])
    create()
    nnm.TrainModel("m", 1, 32, 5)
    assert " ".join(report(capsys)[-1]).endswith("for the candle of 2026-01-09 04:00 UTC")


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
    lines = report(capsys)
    assert "m : its error is not shown,".split() in [line[:7] for line in lines]
    assert lines[-1][:3] == ["m", ":", "DP"]


def test_model_that_fails_does_not_stop_the_next_ones(capsys, monkeypatch, short_training):
    # As with an import of 1h only: the 15m candles are missing, and the reason is shown in the place of that model
    fill_processed(predictable_candles(100))
    monkeypatch.setattr(nnm, "minimumDays", 0)
    for table in ("rawData_15m_s", "proc_Ord0_Data_15m_s"):
        dsh.DeleteLibrary_SQL(table)
    failed = nnm.ReportModels({"first": ("15m", ["P0"], 0, "DP"), "second": ("1h", ["P0"], 0, "DP")})
    lines = capsys.readouterr().out.splitlines()
    assert "first : no valid samples, import more days" in lines
    assert lines[-1].startswith("second : DP")
    assert failed == ["first"]


def test_program_ends_with_an_error_when_a_model_fails(capsys):
    # Without candles all of them fail, before anything is trained
    for interval in ("1h", "15m"):
        dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(nnm.__file__, run_name="__main__")
    assert stop.value.code == 1
    assert [line.split(" : ")[0] for line in capsys.readouterr().out.splitlines() if " : " in line] == [
        "DP_1h", "DHL_1h", "DHL_1h_V", "DHL_1h_Q", "DHL_15m_V"]
