import os
import subprocess
import sys

import numpy as np
import pytest

import NeuralNetModule as nnm
import backtestModule as bt

HOUR_MS = 3_600_000
MONDAY = 4 * 24 * HOUR_MS  # 1970-01-05, so that the first week of the data is complete
ALL_INPUTS = ("P0", "P1", "S", "O", "B", "W1", "W2")


def candles(count, seed=0, momentum=0.0, start=0, step=HOUR_MS):
    """Rows shaped like rawData_*; momentum links each return to the previous one."""
    rng = np.random.default_rng(seed)
    rows, price, change = [], 50000.0, 0.0
    for i in range(count):
        change = momentum * change + rng.normal(0, 0.005)
        close = price * (1 + change)
        high = max(price, close) * (1 + rng.uniform(0.001, 0.005))
        low = min(price, close) * (1 - rng.uniform(0.001, 0.005))
        volume = rng.uniform(100, 1000)
        rows.append([str(price), str(high), str(low), str(close), str(volume),
                     int(rng.integers(1000, 9000)), str(volume * rng.uniform(0.3, 0.7)), start + i * step])
        price = close
    return rows


def closes(rows):
    return np.array([float(row[3]) for row in rows])


def market(days):
    """1h candles, and the 15m and 1h candles that the topology periods are computed from."""
    hours = candles(days * 24, 5, start=MONDAY)
    quarters = candles(days * 96, 6, start=MONDAY, step=HOUR_MS // 4)
    return hours, {"15m": quarters, "1h": hours}


compiled = {}


@pytest.fixture(autouse=True)
def networks_compiled_once(monkeypatch):
    """Compiling takes longer than training. Every fit starts from scratch, as one of the tests checks, so they can be shared."""
    create = bt.SeedNetworks

    def share(inputSize, settings):
        key = inputSize, settings.seeds
        if key not in compiled:
            compiled[key] = create(inputSize, settings)
        compiled[key].settings = settings
        return compiled[key]

    monkeypatch.setattr(bt, "SeedNetworks", share)


class UntrainedNetworks:
    """In place of bt.SeedNetworks where only the command around them is tested."""

    def __init__(self, inputSize, settings):
        self.seeds = settings.seeds

    def fitPredict(self, trainX, trainY, testX):
        return np.random.default_rng(0).normal(0, 0.005, (self.seeds, len(testX)))


# ---- samples

@pytest.mark.parametrize("interval", ["1d", "1h", "15m"])
def test_features_never_use_future_candles(interval):
    rows = candles(320)
    full = bt.buildSamples(rows, interval)
    cut = bt.buildSamples(rows[:290], interval)
    count = len(cut.features)
    assert count > 50
    np.testing.assert_allclose(cut.features, full.features[:count])
    np.testing.assert_allclose(cut.nextReturns, full.nextReturns[:count])
    # the table itself, up to the newest candle: the samples stop one horizon short of it
    inputs = ("P0", "S")
    np.testing.assert_allclose(bt.inputTable(rows[:290], interval, inputs), bt.inputTable(rows, interval, inputs)[:290])


@pytest.mark.parametrize("interval, minutes", [("1d", 24 * 60), ("1h", 60), ("15m", 15)])
def test_the_candles_of_a_day_fill_it(interval, minutes):  # the dates and the yearly Sharpe come from here
    assert bt.CANDLES_PER_DAY[interval] * minutes == 24 * 60


def test_the_backtest_that_was_reported_is_the_one_that_runs_without_options():
    assert bt.Settings() == bt.Settings(interval="1h", inputs=("P0", "S"), horizon=1, fee=0.001, seeds=11, trainBlocks=4,
                                        testBlocks=8, maxEpochs=100, patience=10, randomRuns=500)
    assert (bt.HIDDEN_LAYERS, bt.LEARNING_RATE, bt.BATCH_SIZE, bt.MIN_TRADES) == ([10, 10, 10, 10], 0.001, 32, 30)


def test_target_is_the_return_of_the_candle_after_the_features():
    rows = candles(60)
    close = closes(rows)
    samples = bt.buildSamples(rows, "1h")
    dp = 8  # position of DP (close / previous close) in the 1h indicators
    assert samples.features[-1][dp] == pytest.approx(100 * close[-2] / close[-3])
    assert samples.nextReturns[-1] == pytest.approx(close[-1] / close[-2] - 1)


def test_features_include_the_previous_candle():
    features = bt.buildSamples(candles(60), "1h").features
    width = features.shape[1] // 2
    np.testing.assert_allclose(features[1:, width:], features[:-1, :width])


# ---- walk-forward

def test_each_block_is_tested_once_after_training_on_the_blocks_before_it():
    windows = bt.walkForwardWindows(1003, trainBlocks=4, testBlocks=6)
    assert windows[0] == (3, 403, 503)  # the oldest leftovers are dropped
    assert windows[-1] == (503, 903, 1003)
    assert all(testStart - trainStart == 400 for trainStart, testStart, _ in windows)
    tested = [i for _, start, end in windows for i in range(start, end)]
    assert tested == list(range(403, 1003))


def test_too_little_data_is_rejected():
    with pytest.raises(ValueError, match="Not enough"):
        bt.walkForwardWindows(599, trainBlocks=4, testBlocks=8)


@pytest.mark.parametrize("horizon", [1, 24, 351])
def test_model_only_sees_data_from_before_the_test_block(horizon):
    index = np.arange(1205.0)  # 5 more than the blocks need, the oldest are dropped
    windows = bt.walkForwardWindows(1205, 4, 8)
    seen = []

    def fitPredict(trainX, trainY, testX):
        # trainY holds the last candle each target looks at, testX[0] the candle of the first decision
        seen.append((trainY.max() <= testX.min(), len(trainX), len(trainY)))
        return testX[:, 0]

    samples = bt.Samples(index.reshape(-1, 1), index + horizon, index)
    predicted = bt.walkForwardPredict(samples, windows, fitPredict, horizon)
    np.testing.assert_array_equal(predicted, index[405:])
    assert seen == [(True, 400 - horizon + 1, 400 - horizon + 1)] * 8


@pytest.mark.parametrize("horizon", [0, 352, 700])  # 352 would leave less than bt.MIN_BLOCK samples to train with
def test_horizon_that_does_not_fit_the_training_window_is_rejected(horizon):
    index = np.arange(1205.0)
    samples = bt.Samples(index.reshape(-1, 1), index, index)
    seen = []
    with pytest.raises(ValueError, match="horizon"):
        bt.walkForwardPredict(samples, bt.walkForwardWindows(1205, 4, 8),
                              lambda *window: seen.append(window) or window[2][:, 0], horizon)
    assert not seen


# ---- networks

@pytest.fixture(scope="module")
def networks():
    return bt.SeedNetworks(3, bt.Settings(seeds=2))


@pytest.fixture(scope="module")
def pattern():
    x = np.random.default_rng(0).normal(size=(1200, 3))
    return x[:1000], 0.01 * x[:1000, 0], x[1000:], 0.01 * x[1000:, 0]


def test_every_seed_learns_rises_and_falls(networks, pattern):
    *training, actual = pattern
    first, second = networks.fitPredict(*training)
    for predicted in (first, second):
        assert np.corrcoef(predicted, actual)[0, 1] > 0.9
        assert np.abs(predicted - actual).mean() < 0.003  # original units
    assert not np.allclose(first, second)


def test_every_fit_starts_from_scratch(networks, pattern):
    trainX, trainY, testX, _ = pattern
    first = networks.fitPredict(trainX, trainY, testX)
    networks.fitPredict(trainX, -trainY, testX)
    np.testing.assert_array_equal(networks.fitPredict(trainX, trainY, testX), first)


def test_seeds_do_not_influence_each_other(networks, pattern):
    *training, _ = pattern
    alone = bt.SeedNetworks(3, bt.Settings(seeds=1)).fitPredict(*training)
    np.testing.assert_allclose(alone[0], networks.fitPredict(*training)[0], rtol=1e-3, atol=1e-6)


def test_missing_values_count_as_the_training_average(networks, pattern):
    trainX, trainY, testX, _ = pattern
    trainX = trainX.copy()
    trainX[5, 1] = np.nan
    holes, filled = testX.copy(), testX.copy()
    holes[0, 1], holes[1, 1] = np.nan, np.inf
    filled[:2, 1] = np.nanmean(trainX[:800, 1])  # the newest fifth only decides when to stop
    predicted = networks.fitPredict(trainX, trainY, holes)
    assert np.isfinite(predicted).all()
    np.testing.assert_allclose(predicted, networks.fitPredict(trainX, trainY, filled), atol=1e-6)


def test_network_is_given_scaled_values(networks, monkeypatch):
    rng = np.random.default_rng(0)
    x, y = rng.normal(50, 20, (1000, 3)), rng.normal(3, 0.01, 1000)
    x[::4, 1], x[:, 2] = np.nan, 7  # one input with holes and a constant one
    x[800:] += 1000  # the newest fifth only decides when to stop, its values do not count for the scale
    predict, given = networks._predict, {}
    monkeypatch.setattr(networks, "_trainEpoch", lambda x, y, batches: given.update(x=x.numpy(), y=y.numpy()))
    monkeypatch.setattr(networks, "_losses", lambda x, y: given.update(checkX=x.numpy(), checkY=y.numpy()) or np.ones(2))
    monkeypatch.setattr(networks, "_predict", lambda x: given.update(testX=x.numpy()) or predict(x))
    networks.fitPredict(x, y, np.array([[50, np.nan, 7], [-1e6, 50, 7]]))

    known = np.arange(800) % 4 > 0
    np.testing.assert_allclose(given["x"][:, 0], (x[:800, 0] - x[:800, 0].mean()) / x[:800, 0].std(), atol=1e-5)
    np.testing.assert_allclose([given["x"][known, 1].mean(), given["x"][known, 1].std()], [0, 1], atol=1e-5)
    assert not given["x"][~known, 1].any() and not given["x"][:, 2].any()
    np.testing.assert_allclose([given["y"].mean(), given["y"].std()], [0, 1], atol=1e-4)
    np.testing.assert_allclose(given["checkY"], (y[800:] - y[:800].mean()) / y[:800].std(), atol=1e-4)
    assert (given["checkX"][:, 0] == 5).all()  # clipped
    assert given["testX"][0, 1] == 0 and given["testX"][1, 0] == -5


def test_each_seed_stops_early_and_keeps_its_best_weights(networks, monkeypatch):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(1000, 3)), rng.normal(size=1000)  # noise: training longer only overfits
    original, calls = networks._losses, []

    def recordLosses(*data):
        calls.append((data, original(*data)))
        return calls[-1][1]

    monkeypatch.setattr(networks, "_losses", recordLosses)
    networks.fitPredict(x, y, x)
    kept = original(*calls[-1][0]).numpy()
    history = np.array([losses for _, losses in calls])
    patience = networks.settings.patience
    assert patience < len(history) < networks.settings.maxEpochs
    for seed, losses in enumerate(history.T):
        stop = next(i for i in range(len(losses)) if i - losses[:i + 1].argmin() == patience)
        assert kept[seed] == pytest.approx(losses[:stop + 1].min())


def test_predictions_are_around_the_average_of_the_targets(networks, pattern):
    trainX, trainY, testX, actual = pattern
    predicted = networks.fitPredict(trainX, trainY + 3, testX)
    np.testing.assert_allclose(predicted, [actual + 3] * 2, atol=0.03)


def test_a_seed_that_stopped_does_not_change_while_the_others_go_on(networks, pattern, monkeypatch):
    patience, epochs = networks.settings.patience, []
    lossOf = [{1: 1, patience + 2: 0.5}, {1: 3, 2: 2, 3: 1}]  # the first seed gets better one epoch too late

    def trainEpoch(*_):
        epochs.append(len(epochs) + 1)
        networks.model.set_weights([np.full_like(weight, epochs[-1]) for weight in networks.model.get_weights()])

    monkeypatch.setattr(networks, "_trainEpoch", trainEpoch)
    monkeypatch.setattr(networks, "_losses", lambda *_: np.array([losses.get(epochs[-1], 9) for losses in lossOf]))
    networks.fitPredict(*pattern[:3])
    assert len(epochs) == 3 + patience
    for weight in networks.model.get_weights():
        assert (weight[0] == 1).all() and (weight[1] == 3).all()


def test_each_seed_starts_with_its_own_weights_and_shuffles_every_epoch(networks, pattern, monkeypatch):
    starts, epochs = [], []

    def trainEpoch(x, y, batches):
        starts.append(networks.model.get_weights())
        epochs.append(batches.numpy().reshape(-1, 2).T)  # one row per seed

    monkeypatch.setattr(networks, "_trainEpoch", trainEpoch)
    monkeypatch.setattr(networks, "_losses", lambda *_: np.ones(2))
    networks.fitPredict(*pattern[:3])
    for weight in starts[0]:
        if weight.ndim == 2:  # biases, the first axis is the seed
            assert not weight.any()
        else:
            limit = np.sqrt(6 / sum(weight.shape[1:]))  # Glorot
            assert 0.8 * limit < np.abs(weight).max() <= limit
            assert not np.allclose(weight[0], weight[1])
    orders = [order for epoch in epochs[:2] for order in epoch]
    assert len({tuple(order) for order in orders}) == 4
    for order in orders:  # no sample is repeated
        assert len(set(order)) == len(order) == 800 // bt.BATCH_SIZE * bt.BATCH_SIZE
        assert 0 <= order.min() and order.max() < 800 and (np.diff(order) < 0).any()


# ---- inputs and horizon

def test_no_input_uses_anything_after_the_decision_candle():
    rows, periodRows = market(40)
    cut = 24 * 30 + 7  # in the middle of a day and of a week
    end = rows[cut - 1][7] + HOUR_MS
    steps = {"15m": HOUR_MS // 4, "1h": HOUR_MS}
    earlier = {name: [row for row in data if row[7] + steps[name] <= end] for name, data in periodRows.items()}

    full = bt.buildSamples(rows, "1h", ALL_INPUTS, periodRows)
    part = bt.buildSamples(rows[:cut], "1h", ALL_INPUTS, earlier)
    count = len(part.features)
    assert count > 200  # the first weekly distance takes three weeks
    np.testing.assert_allclose(part.features, full.features[:count])
    np.testing.assert_allclose(part.targets, full.targets[:count])
    np.testing.assert_allclose(bt.inputTable(rows[:cut], "1h", ALL_INPUTS, earlier),
                               bt.inputTable(rows, "1h", ALL_INPUTS, periodRows)[:cut])


def test_inputs_are_the_ones_the_network_is_given(oracle):
    rows, periodRows = market(40)
    for name, data in periodRows.items():
        bt.dsh.DeleteLibrary_SQL(f"rawData_{name}_s")
        bt.dsh.AddData2DArray_SQL(f"rawData_{name}_s", data)
    oracle.ProcessAllData()  # fills the processed tables and the persistence distances

    X, Y, *_ = nnm.BuildSamples("1h", list(ALL_INPUTS), 1, ["DP"])
    samples = bt.buildSamples(rows, "1h", ALL_INPUTS, periodRows)
    np.testing.assert_allclose(samples.features[-500:], X[-500:], rtol=1e-9)
    np.testing.assert_allclose(samples.targets[-500:], Y[-500:, 0] / 100 - 1, atol=1e-12)


@pytest.mark.parametrize("inputs, message", [(("P0", "XX"), "XX"), (("W1",), "15m and 1h")])
def test_inputs_that_can_not_be_built_are_rejected(inputs, message):
    with pytest.raises(ValueError, match=message):
        bt.buildSamples(candles(60), "1h", inputs)


@pytest.mark.parametrize("interval, count, horizon", [("1d", 150, 1), ("1h", 3, 1), ("1h", 60, 60)])
def test_too_few_candles_for_the_indicators_or_the_horizon_are_rejected(interval, count, horizon):
    with pytest.raises(ValueError, match="do not give a value"):
        bt.buildSamples(candles(count), interval, horizon=horizon)


def test_longest_horizon_leaves_one_sample():
    longest = len(bt.buildSamples(candles(60), "1h").features)  # with a horizon of 1, and every candle more takes one
    assert len(bt.buildSamples(candles(60), "1h", horizon=longest).features) == 1
    with pytest.raises(ValueError, match="do not give a value"):
        bt.buildSamples(candles(60), "1h", horizon=longest + 1)


def test_horizon_below_one_candle_is_rejected():
    with pytest.raises(ValueError, match="horizon"):
        bt.buildSamples(candles(60), "1h", horizon=0)


def test_longer_horizon_predicts_further_and_still_earns_candle_by_candle():
    rows = candles(80)
    close = closes(rows)
    one, five = bt.buildSamples(rows, "1h"), bt.buildSamples(rows, "1h", horizon=5)
    count = len(five.features)
    assert count == len(one.features) - 4
    np.testing.assert_allclose(five.features, one.features[:count])
    np.testing.assert_allclose(five.nextReturns, one.nextReturns[:count])
    np.testing.assert_allclose(one.targets, one.nextReturns)
    assert five.targets[-1] == pytest.approx(close[-1] / close[-6] - 1)


def test_command_line_accepts_inputs_and_horizon(monkeypatch, capsys):
    _, periodRows = market(50)
    tables = []

    def load(table):
        tables.append(table)
        return periodRows[table.split("_")[1]]

    results, save = [], bt.saveChart
    monkeypatch.setattr(bt, "saveChart", lambda result, *others: results.append(result) or save(result, *others))
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", load)
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    bt.main(["--inputs", "P0,S,W1", "--horizon", "4", "--seeds", "1"])
    out = capsys.readouterr().out
    assert sorted(set(tables)) == ["rawData_15m_s", "rawData_1h_s"]
    assert "inputs P0+S+W1, horizon 4" in out
    run, = results[0]["runs"]
    targets = bt.buildSamples(periodRows["1h"], "1h", ("P0", "S", "W1"), periodRows, 4).targets[-len(run["predictions"]):]
    assert f"within +-{bt.correlationNoise(run['predictions'], targets, 4):.3f} it is just noise" in out
    assert os.path.getsize("Img/backtest_1h_P0-S-W1_h4.png") > 1000


@pytest.mark.parametrize("horizon, volatile", [(1, 0), (1, 0.7), (6, 0), (6, 0.7)])
def test_unrelated_predictions_seldom_leave_the_noise_margin(horizon, volatile):
    # Volatile hours make both the predictions and the returns larger, and returns over several candles overlap.
    # Slow predictions, as with a horizon. The usual 2 / sqrt(n) is left up to half of the time.
    rng = np.random.default_rng(0)
    count, outside = 1000, []
    for _ in range(300):
        volatility = np.exp(volatile * rng.normal(size=count))
        moves = volatility * rng.normal(size=count)
        returns = np.convolve(moves, np.ones(horizon), "valid")  # of the candles i to i + horizon - 1
        predicted = (volatility * np.convolve(rng.normal(size=count + 9), np.ones(10), "valid"))[:len(returns)]
        outside.append(abs(np.corrcoef(predicted, returns)[0, 1]) > bt.correlationNoise(predicted, returns, horizon))
    assert 0.02 < np.mean(outside) < 0.08


def test_noise_margin_does_not_depend_on_the_means():
    predicted, targets = np.random.default_rng(0).normal(size=(2, 500))
    assert bt.correlationNoise(predicted + 5, targets - 3, 4) == pytest.approx(bt.correlationNoise(predicted, targets, 4))


def test_noise_margin_is_the_usual_one_when_every_candle_is_alike():
    predicted, returns = np.random.default_rng(0).normal(size=(2, 20000))
    assert bt.correlationNoise(predicted, returns, 1) == pytest.approx(2 / np.sqrt(20000), rel=0.03)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("constant", [0.0, 0.1])  # the mean of many 0.1 is not exactly 0.1
def test_constant_predictions_or_returns_have_no_correlation(constant):
    varied, same = np.random.default_rng(0).normal(size=1000), np.full(1000, constant)
    for predicted, returns in ((same, varied), (varied, same)):
        assert np.isnan(bt.correlation(predicted, returns))
        assert np.isnan(bt.correlationNoise(predicted, returns, 4))


# ---- trading rule and costs

def test_buys_only_when_the_predicted_rise_pays_both_fees():
    positions = bt.positionsFromPredictions(np.array([0.00201, 0.00199, 0.00201, -0.05, 0.0]), fee=0.001)
    assert positions.tolist() == [True, False, True, False, False]


def test_a_buy_is_held_for_the_predicted_horizon_before_deciding_again():
    # rises predicted at candles 1, 2 (while already in), 4 (when the first buy ends) and 9
    predicted = np.array([0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0]) * 0.01
    positions = bt.positionsFromPredictions(predicted, fee=0.001, horizon=3)
    assert positions.tolist() == [False, True, True, True, True, True, True, False, False, True, True]
    assert bt.tradeEdges(positions)[0].sum() == 2  # carrying on is not a new buy


def test_fees_are_paid_once_per_trade_and_side():
    equity = bt.equityCurve(np.array([False, True, True, False]), np.array([0.5, 0.1, 0.1, 0.5]), fee=0.01)
    assert equity[0] == 1
    assert equity[-1] == pytest.approx(1.1 * 1.1 * 0.99 ** 2)


def test_open_position_is_sold_at_the_end():
    equity = bt.equityCurve(np.array([True]), np.array([0.1]), fee=0.01)
    assert equity[-1] == pytest.approx(1.1 * 0.99 ** 2)


def test_metrics():
    held = np.array([0.10, 0, -0.50, 0.20])
    result = bt.computeMetrics(np.array([True, False, True, True]), np.array([0.10, 0.30, -0.50, 0.20]),
                               fee=0, candlesPerYear=4)
    assert result["netReturn"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert result["maxDrawdown"] == pytest.approx(0.5)
    assert result["trades"] == 2
    assert result["sharpe"] == pytest.approx(held.mean() / held.std(ddof=1) * 2)


def test_drawdown_counts_a_loss_from_the_first_candle():
    result = bt.computeMetrics(np.array([True, True]), np.array([-0.2, 0.1]), 0, 365)
    assert result["maxDrawdown"] == pytest.approx(0.2)


def test_drawdown_is_measured_from_the_highest_value_before_it():
    result = bt.computeMetrics(np.ones(3, bool), np.array([-0.2, 1.0, -0.1]), 0, 365)  # 1, 0.8, 1.6, 1.44
    assert result["maxDrawdown"] == pytest.approx(0.2)


def test_sharpe_is_undefined_without_trades():
    result = bt.computeMetrics(np.zeros(3, bool), np.array([0.1, -0.1, 0.1]), 0.001, 365)
    assert (result["trades"], result["netReturn"]) == (0, 0)
    assert np.isnan(result["sharpe"])


# ---- random entries

def test_random_entries_keep_the_number_and_length_of_trades():
    positions = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0], bool)
    rng = np.random.default_rng(0)
    draws = [bt.randomPositions(positions, rng) for _ in range(300)]
    for draw in draws:
        runs = "".join("x" if held else " " for held in draw).split()
        assert len(draw) == 12 and sorted(map(len, runs)) == [1, 2, 3]
    assert len({draw.tobytes() for draw in draws}) > 50
    assert any(draw[0] for draw in draws) and any(draw[-1] for draw in draws)


@pytest.mark.parametrize("positions", [np.zeros(5, bool), np.ones(5, bool)])
def test_random_entries_with_nothing_to_move(positions):
    np.testing.assert_array_equal(bt.randomPositions(positions, np.random.default_rng(0)), positions)


def test_luck_is_the_share_of_random_strategies_that_do_at_least_as_well():
    finals = [0.9, 1.0, 1.1, 1.2]  # the second one is a tie
    curves = iter(np.linspace(1, final, 3) for final in finals)
    result = bt.compareWithRandom(np.array([1.0, 1.5, 1.0]), lambda: next(curves), 4)
    assert result["randomPValue"] == (1 + 3) / (1 + 4)  # the strategy itself counts as one more
    assert result["randomReturn"] == pytest.approx(0.05)
    np.testing.assert_allclose(result["randomBand"][:, -1], np.percentile(finals, [5, 95]))


# ---- whole backtest

QUICK = dict(seeds=2, maxEpochs=2, randomRuns=20)


def test_equity_is_dated_from_the_first_decision_to_the_last_close():
    result = bt.runBacktest(candles(620), bt.Settings(**QUICK))
    dates = result["dates"]
    assert dates[-1] == np.datetime64(620 * HOUR_MS, "ms")
    assert np.all(np.diff(dates) == np.timedelta64(HOUR_MS, "ms"))
    for run in result["runs"] + [result["buyAndHold"]]:
        assert len(run["equity"]) == len(dates) == 8 * result["block"] + 1


def test_random_band_spans_the_whole_period():
    run = bt.runBacktest(candles(620), bt.Settings(**QUICK, fee=0))["runs"][0]
    low, high = run["randomBand"]
    assert (run["bandAt"][0], run["bandAt"][-1]) == (0, len(run["equity"]) - 1)
    assert low[0] == high[0] == 1
    assert low[-1] < 1 + run["randomReturn"] < high[-1]


# ---- verdict and report

def test_median_sharpe_ignores_seeds_without_trades():
    run = dict.fromkeys(bt.MEDIAN_COLUMNS, 1.0)
    runs = [{**run, "sharpe": value} for value in (1.0, np.nan, 3.0)]
    assert bt.medians(runs)["sharpe"] == 2
    assert np.isnan(bt.medians(runs[1:2])["sharpe"])


def test_a_network_that_always_says_the_same_does_not_hide_the_margin_of_the_others(monkeypatch, capsys):
    class OneIsSilent(UntrainedNetworks):
        def fitPredict(self, *data):
            predictions = np.array(super().fitPredict(*data))
            predictions[0] = 0
            return predictions

    monkeypatch.setattr(bt, "SeedNetworks", OneIsSilent)
    settings = bt.Settings(**QUICK)
    result = bt.runBacktest(candles(620), settings)
    bt.printReport(result, settings)
    assert f"within +-{result['runs'][1]['noise']:.3f} it is just noise" in capsys.readouterr().out


@pytest.mark.parametrize("interval, candlesPerYear", [("1d", 365), ("1h", 8760)])
def test_results_of_each_seed_and_of_buy_and_hold(monkeypatch, interval, candlesPerYear):
    def yearlySharpe(equity):
        changes = equity[1:] / equity[:-1] - 1
        return changes.mean() / changes.std(ddof=1) * np.sqrt(candlesPerYear)

    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    rows = candles(900)
    result = bt.runBacktest(rows, bt.Settings(**{**QUICK, "interval": interval, "horizon": 3}))
    close = closes(rows)
    first = len(close) - len(result["returns"]) - 3  # the candle of the first decision
    targets = close[first + 3:] / close[first:-3] - 1
    for run in result["runs"]:
        assert run["correlation"] == pytest.approx(np.corrcoef(run["predictions"], targets)[0, 1])
        assert run["sharpe"] == pytest.approx(yearlySharpe(run["equity"]))
    assert result["buyAndHold"]["netReturn"] == pytest.approx(close[-3] / close[first] * (1 - bt.Settings.fee) ** 2 - 1)
    assert result["buyAndHold"]["sharpe"] == pytest.approx(yearlySharpe(result["buyAndHold"]["equity"]))


def test_chart_shows_every_seed_and_highlights_the_one_in_the_middle(monkeypatch, tmp_path):
    def run(final):
        return {"netReturn": final - 1, "equity": np.array([1, 1, final]), "bandAt": np.array([0, 2]),
                "randomBand": np.array([[1, 0.9], [1, final + 1]])}

    figures = []
    monkeypatch.setattr(bt.plt, "close", figures.append)
    result = {"runs": [run(final) for final in (1.5, 0.8, 1.2, 0.7, 1.1)], "dates": np.arange(3).astype("datetime64[D]"),
              "buyAndHold": {"netReturn": 0.3, "equity": np.array([1, 1.1, 1.3])}}
    bt.saveChart(result, bt.Settings(), tmp_path / "x.png")
    ax, = figures[0].axes
    assert [round(float(line.get_ydata()[-1])) for line in ax.lines] == [-30, -20, 10, 20, 50, 30, 10]  # in %, the seeds first
    legend = [text.get_text() for text in ax.get_legend().get_texts()]
    assert legend == ["Random entries, 5% to 95%", "Network, every seed", "Buy and hold +30.0%", "Network, median seed +10.0%"]
    assert ax.collections[0].get_paths()[0].vertices[:, 1].max() == pytest.approx(110)  # the band is the one of that seed
    monkeypatch.undo()
    bt.plt.close(figures[0])


def test_networks_without_keras_say_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "keras", None)  # the import fails as if it was not installed
    with pytest.raises(bt.CannotRun, match="keras is not installed, install the packages of requirements.txt first"):
        bt.SeedNetworks(3, bt.Settings())


def test_networks_say_what_windows_needs_when_tensorflow_does_not_start(monkeypatch):
    class Broken:
        def find_spec(self, name, *_):
            if name == "keras":
                raise ImportError("DLL load failed while importing _pywrap_tensorflow_internal")

    monkeypatch.delitem(sys.modules, "keras", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    with pytest.raises(bt.CannotRun, match="Visual C.. Redistributable .x64.: DLL load failed"):
        bt.SeedNetworks(3, bt.Settings())


def test_chart_that_can_not_be_written_is_explained(tmp_path):
    """The results are already on the screen, only the chart is missing."""
    path = tmp_path / "x.png"
    path.write_bytes(b"")
    path.chmod(0o444)  # refused with the same error as a file open in another program
    run = {"netReturn": 0.1, "equity": np.ones(3), "bandAt": np.array([0, 2]), "randomBand": np.ones((2, 2))}
    result = {"runs": [run], "dates": np.arange(3).astype("datetime64[D]"), "buyAndHold": {"netReturn": 0.3, "equity": np.ones(3)}}
    before = bt.plt.get_fignums()  # other tests leave theirs open
    with pytest.raises(SystemExit, match="The chart was not saved, .*x.png is open in another program"):
        bt.saveChart(result, bt.Settings(), path)
    assert bt.plt.get_fignums() == before


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_report_when_every_network_always_says_the_same(monkeypatch, capsys):
    class Silent(UntrainedNetworks):
        def fitPredict(self, trainX, trainY, testX):
            return np.zeros((self.seeds, len(testX)))

    monkeypatch.setattr(bt, "SeedNetworks", Silent)
    settings = bt.Settings(**QUICK)
    bt.printReport(bt.runBacktest(candles(620), settings), settings)
    out = capsys.readouterr().out
    assert "always predicts the same" in out
    assert "Verdict: no usable signal, 0 trades" in out


@pytest.mark.parametrize("change, expected", [
    ({}, True),
    ({"netReturn": -0.01}, False),
    ({"netReturn": 0.04}, False),
    ({"trades": 5}, False),
    ({"randomPValue": 0.3}, False),
])
def test_signal_requires_profit_enough_trades_and_beating_both_baselines(change, expected):
    run = {"netReturn": 0.2, "trades": 60, "randomPValue": 0.01, **change}
    hasSignal, reasons = bt.verdict([run] * 3, {"netReturn": 0.05})
    assert hasSignal is expected
    assert bool(reasons) is not expected


@pytest.mark.parametrize("key, values, expected", [
    ("trades", [0, 30, 31], True),
    ("trades", [29, 29, 500], False),
    ("randomPValue", [0.001, 0.049, 0.9], True),
    ("randomPValue", [0.001, 0.05, 0.06], False),
    ("netReturn", [-0.9, 0.06, 0.07], True),
    ("netReturn", [0.01, 0.05, 9], False),  # no more than buy and hold
])
def test_the_seed_in_the_middle_decides_not_the_best_nor_the_mean(key, values, expected):
    runs = [{"trades": 30, "randomPValue": 0.049, "netReturn": 0.06, key: value} for value in values]
    assert bt.verdict(runs, {"netReturn": 0.05})[0] is expected


def test_report_shows_the_numbers_of_every_seed(capsys):
    settings = bt.Settings(**QUICK)
    result = bt.runBacktest(candles(620), settings)
    capsys.readouterr()
    bt.printReport(result, settings)
    out = capsys.readouterr().out
    rows = {line[:14].strip(): line[14:].split() for line in out.splitlines()}
    runs, block = result["runs"], result["block"]
    for name, row in {"Seed 0": runs[0], "Seed 1": runs[1], "Median": bt.medians(runs), "Buy and hold": result["buyAndHold"]}.items():
        expected = [f"{row['netReturn']:+.2%}", f"{row['maxDrawdown']:.2%}", f"{row['trades']:.0f}", f"{row['sharpe']:.2f}"]
        if name != "Buy and hold":
            expected += [f"{row['randomReturn']:+.2%}", f"{row['randomPValue']:.1%}", f"{row['correlation']:+.3f}"]
        assert rows[name] == expected
    assert f"8 windows: train on {4 * block} candles, trade the next {block}" in out
    first, last = (str(result["dates"][i])[:10] for i in (0, -1))
    assert f"{first} to {last}, {8 * block} candles" in out
    assert "is above 0.200%" in out  # both fees


@pytest.mark.parametrize("momentum, expected", [(-0.8, True), (0.0, False)])
def test_finds_a_planted_signal_and_nothing_in_a_random_walk(momentum, expected):
    settings = bt.Settings(seeds=2, randomRuns=100)
    result = bt.runBacktest(candles(1500, 3, momentum), settings)
    assert bt.verdict(result["runs"], result["buyAndHold"])[0] is expected


@pytest.mark.parametrize("missing, inputs", [("1h", "P0,S"), ("1h", "P0,F"), ("15m", "P0,W1")])
def test_command_line_says_which_candles_are_missing(monkeypatch, missing, inputs):
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols",
                        lambda table: [] if table == f"rawData_{missing}_s" else candles(700))
    with pytest.raises(SystemExit, match=f"no {missing} candles"):
        bt.main(["--inputs", inputs])


@pytest.mark.parametrize("option, value, message", [
    ("--fee", "1", "between 0 and 1"), ("--fee", "-0.1", "between 0 and 1"), ("--fee", "nan", "between 0 and 1"),
    ("--seeds", "0", "at least 1"), ("--horizon", "0", "at least 1"),
    ("--inputs", "P0,XX", "not available: XX"), ("--inputs", "P0,,S", "not available"), ("--inputs", "P0,S,P0", "repeated: P0"),
])
def test_command_line_explains_a_wrong_option_before_reading_candles(monkeypatch, capsys, option, value, message):
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: pytest.fail("candles were read"))
    with pytest.raises(SystemExit):
        bt.main([f"{option}={value}"])
    error = capsys.readouterr().err
    assert option in error and message in error


def test_wrong_options_are_explained_without_loading_tensorflow(tmp_path):
    (tmp_path / "SQLite").mkdir()
    code = ("import sys, backtestModule\ntry:\n    backtestModule.main(['--seeds=0'])\n"
            "finally:\n    print('loaded:', [name for name in ('tensorflow', 'keras') if name in sys.modules])")
    folder = os.path.dirname(bt.__file__)
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": folder},
                            capture_output=True, text=True)
    assert "must be at least 1, not 0" in result.stderr
    assert "loaded: []" in result.stdout


@pytest.mark.parametrize("count, horizon, message", [(400, 1, "at least 600"), (900, 200, "between 1 and"), (3, 1, "do not give a value")])
def test_command_line_explains_when_the_candles_are_too_few(monkeypatch, count, horizon, message):
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: candles(count))
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    with pytest.raises(SystemExit, match=message):
        bt.main(["--horizon", str(horizon)])


def test_command_line_reports_every_seed_and_saves_the_chart(monkeypatch, capsys):
    tables = []
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: tables.append(table) or candles(620))
    bt.main(["--interval", "15m", "--fee", "0.002", "--seeds", "2"])
    out = capsys.readouterr().out
    assert tables == ["rawData_15m_s"]
    for text in ("fee 0.20% per side", "Net return", "Max drawdown", "Trades", "Sharpe",
                 "Seed 0", "Seed 1", "Median", "Buy and hold", "Random"):
        assert text in out
    assert os.path.getsize("Img/backtest_15m.png") > 1000


# ---- funding rate of the futures, the F input

EIGHT_HOURS = 8 * HOUR_MS


def settlements(count, start=MONDAY, seed=0):
    """(time, rate) as bt.fetchFundingRates gives them: one every 8 hours."""
    rng = np.random.default_rng(seed)
    return [(start + i * EIGHT_HOURS, float(rng.normal(1e-4, 3e-4))) for i in range(count)]


def test_funding_columns_hold_the_rates_settled_before_each_candle_closed():
    rows = candles(24 * 10, start=MONDAY)
    funding = [(MONDAY + i * EIGHT_HOURS, float(i)) for i in range(30)]  # rate i, settled at hour 8 * i
    table = bt.inputTable(rows, "1h", ("F",), funding=funding)
    nan = np.nan
    # latest rate, mean of the last day (3 settlements), mean of the last week (21)
    expected = {
        7: [0, nan, nan],  # closes at hour 8: that settlement is not before the close
        8: [1, nan, nan],
        16: [2, 1, nan],
        159: [19, 18, nan],
        160: [20, 19, 10],
        168: [21, 20, 11],
    }
    for candle, values in expected.items():
        np.testing.assert_allclose(table[candle], values, err_msg=f"candle {candle}")

    samples = bt.buildSamples(rows, "1h", ("F",), funding=funding)
    np.testing.assert_allclose(samples.features[0], [20, 19, 10, 20, 19, 10])  # the first with a weekly mean


def test_funding_features_never_use_later_settlements():
    rows = candles(24 * 20, 1, start=MONDAY)
    funding = settlements(60)
    cut = 24 * 15  # the last close is a settlement time, and the shortened data does not have that one
    end = rows[cut - 1][7] + HOUR_MS
    full = bt.inputTable(rows, "1h", ("F",), funding=funding)
    part = bt.inputTable(rows[:cut], "1h", ("F",), funding=[rate for rate in funding if rate[0] < end])
    np.testing.assert_allclose(part, full[:cut])


@pytest.mark.parametrize("funding, message", [
    (None, "needs the funding"),
    ([], "needs the funding"),
    (settlements(20), "end before"),  # days older than the newest candle
    (settlements(57), "end before"),  # 32 hours older
])
def test_funding_input_without_up_to_date_rates_is_rejected(funding, message):
    with pytest.raises(ValueError, match=message):
        bt.buildSamples(candles(24 * 20, start=MONDAY), "1h", ("P0", "F"), funding=funding)


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_funding_rates_come_from_the_public_futures_api_page_by_page(monkeypatch):
    available = [(i * EIGHT_HOURS, f"{i / 1e8:.8f}") for i in range(2500)]
    requests = []

    def request(session, method, url, params=None, **kwargs):
        requests.append((method, url, sorted(params)))
        return FakeResponse([{"symbol": "BTCUSDT", "fundingTime": time, "fundingRate": rate}
                             for time, rate in available
                             if params["startTime"] <= time <= params["endTime"]][:params["limit"]])

    monkeypatch.setattr(bt.dsh.req.Session, "request", request)
    rates = bt.fetchFundingRates(available[1][0], available[-2][0])

    assert rates == [(time, float(rate)) for time, rate in available[1:-1]]
    public = ("GET", "https://fapi.binance.com/fapi/v1/fundingRate", ["endTime", "limit", "startTime", "symbol"])
    assert requests == [public] * 3  # 1000 a page, and nothing signed


def test_command_line_downloads_the_funding_for_the_f_input(monkeypatch, capsys):
    rows = candles(700, start=MONDAY)
    asked = []

    def fetch(startTime, endTime):
        asked.append((startTime, endTime))
        return settlements((endTime - startTime) // EIGHT_HOURS, startTime)

    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: rows)
    monkeypatch.setattr(bt, "fetchFundingRates", fetch)
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    bt.main(["--inputs", "P0,S,F", "--seeds", "1"])
    out = capsys.readouterr().out
    # from a week before the first candle, for its weekly mean, to the close of the newest one
    assert asked == [(MONDAY - 8 * bt.DAY_MS, rows[-1][7] + HOUR_MS)]
    assert "inputs P0+S+F" in out
    assert os.path.getsize("Img/backtest_1h_P0-S-F_h1.png") > 1000


def test_funding_download_goes_on_after_a_passing_failure(monkeypatch):
    answers = [bt.dsh.req.ConnectionError("cut"), FakeResponse([{"fundingTime": 5, "fundingRate": "0.5"}])]

    def request(*args, **kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(bt.dsh.req.Session, "request", request)
    monkeypatch.setattr(bt.dsh.time, "sleep", lambda seconds: None)
    assert bt.fetchFundingRates(0, 10) == [(5, 0.5)]


def test_command_line_explains_a_failed_funding_download(monkeypatch):
    def fail(startTime, endTime):
        raise bt.dsh.req.ConnectionError("no network")

    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: candles(700))
    monkeypatch.setattr(bt, "fetchFundingRates", fail)
    with pytest.raises(SystemExit, match="could not be downloaded: no network"):
        bt.main(["--inputs", "P0,F"])


@pytest.mark.parametrize("status", [403, 418, 451, 404])
def test_command_line_explains_that_binance_refused_the_funding(monkeypatch, status):
    answer = bt.dsh.req.Response()
    answer.status_code = status
    monkeypatch.setattr(bt.dsh.req.Session, "request", lambda *args, **kwargs: answer)
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: candles(700))
    with pytest.raises(SystemExit, match=f"The funding rates could not be downloaded: .*{status}"):
        bt.main(["--inputs", "P0,F"])


def test_command_line_explains_a_web_page_instead_of_the_funding(monkeypatch):
    answer = bt.dsh.req.Response()
    answer.status_code, answer._content = 200, b"<html>Welcome to the hotel</html>"
    monkeypatch.setattr(bt.dsh.req.Session, "request", lambda *args, **kwargs: answer)
    monkeypatch.setattr(bt.dsh, "GetDataArray_SQL_AllCols", lambda table: candles(700))
    with pytest.raises(SystemExit, match="could not be downloaded: .* not the one of Binance, .* login in the browser$"):
        bt.main(["--inputs", "P0,F"])


def test_funding_history_shorter_than_a_week_has_no_weekly_mean():
    rows = candles(24, start=MONDAY)
    funding = [(MONDAY, 0.5), (MONDAY + EIGHT_HOURS, 0.25)]
    table = bt.inputTable(rows, "1h", ("F",), funding=funding)
    np.testing.assert_allclose(table[-1], [0.25, np.nan, np.nan])
    funding.append((MONDAY + 2 * EIGHT_HOURS, 0.75))  # exactly a day of them: its mean uses all three
    table = bt.inputTable(rows, "1h", ("F",), funding=funding)
    np.testing.assert_allclose(table[-1], [0.75, 0.5, np.nan])


def candlesFromChanges(changes, seed=0):
    """Rows shaped like rawData_* with the given return on each candle, from MONDAY on."""
    rng = np.random.default_rng(seed)
    rows, price = [], 50000.0
    for i, change in enumerate(changes):
        close = price * (1 + change)
        high = max(price, close) * (1 + rng.uniform(0.001, 0.005))
        low = min(price, close) * (1 - rng.uniform(0.001, 0.005))
        volume = rng.uniform(100, 1000)
        rows.append([str(price), str(high), str(low), str(close), str(volume), int(rng.integers(1000, 9000)),
                     str(volume * rng.uniform(0.3, 0.7)), MONDAY + i * HOUR_MS])
        price = close
    return rows


def test_finds_a_planted_funding_effect_only_when_the_funding_is_aligned_with_the_candles():
    count = 1800
    funding = settlements(count // 8 + 30, seed=1)
    rates = np.array([rate for _, rate in funding])
    standard = (rates - rates.mean()) / rates.std()
    changes = np.random.default_rng(2).normal(0, 0.004, count)
    # decided at the close of candle i, the rate settled before it is settlement i // 8: it moves candle i + 1
    changes[1:] += 0.002 * standard[np.arange(count - 1) // 8]
    rows = candlesFromChanges(changes)
    settings = bt.Settings(seeds=2, maxEpochs=40, randomRuns=50, inputs=("P0", "S", "F"))
    backwards = [(time, rate) for (time, _), rate in zip(funding, rates[::-1])]  # same rates, wrong candles

    aligned = bt.medians(bt.runBacktest(rows, settings, funding=funding)["runs"])
    misaligned = bt.medians(bt.runBacktest(rows, settings, funding=backwards)["runs"])
    assert aligned["correlation"] > 0.2  # 0.45 would be a perfect forecast of the planted part
    assert aligned["netReturn"] > 0
    assert abs(misaligned["correlation"]) < 0.12  # the candles alone say nothing about it
