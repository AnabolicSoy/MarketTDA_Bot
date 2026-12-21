import os

import numpy as np
import pytest

import backtestModule as bt

HOUR_MS = 3_600_000


def candles(count, seed=0, momentum=0.0):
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
                     int(rng.integers(1000, 9000)), str(volume * rng.uniform(0.3, 0.7)), i * HOUR_MS])
        price = close
    return rows


def closes(rows):
    return np.array([float(row[3]) for row in rows])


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


def test_model_only_sees_data_from_before_the_test_block():
    index = np.arange(1200.0)
    windows = bt.walkForwardWindows(1200, 4, 8)
    seen = []

    def fitPredict(trainX, trainY, testX):
        seen.append(max(trainX.max(), trainY.max()) < testX.min())
        return testX[:, 0]

    predicted = bt.walkForwardPredict(bt.Samples(index.reshape(-1, 1), index), windows, fitPredict)
    np.testing.assert_array_equal(predicted, index[400:])
    assert seen == [True] * 8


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


def test_each_seed_stops_early_and_keeps_its_best_weights(networks, monkeypatch):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, 3)), rng.normal(size=300)  # noise: training longer only overfits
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


# ---- trading rule and costs

def test_buys_only_when_the_predicted_rise_pays_both_fees():
    positions = bt.positionsFromPredictions(np.array([0.00199, 0.00201, -0.05, 0.0]), fee=0.001)
    assert positions.tolist() == [False, True, False, False]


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


@pytest.mark.parametrize("momentum, expected", [(-0.8, True), (0.0, False)])
def test_finds_a_planted_signal_and_nothing_in_a_random_walk(momentum, expected):
    settings = bt.Settings(seeds=2, randomRuns=100)
    result = bt.runBacktest(candles(1500, 3, momentum), settings)
    assert bt.verdict(result["runs"], result["buyAndHold"])[0] is expected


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
