import os

import numpy as np
import pytest

import backtestModule as bt
import forwardTestModule as fwd
from test_backtest import candles, closes

HOUR_MS = 3_600_000


@pytest.fixture
def plan(monkeypatch):
    """The same test with less of everything, to run in seconds. Candle i of candles() opens at hour i."""
    monkeypatch.setattr(fwd, "CANDIDATES", ("XRPUSDT", "ADAUSDT"))
    monkeypatch.setattr(fwd, "CONTROLS", ("BTCUSDT",))
    monkeypatch.setattr(fwd, "START", 700 * HOUR_MS)
    monkeypatch.setattr(fwd, "END", 1500 * HOUR_MS)
    monkeypatch.setattr(fwd, "TRAIN_CANDLES", 600)
    monkeypatch.setattr(fwd, "RETRAIN_EVERY", 300)
    monkeypatch.setattr(fwd, "SETTINGS", bt.Settings(seeds=2, randomRuns=50))


def run(positions, predictions=None):
    positions = np.array(positions, bool)
    return {"positions": positions, "trades": bt.tradeEdges(positions)[0].sum(),
            "predictions": positions * 0.01 if predictions is None else predictions}


def pair(returns, *positionsBySeed):
    """What tradePair gives, as far as the portfolio needs it."""
    return {"returns": np.array(returns), "runs": [run(positions) for positions in positionsBySeed],
            "dates": np.arange(len(returns) + 1)}


# ---- the plan, fixed on 2026-12-23
# If one of these two fails, the code no longer runs that plan: run the forward test from commit 478b289 instead

def test_the_plan_is_the_one_that_was_fixed():
    assert fwd.CANDIDATES == ("XRPUSDT", "ADAUSDT", "DOGEUSDT")
    assert [str(np.datetime64(time, "ms")) for time in (fwd.START, fwd.END)] == ["2026-12-22T00:00:00.000", "2027-06-22T00:00:00.000"]
    assert (fwd.TRAIN_CANDLES, fwd.RETRAIN_EVERY) == (8000, 2000)
    assert fwd.SETTINGS == bt.Settings(interval="1h", inputs=("P0", "S"), horizon=1, fee=0.001, seeds=11,
                                       maxEpochs=100, patience=10, randomRuns=500)
    assert (bt.HIDDEN_LAYERS, bt.LEARNING_RATE, bt.BATCH_SIZE, bt.MIN_TRADES) == ([10, 10, 10, 10], 0.001, 32, 30)


def test_the_networks_still_get_the_inputs_of_the_plan():
    features = bt.buildSamples(candles(400), "1h", ("P0", "S")).features
    assert features.shape == (391, 28)  # 14 columns of the decision candle and the same 14 of the previous one
    np.testing.assert_allclose(features[:, :14].mean(axis=0), [
        101.018074, 100.012511, 100.497764, 99.4966472, 136.465081,
        101.007832, 1.24313183, 1.00210629, 99.9900831, 141.176358,
        0.999994146, 2.69350571, 3.0814172, 3.22176306], rtol=1e-7)


# ---- one pair

def test_every_candle_from_the_start_is_traded_by_networks_that_only_saw_earlier_ones(plan):
    rows = candles(1400)
    count = len(bt.buildSamples(rows, "1h").features)
    windows = fwd.forwardWindows(rows, count)
    traded = [len(rows) - count + sample for _, first, end in windows for sample in range(first, end)]
    assert traded == list(range(700, 1400))  # sample k earns the return of candle len(rows) - count + k
    assert [(first - trainStart, end - first) for trainStart, first, end in windows] == [(600, 300), (600, 300), (600, 100)]


def test_the_equity_starts_at_the_close_before_the_first_traded_candle(plan):
    rows = candles(900)
    result = fwd.tradePair(rows, fwd.newNetworks(rows))
    assert result["dates"][0] == np.datetime64(fwd.START, "ms")
    assert result["dates"][-1] == np.datetime64(900 * HOUR_MS, "ms")
    close = closes(rows)
    assert result["buyAndHold"]["netReturn"] == pytest.approx(close[-1] / close[699] * 0.999 ** 2 - 1)


def test_candles_that_arrive_later_do_not_change_earlier_trades(plan):
    rows = candles(1400, momentum=-0.8)
    networks = fwd.newNetworks(rows)
    early, late = fwd.tradePair(rows[:1100], networks), fwd.tradePair(rows, networks)
    for before, after in zip(early["runs"], late["runs"]):
        assert len(before["positions"]) == 400 and before["trades"] > 10
        np.testing.assert_array_equal(after["positions"][:400], before["positions"])


def test_too_little_history_before_the_start_is_rejected(plan):
    with pytest.raises(ValueError, match="before the start"):
        fwd.tradePair(candles(1400)[150:], None)


# ---- portfolio

def test_the_portfolio_splits_the_capital_between_the_pairs(plan):
    first = pair([0.10, 0.20, 0.0], [True, False, False], [False, False, False])
    second = pair([0.0, 0.50, -0.10], [False, True, False], [True, True, True])
    result = fwd.portfolio([first, second])
    kept = 0.999 ** 2  # what is left after both fees
    one, other = result["runs"]
    np.testing.assert_allclose(one["equity"], [1, (1.1 * kept + 1) / 2, (1.1 * kept + 1.5 * kept) / 2,
                                               (1.1 * kept + 1.5 * kept) / 2])
    assert (one["trades"], other["trades"]) == (2, 1)
    assert other["netReturn"] == pytest.approx((1 + 1.5 * 0.9 * kept) / 2 - 1)
    assert result["buyAndHold"]["netReturn"] == pytest.approx((1.1 * 1.2 + 1.5 * 0.9) * kept / 2 - 1)


def test_random_entries_of_the_portfolio_are_simultaneous_like_its_real_trades(plan):
    # The same pair twice is no diversification: drawn apart, its random entries would look safer than they are
    rng = np.random.default_rng(0)
    alone = pair(rng.normal(0, 0.01, 400), rng.random(400) < 0.3)
    once, twice = fwd.portfolio([alone])["runs"][0], fwd.portfolio([alone, alone])["runs"][0]
    np.testing.assert_allclose(twice["randomBand"], once["randomBand"])
    assert twice["randomPValue"] == once["randomPValue"]
    assert twice["skillPValue"] == once["skillPValue"]


# ---- skill and verdict

def test_predictions_are_compared_with_themselves_moved_to_every_other_moment():
    rng = np.random.default_rng(1)
    predicted, returns = rng.normal(size=50), rng.normal(size=50)
    expected = [np.corrcoef(np.roll(predicted, shift), returns)[0, 1] for shift in range(50)]
    np.testing.assert_allclose(fwd.shiftedCorrelations(predicted, returns), expected)


def test_a_network_that_always_says_the_same_has_no_skill(plan):
    silent = {**pair(np.random.default_rng(0).normal(0, 0.01, 50)), "runs": [run(np.ones(50), np.full(50, 0.003))]}
    result = fwd.portfolio([silent])["runs"][0]
    assert (result["correlation"], result["skillPValue"]) == (0, 1)


@pytest.mark.parametrize("skill, expected", [(0.3, True), (0.0, False)])
def test_skill_is_told_from_luck(plan, skill, expected):
    rng = np.random.default_rng(3)
    results = []
    for _ in range(2):
        returns = rng.normal(0, 0.01, 1000)
        predictions = skill * returns + rng.normal(0, 0.01, 1000)
        results.append({**pair(returns), "runs": [run(predictions > 0.01, predictions)]})
    result = fwd.portfolio(results)["runs"][0]
    assert result["correlation"] == pytest.approx(skill, abs=0.05)
    assert (result["skillPValue"] < 0.01) == expected


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"trades": 29}, "trades"),
    ({"skillPValue": 0.05}, "luck"),
    ({"netReturn": 0.0}, "no money"),
])
def test_a_signal_needs_skill_and_profit(change, reason):
    hasSignal, reasons = fwd.verdict([{"trades": 30, "skillPValue": 0.049, "netReturn": 0.01, **change}] * 3)
    assert hasSignal is (reason is None)
    assert len(reasons) == (reason is not None) and all(reason in text for text in reasons)


# ---- the command

@pytest.fixture
def market(plan, monkeypatch):
    """Every pair, seen from the time in market["now"]. Only the candidates have something to be found."""
    rows = {symbol: candles(1700, seed, momentum=-0.8 if symbol in fwd.CANDIDATES else 0.0)
            for seed, symbol in enumerate(fwd.CANDIDATES + fwd.CONTROLS)}
    state = {"rows": rows, "asked": []}

    def fetch(interval, startTime, endTime, spot, symbol):
        state["asked"].append((symbol, interval, spot, startTime, endTime))
        return [row for row in rows[symbol] if startTime <= row[7] <= endTime]

    monkeypatch.setattr(bt.dsh, "GetBinance", lambda path, params, spot: {"serverTime": state["now"]})
    monkeypatch.setattr(bt.dsh, "FetchCandles", fetch)
    return state


def test_before_the_end_there_are_numbers_but_no_verdict(market, capsys):
    market["now"] = 1000 * HOUR_MS + 1234  # candle 1000 is still open
    fwd.main()
    out = capsys.readouterr().out
    assert {(interval, spot, last) for _, interval, spot, _, last in market["asked"]} == {("1h", True, 999 * HOUR_MS + 1234)}
    assert "300 of 800 candles" in out
    assert "Luck does as well" in out
    assert "Provisional" in out and "Verdict" not in out
    assert str(np.datetime64(fwd.END, "ms"))[:10] in out


def test_after_the_end_there_is_one_verdict_and_later_candles_do_not_count(market, capsys):
    market["now"] = 1650 * HOUR_MS
    fwd.main()
    out = capsys.readouterr().out
    assert [asked[0] for asked in market["asked"]] == ["XRPUSDT", "ADAUSDT", "BTCUSDT"]
    assert {asked[4] for asked in market["asked"]} == {1499 * HOUR_MS}
    assert "800 of 800 candles" in out
    assert out.count("Verdict") == 1 and "Verdict: signal worth pursuing" in out
    assert os.path.getsize("Img/forward_test.png") > 1000


def test_a_pair_that_stopped_trading_is_not_ignored(market):
    market["now"] = 1650 * HOUR_MS
    market["rows"]["ADAUSDT"] = market["rows"]["ADAUSDT"][:1200]
    with pytest.raises(ValueError, match="ADAUSDT"):
        fwd.main()


def test_a_candle_missing_in_one_pair_is_left_out_of_all(market):
    del market["rows"]["ADAUSDT"][900]
    downloaded = fwd.downloadCandles(1499 * HOUR_MS)
    times = [[row[7] // HOUR_MS for row in rows] for rows in downloaded.values()]
    assert times[0] == times[1] == times[2]
    assert 900 not in times[0] and {899, 901, 1499} <= set(times[0])


def test_candles_of_any_pair_can_be_downloaded(monkeypatch):
    asked = []
    monkeypatch.setattr(bt.dsh, "GetBinance", lambda path, params, spot: asked.append((path, params["symbol"], spot)) or [])
    bt.dsh.FetchCandles("1h", 0, 10, True)
    bt.dsh.FetchCandles("1h", 0, 10, True, "ADAUSDT")
    assert asked == [("/klines", "BTCUSDT", True), ("/klines", "ADAUSDT", True)]
