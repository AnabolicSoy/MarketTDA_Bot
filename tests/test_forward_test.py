import os
import runpy
import sys

import numpy as np
import pytest

import backtestModule as bt
import forwardTestModule as fwd
from test_backtest import UntrainedNetworks, candles, closes, networks_compiled_once  # the last one is a fixture that runs by itself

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
# If one of these fails, the code no longer runs that plan: run the forward test from the tag forward-test-plan instead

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


def test_the_networks_still_train_as_in_the_plan():
    samples = bt.buildSamples(candles(900, momentum=-0.8), "1h")
    networks = bt.SeedNetworks(28, bt.Settings(seeds=2, maxEpochs=3))  # few epochs, so rounding does not add up
    predicted = networks.fitPredict(samples.features[:800], samples.targets[:800], samples.features[800:])
    np.testing.assert_allclose(predicted[:, :4], [[-0.000300917, 0.000405004, 0.000381003, 0.00072984],
                                                  [-0.0023584, 0.000437916, 0.00152846, -0.00306901]], rtol=1e-3)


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
    result = fwd.tradePair(rows, UntrainedNetworks(28, fwd.SETTINGS))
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
    enough = 700 - 600  # first traded candle and candles of the training: the samples before it are the ones from here on
    assert fwd.forwardWindows([(None,) * 7 + (hour * HOUR_MS,) for hour in range(1400)], 1400 - enough)[0] == (0, 600, 900)
    with pytest.raises(ValueError, match="Only 599"):
        fwd.forwardWindows([(None,) * 7 + (hour * HOUR_MS,) for hour in range(1400)], 1400 - enough - 1)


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


def test_the_sharpe_of_the_portfolio_is_the_yearly_one(plan):
    rng = np.random.default_rng(0)
    result = fwd.portfolio([pair(rng.normal(0, 0.01, 300), rng.random(300) < 0.3) for _ in range(2)])["runs"][0]
    changes = np.diff(result["equity"]) / result["equity"][:-1]
    assert result["sharpe"] == pytest.approx(changes.mean() / changes.std(ddof=1) * np.sqrt(365 * 24))


def test_random_entries_of_the_portfolio_are_simultaneous_like_its_real_trades(plan):
    # The same pair twice is no diversification: drawn apart, its random entries would look safer than they are
    rng = np.random.default_rng(0)
    alone = pair(rng.normal(0, 0.01, 400), rng.random(400) < 0.3)
    once, twice = fwd.portfolio([alone])["runs"][0], fwd.portfolio([alone, alone])["runs"][0]
    np.testing.assert_allclose(twice["randomBand"], once["randomBand"])
    assert twice["randomPValue"] == once["randomPValue"]
    assert twice["skillPValue"] == once["skillPValue"]


def test_random_entries_hold_as_long_as_the_real_ones_but_at_other_times(plan):
    rng = np.random.default_rng(4)
    returns = rng.normal(0, 0.01, 400)
    lucky = returns > 0.01  # in the market only in the best hours, no other time does as well
    first, second = fwd.portfolio([pair(returns, lucky, lucky)])["runs"]
    assert first["randomPValue"] < 0.05
    low, high = np.array(first["randomBand"])[:, -1]
    assert low < high < first["equity"][-1]
    assert not np.array_equal(first["randomBand"], second["randomBand"])  # each seed draws its own


# ---- skill and verdict

def test_the_correlation_is_the_mean_of_the_pairs():
    rng = np.random.default_rng(1)
    predictions, returns = rng.normal(size=(2, 50)), rng.normal(size=(2, 50))
    expected = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(predictions, returns)])
    assert fwd.skill(predictions, returns)[0] == pytest.approx(expected)


def test_luck_is_the_chance_of_drawing_directions_that_fit_as_well():
    returns = np.tile([0.01, -0.01], 8)
    predictions = returns * np.repeat([-1, 1], [4, 12])  # wrong in 4 of the 16 hours
    # drawn at random, right minus wrong has a standard deviation of 4 and here it is 8: chance above 2 deviations
    assert fwd.skill([predictions], [returns]) == pytest.approx((0.5, 0.0227501), rel=1e-5)
    # wrong as often as that is not skill, luck nearly always does better
    assert fwd.skill([-predictions], [returns]) == pytest.approx((-0.5, 1 - 0.0227501), rel=1e-5)


def test_knowing_which_hours_are_volatile_is_not_skill():
    # The predictions are larger when the price moves more, but right about the direction only by chance
    rng = np.random.default_rng(2)
    pValues = []
    for _ in range(400):
        volatility = np.exp(rng.normal(0, 1, 500))
        moves = volatility * rng.normal(size=500)  # the two pairs move together
        predicted = volatility * rng.normal(size=500)
        pValues.append(fwd.skill([predicted, predicted], [moves, moves])[1])
    assert np.mean(np.array(pValues) < 0.05) < 0.08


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
    ({"skillPValue": np.nan}, "luck"),
    ({"netReturn": np.nan}, "no money"),
])
def test_a_signal_needs_skill_and_profit(change, reason):
    hasSignal, reasons = fwd.verdict([{"trades": 30, "skillPValue": 0.049, "netReturn": 0.01, **change}] * 3)
    assert hasSignal is (reason is None)
    assert len(reasons) == (reason is not None) and all(reason in text for text in reasons)


@pytest.mark.parametrize("key, values, expected", [
    ("trades", [0, 30, 31], True),
    ("trades", [29, 29, 500], False),
    ("skillPValue", [0.001, 0.049, 0.9], True),
    ("skillPValue", [0.001, 0.051, 0.06], False),
    ("netReturn", [-0.9, 0.01, 0.02], True),
    ("netReturn", [-0.02, -0.01, 9], False),
])
def test_the_seed_in_the_middle_decides_not_the_best_nor_the_mean(key, values, expected):
    runs = [{"trades": 30, "skillPValue": 0.049, "netReturn": 0.01, key: value} for value in values]
    assert fwd.verdict(runs)[0] is expected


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

    monkeypatch.setattr(bt.dsh, "GetBinance", lambda path, params, spot: {("/time", True): {"serverTime": state["now"]}}[path, spot])
    monkeypatch.setattr(bt.dsh, "FetchCandles", fetch)
    return state


def test_before_the_end_there_are_numbers_but_no_verdict(market, monkeypatch, capsys):
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    market["now"] = 1000 * HOUR_MS + 1234  # candle 1000 is still open
    fwd.main()
    out = capsys.readouterr().out
    # from the training of the first window, and some more, to the last closed candle
    assert {asked[1:] for asked in market["asked"]} == {("1h", True, (700 - 600 - fwd.SPARE_CANDLES) * HOUR_MS, 999 * HOUR_MS + 1234)}
    assert "300 of 800 candles" in out
    assert "Luck does as well" in out
    assert "Provisional" in out and "Verdict" not in out
    assert f"Run it again from {str(np.datetime64(fwd.END, 'ms'))[:10]} on" in out


def test_after_the_end_there_is_one_verdict_and_later_candles_do_not_count(market, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no chart from other tests
    market["now"] = 1650 * HOUR_MS
    fwd.main()
    out = capsys.readouterr().out
    assert [asked[0] for asked in market["asked"]] == ["XRPUSDT", "ADAUSDT", "BTCUSDT"]
    assert {asked[4] for asked in market["asked"]} == {1499 * HOUR_MS}
    assert "800 of 800 candles" in out
    assert out.count("Verdict") == 1 and "Verdict: signal worth pursuing" in out
    assert os.path.getsize("Img/forward_test.png") > 1000


def test_the_report_shows_the_numbers_of_each_pair_and_of_all_together(market, monkeypatch, capsys):
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    market["now"] = fwd.END  # the last candle has just closed
    shown, report = [], fwd.printReport
    monkeypatch.setattr(fwd, "printReport", lambda *given, **options: shown.append(given) or report(*given, **options))
    fwd.main()
    out = capsys.readouterr().out
    assert "800 of 800 candles" in out and "Verdict" in out
    rows = {line[:16].strip(): line[16:].split() for line in out.splitlines()}
    (results, judged), = shown
    for name, result in {**results, "Together": judged}.items():
        row = bt.medians(result["runs"])
        assert rows[name] == [f"{row['netReturn']:+.2%}", f"{row['maxDrawdown']:.2%}", f"{row['trades']:.0f}", f"{row['sharpe']:.2f}",
                              f"{row['randomPValue']:.1%}", f"{row['correlation']:+.3f}", f"{result['buyAndHold']['netReturn']:+.2%}"]


def test_the_luck_in_the_report_is_the_one_of_the_seed_in_the_middle(plan, capsys):
    returns = np.random.default_rng(0).normal(0, 0.01, 50)
    judged = fwd.portfolio([pair(returns, *[returns > 0] * 3)])
    for run_, luck in zip(judged["runs"], (0.012, 0.034, 0.9)):
        run_["skillPValue"] = luck
    fwd.printReport({symbol: judged for symbol in fwd.CANDIDATES}, judged, finished=False)
    assert "judged together 3.4% of the time" in capsys.readouterr().out


def test_the_chart_shows_the_pairs_that_are_judged_together(market, monkeypatch):
    market["now"] = 1000 * HOUR_MS
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    judged, charts, portfolio = [], [], fwd.portfolio
    monkeypatch.setattr(fwd, "portfolio", lambda results: judged.append(portfolio(results)) or judged[-1])
    monkeypatch.setattr(bt, "saveChart", lambda *given: charts.append(given))
    fwd.main()
    (shown, _, path, title), = charts
    assert shown is judged[0]
    assert path == "Img/forward_test.png" and title.startswith("XRP, ADA together")


def test_a_pair_that_stopped_trading_is_not_ignored(market):
    market["now"] = 1650 * HOUR_MS
    market["rows"]["ADAUSDT"] = market["rows"]["ADAUSDT"][:1200]
    with pytest.raises(SystemExit, match="ADAUSDT has no recent candles"):  # a sentence, without the traceback
        fwd.main()


@pytest.mark.parametrize("failing", ["GetBinance", "FetchCandles"])
def test_without_a_connection_the_reason_is_a_sentence(market, monkeypatch, failing):
    def fail(*_):
        raise bt.dsh.req.ConnectionError("no network")

    market["now"] = 1650 * HOUR_MS
    monkeypatch.setattr(bt.dsh, "RETRY_WAITS", [])
    monkeypatch.setattr(bt.dsh, failing, fail)
    with pytest.raises(SystemExit, match="The candles could not be downloaded: no network"):
        fwd.main()


@pytest.mark.parametrize("status", [403, 418, 451])
def test_a_refusal_of_binance_is_a_sentence_too(monkeypatch, status):
    """And not the whole trace: GetBinance has its own error for these codes."""
    refused = bt.dsh.req.Response()
    refused.status_code = status
    monkeypatch.setattr(bt.dsh.binanceSession, "get", lambda *_, **__: refused)
    with pytest.raises(SystemExit, match="The candles could not be downloaded: .+"):
        fwd.main()


@pytest.mark.parametrize("option, code", [("--help", 0), ("--other", 2)])
def test_options_do_not_start_the_test(monkeypatch, capsys, option, code):
    """Asking for help would otherwise show the provisional numbers."""
    def download(*_, **__):
        raise AssertionError("the test started")

    monkeypatch.setattr(bt.dsh.binanceSession, "get", download)
    monkeypatch.setattr(sys, "argv", ["forwardTestModule.py", option])
    with pytest.raises(SystemExit) as end:
        runpy.run_path(fwd.__file__, run_name="__main__")
    assert end.value.code == code
    assert "forward-test-plan" in capsys.readouterr().out or code == 2


def test_a_passing_failure_of_the_clock_is_tried_again(market, monkeypatch):
    market["now"] = 1000 * HOUR_MS
    answers = [bt.dsh.req.ConnectionError("cut"), {"serverTime": market["now"]}]

    def clock(*_):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(bt.dsh, "GetBinance", clock)
    monkeypatch.setattr(bt.dsh, "RETRY_WAITS", [0])
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    fwd.main()
    assert answers == []


def test_a_pair_may_be_without_candles_for_one_day(market):
    assert fwd.downloadCandles("ADAUSDT", 1699 * HOUR_MS + fwd.bt.DAY_MS)[-1][7] == 1699 * HOUR_MS
    with pytest.raises(ValueError, match="no recent candles"):
        fwd.downloadCandles("ADAUSDT", 1699 * HOUR_MS + fwd.bt.DAY_MS + 1)


def test_a_pair_without_any_candle_is_named(market):
    market["rows"]["ADAUSDT"] = []
    with pytest.raises(ValueError, match="ADAUSDT has no recent candles"):
        fwd.downloadCandles("ADAUSDT", 1499 * HOUR_MS)


def test_a_candle_missing_in_one_candidate_is_left_out_of_both(market):
    del market["rows"]["ADAUSDT"][900]
    times = [[row[7] // HOUR_MS for row in rows] for rows in fwd.downloadCandidates(1499 * HOUR_MS).values()]
    assert times[0] == times[1]
    assert 900 not in times[0] and {899, 901, 1499} <= set(times[0])


def test_a_pair_shown_for_comparison_can_not_stop_or_change_the_verdict(market, capsys):
    market["now"] = 1650 * HOUR_MS
    fwd.main()
    complete = capsys.readouterr().out
    market["rows"]["BTCUSDT"] = market["rows"]["BTCUSDT"][:1200]
    fwd.main()
    out = capsys.readouterr().out
    assert "BTCUSDT is left out of the comparison" in out
    judged = [[line for line in text.splitlines() if line.startswith(("Together", "Luck", "Verdict"))] for text in (complete, out)]
    assert len(judged[0]) == 3 and judged[0] == judged[1]


def test_a_connection_lost_after_the_candidates_does_not_stop_the_verdict(market, monkeypatch, capsys):
    market["now"] = 1650 * HOUR_MS
    monkeypatch.setattr(bt, "SeedNetworks", UntrainedNetworks)
    fetch = bt.dsh.FetchCandles

    def cut(*asked):
        if asked[-1] in fwd.CONTROLS:
            raise bt.dsh.req.ConnectionError("no network")
        return fetch(*asked)

    monkeypatch.setattr(bt.dsh, "FetchCandles", cut)
    fwd.main()
    out = capsys.readouterr().out
    assert "BTCUSDT is left out of the comparison: no network" in out
    assert out.count("Verdict") == 1


def test_candles_of_any_pair_can_be_downloaded(monkeypatch):
    asked = []
    monkeypatch.setattr(bt.dsh, "GetBinance", lambda path, params, spot: asked.append((path, params["symbol"], spot)) or [])
    bt.dsh.FetchCandles("1h", 0, 10, True)
    bt.dsh.FetchCandles("1h", 0, 10, True, "ADAUSDT")
    assert asked == [("/klines", "BTCUSDT", True), ("/klines", "ADAUSDT", True)]
