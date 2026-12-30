"""Tests the strategy of backtestModule on candles that no backtest had used when the test was fixed.

    python forwardTestModule.py

The backtests of December 2026 found a weak signal that was gone by the end of 2021, and that lasted
longest in XRP, ADA and DOGE. Only new candles can tell whether it is back, and only if nothing is
tuned on them: the plan below was fixed on 2026-12-23. Changing it after seeing results makes them
worthless. The plan is kept in the tag forward-test-plan: run it from there, the code may have moved on.

XRP, ADA and DOGE are judged together, as one portfolio, so there is a single verdict. It comes when
the period is over and is the same whenever it is asked for; until then the numbers are provisional.
The other pairs are only shown for comparison.

There is a signal if the predictions are better than luck and make money after fees, with at least 30
trades. Luck is a network that knows how much each hour moves but not the direction. Tried on past
half-years, one starting every week, this rule finds the signal in 37 of the 57 between June 2020 and
the end of 2021, which overlap, and in none of the 233 since. Without any skill it says yes about 1
time in 100. Beating buy and hold, which backtestModule asks for, is not required: with it none of
those 57 would pass.

A quiet market gives few trades. The answer is then no, because there was nothing to earn, and not
because the networks were proven wrong. As in backtestModule, slippage is not included.

The candles come from the public Binance endpoint and are not stored. Nothing here sends orders or
needs exchange keys.
"""

import argparse
import os
from math import erfc, sqrt

import numpy as np

import backtestModule as bt
import dataSourceHandler as dsh

HOUR_MS = dsh.INTERVAL_MS["1h"]


def utc(day):
    return int(np.datetime64(day, "ms").astype(np.int64))


# The plan
CANDIDATES = ("XRPUSDT", "ADAUSDT", "DOGEUSDT")
CONTROLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT")
START, END = utc("2026-12-22"), utc("2027-06-22")
TRAIN_CANDLES = 8000   # as in the backtest of 2025-2026
RETRAIN_EVERY = 2000
SETTINGS = bt.Settings(interval="1h", inputs=("P0", "S"), horizon=1, fee=0.001, seeds=11,
                       maxEpochs=100, patience=10, randomRuns=500)

SPARE_CANDLES = 240    # for the first values of the indicators and the hours when Binance was closed
CANDLES_PER_YEAR = 365 * 24


## Data ---------------------------------------------------------------------------------------

def downloadCandles(symbol, lastOpenTime):
    rows = dsh.FetchCandles("1h", START - (TRAIN_CANDLES + SPARE_CANDLES) * HOUR_MS, lastOpenTime, True, symbol)
    if not rows or lastOpenTime - rows[-1][7] > bt.DAY_MS:
        raise bt.CannotRun(f"{symbol} has no recent candles, the test can not go on as planned")
    return rows


def downloadCandidates(lastOpenTime):
    """Candles of the candidates, only the ones that all of them have: they are one portfolio."""
    rowsByPair = {symbol: downloadCandles(symbol, lastOpenTime) for symbol in CANDIDATES}
    common = set.intersection(*({row[7] for row in rows} for rows in rowsByPair.values()))
    return {symbol: [row for row in rows if row[7] in common] for symbol, rows in rowsByPair.items()}


## Test ---------------------------------------------------------------------------------------

def forwardWindows(rows, sampleCount):
    """(train start, test start, test end) of each window; together they trade every candle from START on."""
    firstTraded = int(np.searchsorted([row[7] for row in rows], START))
    firstTest = firstTraded - len(rows) + sampleCount  # the sample that earns the return of that candle
    if firstTest < TRAIN_CANDLES:
        raise ValueError(f"Only {firstTest} usable candles before the start, {TRAIN_CANDLES} are needed")
    return [(test - TRAIN_CANDLES, test, min(test + RETRAIN_EVERY, sampleCount))
            for test in range(firstTest, sampleCount, RETRAIN_EVERY)]


def newNetworks(rows):
    return bt.SeedNetworks(bt.buildSamples(rows, SETTINGS.interval, SETTINGS.inputs).features.shape[1], SETTINGS)


def tradePair(rows, networks):
    samples = bt.buildSamples(rows, SETTINGS.interval, SETTINGS.inputs)
    return bt.runWindows(rows, samples, forwardWindows(rows, len(samples.features)), SETTINGS, networks)


def skill(predictions, returns):
    """(correlation between them, mean of the pairs; how often luck does as well). One series per pair in each.

    Luck keeps the size of every prediction and return and draws the direction of each hour, the same for
    all pairs because they rise and fall together. Volatile hours would otherwise pass for skill: there
    both the predictions and the returns are larger.
    """
    def standard(values):
        return (values - values.mean()) / values.std() if np.ptp(values) != 0 else np.zeros(len(values))

    parts = np.mean([standard(x) * standard(y) for x, y in zip(predictions, returns)], axis=0)  # of each hour
    spread = sqrt((parts ** 2).sum())
    return parts.mean(), erfc(parts.sum() / spread / sqrt(2)) / 2 if spread != 0 else 1.0


def portfolio(results):
    """The same capital in each pair, never moved between them. One run per seed, as backtestModule gives them."""
    returns = [result["returns"] for result in results]

    def equityOf(positionsByPair):
        return np.mean([bt.equityCurve(positions, change, SETTINGS.fee)
                        for positions, change in zip(positionsByPair, returns)], axis=0)

    runs = []
    for seed, pairRuns in enumerate(zip(*(result["runs"] for result in results))):
        positions = [run["positions"] for run in pairRuns]
        rng = np.random.default_rng(seed)

        def randomEquity():  # all pairs move by the same time: they buy together, and so must the random entries
            shift = rng.integers(1, len(returns[0]))
            return equityOf([np.roll(held, shift) for held in positions])

        metrics = bt.equityMetrics(equityOf(positions), CANDLES_PER_YEAR)
        correlation, skillPValue = skill([run["predictions"] for run in pairRuns], returns)
        runs.append({
            **metrics,
            **bt.compareWithRandom(metrics["equity"], randomEquity, SETTINGS.randomRuns),
            "trades": sum(run["trades"] for run in pairRuns),
            "correlation": correlation,
            "skillPValue": skillPValue,
        })

    always = [np.ones(len(change), bool) for change in returns]
    return {"runs": runs, "buyAndHold": bt.equityMetrics(equityOf(always), CANDLES_PER_YEAR),
            "dates": results[0]["dates"]}


def verdict(runs):
    """(is there a signal worth pursuing, reasons against it), judged by the medians of the seeds."""
    netReturn, trades, pValue = (np.median([run[key] for run in runs])
                                 for key in ("netReturn", "trades", "skillPValue"))
    reasons = []  # a value that is not a number fails too
    if not trades >= bt.MIN_TRADES:
        reasons.append(f"{trades:.0f} trades are too few to judge")
    if not pValue < 0.05:
        reasons.append("its predictions are no better than luck")
    if not netReturn > 0:
        reasons.append("it makes no money after fees")
    return not reasons, reasons


## Report -------------------------------------------------------------------------------------

def day(time):
    return str(np.datetime64(time, "ms"))[:10]


def printReport(results, judged, finished):
    traded, planned = len(judged["dates"]) - 1, (END - START) // HOUR_MS
    print(f"\n=== Forward test {SETTINGS.interval}, inputs {'+'.join(SETTINGS.inputs)}, fee {SETTINGS.fee:.2%} per side, "
          f"median of {SETTINGS.seeds} seeds ===")
    print(f"{day(START)} to {day(END)}, {traded} of {planned} candles\n")
    print(f"{'':16}{'Net return':>12}{'Max drawdown':>14}{'Trades':>8}{'Sharpe':>8}{'Random >= net':>15}"
          f"{'Correlation':>13}{'Buy and hold':>14}")

    def printRow(name, result):
        row = bt.medians(result["runs"])
        print(f"{name:16}{row['netReturn']:>+12.2%}{row['maxDrawdown']:>14.2%}{row['trades']:>8.0f}{row['sharpe']:>8.2f}"
              f"{row['randomPValue']:>15.1%}{row['correlation']:>+13.3f}{result['buyAndHold']['netReturn']:>+14.2%}")

    for symbol in CANDIDATES:
        printRow(symbol, results[symbol])
    printRow("Together", judged)
    print("For comparison, not judged:")
    for symbol in CONTROLS:
        if symbol in results:
            printRow(symbol, results[symbol])

    luck = np.median([run["skillPValue"] for run in judged["runs"]])
    print(f"\nLuck does as well as the predictions judged together {luck:.1%} of the time, "
          "a signal needs less than 5%")
    if not finished:
        print(f"Provisional, it says nothing yet. Run it again from {day(END)} on, without changing the plan")
        return
    hasSignal, reasons = verdict(judged["runs"])
    print("Verdict: " + ("signal worth pursuing" if hasSignal else "no usable signal, " + "; ".join(reasons)))


def main():
    try:
        now = dsh.GetBinancePatiently("/time", None, True, lambda: None)["serverTime"]
        lastOpenTime = min(now, END) - HOUR_MS  # closed candles only, and none after the period
        rowsByPair = downloadCandidates(lastOpenTime)
        networks = newNetworks(rowsByPair[CANDIDATES[0]])
    except dsh.req.RequestException as error:
        raise SystemExit(f"The candles could not be downloaded: {error}")
    except bt.CannotRun as error:
        raise SystemExit(str(error))
    results = {}
    for symbol, rows in rowsByPair.items():
        print(f"{symbol}: training and trading")
        results[symbol] = tradePair(rows, networks)
    for symbol in CONTROLS:
        try:
            print(f"{symbol}: training and trading")
            results[symbol] = tradePair(downloadCandles(symbol, lastOpenTime), networks)
        except Exception as error:  # whatever it is, a pair that is not judged must not stop the verdict
            print(f"{symbol} is left out of the comparison: {error}")
    judged = portfolio([results[symbol] for symbol in CANDIDATES])
    printReport(results, judged, finished=now >= END)

    os.makedirs("Img", exist_ok=True)
    path = "Img/forward_test.png"
    names = ", ".join(symbol.removesuffix("USDT") for symbol in CANDIDATES)
    bt.saveChart(judged, SETTINGS, path, f"{names} together, {SETTINGS.interval}: return since {day(START)}, "
                                         f"after {SETTINGS.fee:.2%} fee per side")
    print(f"Chart: {path}")


if __name__ == "__main__":
    # there are no options, but asking for help must not show the provisional numbers
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
