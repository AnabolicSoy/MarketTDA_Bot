"""Checks whether the neural network predictions would have made money, on stored candles.

    python backtestModule.py --interval 1h --fee 0.001 --seeds 11
    python backtestModule.py --interval 1h --inputs P0,S,B,W1,W2 --horizon 24
    python backtestModule.py --interval 1h --inputs P0,S,F

The samples are cut into equal blocks, in time order. The network trains on 4 blocks, trades the
next one, moves one block forward and starts again, so it is never evaluated on data it was
trained with. Trades are filled at the close of the candle where the decision is made, without
slippage: raise the fee to account for it.

The inputs are data types of NeuralNetModule, computed from the raw candles: P0, P1, S, O and the
topology distances B, W1, W2. The clusters (C) are not supported, they would have to be fitted
inside each window. With a horizon the network predicts the return over that many candles, and a
buy is held for that long before deciding again.

F is one more input, not a data type of NeuralNetModule: the funding rate of the BTCUSDT
perpetual future, the latest one settled before the candle closed and its means over the last day
and week. It is downloaded from a public Binance endpoint; the trading is still spot.

Nothing here sends orders or needs exchange keys.
"""

import argparse
import contextlib
import io
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

import TopologyModule as tpm
import dataProcessingModule as dpm
import dataSourceHandler as dsh

CANDLES_PER_DAY = {"1d": 1, "1h": 24, "15m": 96}
DAY_MS = 24 * 60 * 60 * 1000

INDICATORS = {
    "1d": dpm.ZeroOrderIndicators_1d,
    "1h": dpm.ZeroOrderIndicators_1h,
    "15m": dpm.ZeroOrderIndicators_15m,
}

# Input data types, named as in NeuralNetModule
TOPOLOGY_METRICS = {"B": 0, "W1": 1, "W2": 2}  # position of each one in the rows of computePeriodDistances
INPUT_TYPES = ("P0", "P1", "S", "O", *TOPOLOGY_METRICS, "F")
FUNDING_SPANS = (1, 3, 21)  # settlements: the latest, a day and a week, there is one every 8 hours
FUNDING_LEAD = 8 * DAY_MS   # downloaded from before the first candle, for its weekly mean
# DHL, DOC, DHO, DLC, DV, DTMR, DP, DTC: what both period intervals have, one point of a topology cloud
SHARED_COLUMNS = {"15m": [0, 1, 2, 3, 4, 5, 6, 7], "1h": [0, 1, 2, 3, 4, 6, 8, 9]}

# Network described in NN/test/metaData.txt, reduced to the output that matters here: the price
HIDDEN_LAYERS = [10, 10, 10, 10]
LEARNING_RATE = 0.001
BATCH_SIZE = 32

MIN_BLOCK = 50    # candles
MIN_TRADES = 30   # below this, a good result is indistinguishable from luck


class CannotRun(ValueError):
    """The candles or the settings do not allow a backtest, the message says why."""


@dataclass
class Settings:
    interval: str = "1h"
    inputs: tuple = ("P0", "S")
    horizon: int = 1        # candles ahead that the network predicts
    fee: float = 0.001      # paid on each side, as a fraction of the traded value
    seeds: int = 11         # odd, so that the median result belongs to one of them
    trainBlocks: int = 4
    testBlocks: int = 8
    maxEpochs: int = 100
    patience: int = 10      # epochs without improvement before the training stops
    randomRuns: int = 500


@dataclass
class Samples:
    features: np.ndarray      # inputs of the decision candle, followed by those of the previous one
    targets: np.ndarray       # return over the next `horizon` candles, what the network learns
    nextReturns: np.ndarray   # return of the next candle, what a position earns


## Data ---------------------------------------------------------------------------------------

def zeroOrderIndicators(rows, interval):
    with np.errstate(divide="ignore", invalid="ignore"), contextlib.redirect_stdout(io.StringIO()):
        return INDICATORS[interval](rows)


def topologyTables(rows, interval, metrics, periodRows):
    """Distances of the newest day and week already closed when each candle closes.

    Columns: day H0, day H1, week H0, week H1, as in NeuralNetModule.LoadTopologyTable.
    """
    if periodRows is None:
        raise ValueError("Topology inputs need the 15m and 1h candles")

    closeTimes = [row[7] + DAY_MS // CANDLES_PER_DAY[interval] for row in rows]
    parts = {metric: [] for metric in metrics}
    for periodInterval, candleMs, periodMs in tpm.PERIODS.values():
        candles = periodRows[periodInterval]
        points = np.column_stack(zeroOrderIndicators(candles, periodInterval))[:, SHARED_COLUMNS[periodInterval]]
        distances = {row[1]: row for row in                  # keyed by the end of the period
                     tpm.computePeriodDistances([candle[7] for candle in candles], points, candleMs, periodMs)}
        newest = np.array([distances.get(tpm.periodStart(time, periodMs), [np.nan] * 8) for time in closeTimes], float)
        for metric in metrics:
            position = TOPOLOGY_METRICS[metric]
            parts[metric].append(newest[:, [2 + position, 5 + position]])  # H0, H1
    return {metric: np.hstack(tables) for metric, tables in parts.items()}


def fetchFundingRates(startTime, endTime):
    """(time, rate) of each funding settlement of the BTCUSDT perpetual future, oldest first."""
    rates = []
    while startTime <= endTime:
        page = dsh.GetBinancePatiently("/fundingRate", {"symbol": "BTCUSDT", "startTime": startTime, "endTime": endTime,
                                                        "limit": dsh.PAGE_LIMIT}, False, lambda: None)  # public futures data
        rates += [(record["fundingTime"], float(record["fundingRate"])) for record in page]
        if len(page) < dsh.PAGE_LIMIT:
            break
        startTime = page[-1]["fundingTime"] + 1  # both bounds are inclusive
    return rates


def fundingTable(rows, interval, funding):
    """One row per candle: the mean of the last FUNDING_SPANS rates settled before it closed."""
    if not funding:
        raise ValueError("The F input needs the funding rates")
    times = np.array([time for time, _ in funding], np.int64)
    closeTimes = np.array([row[7] for row in rows], np.int64) + DAY_MS // CANDLES_PER_DAY[interval]
    if closeTimes[-1] - times[-1] > DAY_MS:
        raise CannotRun("The funding rates end before the candles do")

    sums = np.concatenate([[0], np.cumsum([rate for _, rate in funding])])
    known = np.searchsorted(times, closeTimes)  # number of settlements before each close
    return np.column_stack([np.where(known >= span, (sums[known] - sums[np.maximum(known - span, 0)]) / span, np.nan)
                            for span in FUNDING_SPANS])


def inputTable(rows, interval, inputs, periodRows=None, funding=None):
    """One row per candle with the columns of every input, the data types as NeuralNetModule feeds them."""
    unknown = [name for name in inputs if name not in INPUT_TYPES]
    if unknown:
        raise ValueError(f"Inputs not available: {', '.join(unknown)}")

    topology = [name for name in inputs if name in TOPOLOGY_METRICS]
    tables = topologyTables(rows, interval, topology, periodRows) if topology else {}
    if "F" in inputs:
        tables["F"] = fundingTable(rows, interval, funding)

    zeroOrder = zeroOrderIndicators(rows, interval)
    with np.errstate(divide="ignore", invalid="ignore"), contextlib.redirect_stdout(io.StringIO()):
        tables["P0"] = np.column_stack(zeroOrder)
        tables["S"] = np.column_stack(dpm.secondOrderDelta(rows))
        if "P1" in inputs or "O" in inputs:
            firstOrder = dpm.FirstOrderIndicators(rows, *zeroOrder[:5])
            tables["P1"] = np.column_stack(firstOrder)
        if "O" in inputs:
            states = dpm.operatorAnalysis(tables["P0"], *firstOrder[:2], interval)
            tables["O"] = np.array([[state[0][0] for state in column] for column in states], float).T

    return np.hstack([tables[name] for name in inputs])


def buildSamples(rows, interval, inputs=Settings.inputs, periodRows=None, horizon=1, funding=None):
    if horizon < 1:
        raise CannotRun(f"The horizon must be at least 1 candle, not {horizon}")
    table = inputTable(rows, interval, inputs, periodRows, funding)

    # Starts once every column has had a value. secondOrderDelta needs three candles.
    hasValue = np.isfinite(table)
    start = max(2, int(hasValue.argmax(axis=0).max()))
    count = len(rows) - start - 1 - horizon
    if not hasValue.any(axis=0).all() or count <= 0:
        raise CannotRun(f"Not enough data: {len(rows)} candles do not give a value to every input")

    close = np.array([float(row[3]) for row in rows])
    features = np.hstack([table[start + 1:], table[start:-1]])[:count]
    targets = close[start + 1 + horizon:] / close[start + 1:-horizon] - 1
    nextReturns = close[start + 2:][:count] / close[start + 1:][:count] - 1
    return Samples(features, targets, nextReturns)


## Walk-forward -------------------------------------------------------------------------------

def walkForwardWindows(sampleCount, trainBlocks, testBlocks):
    """(train start, test start, test end) of each window; together they test every block once."""
    block = sampleCount // (trainBlocks + testBlocks)
    if block < MIN_BLOCK:
        raise CannotRun(f"Not enough data: {sampleCount} usable candles, "
                        f"at least {MIN_BLOCK * (trainBlocks + testBlocks)} are needed")

    firstTest = sampleCount - testBlocks * block
    return [(start - trainBlocks * block, start, start + block)
            for start in range(firstTest, sampleCount, block)]


def walkForwardPredict(samples, windows, fitPredict, horizon=1):
    """Predicted returns for all the test blocks, in time order along the last axis.

    With a horizon, the last training samples before a test block are left out: their targets use
    candles that had not closed at the first decision.
    """
    longest = windows[0][1] - windows[0][0] - MIN_BLOCK + 1  # leaves MIN_BLOCK samples to train with
    if not 1 <= horizon <= longest:
        raise CannotRun(f"The horizon must be between 1 and {longest} candles, not {horizon}")

    return np.concatenate([
        fitPredict(samples.features[trainStart:testStart - horizon + 1],
                   samples.targets[trainStart:testStart - horizon + 1],
                   samples.features[testStart:testEnd])
        for trainStart, testStart, testEnd in windows], axis=-1)


class SeedNetworks:
    """One network per seed, trained from scratch on every call.

    They share nothing but the training step: going side by side in one model is only faster.
    The first axis of every weight is the seed. TensorFlow takes seconds to load, so only this class does it.
    """

    def __init__(self, inputSize, settings):
        try:
            import keras
        except ModuleNotFoundError as error:  # keras, or tensorflow when only that one is missing
            raise CannotRun(f"{error.name} is not installed, install the packages of requirements.txt first, "
                            "the README says how") from error
        except ImportError as error:  # tensorflow needs files that no package brings
            raise CannotRun("tensorflow does not start, on Windows install the Microsoft Visual C++ Redistributable (x64): "
                            f"{error}") from error
        import tensorflow as tf

        def dense(size, activation=None):
            return keras.layers.EinsumDense("bsi,sio->bso", (settings.seeds, size), bias_axes="so",
                                            activation=activation)

        self.settings = settings
        self.model = keras.Sequential(
            [keras.Input((settings.seeds, inputSize))]
            + [dense(size, "relu") for size in HIDDEN_LAYERS]
            + [dense(1)])
        self.optimizer = keras.optimizers.Adam(LEARNING_RATE)
        self.optimizer.build(self.model.trainable_variables)
        self.optimizerStart = [variable.numpy() for variable in self.optimizer.variables]
        self._losses = tf.function(self._losses, jit_compile=True)
        self._trainEpoch = tf.function(self._trainEpoch, jit_compile=True)

    def fitPredict(self, trainX, trainY, testX):
        """Predictions for testX, one row per seed."""
        import tensorflow as tf

        seeds, patience = self.settings.seeds, self.settings.patience

        # The newest part of the training data decides when to stop
        fitCount = int(len(trainX) * 0.8)
        fit = trainX[:fitCount]
        finite = np.isfinite(fit)
        valueCount = np.maximum(finite.sum(axis=0), 1)
        meanX = np.where(finite, fit, 0).sum(axis=0) / valueCount
        stdX = np.sqrt(np.where(finite, (fit - meanX) ** 2, 0).sum(axis=0) / valueCount)
        meanY, stdY = trainY[:fitCount].mean(), trainY[:fitCount].std()
        stdX[stdX == 0] = 1

        def scale(x):  # a missing value counts as the average; clipped, or a volume spike dominates
            return tf.constant(np.where(np.isfinite(x), np.clip((x - meanX) / stdX, -5, 5), 0), tf.float32)

        fitX, checkX = scale(trainX[:fitCount]), scale(trainX[fitCount:])
        scaledY = tf.constant((trainY - meanY) / stdY, tf.float32)
        fitY, checkY = scaledY[:fitCount], scaledY[fitCount:]

        rngs = [np.random.default_rng(seed) for seed in range(seeds)]
        self._restart(rngs)
        bestWeights = [np.array(weight) for weight in self.model.get_weights()]
        bestLoss = np.full(seeds, np.inf)
        waited = np.zeros(seeds, int)

        for _ in range(self.settings.maxEpochs):
            order = np.stack([rng.permutation(fitCount)[:fitCount // BATCH_SIZE * BATCH_SIZE] for rng in rngs], axis=1)
            self._trainEpoch(fitX, fitY, tf.constant(order.reshape(-1, BATCH_SIZE, seeds), tf.int32))

            loss = np.array(self._losses(checkX, checkY))
            improved = (waited < patience) & (loss < bestLoss)
            bestLoss[improved] = loss[improved]
            for best, weight in zip(bestWeights, self.model.get_weights()):
                best[improved] = weight[improved]
            waited = np.where(improved, 0, waited + 1)
            if (waited >= patience).all():
                break

        self.model.set_weights(bestWeights)
        return self._predict(scale(testX)).numpy().T.astype(float) * stdY + meanY

    def _restart(self, rngs):
        weights = []
        for weight in self.model.get_weights():
            shape = weight.shape[1:]
            limit = np.sqrt(6 / sum(shape)) if len(shape) == 2 else 0  # Glorot, zero biases
            weights.append(np.stack([rng.uniform(-limit, limit, shape) for rng in rngs]))
        self.model.set_weights(weights)
        for variable, start in zip(self.optimizer.variables, self.optimizerStart):
            variable.assign(start)

    def _predict(self, x):
        import tensorflow as tf

        return self.model(tf.repeat(x[:, None], self.settings.seeds, axis=1))[..., 0]

    def _losses(self, x, y):
        import tensorflow as tf

        return tf.reduce_mean(tf.square(self._predict(x) - y[:, None]), axis=0)

    def _trainEpoch(self, x, y, batches):
        import tensorflow as tf

        weights = self.model.trainable_variables
        for batch in batches:
            with tf.GradientTape() as tape:
                errors = self.model(tf.gather(x, batch))[..., 0] - tf.gather(y, batch)
                loss = tf.reduce_sum(tf.reduce_mean(tf.square(errors), axis=0))  # the sum keeps the seeds independent
            self.optimizer.apply_gradients(zip(tape.gradient(loss, weights), weights))


## Trading ------------------------------------------------------------------------------------

def breakEvenReturn(fee):
    return 1 / (1 - fee) ** 2 - 1


def positionsFromPredictions(predictedReturns, fee, horizon=1):
    """True on the candles the position is held: a buy needs a predicted rise that pays for both fees.

    It is then held for the whole horizon of that prediction before deciding again, otherwise a full
    round trip would be paid for one candle of the rise. Out of the market, every candle decides.
    """
    buys = predictedReturns > breakEvenReturn(fee)
    positions = np.zeros(len(buys), bool)
    candle = 0
    while candle < len(buys):
        if buys[candle]:
            positions[candle:candle + horizon] = True
            candle += horizon
        else:
            candle += 1
    return positions


def tradeEdges(positions):
    """First and last candle of each trade, as two masks."""
    padded = np.concatenate([[False], positions, [False]])
    return positions & ~padded[:-2], positions & ~padded[2:]


def equityCurve(positions, returns, fee):
    """Value of 1 invested at the start, after each candle. An open trade is sold at the end."""
    buys, sells = tradeEdges(positions)
    growth = np.where(positions, 1 + returns, 1.0)
    growth[buys] *= 1 - fee
    growth[sells] *= 1 - fee
    return np.concatenate([[1.0], np.cumprod(growth)])


def equityMetrics(equity, candlesPerYear):
    changes = equity[1:] / equity[:-1] - 1
    deviation = changes.std(ddof=1)
    return {
        "equity": equity,
        "netReturn": equity[-1] - 1,
        "maxDrawdown": (1 - equity / np.maximum.accumulate(equity)).max(),
        "sharpe": changes.mean() / deviation * np.sqrt(candlesPerYear) if deviation > 0 else np.nan,
    }


def computeMetrics(positions, returns, fee, candlesPerYear):
    return {**equityMetrics(equityCurve(positions, returns, fee), candlesPerYear),
            "trades": int(tradeEdges(positions)[0].sum())}


def randomPositions(positions, rng):
    """The same trades, with the same lengths, entered at random moments."""
    buys, sells = tradeEdges(positions)
    lengths = rng.permutation(np.flatnonzero(sells) - np.flatnonzero(buys) + 1)
    flat = len(positions) - lengths.sum()

    # Each trade goes to a different gap between flat candles, so that two never merge into one
    gaps = np.sort(rng.choice(flat + 1, len(lengths), replace=False))
    runs = np.zeros(2 * len(lengths) + 1, int)
    runs[0::2] = np.diff(gaps, prepend=0, append=flat)
    runs[1::2] = lengths
    return np.repeat(np.arange(len(runs)) % 2 == 1, runs)


def compareWithRandom(equity, randomEquity, randomRuns):
    """randomEquity() gives the equity curve of another random strategy every time."""
    bandAt = np.linspace(0, len(equity) - 1, 500, dtype=int)  # enough points to draw the band
    curves = np.array([randomEquity()[bandAt] for _ in range(randomRuns)])
    final = curves[:, -1]
    asGood = np.sum(final >= equity[-1] * (1 - 1e-12))  # ties count, despite rounding
    return {
        "randomReturn": np.median(final) - 1,
        "randomPValue": (1 + asGood) / (1 + randomRuns),
        "randomBand": np.percentile(curves, [5, 95], axis=0),
        "bandAt": bandAt,
    }


def correlation(predicted, targets):
    if np.ptp(predicted) == 0 or np.ptp(targets) == 0:  # a constant has none
        return np.nan
    return np.corrcoef(predicted, targets)[0, 1]


def correlationNoise(predicted, targets, horizon):
    """Twice the standard error of the correlation of unrelated series: 2 / sqrt(n), corrected for two things.

    Volatile hours make both the predictions and the returns larger, and targets over several candles overlap.
    """
    if np.ptp(predicted) == 0 or np.ptp(targets) == 0:  # a constant has no correlation
        return np.nan
    products = ((predicted - predicted.mean()) / predicted.std()) * ((targets - targets.mean()) / targets.std())
    own = (products ** 2).sum()
    overlap = 2 * sum((products[lag:] * products[:-lag]).sum() for lag in range(1, horizon))
    return 2 * np.sqrt(max(own + overlap, own)) / len(products)


## Backtest -----------------------------------------------------------------------------------

def runWindows(rows, samples, windows, settings, networks):
    """Trains and trades the windows, which must end at the newest sample of these rows."""
    predictions = walkForwardPredict(samples, windows, networks.fitPredict, settings.horizon)

    actual = samples.nextReturns[windows[0][1]:]
    targets = samples.targets[windows[0][1]:]
    candlesPerDay = CANDLES_PER_DAY[settings.interval]
    runs = []
    for seed, predicted in enumerate(predictions):
        positions = positionsFromPredictions(predicted, settings.fee, settings.horizon)
        metrics = computeMetrics(positions, actual, settings.fee, 365 * candlesPerDay)
        rng = np.random.default_rng(seed)

        def randomEquity():
            return equityCurve(randomPositions(positions, rng), actual, settings.fee)

        runs.append({
            **metrics,
            **compareWithRandom(metrics["equity"], randomEquity, settings.randomRuns),
            "predictions": predicted,
            "positions": positions,
            "correlation": correlation(predicted, targets),
            "noise": correlationNoise(predicted, targets, settings.horizon),
        })

    lastClose = len(rows) - settings.horizon  # the newest candle that a position is held on
    closeTimes = [row[7] + DAY_MS // candlesPerDay for row in rows[lastClose - len(actual):lastClose + 1]]
    return {
        "runs": runs,
        "buyAndHold": computeMetrics(np.ones(len(actual), bool), actual, settings.fee, 365 * candlesPerDay),
        "returns": actual,
        "dates": np.array(closeTimes, "datetime64[ms]"),  # of each point of the equity curves
        "block": windows[0][2] - windows[0][1],
    }


def runBacktest(rows, settings, periodRows=None, funding=None):
    """periodRows: the 15m and 1h candles by interval, only needed for the topology inputs.
    funding: what fetchFundingRates gives, only needed for the F input.
    """
    samples = buildSamples(rows, settings.interval, settings.inputs, periodRows, settings.horizon, funding)
    windows = walkForwardWindows(len(samples.features), settings.trainBlocks, settings.testBlocks)
    return runWindows(rows, samples, windows, settings, SeedNetworks(samples.features.shape[1], settings))


MEDIAN_COLUMNS = ("netReturn", "maxDrawdown", "trades", "sharpe", "randomReturn", "randomPValue", "correlation")


def medians(runs):
    result = {}
    for column in MEDIAN_COLUMNS:
        values = [run[column] for run in runs if not np.isnan(run[column])]  # no trades, no Sharpe
        result[column] = np.median(values) if values else np.nan
    return result


def verdict(runs, buyAndHold):
    """(is there a signal worth pursuing, reasons against it), judged by the medians of the seeds."""
    netReturn, trades, pValue = (np.median([run[key] for run in runs])
                                 for key in ("netReturn", "trades", "randomPValue"))
    reasons = []
    if trades < MIN_TRADES:
        reasons.append(f"{trades:.0f} trades are too few to tell skill from luck")
    if netReturn <= 0:
        reasons.append("it makes no money after fees")
    if netReturn <= buyAndHold["netReturn"]:
        reasons.append("it does not beat buy and hold")
    if pValue >= 0.05:
        reasons.append("it does not beat random entries")
    return not reasons, reasons


## Report -------------------------------------------------------------------------------------

def printReport(result, settings):
    runs, buyAndHold, dates, block = (result[key] for key in ("runs", "buyAndHold", "dates", "block"))
    candles = len(dates) - 1
    first, last = np.datetime_as_string(dates[[0, -1]], unit="D")

    print(f"\n=== Backtest BTCUSDT {settings.interval}, inputs {'+'.join(settings.inputs)}, "
          f"horizon {settings.horizon}, fee {settings.fee:.2%} per side ===")
    print(f"{settings.testBlocks} windows: train on {settings.trainBlocks * block} candles, trade the next {block}")
    print(f"Traded period: {first} to {last}, {candles} candles")
    print(f"Buys when the rise predicted over {settings.horizon} candle(s) is above "
          f"{breakEvenReturn(settings.fee):.3%}, then holds that long\n")

    # "Random >= net": share of the random entries that did at least as well as the network
    print(f"{'':14}{'Net return':>12}{'Max drawdown':>14}{'Trades':>8}{'Sharpe':>8}"
          f"{'Random net':>12}{'Random >= net':>15}{'Correlation':>13}")

    def printRow(name, row):
        line = f"{name:14}{row['netReturn']:>+12.2%}{row['maxDrawdown']:>14.2%}{row['trades']:>8.0f}{row['sharpe']:>8.2f}"
        if "randomReturn" in row:
            line += f"{row['randomReturn']:>+12.2%}{row['randomPValue']:>15.1%}{row['correlation']:>+13.3f}"
        print(line)

    for seed, run in enumerate(runs):
        printRow(f"Seed {seed}", run)
    printRow("Median", medians(runs))
    printRow("Buy and hold", buyAndHold)

    noises = [run["noise"] for run in runs if not np.isnan(run["noise"])]  # a network that always says the same has none
    print("\nCorrelation is between predicted and real returns; "
          + (f"within +-{np.median(noises):.3f} it is just noise" if noises else "every network always predicts the same, so there is none"))
    hasSignal, reasons = verdict(runs, buyAndHold)
    print("Verdict: signal worth pursuing" if hasSignal else "Verdict: no usable signal, " + "; ".join(reasons))


def saveChart(result, settings, path, title=None):
    runs = sorted(result["runs"], key=lambda run: run["netReturn"])
    median = runs[len(runs) // 2]
    buyAndHold, dates = result["buyAndHold"], result["dates"]

    def percent(equity):
        return 100 * (equity - 1)

    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    ax.fill_between(dates[median["bandAt"]], *percent(median["randomBand"]), color="#e4e4e4", linewidth=0,
                    label="Random entries, 5% to 95%")
    for run in runs:
        ax.plot(dates, percent(run["equity"]), color="#9dc8f7", linewidth=0.8,
                label="Network, every seed" if run is runs[0] else None)
    ax.plot(dates, percent(buyAndHold["equity"]), color="#f47230", linewidth=1.5,
            label=f"Buy and hold {buyAndHold['netReturn']:+.1%}")
    ax.plot(dates, percent(median["equity"]), color="#257de0", linewidth=2,
            label=f"Network, median seed {median['netReturn']:+.1%}")

    if title is None:
        title = f"BTCUSDT {settings.interval}: return on unseen data, after {settings.fee:.2%} fee per side"
        if (settings.inputs, settings.horizon) != (Settings.inputs, Settings.horizon):
            title += f"\ninputs {'+'.join(settings.inputs)}, horizon {settings.horizon}"
    ax.set_title(title, loc="left", color="#191919")
    ax.set_ylabel("Net return (%)", color="#666666")
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.margins(x=0)
    ax.legend(frameon=False, labelcolor="#191919", loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=4, fontsize=9)
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except PermissionError:
        raise SystemExit(f"The chart was not saved, {path} is open in another program or can not be written")
    finally:
        plt.close(fig)


def storedCandles(interval):
    rows = dsh.GetDataArray_SQL_AllCols(f"rawData_{interval}_s")
    if not rows:
        raise SystemExit(f"There are no {interval} candles, import data first")
    return rows


def countOption(text):
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {count}")
    return count


def feeOption(text):
    fee = float(text)
    if not 0 <= fee < 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, 0.001 is 0.1%, not {text}")
    return fee


def inputsOption(text):
    names = tuple(text.split(","))
    unknown = [name for name in names if name not in INPUT_TYPES]
    if unknown:
        raise argparse.ArgumentTypeError(f"not available: {', '.join(unknown)}; choose from {', '.join(INPUT_TYPES)}")
    repeated = [name for name in INPUT_TYPES if names.count(name) > 1]
    if repeated:
        raise argparse.ArgumentTypeError(f"repeated: {', '.join(repeated)}")
    return names


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Backtest of the neural network on stored candles")
    parser.add_argument("--interval", choices=CANDLES_PER_DAY, default=Settings.interval)
    parser.add_argument("--inputs", type=inputsOption, default=Settings.inputs,
                        help=f"comma separated, from {', '.join(INPUT_TYPES)}")
    parser.add_argument("--horizon", type=countOption, default=Settings.horizon, help="candles ahead that are predicted")
    parser.add_argument("--fee", type=feeOption, default=Settings.fee, help="per side, 0.001 = 0.1%%")
    parser.add_argument("--seeds", type=countOption, default=Settings.seeds)
    settings = Settings(**vars(parser.parse_args(arguments)))

    periodRows = None
    if set(settings.inputs) & set(TOPOLOGY_METRICS):
        periodRows = {interval: storedCandles(interval) for interval, _, _ in tpm.PERIODS.values()}
    rows = storedCandles(settings.interval)
    funding = None
    if "F" in settings.inputs:
        lastClose = rows[-1][7] + DAY_MS // CANDLES_PER_DAY[settings.interval]
        try:
            funding = fetchFundingRates(rows[0][7] - FUNDING_LEAD, lastClose)
        except dsh.req.exceptions.JSONDecodeError:
            raise SystemExit("The funding rates could not be downloaded: the answer was not the one of Binance, "
                             "this network can be asking for a login in the browser")
        except dsh.req.RequestException as error:
            raise SystemExit(f"The funding rates could not be downloaded: {error}")
        print(f"Funding rates downloaded: {len(funding)}")
    try:
        result = runBacktest(rows, settings, periodRows, funding)
    except CannotRun as error:
        raise SystemExit(str(error))
    printReport(result, settings)

    os.makedirs("Img", exist_ok=True)
    name = settings.interval
    if (settings.inputs, settings.horizon) != (Settings.inputs, Settings.horizon):
        name += f"_{'-'.join(settings.inputs)}_h{settings.horizon}"
    path = f"Img/backtest_{name}.png"
    saveChart(result, settings, path)
    print(f"Chart: {path}")


if __name__ == "__main__":
    main()
