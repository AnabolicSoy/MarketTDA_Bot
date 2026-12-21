"""Checks whether the neural network predictions would have made money, on stored candles only.

    python backtestModule.py --interval 1h --fee 0.001 --seeds 11

The samples are cut into equal blocks, in time order. The network trains on 4 blocks, trades the
next one, moves one block forward and starts again, so it is never evaluated on data it was
trained with. Trades are filled at the close of the candle where the decision is made, without
slippage: raise the fee to account for it.

Nothing here sends orders or needs exchange keys.
"""

import argparse
import os
from dataclasses import dataclass

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

import dataProcessingModule as dpm
import dataSourceHandler as dsh

CANDLES_PER_DAY = {"1d": 1, "1h": 24, "15m": 96}
DAY_MS = 24 * 60 * 60 * 1000

INDICATORS = {
    "1d": dpm.ZeroOrderIndicators_1d,
    "1h": dpm.ZeroOrderIndicators_1h,
    "15m": dpm.ZeroOrderIndicators_15m,
}

# Network described in NN/test/metaData.txt, reduced to the output that matters here: the price
HIDDEN_LAYERS = [10, 10, 10, 10]
LEARNING_RATE = 0.001
BATCH_SIZE = 32

MIN_BLOCK = 50    # candles
MIN_TRADES = 30   # below this, a good result is indistinguishable from luck


@dataclass
class Settings:
    interval: str = "1h"
    fee: float = 0.001      # paid on each side, as a fraction of the traded value
    seeds: int = 11         # odd, so that the median result belongs to one of them
    trainBlocks: int = 4
    testBlocks: int = 8
    maxEpochs: int = 100
    patience: int = 10      # epochs without improvement before the training stops
    randomRuns: int = 500


@dataclass
class Samples:
    features: np.ndarray      # indicators of the decision candle, followed by those of the previous one
    nextReturns: np.ndarray   # return of the candle after the decision


## Data ---------------------------------------------------------------------------------------

def buildSamples(rows, interval):
    with np.errstate(divide="ignore", invalid="ignore"):  # moving averages have no value at first
        table = np.column_stack(INDICATORS[interval](rows) + dpm.secondOrderDelta(rows))

    # secondOrderDelta needs three candles, so whatever it holds for the first two is not usable
    valid = np.isfinite(table).all(axis=1)
    valid[:2] = False
    start = int(np.argmax(valid))
    if not valid[start:].all():
        raise ValueError(f"Invalid indicators at candle {start + int(np.argmin(valid[start:]))}")

    close = np.array([float(row[3]) for row in rows])
    features = np.hstack([table[start + 1:], table[start:-1]])
    return Samples(features[:-1], close[start + 2:] / close[start + 1:-1] - 1)


## Walk-forward -------------------------------------------------------------------------------

def walkForwardWindows(sampleCount, trainBlocks, testBlocks):
    """(train start, test start, test end) of each window; together they test every block once."""
    block = sampleCount // (trainBlocks + testBlocks)
    if block < MIN_BLOCK:
        raise ValueError(f"Not enough data: {sampleCount} usable candles, "
                         f"at least {MIN_BLOCK * (trainBlocks + testBlocks)} are needed")

    firstTest = sampleCount - testBlocks * block
    return [(start - trainBlocks * block, start, start + block)
            for start in range(firstTest, sampleCount, block)]


def walkForwardPredict(samples, windows, fitPredict):
    """Predicted returns for all the test blocks, in time order along the last axis."""
    return np.concatenate([
        fitPredict(samples.features[trainStart:testStart], samples.nextReturns[trainStart:testStart],
                   samples.features[testStart:testEnd])
        for trainStart, testStart, testEnd in windows], axis=-1)


class SeedNetworks:
    """One network per seed, trained from scratch on every call.

    They share nothing but the training step: going side by side in one model is only faster.
    The first axis of every weight is the seed.
    """

    def __init__(self, inputSize, settings):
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

    def fitPredict(self, trainX, trainY, testX):
        """Predictions for testX, one row per seed."""
        seeds, patience = self.settings.seeds, self.settings.patience

        # The newest part of the training data decides when to stop
        fitCount = int(len(trainX) * 0.8)
        meanX, stdX = trainX[:fitCount].mean(axis=0), trainX[:fitCount].std(axis=0)
        meanY, stdY = trainY[:fitCount].mean(), trainY[:fitCount].std()
        stdX[stdX == 0] = 1

        def scale(x):  # clipped, or a single volume spike dominates the prediction
            return tf.constant(np.clip((x - meanX) / stdX, -5, 5), tf.float32)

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
        return self.model(tf.repeat(x[:, None], self.settings.seeds, axis=1))[..., 0]

    @tf.function(jit_compile=True)
    def _losses(self, x, y):
        return tf.reduce_mean(tf.square(self._predict(x) - y[:, None]), axis=0)

    @tf.function(jit_compile=True)
    def _trainEpoch(self, x, y, batches):
        weights = self.model.trainable_variables
        for batch in batches:
            with tf.GradientTape() as tape:
                errors = self.model(tf.gather(x, batch))[..., 0] - tf.gather(y, batch)
                loss = tf.reduce_sum(tf.reduce_mean(tf.square(errors), axis=0))  # the sum keeps the seeds independent
            self.optimizer.apply_gradients(zip(tape.gradient(loss, weights), weights))


## Trading ------------------------------------------------------------------------------------

def breakEvenReturn(fee):
    return 1 / (1 - fee) ** 2 - 1


def positionsFromPredictions(predictedReturns, fee):
    """True where the predicted rise pays for buying and selling, otherwise out of the market."""
    return predictedReturns > breakEvenReturn(fee)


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


def computeMetrics(positions, returns, fee, candlesPerYear):
    equity = equityCurve(positions, returns, fee)
    changes = equity[1:] / equity[:-1] - 1
    deviation = changes.std(ddof=1)
    return {
        "equity": equity,
        "netReturn": equity[-1] - 1,
        "maxDrawdown": (1 - equity / np.maximum.accumulate(equity)).max(),
        "trades": int(tradeEdges(positions)[0].sum()),
        "sharpe": changes.mean() / deviation * np.sqrt(candlesPerYear) if deviation > 0 else np.nan,
    }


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


def compareWithRandom(positions, returns, settings, seed):
    rng = np.random.default_rng(seed)
    bandAt = np.linspace(0, len(returns), 500, dtype=int)  # enough points to draw the band
    curves = np.array([equityCurve(randomPositions(positions, rng), returns, settings.fee)[bandAt]
                       for _ in range(settings.randomRuns)])
    final = curves[:, -1]
    own = equityCurve(positions, returns, settings.fee)[-1]
    asGood = np.sum(final >= own * (1 - 1e-12))  # ties count, despite rounding
    return {
        "randomReturn": np.median(final) - 1,
        "randomPValue": (1 + asGood) / (1 + settings.randomRuns),
        "randomBand": np.percentile(curves, [5, 95], axis=0),
        "bandAt": bandAt,
    }


## Backtest -----------------------------------------------------------------------------------

def runBacktest(rows, settings):
    samples = buildSamples(rows, settings.interval)
    windows = walkForwardWindows(len(samples.features), settings.trainBlocks, settings.testBlocks)
    networks = SeedNetworks(samples.features.shape[1], settings)
    predictions = walkForwardPredict(samples, windows, networks.fitPredict)

    actual = samples.nextReturns[windows[0][1]:]
    candlesPerDay = CANDLES_PER_DAY[settings.interval]
    runs = []
    for seed, predicted in enumerate(predictions):
        positions = positionsFromPredictions(predicted, settings.fee)
        runs.append({
            **computeMetrics(positions, actual, settings.fee, 365 * candlesPerDay),
            **compareWithRandom(positions, actual, settings, seed),
            "correlation": np.corrcoef(predicted, actual)[0, 1],
        })

    closeTimes = [row[7] + DAY_MS // candlesPerDay for row in rows[-len(actual) - 1:]]
    return {
        "runs": runs,
        "buyAndHold": computeMetrics(np.ones(len(actual), bool), actual, settings.fee, 365 * candlesPerDay),
        "dates": np.array(closeTimes, "datetime64[ms]"),  # of each point of the equity curves
        "block": windows[0][2] - windows[0][1],
    }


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

    print(f"\n=== Backtest BTCUSDT {settings.interval}, fee {settings.fee:.2%} per side ===")
    print(f"{settings.testBlocks} windows: train on {settings.trainBlocks * block} candles, trade the next {block}")
    print(f"Traded period: {first} to {last}, {candles} candles")
    print(f"Buys when the predicted rise is above {breakEvenReturn(settings.fee):.3%}\n")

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

    print(f"\nCorrelation is between predicted and real returns; within +-{2 / np.sqrt(candles):.3f} it is just noise")
    hasSignal, reasons = verdict(runs, buyAndHold)
    print("Verdict: signal worth pursuing" if hasSignal else "Verdict: no usable signal, " + "; ".join(reasons))


def saveChart(result, settings, path):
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

    ax.set_title(f"BTCUSDT {settings.interval}: return on unseen data, after {settings.fee:.2%} fee per side",
                 loc="left", color="#191919")
    ax.set_ylabel("Net return (%)", color="#666666")
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.margins(x=0)
    ax.legend(frameon=False, labelcolor="#191919", loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=4, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Backtest of the neural network on stored candles")
    parser.add_argument("--interval", choices=CANDLES_PER_DAY, default=Settings.interval)
    parser.add_argument("--fee", type=float, default=Settings.fee, help="per side, 0.001 = 0.1%%")
    parser.add_argument("--seeds", type=int, default=Settings.seeds)
    settings = Settings(**vars(parser.parse_args(arguments)))

    result = runBacktest(dsh.GetDataArray_SQL_AllCols(f"rawData_{settings.interval}_s"), settings)
    printReport(result, settings)

    os.makedirs("Img", exist_ok=True)
    path = f"Img/backtest_{settings.interval}.png"
    saveChart(result, settings, path)
    print(f"Chart: {path}")


if __name__ == "__main__":
    main()
