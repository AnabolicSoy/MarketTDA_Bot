# What the ideas in the two designs gave

Results of testing the ideas in `YOLO.drawio` and `StateTransitionHypothesis.drawio` on BTCUSDT candles, on 23 December 2026. Later additions say their date.

- **Direction of the next candle:** no idea predicts it well enough to cover the trading fees.
- **Range of the next candle** (`DHL`, its high against its low): many ideas follow it, but nearly all of them only repeat what the ranges of the last candles already say.
- **One idea helps:** looking at the 15m candles inside each candle. Their ranges lower the error of the range forecast by 1.1% on 1h and 1.6% on 1d. The program now uses them to predict the next hour.

Every main idea was tested, some of them only in one simple form.

## How the ideas were tested

Most tests used the last 1000 days: the first 70% for training, the next 15% for validation and the last 15% for the test. A relation with the next candle counts only if it is larger than its margin of error, with the same sign, in training and in test. The margins come from whole weeks, because neighboring candles are alike. With the usual margin, 26% to 51% of the correlations between simulated series with no relation looked real, instead of 5%.

For the range, each idea was added to a simple formula: the mean range of the last 1, 3, 6, 24 and 168 candles, plus the hour and the weekday. An idea counts only if it lowers the error of that formula in validation and in test. The formula is hard to beat. On 1h its error is 0.25 percentage points, the same as a network with the same inputs, against 0.32 for repeating the current range.

In the tables, **nothing** means no relation with the direction and no improvement of that formula.

## YOLO.drawio

| Idea | What was tested | Result |
|---|---|---|
| Indicators as network inputs | Price change of the next hour | Error of 0.315 percentage points, against 0.314 for predicting no change |
| Natural clusters, transition matrix, price tag | Clusters of `S0`, `S1` and `S2`, also as a network input | Two clusters in each space, with no gap between them. In `S0` and `S1` they are the calm and the agitated part of one cloud. In `S2` the small one has the candles where the volume comes back after a fall (on 1d, mostly Sundays). On 1h and 15m their size and transitions hold in the test, and so does the next range, except in `S2` on 15m. Their price tag does not. As an input, nothing |
| Price sorted clusters | Five equal groups, sorted by price change | Large moves follow large moves. One effect on the direction holds, after small rises on 15m: -0.008% per candle, 25 times less than the fees |
| Correlation matrix of each cluster, A(n) to B(n+1) | Every indicator with the next price change, and a price forecast with one matrix per cluster | No correlation holds on 1h and 1d. On 15m only `DLC` does, in the calm clusters, and it is tiny (0.02 to 0.04). The forecast is no better than without clusters |
| Persistence diagrams | Wasserstein and bottleneck distances between consecutive days and weeks, and total persistence | The distances do not improve the price network. Total persistence follows the range, but adds nothing to the formula |
| Betti numbers `K`, `K1`, `K2` | Clouds of 96 candles, counted at three distances | Nothing |
| Hyperspace Paths | Step, net distance, straightness, turn, spread and dimensions of one-day paths, with and without overlap | 1 of 72 comparisons with the price holds, barely, and not on 15m or without overlap. On the range, nothing |
| 15m simplex of each hour | The distances of the program (`VTM`, `VTV`), both versions of `avgDist` in the 5D space, and the mean range of the four candles | Distances: nothing. Mean range: **helps** |
| Vector bundle | Forecasts from the nearest candles in the base space (`DOC`, `DHL`), with and without the fiber; distance to the mean of the fiber, and its spread | Nothing |
| Fibers that follow a path and do not cross (the goal in the README) | 25 fibers over the base space, rebuilt every month from the last 180 days. Measures: the place of each candle on its path, its distance to it, its steps along it and what a loop in the base space adds | Such fibers exist: a path explains 39% of the spread of its fiber (21% by chance), and neighboring fibers run side by side in 85% of the points (34% by chance). But they say nothing about the next range or price |
| Tangent space | Number of dimensions of the cloud around each candle | 6 to 10 out of 21, and fewer before large moves, but nothing beyond the formula |
| Weighted point cloud | The last 24 candles, weighted by volume, and the 15m candles of the day, with the least traded ones entering the cloud later | Nothing |
| Matrix operators | The three in `operatorAnalysis`, and the six as drawn here and in `DataFlow.drawio`, which end in another vector (see question 3) | Nothing. On the range, those of the code gain 0.5% in the test, but validation does not confirm it |
| The 4h scale | Clusters, transitions, price tags and correlations, on 20,423 candles from August 2017 to December 2026 | The same as on 1h: two clusters in each space, a calm and an agitated one in `S0` and `S1`, and no direction. None of the 245 correlations with the next price change holds |
| Binary Gene Code | A genetic search of the structure of the range network: its layers, neurons, activation and learning rate. One search for each year from 2021 to 2026, with 39 to 51 structures each | Nothing. The structures found have 0.8% to 1.5% less error in validation, but 0.24% more (-0.20% to +0.78%) in the year that follows. The limit seems to be the inputs, not the structure |

## StateTransitionHypothesis.drawio

| Idea | What was tested | Result |
|---|---|---|
| State clusters grouped into macro clusters by price change | Candles from 2017 to 2026, refitted as time advances, average of 30 random starts | 1h: the best group earns 0.02% per trade, before fees of 0.2%, and most of it before 2022. 1d: no better than chance |
| Stability zone model | Distance in `S0` from each hour to the next one | It works: 13% to 15% less error than repeating the last distance. It tells how much the market will move, not in which direction |
| Betti numbers of the 96 15m candles of each day | Same test as `K`, `K1` and `K2` | Nothing |
| Network on 168 raw candles (page 2) | Curves and density maps of high, open, close and low, to predict the direction of the next hour and of the next 24 | It learns the training period (55% and 68% right) but not later candles (50.4% and 50.6% in the test) |

The macro clusters change a lot with the random start of the clustering. The first run looked like a discovery, with three times the average effect, and it was only the luckiest of 20 starts. Any model of this kind needs the average of many starts.

## The idea that helps

The design gives each hour the four 15m candles inside it. The distances between these candles do not improve the range formula, but their mean range does, together with its means over the last 3, 6, 24 and 168 hours. The same works for the 96 candles of 15m inside each day.

| Interval | Candles tested | Change of the error | 95% interval |
|---|---|---|---|
| 1h | 60,716, from November 2019 to December 2026 | -1.10% | -1.29% to -0.92% |
| 1d | 1,759, from February 2022 to December 2026 | -1.61% | -2.80% to -0.40% |

The formula was refitted as time advanced, always on earlier candles only. A second calculation, with other code and more candles, gave -1.13% on 1h and -1.74% on 1d. On 1h the error falls in every year. On 1d the gain is less regular: in the second calculation 2022 stays the same. The 1h network gains the same from these inputs: -1.07% (-1.23% to -0.91%) on 59,426 hours, and also in every year from 2020 to 2026. The program uses the network with them, `DHL_1h_Q`.

They help more when the hour is already running, as it usually is when the program makes the prediction. With one, two or three of its 15m candles closed, the error in 2026 falls by 16%, 35% and 69%. The program joins them with the prediction of the network.

Since 31 December the program also counts the 15m candle that is still open, in the predictions of the next 15 minutes and of the next hour. Over all the minutes in which the button can be pressed, the error falls by 42% on 15m and by another 17.5% on 1h, against using closed candles only (1m candles from 2020 to November 2026).

Since 30 December the window also turns the range into two prices. Until the end of the candle, or of the 24 hours, the price stays between them in about 8 of 10 cases. It leaves them up about as often as down, so they say how far the price goes, not in which direction. In the candle with the US inflation or jobs figures, or with a decision of the Fed, the price usually leaves them when they were predicted before the news.

On 1d there is a better way, which the program already uses: predicting the next 24 hours from the 1h candles. It lowers the error by 2.2% (0.8% to 3.5%) on the same days, and the 15m ranges then add only 0.5%.

## Trading

The backtest charges 0.1% to buy and 0.1% to sell. It finds no usable signal today in BTC on 1d, 1h or 15m, nor in six other coins on 1h. A weak one existed on 1h, and it was gone by the end of 2021. `forwardTestModule.py` repeats that strategy on XRP, ADA and DOGE with candles from 22 December 2026 on, which no test has used. Its verdict comes on 22 June 2027.

The range forecast does not help to earn money either, nor to lower the risk. Three uses of it were tested on seven coins, with the rules fixed before:

- **Investing less when the forecast is high:** the return falls more than the risk.
- **Buying below the open:** no better than chance.
- **Buying after a rise of half the predicted range:** it worked from 2020 to 2023, but not from 2024 to 2026.

Orders at the two prices of the window were tested on 30 December, on BTC candles from 2019 to 2026. Waiting there for the price to turn back loses after fees on 15m and 1h, in every period. Following the price when it leaves them also loses on 15m and 1h. On the next 24 hours only buying above the high price gained in both periods, 0.5% and 0.3%, and that is too close to chance (t of 2.1 and 1.8, when the rule asked for 3).

## Where the code is

Everything is in the branch `rui-branch`:

- `clusterAnalysisModule.py`: natural clusters, transitions and price tags. With `--excel` it also saves the standard deviations and the correlations of each cluster.
- `TopologyModule.py`: persistence distances.
- `NeuralNetModule.py` and the folder `NN`: networks and range formula. The ranges of the 15m candles are the data type `Q`.
- `backtestModule.py` and `forwardTestModule.py`: trading.

The other measurements came from temporary scripts that are not in the repository: ranges of the 15m candles, price sorted clusters, total persistence, Betti numbers, paths, 15m simplex, bundle, fibers with a path, tangent space, weighted cloud, operators, macro clusters, stability zone model, network on raw candles, 4h scale, genetic search, running hour and trading with the range forecast.

## Three questions for you

1. `makerVolume_SOD`, in the three `secondOrderDelta` tables, is computed from the taker volume. Should it use the maker volume (`volume - takerVolume`)?
2. In `DebugFunc_2`, the block "Correlation Past" pairs each operator with the price change of the next candle, not of a past one. Is the title wrong, or the calculation?
3. In the drawings, the operators multiply (`D Open`, `D Close`). In `operatorAnalysis` they multiply (volume per trade, price change per trade). Which one is right? As drawn, every ratio is close to 1, so the state is almost `DVol` + `DTMR`, whatever the matrix. With 1 taken from each ratio the matrix does count, but the result is still nothing.
