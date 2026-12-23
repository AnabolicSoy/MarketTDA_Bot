import argparse

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

import dataProcessingModule as dpm
import dataSourceHandler as dsh

# Natural clusters of the indicator spaces ( S0 , S1 , S2 in YOLO.drawio )
#
# Everything is fitted on the training period of the neural net only.
# Later candles are normalized with the training values and get the nearest cluster.

SPACES = {
    'S0': 'proc_Ord0_Data_',
    'S1': 'proc_Ord1_Data_',
    'S2': 'secondOrderDelta_',
}

MAX_CLUSTERS      = 8
EXTREMES          = (1, 99)   # values are limited to these training percentiles, or extreme candles become clusters of their own
SILHOUETTE_SAMPLE = 5000      # its cost grows with the square of the candles
MIN_CLUSTER_SIZE  = 30        # smaller clusters have no average price change
PRICE_CLUSTERS    = 5         # price sorted clusters, with the same number of training candles each


def FitClusters(data): # number of clusters : the one with the best silhouette

    data = np.array(data, dtype=float)
    data = data[np.isfinite(data).all(axis=1)]

    if len(data) <= MAX_CLUSTERS:
        raise ValueError(f"only {len(data)} valid candles to cluster, more than {MAX_CLUSTERS} are needed")

    low, high = np.percentile(data, EXTREMES, axis=0)
    limited = np.clip(data, low, high)
    std = limited.std(axis=0)
    std[std == 0] = 1
    model = {'low': low, 'high': high, 'mean': limited.mean(axis=0), 'std': std}
    points = _normalize(model, data)

    bestScore = -np.inf

    for count in range(2, MAX_CLUSTERS + 1):

        with threadpool_limits(1):   # several threads are much slower on data this small
            kmeans = KMeans(count, n_init=10, random_state=0).fit(points)

        score = silhouette_score(points, kmeans.labels_, sample_size=min(SILHOUETTE_SAMPLE, len(points)), random_state=0)

        if score > bestScore:
            bestScore = score
            bySize = np.argsort(-np.bincount(kmeans.labels_), kind='stable')   # cluster 0 is the largest, or a few new candles could swap the numbers
            model['centroids'] = kmeans.cluster_centers_[bySize]

    return model # Fit Clusters


def AssignClusters(model, data): # nearest cluster of each candle, -1 if the candle has invalid values

    data = np.array(data, dtype=float)
    valid = np.isfinite(data).all(axis=1)
    labels = np.full(len(data), -1)

    points = _normalize(model, data[valid])
    distances = np.linalg.norm(points[:, None] - model['centroids'][None], axis=2)
    labels[valid] = distances.argmin(axis=1)

    return labels # Assign Clusters


def _normalize(model, data):
    return (np.clip(data, model['low'], model['high']) - model['mean']) / model['std']


def TransitionMatrix(labels, clusterCount): # [i][j] : from cluster i to cluster j in the next candle

    counts = np.zeros((clusterCount, clusterCount), dtype=int)

    for current, following in zip(labels[:-1], labels[1:]):
        if current >= 0 and following >= 0:
            counts[current][following] += 1

    totals = counts.sum(axis=1, keepdims=True)
    probabilities = np.full(counts.shape, np.nan)
    np.divide(counts, totals, out=probabilities, where=totals > 0)

    return counts, probabilities # Transition Matrix


def NextPriceChange(labels, priceDelta, clusterCount, minSize=MIN_CLUSTER_SIZE):

    # priceDelta[x] : change from candle x to candle x+1, so the last candle has none
    # returns the average change, its standard error, the average size of the change ( up or down ),
    # the share of rises among the candles that moved, and the candles used

    labels = np.asarray(labels)[:len(priceDelta)]
    priceDelta = np.asarray(priceDelta)

    size = np.array([(labels == c).sum() for c in range(clusterCount)])
    mean, error, amplitude, rises = np.full((4, clusterCount), np.nan)

    for c in np.flatnonzero(size >= minSize):
        changes = priceDelta[labels == c]
        mean[c] = changes.mean()
        error[c] = changes.std(ddof=1) / np.sqrt(size[c])
        amplitude[c] = np.abs(changes).mean()

        if changes.any():
            rises[c] = (changes[changes != 0] > 0).mean()

    return {'mean': mean, 'error': error, 'amplitude': amplitude, 'rises': rises, 'size': size} # Next Price Change


def PeriodStatistics(labels, priceDelta, clusterCount, minSize): # labels and changes of the candles of one period

    counts, probabilities = TransitionMatrix(labels, clusterCount)

    return {
        'transitionCounts': counts,
        'transitions': probabilities,
        'priceChange': NextPriceChange(labels, priceDelta, clusterCount, minSize),
    } # Period Statistics


def ClusterStatistics(labels, priceDelta, clusterCount, trainLength, minSize, testStart):

    # labels cover every candle, the statistics only the training period
    # testStart : first candle of the test period, which then has its own statistics in 'test'

    result = {
        'labels': labels,
        **PeriodStatistics(labels[:trainLength], priceDelta[:trainLength - 1], clusterCount, minSize),
    }

    if testStart is not None:
        result['test'] = PeriodStatistics(labels[testStart:], priceDelta[testStart:], clusterCount, minSize)

    return result # Cluster Statistics


def FitClusterSpaces(interval, trainLength): # trainLength : how many of the first candles are in the training period

    return {name: FitClusters(dsh.GetDataArray_SQL_AllCols(table + interval + '_s')[:trainLength])
            for name, table in SPACES.items()} # Fit Cluster Spaces


def AnalyseClusters(interval, trainLength, minSize=MIN_CLUSTER_SIZE, testStart=None): # natural clusters, see ClusterStatistics

    priceDelta = dpm.InterUnitPriceDelta_01(dsh.GetDataArray_SQL_AllCols('rawData_' + interval + '_s'))
    result = {}

    for name, model in FitClusterSpaces(interval, trainLength).items():

        labels = AssignClusters(model, dsh.GetDataArray_SQL_AllCols(SPACES[name] + interval + '_s'))
        result[name] = {
            'model': model,
            **ClusterStatistics(labels, priceDelta, len(model['centroids']), trainLength, minSize, testStart),
        }

    return result # Analyse Clusters


def PriceLimits(priceDelta, trainLength): # between the price sorted clusters, from the changes of the training candles
    return np.quantile(priceDelta[:trainLength - 1], np.arange(1, PRICE_CLUSTERS) / PRICE_CLUSTERS)


def PriceClusters(priceDelta, limits): # by the change of the candle itself : 0 has the largest falls, the first candle has no change ( -1 )
    return np.concatenate([[-1], np.digitize(priceDelta, limits)])


def AnalysePriceClusters(interval, trainLength, minSize=MIN_CLUSTER_SIZE, testStart=None): # price sorted clusters, see ClusterStatistics

    priceDelta = dpm.InterUnitPriceDelta_01(dsh.GetDataArray_SQL_AllCols('rawData_' + interval + '_s'))
    limits = PriceLimits(priceDelta, trainLength)
    labels = PriceClusters(priceDelta, limits)

    return {'limits': limits, **ClusterStatistics(labels, priceDelta, PRICE_CLUSTERS, trainLength, minSize, testStart)} # Analyse Price Clusters


def ClusterInput(interval, models): # one row per candle : a 1 in the current cluster of each space, all 0 if it has none

    columns = []

    for name, model in models.items():
        labels = AssignClusters(model, dsh.GetDataArray_SQL_AllCols(SPACES[name] + interval + '_s'))
        columns.append(labels[:, None] == np.arange(len(model['centroids'])))

    return np.hstack(columns).astype(int).tolist() # Cluster Input


def SaveClusterSpaces(path, models):
    np.savez(path, **{f"{name}_{key}": value for name, model in models.items() for key, value in model.items()})


def LoadClusterSpaces(path):
    with np.load(path) as data:
        return {name: {key: data[f"{name}_{key}"] for key in ('low', 'high', 'mean', 'std', 'centroids')} for name in SPACES}


# ---- Do the clusters behave in the test period as they did in training ?

def NetPeriods(interval): # training length and first test candle of a model with P0 and S inputs, 1 past candle and DP output

    import NeuralNetModule as nnm   # here because it imports this module

    targets = np.array(dsh.GetDataArray_SQL('proc_Ord0_Data_' + interval + '_s', 'DP'), dtype=float)
    samples = nnm.ValidSampleIndex(nnm.LoadInputTable(interval, ['P0', 'S']), targets, 1)
    training, _, test = nnm.SplitByTime(len(samples))

    return samples[training][-1] + 1, samples[test][0] # Net Periods


def ConfirmedDirection(training, test): # of each cluster : 1 up, -1 down, 0 if the periods disagree or one may be chance

    # training , test : price change of each period

    training, test = (np.where(np.abs(x['mean']) > 2 * x['error'], np.sign(x['mean']), 0) for x in (training, test))

    return np.where(training == test, training, 0).astype(int) # Confirmed Direction


def _known(value, form): # - for unknown values
    return '-' if np.isnan(value) else format(value, form)


def _pair(training, test, form):
    return f"{_known(training, form)} -> {_known(test, form)}"


def PrintReport(interval):

    trainLength, testStart = NetPeriods(interval)
    spaces = AnalyseClusters(interval, trainLength, testStart=testStart)
    spaces['Price'] = AnalysePriceClusters(interval, trainLength, testStart=testStart)
    testLength = len(spaces['S0']['labels']) - testStart
    lastOpen = np.datetime64(dsh.GetDataArray_SQL('rawData_' + interval + '_s', 'openTime')[-1][0], 'ms')

    print(f"\n{interval}: clusters fitted on the first {trainLength} candles, test on the {testLength} candles from {testStart} on")
    print("Values are training -> test, the changes are the ones of the next candle")

    for name, space in spaces.items():

        periods = space['priceChange'], space['test']['priceChange']
        share = [x['size'] / x['size'].sum() for x in periods]
        direction = ConfirmedDirection(*periods)
        clusters = range(len(direction))

        title = f"\n{name}: {len(clusters)} clusters"

        if 'limits' in space:
            title += ", from the largest falls to the largest rises, limits " + ', '.join(f"{x:.3%}" for x in space['limits'])

        print(title)
        print(f"{'cluster':>8}{'candles':>16}{'up or down':>20}{'rises':>16}{'average':>22}{'margin':>20}{'direction':>14}")

        for c in clusters:
            print(f"{c:>8}"
                  f"{_pair(*(x[c] for x in share), '.0%'):>16}"
                  f"{_pair(*(x['amplitude'][c] for x in periods), '.3%'):>20}"
                  f"{_pair(*(x['rises'][c] for x in periods), '.0%'):>16}"
                  f"{_pair(*(x['mean'][c] for x in periods), '.3%'):>22}"
                  f"{_pair(*(2 * x['error'][c] for x in periods), '.3%'):>20}"
                  f"{('unconfirmed', 'up', 'down')[direction[c]]:>14}")

        print(f"{'to':>8}" + ''.join(f"{c:>16}" for c in clusters))

        for c in clusters:
            print(f"{f'from {c}':>8}" + ''.join(
                f"{_pair(space['transitions'][c][to], space['test']['transitions'][c][to], '.0%'):>16}" for to in clusters))

    print("\nmargin: 2 standard errors. A direction is only confirmed if the average is beyond it, to the same side, in both periods")
    print(f"\nLast candle: {np.datetime_as_string(lastOpen, unit='m').replace('T', ' ')} UTC")

    for name, space in spaces.items():

        last = space['labels'][-1]

        if last < 0:
            print(f"{name}: without a cluster")
            continue

        chances = space['transitions'][last]
        following = ', '.join(f"{c} {_known(chances[c], '.0%')}" for c in np.argsort(-chances))
        size = _known(space['priceChange']['amplitude'][last], '.3%')

        print(f"{name}: cluster {last}, next one: {following}, usual size of the change: {size}")


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Compares the clusters in the training and test periods of the neural net")
    parser.add_argument('--interval', choices=('1d', '1h', '15m'), default='1h')
    PrintReport(parser.parse_args(arguments).interval)


if __name__ == "__main__":
    main()
