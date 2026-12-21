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
            model['centroids'] = kmeans.cluster_centers_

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

    labels = np.asarray(labels)[:len(priceDelta)]
    priceDelta = np.asarray(priceDelta)

    size = np.array([(labels == c).sum() for c in range(clusterCount)])
    mean = np.array([priceDelta[labels == c].mean() if size[c] >= minSize else np.nan for c in range(clusterCount)])

    return {'mean': mean, 'size': size} # Next Price Change


def FitClusterSpaces(interval, trainLength): # trainLength : how many of the first candles are in the training period

    return {name: FitClusters(dsh.GetDataArray_SQL_AllCols(table + interval + '_s')[:trainLength])
            for name, table in SPACES.items()} # Fit Cluster Spaces


def AnalyseClusters(interval, trainLength, minSize=MIN_CLUSTER_SIZE):

    # labels cover every candle, the statistics only the training period

    priceDelta = dpm.InterUnitPriceDelta_01(dsh.GetDataArray_SQL_AllCols('rawData_' + interval + '_s'))
    result = {}

    for name, model in FitClusterSpaces(interval, trainLength).items():

        labels = AssignClusters(model, dsh.GetDataArray_SQL_AllCols(SPACES[name] + interval + '_s'))
        clusterCount = len(model['centroids'])
        counts, probabilities = TransitionMatrix(labels[:trainLength], clusterCount)

        result[name] = {
            'model': model,
            'labels': labels,
            'transitionCounts': counts,
            'transitions': probabilities,
            'priceChange': NextPriceChange(labels[:trainLength], priceDelta[:trainLength - 1], clusterCount, minSize),
        }

    return result # Analyse Clusters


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
