import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

import dataProcessingModule as dpm
import dataSourceHandler as dsh

# openpyxl, scipy and sklearn are imported where they are used : the window opens seconds earlier without them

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


class DataNotReady(ValueError): # its message says what is missing
    pass


@dsh.ExplainDatabase()
def CheckData(interval): # one row per candle in every table, or the clusters would get the price changes of other candles

    raw = 'rawData_' + interval + '_s'
    count, *processed = [dsh.cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                         for table in (raw, *(table + interval + '_s' for table in SPACES.values()))]

    if count == 0 or not dsh.HasOpenTime(raw):   # the candles of old versions have no time
        raise DataNotReady(f"import the {interval} candles first")

    if any(rows != count for rows in processed):
        raise DataNotReady('processed data does not match the candles, run "Clear and Process Raw Data"') # Check Data


def FitClusters(data): # number of clusters : the one with the best silhouette

    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances, silhouette_score

    data = np.array(data, dtype=float)
    data = data[np.isfinite(data).all(axis=1)]

    if len(data) <= MAX_CLUSTERS:
        raise DataNotReady(f"only {len(data)} valid candles to cluster, more than {MAX_CLUSTERS} are needed")

    low, high = np.percentile(data, EXTREMES, axis=0)
    limited = np.clip(data, low, high)
    std = limited.std(axis=0)
    std[std == 0] = 1
    model = {'low': low, 'high': high, 'mean': limited.mean(axis=0), 'std': std}
    points = _normalize(model, data)

    # each fit in one thread : on data this small, several threads in the same fit are much slower
    with threadpool_limits(1), ThreadPoolExecutor(initializer=threadpool_limits, initargs=(1,)) as pool:
        fits = list(pool.map(lambda count: KMeans(count, n_init=10, random_state=0).fit(points), range(2, MAX_CLUSTERS + 1)))

    sample = np.random.RandomState(0).permutation(len(points))[:SILHOUETTE_SAMPLE]
    distances = pairwise_distances(points[sample])   # most of the work of the scores, the same for all of them

    best = max(fits, key=lambda kmeans: silhouette_score(distances, kmeans.labels_[sample], metric='precomputed'))
    bySize = np.argsort(-np.bincount(best.labels_), kind='stable')   # cluster 0 is the largest, or a few new candles could swap the numbers
    model['centroids'] = best.cluster_centers_[bySize]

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

    CheckData(interval)

    return {name: FitClusters(dsh.GetDataArray_SQL_AllCols(table + interval + '_s')[:trainLength])
            for name, table in SPACES.items()} # Fit Cluster Spaces


def AnalyseClusters(interval, trainLength, minSize=MIN_CLUSTER_SIZE, testStart=None): # natural clusters, see ClusterStatistics

    models = FitClusterSpaces(interval, trainLength)
    priceDelta = dpm.InterUnitPriceDelta_01(dsh.GetDataArray_SQL_AllCols('rawData_' + interval + '_s'))
    result = {}

    for name, model in models.items():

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

    CheckData(interval)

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

    CheckData(interval)

    targets = np.array(dsh.GetDataArray_SQL('proc_Ord0_Data_' + interval + '_s', 'DP'), dtype=float)
    samples = nnm.ValidSampleIndex(nnm.LoadInputTable(interval, ['P0', 'S']), targets, 1)
    training, _, test = nnm.SplitByTime(len(samples))

    if len(samples[test]) == 0:   # then the training period may be empty too
        raise DataNotReady(f"only {len(samples)} candles have all the indicators, too few for a training and a test period")

    return samples[training][-1] + 1, samples[test][0] # Net Periods


def _agreedSign(training, trainingMargin, test, testMargin): # 1 or -1 if both are beyond their margin to the same side, 0 if not

    training = np.where(np.abs(training) > trainingMargin, np.sign(training), 0)
    test = np.where(np.abs(test) > testMargin, np.sign(test), 0)

    return np.where(training == test, training, 0).astype(int)


def ConfirmedDirection(training, test): # of each cluster : 1 up, -1 down, 0 if the periods disagree or one may be chance

    # training , test : price change of each period

    return _agreedSign(training['mean'], 2 * training['error'], test['mean'], 2 * test['error']) # Confirmed Direction


def _known(value, form): # - for unknown values
    return '-' if np.isnan(value) else format(value, form)


def _pair(training, test, form):
    return f"{_known(training, form)} -> {_known(test, form)}"


def PrintReport(interval, trainLength, testStart, spaces): # spaces : from AnalyseClusters and AnalysePriceClusters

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


# ---- For consultation : how much the indicators vary in each cluster, and how they relate to the ones of the next candle

def IndicatorTable(interval, trainLength): # names and values of the indicators of the three spaces, side by side

    # values are limited to the training percentiles, as in the clusters. A candle with an invalid indicator has no values

    names, tables = [], []

    for table in SPACES.values():
        names += [x[1] for x in dsh.cursor.execute(f"PRAGMA table_info({table}{interval}_s)").fetchall()]
        tables.append(np.array(dsh.GetDataArray_SQL_AllCols(table + interval + '_s'), dtype=float))

    values = np.hstack(tables)
    values[~np.isfinite(values).all(axis=1)] = np.nan
    low, high = np.nanpercentile(values[:trainLength], EXTREMES, axis=0)

    return names, np.clip(values, low, high) # Indicator Table


def NextCandleCorrelation(values, selected, week): # [i][j] : indicator i of the selected candles with indicator j of the candle after each one

    # returns the matrix, the margin of each correlation and the number of pairs of candles. week : candles in a week
    # by chance, one correlation in twenty is beyond its margin. The margin comes from how much the weeks differ : candles
    # close in time are alike, so counting each one as new information would make it too small

    valid = np.isfinite(values).all(axis=1)
    candles = np.flatnonzero(selected[:-1] & valid[:-1] & valid[1:])
    current, following = values[candles], values[candles + 1]
    correlation, margin = np.full((2, values.shape[1], values.shape[1]), np.nan)

    if len(candles) > 1:

        rows, columns = (np.flatnonzero(np.ptp(x, axis=0) > 0) for x in (current, following))   # a constant has no correlation
        current, following = ((x - x.mean(axis=0)) / x.std(axis=0) for x in (current[:, rows], following[:, columns]))
        matrix = current.T @ following / len(candles)

        starts = np.flatnonzero(np.diff(candles // week)) + 1
        weeks = np.array([x.T @ y - matrix * np.add.outer((x ** 2).sum(axis=0), (y ** 2).sum(axis=0)) / 2
                          for x, y in zip(np.split(current, starts), np.split(following, starts))])   # what each one adds to it

        correlation[np.ix_(rows, columns)] = matrix

        if len(weeks) > 1:   # a single week does not tell what is chance
            from scipy.stats import t as studentT
            error = np.sqrt((weeks ** 2).sum(axis=0) * len(weeks) / (len(weeks) - 1)) / len(candles)
            margin[np.ix_(rows, columns)] = studentT.ppf(0.975, len(weeks) - 1) * error

    return correlation, margin, len(candles) # Next Candle Correlation


def IndicatorStatistics(values, selected, week, minSize): # of the selected candles, unknown if they are fewer than minSize

    correlation, margin, pairs = NextCandleCorrelation(values, selected, week)
    group = values[selected & np.isfinite(values).all(axis=1)]

    if pairs < minSize:
        correlation, margin = np.full((2, *correlation.shape), np.nan)

    return {
        'std': group.std(axis=0, ddof=1) if len(group) >= minSize else np.full(values.shape[1], np.nan),
        'pairs': pairs,
        'correlation': correlation,
        'margin': margin,
    } # Indicator Statistics


def CorrelationHolds(training, test): # beyond the margin, to the same side, in both periods

    return _agreedSign(training['correlation'], training['margin'], test['correlation'], test['margin']) != 0 # Correlation Holds


def AnalyseIndicators(interval, trainLength, testStart, spaces, minSize=MIN_CLUSTER_SIZE): # spaces : as in PrintReport

    # returns the names of the indicators and, for all candles and for each cluster, the statistics of both periods

    names, values = IndicatorTable(interval, trainLength)
    week = 7 * dsh.DAY_MS // dsh.INTERVAL_MS[interval]
    groups = {'All': np.ones(len(values), dtype=bool)}

    for name, space in spaces.items():
        for c in range(len(space['transitions'])):
            groups[f"{name} {c}"] = space['labels'] == c

    return names, {name: {
        'training': IndicatorStatistics(values[:trainLength], selected[:trainLength], week, minSize),
        'test': IndicatorStatistics(values[testStart:], selected[testStart:], week, minSize),
    } for name, selected in groups.items()} # Analyse Indicators


NEUTRAL, POSITIVE, NEGATIVE = (239, 239, 239), (111, 176, 242), (239, 132, 128)   # grey, blue and red, light enough for black text


def _fill(value, full): # grey at 0, full blue at +full, full red at -full

    from openpyxl.styles import PatternFill

    share = min(abs(value) / full, 1)
    colour = [round(a + share * (b - a)) for a, b in zip(NEUTRAL, POSITIVE if value > 0 else NEGATIVE)]

    return PatternFill('solid', fgColor='{:02X}{:02X}{:02X}'.format(*colour))


def _numberFormat(values): # the same decimals for the whole row, two digits or more of its smallest number

    sizes = np.abs(values[np.isfinite(values) & (values != 0)])
    smallest = sizes.min() if len(sizes) else 1

    return '0.00' if smallest >= 0.1 else '0.0000' if smallest >= 0.001 else '0.0E+00'


def _writeBlock(sheet, title, rows, columns, values, formats, colours, full): # below what the sheet already has

    from openpyxl.styles import Alignment, Font

    # formats : one per row. colours : value that gives the colour of each cell, nan for grey text without a colour

    sheet.append([])
    sheet.append([title, *columns])

    for cell in sheet[sheet.max_row]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(textRotation=90 if cell.column > 1 else 0, horizontal='center' if cell.column > 1 else None)

    for name, line, numberFormat, lineColours in zip(rows, values, formats, colours):

        sheet.append([name] + ['-' if np.isnan(x) else float(x) for x in line])

        for cell, colour in zip(sheet[sheet.max_row][1:], lineColours):
            cell.number_format = numberFormat
            cell.alignment = Alignment(horizontal='right')
            if np.isnan(colour):
                cell.font = Font(color='666666')
            else:
                cell.fill = _fill(colour, full)


def SaveIndicatorWorkbook(path, names, groups): # names , groups : from AnalyseIndicators

    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    periods = (('Training', 'training'), ('Test', 'test'))
    book = Workbook()
    sheet = book.active
    sheet.title = 'STD'
    sheet.append(["Standard deviation of each indicator, in all candles and in each cluster"])
    sheet.append(["Blue: varies more than in all candles, red: varies less. Full colour at twice or half"])
    sheet.append([f"S0 1 is the cluster 1 of S0 in the report. Price 0 has the largest falls and Price {PRICE_CLUSTERS - 1} the largest rises"])
    sheet.append([f"In all sheets the indicators are limited to their training percentiles {EXTREMES[0]} and {EXTREMES[1]}, as in the clusters"])

    for title, period in periods:

        std = np.column_stack([group[period]['std'] for group in groups.values()])
        colours = np.full(std.shape, np.nan)
        known = (std[:, :1] > 0) & (std > 0)
        colours[known] = np.log2((std / np.where(std[:, :1] > 0, std[:, :1], 1))[known])
        colours[:, 0] = np.nan   # all candles are the reference

        _writeBlock(sheet, title, names, list(groups), std, [_numberFormat(x) for x in std], colours, 1)

    for name, group in groups.items():

        sheet = book.create_sheet(name)
        sheet.append([f"{name}: correlation of each indicator ( rows ) with the ones of the next candle ( columns ), "
                      f"{group['training']['pairs']} training and {group['test']['pairs']} test candles"])
        sheet.append(["Coloured if it holds: beyond its 95% margin, to the same side, in training and in test. Full colour at 0.5"])
        sheet.append(["The margins come from how much the weeks differ, because candles close in time are alike"])
        holds = CorrelationHolds(group['training'], group['test'])

        for title, period in periods:
            correlation = group[period]['correlation']
            _writeBlock(sheet, title, names, names, correlation, ['0.00'] * len(names), np.where(holds, correlation, np.nan), 0.5)

    for sheet in book:
        sheet['A1'].font = Font(bold=True)
        sheet.freeze_panes = 'B1'   # only the names of the indicators : a frozen title would stay above the other period
        sheet.column_dimensions['A'].width = 17
        for column in range(2, sheet.max_column + 1):
            sheet.column_dimensions[get_column_letter(column)].width = 8

    book.save(path) # Save Indicator Workbook


def main(arguments=None):

    parser = argparse.ArgumentParser(description="Compares the clusters in the training and test periods of the neural net")
    parser.add_argument('--interval', choices=('1d', '1h', '15m'), default='1h')
    parser.add_argument('--excel', action='store_true',
                        help="also save the standard deviation and the correlation with the next candle of the indicators of each cluster")
    options = parser.parse_args(arguments)

    try:
        trainLength, testStart = NetPeriods(options.interval)
        spaces = AnalyseClusters(options.interval, trainLength, testStart=testStart)
    except DataNotReady as error:
        raise SystemExit(str(error))

    spaces['Price'] = AnalysePriceClusters(options.interval, trainLength, testStart=testStart)

    PrintReport(options.interval, trainLength, testStart, spaces)

    if options.excel:

        path = f"ExcelData/clusters_{options.interval}.xlsx"
        os.makedirs("ExcelData", exist_ok=True)

        try:
            SaveIndicatorWorkbook(path, *AnalyseIndicators(options.interval, trainLength, testStart, spaces))
        except PermissionError:
            raise SystemExit(f"The workbook was not saved, {path} is open in another program or can not be written")

        print(f"\nExcel: {path}")


if __name__ == "__main__":
    main()
