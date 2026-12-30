import os
import re
import shutil

import numpy as np
import openpyxl
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

import clusterAnalysisModule as cam
import dataSourceHandler as dsh
import NeuralNetModule as nnm


def blobs(count, centers, seed=0):
    """Rows cycling through well separated centers: row i belongs to center i % len(centers)."""
    rng = np.random.default_rng(seed)
    return np.array([rng.normal(centers[i % len(centers)], 0.1) for i in range(count)])


THREE = [(0, 0), (10, 0), (0, 10)]


# ---- FitClusters / AssignClusters

def test_number_of_clusters_is_found_from_the_data():
    data = blobs(90, THREE)
    model = cam.FitClusters(data)
    labels = cam.AssignClusters(model, data)
    assert len(model["centroids"]) == 3
    for i in range(3):
        assert set(labels[i::3]) == {labels[i]}
    assert len(set(labels[:3])) == 3


def test_up_to_eight_clusters_can_be_found():
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    assert len(cam.FitClusters(blobs(160, corners))["centroids"]) == 8


def test_number_of_clusters_comes_from_the_whole_period(monkeypatch):
    # The scores use a sample of the candles, and here the second group only appears near the end
    monkeypatch.setattr(cam, "SILHOUETTE_SAMPLE", 100)
    data = np.vstack([blobs(150, [(0, 0)]), blobs(50, [(10, 10)])])
    assert np.bincount(cam.AssignClusters(cam.FitClusters(data), data)).tolist() == [150, 50]


def test_finding_the_clusters_does_not_leave_the_app_with_one_thread():
    with threadpool_limits(2):
        cam.FitClusters(blobs(90, THREE))
        assert {library["num_threads"] for library in threadpool_info()} == {2}


@pytest.mark.parametrize("sizes", [(20, 40, 60), (60, 20, 40), (40, 60, 20)])
def test_clusters_are_numbered_from_the_largest_to_the_smallest(sizes):
    # With any other order a few new candles are enough to swap the numbers
    data = np.vstack([blobs(size, [center]) for size, center in zip(sizes, THREE)])
    labels = cam.AssignClusters(cam.FitClusters(data), data)
    assert np.bincount(labels).tolist() == [60, 40, 20]


def test_new_candles_get_the_nearest_cluster():
    data = blobs(90, THREE)
    model = cam.FitClusters(data)
    known = cam.AssignClusters(model, data)
    assert cam.AssignClusters(model, [(9, 1), (1, 9)]).tolist() == [known[1], known[2]]


def test_scale_of_a_column_does_not_change_the_clusters():
    data = blobs(90, THREE)
    scaled = data * [1, 100000]
    labels = cam.AssignClusters(cam.FitClusters(data), data)
    assert cam.AssignClusters(cam.FitClusters(scaled), scaled).tolist() == labels.tolist()


@pytest.mark.parametrize("bad", [None, float("inf"), float("nan")])
def test_invalid_candles_are_not_fitted_and_have_no_cluster(bad):
    data = blobs(90, THREE)
    dirty = [list(row) for row in data] + [[bad, 0]]
    model = cam.FitClusters(dirty)
    np.testing.assert_array_equal(model["mean"], cam.FitClusters(data)["mean"])
    labels = cam.AssignClusters(model, dirty)
    assert labels[-1] == -1
    assert (labels[:-1] >= 0).all()


def test_one_extreme_candle_does_not_take_a_cluster_for_itself():
    data = np.vstack([blobs(200, [(0, 0), (10, 0)]), [[5, 100000]]])
    labels = cam.AssignClusters(cam.FitClusters(data), data)
    assert np.bincount(labels).min() > 1


def test_one_extreme_value_does_not_hide_the_differences_of_its_column():
    # It would make the scale of the column so large that the other candles would look alike in it
    rng = np.random.default_rng(0)
    data = np.column_stack([rng.uniform(0, 1, 200), rng.normal(0, 0.1, 200) + np.arange(200) % 2 * 10])
    data[0, 1] = -1e6
    labels = cam.AssignClusters(cam.FitClusters(data), data)
    assert set(labels[2::2]).isdisjoint(labels[1::2])


def test_constant_column_is_harmless():
    data = np.column_stack([blobs(90, THREE), np.full(90, 7.0)])
    assert len(cam.FitClusters(data)["centroids"]) == 3


def test_too_few_valid_candles_is_an_error():
    data = blobs(9, THREE).tolist() + [[None, 1]] * 50
    assert len(cam.FitClusters(data)["centroids"]) == 3
    with pytest.raises(ValueError, match="only 8 valid candles to cluster, more than 8 are needed"):
        cam.FitClusters(data[1:])


# ---- TransitionMatrix

def test_transition_probabilities_go_from_row_to_next_column():
    counts, probabilities = cam.TransitionMatrix([0, 1, 0, 0, 1], 2)
    assert counts.tolist() == [[1, 2], [1, 0]]
    np.testing.assert_allclose(probabilities, [[1 / 3, 2 / 3], [1, 0]])


def test_transitions_through_candles_without_cluster_are_skipped():
    counts, _ = cam.TransitionMatrix([0, -1, 1, 1], 2)
    assert counts.tolist() == [[0, 0], [0, 1]]


@pytest.mark.filterwarnings("error")
def test_cluster_never_left_has_unknown_probabilities():
    _, probabilities = cam.TransitionMatrix([0, 0, 1], 2)
    assert np.isnan(probabilities[1]).all()


# ---- NextPriceChange

def test_price_change_is_the_one_of_the_next_candle():
    # changes[i] is the change from candle i to candle i + 1; the last candle has none
    result = cam.NextPriceChange([0, 1, 0, 1, 0], [0.1, -0.2, 0.3, -0.4], 2, 2)
    np.testing.assert_allclose(result["mean"], [0.2, -0.3])
    assert result["size"].tolist() == [2, 2]


def test_price_change_has_its_standard_error_and_its_size_in_any_direction():
    result = cam.NextPriceChange([0, 1, 0, 1, 0], [0.1, -0.2, 0.3, -0.4], 2, 2)
    np.testing.assert_allclose(result["error"], [0.1, 0.1])  # deviation of 0.1414 over the root of 2 candles
    np.testing.assert_allclose(result["amplitude"], [0.2, 0.3])


@pytest.mark.filterwarnings("error")  # numpy would warn in the middle of the report
def test_price_change_counts_the_rises_among_the_candles_that_moved():
    result = cam.NextPriceChange([0, 0, 0, 0, 1, 1], [0.1, 0.0, -0.2, 0.3, 0.0, 0.0], 2, 2)
    assert result["rises"][0] == pytest.approx(2 / 3)
    assert np.isnan(result["rises"][1])  # the price never moved


def test_small_clusters_have_no_average_change():
    result = cam.NextPriceChange([0, 0, 0, 1, 0], [0.1, 0.1, 0.1, 0.9], 2, 2)
    assert result["mean"][0] == pytest.approx(0.1)
    assert np.isnan(result["mean"][1])
    assert result["size"].tolist() == [3, 1]
    assert np.isnan([result["error"][1], result["amplitude"][1], result["rises"][1]]).all()


def test_small_clusters_are_the_ones_below_the_minimum_of_the_module():
    count = cam.MIN_CLUSTER_SIZE
    result = cam.NextPriceChange([0] * count + [1] * (count - 1), [0.1] * (2 * count - 1), 2)
    assert np.isnan(result["mean"]).tolist() == [False, True]


# ---- AnalyseClusters

def fill(count=120):
    rng = np.random.default_rng(3)
    centers = [(0,) * 10, (9,) * 10]
    for table, cols in (("proc_Ord0_Data", 10), ("proc_Ord1_Data", 7), ("secondOrderDelta", 4)):
        dsh.DeleteLibrary_SQL(f"{table}_1h_s")
        dsh.AddData2DArray_SQL(f"{table}_1h_s", blobs(count, [c[:cols] for c in centers]).tolist())
    rows = [row + [i] for i, row in enumerate(rng.uniform(90, 110, (count, 7)).tolist())]
    dsh.DeleteLibrary_SQL("rawData_1h_s")
    dsh.AddData2DArray_SQL("rawData_1h_s", rows)
    return [row[3] for row in rows]


def test_analysis_covers_the_three_spaces():
    close = fill()
    result = cam.AnalyseClusters("1h", 80, minSize=5)
    assert list(result) == ["S0", "S1", "S2"]
    for space in result.values():
        labels = space["labels"]
        assert len(labels) == 120
        np.testing.assert_allclose(space["transitions"], [[0, 1], [1, 0]])
        assert space["transitionCounts"].sum() == space["priceChange"]["size"].sum() == 79  # between 80 candles
        change = np.array(close[1:80]) / np.array(close[:79]) - 1
        assert space["priceChange"]["mean"][labels[0]] == pytest.approx(change[0::2].mean())


def test_analysis_ignores_everything_after_the_training_period():
    fill()
    before = cam.AnalyseClusters("1h", 80, minSize=5)
    for table in ("rawData", "proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta"):
        column = dsh.cursor.execute(f"PRAGMA table_info({table}_1h_s)").fetchall()[3][1]
        dsh.cursor.execute(f"UPDATE {table}_1h_s SET {column} = {column} + 500 WHERE rowid IN "
                           f"(SELECT rowid FROM {table}_1h_s ORDER BY rowid LIMIT -1 OFFSET 80)")
    after = cam.AnalyseClusters("1h", 80, minSize=5)
    for name in before:
        for key in ("low", "high", "mean", "std", "centroids"):
            np.testing.assert_array_equal(before[name]["model"][key], after[name]["model"][key])
        np.testing.assert_array_equal(before[name]["transitions"], after[name]["transitions"])
        np.testing.assert_array_equal(before[name]["priceChange"]["mean"], after[name]["priceChange"]["mean"])


def test_analysis_of_the_test_period_uses_only_its_candles():
    close = fill()
    trainingOnly = cam.AnalyseClusters("1h", 80, minSize=5)
    result = cam.AnalyseClusters("1h", 80, minSize=5, testStart=100)
    change = np.array(close[101:]) / np.array(close[100:-1]) - 1
    for name, space in result.items():
        test = space["test"]
        assert test["transitionCounts"].sum() == test["priceChange"]["size"].sum() == 19
        assert test["priceChange"]["mean"][space["labels"][100]] == pytest.approx(change[0::2].mean())
        np.testing.assert_array_equal(space["transitionCounts"], trainingOnly[name]["transitionCounts"])
        np.testing.assert_array_equal(space["priceChange"]["mean"], trainingOnly[name]["priceChange"]["mean"])


# ---- Data that is not ready

TABLES = ("rawData", "proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta")


@pytest.mark.parametrize("interval", ["1d", "1h", "15m"])
def test_report_without_candles_says_to_import_them(interval):
    for table in TABLES:
        dsh.DeleteLibrary_SQL(f"{table}_{interval}_s")
    with pytest.raises(SystemExit, match=f"^import the {interval} candles first$"):
        cam.main(["--interval", interval])


def test_report_of_candles_without_time_says_to_import_them():
    # Old versions did not keep the time of each candle
    fill(600)
    dsh.cursor.execute("BEGIN")
    dsh.cursor.execute("ALTER TABLE rawData_1h_s RENAME COLUMN openTime TO number")
    try:
        with pytest.raises(SystemExit, match="^import the 1h candles first$"):
            cam.main(["--interval", "1h"])
    finally:
        dsh.dataBase.rollback()


@pytest.mark.parametrize("table", TABLES)
def test_report_of_candles_not_processed_says_to_process_them(table):
    fill(600)
    dsh.cursor.execute(f"DELETE FROM {table}_1h_s WHERE rowid = (SELECT MAX(rowid) FROM {table}_1h_s)")
    with pytest.raises(SystemExit, match='^processed data does not match the candles, run "Clear and Process Raw Data"$'):
        cam.main(["--interval", "1h"])


def test_clusters_never_get_the_price_changes_of_other_candles():
    # With one candle less, each price change would belong to the candle before
    fill()
    dsh.cursor.execute("DELETE FROM rawData_1h_s WHERE rowid = (SELECT MIN(rowid) FROM rawData_1h_s)")
    with pytest.raises(ValueError, match="processed data does not match the candles"):
        cam.AnalyseClusters("1h", 80, minSize=5)


@pytest.mark.parametrize("count, message", [
    (1, "^only 0 candles have all the indicators, too few for a training and a test period$"),
    (5, "^only 3 candles have all the indicators, too few for a training and a test period$"),
    (6, "^only 4 valid candles to cluster, more than 8 are needed$"),
])
def test_report_of_too_few_candles_says_so(count, message):
    fill(count)
    with pytest.raises(SystemExit, match=message):
        cam.main(["--interval", "1h"])


# ---- Price sorted clusters

CYCLE = [0.03, -0.05, 0.0, 0.05, -0.03]  # groups 3, 0, 2, 4 and 1


def test_price_clusters_go_from_the_largest_falls_to_the_largest_rises():
    limits = cam.PriceLimits(CYCLE * 4, 21)
    assert cam.PriceClusters(CYCLE * 4, limits).tolist() == [-1] + [3, 0, 2, 4, 1] * 4  # the first candle has no change


def test_price_clusters_have_the_same_number_of_training_candles():
    changes = np.random.default_rng(0).normal(size=150)
    # 101 training candles have 100 changes
    assert np.bincount(cam.PriceClusters(changes, cam.PriceLimits(changes, 101))[1:101]).tolist() == [20] * 5


def test_price_limits_ignore_everything_after_the_training_period():
    changes = np.random.default_rng(0).normal(size=150)
    # 101 training candles have 100 changes
    np.testing.assert_array_equal(cam.PriceLimits(changes, 101), cam.PriceLimits(changes[:100], 101))
    changed = np.concatenate([changes[:100], changes[100:] * 100])
    np.testing.assert_array_equal(cam.PriceLimits(changed, 101), cam.PriceLimits(changes, 101))


def test_price_cluster_analysis_finds_what_follows_each_group():
    fill(200)
    close = 100 * np.cumprod([1] + [1 + CYCLE[i % 5] for i in range(199)])
    dsh.cursor.executemany("UPDATE rawData_1h_s SET close = ? WHERE openTime = ?", [(c, i) for i, c in enumerate(close)])
    result = cam.AnalysePriceClusters("1h", 101, minSize=5, testStart=150)
    assert len(result["labels"]) == 200
    for period in (result, result["test"]):
        assert period["transitions"].argmax(axis=1).tolist() == [2, 3, 4, 0, 1]
        np.testing.assert_allclose(period["transitions"].max(axis=1), 1)
        np.testing.assert_allclose(period["priceChange"]["mean"], [0.0, 0.03, 0.05, -0.05, -0.03], atol=1e-9)
    assert result["test"]["transitionCounts"].sum() == 49


# ---- Training compared with test

@pytest.mark.parametrize("training, test, direction", [
    ((0.3, 0.1), (0.5, 0.2), 1),
    ((-0.3, 0.1), (-0.5, 0.2), -1),
    ((0.3, 0.1), (-0.5, 0.2), 0),        # the other way in the test period
    ((0.15, 0.1), (0.5, 0.2), 0),        # may be chance in training
    ((0.3, 0.1), (0.3, 0.2), 0),         # may be chance in the test period
    ((np.nan, np.nan), (0.5, 0.2), 0),   # too small a cluster
])
def test_direction_is_only_confirmed_when_both_periods_agree_beyond_chance(training, test, direction):
    training, test = ({"mean": np.array([mean]), "error": np.array([error])} for mean, error in (training, test))
    assert cam.ConfirmedDirection(training, test).tolist() == [direction]


def test_periods_are_the_ones_of_a_model(create):
    fill()
    # The first samples are lost, so the periods are not just shares of the candles
    dsh.cursor.execute("UPDATE secondOrderDelta_1h_s SET close_SOD = NULL WHERE rowid IN "
                       "(SELECT rowid FROM secondOrderDelta_1h_s ORDER BY rowid LIMIT 15)")
    inputs = create("m", ["P0", "S"])
    training, _, test = nnm.SplitByTime(len(inputs))
    trainLength, testStart = cam.NetPeriods("1h")
    candles = dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s")
    np.testing.assert_array_equal(inputs[training][-1][:10], candles[trainLength - 1])
    np.testing.assert_array_equal(inputs[test][0][:10], candles[testStart])


def test_report_shows_training_next_to_test(capsys):
    fill(600)
    cam.main([])
    report = capsys.readouterr().out
    assert "Excel" not in report  # only when asked for
    # 598 samples : candles 1 to 598. The training part ends in candle 419 and the test part starts in candle 509
    assert "1h: clusters fitted on the first 420 candles, test on the 91 candles from 509 on" in report
    assert all(f"{space}: 2 clusters" in report for space in cam.SPACES)
    natural = report[:report.index("Price: ")]
    assert natural.count("0% -> 0%") == natural.count("100% -> 100%") == 6  # each cluster always goes to the other one


def test_report_uses_the_periods_of_the_net(monkeypatch):
    shown = []
    monkeypatch.setattr(cam, "PrintReport", lambda *values: shown.append(values))
    fill(600)
    cam.main([])
    (interval, trainLength, testStart, spaces), = shown
    assert (interval, trainLength, testStart) == ("1h", 420, 509)
    assert list(spaces) == ["S0", "S1", "S2", "Price"]
    # The first candle has no price change, so it is in no price cluster
    assert [space["transitionCounts"].sum() for space in spaces.values()] == [419, 419, 419, 418]
    assert [space["test"]["transitionCounts"].sum() for space in spaces.values()] == [90] * 4


def test_report_has_each_value_in_its_column(capsys):
    def period(**values):
        return {name: np.array(value) for name, value in values.items()}

    fill(20)
    space = {
        "labels": np.array([0, 1] * 10),
        "transitions": np.array([[0.9, 0.1], [0.3, 0.7]]),
        "priceChange": period(size=[30, 10], amplitude=[0.011, 0.022], rises=[0.51, 0.49],
                              mean=[0.002, -0.001], error=[0.0005, 0.0002]),
        "test": {
            "transitions": np.array([[0.8, 0.2], [0.4, 0.6]]),
            "priceChange": period(size=[6, 4], amplitude=[0.013, 0.024], rises=[0.53, 0.47],
                                  mean=[0.003, -0.004], error=[0.0007, 0.0009]),
        },
    }
    cam.PrintReport("1h", 14, 17, {"S0": space, "S1": {**space, "labels": np.array([1, 0] * 10)}})
    report = [re.split(r"\s{2,}", line.strip()) for line in capsys.readouterr().out.splitlines()]
    start = report.index(["cluster", "candles", "up or down", "rises", "average", "margin", "direction"])
    assert report[start + 1:start + 6] == [
        ["0", "75% -> 60%", "1.100% -> 1.300%", "51% -> 53%", "0.200% -> 0.300%", "0.100% -> 0.140%", "up"],
        ["1", "25% -> 40%", "2.200% -> 2.400%", "49% -> 47%", "-0.100% -> -0.400%", "0.040% -> 0.180%", "down"],
        ["to", "0", "1"],
        ["from 0", "90% -> 80%", "10% -> 20%"],
        ["from 1", "30% -> 40%", "70% -> 60%"],
    ]
    assert report[-2:] == [
        ["S0: cluster 1, next one: 1 70%, 0 30%, usual size of the change: 2.200%"],
        ["S1: cluster 0, next one: 0 90%, 1 10%, usual size of the change: 1.100%"],
    ]


def test_report_confirms_a_planted_direction(capsys):
    fill(600)
    # The price rises 10% after each candle of one cluster and falls 9.091% after each one of the other
    dsh.cursor.execute("UPDATE rawData_1h_s SET close = 100 + 10 * (rowid % 2)")
    cam.main(["--interval", "1h"])
    clusters = [line for line in capsys.readouterr().out.splitlines() if line.endswith((" up", " down"))]
    assert len(clusters) == 8  # two in each space and the two price groups that exist
    for line in clusters:
        assert ("-9.091% -> -9.091%" in line) == line.endswith("down")


def test_report_ends_with_the_cluster_of_the_last_candle(capsys):
    fill(600)
    dsh.cursor.execute("UPDATE rawData_1h_s SET openTime = 1797868800000 + (rowid - (SELECT MAX(rowid) FROM rawData_1h_s)) * 3600000")
    cam.main(["--interval", "1h"])
    report = capsys.readouterr().out
    assert "Last candle: 2026-12-21 16:00 UTC" in report
    for name, model in cam.FitClusterSpaces("1h", 420).items():
        last = cam.AssignClusters(model, dsh.GetDataArray_SQL_AllCols(cam.SPACES[name] + "1h_s"))[-1]
        assert f"{name}: cluster {last}, next one: {1 - last} 100%, {last} 0%" in report


def test_report_includes_the_price_sorted_clusters(capsys):
    close = fill(600)
    cam.main(["--interval", "1h"])
    report = capsys.readouterr().out
    change = np.array(close[1:]) / np.array(close[:-1]) - 1
    limits = cam.PriceLimits(change, 420)
    assert "Price: 5 clusters, from the largest falls to the largest rises, limits " + ", ".join(f"{x:.3%}" for x in limits) in report
    assert f"Price: cluster {cam.PriceClusters(change, limits)[-1]}, next one: " in report


def test_report_says_when_the_last_candle_has_no_cluster(capsys):
    fill(600)
    dsh.cursor.execute("UPDATE proc_Ord1_Data_1h_s SET EDP = NULL WHERE rowid = "
                       "(SELECT MAX(rowid) FROM proc_Ord1_Data_1h_s)")
    cam.main(["--interval", "1h"])
    report = capsys.readouterr().out
    assert "S1: without a cluster" in report
    assert "S1: cluster" not in report


# ---- Correlation matrix and standard deviation of each cluster

def test_correlation_pairs_the_indicators_with_the_ones_of_the_next_candle():
    a = np.random.default_rng(0).normal(size=201)
    b = np.concatenate([[0], a[:-1]])  # the b of a candle is the a of the one before
    values = np.column_stack([a, b])
    correlation, _, pairs = cam.NextCandleCorrelation(values, np.ones(201, bool), 20)
    assert pairs == 200
    assert correlation[0, 1] == pytest.approx(1)
    np.testing.assert_allclose(correlation, np.corrcoef(values[:-1].T, values[1:].T)[:2, 2:])


def test_correlation_uses_only_the_selected_candles():
    selected = np.random.default_rng(0).random(200) < 0.5
    # The next value repeats the one of a selected candle and is the opposite of any other
    values = np.cumprod([1.0, *np.where(selected, 1, -1)])[:, None]
    selected = np.append(selected, False)
    assert cam.NextCandleCorrelation(values, selected, 20)[0] == pytest.approx(1)
    correlation, _, pairs = cam.NextCandleCorrelation(values, ~selected, 20)
    assert correlation == pytest.approx(-1)
    assert pairs == (~selected).sum() - 1  # the last candle has no next one


def test_correlation_skips_invalid_candles_and_does_not_know_constant_indicators():
    values = np.column_stack([np.random.default_rng(0).normal(size=50), np.full(50, 0.1)])
    values[20] = np.nan
    correlation, margin, pairs = cam.NextCandleCorrelation(values, np.ones(50, bool), 10)
    assert pairs == 47  # without the pairs 19-20 and 20-21
    for matrix in (correlation, margin):
        assert np.isfinite(matrix[0, 0])
        assert np.isnan(matrix[[0, 1, 1], [1, 0, 1]]).all()


def test_correlation_does_not_depend_on_the_units():
    values = np.random.default_rng(0).normal(size=(100, 2))
    expected = cam.NextCandleCorrelation(values, np.ones(100, bool), 20)
    for result, same in zip(cam.NextCandleCorrelation(values * [1e-6, 1e6], np.ones(100, bool), 20), expected):
        np.testing.assert_allclose(result, same)


@pytest.mark.parametrize("weeks, quantile", [(2, 12.706), (4, 3.182)])  # of Student's t, one degree less than the weeks
def test_margin_comes_from_how_much_the_weeks_differ(weeks, quantile):
    values = np.random.default_rng(0).normal(size=(10 * weeks - 3, 2))  # the last week is not complete
    correlation, margin, pairs = cam.NextCandleCorrelation(values, np.ones(len(values), bool), 10)
    x, y = values[:-1, 0], values[1:, 1]
    x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    # What each pair adds to the correlation, also through the two deviations
    adds = x * y - correlation[0, 1] * (x ** 2 + y ** 2) / 2
    byWeek = [adds[start:start + 10].sum() for start in range(0, pairs, 10)]
    assert margin[0, 1] == pytest.approx(quantile * np.std(byWeek, ddof=1) * np.sqrt(weeks) / pairs, rel=1e-3)


@pytest.mark.parametrize("kind", ["independent", "slow", "agitated"])
def test_only_one_correlation_in_twenty_passes_the_margin_by_chance(kind):
    rng = np.random.default_rng(0)
    values = rng.normal(size=(4000, 31))
    slow = values.copy()
    for i in range(1, 4000):
        slow[i] += 0.9 * slow[i - 1]
    if kind == "slow":
        values = slow
    elif kind == "agitated":  # calm and agitated times, the same for all the indicators
        values = values * np.exp(0.3 * slow[:, -1:])
    correlation, margin, _ = cam.NextCandleCorrelation(values[:, :30], np.ones(4000, bool), 100)
    unrelated = ~np.eye(30, dtype=bool)
    assert 0.02 < (np.abs(correlation) > margin)[unrelated].mean() < 0.08


def test_margin_of_a_strong_correlation_holds_in_calm_and_agitated_weeks():
    rng = np.random.default_rng(0)
    volatility = np.repeat(np.exp(0.5 * rng.normal(size=60)), 100)[:, None]
    first = rng.normal(size=(6000, 100))
    follows = 0.6 * first + 0.8 * rng.normal(size=(6000, 100))  # each one follows an indicator of the candle before
    values = np.hstack([first * volatility, np.roll(follows * volatility, 1, axis=0)])
    correlation, margin, _ = cam.NextCandleCorrelation(values, np.ones(6000, bool), 100)
    pairs = np.arange(100), np.arange(100, 200)
    assert 0.01 < (np.abs(correlation[pairs] - 0.6) > margin[pairs]).mean() < 0.1


@pytest.mark.parametrize("count, known", [(30, True), (29, False)])
def test_statistics_of_a_cluster_need_a_minimum_of_candles(count, known):
    values = np.random.default_rng(0).normal(size=(60, 2))
    result = cam.IndicatorStatistics(values, np.arange(60) < count, 10, 30)
    assert result["pairs"] == count
    for key in ("std", "correlation", "margin"):
        assert (np.isfinite if known else np.isnan)(result[key]).all()


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("count", [0, 1])
def test_a_single_pair_of_candles_or_none_has_no_correlation(count):
    values = np.random.default_rng(0).normal(size=(50, 2))
    correlation, margin, pairs = cam.NextCandleCorrelation(values, np.arange(50) < count, 10)
    assert pairs == count
    assert np.isnan(correlation).all() and np.isnan(margin).all()


@pytest.mark.filterwarnings("error")
def test_correlation_has_no_margin_in_a_single_week():
    values = np.random.default_rng(0).normal(size=(100, 2))
    correlation, margin, _ = cam.NextCandleCorrelation(values, np.ones(100, bool), 100)
    assert np.isfinite(correlation).all() and np.isnan(margin).all()


@pytest.mark.parametrize("training, test, holds", [
    ((0.5, 0.2), (0.4, 0.2), True),
    ((-0.5, 0.2), (-0.4, 0.2), True),
    ((0.5, 0.2), (-0.4, 0.2), False),    # the other way in the test period
    ((0.15, 0.2), (0.4, 0.2), False),    # may be chance
    ((0.5, 0.2), (0.15, 0.2), False),
    ((0.15, 0.1), (0.15, 0.1), True),
    ((np.nan, np.nan), (0.4, 0.2), False),
    ((0.5, np.nan), (0.4, 0.2), False),  # a single week does not tell what is chance
])
def test_correlation_only_holds_when_both_periods_agree_beyond_chance(training, test, holds):
    training, test = ({"correlation": np.array([[r]]), "margin": np.array([[margin]])} for r, margin in (training, test))
    assert cam.CorrelationHolds(training, test).tolist() == [[holds]]


def test_indicator_table_has_the_three_spaces_limited_by_the_training_period():
    fill()
    dsh.cursor.execute("UPDATE proc_Ord1_Data_1h_s SET EDP = NULL WHERE rowid = "
                       "(SELECT MAX(rowid) FROM proc_Ord1_Data_1h_s)")
    names, values = cam.IndicatorTable("1h", 80)
    assert values.shape == (120, 21)
    assert [names[i] for i in (0, 9, 10, 16, 17, 20)] == ["DHL", "DTC", "AVPT", "EDP", "close_SOD", "makerVolume_SOD"]
    first = np.array(dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s"), dtype=float)
    np.testing.assert_allclose(values[:119, :10], np.clip(first[:119], *np.percentile(first[:80], (1, 99), axis=0)))
    assert np.isnan(values[119]).all()  # a candle with an invalid indicator is not used at all


def test_indicators_are_analysed_for_all_candles_and_for_each_cluster():
    fill(600)
    spaces = cam.AnalyseClusters("1h", 420, testStart=509)
    spaces["Price"] = cam.AnalysePriceClusters("1h", 420, testStart=509)
    names, groups = cam.AnalyseIndicators("1h", 420, 509, spaces)
    assert list(groups) == ["All", "S0 0", "S0 1", "S1 0", "S1 1", "S2 0", "S2 1", *(f"Price {i}" for i in range(5))]
    values = cam.IndicatorTable("1h", 420)[1]
    for period, candles in (("training", slice(0, 420)), ("test", slice(509, 600))):
        labels = spaces["S1"]["labels"][candles]
        for name, selected in (("All", labels >= 0), ("S1 0", labels == 0), ("S1 1", labels == 1)):
            group = groups[name][period]
            np.testing.assert_allclose(group["std"], values[candles][selected].std(axis=0, ddof=1))
            for key, expected in zip(("correlation", "margin"), cam.NextCandleCorrelation(values[candles], selected, 168)):
                np.testing.assert_array_equal(group[key], expected)  # 168 hours in a week
    # The 91 test candles give fewer than 30 to each price group
    assert np.isnan(groups["Price 0"]["test"]["std"]).all() and np.isnan(groups["Price 0"]["test"]["correlation"]).all()
    smaller = cam.AnalyseIndicators("1h", 420, 509, spaces, minSize=5)[1]["Price 0"]["test"]
    assert np.isfinite(smaller["std"]).all() and np.isfinite(smaller["correlation"]).all()


def block(sheet, title):
    """Names of the rows and columns and the values below a title in the first column."""
    rows = list(sheet.iter_rows(values_only=True))
    start = next(i for i, row in enumerate(rows) if row[0] == title)
    columns = [value for value in rows[start][1:] if value is not None]
    body = []
    for row in rows[start + 1:]:
        if row[0] is None:
            break
        body.append(row)
    return [row[0] for row in body], columns, [list(row[1:len(columns) + 1]) for row in body]


def test_workbook_has_the_deviations_and_one_correlation_sheet_per_cluster(capsys):
    fill(600)
    cam.main(["--interval", "1h", "--excel"])
    assert "Excel: ExcelData/clusters_1h.xlsx" in capsys.readouterr().out
    book = openpyxl.load_workbook("ExcelData/clusters_1h.xlsx")
    spaces = cam.AnalyseClusters("1h", 420, testStart=509)
    spaces["Price"] = cam.AnalysePriceClusters("1h", 420, testStart=509)
    names, groups = cam.AnalyseIndicators("1h", 420, 509, spaces)
    assert book.sheetnames == ["STD", *groups]
    assert book["STD"]["A3"].value.endswith("Price 0 has the largest falls and Price 4 the largest rises")
    assert "training percentiles 1 and 99" in book["STD"]["A4"].value
    for title, period in (("Training", "training"), ("Test", "test")):
        rows, columns, values = block(book["STD"], title)
        assert (rows, columns) == (names, list(groups))
        assert values[3][2] == pytest.approx(groups["S0 1"][period]["std"][3])
        rows, columns, values = block(book["S0 1"], title)
        assert rows == columns == names
        np.testing.assert_allclose(np.array(values, dtype=float), groups["S0 1"][period]["correlation"])
    assert {cell for row in block(book["Price 0"], "Test")[2] for cell in row} == {"-"}  # too few candles


def test_only_the_correlations_that_hold_have_a_colour(tmp_path):
    fill(2400)  # the test period needs more than one week
    noise = np.random.default_rng(0).normal(size=2400).tolist()  # the other indicators all follow each other
    dsh.cursor.executemany("UPDATE proc_Ord0_Data_1h_s SET DP = ? WHERE rowid = ? + (SELECT MIN(rowid) FROM proc_Ord0_Data_1h_s)",
                           [(value, i) for i, value in enumerate(noise)])
    names, groups = cam.AnalyseIndicators("1h", 1680, 2040, {})
    cam.SaveIndicatorWorkbook(tmp_path / "x.xlsx", names, groups)
    holds = cam.CorrelationHolds(groups["All"]["training"], groups["All"]["test"])
    assert holds.any() and not holds.all()
    sheet = openpyxl.load_workbook(tmp_path / "x.xlsx")["All"]
    first = next(row[0].row for row in sheet.iter_rows() if row[0].value == "Training") + 1
    coloured = [[sheet.cell(first + i, 2 + j).fill.fill_type == "solid" for j in range(21)] for i in range(21)]
    np.testing.assert_array_equal(coloured, holds)


def test_workbook_colours_are_the_ones_of_its_notes(tmp_path):
    def period(std, correlation, pairs):
        # Only the first indicator has correlations beyond the margin
        matrix = np.vstack([correlation, np.full((3, 4), 0.05)])
        return {"std": np.array(std), "pairs": pairs, "correlation": matrix, "margin": np.full((4, 4), 0.1)}

    def colours(sheet, title):
        first = next(row[0].row for row in sheet.iter_rows() if row[0].value == title) + 1
        return [[cell.fill.fgColor.rgb[2:] if cell.fill.fill_type else None for cell in row[1:]]
                for row in sheet.iter_rows(first, first + 3)]

    grey, blue, red, half = "EFEFEF", "6FB0F2", "EF8480", "AFD0F0"
    groups = {
        "All": {"training": period([1, 1, 1, 1], [0] * 4, 90), "test": period([2, 2, 2, 2], [0] * 4, 30)},
        "S0 0": {"training": period([2, 0.5, 4, 1], [0.5, -0.5, 0.25, 1], 60),
                 "test": period([4, 4, 1, np.nan], [0.25, -0.5, 0.5, 0.5], 20)},
    }
    cam.SaveIndicatorWorkbook(tmp_path / "x.xlsx", list("abcd"), groups)
    book = openpyxl.load_workbook(tmp_path / "x.xlsx")
    # Full blue at twice the deviation of all candles, full red at half of it. All candles are the reference
    assert colours(book["STD"], "Training") == [[None, blue], [None, red], [None, blue], [None, grey]]
    assert colours(book["STD"], "Test") == [[None, blue], [None, blue], [None, red], [None, None]]
    # Full colour at 0.5
    nothing = [[None] * 4] * 3
    assert colours(book["S0 0"], "Training") == [[blue, red, half, blue], *nothing]
    assert colours(book["S0 0"], "Test") == [[half, red, blue, blue], *nothing]
    assert "60 training and 20 test candles" in book["S0 0"]["A1"].value


def test_deviation_without_a_reference_or_of_a_constant_has_no_colour(tmp_path):
    groups = {}
    for name, std in (("All", [0, 1, 0.5]), ("S0 0", [0, 0, 1])):
        period = {"std": np.array(std, float), "pairs": 50, "correlation": np.zeros((3, 3)), "margin": np.ones((3, 3))}
        groups[name] = {"training": period, "test": period}
    cam.SaveIndicatorWorkbook(tmp_path / "x.xlsx", list("abc"), groups)
    sheet = openpyxl.load_workbook(tmp_path / "x.xlsx")["STD"]
    first = next(row[0].row for row in sheet.iter_rows() if row[0].value == "Training") + 1
    fills = [sheet.cell(row, 3).fill for row in range(first, first + 3)]
    assert [fill.fgColor.rgb[2:] if fill.fill_type else None for fill in fills] == [None, None, "6FB0F2"]


def test_workbook_numbers_can_be_compared_along_a_row(tmp_path):
    std = np.array([[1.44e-6, 2.5e-5], [0.00144, 0.5], [0.0144, 0.5], [0.144, 1440], [0, np.nan]])
    groups = {}
    for name, column in zip(("All", "S0 0"), std.T):
        period = {"std": column, "pairs": 50, "correlation": np.full((5, 5), 0.0004), "margin": np.full((5, 5), 0.1)}
        groups[name] = {"training": period, "test": period}
    cam.SaveIndicatorWorkbook(tmp_path / "x.xlsx", list("abcde"), groups)
    book = openpyxl.load_workbook(tmp_path / "x.xlsx")
    first = next(row[0].row for row in book["STD"].iter_rows() if row[0].value == "Training") + 1
    formats = [[cell.number_format for cell in row] for row in book["STD"].iter_rows(first, first + 4, 2, 3)]
    # The same decimals in the whole row, two digits or more of its smallest number
    assert formats == [["0.0E+00"] * 2, ["0.0000"] * 2, ["0.0000"] * 2, ["0.00"] * 2, ["0.00"] * 2]
    assert {cell.number_format for row in book["S0 0"].iter_rows(min_col=2) for cell in row
            if isinstance(cell.value, float)} == {"0.00"}


def test_only_the_names_of_the_indicators_stay_in_view(tmp_path):
    period = {"std": np.ones(2), "pairs": 50, "correlation": np.ones((2, 2)), "margin": np.ones((2, 2))}
    cam.SaveIndicatorWorkbook(tmp_path / "x.xlsx", ["a", "b"], {"All": {"training": period, "test": period}})
    # A frozen first block would leave the title "Training" above the values of the test period
    assert {sheet.freeze_panes for sheet in openpyxl.load_workbook(tmp_path / "x.xlsx")} == {"B1"}


def test_a_cluster_too_small_has_a_sheet_that_says_so(tmp_path):
    unknown = np.full((2, 2), np.nan)
    period = {"std": np.full(2, np.nan), "pairs": 12, "correlation": unknown, "margin": unknown}
    cam.SaveIndicatorWorkbook(tmp_path / "x.xlsx", ["a", "b"], {"S0 1": {"training": period, "test": period}})
    sheet = openpyxl.load_workbook(tmp_path / "x.xlsx")["S0 1"]
    assert "12 training" in sheet["A1"].value
    assert block(sheet, "Training") == (["a", "b"], ["a", "b"], [["-", "-"], ["-", "-"]])


def test_workbook_open_in_another_program_is_explained(monkeypatch):
    fill(600)

    def save(self, path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(openpyxl.Workbook, "save", save)
    with pytest.raises(SystemExit, match="not saved, .*clusters_1h.xlsx is open in another program or can not be written"):
        cam.main(["--interval", "1h", "--excel"])


# ---- Model input

def test_cluster_input_marks_the_cluster_of_each_space():
    fill()
    models = cam.FitClusterSpaces("1h", 80)
    rows = np.array(cam.ClusterInput("1h", models))
    assert rows.shape == (120, 6)
    assert (rows.reshape(120, 3, 2).sum(axis=2) == 1).all()
    labels = cam.AnalyseClusters("1h", 80)["S1"]["labels"]
    assert rows[:, 2:4].argmax(axis=1).tolist() == labels.tolist()


def test_cluster_input_is_all_zero_without_a_cluster():
    fill()
    models = cam.FitClusterSpaces("1h", 80)
    dsh.cursor.execute("UPDATE proc_Ord1_Data_1h_s SET EDP = NULL WHERE rowid = "
                       "(SELECT MAX(rowid) FROM proc_Ord1_Data_1h_s)")
    assert cam.ClusterInput("1h", models)[-1][2:4] == [0, 0]


@pytest.mark.parametrize("table", TABLES[1:])
@pytest.mark.parametrize("rows", [0, 119])
def test_cluster_input_of_candles_not_processed_says_to_process_them(table, rows):
    # Closing the program in the middle of the processing leaves the last tables empty
    fill()
    dsh.cursor.execute(f"DELETE FROM {table}_1h_s WHERE rowid NOT IN (SELECT rowid FROM {table}_1h_s ORDER BY rowid LIMIT {rows})")
    with pytest.raises(cam.DataNotReady, match="Clear and Process Raw Data"):
        cam.FitClusterSpaces("1h", 80)
    with pytest.raises(cam.DataNotReady, match="Clear and Process Raw Data"):
        cam.ClusterInput("1h", {})


def test_saved_clusters_give_the_same_input(tmp_path):
    fill()
    models = cam.FitClusterSpaces("1h", 80)
    path = str(tmp_path / "clusters.npz")
    cam.SaveClusterSpaces(path, models)
    assert cam.ClusterInput("1h", cam.LoadClusterSpaces(path)) == cam.ClusterInput("1h", models)


# ---- CreateNewModel with the cluster input

@pytest.fixture
def create():
    def create(name, types):
        nnm.CreateNewModel(name, [4], "relu", "1h", types, 1, ["DP"], "adam", "mse", "0.01")
        return np.load(f"NN/{name}/Input_Data.npy")

    yield create
    for name in os.listdir("NN"):
        shutil.rmtree(os.path.join("NN", name))


def test_model_input_includes_the_clusters_of_each_candle(create):
    fill()
    plain = create("plain", ["P0"])
    withClusters = create("clusters", ["P0", "C"])
    clusters = np.array(cam.ClusterInput("1h", cam.LoadClusterSpaces("NN/clusters/clusters.npz")))
    # Samples are candles 1 to 118: the current candle first, then the previous one
    np.testing.assert_array_equal(withClusters[:, :10], plain[:, :10])
    np.testing.assert_array_equal(withClusters[:, 10:16], clusters[1:119])
    np.testing.assert_array_equal(withClusters[:, 16:26], plain[:, 10:])
    np.testing.assert_array_equal(withClusters[:, 26:], clusters[0:118])


def test_model_clusters_come_from_the_training_samples_only(create):
    fill()
    create("m", ["P0", "C"])
    saved = cam.LoadClusterSpaces("NN/m/clusters.npz")
    # 70% of the 118 samples are 83, the last one is candle 83
    expected = cam.FitClusterSpaces("1h", 84)
    for name in expected:
        for key in expected[name]:
            np.testing.assert_array_equal(saved[name][key], expected[name][key])


def test_clusters_can_be_the_only_input(create):
    fill()
    assert create("m", ["C"]).shape == (118, 12)


def test_model_without_the_cluster_input_has_no_clusters(create):
    fill()
    create("m", ["P0"])
    assert not os.path.exists("NN/m/clusters.npz")


def test_prediction_uses_the_clusters_the_model_was_created_with(create, monkeypatch):
    fill()
    create("m", ["P0", "C"])
    nnm.TrainModel("m", 1, 32, 5)
    fill(200)
    monkeypatch.setattr(cam, "FitClusterSpaces", None)  # fitting again would change the meaning of the inputs
    clusters = cam.ClusterInput("1h", cam.LoadClusterSpaces("NN/m/clusters.npz"))
    values = dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s")
    row = np.array([[*values[-1], *clusters[-1], *values[-2], *clusters[-2]]])
    assert nnm.PredictNextCandle("m")["DP"] == pytest.approx(nnm.PredictSamples("m", row)[0, 0])
