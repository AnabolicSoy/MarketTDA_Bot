"""An update only adds the rows of the new candles. The tables have to be the ones of a complete processing."""
import os

import numpy as np
import pytest

from conftest import make_candles

STEPS = {"1d": 86_400_000, "1h": 3_600_000, "15m": 900_000}
DAY, HOUR = STEPS["1d"], STEPS["1h"]
END = 361 * DAY  # a monday, so a whole week ends with it
COUNTS = {"1d": 350, "1h": 32 * 24, "15m": 9 * 96}  # more than the rows that an update reads again
CANDLES = {interval: [row[:-1] + [END - count * STEPS[interval] + row[-1]]
                      for row in make_candles(count, STEPS[interval], seed)]
           for seed, (interval, count) in enumerate(COUNTS.items())}
BY_INTERVAL = ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis")
TABLES = [f"{name}_{interval}_s" for interval in STEPS for name in BY_INTERVAL] + [
    "nestedVertexComputation_1h_15min_s", "persistenceDistance_1d", "persistenceDistance_1w"]


@pytest.fixture
def market(oracle, monkeypatch):
    """The program with the candles that ended some days before the last ones."""
    read = []
    for interval, function in list(oracle.ZERO_ORDER_INDICATORS.items()):
        monkeypatch.setitem(oracle.ZERO_ORDER_INDICATORS, interval,
                            lambda rows, function=function, interval=interval: read.append((interval, len(rows))) or function(rows))
    nested = oracle.dpm.nestedVertexComputation_1h_to_15m
    monkeypatch.setattr(oracle.dpm, "nestedVertexComputation_1h_to_15m", lambda rows, *rest: read.append(("nested", len(rows))) or nested(rows, *rest))
    oracle.read = read
    for interval in STEPS:
        oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    monkeypatch.setattr(oracle.tpm, "computeCloudDistances", lambda previous, current: [float(previous.sum()), float(current.sum()), 0, 0, 0, 0])
    return oracle


def download(oracle, until, intervals=tuple(STEPS), since=0):
    """Adds the candles that ended until that moment, as an import does."""
    with oracle.dsh.dataBase:
        for interval in intervals:
            stored = {row[0] for row in oracle.dsh.GetDataArray_SQL(f"rawData_{interval}_s", "openTime")}
            oracle.dsh.InsertRows(f"rawData_{interval}_s", [
                row for row in CANDLES[interval] if row[-1] >= since and row[-1] + STEPS[interval] <= until and row[-1] not in stored])


def update(oracle, until, **which):
    download(oracle, until, **which)
    oracle.read.clear()
    oracle.ProcessAllData(onlyNew=True)


def tables(oracle):
    return {table: oracle.dsh.GetDataArray_SQL_AllCols(table) for table in TABLES}


def assert_complete(oracle):
    """The tables are the ones that "Clear and Process Raw Data" gives with the same candles."""
    stored = tables(oracle)
    oracle.ProcessAllData()
    assert {table: len(rows) for table, rows in stored.items()} == {table: len(rows) for table, rows in tables(oracle).items()}
    assert stored == tables(oracle)


@pytest.mark.parametrize("later", [0, 1, 4, 3 * 96 + 7])  # candles of 15m
def test_update_only_calculates_the_new_candles(market, later):
    download(market, END - 4 * DAY)
    market.ProcessAllData()
    update(market, END - 4 * DAY + later * STEPS["15m"])
    new = {"1d": later // 96, "1h": later // 4, "15m": later, "nested": later // 4}
    assert dict(market.read) == {name: count + 300 for name, count in new.items()}
    assert_complete(market)
    assert dict(market.read)["1h"] == 28 * 24 + new["1h"]  # and that button calculates all of them


def test_many_updates_in_a_row_leave_the_same_tables(market):
    download(market, END - 3 * DAY)
    market.ProcessAllData()
    for hours in (1, 2, 4, 9, 23, 24, 25, 72):
        update(market, END - 3 * DAY + hours * HOUR)
    assert max(rows for _, rows in market.read) == 300 + 47 * 4
    assert len(market.dsh.GetDataArray_SQL_AllCols("persistenceDistance_1w")) == 3
    assert_complete(market)


def test_first_update_after_a_long_time(market):
    download(market, END - 7 * DAY, since=END - 8 * DAY)
    market.ProcessAllData()
    update(market, END)
    assert_complete(market)


def test_stop_of_the_exchange_inside_the_new_candles(market, monkeypatch):
    download(market, END - 3 * DAY)
    market.ProcessAllData()
    stop = range(END - 2 * DAY + 10 * HOUR + STEPS["15m"], END - 2 * DAY + 12 * HOUR)  # 11:00 has no candle and 10:00 only one of 15m
    monkeypatch.setitem(CANDLES, "1h", [row for row in CANDLES["1h"] if row[-1] not in stop])
    monkeypatch.setitem(CANDLES, "15m", [row for row in CANDLES["15m"] if row[-1] not in stop])
    for until in (END - 2 * DAY + 13 * HOUR, END - DAY, END):
        update(market, until)
    assert [row[0] for row in market.dsh.GetDataArray_SQL_AllCols("persistenceDistance_1d")] == [END - x * DAY for x in (7, 6, 5, 4, 3)]
    assert_complete(market)


def test_first_processing_of_an_update_has_all_the_candles(market):
    update(market, END)
    assert dict(market.read) == {**COUNTS, "nested": COUNTS["1h"]}
    assert_complete(market)


def older_candles(oracle):
    download(oracle, END - 2 * DAY)


def older_candles_of_15m(oracle):
    download(oracle, END - 2 * DAY, ["15m"])


def closed_between_two_tables(oracle):
    oracle.dsh.DeleteLibrary_SQL("operatorAnalysis_15m_s")


def closed_before_the_last_table(oracle):
    oracle.dsh.DeleteLibrary_SQL("nestedVertexComputation_1h_15min_s")


def other_values(oracle):  # from a version of the program with another formula
    with oracle.dsh.dataBase:
        oracle.dsh.dataBase.execute("UPDATE proc_Ord1_Data_1h_s SET EDP = EDP * 2")


def stored_twice(oracle, names=BY_INTERVAL):  # by two windows of an old version of the program
    with oracle.dsh.dataBase:
        for name in names:
            oracle.dsh.InsertRows(f"{name}_1d_s", oracle.dsh.GetDataArray_SQL_AllCols(f"{name}_1d_s"))


def one_table_stored_twice(oracle):
    stored_twice(oracle, ["secondOrderDelta"])


@pytest.mark.parametrize("change", [older_candles, older_candles_of_15m, closed_between_two_tables, closed_before_the_last_table,
                                    other_values, stored_twice, one_table_stored_twice])
def test_rows_that_do_not_belong_to_the_candles_are_calculated_again(market, change):
    download(market, END - 2 * DAY, since=END - 6 * DAY)
    market.ProcessAllData()
    change(market)
    download(market, END, since=END - 6 * DAY)
    before = tables(market)
    assert not market.AddNewRows(lambda: None)
    assert tables(market) == before
    market.ProcessAllData(onlyNew=True)
    assert_complete(market)


def test_hours_get_the_15m_candles_that_came_later(market):
    download(market, END - 4 * DAY)
    download(market, END - 2 * DAY, ["1h"])  # "Add Raw Data" of one interval
    market.ProcessAllData()
    update(market, END - 2 * DAY + HOUR)
    assert_complete(market)


def test_hours_that_came_later_than_their_15m_candles_are_complete(market):
    download(market, END - 6 * DAY, ["1d", "1h"])
    download(market, END - 4 * DAY, ["15m"], since=END - 5 * DAY)
    market.ProcessAllData()
    update(market, END - 4 * DAY + HOUR)
    assert_complete(market)


@pytest.mark.parametrize("missing", list(STEPS))
def test_update_without_the_candles_of_one_interval(market, missing):
    intervals = [interval for interval in STEPS if interval != missing]
    download(market, END - DAY, intervals)
    market.ProcessAllData()
    update(market, END - HOUR, intervals=intervals)
    assert_complete(market)
    update(market, END)  # its first ones
    assert_complete(market)


@pytest.mark.parametrize("table", ["proc_Ord0_Data_1d_s", "operatorAnalysis_15m_s", "nestedVertexComputation_1h_15min_s",
                                   "persistenceDistance_1d", "persistenceDistance_1w"])
def test_closing_the_window_in_the_middle_of_an_update_loses_nothing(market, monkeypatch, table):
    download(market, END - 3 * DAY)
    market.ProcessAllData()
    before, insert = tables(market), market.dsh.InsertRows

    def close(name, rows):
        insert(name, rows)
        if name == table:
            raise SystemExit

    monkeypatch.setattr(market.dsh, "InsertRows", close)
    with pytest.raises(SystemExit):
        update(market, END)
    monkeypatch.setattr(market.dsh, "InsertRows", insert)
    if table.startswith("persistence"):
        assert tables(market)[table] == before[table]  # the indicators are already complete
    else:
        assert tables(market) == before
    update(market, END)
    assert max(rows for _, rows in market.read) < 600
    assert_complete(market)


def test_topology_of_an_update_only_reads_since_the_last_known_period(market, monkeypatch):
    download(market, END - 2 * DAY)
    market.ProcessAllData()
    compute, read = market.tpm.computePeriodDistances, []
    monkeypatch.setattr(market.tpm, "computePeriodDistances", lambda openTimes, *rest: read.append(openTimes) or compute(openTimes, *rest))
    update(market, END - DAY)
    assert [(times[0], len(times)) for times in read] == [(END - 3 * DAY, 2 * 96), (END - 14 * DAY, 13 * 24)]
    update(market, END)
    assert [(times[0], len(times)) for times in read[2:]] == [(END - 2 * DAY, 2 * 96), (END - 14 * DAY, 14 * 24)]
    assert market.dsh.GetDataArray_SQL("meta_PDD_1d", "dataCount") == [(7,)]
    assert market.dsh.GetDataArray_SQL("meta_PDD_1w", "dataCount") == [(3,)]
    assert_complete(market)


# ---- the predictions read the last rows only

@pytest.fixture
def processed(market, monkeypatch):
    download(market, END)
    market.ProcessAllData()
    models = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "NN")
    monkeypatch.setattr(market.nnm, "fileAdress", models + "/")
    return market


@pytest.mark.parametrize("interval, types", [("1h", ["V", "Q", "T"]), ("1h", ["R", "P0", "P1", "S", "O", "N", "B", "W1"]),
                                             ("15m", ["V", "T", "P0", "W2"]), ("1d", ["V", "T", "S"])])
def test_last_rows_of_the_inputs_are_the_ones_of_the_whole_table(processed, interval, types):
    whole, last = processed.nnm.LoadInputTable(interval, types), processed.nnm.LoadInputTable(interval, types, last=170)
    assert len(whole) == COUNTS[interval] and len(last) == 170
    assert np.array_equal(last[-3:], whole[-3:], equal_nan=True)  # the longest mean is of 168 candles
    assert np.isfinite(last[-3:]).all()


PREDICTIONS = [("PredictNextCandle", "DHL_1h_Q"), ("PredictNextCandle", "DHL_1h_V"), ("PredictNextCandle", "DHL_15m_V"),
               ("PredictNextCandle", "DP_1h"), ("PredictNextDay",)]


@pytest.mark.parametrize("function, model", [(name, model) for name, *model in PREDICTIONS])
def test_prediction_reads_the_last_candles_only(processed, monkeypatch, function, model):
    nnm, read, load, lengths = processed.nnm, processed.dsh.ReadRows, processed.nnm.LoadInputTable, []
    monkeypatch.setattr(processed.dsh, "ReadRows", lambda query: [lengths.append(len(rows)) or rows for rows in [read(query)]][0])
    prediction = getattr(nnm, function)(*model)
    assert max(lengths) <= 4 * 169
    monkeypatch.setattr(nnm, "LoadInputTable", lambda *args, last: load(*args)[-last:])
    assert getattr(nnm, function)(*model) == prediction
    assert max(lengths) >= 32 * 24


@pytest.mark.parametrize("function, model, table", [
    ("PredictNextCandle", ["DHL_1h_V"], "proc_Ord0_Data_1h_s"), ("PredictNextCandle", ["DP_1h"], "secondOrderDelta_1h_s"),
    ("PredictNextDay", [], "proc_Ord0_Data_1h_s")])
def test_prediction_refuses_tables_that_do_not_have_the_last_candle(processed, function, model, table):
    with processed.dsh.dataBase:
        processed.dsh.dataBase.execute(f"DELETE FROM {table} WHERE rowid = (SELECT MAX(rowid) FROM {table})")
    with pytest.raises(ValueError, match="processed data does not match the candles"):
        getattr(processed.nnm, function)(*model)


def test_invalid_value_in_the_last_candles_is_not_taken_for_too_few_candles(processed):
    with processed.dsh.dataBase:
        processed.dsh.dataBase.execute("UPDATE proc_Ord0_Data_1h_s SET DHL = NULL WHERE rowid = (SELECT MAX(rowid) - 50 FROM proc_Ord0_Data_1h_s)")
    with pytest.raises(ValueError, match="latest candles have invalid values"):
        processed.nnm.PredictNextCandle("DHL_1h_V")


def test_prediction_with_past_candles_has_their_complete_means(processed, monkeypatch):
    nnm = processed.nnm
    monkeypatch.setattr(nnm, "ReadMetaData", lambda name: {
        "modelTimeInerval": "1h", "dataType_Array": ["V"], "regressionMod": 2, "outputIndex_Array": ["DP"]})
    monkeypatch.setattr(nnm, "PredictSamples", lambda name, X: X[:, -1:])  # the longest mean of the oldest candle
    assert nnm.PredictNextCandle("m") == {"DP": nnm.LoadInputTable("1h", ["V"])[-3][-1]}
