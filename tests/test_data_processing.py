import math

import numpy as np
import pytest

import dataProcessingModule as dpm
from conftest import make_candles

HOUR = 3_600_000
QUARTER = 900_000

ZERO_ORDER = [dpm.ZeroOrderIndicators_1d, dpm.ZeroOrderIndicators_1h, dpm.ZeroOrderIndicators_15m]

PROCESSED_TABLES = [f"{name}_{interval}_s"
                    for name in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis")
                    for interval in ("1d", "1h", "15m")] + ["nestedVertexComputation_1h_15min_s"]

# 1h row: DHL, DOC, DHO, DLC, DV, DVM8, DTMR, DTMRMA8, DP, DTC (999 marks the columns that are not used)
CANDLE_1H = [0, 0, 0, 0, 0, 999, 0, 999, 999, 999]


def vertex(dhl, unused=0):
    """15m row: DHL, DOC, DHO, DLC, DV, DTMR, DP, DTC."""
    return [dhl, 0, 0, 0, 0, 0, unused, unused]


def leading_nans(series):
    """Length of the NaN run at the start; every value after it must be finite."""
    values = np.asarray(series, dtype=float)
    finite = np.isfinite(values)
    first = int(np.argmax(finite)) if finite.any() else len(values)
    assert np.isnan(values[:first]).all()
    assert finite[first:].all()
    return first


def without_trades(rows, index):
    """Replaces one candle with a candle where nothing was traded."""
    price = rows[index - 1][3]
    rows[index] = [price, price, price, price, "0", 0, "0", rows[index][7]]
    return rows


def anomaly_rows(volumes, trade_counts):
    return [["1", "1", "1", "1", str(v), t, "1"] for v, t in zip(volumes, trade_counts)]


def expected_row(rows, x):
    """Every processed column at row x, written from its definition and not from the module."""
    o, h, l, c, v, t, k = np.array(rows, dtype=float).T[:7]
    tmr = (v - k) / k  # maker volume / taker volume

    def average(values, n, at=x):
        return values[at - n + 1:at + 1].mean()

    def angle(n):
        return math.atan(average(c, n) / average(c, n, x - 1) * 100 - 100)

    def primitives(i):
        return [h[i] / l[i] * 100, o[i] / c[i] * 100, h[i] / o[i] * 100, l[i] / c[i] * 100, v[i] / v[i - 1] * 100]

    e = dict(zip(("DHL", "DOC", "DHO", "DLC", "DV"), primitives(x)))
    e.update(DP=c[x] / c[x - 1] * 100, DTC=t[x] / t[x - 1] * 100, DTMR=tmr[x] / tmr[x - 1])
    e.update({f"DVM{n}": v[x] / average(v, n) * 100 for n in (7, 8, 25, 50, 100, 200)})
    e.update({f"DTMRMA{n}": tmr[x] / average(tmr, n) for n in (7, 8, 14, 21)})
    e.update(AVPT=v[x] / t[x], PCPT=(c[x] / o[x] * 100 - 100) / t[x])
    e.update(DHOLC=e["DHO"] / e["DLC"], DHLOC=e["DHL"] / e["DOC"])
    e.update(DPAT7MA30MA=angle(7) / angle(30) * 100 - 100, DAAT7MA30MA=angle(7) - angle(30))
    e.update(EDP=math.dist(primitives(x - 1), primitives(x)))
    for name, values in (("close", c), ("volume", v), ("tradeCount", t), ("makerVolume", k)):
        e[f"{name}_SOD"] = (values[x] / values[x - 1]) / (values[x - 1] / values[x - 2])
    # (DV, DTMR) through a 2x2 matrix of the price ratios, then through (AVPT, PCPT)
    for name, (a, b, c_, d) in (("OpA_1", ("DHL", "DOC", "DHO", "DLC")), ("OpA_2", ("DHO", "DOC", "DHL", "DLC")),
                                ("OpA_3", ("DHL", "DLC", "DHO", "DOC"))):
        e[name] = ((e["DV"] * e[a] + e["DTMR"] * e[b]) * e["AVPT"] + (e["DV"] * e[c_] + e["DTMR"] * e[d]) * e["PCPT"])
    return e


@pytest.mark.parametrize("interval", ["1d", "1h", "15m"])
def test_every_processed_column_follows_its_definition(oracle, interval):
    rows = make_candles(220, HOUR, seed=7)
    oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    oracle.dsh.AddData2DArray_SQL(f"rawData_{interval}_s", rows)
    oracle.ProcessInterval(interval)
    for x in (205, 219):
        expected = expected_row(rows, x)
        for name in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis"):
            table = f"{name}_{interval}_s"
            columns = [c[1] for c in oracle.dsh.dataBase.execute(f"PRAGMA table_info({table})")]
            stored = dict(zip(columns, oracle.dsh.GetDataArray_SQL_AllCols(table)[x]))
            assert stored == pytest.approx({c: expected[c] for c in columns}, rel=1e-6), (table, x)


def test_standard_deviation():
    assert dpm.computeStandardDeviation([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2)


def test_euclidian_distance():
    assert dpm.EuclidianDistance([0, 0], [3, 4]) == pytest.approx(5)


def test_price_delta():
    rows = [[0, 0, 0, "100"], [0, 0, 0, "110"], [0, 0, 0, "99"]]
    assert dpm.InterUnitPriceDelta_01(rows) == pytest.approx([0.1, -0.1])


def test_moving_average_needs_a_full_window():
    expected = [np.nan, np.nan, 2, 3, 4]
    assert dpm.MovingAverage([1, 2, 3, 4, 5], 3) == pytest.approx(expected, nan_ok=True)


def test_moving_average_with_fewer_values_than_the_interval():
    assert dpm.MovingAverage([1, 2], 3) == pytest.approx([np.nan, np.nan], nan_ok=True)


@pytest.mark.parametrize("function, missing", [
    # per returned series: how many leading rows do not have enough history
    (dpm.ZeroOrderIndicators_1d, [0, 0, 0, 0, 1, 6, 24, 49, 99, 199, 1, 6, 13, 20, 1, 1]),
    (dpm.ZeroOrderIndicators_1h, [0, 0, 0, 0, 1, 7, 1, 7, 1, 1]),
    (dpm.ZeroOrderIndicators_15m, [0, 0, 0, 0, 1, 1, 1, 1]),
])
def test_zero_order_is_nan_only_without_history(function, missing):
    assert [leading_nans(s) for s in function(make_candles(220, HOUR))] == missing


def test_first_order_is_nan_only_without_history():
    rows = make_candles(100, HOUR)
    series = dpm.FirstOrderIndicators(rows, *dpm.ZeroOrderIndicators_1h(rows)[:5])
    # AVPT, PCPT, DHOLC, DHLOC, arcTan %, arcTan absolute, distance to the previous candle
    assert [leading_nans(s) for s in series] == [0, 0, 0, 0, 30, 30, 2]


def test_tangent_delta_is_undefined_when_the_long_average_is_flat():
    prices = [100 + i % 30 for i in range(70)]  # a 30 candle cycle keeps the 30 average constant
    relative, absolute = dpm.TangentDeltaModel(prices, 7, prices, 30)
    assert np.isnan(relative).all()
    assert np.isfinite(absolute[30:]).all()


def test_flat_long_average_is_undefined_despite_rounding():
    # the same 30 prices rotating: the average does not move, although a naive sum changes
    prices = [60000.07 + 13.01 * ((i * 7) % 30) for i in range(90)]
    relative, _ = dpm.TangentDeltaModel(prices, 7, prices, 30)
    assert np.isnan(relative).all()


def test_second_order_delta_needs_three_candles():
    rows = make_candles(10, HOUR)
    series = dpm.secondOrderDelta(rows)
    close = [float(row[3]) for row in rows]
    assert [leading_nans(s) for s in series] == [2, 2, 2, 2]
    assert series[0][2] == pytest.approx((close[2] / close[1]) / (close[1] / close[0]))


@pytest.mark.parametrize("count", [1, 2])
def test_second_order_delta_with_too_few_candles(count):
    for series in dpm.secondOrderDelta(make_candles(count, HOUR)):
        assert series == pytest.approx([np.nan] * count, nan_ok=True)


def test_anomaly_detector_compares_each_candle_with_the_previous_one():
    rows = anomaly_rows([100, 100, 100, 100, 200], [100, 100, 50, 100, 101])
    # the first two candles have fewer than two changes to measure a deviation
    assert dpm.tradeCountAnomalyDetector(rows) == pytest.approx([np.nan, np.nan, 2, 2, 1], nan_ok=True)


@pytest.mark.parametrize("last_trade_count, flag", [(300, 0), (10, 3)])
def test_anomaly_detector_when_both_changes_are_large(last_trade_count, flag):
    rows = anomaly_rows([100, 100, 100, 300], [100, 100, 100, last_trade_count])
    assert dpm.tradeCountAnomalyDetector(rows)[3] == flag  # 0 : same direction, 3 : opposite directions


def test_anomaly_detector_does_not_use_later_candles():
    rows = make_candles(60, HOUR)
    np.testing.assert_array_equal(dpm.tradeCountAnomalyDetector(rows)[:30], dpm.tradeCountAnomalyDetector(rows[:30]))


def test_anomaly_detector_with_a_candle_without_trades():
    result = dpm.tradeCountAnomalyDetector(anomaly_rows([200, 100, 0, 100, 100], [101, 100, 0, 100, 100]))
    # no previous candle, one change only, previous candle without trades
    assert np.isnan([result[0], result[1], result[3]]).all()
    assert all(result[i] in (0, 1, 2, 3) for i in (2, 4))
    assert np.isnan(dpm.tradeCountAnomalyDetector(anomaly_rows([0, 0], [0, 0]))).all()


@pytest.mark.parametrize("function", ZERO_ORDER)
def test_candle_without_trades_gives_no_infinity(function):
    rows = without_trades(make_candles(220, HOUR), 210)
    zero = function(rows)
    first = dpm.FirstOrderIndicators(rows, *zero[:5])
    for series in (*zero, *first, *dpm.secondOrderDelta(rows)):
        assert not np.isinf(np.asarray(series, dtype=float)).any()
    assert math.isnan(zero[4][211])   # DV: change from a volume of zero
    assert math.isnan(first[0][210])  # volume per trade
    assert math.isnan(first[1][210])  # price change per trade


def test_nested_vertex_uses_the_same_columns_and_the_three_other_vertices():
    times = [i * QUARTER for i in range(4)]
    rows = [vertex(i, 1000 * i) for i in range(4)]
    to_main, to_vertex, delta = dpm.nestedVertexComputation_1h_to_15m([CANDLE_1H], [0], rows, times)
    assert to_main == pytest.approx([1.5])
    assert to_vertex == pytest.approx([5 / 3])
    assert delta == pytest.approx([1.5 - 5 / 3])


def test_nested_vertex_joins_by_open_time():
    # the first hour misses one of its 15m candles, the second hour is complete
    times = [0, QUARTER, 2 * QUARTER] + [HOUR + i * QUARTER for i in range(4)]
    rows = [vertex(100)] * 3 + [vertex(i) for i in range(4)]
    to_main, to_vertex, delta = dpm.nestedVertexComputation_1h_to_15m([CANDLE_1H] * 2, [0, HOUR], rows, times)
    assert to_main == pytest.approx([np.nan, 1.5], nan_ok=True)
    assert to_vertex == pytest.approx([np.nan, 5 / 3], nan_ok=True)
    assert delta == pytest.approx([np.nan, 1.5 - 5 / 3], nan_ok=True)


def test_nested_vertex_accepts_null_from_the_database():
    candle = list(CANDLE_1H)
    candle[4] = None
    times = [i * QUARTER for i in range(4)]
    rows = [vertex(i) for i in range(4)]
    to_main, to_vertex, delta = dpm.nestedVertexComputation_1h_to_15m([candle], [0], rows, times)
    assert math.isnan(to_main[0]) and math.isnan(delta[0])
    assert to_vertex == pytest.approx([5 / 3])


def test_operator_analysis_accepts_null_from_the_database():
    rows = [[1, 2, 3, 4, None, None, 0, 0], [1, 2, 3, 4, 5, 6, 0, 0]]
    for state in dpm.operatorAnalysis(rows, [1.0, 1.0], [1.0, 1.0], "15m"):
        assert math.isnan(state[0][0][0])
        assert math.isfinite(state[1][0][0])


def test_correlation_of_a_linear_relation_is_one():
    assert dpm.computeCov([1, 2, 3], [2, 4, 6], True) == pytest.approx(1)
    assert dpm.computeCov([1, 2, 3], [6, 4, 2], True) == pytest.approx(-1)
    assert dpm.computeCov([1, 2, 3], [2, 4, 6], False) == pytest.approx(2)  # sample covariance


def test_correlation_with_a_constant_series_is_undefined():
    assert math.isnan(dpm.computeCov([1, 2, 3], [5, 5, 5], True))
    assert math.isnan(dpm.computeCov([0.1] * 3, [0.1] * 3, True))  # their average is not exactly 0.1


def test_correlation_without_enough_pairs_is_undefined():
    assert math.isnan(dpm.computeCov([np.nan, np.nan], [1, 2], True))
    assert math.isnan(dpm.computeCov([1, np.nan], [1, 2], False))


def test_correlation_refuses_series_of_different_lengths():
    with pytest.raises(ValueError):
        dpm.computeCov([1, 2, 3], [1, 2], True)


def test_correlation_ignores_pairs_with_missing_values():
    expected = dpm.computeCov([1, 2, 3], [2, 4, 6], True)
    assert dpm.computeCov([np.nan, 1, 2, 3], [5, 2, 4, 6], True) == pytest.approx(expected)


def test_processed_tables_store_null_instead_of_infinity(oracle):
    oracle.dsh.cursor.execute("UPDATE rawData_1h_s SET volume='0', tradeCount=0, takerVolume='0' WHERE openTime=?",
                              (20 * HOUR,))
    oracle.ProcessAllData()
    for table in PROCESSED_TABLES:
        for row in oracle.dsh.GetDataArray_SQL_AllCols(table):
            assert not any(v is not None and math.isinf(v) for v in row), table
    first = oracle.dsh.GetDataArray_SQL("proc_Ord0_Data_1h_s", "DV,DVM8,DTMR,DTMRMA8,DP,DTC")[0]
    assert first == (None,) * 6
    nested = oracle.dsh.GetDataArray_SQL_AllCols("nestedVertexComputation_1h_15min_s")
    assert nested[0][0] is None and nested[1][0] is not None


def test_failed_processing_does_not_leave_old_results(oracle, monkeypatch):
    oracle.ProcessAllData()

    def fail(*args):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(oracle.dsh, "AddData2DArray_SQL", fail)
    with pytest.raises(RuntimeError):
        oracle.ProcessAllData()
    for table in PROCESSED_TABLES:
        assert oracle.dsh.GetDataArray_SQL_AllCols(table) == [], table


def test_correlations_do_not_depend_on_stale_processed_data(oracle, capsys):
    def correlations():
        capsys.readouterr()
        oracle.DebugFunc_2()
        return [line for line in capsys.readouterr().out.splitlines() if line.startswith(" operator")]

    oracle.ProcessAllData()
    # an import that also adds older candles, without processing them
    oracle.dsh.DeleteLibrary_SQL("rawData_1h_s")
    oracle.dsh.AddData2DArray_SQL("rawData_1h_s", make_candles(90, HOUR, 5))
    before = correlations()
    oracle.dsh.DeleteLibrary_SQL("proc_Ord0_Data_1h_s")
    oracle.ProcessInterval("1h")
    assert len(before) == 3 and before == correlations()


# rows : of the smallest table that the function reads completely
@pytest.mark.parametrize("name, rows", [("ProcessAllData", 240), ("PrintRawData", 60), ("PrintProcData", 60),
                                        ("DebugFunc_1", 60)])
def test_output_does_not_dump_the_data(oracle, capsys, name, rows):
    if name != "ProcessAllData":
        oracle.ProcessAllData()
        capsys.readouterr()
    getattr(oracle, name)()
    lines = capsys.readouterr().out.splitlines()
    assert max(map(len, lines), default=0) < 200
    assert len(lines) < rows  # nor one line per candle
