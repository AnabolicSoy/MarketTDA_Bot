import sqlite3
from contextlib import closing

import numpy as np
import pytest

from conftest import make_candles

MIN15 = 15 * 60 * 1000
HOUR = 4 * MIN15
DAY = 24 * HOUR
WEEK = 7 * DAY
MONDAY = 4 * DAY  # the first monday after 1970-01-01, where the test candles start


def test_process_all_data_fills_daily_distances(oracle):
    dsh = oracle.dsh
    dsh.DeleteLibrary_SQL("rawData_15m_s")
    dsh.AddData2DArray_SQL("rawData_15m_s", make_candles(3 * 96, MIN15, 3))
    oracle.ProcessAllData()
    oracle.ProcessAllData()  # running again replaces the rows
    rows = dsh.GetDataArray_SQL_AllCols("persistenceDistance_1d")
    # Day 0 is left out: its first candle has no previous one to compute the changes from
    assert [row[:2] for row in rows] == [(2 * DAY, 3 * DAY)]
    assert np.isfinite(rows[0]).all() and len(rows[0]) == 8
    assert dsh.GetDataArray_SQL("meta_PDD_1d", "dataCount") == [(1,)]
    assert dsh.GetDataArray_SQL_AllCols("persistenceDistance_1w") == []


def test_process_all_data_fills_weekly_distances(oracle):
    dsh = oracle.dsh
    hours = MONDAY // HOUR + 2 * 168
    dsh.DeleteLibrary_SQL("rawData_1h_s")
    dsh.DeleteLibrary_SQL("rawData_15m_s")
    dsh.AddData2DArray_SQL("rawData_1h_s", make_candles(hours, HOUR, 2))
    dsh.AddData2DArray_SQL("rawData_15m_s", make_candles(hours * 4, MIN15, 3))
    oracle.ProcessAllData()
    rows = dsh.GetDataArray_SQL_AllCols("persistenceDistance_1w")
    assert [row[:2] for row in rows] == [(MONDAY + WEEK, MONDAY + 2 * WEEK)]
    assert dsh.GetDataArray_SQL("meta_PDD_1w", "dataCount") == [(1,)]


def test_old_persistence_tables_are_upgraded(oracle):
    with closing(sqlite3.connect(":memory:")) as connection:
        cur = connection.cursor()
        for period in ("1d", "1w"):
            cur.execute(f"CREATE TABLE persistenceDistance_{period}(aproxBottleneckDistance)")
        oracle.dsh.UpgradePersistenceTables(cur)
        cur.execute("INSERT INTO persistenceDistance_1w VALUES (1,2,3,4,5,6,7,8)")
        oracle.dsh.UpgradePersistenceTables(cur)  # an up to date table keeps its rows
        assert cur.execute("SELECT periodStart,periodEnd FROM persistenceDistance_1w").fetchall() == [(1, 2)]


def test_first_start_can_be_repeated_after_it_was_interrupted(oracle, tmp_path, monkeypatch):
    dsh, connect, opened = oracle.dsh, sqlite3.connect, []
    (tmp_path / "SQLite").mkdir()

    def connect_and_stop(path):  # as if the program was closed before the last table
        connection = connect(path)
        connection.set_authorizer(lambda action, name, *_: sqlite3.SQLITE_DENY if name == "persistenceDistance_1w" else sqlite3.SQLITE_OK)
        opened.append(connection)
        return connection

    monkeypatch.setattr(dsh, "baseAdress", str(tmp_path))
    monkeypatch.setattr(dsh.sql, "connect", connect_and_stop)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        dsh.startupSQLiteDataSources()
    opened[0].close()
    monkeypatch.setattr(dsh.sql, "connect", connect)

    dsh.startupSQLiteDataSources()

    names = "SELECT name FROM sqlite_master WHERE type='table'"
    new = connect(tmp_path / "SQLite" / "market.db")
    assert set(new.execute(names)) == set(dsh.dataBase.execute(names))
    new.close()


@pytest.fixture
def new_database(oracle, tmp_path, monkeypatch):
    (tmp_path / "SQLite").mkdir()
    monkeypatch.setattr(oracle.dsh, "baseAdress", str(tmp_path))
    oracle.dsh.startupSQLiteDataSources()
    return tmp_path / "SQLite" / "market.db"


@pytest.mark.parametrize("use", ["SELECT * FROM meta_PDD_1d", "UPDATE meta_PDD_1d SET dataCount=7"])
def test_start_does_not_wait_for_a_program_that_is_using_the_database(oracle, new_database, monkeypatch, use):
    connect = sqlite3.connect
    with closing(connect(new_database, isolation_level=None)) as other:
        other.execute("BEGIN")
        other.execute(use).fetchall()
        monkeypatch.setattr(oracle.dsh.sql, "connect", lambda path: connect(path, timeout=.1))
        oracle.dsh.startupSQLiteDataSources()


def test_interrupted_upgrade_keeps_the_old_tables_for_the_next_start(oracle, new_database, monkeypatch):
    connect, opened = sqlite3.connect, []
    columns = "SELECT name FROM pragma_table_info('persistenceDistance_1w')"
    with closing(connect(new_database)) as old:
        for period in ("1d", "1w"):
            old.execute(f"DROP TABLE persistenceDistance_{period}")
            old.execute(f"CREATE TABLE persistenceDistance_{period}(aproxBottleneckDistance)")

    def connect_and_stop(path):  # as if the program was closed after deleting the last old table
        connection = connect(path)
        connection.set_authorizer(lambda action, name, *_: sqlite3.SQLITE_DENY if (action, name) == (sqlite3.SQLITE_CREATE_TABLE, "persistenceDistance_1w") else sqlite3.SQLITE_OK)
        opened.append(connection)
        return connection

    monkeypatch.setattr(oracle.dsh.sql, "connect", connect_and_stop)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        oracle.dsh.startupSQLiteDataSources()
    opened[0].close()
    monkeypatch.setattr(oracle.dsh.sql, "connect", connect)
    with closing(connect(new_database)) as database:
        assert database.execute(columns).fetchall() == [("aproxBottleneckDistance",)]
        oracle.dsh.startupSQLiteDataSources()
        assert ("periodStart",) in database.execute(columns).fetchall()


# ---- model inputs

@pytest.fixture
def distances(oracle):
    """Rows whose values are the day the period ends, plus 0.1 per column, to identify them."""
    def fill(period, first_start, length, last_end):
        dsh = oracle.dsh
        dsh.DeleteLibrary_SQL(f"persistenceDistance_{period}")
        dsh.AddData2DArray_SQL(f"persistenceDistance_{period}", [
            [start, start + length] + [(start + length) // DAY + k / 10 for k in range(6)]
            for start in range(first_start, last_end - length + 1, length)])
    return fill


@pytest.fixture
def daily_model(oracle, distances, tmp_path, monkeypatch):
    """60 daily candles, daily distances for the days that end on day 21 or later."""
    import NeuralNetModule as nnm
    oracle.ProcessAllData()
    distances("1d", 20 * DAY, DAY, 60 * DAY)
    distances("1w", MONDAY, WEEK, 60 * DAY)
    monkeypatch.setattr(nnm, "fileAdress", str(tmp_path) + "/")

    def build(types, regression=0):
        nnm.CreateNewModel("m", [4], "relu", "1d", types, regression, ["DP"], "adam", "mse", "0.001")
        return np.load(tmp_path / "m" / "Input_Data.npy"), np.load(tmp_path / "m" / "Output_Data.npy")
    return build


def test_model_uses_the_newest_period_closed_before_the_predicted_candle(oracle, daily_model):
    inputs, outputs = daily_model(["B"])
    predicted = np.arange(21, 60)  # each day starts exactly when the previous one closes
    newest_week = 4 + (predicted - 4) // 7 * 7
    assert inputs[:, 0] == pytest.approx(predicted)          # day, H0
    assert inputs[:, 1] == pytest.approx(predicted + 0.3)    # day, H1
    assert inputs[:, 2] == pytest.approx(newest_week)        # week, H0
    assert inputs[:, 3] == pytest.approx(newest_week + 0.3)  # week, H1
    prices = oracle.dsh.GetDataArray_SQL("proc_Ord0_Data_1d_s", "DP")
    assert outputs[:, 0] == pytest.approx([prices[day][0] for day in predicted])


def test_each_metric_has_its_own_columns(daily_model):
    inputs, _ = daily_model(["B", "W1", "W2"])
    assert inputs[0] - np.floor(inputs[0]) == pytest.approx(
        [0, .3, 0, .3, .1, .4, .1, .4, .2, .5, .2, .5])


def test_past_candles_use_the_periods_closed_at_their_time(daily_model):
    inputs, _ = daily_model(["W1"], regression=1)
    assert inputs[0, [0, 4]] == pytest.approx([22.1, 21.1])


def test_open_day_is_not_visible_during_the_day(oracle, distances):
    import NeuralNetModule as nnm
    distances("1d", 0, DAY, 2 * DAY)
    table = nnm.LoadTopologyTable("1h", "B")
    assert len(table) == 60
    assert np.isnan(table[:23, 0]).all()          # no day has closed yet
    assert table[23:47, 0] == pytest.approx(1)    # the 23:00 candle closes the first day
    assert table[47:, 0] == pytest.approx(2)


def test_missing_period_is_not_replaced_by_an_older_one(oracle, distances):
    import NeuralNetModule as nnm
    distances("1d", 0, DAY, DAY)
    table = nnm.LoadTopologyTable("1h", "B")
    assert table[23:47, 0] == pytest.approx(1)
    assert np.isnan(table[47:, 0]).all()
